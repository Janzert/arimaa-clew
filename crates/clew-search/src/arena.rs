//! Games between two players (nets, each with its own visit budget), many
//! at once, their leaves batched per player.
//!
//! Each game's setups are sampled from the search's visits (temperature 1),
//! which gives the variety; after that each side plays its most-visited
//! action. Colors alternate by game, so games come in pairs.

use clew_core::encode::{encode, planes};
use clew_core::state::{Outcome, Reason, State, repetition_key};
use clew_core::{Game, NUM_ACTIONS, Repetitions};
use howdah_arimaa::Color;

use crate::mcts::{Playout, SearchConfig, Tree};
use crate::rng::Rng;
use crate::selfplay::mirror_table;

#[derive(Clone, Debug)]
pub struct ArenaConfig {
    pub parallel: usize,
    pub games: usize,
    pub visits: [u32; 2],
    pub turn_cap: u32,
    pub setup_temp: f64,
    pub search: SearchConfig,
    /// Each player's action space: single steps (E3) or atomic actions.
    pub single: [bool; 2],
    /// Each player's input: with rules-derived features (E10) or not.
    pub features: [bool; 2],
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct ArenaResult {
    pub index: usize,
    /// Which player (0 or 1) had gold.
    pub gold: usize,
    /// The winning player, or `None` for a capped game.
    pub winner: Option<usize>,
    pub reason: Reason,
    pub turns: u32,
    pub record: String,
}

struct Slot {
    index: usize,
    gold: usize,
    game: Game,
    trees: [Tree; 2],
    decision: Option<(u32, u32, bool)>,
    mirror: bool,
}

pub struct Arena {
    pub cfg: ArenaConfig,
    slots: Vec<Option<Slot>>,
    started: usize,
    rng: Rng,
    batches: [Vec<usize>; 2],
    inputs: [Vec<f32>; 2],
    results: Vec<ArenaResult>,
}

fn repeated_flag(game: &Game, state: &State) -> bool {
    if state.is_setup() {
        return false;
    }
    let count = game.reps.count(repetition_key(&state.start, state.side));
    if state.turn == game.state.turn { count >= 2 } else { count >= 1 }
}

impl Arena {
    pub fn new(cfg: ArenaConfig) -> Arena {
        let rng = Rng::new(cfg.seed);
        let mut a = Arena {
            slots: Vec::new(),
            started: 0,
            rng,
            batches: [Vec::new(), Vec::new()],
            inputs: [Vec::new(), Vec::new()],
            results: Vec::new(),
            cfg,
        };
        for _ in 0..a.cfg.parallel.min(a.cfg.games) {
            let s = a.new_slot();
            a.slots.push(s);
        }
        a
    }

    fn new_slot(&mut self) -> Option<Slot> {
        if self.started >= self.cfg.games {
            return None;
        }
        let index = self.started;
        self.started += 1;
        Some(Slot {
            index,
            gold: index % 2,
            game: Game::new(self.cfg.turn_cap),
            trees: [Tree::new(), Tree::new()],
            decision: None,
            mirror: false,
        })
    }

    pub fn done(&self) -> bool {
        self.slots.iter().all(|s| s.is_none())
    }

    fn player_to_move(slot: &Slot) -> usize {
        if slot.game.state.side == Color::Gold { slot.gold } else { 1 - slot.gold }
    }

    /// Advances every game until it needs an evaluation; returns the batch
    /// sizes for players 0 and 1.
    pub fn fill_batches(&mut self) -> [usize; 2] {
        self.batches[0].clear();
        self.batches[1].clear();
        for i in 0..self.slots.len() {
            if let Some(p) = self.advance(i) {
                self.batches[p].push(i);
            }
        }
        for p in 0..2 {
            let feats = if self.cfg.features[p] { clew_core::encode::FEATURE_PLANES } else { 0 };
            let size = (planes(self.cfg.single[p]) + feats) * 64;
            self.inputs[p].resize(self.batches[p].len() * size, 0.0);
            for (b, &i) in self.batches[p].iter().enumerate() {
                let slot = self.slots[i].as_mut().unwrap();
                let tree = &slot.trees[p];
                let mut state = tree.nodes[tree.pending_node() as usize].state;
                state.features = self.cfg.features[p];
                let rep = repeated_flag(&slot.game, &state);
                slot.mirror = !state.is_setup() && self.rng.below(2) == 1;
                encode(&state, rep, slot.mirror, &mut self.inputs[p][b * size..(b + 1) * size]);
            }
        }
        [self.batches[0].len(), self.batches[1].len()]
    }

    pub fn inputs(&self, player: usize) -> &[f32] {
        &self.inputs[player]
    }

    pub fn submit(&mut self, player: usize, logits: &[f32], values: &[f32]) {
        let batch = std::mem::take(&mut self.batches[player]);
        assert_eq!(values.len(), batch.len());
        let mut unmirrored = vec![0.0; NUM_ACTIONS];
        for (b, &i) in batch.iter().enumerate() {
            let slot = self.slots[i].as_mut().unwrap();
            let out = &logits[b * NUM_ACTIONS..(b + 1) * NUM_ACTIONS];
            let l = if slot.mirror {
                for (a, &m) in mirror_table().iter().enumerate() {
                    unmirrored[a] = out[m as usize];
                }
                &unmirrored[..]
            } else {
                out
            };
            slot.trees[player].expand(&slot.game.reps, l, values[b]);
            if let Some(d) = slot.decision.as_mut() {
                d.0 += 1;
            }
        }
    }

    pub fn take_results(&mut self) -> Vec<ArenaResult> {
        std::mem::take(&mut self.results)
    }

    /// Advances slot `i`; returns the player whose net it needs.
    fn advance(&mut self, i: usize) -> Option<usize> {
        loop {
            let slot = self.slots[i].as_mut()?;
            if slot.game.state.is_terminal() {
                let o = slot.game.state.outcome.unwrap();
                let winner = o.winner.map(|w| if w == Color::Gold { slot.gold } else { 1 - slot.gold });
                self.results.push(ArenaResult {
                    index: slot.index,
                    gold: slot.gold,
                    winner,
                    reason: o.reason,
                    turns: slot.game.state.turn,
                    record: slot.game.record(),
                });
                self.slots[i] = self.new_slot();
                continue;
            }
            let p = Self::player_to_move(slot);
            let state = slot.game.state;
            let Some((done, budget, prepared)) = slot.decision else {
                // Each player searches in its own action space; positions
                // between turns are the same in both.
                if slot.game.state.is_turn_start() || slot.game.state.is_setup() {
                    slot.game.state.single = self.cfg.single[p];
                }
                let state = slot.game.state;
                let legal = slot.game.legal_actions();
                if legal.is_empty() {
                    slot.game.state.outcome =
                        Some(Outcome { winner: Some(state.side.opponent()), reason: Reason::Immobilization });
                    continue;
                }
                if legal.len() == 1 {
                    let (a, next) = legal[0];
                    slot.game.advance(a, next);
                    continue;
                }
                slot.trees[p].no_proofs = !self.cfg.search.prove_wins;
                slot.trees[p].set_root(state, &slot.game.reps, self.cfg.search.max_nodes);
                slot.decision = Some((0, self.cfg.visits[p], false));
                continue;
            };
            let tree = &mut slot.trees[p];
            if !prepared && tree.root_node().evaluated {
                if self.cfg.search.gumbel {
                    // Noise only for setups, for variety.
                    let noise = if state.is_setup() { 1.0 } else { 0.0 };
                    tree.prepare_gumbel_root(&self.cfg.search, budget, noise, &mut self.rng);
                } else {
                    tree.prepare_root(&self.cfg.search, false, &mut self.rng);
                }
                slot.decision = Some((done, budget, true));
                continue;
            }
            if prepared && done >= budget {
                let root = tree.root_node();
                let pick = if self.cfg.search.gumbel {
                    tree.gumbel_choice(&self.cfg.search)
                } else if state.is_setup() {
                    let w: Vec<f64> =
                        root.edges.iter().map(|e| (e.n as f64).powf(1.0 / self.cfg.setup_temp)).collect();
                    self.rng.weighted(&w)
                } else {
                    (0..root.edges.len()).max_by_key(|&j| (root.edges[j].n, -(j as i64))).unwrap()
                };
                let action = root.edges[pick].action;
                let next = state.play(action, &slot.game.reps).expect("legal");
                slot.game.advance(action, next);
                slot.decision = None;
                continue;
            }
            match tree.playout(&slot.game.reps, &self.cfg.search) {
                Playout::Evaluate(_) => return Some(p),
                Playout::Done => slot.decision = Some((done + 1, budget, prepared)),
            }
        }
    }
}
