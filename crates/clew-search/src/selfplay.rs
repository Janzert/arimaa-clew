//! Many self-play games at once, each with its own search tree, their
//! leaves batched for one network call.
//!
//! The caller loops: [`SelfPlay::fill_batch`] runs every game's playouts
//! until each needs an evaluation and encodes those positions;
//! [`SelfPlay::submit`] gives the network's outputs back. Finished games
//! leave their training records in [`SelfPlay::take_records`].

use clew_core::board::Board;
use clew_core::encode::{INPUT_SIZE, encode};
use clew_core::state::{Outcome, Reason, Repetitions, State, repetition_key};
use clew_core::{Action, Game, NUM_ACTIONS};

use crate::mcts::{Playout, SearchConfig, Tree};
use crate::record::{Record, finish_records};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    pub games: usize,
    pub search: SearchConfig,
    /// Playouts in a full search (recorded for training).
    pub full_visits: u32,
    /// Playouts in a fast search (not recorded).
    pub fast_visits: u32,
    /// Chance a decision gets a full search.
    pub full_fraction: f64,
    /// Movement turns before a game is capped (no result).
    pub turn_cap: u32,
    /// Move choice temperature: from `temp_start` at the first turn down to
    /// `temp_end`, halving every `temp_halflife` turns. Setups use
    /// `temp_setup`.
    pub temp_start: f64,
    pub temp_end: f64,
    pub temp_halflife: f64,
    pub temp_setup: f64,
    /// Evaluate a random half of positions mirrored east to west.
    pub random_mirror: bool,
    pub seed: u64,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        SelfPlayConfig {
            games: 256,
            search: SearchConfig::default(),
            full_visits: 400,
            fast_visits: 80,
            full_fraction: 0.25,
            turn_cap: 300,
            temp_start: 0.8,
            temp_end: 0.2,
            temp_halflife: 8.0,
            temp_setup: 1.0,
            random_mirror: true,
            seed: 1,
        }
    }
}

/// A decision being searched.
#[derive(Clone, Copy, Debug)]
struct Decision {
    full: bool,
    budget: u32,
    done: u32,
    prepared: bool,
}

/// What a game recorded about one decision, finished into a [`Record`] at
/// the game's end.
#[derive(Clone, Debug)]
pub struct Pending {
    pub state: State,
    pub repeated: bool,
    pub policy: Vec<(u16, f32)>,
    pub root_q: f32,
    /// Prior entropy-style surprise: KL(target ‖ prior).
    pub surprise: f32,
    pub decision: usize,
}

struct Slot {
    game: Game,
    tree: Tree,
    decision: Option<Decision>,
    pending: Vec<Pending>,
    /// Root value of every decision, recorded or not, from its mover's view,
    /// with the mover.
    root_qs: Vec<(f32, howdah_arimaa::Color)>,
    /// The action played at each decision (policy index, mover's frame).
    played: Vec<(u16, howdah_arimaa::Color, u32)>,
    /// The board at the start of each movement turn, with its side.
    turn_boards: Vec<(Board, howdah_arimaa::Color)>,
    mirror: bool,
    evals: u64,
}

impl Slot {
    fn new(turn_cap: u32) -> Slot {
        Slot {
            game: Game::new(turn_cap),
            tree: Tree::new(),
            decision: None,
            pending: Vec::new(),
            root_qs: Vec::new(),
            played: Vec::new(),
            turn_boards: Vec::new(),
            mirror: false,
            evals: 0,
        }
    }
}

pub struct SelfPlay {
    pub cfg: SelfPlayConfig,
    slots: Vec<Slot>,
    rng: Rng,
    /// Slots in the current batch, in order.
    batch: Vec<usize>,
    inputs: Vec<f32>,
    records: Vec<Record>,
    pub games_finished: u64,
    pub evals: u64,
    pub decisions: u64,
    pub results: [u64; 4],
    pub game_turns: u64,
}

fn repeated_flag(game: &Game, state: &State) -> bool {
    if state.is_setup() {
        return false;
    }
    let count = game.reps.count(repetition_key(&state.start, state.side));
    // The current turn's start is already counted once.
    if state.turn == game.state.turn { count >= 2 } else { count >= 1 }
}

impl SelfPlay {
    pub fn new(cfg: SelfPlayConfig) -> SelfPlay {
        let slots = (0..cfg.games).map(|_| Slot::new(cfg.turn_cap)).collect();
        let rng = Rng::new(cfg.seed);
        SelfPlay {
            cfg,
            slots,
            rng,
            batch: Vec::new(),
            inputs: Vec::new(),
            records: Vec::new(),
            games_finished: 0,
            evals: 0,
            decisions: 0,
            results: [0; 4],
            game_turns: 0,
        }
    }

    /// Runs every game until it needs an evaluation, and encodes the batch.
    /// Returns its size.
    pub fn fill_batch(&mut self) -> usize {
        self.batch.clear();
        for i in 0..self.slots.len() {
            if self.advance(i) {
                self.batch.push(i);
            }
        }
        self.inputs.resize(self.batch.len() * INPUT_SIZE, 0.0);
        for (b, &i) in self.batch.iter().enumerate() {
            let slot = &mut self.slots[i];
            let id = slot.tree.pending_node();
            let state = slot.tree.nodes[id as usize].state;
            let rep = repeated_flag(&slot.game, &state);
            slot.mirror = self.cfg.random_mirror && !state.is_setup() && self.rng.below(2) == 1;
            encode(&state, rep, slot.mirror, &mut self.inputs[b * INPUT_SIZE..(b + 1) * INPUT_SIZE]);
        }
        self.batch.len()
    }

    pub fn inputs(&self) -> &[f32] {
        &self.inputs
    }

    /// The network's outputs for the batch: policy logits (batch ×
    /// `NUM_ACTIONS`) and values in [-1, 1] for the side to move.
    pub fn submit(&mut self, logits: &[f32], values: &[f32]) {
        assert_eq!(logits.len(), self.batch.len() * NUM_ACTIONS);
        assert_eq!(values.len(), self.batch.len());
        let mut unmirrored = vec![0.0; NUM_ACTIONS];
        for (b, &i) in self.batch.iter().enumerate() {
            let slot = &mut self.slots[i];
            let out = &logits[b * NUM_ACTIONS..(b + 1) * NUM_ACTIONS];
            let l = if slot.mirror {
                for (a, &m) in mirror_table().iter().enumerate() {
                    unmirrored[a] = out[m as usize];
                }
                &unmirrored[..]
            } else {
                out
            };
            slot.tree.expand(&slot.game.reps, l, values[b]);
            slot.evals += 1;
            if let Some(d) = slot.decision.as_mut() {
                d.done += 1;
            }
        }
        self.evals += self.batch.len() as u64;
        self.batch.clear();
    }

    pub fn take_records(&mut self) -> Vec<Record> {
        std::mem::take(&mut self.records)
    }

    fn temperature(&self, state: &State) -> f64 {
        if state.is_setup() {
            return self.cfg.temp_setup;
        }
        let t = self.cfg.temp_start * 0.5f64.powf(state.turn as f64 / self.cfg.temp_halflife);
        t.max(self.cfg.temp_end)
    }

    /// Advances slot `i` until it needs an evaluation (true) — playing
    /// moves, finishing games and starting new ones as it goes.
    fn advance(&mut self, i: usize) -> bool {
        loop {
            let slot = &mut self.slots[i];
            if slot.game.state.is_terminal() {
                self.finish_game(i);
                continue;
            }
            let Some(mut d) = slot.decision else {
                // A new decision.
                let state = slot.game.state;
                if state.is_turn_start() && slot.turn_boards.len() <= state.turn as usize {
                    slot.turn_boards.push((state.board, state.side));
                }
                let legal = slot.game.legal_actions();
                if legal.is_empty() {
                    // Every move left would repeat a position a third time
                    // (or the turn can't be finished): the mover loses.
                    slot.game.state.outcome =
                        Some(Outcome { winner: Some(state.side.opponent()), reason: Reason::Immobilization });
                    continue;
                }
                if legal.len() == 1 {
                    // Forced: no search, no record.
                    let (a, next) = legal[0];
                    slot.played.push((a.index() as u16, state.side, state.turn));
                    slot.root_qs.push((slot.tree_root_q_or(0.0), state.side));
                    slot.game.advance(a, next);
                    continue;
                }
                slot.tree.set_root(state, &slot.game.reps, self.cfg.search.max_nodes);
                let full = self.rng.uniform() < self.cfg.full_fraction;
                let budget = if full { self.cfg.full_visits } else { self.cfg.fast_visits };
                slot.decision = Some(Decision { full, budget, done: 0, prepared: false });
                continue;
            };
            if !d.prepared && slot.tree.root_node().evaluated {
                slot.tree.prepare_root(&self.cfg.search, d.full, &mut self.rng);
                d.prepared = true;
                slot.decision = Some(d);
            }
            if d.prepared && d.done >= d.budget {
                self.decide(i);
                continue;
            }
            match slot.tree.playout(&slot.game.reps, &self.cfg.search) {
                Playout::Evaluate(_) => return true,
                Playout::Done => {
                    d.done += 1;
                    slot.decision = Some(d);
                }
            }
        }
    }

    /// Ends slot `i`'s search: records it if full, then plays a move.
    fn decide(&mut self, i: usize) {
        let temp = self.temperature(&self.slots[i].game.state);
        let slot = &mut self.slots[i];
        let d = slot.decision.take().unwrap();
        let state = slot.game.state;
        let root = slot.tree.root_node();
        let root_q = root.q;
        if d.full {
            let policy = slot.tree.policy_target(&self.cfg.search);
            let total: f32 = policy.iter().map(|p| p.1).sum();
            let mut surprise = 0.0;
            for &(idx, n) in &policy {
                let p = n / total;
                let prior =
                    root.edges.iter().find(|e| e.action.index() == idx as usize).map_or(1e-6, |e| e.prior);
                surprise += p * (p / prior.max(1e-6)).ln();
            }
            slot.pending.push(Pending {
                state,
                repeated: repeated_flag(&slot.game, &state),
                policy,
                root_q,
                surprise,
                decision: slot.root_qs.len(),
            });
        }
        slot.root_qs.push((root_q, state.side));
        // Choose by visits^(1/T).
        let weights: Vec<f64> = root.edges.iter().map(|e| (e.n as f64).powf(1.0 / temp.max(0.01))).collect();
        let pick = if weights.iter().sum::<f64>() > 0.0 { self.rng.weighted(&weights) } else { 0 };
        let action = root.edges[pick].action;
        let next = state.play(action, &slot.game.reps).expect("legal");
        slot.played.push((action.index() as u16, state.side, state.turn));
        slot.game.advance(action, next);
        self.decisions += 1;
    }

    fn finish_game(&mut self, i: usize) {
        let turn_cap = self.cfg.turn_cap;
        let slot = std::mem::replace(&mut self.slots[i], Slot::new(turn_cap));
        let outcome = slot.game.state.outcome.unwrap();
        self.results[outcome.reason as usize] += 1;
        self.games_finished += 1;
        self.game_turns += slot.game.state.turn as u64;
        let mut turn_boards = slot.turn_boards;
        turn_boards.push((slot.game.state.board, slot.game.state.side));
        let recs = finish_records(
            slot.pending,
            &slot.root_qs,
            &slot.played,
            &turn_boards,
            outcome,
            slot.game.state.turn,
        );
        self.records.extend(recs);
    }
}

impl Slot {
    fn tree_root_q_or(&self, default: f32) -> f32 {
        if self.tree.root == crate::mcts::NONE { default } else { self.tree.root_node().q }
    }
}

/// `table[a]` is the index of action `a` mirrored east to west.
pub fn mirror_table() -> &'static [u16] {
    static TABLE: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..NUM_ACTIONS).map(|i| Action::from_index(i).unwrap().mirrored().index() as u16).collect()
    })
}
