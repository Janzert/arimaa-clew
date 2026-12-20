//! Many self-play games at once, each with its own search tree, their
//! leaves batched for one network call.
//!
//! The caller loops: [`SelfPlay::fill_batch`] runs every game's playouts
//! until each needs an evaluation and encodes those positions;
//! [`SelfPlay::submit`] gives the network's outputs back. Finished games
//! leave their training records in [`SelfPlay::take_records`].

use clew_core::board::Board;
use clew_core::encode::{encode, planes};
use clew_core::state::{Outcome, Reason, State};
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
    /// Movement turns before a game is capped (no result, or the score
    /// rule's with `cap_score`).
    pub turn_cap: u32,
    pub cap_score: bool,
    /// Move choice temperature: from `temp_start` at the first turn down to
    /// `temp_end`, halving every `temp_halflife` turns. Setups use
    /// `temp_setup`.
    pub temp_start: f64,
    pub temp_end: f64,
    pub temp_halflife: f64,
    pub temp_setup: f64,
    /// Temperature for decisions after a turn's first. Sampling every step
    /// at the turn's temperature compounds into random turns (and many
    /// early passes), so later steps are chosen nearly greedily.
    pub temp_midturn: f64,
    /// The Gumbel noise scale for decisions after a turn's first. Below 1
    /// it let a low-simulation run collapse (its targets follow the prior,
    /// and the noise is what keeps other actions in play): 0.25 took pass
    /// one step into a turn from 5% to 89% of top targets in 18
    /// generations. So 1, as in the paper.
    pub gumbel_midturn_noise: f32,
    /// Evaluate a random half of positions mirrored east to west.
    pub random_mirror: bool,
    /// Single-step actions (experiment E3) instead of atomic ones.
    pub single: bool,
    /// Rules-derived input features (experiment E10, outside strict zero).
    pub features: bool,
    /// Search each movement turn from one root, as play does (experiment
    /// E12): the turn's first decision gets `turn_visits_mult` times the
    /// decision budget, and its later decisions keep the visits that
    /// search gave them, topped up to `turn_finish_share` of the decision
    /// budget, without root noise. Each decision's target is the visits
    /// under its node; a turn's decisions are all recorded or none.
    /// Setups are searched a decision at a time. Not for Gumbel search.
    pub whole_turn: bool,
    pub turn_visits_mult: f64,
    pub turn_finish_share: f64,
    /// Resignation (experiment E1): above 0, a side whose root value at
    /// the start of its turn has meant a win chance below this for
    /// `resign_turns` of its turns in a row resigns, except in a
    /// `resign_check` share of games, which are played out to count how
    /// often resigning would have been wrong. 0 is off.
    pub resign_threshold: f32,
    pub resign_turns: u32,
    pub resign_check: f64,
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
            cap_score: false,
            temp_start: 0.8,
            temp_end: 0.2,
            temp_halflife: 8.0,
            temp_setup: 1.0,
            temp_midturn: 0.1,
            gumbel_midturn_noise: 1.0,
            random_mirror: true,
            single: false,
            features: false,
            whole_turn: false,
            turn_visits_mult: 3.0,
            turn_finish_share: 0.25,
            resign_threshold: 0.0,
            resign_turns: 2,
            resign_check: 0.1,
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
    /// Root noise and forced playouts (a full search's, but not a
    /// whole-turn search's later decisions).
    noise: bool,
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
    rng: Rng,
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
    /// This slot's input planes while it waits for an evaluation.
    input: Vec<f32>,
    waiting: bool,
    /// Finished games' records and counters, collected by the driver.
    records: Vec<Record>,
    stats: Stats,
    /// Whether this turn is a full search ([`SelfPlayConfig::whole_turn`]).
    turn_full: bool,
    /// Resignation: whether this game may resign (not a check game), each
    /// side's turns in a row below the threshold, the side that would have
    /// resigned in a check game, and whether the game ended by resigning.
    may_resign: bool,
    low_turns: [u32; 2],
    would_resign: Option<howdah_arimaa::Color>,
    resigned: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub games: u64,
    pub decisions: u64,
    pub results: [u64; 4],
    pub turns: u64,
    /// Games ended by resignation.
    pub resigned: u64,
    /// Check games in which a side would have resigned, and those of them
    /// that side then didn't lose.
    pub check_resigns: u64,
    pub check_wrong: u64,
    /// Those check games by how they ended (as `results`), and the wrong
    /// ones alone: a win for the side that would have resigned, or the cap.
    pub check_results: [u64; 4],
    pub check_wrong_results: [u64; 4],
}

impl Slot {
    fn new(cfg: &SelfPlayConfig, seed: u64) -> Slot {
        let mut rng = Rng::new(seed);
        let may_resign = cfg.resign_threshold > 0.0 && rng.uniform() >= cfg.resign_check;
        let mut game = Game::new(cfg.turn_cap);
        game.cap_score = cfg.cap_score;
        game.set_single(cfg.single);
        game.set_features(cfg.features);
        Slot {
            game,
            tree: Tree::new(),
            rng,
            decision: None,
            pending: Vec::new(),
            root_qs: Vec::new(),
            played: Vec::new(),
            turn_boards: Vec::new(),
            mirror: false,
            input: vec![0.0; input_planes(cfg) * 64],
            waiting: false,
            records: Vec::new(),
            stats: Stats::default(),
            turn_full: false,
            may_resign,
            low_turns: [0; 2],
            would_resign: None,
            resigned: false,
        }
    }

    /// The last search's root value, seen from `side` (for forced moves,
    /// which get no search of their own).
    fn last_q_for(&self, side: howdah_arimaa::Color) -> f32 {
        if self.tree.root == crate::mcts::NONE {
            return 0.0;
        }
        let root = self.tree.root_node();
        if root.state.side == side { root.q } else { -root.q }
    }

    fn temperature(cfg: &SelfPlayConfig, state: &State) -> f64 {
        if state.is_setup() {
            return cfg.temp_setup;
        }
        if state.steps_left < 4 {
            return cfg.temp_midturn;
        }
        let t = cfg.temp_start * 0.5f64.powf(state.turn as f64 / cfg.temp_halflife);
        t.max(cfg.temp_end)
    }

    /// Advances until the game needs an evaluation, then encodes it.
    fn advance(&mut self, cfg: &SelfPlayConfig) {
        loop {
            if self.game.state.is_terminal() {
                self.finish_game(cfg);
                continue;
            }
            let Some(mut d) = self.decision else {
                // A new decision.
                let state = self.game.state;
                if state.is_turn_start() && self.turn_boards.len() <= state.turn as usize {
                    self.turn_boards.push((state.board, state.side));
                }
                let legal = self.game.legal_actions();
                if legal.is_empty() {
                    // Every move left would repeat a position a third time
                    // (or the turn can't be finished): the mover loses.
                    self.game.state.outcome =
                        Some(Outcome { winner: Some(state.side.opponent()), reason: Reason::Immobilization });
                    continue;
                }
                if legal.len() == 1 {
                    // Forced: no search, no record.
                    let (a, next) = legal[0];
                    self.played.push((a.index() as u16, state.side, state.turn));
                    self.root_qs.push((self.last_q_for(state.side), state.side));
                    self.game.advance(a, next);
                    continue;
                }
                self.tree.no_proofs = !cfg.search.prove_wins;
                self.tree.set_root(state, &self.game.reps, cfg.search.max_nodes);
                let d = if cfg.whole_turn && !state.is_setup() {
                    if state.is_turn_start() {
                        self.turn_full = self.rng.uniform() < cfg.full_fraction;
                    }
                    let full = self.turn_full;
                    let v = if full { cfg.full_visits } else { cfg.fast_visits } as f64;
                    if state.is_turn_start() {
                        let budget = (v * cfg.turn_visits_mult).round() as u32;
                        Decision { full, budget, done: 0, prepared: false, noise: true }
                    } else {
                        let root = self.tree.root_node();
                        let floor = (v * cfg.turn_finish_share).ceil() as u32;
                        let budget = floor.saturating_sub(root.n).max(u32::from(!root.evaluated));
                        Decision { full, budget, done: 0, prepared: false, noise: false }
                    }
                } else {
                    let full = self.rng.uniform() < cfg.full_fraction;
                    let budget = if full { cfg.full_visits } else { cfg.fast_visits };
                    Decision { full, budget, done: 0, prepared: false, noise: true }
                };
                self.decision = Some(d);
                continue;
            };
            if !d.prepared && self.tree.root_node().evaluated {
                if cfg.search.gumbel {
                    let s = self.game.state;
                    let noise =
                        if !s.is_setup() && s.steps_left < 4 { cfg.gumbel_midturn_noise } else { 1.0 };
                    self.tree.prepare_gumbel_root(&cfg.search, d.budget, noise, &mut self.rng);
                } else {
                    self.tree.prepare_root(&cfg.search, d.full && d.noise, &mut self.rng);
                }
                d.prepared = true;
                self.decision = Some(d);
            }
            if d.prepared && d.done >= d.budget {
                self.decide(cfg);
                continue;
            }
            match self.tree.playout(&self.game.reps, &cfg.search) {
                Playout::Evaluate(id) => {
                    let state = self.tree.nodes[id as usize].state;
                    let rep = state.repeated;
                    self.mirror = cfg.random_mirror && !state.is_setup() && self.rng.below(2) == 1;
                    encode(&state, rep, self.mirror, &mut self.input);
                    self.waiting = true;
                    return;
                }
                Playout::Done => {
                    d.done += 1;
                    self.decision = Some(d);
                }
            }
        }
    }

    fn submit(&mut self, out: &[f32], value: f32) {
        let mut unmirrored;
        let l = if self.mirror {
            unmirrored = vec![0.0; NUM_ACTIONS];
            for (a, &m) in mirror_table().iter().enumerate() {
                unmirrored[a] = out[m as usize];
            }
            &unmirrored[..]
        } else {
            out
        };
        self.tree.expand(&self.game.reps, l, value);
        self.waiting = false;
        if let Some(d) = self.decision.as_mut() {
            d.done += 1;
        }
    }

    /// Ends the search: records it if full, then plays a move.
    fn decide(&mut self, cfg: &SelfPlayConfig) {
        let temp = Self::temperature(cfg, &self.game.state);
        let d = self.decision.take().unwrap();
        let state = self.game.state;
        let root = self.tree.root_node();
        let root_q = root.q;
        if cfg.resign_threshold > 0.0 && state.is_turn_start() {
            let c = state.side as usize;
            if root_q < 2.0 * cfg.resign_threshold - 1.0 {
                self.low_turns[c] += 1;
            } else {
                self.low_turns[c] = 0;
            }
            if self.low_turns[c] >= cfg.resign_turns {
                if self.may_resign {
                    self.resigned = true;
                    // Ends before this decision is recorded or played, so
                    // the game's lists stay in step.
                    self.game.state.outcome =
                        Some(Outcome { winner: Some(state.side.opponent()), reason: Reason::Goal });
                    return;
                }
                self.would_resign.get_or_insert(state.side);
            }
        }
        if d.full {
            let policy = if cfg.search.gumbel {
                self.tree.gumbel_policy_target(&cfg.search)
            } else {
                self.tree.policy_target(&cfg.search)
            };
            let total: f32 = policy.iter().map(|p| p.1).sum();
            let mut surprise = 0.0;
            for &(idx, n) in &policy {
                let p = n / total;
                let prior =
                    root.edges.iter().find(|e| e.action.index() == idx as usize).map_or(1e-6, |e| e.prior);
                surprise += p * (p / prior.max(1e-6)).ln();
            }
            self.pending.push(Pending {
                state,
                repeated: state.repeated,
                policy,
                root_q,
                surprise,
                decision: self.root_qs.len(),
            });
        }
        self.root_qs.push((root_q, state.side));
        let pick = if cfg.search.gumbel {
            // The Gumbel noise already chose with exploration.
            self.tree.gumbel_choice(&cfg.search)
        } else {
            // Choose by visits^(1/T).
            let weights: Vec<f64> =
                root.edges.iter().map(|e| (e.n as f64).powf(1.0 / temp.max(0.01))).collect();
            if weights.iter().sum::<f64>() > 0.0 { self.rng.weighted(&weights) } else { 0 }
        };
        let action = root.edges[pick].action;
        let next = state.play(action, &self.game.reps).expect("legal");
        self.played.push((action.index() as u16, state.side, state.turn));
        self.game.advance(action, next);
        self.stats.decisions += 1;
    }

    fn finish_game(&mut self, cfg: &SelfPlayConfig) {
        let seed = self.rng.next_u64();
        let mut done = std::mem::replace(self, Slot::new(cfg, seed));
        self.records = std::mem::take(&mut done.records);
        self.stats = done.stats;
        let outcome = done.game.state.outcome.unwrap();
        if done.resigned {
            self.stats.resigned += 1;
        } else {
            self.stats.results[outcome.reason as usize] += 1;
        }
        if let Some(side) = done.would_resign {
            self.stats.check_resigns += 1;
            self.stats.check_results[outcome.reason as usize] += 1;
            if outcome.winner != Some(side.opponent()) {
                self.stats.check_wrong += 1;
                self.stats.check_wrong_results[outcome.reason as usize] += 1;
            }
        }
        self.stats.games += 1;
        self.stats.turns += done.game.state.turn as u64;
        let mut turn_boards = done.turn_boards;
        turn_boards.push((done.game.state.board, done.game.state.side));
        let recs = finish_records(
            done.pending,
            &done.root_qs,
            &done.played,
            &turn_boards,
            outcome,
            done.resigned,
            done.game.state.turn,
        );
        self.records.extend(recs);
    }
}

pub struct SelfPlay {
    pub cfg: SelfPlayConfig,
    slots: Vec<Slot>,
    threads: usize,
    /// Slots in the current batch, in order.
    batch: Vec<usize>,
    inputs: Vec<f32>,
    records: Vec<Record>,
    pub games_finished: u64,
    pub evals: u64,
    pub decisions: u64,
    pub results: [u64; 4],
    pub game_turns: u64,
    pub resigned: u64,
    pub check_resigns: u64,
    pub check_wrong: u64,
    pub check_results: [u64; 4],
    pub check_wrong_results: [u64; 4],
}

impl SelfPlay {
    pub fn new(cfg: SelfPlayConfig) -> SelfPlay {
        let mut rng = Rng::new(cfg.seed);
        let slots = (0..cfg.games).map(|_| Slot::new(&cfg, rng.next_u64())).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        SelfPlay {
            cfg,
            slots,
            threads,
            batch: Vec::new(),
            inputs: Vec::new(),
            records: Vec::new(),
            games_finished: 0,
            evals: 0,
            decisions: 0,
            results: [0; 4],
            game_turns: 0,
            resigned: 0,
            check_resigns: 0,
            check_wrong: 0,
            check_results: [0; 4],
            check_wrong_results: [0; 4],
        }
    }

    /// Threads used for the games' CPU work (default: the CPUs, up to 8).
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
    }

    /// Runs every game until it needs an evaluation, and encodes the batch.
    /// Returns its size.
    pub fn fill_batch(&mut self) -> usize {
        let cfg = &self.cfg;
        let chunk = self.slots.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            for part in self.slots.chunks_mut(chunk) {
                scope.spawn(move || {
                    for slot in part {
                        if !slot.waiting {
                            slot.advance(cfg);
                        }
                    }
                });
            }
        });
        self.batch.clear();
        self.inputs.clear();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.waiting {
                self.batch.push(i);
                self.inputs.extend_from_slice(&slot.input);
            }
            if !slot.records.is_empty() {
                self.records.append(&mut slot.records);
            }
        }
        self.games_finished = self.slots.iter().map(|s| s.stats.games).sum();
        self.decisions = self.slots.iter().map(|s| s.stats.decisions).sum();
        self.game_turns = self.slots.iter().map(|s| s.stats.turns).sum();
        self.resigned = self.slots.iter().map(|s| s.stats.resigned).sum();
        self.check_resigns = self.slots.iter().map(|s| s.stats.check_resigns).sum();
        self.check_wrong = self.slots.iter().map(|s| s.stats.check_wrong).sum();
        self.results = [0; 4];
        self.check_results = [0; 4];
        self.check_wrong_results = [0; 4];
        for s in &self.slots {
            for r in 0..4 {
                self.results[r] += s.stats.results[r];
                self.check_results[r] += s.stats.check_results[r];
                self.check_wrong_results[r] += s.stats.check_wrong_results[r];
            }
        }
        self.batch.len()
    }

    pub fn inputs(&self) -> &[f32] {
        &self.inputs
    }

    /// Input planes per position.
    pub fn planes(&self) -> usize {
        input_planes(&self.cfg)
    }

    /// The network's outputs for the batch: policy logits (batch ×
    /// `NUM_ACTIONS`) and values in [-1, 1] for the side to move.
    pub fn submit(&mut self, logits: &[f32], values: &[f32]) {
        assert_eq!(logits.len(), self.batch.len() * NUM_ACTIONS);
        assert_eq!(values.len(), self.batch.len());
        // Hand each waiting slot its row, in parallel.
        let mut rows: Vec<Option<usize>> = vec![None; self.slots.len()];
        for (b, &i) in self.batch.iter().enumerate() {
            rows[i] = Some(b);
        }
        let chunk = self.slots.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            for (part, prow) in self.slots.chunks_mut(chunk).zip(rows.chunks(chunk)) {
                scope.spawn(move || {
                    for (slot, row) in part.iter_mut().zip(prow) {
                        if let Some(b) = *row {
                            slot.submit(&logits[b * NUM_ACTIONS..(b + 1) * NUM_ACTIONS], values[b]);
                        }
                    }
                });
            }
        });
        self.evals += self.batch.len() as u64;
        self.batch.clear();
    }

    pub fn take_records(&mut self) -> Vec<Record> {
        std::mem::take(&mut self.records)
    }
}

/// Input planes for a configuration's positions.
pub fn input_planes(cfg: &SelfPlayConfig) -> usize {
    planes(cfg.single) + if cfg.features { clew_core::encode::FEATURE_PLANES } else { 0 }
}

/// `table[a]` is the index of action `a` mirrored east to west.
pub fn mirror_table() -> &'static [u16] {
    static TABLE: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..NUM_ACTIONS).map(|i| Action::from_index(i).unwrap().mirrored().index() as u16).collect()
    })
}
