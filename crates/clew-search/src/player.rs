//! The playing engine's game and search: a game kept in howdah-arimaa,
//! searched one turn at a time with a network behind [`Evaluator`].
//!
//! The game is kept in howdah-arimaa (the rules authority, and the parser
//! for moves coming in); before each search it's turned into Clew's state
//! and repetition history. Both AEI front ends use it: Python's (with a
//! PyTorch net) and the standalone engine's.

use std::collections::HashMap;
use std::time::Instant;

use clew_core::convert::{move_notation, state_from_game};
use clew_core::encode::{FEATURE_PLANES, encode, planes};
use clew_core::state::{Phase, State, repetition_key};
use clew_core::{Action, NUM_ACTIONS, Repetitions};
use howdah_arimaa::{Color, Position};

use crate::mcts::{NONE, SearchConfig, Tree};
use crate::rng::Rng;

/// A network: policy logits and values for a batch of positions.
pub trait Evaluator {
    /// `input` holds `n` positions of `planes` × 8 × 8 float32, row major.
    /// Fills `logits` with `n` × [`NUM_ACTIONS`] raw logits and `values`
    /// with `n` values in [-1, 1] from the side to move's view. A network
    /// that predicts them fills `turns` with the `n` positions' turns left
    /// in the game (each side's turn counts one) and otherwise leaves it
    /// empty.
    fn evaluate(
        &mut self,
        input: &[f32],
        n: usize,
        planes: usize,
        logits: &mut Vec<f32>,
        values: &mut Vec<f32>,
        turns: &mut Vec<f32>,
    ) -> Result<(), String>;
}

/// One searched turn.
#[derive(Clone, Debug)]
pub struct TurnResult {
    /// The turn (or setup) in notation.
    pub notation: String,
    /// The root value of the turn's first decision, from the mover's view.
    pub value: f32,
    /// Playouts over the whole turn.
    pub playouts: u64,
    /// Positions sent to the network.
    pub evals: u64,
}

/// A root edge after a search: action, visits, prior, and value from the
/// root's view (None when unvisited).
pub type RootEdge = (String, u32, f32, Option<f32>);

pub struct Player {
    game: howdah_arimaa::Game,
    tree: Tree,
    pub cfg: SearchConfig,
    rng: Rng,
    /// Search single steps (for nets trained that way, experiment E3).
    single: bool,
    /// Give the net the rules-derived features (experiment E10).
    features: bool,
    input: Vec<f32>,
    logits: Vec<f32>,
    values: Vec<f32>,
    turns: Vec<f32>,
}

/// The turns-left utility's size for play: PUCT adds this much a turn
/// sooner, in positions already won or lost (see [`SearchConfig`]).
pub const TURNS_SLOPE: f32 = 0.01;

impl Player {
    pub fn new(seed: u64) -> Player {
        Player {
            game: howdah_arimaa::Game::new(),
            tree: Tree::new(),
            cfg: SearchConfig { turns_slope: TURNS_SLOPE, ..SearchConfig::default() },
            rng: Rng::new(seed),
            single: false,
            features: false,
            input: Vec::new(),
            logits: Vec::new(),
            values: Vec::new(),
            turns: Vec::new(),
        }
    }

    /// Clew's state at the current position, with the repetition counts.
    fn clew_state(&self) -> (State, HashMap<u64, u32>) {
        state_from_game(&self.game)
    }

    /// Input planes a position takes in this mode.
    pub fn input_planes(&self) -> usize {
        planes(self.single) + if self.features { FEATURE_PLANES } else { 0 }
    }

    pub fn set_features(&mut self, features: bool) {
        self.features = features;
    }

    pub fn set_single(&mut self, single: bool) {
        self.single = single;
        self.tree = Tree::new();
    }

    pub fn new_game(&mut self) {
        self.game = howdah_arimaa::Game::new();
        self.tree = Tree::new();
    }

    /// AEI's `setposition`: side `g` or `s` and a short board (`[...]`).
    pub fn set_position(&mut self, side: &str, board: &str) -> Result<(), String> {
        let color = match side {
            "g" | "w" => Color::Gold,
            "s" | "b" => Color::Silver,
            _ => return Err(format!("bad side {side:?}")),
        };
        let pos = Position::from_short_string(color, board).map_err(|e| e.to_string())?;
        self.game = howdah_arimaa::Game::from_position(pos, 2).map_err(|e| e.to_string())?;
        self.tree = Tree::new();
        Ok(())
    }

    /// AEI's `makemove`: a setup or a turn in notation.
    pub fn make_move(&mut self, text: &str) -> Result<(), String> {
        self.game.play_notation(text).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// The last search root's edges, most visited first.
    pub fn root_edges(&self) -> Vec<RootEdge> {
        if self.tree.root == NONE {
            return Vec::new();
        }
        let root = self.tree.root_node();
        let mut out: Vec<RootEdge> = root
            .edges
            .iter()
            .map(|e| {
                let q = (e.child != NONE).then(|| {
                    let c = &self.tree.nodes[e.child as usize];
                    if e.flips { -c.q } else { c.q }
                });
                (e.action.describe(), e.n, e.prior, q)
            })
            .collect();
        out.sort_by_key(|e| std::cmp::Reverse(e.1));
        out
    }

    /// Forgets the search tree (for testing reuse).
    pub fn clear_tree(&mut self) {
        self.tree = Tree::new();
    }

    /// `g` or `s`.
    pub fn side_to_move(&self) -> &'static str {
        if self.game.current_position().side_to_move() == Color::Gold { "g" } else { "s" }
    }

    /// Searches the whole turn (or setup) one decision at a time: `visits`
    /// playouts a decision (`setup_visits` for setup decisions when not 0),
    /// stopping each decision at its share of `seconds` when that's above
    /// 0. Up to `batch` positions go to the network at once (virtual loss).
    pub fn search_turn(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        visits: u32,
        seconds: f64,
        setup_visits: u32,
        batch: u32,
    ) -> Result<TurnResult, String> {
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if start.is_terminal() {
            return Err("the game is over".into());
        }
        let cfg = &self.cfg;
        let t0 = Instant::now();
        let mut state = start;
        let mut actions: Vec<Action> = Vec::new();
        let mut first_q = None;
        let mut total = 0u64;
        let mut evals = 0u64;
        let size = self.input_planes() * 64;
        while state.side == start.side && !state.is_terminal() {
            let legal = state.legal_actions(&reps);
            if legal.is_empty() {
                return Err("no legal action".into());
            }
            if legal.len() == 1 {
                actions.push(legal[0].0);
                state = legal[0].1;
                continue;
            }
            let budget = if state.is_setup() && setup_visits > 0 { setup_visits } else { visits };
            // Spread what's left of the time over the decisions likely left.
            let left_decisions = match state.phase {
                Phase::Setup { placed } => (16 - placed % 16) as f64,
                Phase::Move => (state.steps_left as f64 * 0.8).max(1.0),
            };
            let deadline = if seconds > 0.0 {
                let elapsed = t0.elapsed().as_secs_f64();
                Some(elapsed + (seconds - elapsed).max(0.0) / left_decisions)
            } else {
                None
            };
            self.tree.set_root(state, &reps, cfg.max_nodes);
            let mut done = 0u32;
            let mut prepared = false;
            loop {
                if !prepared && self.tree.root_node().evaluated {
                    self.tree.prepare_root(cfg, false, &mut self.rng);
                    prepared = true;
                }
                if prepared && (done >= budget || deadline.is_some_and(|d| t0.elapsed().as_secs_f64() >= d)) {
                    break;
                }
                let want = if prepared { (budget - done).clamp(1, batch.max(1)) as usize } else { 1 };
                let (leaves, finished) = self.tree.gather(&reps, cfg, want);
                done += finished;
                total += finished as u64;
                if leaves.is_empty() {
                    continue;
                }
                let k = leaves.len();
                self.input.clear();
                self.input.resize(k * size, 0.0);
                for (j, &id) in leaves.iter().enumerate() {
                    let mut s = self.tree.nodes[id as usize].state;
                    s.features = self.features;
                    let rep = !s.is_setup()
                        && reps.count(repetition_key(&s.start, s.side))
                            >= if s.turn == start.turn { 2 } else { 1 };
                    encode(&s, rep, false, &mut self.input[j * size..(j + 1) * size]);
                }
                self.turns.clear();
                net.evaluate(&self.input, k, size / 64, &mut self.logits, &mut self.values, &mut self.turns)?;
                if self.logits.len() != k * NUM_ACTIONS
                    || self.values.len() != k
                    || !(self.turns.is_empty() || self.turns.len() == k)
                {
                    return Err("the network's outputs don't match the batch".into());
                }
                self.tree.expand_gathered(&reps, &self.logits, &self.values, &self.turns);
                done += k as u32;
                total += k as u64;
                evals += k as u64;
            }
            let root = self.tree.root_node();
            if first_q.is_none() {
                first_q = Some(root.q);
            }
            let best = (0..root.edges.len()).max_by_key(|&j| (root.edges[j].n, -(j as i64))).unwrap();
            let action = root.edges[best].action;
            state = state.play(action, &reps).ok_or("search chose an illegal action")?;
            actions.push(action);
        }
        Ok(TurnResult {
            notation: move_notation(&start, &actions),
            value: first_q.unwrap_or(0.0),
            playouts: total,
            evals,
        })
    }
}
