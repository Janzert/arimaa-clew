//! The playing engine's game and search, for the AEI front end in Python.
//!
//! The game is kept in howdah-arimaa (the rules authority, and the parser
//! for moves coming in); before each search it's turned into Clew's state
//! and repetition history. The network is a Python callable.

use std::collections::HashMap;
use std::time::Instant;

use clew_core::convert::{move_notation, state_from_game};
use clew_core::encode::encode;
use clew_core::state::{Phase, State, repetition_key};
use clew_core::{Action, NUM_ACTIONS, Repetitions};
use clew_search::mcts::{SearchConfig, Tree};
use clew_search::rng::Rng;
use howdah_arimaa::{Color, Position};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(unsendable)]
pub struct Engine {
    game: howdah_arimaa::Game,
    tree: Tree,
    cfg: SearchConfig,
    rng: Rng,
    /// Search single steps (for nets trained that way, experiment E3).
    single: bool,
    /// Give the net the rules-derived features (experiment E10).
    features: bool,
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

impl Engine {
    /// Clew's state at the current position, with the repetition counts.
    fn clew_state(&self) -> (State, HashMap<u64, u32>) {
        state_from_game(&self.game)
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (seed = 1))]
    fn new(seed: u64) -> Engine {
        Engine {
            game: howdah_arimaa::Game::new(),
            tree: Tree::new(),
            cfg: SearchConfig::default(),
            rng: Rng::new(seed),
            single: false,
            features: false,
        }
    }

    fn set_features(&mut self, features: bool) {
        self.features = features;
    }

    fn set_single(&mut self, single: bool) {
        self.single = single;
        self.tree = Tree::new();
    }

    fn new_game(&mut self) {
        self.game = howdah_arimaa::Game::new();
        self.tree = Tree::new();
    }

    /// AEI's `setposition`: side `g` or `s` and a short board (`[...]`).
    fn set_position(&mut self, side: &str, board: &str) -> PyResult<()> {
        let color = match side {
            "g" | "w" => Color::Gold,
            "s" | "b" => Color::Silver,
            _ => return Err(err(format!("bad side {side:?}"))),
        };
        let pos = Position::from_short_string(color, board).map_err(err)?;
        self.game = howdah_arimaa::Game::from_position(pos, 2).map_err(err)?;
        self.tree = Tree::new();
        Ok(())
    }

    /// AEI's `makemove`: a setup or a turn in notation.
    fn make_move(&mut self, text: &str) -> PyResult<()> {
        self.game.play_notation(text).map_err(err)?;
        Ok(())
    }

    /// The last search root's edges: (action, visits, prior, value from the
    /// root's view or None), most visited first.
    fn root_edges(&self) -> Vec<(String, u32, f32, Option<f32>)> {
        if self.tree.root == clew_search::mcts::NONE {
            return Vec::new();
        }
        let root = self.tree.root_node();
        let mut out: Vec<(String, u32, f32, Option<f32>)> = root
            .edges
            .iter()
            .map(|e| {
                let q = (e.child != clew_search::mcts::NONE).then(|| {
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
    fn clear_tree(&mut self) {
        self.tree = Tree::new();
    }

    fn side_to_move(&self) -> &'static str {
        if self.game.current_position().side_to_move() == Color::Gold { "g" } else { "s" }
    }

    /// Searches the whole turn (or setup) one decision at a time and returns
    /// (notation, root value of the first decision, total playouts).
    /// `evaluate(planes)` takes float32 (n, planes, 8, 8) and returns
    /// (logits float32 (n, NUM_ACTIONS), values float32 (n,) in [-1, 1]);
    /// up to `batch` positions go in one call (virtual loss).
    #[pyo3(signature = (evaluate, visits, seconds = 0.0, setup_visits = 0, batch = 16))]
    fn search_turn(
        &mut self,
        py: Python<'_>,
        evaluate: Bound<'_, PyAny>,
        visits: u32,
        seconds: f64,
        setup_visits: u32,
        batch: u32,
    ) -> PyResult<(String, f32, u64)> {
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if start.is_terminal() {
            return Err(err("the game is over"));
        }
        let t0 = Instant::now();
        let mut state = start;
        let mut actions: Vec<Action> = Vec::new();
        let mut first_q = None;
        let mut total = 0u64;
        let mut input = Vec::new();
        while state.side == start.side && !state.is_terminal() {
            let legal = state.legal_actions(&reps);
            if legal.is_empty() {
                return Err(err("no legal action"));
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
            self.tree.set_root(state, &reps, self.cfg.max_nodes);
            let mut done = 0u32;
            let mut prepared = false;
            loop {
                if !prepared && self.tree.root_node().evaluated {
                    self.tree.prepare_root(&self.cfg, false, &mut self.rng);
                    prepared = true;
                }
                if prepared && (done >= budget || deadline.is_some_and(|d| t0.elapsed().as_secs_f64() >= d)) {
                    break;
                }
                let want = if prepared { (budget - done).clamp(1, batch.max(1)) as usize } else { 1 };
                let (leaves, finished) = self.tree.gather(&reps, &self.cfg, want);
                done += finished;
                total += finished as u64;
                if leaves.is_empty() {
                    continue;
                }
                let k = leaves.len();
                let feats = if self.features { clew_core::encode::FEATURE_PLANES } else { 0 };
                let size = (clew_core::encode::planes(self.single) + feats) * 64;
                input.resize(k * size, 0.0);
                for (j, &id) in leaves.iter().enumerate() {
                    let mut s = self.tree.nodes[id as usize].state;
                    s.features = self.features;
                    let rep = !s.is_setup()
                        && reps.count(repetition_key(&s.start, s.side))
                            >= if s.turn == start.turn { 2 } else { 1 };
                    encode(&s, rep, false, &mut input[j * size..(j + 1) * size]);
                }
                let arr = PyArray1::from_vec(py, input.clone()).reshape([k, size / 64, 8, 8])?;
                let out = evaluate.call1((arr,))?;
                let (logits, values): (PyReadonlyArray2<f32>, PyReadonlyArray1<f32>) = out.extract()?;
                let l = logits.as_slice().map_err(err)?;
                let v = values.as_slice().map_err(err)?;
                if l.len() != k * NUM_ACTIONS || v.len() != k {
                    return Err(err("the network's outputs don't match the batch"));
                }
                self.tree.expand_gathered(&reps, l, v);
                done += k as u32;
                total += k as u64;
            }
            let root = self.tree.root_node();
            if first_q.is_none() {
                first_q = Some(root.q);
            }
            let best = (0..root.edges.len()).max_by_key(|&j| (root.edges[j].n, -(j as i64))).unwrap();
            let action = root.edges[best].action;
            state = state.play(action, &reps).ok_or_else(|| err("search chose an illegal action"))?;
            actions.push(action);
        }
        Ok((move_notation(&start, &actions), first_q.unwrap_or(0.0), total))
    }
}
