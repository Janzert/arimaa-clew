//! The playing engine's game and search, for the AEI front end in Python.
//!
//! The game is kept in howdah-arimaa (the rules authority, and the parser
//! for moves coming in); before each search it's turned into Clew's state
//! and repetition history. The network is a Python callable.

use std::collections::HashMap;
use std::time::Instant;

use clew_core::convert::{from_position, move_notation, state_from_positions};
use clew_core::encode::{INPUT_SIZE, NUM_PLANES, encode};
use clew_core::state::{Phase, State, repetition_key};
use clew_core::{Action, NUM_ACTIONS, Repetitions};
use clew_search::mcts::{Playout, SearchConfig, Tree};
use clew_search::rng::Rng;
use howdah_arimaa::{Color, Position};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(unsendable)]
pub struct Engine {
    game: howdah_arimaa::Game,
    tree: Tree,
    cfg: SearchConfig,
    rng: Rng,
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

impl Engine {
    /// Clew's state at the current position, with the repetition counts.
    fn clew_state(&self) -> (State, HashMap<u64, u32>) {
        let g = &self.game;
        let abs = g.start_ply() + g.ply_count();
        let pos = g.current_position();
        let mut reps = HashMap::new();
        if abs == 0 {
            return (State::new(), reps);
        }
        if abs == 1 {
            // Silver to set up, gold's pieces placed.
            let mut s = State::new();
            s.board = from_position(pos);
            s.side = Color::Silver;
            s.phase = Phase::Setup { placed: 16 };
            return (s, reps);
        }
        let first = 2usize.saturating_sub(g.start_ply());
        let mut earlier = Vec::new();
        for ply in first..=g.ply_count() {
            let p = g.position_at(ply).unwrap();
            *reps.entry(repetition_key(&from_position(p), p.side_to_move())).or_insert(0) += 1;
            if ply < g.ply_count() {
                earlier.push(p.clone());
            }
        }
        let s = state_from_positions(pos, &earlier, (abs - 2) as u32);
        (s, reps)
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
        }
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

    fn side_to_move(&self) -> &'static str {
        if self.game.current_position().side_to_move() == Color::Gold { "g" } else { "s" }
    }

    /// Searches the whole turn (or setup) one decision at a time and returns
    /// (notation, root value of the first decision, total playouts).
    /// `evaluate(planes)` takes float32 (1, planes, 8, 8) and returns
    /// (logits float32 (NUM_ACTIONS,), value in [-1, 1]).
    #[pyo3(signature = (evaluate, visits, seconds = 0.0, setup_visits = 0))]
    fn search_turn(
        &mut self,
        py: Python<'_>,
        evaluate: Bound<'_, PyAny>,
        visits: u32,
        seconds: f64,
        setup_visits: u32,
    ) -> PyResult<(String, f32, u64)> {
        let (start, reps) = self.clew_state();
        if start.is_terminal() {
            return Err(err("the game is over"));
        }
        let t0 = Instant::now();
        let mut state = start;
        let mut actions: Vec<Action> = Vec::new();
        let mut first_q = None;
        let mut total = 0u64;
        let mut input = vec![0f32; INPUT_SIZE];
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
                match self.tree.playout(&reps, &self.cfg) {
                    Playout::Evaluate(id) => {
                        let s = self.tree.nodes[id as usize].state;
                        let rep = !s.is_setup()
                            && reps.count(repetition_key(&s.start, s.side))
                                >= if s.turn == start.turn { 2 } else { 1 };
                        encode(&s, rep, false, &mut input);
                        let arr = PyArray1::from_vec(py, input.clone()).reshape([1, NUM_PLANES, 8, 8])?;
                        let out = evaluate.call1((arr,))?;
                        let (logits, value): (PyReadonlyArray1<f32>, f32) = out.extract()?;
                        let l = logits.as_slice().map_err(err)?;
                        if l.len() != NUM_ACTIONS {
                            return Err(err("logits have the wrong length"));
                        }
                        self.tree.expand(&reps, l, value);
                    }
                    Playout::Done => {}
                }
                done += 1;
                total += 1;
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
