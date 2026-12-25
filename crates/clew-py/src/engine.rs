//! The playing engine for the AEI front end in Python: [`Player`] with the
//! network as a Python callable.

use clew_search::player::{Evaluator, Player};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(unsendable)]
pub struct Engine {
    player: Player,
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `evaluate(planes)` takes float32 (n, planes, 8, 8) and returns (logits
/// float32 (n, NUM_ACTIONS), values float32 (n,) in [-1, 1]), and may add
/// the turns left in the game, float32 (n,), as a third.
struct PyEvaluator<'a, 'py> {
    py: Python<'py>,
    evaluate: &'a Bound<'py, PyAny>,
    /// The Python error behind a failed call, to raise as it is.
    error: Option<PyErr>,
}

impl PyEvaluator<'_, '_> {
    fn call(
        &mut self,
        input: &[f32],
        n: usize,
        planes: usize,
        logits: &mut Vec<f32>,
        values: &mut Vec<f32>,
        turns: &mut Vec<f32>,
    ) -> PyResult<()> {
        let arr = PyArray1::from_slice(self.py, input).reshape([n, planes, 8, 8])?;
        let out = self.evaluate.call1((arr,))?;
        turns.clear();
        let (l, v) = if out.len()? == 3 {
            let (l, v, t): (PyReadonlyArray2<f32>, PyReadonlyArray1<f32>, PyReadonlyArray1<f32>) =
                out.extract()?;
            turns.extend_from_slice(t.as_slice().map_err(err)?);
            (l, v)
        } else {
            out.extract::<(PyReadonlyArray2<f32>, PyReadonlyArray1<f32>)>()?
        };
        logits.clear();
        logits.extend_from_slice(l.as_slice().map_err(err)?);
        values.clear();
        values.extend_from_slice(v.as_slice().map_err(err)?);
        Ok(())
    }
}

impl Evaluator for PyEvaluator<'_, '_> {
    fn evaluate(
        &mut self,
        input: &[f32],
        n: usize,
        planes: usize,
        logits: &mut Vec<f32>,
        values: &mut Vec<f32>,
        turns: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.call(input, n, planes, logits, values, turns).map_err(|e| {
            let text = e.to_string();
            self.error = Some(e);
            text
        })
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (seed = 1))]
    fn new(seed: u64) -> Engine {
        Engine { player: Player::new(seed) }
    }

    fn set_features(&mut self, features: bool) {
        self.player.set_features(features);
    }

    fn set_single(&mut self, single: bool) {
        self.player.set_single(single);
    }

    fn new_game(&mut self) {
        self.player.new_game();
    }

    /// The turns-left utility's size: what PUCT adds a turn sooner in
    /// positions already won or lost, with a net that gives turns left.
    /// 0 turns it off.
    fn set_turns_slope(&mut self, slope: f32) {
        self.player.cfg.turns_slope = slope;
    }

    /// Sets `c_puct` or one of dynamic cPUCT's settings (`c_puct_log`,
    /// `c_puct_base`, `stdev_scale`, `stdev_prior`, `stdev_prior_weight`).
    fn set_exploration(&mut self, name: &str, value: f32) -> PyResult<()> {
        let positive = matches!(name, "c_puct_base" | "stdev_prior");
        if !value.is_finite() || value < 0.0 || (positive && value == 0.0) {
            return Err(PyValueError::new_err(format!("{name}: out of range: {value}")));
        }
        let cfg = &mut self.player.cfg;
        match name {
            "c_puct" => cfg.c_puct = value,
            "c_puct_log" => cfg.c_puct_log = value,
            "c_puct_base" => cfg.c_puct_base = value,
            "stdev_scale" => cfg.stdev_scale = value,
            "stdev_prior" => cfg.stdev_prior = value,
            "stdev_prior_weight" => cfg.stdev_prior_weight = value,
            _ => return Err(PyValueError::new_err(format!("unknown setting: {name}"))),
        }
        Ok(())
    }

    /// Sample setups from the search's visits at this temperature (0.3 by
    /// default); 0 plays the most visited.
    fn set_setup_temp(&mut self, temp: f64) {
        self.player.setup_temp = temp;
    }

    /// Sample each step of a move from the search's visits at this
    /// temperature (0, the default, plays the most visited).
    fn set_move_temp(&mut self, temp: f64) {
        self.player.move_temp = temp;
    }

    /// Search a move's whole turn from one root (`search_turn`'s `visits`
    /// then counts for the turn; on by default) instead of a decision at
    /// a time.
    fn set_whole_turn(&mut self, on: bool) {
        self.player.whole_turn = on;
    }

    /// The same for a setup (`setup_visits` for the whole setup; on by
    /// default).
    fn set_whole_setup(&mut self, on: bool) {
        self.player.whole_setup = on;
    }

    /// Stop a timed whole-turn search once the turn can't change in this
    /// share of the playouts its time allows (`Player::early_stop`; 0,
    /// the default, is off).
    fn set_early_stop(&mut self, share: f64) {
        self.player.early_stop = share;
    }

    /// AEI's `setposition`: side `g` or `s` and a short board (`[...]`).
    fn set_position(&mut self, side: &str, board: &str) -> PyResult<()> {
        self.player.set_position(side, board).map_err(err)
    }

    /// AEI's `makemove`: a setup or a turn in notation.
    fn make_move(&mut self, text: &str) -> PyResult<()> {
        self.player.make_move(text).map_err(err)
    }

    /// The last search root's edges: (action, visits, prior, value from the
    /// root's view or None), most visited first.
    fn root_edges(&self) -> Vec<(String, u32, f32, Option<f32>)> {
        self.player.root_edges()
    }

    /// Forgets the search tree (for testing reuse).
    fn clear_tree(&mut self) {
        self.player.clear_tree();
    }

    fn side_to_move(&self) -> &'static str {
        self.player.side_to_move()
    }

    /// Whether the next turn is a setup.
    fn in_setup(&self) -> bool {
        self.player.in_setup()
    }

    /// Searches the turn (or setup), from one root or a decision at a time
    /// (`set_whole_turn`, `set_whole_setup`), and returns (notation, root
    /// value, total playouts).
    /// `evaluate(planes)` takes float32 (n, planes, 8, 8) and returns
    /// (logits float32 (n, NUM_ACTIONS), values float32 (n,) in [-1, 1])
    /// and optionally the turns left in the game, float32 (n,), as a third;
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
        let mut net = PyEvaluator { py, evaluate: &evaluate, error: None };
        match self.player.search_turn(&mut net, visits, seconds, setup_visits, batch) {
            Ok(r) => Ok((r.notation, r.value, r.playouts)),
            Err(e) => Err(net.error.take().unwrap_or_else(|| err(e))),
        }
    }

    /// Ponders: searches the opponent's turn (with `evaluate` as in
    /// `search_turn`) until `stop()` is true or `max_visits` playouts, so
    /// the tree the next `search_turn` starts from has them. `stop` is
    /// called before each batch. Does nothing in a setup or at the game's
    /// end. Returns (playouts, network evaluations).
    #[pyo3(signature = (evaluate, stop, max_visits, batch = 16))]
    fn ponder(
        &mut self,
        py: Python<'_>,
        evaluate: Bound<'_, PyAny>,
        stop: Bound<'_, PyAny>,
        max_visits: u32,
        batch: u32,
    ) -> PyResult<(u64, u64)> {
        let mut net = PyEvaluator { py, evaluate: &evaluate, error: None };
        let mut stop_error = None;
        let mut should_stop = || match stop.call0().and_then(|v| v.is_truthy()) {
            Ok(v) => v,
            Err(e) => {
                stop_error = Some(e);
                true
            }
        };
        let result = self.player.ponder(&mut net, max_visits, batch, &mut should_stop);
        if let Some(e) = stop_error {
            return Err(e);
        }
        result.map_err(|e| net.error.take().unwrap_or_else(|| err(e)))
    }
}
