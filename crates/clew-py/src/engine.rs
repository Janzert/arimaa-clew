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
/// float32 (n, NUM_ACTIONS), values float32 (n,) in [-1, 1]).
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
    ) -> PyResult<()> {
        let arr = PyArray1::from_slice(self.py, input).reshape([n, planes, 8, 8])?;
        let out = self.evaluate.call1((arr,))?;
        let (l, v): (PyReadonlyArray2<f32>, PyReadonlyArray1<f32>) = out.extract()?;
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
    ) -> Result<(), String> {
        self.call(input, n, planes, logits, values).map_err(|e| {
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
        let mut net = PyEvaluator { py, evaluate: &evaluate, error: None };
        match self.player.search_turn(&mut net, visits, seconds, setup_visits, batch) {
            Ok(r) => Ok((r.notation, r.value, r.playouts)),
            Err(e) => Err(net.error.take().unwrap_or_else(|| err(e))),
        }
    }
}
