//! Python bindings: the self-play driver, the input encoder over stored
//! records, and the constants the network needs.
//!
//! Records cross into Python as a dict of NumPy arrays (see
//! [`records_to_dict`]); the encoder turns their stored states back into
//! input planes, so training and self-play share one encoder.

mod concepts;

use clew_core::board::{Board, NKINDS};
use clew_core::encode::{NUM_PLANES, encode};
use clew_core::state::{Phase, State};
use clew_core::{Action, NUM_ACTIONS};
use clew_search::mcts::SearchConfig;
use clew_search::record::Record;
use clew_search::selfplay::{SelfPlay as Inner, SelfPlayConfig, mirror_table as mirror};
use howdah_arimaa::Color;
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod engine;

/// Meta columns: steps left, setup placements (255 when moving), repeated,
/// side (0 gold, 1 silver), reason.
const META: usize = 8;

fn board_words(b: &Board) -> [u64; 12] {
    let mut w = [0u64; 12];
    for c in 0..2 {
        for k in 0..NKINDS {
            w[c * NKINDS + k] = b.bb[c][k];
        }
    }
    w
}

fn board_from_words(w: &[u64]) -> Board {
    let mut b = Board::empty();
    for c in 0..2 {
        for k in 0..NKINDS {
            b.bb[c][k] = w[c * NKINDS + k];
            b.occ[c] |= w[c * NKINDS + k];
        }
    }
    b.hash = b.compute_hash();
    b
}

fn state_from_row(boards: &[u64], meta: &[u8], turn: u32, single: bool) -> State {
    let mut s = State::new();
    s.board = board_from_words(&boards[0..12]);
    s.start = board_from_words(&boards[12..24]);
    s.prev = [board_from_words(&boards[24..36]), board_from_words(&boards[36..48])];
    s.steps_left = meta[0];
    s.phase = if meta[1] == 255 { Phase::Move } else { Phase::Setup { placed: meta[1] } };
    s.side = if meta[3] == 0 { Color::Gold } else { Color::Silver };
    s.turn = turn;
    s.single = single;
    s.push_to = meta[5];
    s.pull_from = meta[6];
    s.push_kind = meta[7] >> 4;
    s.pull_kind = meta[7] & 15;
    s
}

fn records_to_dict<'py>(py: Python<'py>, recs: &[Record]) -> PyResult<Bound<'py, PyDict>> {
    let m = recs.len();
    let p = recs.iter().map(|r| r.policy.len()).max().unwrap_or(1).max(1);
    let mut boards = Array3::<u64>::zeros((m, 4, 12));
    let mut meta = Array2::<u8>::zeros((m, META));
    let mut turn = Array1::<u32>::zeros(m);
    let mut pidx = Array2::<i16>::from_elem((m, p), -1);
    let mut pval = Array2::<f32>::zeros((m, p));
    let mut root_q = Array1::<f32>::zeros(m);
    let mut z = Array1::<f32>::zeros(m);
    let mut stv = Array2::<f32>::zeros((m, 3));
    let mut turns_left = Array1::<f32>::zeros(m);
    let mut future = Array2::<u64>::zeros((m, 12));
    let mut final_board = Array2::<u64>::zeros((m, 12));
    let mut losses = Array2::<u8>::zeros((m, 12));
    let mut opp = Array1::<i32>::zeros(m);
    let mut weight = Array1::<f32>::zeros(m);
    for (i, r) in recs.iter().enumerate() {
        let s = &r.state;
        for (j, b) in [s.board, s.start, s.prev[0], s.prev[1]].iter().enumerate() {
            for (k, w) in board_words(b).iter().enumerate() {
                boards[[i, j, k]] = *w;
            }
        }
        meta[[i, 0]] = s.steps_left;
        meta[[i, 1]] = match s.phase {
            Phase::Setup { placed } => placed,
            Phase::Move => 255,
        };
        meta[[i, 2]] = r.repeated as u8;
        meta[[i, 3]] = s.side.index() as u8;
        meta[[i, 4]] = r.reason;
        meta[[i, 5]] = s.push_to;
        meta[[i, 6]] = s.pull_from;
        meta[[i, 7]] = s.push_kind << 4 | s.pull_kind;
        turn[i] = s.turn;
        for (j, &(a, v)) in r.policy.iter().enumerate() {
            pidx[[i, j]] = a as i16;
            pval[[i, j]] = v;
        }
        root_q[i] = r.root_q;
        z[i] = r.z;
        for h in 0..3 {
            stv[[i, h]] = r.stv[h];
        }
        turns_left[i] = r.turns_left;
        for (k, w) in board_words(&r.future).iter().enumerate() {
            future[[i, k]] = *w;
        }
        for (k, w) in board_words(&r.final_board).iter().enumerate() {
            final_board[[i, k]] = *w;
        }
        for k in 0..12 {
            losses[[i, k]] = r.losses[k];
        }
        opp[i] = r.opp_action;
        weight[i] = r.weight;
    }
    let d = PyDict::new(py);
    d.set_item("boards", boards.into_pyarray(py))?;
    d.set_item("meta", meta.into_pyarray(py))?;
    d.set_item("turn", turn.into_pyarray(py))?;
    d.set_item("policy_idx", pidx.into_pyarray(py))?;
    d.set_item("policy_p", pval.into_pyarray(py))?;
    d.set_item("root_q", root_q.into_pyarray(py))?;
    d.set_item("z", z.into_pyarray(py))?;
    d.set_item("stv", stv.into_pyarray(py))?;
    d.set_item("turns_left", turns_left.into_pyarray(py))?;
    d.set_item("future", future.into_pyarray(py))?;
    d.set_item("final", final_board.into_pyarray(py))?;
    d.set_item("losses", losses.into_pyarray(py))?;
    d.set_item("opp_action", opp.into_pyarray(py))?;
    d.set_item("weight", weight.into_pyarray(py))?;
    Ok(d)
}

/// Many self-play games at once; see clew_search::selfplay.
#[pyclass(unsendable)]
struct SelfPlay {
    inner: Inner,
}

#[pymethods]
impl SelfPlay {
    #[new]
    #[pyo3(signature = (
        games = 256, full_visits = 400, fast_visits = 80, full_fraction = 0.25, turn_cap = 300, cap_score = false,
        temp_start = 0.8, temp_end = 0.2, temp_halflife = 8.0, temp_setup = 1.0, temp_midturn = 0.1, gumbel_midturn_noise = 1.0,
        random_mirror = true, single = false, features = false,
        whole_turn = false, turn_visits_mult = 3.0, turn_finish_share = 0.25,
        resign_threshold = 0.0, resign_turns = 2, resign_check = 0.1,
        c_puct = 1.1, fpu_reduction = 0.2, root_fpu_reduction = 0.0, dirichlet_total_alpha = 10.0,
        noise_fraction = 0.25, root_policy_temp = 1.1, forced_k = 2.0, max_nodes = 5000,
        gumbel = false, gumbel_m = 16, c_visit = 50.0, c_scale = 0.1, prove_wins = true, seed = 1,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        games: usize,
        full_visits: u32,
        fast_visits: u32,
        full_fraction: f64,
        turn_cap: u32,
        cap_score: bool,
        temp_start: f64,
        temp_end: f64,
        temp_halflife: f64,
        temp_setup: f64,
        temp_midturn: f64,
        gumbel_midturn_noise: f32,
        random_mirror: bool,
        single: bool,
        features: bool,
        whole_turn: bool,
        turn_visits_mult: f64,
        turn_finish_share: f64,
        resign_threshold: f32,
        resign_turns: u32,
        resign_check: f64,
        c_puct: f32,
        fpu_reduction: f32,
        root_fpu_reduction: f32,
        dirichlet_total_alpha: f64,
        noise_fraction: f32,
        root_policy_temp: f32,
        forced_k: f32,
        max_nodes: usize,
        gumbel: bool,
        gumbel_m: usize,
        c_visit: f32,
        c_scale: f32,
        prove_wins: bool,
        seed: u64,
    ) -> SelfPlay {
        let search = SearchConfig {
            c_puct,
            fpu_reduction,
            root_fpu_reduction,
            dirichlet_total_alpha,
            noise_fraction,
            root_policy_temp,
            forced_k,
            max_nodes,
            gumbel,
            gumbel_m,
            c_visit,
            c_scale,
            prove_wins,
            ..SearchConfig::default()
        };
        let cfg = SelfPlayConfig {
            games,
            search,
            full_visits,
            fast_visits,
            full_fraction,
            turn_cap,
            cap_score,
            temp_start,
            temp_end,
            temp_halflife,
            temp_setup,
            temp_midturn,
            gumbel_midturn_noise,
            random_mirror,
            single,
            features,
            whole_turn,
            turn_visits_mult,
            turn_finish_share,
            resign_threshold,
            resign_turns,
            resign_check,
            seed,
        };
        SelfPlay { inner: Inner::new(cfg) }
    }

    /// Runs the games until each needs an evaluation; returns their input
    /// planes, float32 (batch, planes, 8, 8).
    fn fill_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let b = py.detach(|| self.inner.fill_batch());
        let v = self.inner.inputs().to_vec();
        Ok(PyArray1::from_vec(py, v).reshape([b, self.inner.planes(), 8, 8])?.into_any())
    }

    /// Gives back the network's policy logits (batch, NUM_ACTIONS) and
    /// values (batch,) in [-1, 1].
    fn submit(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let l = logits.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let v = values.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
        if l.len() != v.len() * NUM_ACTIONS {
            return Err(PyValueError::new_err("logits and values don't match the batch"));
        }
        let (l, v) = (l.to_vec(), v.to_vec());
        py.detach(|| self.inner.submit(&l, &v));
        Ok(())
    }

    /// Records of the games finished since the last call, as arrays.
    fn take_records<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let recs = self.inner.take_records();
        records_to_dict(py, &recs)
    }

    /// Counters: games finished, evaluations, decisions, results by reason
    /// (goal, elimination, immobilization, cap), turns played, games
    /// resigned, check games a side would have resigned (and of those, the
    /// ones it didn't lose), and both of those by reason as `results`.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("games", self.inner.games_finished)?;
        d.set_item("evals", self.inner.evals)?;
        d.set_item("decisions", self.inner.decisions)?;
        d.set_item("results", self.inner.results.to_vec())?;
        d.set_item("turns", self.inner.game_turns)?;
        d.set_item("resigned", self.inner.resigned)?;
        d.set_item("check_resigns", self.inner.check_resigns)?;
        d.set_item("check_wrong", self.inner.check_wrong)?;
        d.set_item("check_results", self.inner.check_results.to_vec())?;
        d.set_item("check_wrong_results", self.inner.check_wrong_results.to_vec())?;
        Ok(d)
    }
}

/// Games between two nets with fixed visits per decision; see
/// clew_search::arena.
#[pyclass(unsendable)]
struct Arena {
    inner: clew_search::arena::Arena,
}

#[pymethods]
impl Arena {
    #[new]
    #[pyo3(signature = (
        games, visits0, visits1, parallel = 128, turn_cap = 300, setup_temp = 1.0, gumbel = false,
        single0 = false, single1 = false, features0 = false, features1 = false, seed = 1,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        games: usize,
        visits0: u32,
        visits1: u32,
        parallel: usize,
        turn_cap: u32,
        setup_temp: f64,
        gumbel: bool,
        single0: bool,
        single1: bool,
        features0: bool,
        features1: bool,
        seed: u64,
    ) -> Arena {
        let cfg = clew_search::arena::ArenaConfig {
            parallel,
            games,
            visits: [visits0, visits1],
            turn_cap,
            setup_temp,
            search: SearchConfig { gumbel, ..SearchConfig::default() },
            single: [single0, single1],
            features: [features0, features1],
            seed,
        };
        Arena { inner: clew_search::arena::Arena::new(cfg) }
    }

    fn done(&self) -> bool {
        self.inner.done()
    }

    /// Advances the games; returns the batch sizes for players 0 and 1.
    fn fill_batches(&mut self, py: Python<'_>) -> (usize, usize) {
        let [a, b] = py.detach(|| self.inner.fill_batches());
        (a, b)
    }

    /// Player `player`'s input planes, float32 (batch, planes, 8, 8).
    fn inputs<'py>(&self, py: Python<'py>, player: usize) -> PyResult<Bound<'py, PyAny>> {
        let v = self.inner.inputs(player).to_vec();
        let feats = if self.inner.cfg.features[player] { clew_core::encode::FEATURE_PLANES } else { 0 };
        let planes = clew_core::encode::planes(self.inner.cfg.single[player]) + feats;
        let n = v.len() / (planes * 64);
        Ok(PyArray1::from_vec(py, v).reshape([n, planes, 8, 8])?.into_any())
    }

    fn submit(
        &mut self,
        player: usize,
        logits: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let l = logits.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let v = values.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.submit(player, l, v);
        Ok(())
    }

    /// Finished games as (index, gold player, winner player or None,
    /// reason, turns, record).
    fn take_results(&mut self) -> Vec<(usize, usize, Option<usize>, String, u32, String)> {
        self.inner
            .take_results()
            .into_iter()
            .map(|r| (r.index, r.gold, r.winner, format!("{:?}", r.reason), r.turns, r.record))
            .collect()
    }
}

/// Input planes for stored states: boards uint64 (n, 4, 12), meta uint8
/// (n, 8), turn uint32 (n,), mirror bool (n,), and whether the records are
/// single-step mode's. Returns float32 (n, planes, 8, 8).
#[pyfunction]
#[pyo3(signature = (boards, meta, turn, mirror, single = false, features = false))]
fn encode_states<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray3<u64>,
    meta: PyReadonlyArray2<u8>,
    turn: PyReadonlyArray1<u32>,
    mirror: PyReadonlyArray1<bool>,
    single: bool,
    features: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let b = boards.as_array();
    let m = meta.as_array();
    let t = turn.as_array();
    let mi = mirror.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 4 || b.shape()[2] != 12 || m.shape() != [n, META] || t.len() != n || mi.len() != n {
        return Err(PyValueError::new_err("array shapes don't match"));
    }
    let feats = if features { clew_core::encode::FEATURE_PLANES } else { 0 };
    let size = (clew_core::encode::planes(single) + feats) * 64;
    let mut out = vec![0f32; n * size];
    for i in 0..n {
        let words: Vec<u64> = b.slice(numpy::ndarray::s![i, .., ..]).iter().copied().collect();
        let row: Vec<u8> = m.row(i).to_vec();
        let mut s = state_from_row(&words, &row, t[i], single);
        s.features = features;
        let mir = mi[i] && !s.is_setup();
        encode(&s, row[2] != 0, mir, &mut out[i * size..(i + 1) * size]);
    }
    Ok(PyArray1::from_vec(py, out).reshape([n, size / 64, 8, 8])?.into_any())
}

/// Whether the side to move can put a rabbit on its goal within `steps`
/// (a search over its own actions, cut off once no rabbit is near enough).
fn can_goal(board: &Board, steps: u8) -> bool {
    use clew_core::action::{for_each_move, our_goal};
    if our_goal(board) {
        return true;
    }
    if steps == 0 {
        return false;
    }
    // A rabbit needs a step per rank: on rank r (0-based) it needs 7 - r.
    let near = !0u64 << (8 * (7 - steps.min(7) as u32));
    if board.bb[0][0] & near == 0 {
        return false;
    }
    let mut found = false;
    for_each_move(board, steps, |a, after| {
        if !found && can_goal(after, steps - a.steps()) {
            found = true;
        }
    });
    found
}

fn count_actions(board: &Board, steps: u8) -> u32 {
    let mut n = 0;
    clew_core::action::for_each_move(board, steps, |_, _| n += 1);
    n
}

/// Rules-derived targets for probing a net's activations (stored states as
/// for `encode_states`, movement phase only): whether the side to move can
/// reach its goal this turn, whether the opponent could at the start of
/// its next turn on the board as it stands, and how many actions (steps,
/// pushes and pulls) each side has: the side to move with its steps left,
/// the opponent with 4. Returns (goal_us, goal_them) bool and (mob_us,
/// mob_them) int32 arrays, each (n,).
#[pyfunction]
fn probe_targets<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray3<u64>,
    meta: PyReadonlyArray2<u8>,
    turn: PyReadonlyArray1<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let b = boards.as_array();
    let m = meta.as_array();
    let t = turn.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 4 || b.shape()[2] != 12 || m.shape() != [n, META] || t.len() != n {
        return Err(PyValueError::new_err("array shapes don't match"));
    }
    let mut goal = [Array1::<bool>::from_elem(n, false), Array1::<bool>::from_elem(n, false)];
    let mut mob = [Array1::<i32>::zeros(n), Array1::<i32>::zeros(n)];
    for i in 0..n {
        let words: Vec<u64> = b.slice(numpy::ndarray::s![i, .., ..]).iter().copied().collect();
        let row: Vec<u8> = m.row(i).to_vec();
        let s = state_from_row(&words, &row, t[i], false);
        if s.is_setup() {
            continue;
        }
        let flipped = s.board.flipped();
        goal[0][i] = can_goal(&s.board, s.steps_left);
        goal[1][i] = can_goal(&flipped, 4);
        mob[0][i] = count_actions(&s.board, s.steps_left) as i32;
        mob[1][i] = count_actions(&flipped, 4) as i32;
    }
    let [g0, g1] = goal;
    let [m0, m1] = mob;
    Ok((g0.into_pyarray(py), g1.into_pyarray(py), m0.into_pyarray(py), m1.into_pyarray(py))
        .into_pyobject(py)?
        .into_any())
}

/// The legal actions of stored states (as for `encode_states`, no
/// repetition history), as bool (n, NUM_ACTIONS).
#[pyfunction]
fn legal_mask<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray3<u64>,
    meta: PyReadonlyArray2<u8>,
    turn: PyReadonlyArray1<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let b = boards.as_array();
    let m = meta.as_array();
    let t = turn.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 4 || b.shape()[2] != 12 || m.shape() != [n, META] || t.len() != n {
        return Err(PyValueError::new_err("array shapes don't match"));
    }
    let mut out = Array2::<bool>::from_elem((n, NUM_ACTIONS), false);
    for i in 0..n {
        let words: Vec<u64> = b.slice(numpy::ndarray::s![i, .., ..]).iter().copied().collect();
        let row: Vec<u8> = m.row(i).to_vec();
        let s = state_from_row(&words, &row, t[i], false);
        s.for_each_legal(&clew_core::state::NoRepetitions, |a, _| out[[i, a.index()]] = true);
    }
    Ok(out.into_pyarray(py).into_any())
}

/// Strategic concept labels for stored states (as for `encode_states`;
/// see `concepts.rs` for the definitions), as a dict of uint8 (n, 64)
/// arrays in each state's own frame (`hostage`, `holder`, `defender`,
/// `framed`, `pinned`, `framer`, `blockade`, `blockader`, `moves_now`,
/// `confinement`, `escape`, `reach`, `tied`) and int8 (n, 2)
/// `strongest_free` (kind, or -1, for the side to move and the other).
/// `strict` adds the rescue search for the strict hostage tier. Setup
/// states get zeros.
#[pyfunction]
#[pyo3(signature = (boards, meta, turn, strict = true, threads = 4))]
fn concept_labels<'py>(
    py: Python<'py>,
    boards: PyReadonlyArray3<u64>,
    meta: PyReadonlyArray2<u8>,
    turn: PyReadonlyArray1<u32>,
    strict: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let b = boards.as_array();
    let m = meta.as_array();
    let t = turn.as_array();
    let n = b.shape()[0];
    if b.shape()[1] != 4 || b.shape()[2] != 12 || m.shape() != [n, META] || t.len() != n {
        return Err(PyValueError::new_err("array shapes don't match"));
    }
    let states: Vec<Option<Board>> = (0..n)
        .map(|i| {
            let words: Vec<u64> = b.slice(numpy::ndarray::s![i, .., ..]).iter().copied().collect();
            let row: Vec<u8> = m.row(i).to_vec();
            let s = state_from_row(&words, &row, t[i], false);
            (!s.is_setup()).then_some(s.board)
        })
        .collect();
    let threads = threads.clamp(1, 8);
    let chunk = n.div_ceil(threads).max(1);
    let mut out: Vec<concepts::Labels> = vec![concepts::Labels::default(); n];
    std::thread::scope(|sc| {
        for (src, dst) in states.chunks(chunk).zip(out.chunks_mut(chunk)) {
            sc.spawn(move || {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    if let Some(board) = s {
                        *d = concepts::labels(board, strict);
                    }
                }
            });
        }
    });
    let dict = PyDict::new(py);
    macro_rules! plane {
        ($name:ident) => {{
            let mut a = Array2::<u8>::zeros((n, 64));
            for (i, l) in out.iter().enumerate() {
                for sq in 0..64 {
                    a[[i, sq]] = l.$name[sq];
                }
            }
            dict.set_item(stringify!($name), a.into_pyarray(py))?;
        }};
    }
    plane!(hostage);
    plane!(holder);
    plane!(defender);
    plane!(framed);
    plane!(pinned);
    plane!(framer);
    plane!(blockade);
    plane!(blockader);
    plane!(moves_now);
    plane!(confinement);
    plane!(escape);
    plane!(reach);
    plane!(tied);
    let mut sf = Array2::<i8>::zeros((n, 2));
    for (i, l) in out.iter().enumerate() {
        sf[[i, 0]] = l.strongest_free[0];
        sf[[i, 1]] = l.strongest_free[1];
    }
    dict.set_item("strongest_free", sf.into_pyarray(py))?;
    Ok(dict)
}

/// `table[a]` is action `a` mirrored east to west (int64, NUM_ACTIONS).
#[pyfunction]
fn mirror_table<'py>(py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
    let v: Vec<i64> = mirror().iter().map(|&x| x as i64).collect();
    PyArray1::from_vec(py, v)
}

/// A readable description of action index `i`.
#[pyfunction]
fn describe_action(i: usize) -> PyResult<String> {
    Action::from_index(i).map(|a| a.describe()).ok_or_else(|| PyValueError::new_err("no such action"))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SelfPlay>()?;
    m.add_class::<Arena>()?;
    m.add_class::<engine::Engine>()?;
    m.add_function(wrap_pyfunction!(encode_states, m)?)?;
    m.add_function(wrap_pyfunction!(mirror_table, m)?)?;
    m.add_function(wrap_pyfunction!(describe_action, m)?)?;
    m.add_function(wrap_pyfunction!(probe_targets, m)?)?;
    m.add_function(wrap_pyfunction!(legal_mask, m)?)?;
    m.add_function(wrap_pyfunction!(concept_labels, m)?)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("NUM_PLANES_SINGLE", clew_core::encode::NUM_PLANES_SINGLE)?;
    m.add("FEATURE_PLANES", clew_core::encode::FEATURE_PLANES)?;
    m.add("MOVE_PLANES", clew_core::action::MOVE_PLANES)?;
    m.add("POLICY_PLANES", clew_core::action::PLANES)?;
    Ok(())
}
