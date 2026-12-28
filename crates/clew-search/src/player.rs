//! The playing engine's game and search: a game kept in howdah-arimaa,
//! searched one turn at a time with a network behind [`Evaluator`].
//!
//! The game is kept in howdah-arimaa (the rules authority, and the parser
//! for moves coming in); before each search it's turned into Clew's state
//! and repetition history. Both AEI front ends use it: Python's (with a
//! PyTorch net) and the standalone engine's.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use clew_core::convert::{move_notation, state_from_game};
use clew_core::encode::{FEATURE_PLANES, encode, planes};
use clew_core::state::{Phase, State};
use clew_core::{Action, NUM_ACTIONS};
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
    /// Playouts the turn's root already had when the search began, from
    /// earlier searches and pondering.
    pub reused: u32,
}

/// A root edge after a search: action, visits, prior, and value from the
/// root's view (None when unvisited).
pub type RootEdge = (String, u32, f32, Option<f32>);

pub struct Player {
    game: howdah_arimaa::Game,
    tree: Tree,
    pub cfg: SearchConfig,
    rng: Rng,
    /// Setups sampled from the search's visits at this temperature (as
    /// the arena does), to vary otherwise identical games in play tests;
    /// 0 plays the most visited. 0.3 by default.
    pub setup_temp: f64,
    /// Each step of a move sampled from the search's visits at this
    /// temperature ([`Tree::move_weights`]: from the priors when a step's
    /// search visited nothing, never a step proven lost), to vary the
    /// moves of a fixed search; 0, the default, plays the most visited.
    pub move_temp: f64,
    /// Play searches a move's whole turn from one root ([`Player::analyse`]'s
    /// search, bounded by the turn's playouts and time) instead of a
    /// decision at a time. On by default.
    pub whole_turn: bool,
    /// The same for a setup: one search of `setup_visits` playouts for the
    /// whole setup instead of that many a placement. On by default.
    pub whole_setup: bool,
    /// Stopping a timed whole-turn search early (Baier and Winands'
    /// STOP): once no decision of the turn to play could change in the
    /// playouts this share of those the time left allows, the search
    /// stops. A decision's share of what's to come is taken as its share
    /// of the root's visits so far. 1 stops only when nothing could change;
    /// less stops sooner, and may change the turn played. 0, the default,
    /// is off. Setups always search to their time.
    pub early_stop: f64,
    /// Analyses also report the runner-up turn ([`Analysis::runner_up`]).
    /// Off by default: it costs a walk of the turn at each report.
    pub runner_up: bool,
    /// Keep the search tree, unpruned, across games and positions
    /// (`new_game`, `set_position`), so analysing a position again
    /// continues its search, and a position another analysis reached
    /// starts with what that found; `max_visits` then counts the root's
    /// playouts, old and new. Nodes are keyed by the repetition history
    /// ([`State::history`]), so positions only share what holds for both.
    /// For analysing a game position by position. Off by default: the tree
    /// only grows.
    pub keep_tree: bool,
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

/// Dynamic cPUCT's scaling by the spread of the values, for play (see
/// [`SearchConfig`]; self-play searches with a fixed `c_puct`). The prior is
/// about the spread the r026 nets' searches have; an earlier net's may be
/// wider.
pub const STDEV_SCALE: f32 = 0.85;
pub const STDEV_PRIOR: f32 = 0.13;

impl Player {
    pub fn new(seed: u64) -> Player {
        Player {
            game: howdah_arimaa::Game::new(),
            tree: Tree::new(),
            cfg: SearchConfig {
                turns_slope: TURNS_SLOPE,
                stdev_scale: STDEV_SCALE,
                stdev_prior: STDEV_PRIOR,
                ..SearchConfig::default()
            },
            rng: Rng::new(seed),
            setup_temp: 0.3,
            move_temp: 0.0,
            whole_turn: true,
            whole_setup: true,
            early_stop: 0.0,
            runner_up: false,
            keep_tree: false,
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
        if !self.keep_tree {
            self.tree = Tree::new();
        }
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
        if !self.keep_tree {
            self.tree = Tree::new();
        }
        Ok(())
    }

    /// AEI's `makemove`: a setup or a turn in notation.
    pub fn make_move(&mut self, text: &str) -> Result<(), String> {
        self.game.play_notation(text).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// The search tree, for measuring it.
    pub fn tree(&self) -> &Tree {
        &self.tree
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

    /// The search tree's bytes, its memory prunes so far, and the last
    /// prune's visit cutoff.
    pub fn tree_memory(&self) -> (usize, u32, u32) {
        (self.tree.bytes(), self.tree.shrinks, self.tree.shrink_cutoff)
    }

    /// Forgets the search tree (for testing reuse).
    pub fn clear_tree(&mut self) {
        self.tree = Tree::new();
    }

    /// `g` or `s`.
    pub fn side_to_move(&self) -> &'static str {
        if self.game.current_position().side_to_move() == Color::Gold { "g" } else { "s" }
    }

    /// Whether the game is in its setup.
    pub fn in_setup(&self) -> bool {
        self.clew_state().0.is_setup()
    }

    /// Searches the turn (or setup), from one root ([`Player::whole_turn`],
    /// [`Player::whole_setup`]; see [`Player::search_turn_until`]) or one
    /// decision at a time: `visits` playouts a decision (`setup_visits`
    /// for setup decisions when not 0),
    /// stopping each decision at its share of `seconds` when that's above
    /// 0 (not a setup decision when `setup_visits` is set). Up to `batch` positions go to the network at once (virtual loss).
    pub fn search_turn(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        visits: u32,
        seconds: f64,
        setup_visits: u32,
        batch: u32,
    ) -> Result<TurnResult, String> {
        self.search_turn_until(net, visits, seconds, setup_visits, batch, &mut || false)
    }

    /// [`Player::search_turn`], asking `stop` between batches: once it
    /// says to stop, the turn is finished with at most [`FINISH_VISITS`]
    /// playouts a decision (AEI's `stop`, "move now").
    ///
    /// With [`Player::whole_turn`] a move is one search from the turn's
    /// root instead, of `visits` playouts in all, stopping at `seconds`
    /// when that's above 0, or at `stop`; the turn played is its most
    /// visited path ([`Player::analyse`]). [`Player::whole_setup`] does the
    /// same for a setup with `setup_visits` (when not 0) in all, also
    /// stopping at `seconds`, and samples each placement at `setup_temp`.
    /// A setup a placement at a time spreads `seconds` over the
    /// placements left, as a move does over its steps. AEI's time options
    /// give only the move time, and a setup often gets more (a minute on
    /// arimaa.com, the setup minimum in matches), so this is on the safe
    /// side: a slow machine plays a shallower setup instead of losing on
    /// time.
    pub fn search_turn_until(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        visits: u32,
        seconds: f64,
        setup_visits: u32,
        batch: u32,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<TurnResult, String> {
        let setup = self.in_setup();
        if if setup { self.whole_setup } else { self.whole_turn } {
            let by_setup_visits = setup && setup_visits > 0;
            let budget = if by_setup_visits { setup_visits } else { visits };
            let t0 = Instant::now();
            let mut control = || {
                if stop() || (seconds > 0.0 && t0.elapsed().as_secs_f64() >= seconds) {
                    Control::Stop
                } else {
                    Control::Continue
                }
            };
            let early = (!setup && seconds > 0.0 && self.early_stop > 0.0).then_some(seconds);
            return self.analyse_by(net, budget, setup_visits, batch, early, true, &mut control, &mut |_| {});
        }
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if start.is_terminal() {
            return Err("the game is over".into());
        }
        let t0 = Instant::now();
        let mut state = start;
        let mut actions: Vec<Action> = Vec::new();
        let mut first_q = None;
        let mut total = 0u64;
        let mut evals = 0u64;
        let mut stopped = false;
        let mut reused = 0;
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
            let mut budget = if state.is_setup() && setup_visits > 0 { setup_visits } else { visits };
            if stopped {
                budget = budget.min(FINISH_VISITS);
            }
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
            if actions.is_empty() {
                reused = self.tree.root_node().n;
            }
            let mut done = 0u32;
            let mut prepared = false;
            loop {
                if !prepared && self.tree.root_node().evaluated {
                    self.tree.prepare_root(&self.cfg, false, &mut self.rng);
                    prepared = true;
                }
                if !stopped && stop() {
                    stopped = true;
                    budget = budget.min(FINISH_VISITS);
                }
                if prepared && (done >= budget || deadline.is_some_and(|d| t0.elapsed().as_secs_f64() >= d)) {
                    break;
                }
                let want = if prepared { (budget - done).clamp(1, batch.max(1)) as usize } else { 1 };
                let (playouts, evaluated) = self.round(net, &reps, want)?;
                done += playouts;
                total += playouts as u64;
                evals += evaluated as u64;
            }
            let root = self.tree.root_node();
            if first_q.is_none() {
                first_q = Some(root.q);
            }
            let best = if state.is_setup() && self.setup_temp > 0.0 && root.terminal != Some(-1.0) {
                let w: Vec<f64> =
                    root.edges.iter().map(|e| (e.n as f64).powf(1.0 / self.setup_temp)).collect();
                self.rng.weighted(&w)
            } else {
                // Sampled at move_temp; else the most visited, the higher
                // prior on a tie (with a few playouts a decision most edges
                // tie, at 0 or 1; the edges' order is the legal actions',
                // not the policy's), or at a proven loss the one that holds
                // out longest.
                self.move_edge(!state.is_setup())
            };
            let action = self.tree.root_node().edges[best].action;
            state = state.play(action, &reps).ok_or("search chose an illegal action")?;
            actions.push(action);
        }
        Ok(TurnResult {
            notation: move_notation(&start, &actions),
            value: first_q.unwrap_or(0.0),
            playouts: total,
            evals,
            reused,
        })
    }

    /// One batch at the tree's root: gathers up to `want` playouts and
    /// evaluates their leaves. Returns the playouts finished and the
    /// positions evaluated.
    fn round(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        reps: &HashMap<u64, u32>,
        want: usize,
    ) -> Result<(u32, u32), String> {
        let (leaves, finished) = self.tree.gather(reps, &self.cfg, want);
        if leaves.is_empty() {
            return Ok((finished, 0));
        }
        let size = self.input_planes() * 64;
        let k = leaves.len();
        self.input.clear();
        self.input.resize(k * size, 0.0);
        for (j, &id) in leaves.iter().enumerate() {
            let mut s = self.tree.nodes[id as usize].state;
            s.features = self.features;
            encode(&s, s.repeated, false, &mut self.input[j * size..(j + 1) * size]);
        }
        self.turns.clear();
        net.evaluate(&self.input, k, size / 64, &mut self.logits, &mut self.values, &mut self.turns)?;
        if self.logits.len() != k * NUM_ACTIONS
            || self.values.len() != k
            || !(self.turns.is_empty() || self.turns.len() == k)
        {
            return Err("the network's outputs don't match the batch".into());
        }
        self.tree.expand_gathered(reps, &self.logits, &self.values, &self.turns);
        Ok((finished + k as u32, k as u32))
    }

    /// Pondering: searches the position, the opponent to move, until
    /// `stop` says to or `max_visits` playouts, and plays nothing. The
    /// search graph keeps what it found, so the next turn's search starts
    /// from the positions the opponent's likely moves lead to. Nothing
    /// to do in a setup (a setup's search starts afresh) or at the end.
    /// Returns the playouts and network evaluations.
    pub fn ponder(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        max_visits: u32,
        batch: u32,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(u64, u64), String> {
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if self.in_setup() || start.is_terminal() {
            return Ok((0, 0));
        }
        self.tree.set_root(start, &reps, self.cfg.max_nodes);
        let (mut total, mut evals) = (0u64, 0u64);
        let mut prepared = false;
        loop {
            if !prepared && self.tree.root_node().evaluated {
                self.tree.prepare_root(&self.cfg, false, &mut self.rng);
                prepared = true;
            }
            if prepared && (self.tree.root_node().terminal.is_some() || total >= max_visits as u64) {
                break;
            }
            if stop() {
                break;
            }
            let want =
                if prepared { (max_visits as u64 - total).clamp(1, batch.max(1) as u64) as usize } else { 1 };
            let (playouts, evaluated) = self.round(net, &reps, want)?;
            total += playouts as u64;
            evals += evaluated as u64;
        }
        Ok((total, evals))
    }

    /// Analysis: searches the position (not a decision at a time) until
    /// `control` says to stop, `max_visits` playouts, or a proven result,
    /// calling `report` with what the search knows whenever `control` asks
    /// for it and once at the end. The turn to play is then the PV's first
    /// turn, finished with a short search of each decision the analysis
    /// left without [`FINISH_VISITS`] playouts. In a setup it's
    /// [`Player::search_turn`] with `setup_visits`, reported at the end,
    /// unless [`Player::whole_setup`]: then the setup is searched as a
    /// move is, its placements sampled at `setup_temp` when that's above 0.
    pub fn analyse(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        max_visits: u32,
        setup_visits: u32,
        batch: u32,
        control: &mut dyn FnMut() -> Control,
        report: &mut dyn FnMut(&Analysis),
    ) -> Result<TurnResult, String> {
        self.analyse_by(net, max_visits, setup_visits, batch, None, false, control, report)
    }

    /// [`Player::analyse`], also stopping early ([`Player::early_stop`])
    /// when `early` gives the search's time in seconds. `prune`: the
    /// turn's finish prunes the tree past `max_nodes` at each decision, as
    /// play always has. Analysis doesn't: after minutes of search that
    /// rebuilt millions of nodes once a decision and kept the `bestmove`
    /// seconds behind `stop`. The next search's root prunes it instead.
    #[allow(clippy::too_many_arguments)]
    fn analyse_by(
        &mut self,
        net: &mut (impl Evaluator + ?Sized),
        max_visits: u32,
        setup_visits: u32,
        batch: u32,
        early: Option<f64>,
        prune: bool,
        control: &mut dyn FnMut() -> Control,
        report: &mut dyn FnMut(&Analysis),
    ) -> Result<TurnResult, String> {
        let t0 = Instant::now();
        if self.in_setup() && !self.whole_setup {
            let r = self.search_turn(net, setup_visits.max(1), 0.0, setup_visits.max(1), batch)?;
            report(&Analysis {
                value: r.value,
                proven: None,
                turns: 0.0,
                playouts: r.playouts,
                evals: r.evals,
                seconds: t0.elapsed().as_secs_f64(),
                pv: vec![r.notation.clone()],
                depth: 0,
                seldepth: 0,
                runner_up: None,
                root_visits: 0,
            });
            return Ok(r);
        }
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if start.is_terminal() {
            return Err("the game is over".into());
        }
        self.tree.set_root(start, &reps, if self.keep_tree { usize::MAX } else { self.cfg.max_nodes });
        let reused = self.tree.root_node().n;
        // A kept tree's root counts toward the cap.
        let max_visits = if self.keep_tree { max_visits.saturating_sub(reused) } else { max_visits };
        let mut total = 0u64;
        let mut evals = 0u64;
        let mut prepared = false;
        loop {
            if !prepared && self.tree.root_node().evaluated {
                self.tree.prepare_root(&self.cfg, false, &mut self.rng);
                prepared = true;
            }
            if prepared && (self.tree.root_node().terminal.is_some() || total >= max_visits as u64) {
                break;
            }
            match control() {
                Control::Stop if prepared => break,
                Control::Report if prepared => report(&self.analysis(&start, &reps, total, evals, t0)),
                _ => {}
            }
            if let Some(seconds) = early {
                let elapsed = t0.elapsed().as_secs_f64();
                // The rate needs a little search to go on.
                if prepared && elapsed >= EARLY_STOP_AFTER && total >= batch.max(1) as u64 {
                    let by_time = total as f64 / elapsed * (seconds - elapsed).max(0.0);
                    let left = by_time.min(max_visits as f64 - total as f64);
                    if self.turn_settled(&start, &reps, self.early_stop * left) {
                        break;
                    }
                }
            }
            let want =
                if prepared { (max_visits as u64 - total).clamp(1, batch.max(1) as u64) as usize } else { 1 };
            let (playouts, evaluated) = self.round(net, &reps, want)?;
            total += playouts as u64;
            evals += evaluated as u64;
        }
        let a = self.analysis(&start, &reps, total, evals, t0);
        // The turn: the PV's most visited actions, searched a little more
        // where the analysis gave them too few playouts.
        let mut state = start;
        let mut actions = Vec::new();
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
            self.tree.set_root(state, &reps, if prune { self.cfg.max_nodes } else { usize::MAX });
            let mut done = 0;
            loop {
                let root = self.tree.root_node();
                if root.evaluated
                    && (root.terminal.is_some() || root.n >= FINISH_VISITS || done >= FINISH_VISITS)
                {
                    break;
                }
                let want = if root.evaluated { batch.clamp(1, FINISH_VISITS) as usize } else { 1 };
                let (playouts, evaluated) = self.round(net, &reps, want)?;
                done += playouts;
                total += playouts as u64;
                evals += evaluated as u64;
            }
            let root = self.tree.root_node();
            let best = if state.is_setup() && self.setup_temp > 0.0 && root.terminal.is_none() {
                let w: Vec<f64> =
                    root.edges.iter().map(|e| (e.n as f64).powf(1.0 / self.setup_temp)).collect();
                self.rng.weighted(&w)
            } else {
                self.move_edge(!state.is_setup())
            };
            let action = self.tree.root_node().edges[best].action;
            state = state.play(action, &reps).ok_or("search chose an illegal action")?;
            actions.push(action);
        }
        let notation = move_notation(&start, &actions);
        let mut a = Analysis { playouts: total, evals, seconds: t0.elapsed().as_secs_f64(), ..a };
        // The PV starts with the turn played, even when the analysis's own
        // line ended inside it.
        if a.pv.first() != Some(&notation) {
            a.pv = vec![notation.clone()];
        }
        report(&a);
        Ok(TurnResult { notation, value: a.value, playouts: total, evals, reused })
    }

    /// The root edge a decision takes: for a move (`sample`), sampled at
    /// [`Player::move_temp`] when that's above 0; else (a setup's
    /// placement, which only `setup_temp` samples, and at a proven root)
    /// [`Tree::best_edge`].
    fn move_edge(&mut self, sample: bool) -> usize {
        let root = self.tree.root;
        let temp = if sample { self.move_temp } else { 0.0 };
        match self.tree.move_weights(root, temp) {
            Some(w) => self.rng.weighted(&w),
            None => self.tree.best_edge(root).expect("a legal action"),
        }
    }

    /// Whether the turn the search would play now stays the same through
    /// `left` more playouts from the root: at each decision of the turn
    /// along the most visited path, the best edge leads the next by more
    /// than the decision's share (its visits over the root's) of `left`.
    fn turn_settled(&self, start: &State, reps: &HashMap<u64, u32>, left: f64) -> bool {
        let root_n = self.tree.root_node().n.max(1) as f64;
        let mut id = self.tree.root;
        let mut state = *start;
        let mut seen = HashSet::new();
        while seen.insert(id) {
            let node = &self.tree.nodes[id as usize];
            if node.edges.len() > 1 {
                let Some(best) = self.tree.best_edge(id) else { return true };
                let lead = node.edges[best].n as f64;
                let next = node.edges.iter().enumerate().filter(|&(i, _)| i != best).map(|(_, e)| e.n).max();
                let gap = lead - next.unwrap_or(0) as f64;
                if gap <= left * node.n as f64 / root_n {
                    return false;
                }
            }
            let Some(best) = self.tree.best_edge(id) else { return true };
            let edge = &node.edges[best];
            let Some(next) = state.play(edge.action, reps) else { return true };
            if next.side != start.side || next.is_terminal() || edge.child == NONE {
                return true;
            }
            state = next;
            id = edge.child;
        }
        true
    }

    /// A diagnostic for the search last run from the current position
    /// (by [`Player::ponder`]): the turn the most visited path plays
    /// against the most visited turn, counting each turn's visits as the
    /// sum of the turn-ending edges' visits into its final position over
    /// every order that reached it. None in a setup, at a proven root or
    /// before a search.
    pub fn turn_choice(&self) -> Option<TurnChoice> {
        let (start, reps) = self.clew_state();
        let start = start.with_single(self.single);
        if self.tree.root == NONE || start.is_setup() {
            return None;
        }
        let root = self.tree.root_node();
        if root.terminal.is_some() || !root.evaluated || root.state != start {
            return None;
        }
        // Final position node -> (visits, the mover's value, actions of the
        // first order found).
        let mut turns: HashMap<u32, (u64, f32, Vec<Action>)> = HashMap::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(self.tree.root, start, Vec::<Action>::new())];
        let mut nodes = 0usize;
        while let Some((id, state, path)) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            nodes += 1;
            let node = &self.tree.nodes[id as usize];
            for e in &node.edges {
                if e.n == 0 || e.child == NONE {
                    continue;
                }
                let Some(next) = state.play(e.action, &reps) else { continue };
                let mut p = path.clone();
                p.push(e.action);
                if e.flips || next.side != start.side || next.is_terminal() {
                    let q = self.tree.edge_value(e).unwrap_or(0.0);
                    let t = turns.entry(e.child).or_insert((0, q, p));
                    t.0 += u64::from(e.n);
                } else {
                    stack.push((e.child, next, p));
                }
            }
        }
        // The most visited path.
        let mut id = self.tree.root;
        let mut state = start;
        let mut greedy = None;
        let mut actions = Vec::new();
        let mut path_seen = HashSet::new();
        while path_seen.insert(id) {
            let node = &self.tree.nodes[id as usize];
            let Some(b) = self.tree.best_edge(id) else { break };
            let e = &node.edges[b];
            if e.n == 0 || e.child == NONE {
                break;
            }
            let Some(next) = state.play(e.action, &reps) else { break };
            actions.push(e.action);
            if e.flips || next.side != start.side || next.is_terminal() {
                greedy = Some(e.child);
                break;
            }
            state = next;
            id = e.child;
        }
        let total: u64 = turns.values().map(|t| t.0).sum();
        let mut ranked: Vec<_> = turns.iter().collect();
        ranked.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(b.1.1.total_cmp(&a.1.1)));
        let (best_id, best) = ranked.first().map(|(k, v)| (**k, *v))?;
        let (greedy_visits, greedy_q, greedy_rank) = match greedy.and_then(|g| turns.get(&g).map(|t| (g, t)))
        {
            Some((g, t)) => (t.0, Some(t.1), ranked.iter().position(|(k, _)| **k == g)),
            None => (0, None, None),
        };
        Some(TurnChoice {
            root_visits: root.n,
            turn_visits: total,
            turns: turns.len(),
            nodes,
            complete: greedy.is_some(),
            same: greedy == Some(best_id),
            greedy: move_notation(&start, &actions),
            greedy_visits,
            greedy_q,
            greedy_rank,
            best: move_notation(&start, &best.2),
            best_visits: best.0,
            best_q: best.1,
            second_visits: ranked.get(1).map_or(0, |t| t.1.0),
        })
    }

    /// What the analysis knows: the root's value and its principal
    /// variation, the most visited edge at each node from the root.
    fn analysis(
        &self,
        start: &State,
        reps: &HashMap<u64, u32>,
        playouts: u64,
        evals: u64,
        t0: Instant,
    ) -> Analysis {
        let root = self.tree.root_node();
        let mut pv = Vec::new();
        let mut steps = 0;
        let mut id = self.tree.root;
        let mut state = *start;
        let mut turn_start = state;
        let mut actions = Vec::new();
        let mut seen = HashSet::new();
        while steps < MAX_PV_STEPS && seen.insert(id) {
            let node = &self.tree.nodes[id as usize];
            let Some(best) = self.tree.best_edge(id) else { break };
            let edge = &node.edges[best];
            // A proven win's edge may have no visits of its own.
            if edge.n == 0 && node.terminal.is_none() {
                break;
            }
            let Some(next) = state.play(edge.action, reps) else { break };
            actions.push(edge.action);
            steps += 1;
            if next.side != state.side {
                pv.push(move_notation(&turn_start, &actions));
                actions.clear();
                turn_start = next;
            }
            state = next;
            if edge.child == NONE || next.is_terminal() {
                break;
            }
            id = edge.child;
        }
        // A turn the line ends inside is shown only when it's the first.
        if pv.is_empty() && !actions.is_empty() {
            pv.push(move_notation(&turn_start, &actions));
        }
        Analysis {
            value: root.q,
            proven: root.terminal.map(|v| v > 0.0),
            turns: root.turns,
            playouts,
            evals,
            seconds: t0.elapsed().as_secs_f64(),
            pv,
            depth: (self.tree.depth_sum / self.tree.depth_playouts.max(1)) as usize,
            seldepth: self.tree.depth_max,
            runner_up: if self.runner_up { self.runner_up_turn(start, reps) } else { None },
            root_visits: root.n,
        }
    }

    /// The turn closest to taking the best one's place. Along the best
    /// turn's path, each decision's lead (the best edge's visits over the
    /// next's) is scaled to root playouts by the decision's share of the
    /// root's visits, as [`Player::turn_settled`] counts it; the decision
    /// with the smallest lead gives the runner-up: its second edge, then
    /// the most visited path to the end of the turn (or as far as the
    /// search went). None at a proven root or with nothing to choose.
    fn runner_up_turn(&self, start: &State, reps: &HashMap<u64, u32>) -> Option<RunnerUp> {
        let root = self.tree.root_node();
        if root.terminal.is_some() || !root.evaluated {
            return None;
        }
        let root_n = root.n.max(1) as f64;
        // (lead, node, its state, the actions to it, best edge, second edge)
        let mut closest: Option<(f64, u32, State, Vec<Action>, usize, usize)> = None;
        let mut id = self.tree.root;
        let mut state = *start;
        let mut actions = Vec::new();
        let mut seen = HashSet::new();
        while seen.insert(id) {
            let node = &self.tree.nodes[id as usize];
            let best = self.tree.best_edge(id)?;
            let second = (0..node.edges.len()).filter(|&i| i != best).max_by(|&a, &b| {
                let (x, y) = (&node.edges[a], &node.edges[b]);
                x.n.cmp(&y.n).then(x.prior.total_cmp(&y.prior)).then(b.cmp(&a))
            });
            if let Some(second) = second
                && node.n > 0
            {
                let gap = f64::from(node.edges[best].n) - f64::from(node.edges[second].n);
                let lead = gap * root_n / f64::from(node.n);
                if closest.as_ref().is_none_or(|c| lead < c.0) {
                    closest = Some((lead, id, state, actions.clone(), best, second));
                }
            }
            let edge = &node.edges[best];
            let Some(next) = state.play(edge.action, reps) else { break };
            actions.push(edge.action);
            if next.side != start.side || next.is_terminal() || edge.child == NONE {
                break;
            }
            state = next;
            id = edge.child;
        }
        let (lead, id, mut state, mut actions, best, second) = closest?;
        let node = &self.tree.nodes[id as usize];
        let (lead_edge, edge) = (&node.edges[best], &node.edges[second]);
        let (visits, best_visits, value) = (edge.n, lead_edge.n, self.tree.edge_value(edge));
        // The runner-up's path to the end of the turn.
        let mut edge = edge;
        let mut seen = HashSet::new();
        while let Some(next) = state.play(edge.action, reps) {
            actions.push(edge.action);
            if next.side != start.side || next.is_terminal() || edge.child == NONE || !seen.insert(edge.child)
            {
                break;
            }
            state = next;
            let child = &self.tree.nodes[edge.child as usize];
            let Some(b) = self.tree.best_edge(edge.child) else { break };
            if child.edges[b].n == 0 {
                break;
            }
            edge = &child.edges[b];
        }
        Some(RunnerUp {
            turn: move_notation(start, &actions),
            lead: lead.round() as u64,
            visits,
            best_visits,
            value,
        })
    }
}

/// Playouts a decision gets when a turn is finished in a hurry: after
/// `stop` in play, and for the decisions an analysis left unsearched.
pub const FINISH_VISITS: u32 = 32;

/// Seconds a search runs before [`Player::early_stop`] trusts its rate.
const EARLY_STOP_AFTER: f64 = 0.1;

/// The longest PV reported, in steps.
const MAX_PV_STEPS: usize = 64;

/// [`Player::turn_choice`]'s comparison.
#[derive(Clone, Debug)]
pub struct TurnChoice {
    pub root_visits: u32,
    /// Visits that reached the end of the turn, over all turns.
    pub turn_visits: u64,
    /// Distinct final positions with a visit.
    pub turns: usize,
    /// Nodes inside the turn with a visit.
    pub nodes: usize,
    /// The most visited path reached the end of the turn.
    pub complete: bool,
    /// It ends where the most visited turn does.
    pub same: bool,
    pub greedy: String,
    pub greedy_visits: u64,
    pub greedy_q: Option<f32>,
    /// 0 for the most visited turn.
    pub greedy_rank: Option<usize>,
    pub best: String,
    pub best_visits: u64,
    pub best_q: f32,
    pub second_visits: u64,
}

/// What an analysis caller wants next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Continue,
    /// Report the search so far, then continue.
    Report,
    Stop,
}

/// An analysis search's state.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// The root's value from the mover's view.
    pub value: f32,
    /// A proven result for the mover: `Some(true)` a win, `Some(false)` a
    /// loss.
    pub proven: Option<bool>,
    /// The root's turns left in the game (each side's turn counts one;
    /// a proven result's count is exact).
    pub turns: f32,
    pub playouts: u64,
    pub evals: u64,
    pub seconds: f64,
    /// The principal variation, a turn each in notation.
    pub pv: Vec<String>,
    /// The playouts' average depth in steps from the root, rounded down
    /// (Lc0's `depth`).
    pub depth: usize,
    /// The deepest playout's depth in steps (Lc0's `seldepth`).
    pub seldepth: usize,
    /// The turn closest to replacing the best one, when
    /// [`Player::runner_up`] is on.
    pub runner_up: Option<RunnerUp>,
    /// The root's visits: `playouts` and what it had before the search
    /// (from a kept tree, or the previous turn's search in play).
    pub root_visits: u32,
}

/// The runner-up turn of an analysis ([`Player::runner_up`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RunnerUp {
    /// The turn in notation; cut short where the search went no further.
    pub turn: String,
    /// How many root playouts the best turn leads it by: the lead in
    /// visits at the decision where they part, over that decision's share
    /// of the root's visits (the gap itself at the turn's first step).
    pub lead: u64,
    /// The visits of its edge, and of the best turn's, at that decision.
    pub visits: u32,
    pub best_visits: u32,
    /// Its value for the mover, once its edge's child was evaluated.
    pub value: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network that knows nothing: equal logits, even values.
    struct Flat;

    impl Evaluator for Flat {
        fn evaluate(
            &mut self,
            _input: &[f32],
            n: usize,
            _planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            _turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            logits.clear();
            logits.resize(n * NUM_ACTIONS, 0.0);
            values.clear();
            values.resize(n, 0.0);
            Ok(())
        }
    }

    /// [`Flat`], a millisecond a call: a slow machine.
    struct Slow;

    impl Evaluator for Slow {
        fn evaluate(
            &mut self,
            input: &[f32],
            n: usize,
            planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            std::thread::sleep(std::time::Duration::from_millis(1));
            Flat.evaluate(input, n, planes, logits, values, turns)
        }
    }

    /// A confident net: its policy strongly prefers lower action indices,
    /// so a search concentrates on a few lines, as a trained net's does.
    struct Peaked;

    impl Evaluator for Peaked {
        fn evaluate(
            &mut self,
            _input: &[f32],
            n: usize,
            _planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            _turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            logits.clear();
            for _ in 0..n {
                logits.extend((0..NUM_ACTIONS).map(|k| -0.5 * k as f32));
            }
            values.clear();
            values.resize(n, 0.0);
            Ok(())
        }
    }

    /// A net whose policy prefers higher action indices: the opposite of
    /// the legal actions' order.
    struct Reversed;

    impl Evaluator for Reversed {
        fn evaluate(
            &mut self,
            _input: &[f32],
            n: usize,
            _planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            _turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            logits.clear();
            for _ in 0..n {
                logits.extend((0..NUM_ACTIONS).map(|k| 0.01 * k as f32));
            }
            values.clear();
            values.resize(n, 0.0);
            Ok(())
        }
    }

    /// A net sure of its move, a millisecond a call.
    struct SlowSure;

    impl Evaluator for SlowSure {
        fn evaluate(
            &mut self,
            _input: &[f32],
            n: usize,
            _planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            _turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            std::thread::sleep(std::time::Duration::from_millis(1));
            logits.clear();
            for _ in 0..n {
                logits.extend((0..NUM_ACTIONS).map(|k| -4.0 * k as f32));
            }
            values.clear();
            values.resize(n, 0.0);
            Ok(())
        }
    }

    #[test]
    fn play_scales_c_puct_and_self_play_does_not() {
        let play = Player::new(1).cfg;
        assert_eq!((play.stdev_scale, play.stdev_prior), (STDEV_SCALE, STDEV_PRIOR));
        assert_eq!(SearchConfig::default().stdev_scale, 0.0);
        assert_eq!(crate::selfplay::SelfPlayConfig::default().search.stdev_scale, 0.0);
    }

    fn opened() -> Player {
        let mut p = Player::new(3);
        p.make_move("Ra1 Rb1 Rc1 Rd1 Re1 Rf1 Rg1 Rh1 Ha2 Db2 Cc2 Md2 Ee2 Cf2 Dg2 Hh2").unwrap();
        p.make_move("ra8 rb8 rc8 rd8 re8 rf8 rg8 rh8 ha7 db7 cc7 ed7 me7 cf7 dg7 hh7").unwrap();
        p
    }

    #[test]
    fn analysis_reports_until_stopped_and_plays_its_pv() {
        let mut p = opened();
        let mut rounds = 0;
        let mut reports = Vec::new();
        let r = p
            .analyse(
                &mut Flat,
                u32::MAX,
                64,
                8,
                &mut || {
                    rounds += 1;
                    match rounds {
                        100 => Control::Stop,
                        r if r % 20 == 0 => Control::Report,
                        _ => Control::Continue,
                    }
                },
                &mut |a| reports.push(a.clone()),
            )
            .unwrap();
        // Four reports while searching and the last one.
        assert_eq!(reports.len(), 5);
        assert!(reports.windows(2).all(|w| w[0].playouts <= w[1].playouts));
        let last = reports.last().unwrap();
        assert_eq!(last.playouts, r.playouts);
        assert!(last.depth > 0 && last.seldepth >= last.depth);
        assert!(reports.windows(2).all(|w| w[0].seldepth <= w[1].seldepth));
        assert_eq!(last.pv[0], r.notation);
        // Gold's turn ends with four steps or a pass; either way it's legal.
        p.make_move(&r.notation).unwrap();
        // Later PV turns are the other side's and parse as such.
        if let Some(second) = last.pv.get(1) {
            let mut q = opened();
            q.make_move(&last.pv[0]).unwrap();
            q.make_move(second).unwrap();
        }
    }

    #[test]
    fn analysis_reports_a_runner_up_only_when_asked() {
        let analyse = |runner_up: bool| {
            let mut p = opened();
            p.runner_up = runner_up;
            let mut last = None;
            p.analyse(&mut Flat, 2000, 64, 8, &mut || Control::Continue, &mut |a| last = Some(a.clone()))
                .unwrap();
            last.unwrap()
        };
        assert_eq!(analyse(false).runner_up, None);
        let a = analyse(true);
        let r = a.runner_up.expect("a runner-up");
        assert_ne!(r.turn, a.pv[0]);
        assert!(r.visits <= r.best_visits);
        // The lead is at most the gap where the turns part, scaled up by
        // that step's share of the root's visits, so at least the gap.
        assert!(r.lead >= u64::from(r.best_visits - r.visits));
        assert!(r.value.is_none_or(|v| (-1.0..=1.0).contains(&v)));
        // Two thousand playouts take it to the end of the turn: a legal one.
        opened().make_move(&r.turn).unwrap();
    }

    #[test]
    fn a_kept_tree_carries_over_to_the_next_search() {
        let search = |p: &mut Player, visits: u32| {
            p.new_game();
            p.make_move("Ra1 Rb1 Rc1 Rd1 Re1 Rf1 Rg1 Rh1 Ha2 Db2 Cc2 Md2 Ee2 Cf2 Dg2 Hh2").unwrap();
            p.make_move("ra8 rb8 rc8 rd8 re8 rf8 rg8 rh8 ha7 db7 cc7 ed7 me7 cf7 dg7 hh7").unwrap();
            let mut last = None;
            let r = p
                .analyse(&mut Flat, visits, 64, 8, &mut || Control::Continue, &mut |a| last = Some(a.clone()))
                .unwrap();
            (r.playouts, last.unwrap().root_visits)
        };
        let mut p = Player::new(1);
        p.keep_tree = true;
        let (first, root) = search(&mut p, 1000);
        assert!(first >= 1000 && root >= 1000);
        // Searched to 2000 again: only what the root lacked is new.
        let (second, root2) = search(&mut p, 2000);
        assert!(second < 1500, "{second} new playouts");
        assert!(root2 >= 2000);
        // The same position after other moves (gold's elephant out and
        // back, silver's too) has another history: its own nodes.
        p.new_game();
        p.make_move("Ra1 Rb1 Rc1 Rd1 Re1 Rf1 Rg1 Rh1 Ha2 Db2 Cc2 Md2 Ee2 Cf2 Dg2 Hh2").unwrap();
        p.make_move("ra8 rb8 rc8 rd8 re8 rf8 rg8 rh8 ha7 db7 cc7 ed7 me7 cf7 dg7 hh7").unwrap();
        for mv in ["Ee2n Ee3n", "ed7s ed6s", "Ee4s Ee3s", "ed5n ed6n"] {
            p.make_move(mv).unwrap();
        }
        let r = p.analyse(&mut Flat, 1000, 64, 8, &mut || Control::Continue, &mut |_| {}).unwrap();
        assert!(r.playouts >= 1000);
        // And the first's are still there.
        let (third, _) = search(&mut p, 2000);
        assert!(third < 500, "{third} new playouts");
        // Without it each search starts over.
        let mut q = Player::new(1);
        search(&mut q, 1000);
        let (again, _) = search(&mut q, 2000);
        assert!(again >= 2000);
    }

    #[test]
    fn analysis_stops_at_max_visits() {
        let mut p = opened();
        let r = p.analyse(&mut Flat, 200, 64, 8, &mut || Control::Continue, &mut |_| {}).unwrap();
        // The cap, a batch over at most, and then the turn's finishing.
        assert!(r.playouts >= 200);
        p.make_move(&r.notation).unwrap();
    }

    #[test]
    fn analysis_in_setup_is_a_setup_search() {
        let mut p = Player::new(3);
        let mut pv = Vec::new();
        let r =
            p.analyse(&mut Flat, u32::MAX, 4, 8, &mut || Control::Stop, &mut |a| pv = a.pv.clone()).unwrap();
        assert_eq!(pv, vec![r.notation.clone()]);
        p.make_move(&r.notation).unwrap();
    }

    #[test]
    fn stop_finishes_the_turn_quickly() {
        let mut p = opened();
        p.whole_turn = false;
        let r = p.search_turn_until(&mut Flat, 1_000_000, 0.0, 64, 8, &mut || true).unwrap();
        // At most a batch past FINISH_VISITS a decision, four decisions.
        assert!(r.playouts <= 4 * (FINISH_VISITS as u64 + 8), "{}", r.playouts);
        p.make_move(&r.notation).unwrap();
    }

    #[test]
    fn a_decision_with_one_playout_takes_the_policys_choice() {
        // One playout evaluates only the root, so every edge has 0 visits:
        // the pick is the highest prior, not the first legal action.
        let mut p = opened();
        p.whole_turn = false;
        let (start, reps) = p.clew_state();
        let legal = start.legal_actions(&reps);
        let first = legal.iter().map(|(a, _)| *a).min_by_key(|a| a.index()).unwrap();
        let top = legal.iter().map(|(a, _)| *a).max_by_key(|a| a.index()).unwrap();
        assert_ne!(first.index(), top.index());
        let want = move_notation(&start, &[top]);
        let r = p.search_turn(&mut Reversed, 1, 0.0, 64, 8).unwrap();
        assert_eq!(r.notation.split(' ').next(), want.split(' ').next(), "{}", r.notation);
    }

    /// The moves `n` players (seeds 0..n) play from the opening, each
    /// set up by `f`.
    fn opening_moves(n: u64, visits: u32, f: impl Fn(&mut Player)) -> std::collections::HashSet<String> {
        (0..n)
            .map(|seed| {
                let mut p = Player::new(seed);
                p.make_move("Ra1 Rb1 Rc1 Rd1 Re1 Rf1 Rg1 Rh1 Ha2 Db2 Cc2 Md2 Ee2 Cf2 Dg2 Hh2").unwrap();
                p.make_move("ra8 rb8 rc8 rd8 re8 rf8 rg8 rh8 ha7 db7 cc7 ed7 me7 cf7 dg7 hh7").unwrap();
                f(&mut p);
                let r = p.search_turn(&mut Peaked, visits, 0.0, 64, 8).unwrap();
                p.make_move(&r.notation).unwrap();
                r.notation
            })
            .collect()
    }

    #[test]
    fn move_temp_off_plays_the_same_move() {
        let one = opening_moves(20, 1, |p| p.whole_turn = false);
        assert_eq!(one.len(), 1, "{one:?}");
        let turn = opening_moves(10, 64, |_| ());
        assert_eq!(turn.len(), 1, "{turn:?}");
    }

    #[test]
    fn move_temp_varies_the_moves() {
        // One playout a step: sampled from the priors.
        let one = opening_moves(40, 1, |p| {
            p.whole_turn = false;
            p.move_temp = 1.0;
        });
        assert!(one.len() > 1, "{one:?}");
        // A whole-turn search: each step of the turn from its visits.
        let turn = opening_moves(40, 64, |p| p.move_temp = 1.0);
        assert!(turn.len() > 1, "{turn:?}");
    }

    #[test]
    fn move_temp_leaves_setups_alone() {
        let setups: std::collections::HashSet<String> = (0..10)
            .map(|seed| {
                let mut p = Player::new(seed);
                p.whole_setup = false;
                p.setup_temp = 0.0;
                p.move_temp = 1.0;
                p.search_turn(&mut Peaked, 4, 0.0, 4, 8).unwrap().notation
            })
            .collect();
        assert_eq!(setups.len(), 1, "{setups:?}");
    }

    #[test]
    fn whole_turn_searches_one_root() {
        let mut p = opened();
        assert!(p.whole_turn, "on by default");
        let r = p.search_turn(&mut Flat, 400, 0.0, 64, 8).unwrap();
        // The turn's playouts, a batch over at most, then at most
        // FINISH_VISITS (plus a batch) for each of four decisions.
        assert!(r.playouts >= 400, "{}", r.playouts);
        assert!(r.playouts <= 408 + 4 * (FINISH_VISITS as u64 + 8), "{}", r.playouts);
        p.make_move(&r.notation).unwrap();
        // Per decision it would be about 400 a decision.
        let mut q = opened();
        q.whole_turn = false;
        let r = q.search_turn(&mut Flat, 400, 0.0, 64, 8).unwrap();
        assert!(r.playouts >= 1200, "{}", r.playouts);
    }

    #[test]
    fn whole_turn_stops_and_keeps_setups_per_decision() {
        let mut p = opened();
        p.whole_turn = true;
        let r = p.search_turn_until(&mut Flat, 1_000_000, 0.0, 64, 8, &mut || true).unwrap();
        assert!(r.playouts <= 8 + 4 * (FINISH_VISITS as u64 + 8), "{}", r.playouts);
        p.make_move(&r.notation).unwrap();
        // A setup searches setup_visits a placement, as before.
        let mut s = Player::new(3);
        s.whole_turn = true;
        s.whole_setup = false;
        let r = s.search_turn(&mut Flat, 1_000_000, 0.0, 4, 8).unwrap();
        assert!(r.playouts < 16 * 16, "{}", r.playouts);
        s.make_move(&r.notation).unwrap();
    }

    #[test]
    fn whole_setup_searches_the_setup_from_one_root() {
        let mut s = Player::new(3);
        assert!(s.whole_setup, "on by default");
        assert_eq!(s.setup_temp, 0.3, "sampled by default");
        let r = s.search_turn(&mut Flat, 1_000_000, 5.0, 1000, 8).unwrap();
        // The setup's playouts, then at most FINISH_VISITS (plus a batch)
        // for each of 15 placements with a choice.
        assert!(r.playouts >= 1000, "{}", r.playouts);
        assert!(r.playouts <= 1008 + 15 * (FINISH_VISITS as u64 + 8), "{}", r.playouts);
        s.make_move(&r.notation).unwrap();
        // Sampled at the temperature: different seeds give different setups.
        let setups: HashSet<String> = (0..6)
            .map(|seed| {
                let mut p = Player::new(seed);
                p.whole_setup = true;
                p.setup_temp = 0.3;
                p.search_turn(&mut Flat, 0, 0.0, 400, 8).unwrap().notation
            })
            .collect();
        assert!(setups.len() > 1, "{setups:?}");
        // Silver's setup too, after gold's.
        let r = s.search_turn(&mut Flat, 0, 0.0, 400, 8).unwrap();
        s.make_move(&r.notation).unwrap();
        assert!(!s.in_setup());
    }

    #[test]
    fn setups_stop_at_the_time_limit() {
        // A batch of 8 a millisecond: a million setup playouts would take
        // minutes, but the setup stops at the move's 0.3 s.
        for whole_setup in [true, false] {
            let mut s = Player::new(3);
            s.whole_setup = whole_setup;
            let t0 = Instant::now();
            let r = s.search_turn(&mut Slow, 1_000_000, 0.3, 1_000_000, 8).unwrap();
            let secs = t0.elapsed().as_secs_f64();
            assert!(secs < 1.5, "whole_setup {whole_setup}: {secs:.2} s");
            assert!(r.playouts > 0);
            s.make_move(&r.notation).unwrap();
        }
    }

    #[test]
    fn early_stop_ends_a_settled_turn_sooner() {
        // Judged by playouts, not seconds: the stop comes once the leader's
        // margin passes a share of the playouts the time left allows, so where
        // it comes as a share of the full search's playouts hardly depends on
        // the machine's speed (a busy CI runner once took 1.31 s for the 0.25
        // run, where a 1 s bound was set).
        let run = |early_stop: f64| {
            let mut p = opened();
            p.early_stop = early_stop;
            let t0 = Instant::now();
            let r = p.search_turn(&mut SlowSure, u32::MAX, 2.0, 64, 8).unwrap();
            (t0.elapsed().as_secs_f64(), r.playouts, r.notation)
        };
        let (secs, full, turn) = run(0.0);
        assert!(secs > 1.9, "off, the search runs to its time: {secs:.2} s");
        let (_, early, early_turn) = run(1.0);
        let (_, sooner, sooner_turn) = run(0.25);
        // At 1 a lead can't pass the visits so far, so even a sure turn
        // settles only a little over three quarters of the way (0.78 here;
        // this net's lines shuffle pieces back and forth, and a position
        // repeated on the path is a new node, so playouts slow as it goes).
        let share = |n: u64| n as f64 / full as f64;
        assert!(share(early) < 0.9, "a sure net's turn settles early: {early} of {full} playouts");
        assert_eq!(early_turn, turn);
        // 0.41 here.
        assert!(
            share(sooner) < 0.6 && sooner < early,
            "a smaller share stops sooner: {sooner} playouts (1: {early}, off: {full})"
        );
        // Below 1 the turn may change (this flat-valued net's turns are
        // all much alike), but it's a turn.
        opened().make_move(&sooner_turn).unwrap();
    }

    #[test]
    fn early_stop_waits_while_the_turn_is_open() {
        // A flat net leaves every decision close, so the search runs to
        // (nearly) its time.
        let mut p = opened();
        p.early_stop = 1.0;
        let t0 = Instant::now();
        p.search_turn(&mut Slow, u32::MAX, 0.6, 64, 8).unwrap();
        let secs = t0.elapsed().as_secs_f64();
        assert!(secs > 0.45, "{secs:.2} s");
    }

    #[test]
    fn early_stop_leaves_setups_and_untimed_turns_alone() {
        let mut s = Player::new(3);
        s.early_stop = 1.0;
        let t0 = Instant::now();
        s.search_turn(&mut SlowSure, 1_000_000, 0.5, 1_000_000, 8).unwrap();
        assert!(t0.elapsed().as_secs_f64() > 0.45, "a setup searches to its time");
        let mut p = opened();
        p.early_stop = 1.0;
        let r = p.search_turn(&mut SlowSure, 300, 0.0, 64, 8).unwrap();
        assert!(r.playouts >= 300, "by visits alone it runs them all: {}", r.playouts);
    }

    #[test]
    fn pondering_grows_the_next_turns_search() {
        // After gold's move, gold ponders silver's turn. Silver then plays
        // its most visited turn, and gold's next turn starts with more
        // playouts under its root than without the ponder. (With a flat
        // policy the ponder spreads over thousands of turns, and the one
        // played gets almost nothing: it pays only when the net's
        // guesses about the opponent are good.)
        let gold_root = |ponder: bool, silver: Option<&str>| {
            let mut p = opened();
            let r = p.search_turn(&mut Peaked, 200, 0.0, 64, 8).unwrap();
            p.make_move(&r.notation).unwrap();
            if ponder {
                let mut rounds = 0;
                let (playouts, _) = p
                    .ponder(&mut Peaked, u32::MAX, 8, &mut || {
                        rounds += 1;
                        rounds > 300
                    })
                    .unwrap();
                // About a batch a round (collisions make some smaller).
                assert!(playouts >= 300 * 6, "{playouts}");
            }
            let silver = match silver {
                Some(s) => s.to_string(),
                None => {
                    p.analyse(&mut Peaked, 1, 64, 8, &mut || Control::Continue, &mut |_| {}).unwrap().notation
                }
            };
            p.make_move(&silver).unwrap();
            let (start, reps) = p.clew_state();
            p.tree.set_root(start.with_single(p.single), &reps, p.cfg.max_nodes);
            (p.tree.root_node().n, silver)
        };
        let (pondered, silver) = gold_root(true, None);
        let (cold, _) = gold_root(false, Some(&silver));
        assert!(pondered > cold + 100, "{pondered} playouts pondered, {cold} without");
        // Stops at once when asked, and does nothing in a setup.
        let mut p = opened();
        assert_eq!(p.ponder(&mut Flat, u32::MAX, 8, &mut || true).unwrap().0, 0);
        let mut s = Player::new(3);
        assert_eq!(s.ponder(&mut Flat, u32::MAX, 8, &mut || false).unwrap(), (0, 0));
    }
}
