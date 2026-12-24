//! Monte-Carlo graph search over atomic actions.
//!
//! The formulation is KataGo's (docs/GraphSearch.md in KataGo): states
//! reached by different action orders share one node; each edge keeps its
//! own visit count N(n,a); a node's value is recomputed from its children,
//! Q(n) = (U(n) + Σ_a N(n,a)·Q(child_a)) / N(n), with N(n) = 1 + Σ_a N(n,a)
//! and U(n) the network's value. A playout stops early when it reaches a
//! child that already has at least as many visits as the edge to it.
//!
//! Values are from the side to move's view, which stays the same through a
//! turn: the sign flips only on edges that end a turn.
//!
//! The repetition rule counts the turn starts along a playout's path as
//! well as the game's, and a node's key has the history it needs
//! ([`State::history`]), so nodes merge only where their histories agree
//! and an edge's child is the same whichever path reaches it.
//!
//! One evaluation at a time per tree: the caller runs many trees (games)
//! side by side and batches their leaves for the network.

use std::collections::HashMap;

use clew_core::state::repetition_key;
use clew_core::{Action, Repetitions, State};

use crate::rng::Rng;

pub const NONE: u32 = u32::MAX;

/// [`Tree::shrink`] prunes to this share of `max_memory`, so that it runs
/// seldom.
const SHRINK_TO: f64 = 0.7;

/// What pruning does with a node.
const DROP: u8 = 0;
const SHELL: u8 = 1;
const KEEP: u8 = 2;

/// The bytes of an index of `capacity` entries (a key, an id and a
/// control byte a bucket, buckets 8/7 of the capacity).
fn index_bytes(capacity: usize) -> usize {
    capacity * (std::mem::size_of::<(u64, u32)>() + 1) * 8 / 7
}

/// The game's repetition counts plus the turn starts along a search path
/// after the root.
struct PathReps<'a, R: Repetitions> {
    game: &'a R,
    path: &'a [u64],
}

impl<R: Repetitions> Repetitions for PathReps<'_, R> {
    fn count(&self, key: u64) -> u32 {
        self.game.count(key) + self.path.iter().filter(|&&k| k == key).count() as u32
    }
}

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub c_puct: f32,
    /// KataGo's dynamic cPUCT, in two parts, each off at 0. First, growth
    /// with a node's playouts N below it: `c_puct_log` · ln((N +
    /// `c_puct_base`) / `c_puct_base`) is added to `c_puct`.
    pub c_puct_log: f32,
    pub c_puct_base: f32,
    /// Second, scaling by how much the values of a node's playouts vary:
    /// the sum is multiplied by 1 + `stdev_scale` · (σ / `stdev_prior` − 1),
    /// where σ is their standard deviation with `stdev_prior` mixed in as
    /// `stdev_prior_weight` playouts ([`Node::stdev`]).
    pub stdev_scale: f32,
    pub stdev_prior: f32,
    pub stdev_prior_weight: f32,
    pub fpu_reduction: f32,
    pub root_fpu_reduction: f32,
    /// Total Dirichlet alpha, spread over the root's legal actions.
    pub dirichlet_total_alpha: f64,
    pub noise_fraction: f32,
    /// Softmax temperature on the root's policy in full searches.
    pub root_policy_temp: f32,
    /// Forced playouts at the root of full searches: n = sqrt(k·P·ΣN).
    pub forced_k: f32,
    /// Nodes kept before the tree is pruned to what the root reaches.
    pub max_nodes: usize,
    /// Bytes the tree may take (0: no limit). Past it, [`Tree::gather`]
    /// prunes the least-visited nodes ([`Tree::shrink`]).
    pub max_memory: usize,
    /// Gumbel search (Danihelka et al. 2022) instead of PUCT: Gumbel-top-m
    /// sampling and sequential halving at the root, the deterministic
    /// completed-Q rule below it, and the completed-Q policy target.
    pub gumbel: bool,
    pub gumbel_m: usize,
    /// Prove immediate wins at expansion (exact lookahead from the rules),
    /// and propagate proven wins and losses up the tree (MCTS-solver).
    pub prove_wins: bool,
    pub c_visit: f32,
    pub c_scale: f32,
    /// The turns-left utility (as Lc0's moves-left head is used): among
    /// edges whose value is at least `turns_threshold` from even, PUCT
    /// adds `turns_slope` a turn the edge is expected to end the game
    /// sooner than its node, up to `turns_cap`, for a winning edge, and
    /// takes it away for a losing one. It applies only once the network
    /// has given turns left ([`Tree::expand_gathered`]). 0 turns it off.
    pub turns_slope: f32,
    pub turns_cap: f32,
    pub turns_threshold: f32,
}

impl SearchConfig {
    /// The exploration constant at `node`, with `total` playouts below it:
    /// `c_puct`, or KataGo's dynamic cPUCT.
    fn explore_c(&self, node: &Node, total: u32) -> f32 {
        let mut c = self.c_puct;
        if self.c_puct_log != 0.0 {
            c += self.c_puct_log * (total as f32 / self.c_puct_base).ln_1p();
        }
        if self.stdev_scale != 0.0 {
            let stdev = node.stdev(self.stdev_prior, self.stdev_prior_weight);
            c *= 1.0 + self.stdev_scale * (stdev / self.stdev_prior - 1.0);
        }
        c
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            c_puct: 1.1,
            c_puct_log: 0.0,
            c_puct_base: 500.0,
            stdev_scale: 0.0,
            stdev_prior: 0.4,
            stdev_prior_weight: 2.0,
            fpu_reduction: 0.2,
            root_fpu_reduction: 0.0,
            dirichlet_total_alpha: 10.0,
            noise_fraction: 0.25,
            root_policy_temp: 1.1,
            forced_k: 2.0,
            max_nodes: 5_000,
            max_memory: 0,
            gumbel: false,
            gumbel_m: 16,
            prove_wins: true,
            c_visit: 50.0,
            c_scale: 0.1,
            turns_slope: 0.0,
            turns_cap: 0.03,
            turns_threshold: 0.95,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub action: Action,
    pub logit: f32,
    pub prior: f32,
    pub n: u32,
    pub child: u32,
    /// True if taking this action ends the turn (the child's value is from
    /// the opponent's view).
    pub flips: bool,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub state: State,
    pub edges: Vec<Edge>,
    /// 1 + Σ edge visits once evaluated; 0 before.
    pub n: u32,
    /// The network's value for the side to move.
    pub u: f32,
    pub q: f32,
    /// The mean square of the values Q is the mean of (read it with
    /// [`Node::mean_square`]).
    q_sq: f32,
    /// Turns left in the game: the mean, over the network's estimate
    /// here and the playouts that came through, of the turns left where
    /// each playout ended plus the turns it took to get there. (Not
    /// recomputed from the children as Q is: positions can repeat within
    /// the graph, and a sum around such a loop has no bound.)
    pub turns: f32,
    /// The samples in `turns`.
    pub turns_n: u32,
    pub evaluated: bool,
    pub terminal: Option<f32>,
    /// Waiting for an evaluation in a gathered batch.
    pub pending: bool,
    /// Pruned for memory ([`Tree::shrink`]): its edges are gone and its
    /// N, Q and turns left stand for what its subtree had found. A
    /// playout that reaches it has it evaluated again and expanded.
    pub collapsed: bool,
    /// What a collapsed node's subtree knew once it's expanded again:
    /// `ghost_n` visits worth `ghost_q`, which count in its value until
    /// as many new visits have come through its children.
    pub ghost_n: u32,
    pub ghost_q: f32,
    ghost_q_sq: f32,
}

impl Node {
    fn new(state: State) -> Node {
        let terminal = state.terminal_value();
        Node {
            state,
            edges: Vec::new(),
            n: 0,
            u: 0.0,
            q: terminal.unwrap_or(0.0),
            q_sq: 0.0,
            turns: 0.0,
            turns_n: 0,
            evaluated: terminal.is_some(),
            terminal,
            pending: false,
            collapsed: false,
            ghost_n: 0,
            ghost_q: 0.0,
            ghost_q_sq: 0.0,
        }
    }

    /// The mean square of the playouts' values: all ±1 once proven.
    fn mean_square(&self) -> f32 {
        if self.terminal.is_some() { self.q * self.q } else { self.q_sq }
    }

    /// The standard deviation of the playouts' values, as KataGo estimates
    /// it: with `weight` more playouts of standard deviation `prior`
    /// around the same mean, and `prior` itself before the second playout.
    pub fn stdev(&self, prior: f32, weight: f32) -> f32 {
        if self.n <= 1 {
            return prior;
        }
        let n = self.n as f32;
        let variance = (self.mean_square() - self.q * self.q).max(0.0);
        // KataGo's ((q² + prior²)·w + mean_square·n) / (w + n − 1) − q²,
        // rearranged so that no large terms cancel.
        ((prior * prior * weight + variance * n + self.q * self.q) / (weight + n - 1.0)).sqrt()
    }
}

/// What a playout needs next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Playout {
    /// The node to evaluate with the network.
    Evaluate(u32),
    /// The playout ended without an evaluation (a terminal, or a child that
    /// already knew enough); its values are backed up.
    Done,
}

/// Nodes in fixed-size chunks: the store grows without copying (a vector
/// of millions of nodes briefly needs twice its size to grow) and gives
/// memory back as [`Tree::shrink`] drops chunks.
#[derive(Clone, Debug, Default)]
pub struct Nodes {
    chunks: Vec<Vec<Node>>,
    len: usize,
}

// Small in tests, so that a test-sized tree spans many chunks.
const CHUNK_BITS: u32 = if cfg!(test) { 6 } else { 14 };
const CHUNK: usize = 1 << CHUNK_BITS;

impl Nodes {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, node: Node) {
        if self.len.is_multiple_of(CHUNK) {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        self.chunks.last_mut().expect("a chunk").push(node);
        self.len += 1;
    }

    pub fn iter(&self) -> impl Iterator<Item = &Node> {
        self.chunks.iter().flatten()
    }

    fn swap(&mut self, a: usize, b: usize) {
        let (ca, cb) = (a >> CHUNK_BITS, b >> CHUNK_BITS);
        let (ia, ib) = (a & (CHUNK - 1), b & (CHUNK - 1));
        if ca == cb {
            self.chunks[ca].swap(ia, ib);
        } else {
            let (lo, hi, il, ih) = if ca < cb { (ca, cb, ia, ib) } else { (cb, ca, ib, ia) };
            let (x, y) = self.chunks.split_at_mut(hi);
            std::mem::swap(&mut x[lo][il], &mut y[0][ih]);
        }
    }

    fn truncate(&mut self, len: usize) {
        let keep = len.div_ceil(CHUNK);
        self.chunks.truncate(keep);
        if let Some(last) = self.chunks.last_mut() {
            last.truncate(len - (keep - 1) * CHUNK);
        }
        self.len = len.min(self.len);
    }

    /// The bytes the chunks take.
    fn bytes(&self) -> usize {
        self.chunks.len() * CHUNK * std::mem::size_of::<Node>()
    }
}

impl std::ops::Index<usize> for Nodes {
    type Output = Node;
    fn index(&self, i: usize) -> &Node {
        &self.chunks[i >> CHUNK_BITS][i & (CHUNK - 1)]
    }
}

impl std::ops::IndexMut<usize> for Nodes {
    fn index_mut(&mut self, i: usize) -> &mut Node {
        &mut self.chunks[i >> CHUNK_BITS][i & (CHUNK - 1)]
    }
}

#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub nodes: Nodes,
    /// Edge slots allocated over all nodes (for [`Tree::bytes`]).
    edge_slots: usize,
    /// Every root set since the tree was last pruned to one: the
    /// positions memory pruning keeps whole.
    roots: Vec<u32>,
    /// Memory prunes so far and the visit cutoff of the last.
    pub shrinks: u32,
    pub shrink_cutoff: u32,
    index: HashMap<u64, u32>,
    pub root: u32,
    path: Vec<(u32, usize)>,
    pending: u32,
    /// Forced playouts at the root (full searches).
    pub forced: bool,
    /// The root's Gumbel state, in Gumbel mode.
    gumbel: Option<GumbelRoot>,
    /// Don't prove wins or losses (for the plain-AlphaZero baseline).
    pub no_proofs: bool,
    /// Leaves gathered for one batched evaluation, with their paths.
    batch: Vec<(u32, Vec<(u32, usize)>)>,
    /// The network gives turns left, so the turns-left utility can apply.
    pub turns_known: bool,
    /// Playouts backed up since the root was set, the sum of their
    /// depths (in steps from the root) and the deepest.
    pub depth_playouts: u64,
    pub depth_sum: u64,
    pub depth_max: usize,
}

#[derive(Clone, Debug, Default)]
struct GumbelRoot {
    /// Gumbel noise per root edge (zero when not exploring).
    g: Vec<f32>,
    /// The visit count the next root simulation's action must have
    /// (sequential halving's schedule).
    schedule: Vec<u32>,
    sims: usize,
}

/// mctx's `get_sequence_of_considered_visits`: sequential halving over `m`
/// actions with `n` simulations.
fn halving_schedule(m: usize, n: usize) -> Vec<u32> {
    if m <= 1 {
        return (0..n as u32).collect();
    }
    let log2max = (m as f64).log2().ceil() as usize;
    let mut seq = Vec::with_capacity(n);
    let mut visits = vec![0u32; m];
    let mut considered = m;
    while seq.len() < n {
        let extra = (n / (log2max * considered)).max(1);
        for _ in 0..extra {
            seq.extend_from_slice(&visits[..considered]);
            for v in &mut visits[..considered] {
                *v += 1;
            }
        }
        considered = (considered / 2).max(2);
    }
    seq.truncate(n);
    seq
}

fn puct(q: f32, prior: f32, n: u32, sqrt_total: f32, c: f32) -> f32 {
    q + c * prior * sqrt_total / (1.0 + n as f32)
}

impl Tree {
    pub fn new() -> Tree {
        Tree { root: NONE, pending: NONE, ..Default::default() }
    }

    /// The repetition keys of the turn starts on the current path after
    /// the root, and of `also` if it's one.
    fn path_starts(&self, also: u32) -> Vec<u64> {
        let mut out = Vec::new();
        for id in self.path.iter().map(|&(id, _)| id).chain((also != NONE).then_some(also)) {
            let s = &self.nodes[id as usize].state;
            if id != self.root && s.is_turn_start() {
                out.push(repetition_key(&s.board, s.side));
            }
        }
        out
    }

    fn node_for(&mut self, state: State) -> u32 {
        let key = state.key();
        if let Some(&id) = self.index.get(&key) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node::new(state));
        self.index.insert(key, id);
        id
    }

    /// Makes `state` the root, keeping what's known about it. Prunes the tree
    /// to the nodes the root reaches when it has grown past `max_nodes`.
    pub fn set_root(&mut self, state: State, reps: &impl Repetitions, max_nodes: usize) {
        self.gumbel = None;
        self.depth_playouts = 0;
        self.depth_sum = 0;
        self.depth_max = 0;
        self.root = self.node_for(state);
        if !self.roots.contains(&self.root) {
            self.roots.push(self.root);
        }
        let root = &mut self.nodes[self.root as usize];
        if root.collapsed {
            // Pruned for memory: evaluated again before the search, its
            // proof (if any) found again from its children.
            root.evaluated = false;
            root.terminal = state.terminal_value();
        }
        // The node may come from a transposition with a different history,
        // and the game's history has grown since it was expanded: drop
        // edges the repetition rule now forbids. That goes for a proven
        // node too (one proven in an earlier turn's search), whose proof
        // may rest on an edge that's gone: it is searched again.
        let root = &mut self.nodes[self.root as usize];
        root.state = state;
        if root.evaluated && state.terminal_value().is_none() {
            let legal: Vec<Action> = state.legal_actions(reps).into_iter().map(|(a, _)| a).collect();
            let before = root.edges.len();
            root.edges.retain(|e| legal.contains(&e.action));
            if root.edges.len() < before && root.terminal.is_some() {
                root.terminal = None;
                if root.edges.is_empty() {
                    // Every continuation is closed off: a loss, as in expand.
                    root.terminal = Some(-1.0);
                    root.u = -1.0;
                    root.q = -1.0;
                    root.turns = 0.0;
                }
            }
        }
        if self.nodes.len() > max_nodes {
            self.prune();
        }
    }

    pub fn root_node(&self) -> &Node {
        &self.nodes[self.root as usize]
    }

    /// Keeps only the nodes reachable from the root.
    fn prune(&mut self) {
        self.roots = vec![self.root];
        let mut mark = vec![DROP; self.nodes.len()];
        self.mark_from_roots(0, &mut mark);
        self.compact(&mark);
    }

    /// The bytes the tree takes: its nodes, their edges and the index.
    pub fn bytes(&self) -> usize {
        self.nodes.bytes()
            + self.edge_slots * std::mem::size_of::<Edge>()
            + index_bytes(self.index.capacity())
    }

    /// Marks what pruning at visit cutoff `cutoff` keeps: from the roots,
    /// nodes with at least `cutoff` visits whole ([`KEEP`]), and the
    /// children they lead to with fewer as collapsed shells ([`SHELL`]).
    /// The roots are kept whole whatever their visits. Returns the bytes
    /// of the nodes and edges kept.
    fn mark_from_roots(&self, cutoff: u32, mark: &mut [u8]) -> usize {
        mark.fill(DROP);
        let mut stack = Vec::new();
        for &r in &self.roots {
            if mark[r as usize] != KEEP {
                mark[r as usize] = KEEP;
                stack.push(r);
            }
        }
        let (mut nodes, mut slots) = (0usize, 0usize);
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id as usize];
            nodes += 1;
            slots += node.edges.capacity();
            for e in &node.edges {
                let c = e.child;
                if c == NONE || mark[c as usize] == KEEP {
                    continue;
                }
                if self.nodes[c as usize].n >= cutoff {
                    mark[c as usize] = KEEP;
                    stack.push(c);
                } else if mark[c as usize] == DROP {
                    mark[c as usize] = SHELL;
                    nodes += 1;
                }
            }
        }
        nodes.div_ceil(CHUNK) * CHUNK * std::mem::size_of::<Node>() + slots * std::mem::size_of::<Edge>()
    }

    /// Prunes for memory, down to [`SHRINK_TO`] of `max_memory`: the
    /// lowest visit cutoff that fits, by [`Tree::mark_from_roots`]. A
    /// shell keeps its N, Q and turns left, so its parents' values stand,
    /// and the index still finds it from any path. Nodes only shells led
    /// to are dropped (garbage, unreachable from any root, too). Only
    /// between batches: nothing may be pending.
    pub fn shrink(&mut self, max_memory: usize) {
        assert!(self.batch.is_empty() && self.pending == NONE, "shrink with evaluations pending");
        let target =
            ((max_memory as f64 * SHRINK_TO) as usize).saturating_sub(index_bytes(self.index.capacity()));
        let mut mark = vec![DROP; self.nodes.len()];
        let mut cutoff = 1u32;
        loop {
            if self.mark_from_roots(cutoff, &mut mark) <= target || cutoff == u32::MAX {
                break;
            }
            cutoff = cutoff.saturating_add((cutoff / 2).max(1));
        }
        self.shrinks += 1;
        self.shrink_cutoff = cutoff;
        self.compact(&mark);
    }

    /// Drops the nodes `mark` drops and collapses its shells, in place
    /// (keeping the nodes' order), then renumbers the edges, the index
    /// and the roots.
    fn compact(&mut self, mark: &[u8]) {
        let len = self.nodes.len();
        let mut remap = vec![NONE; len];
        let mut j = 0;
        for i in 0..len {
            if mark[i] == DROP {
                continue;
            }
            remap[i] = j as u32;
            if mark[i] == SHELL {
                let node = &mut self.nodes[i];
                if !node.edges.is_empty() {
                    node.collapsed = true;
                }
                self.edge_slots -= node.edges.capacity();
                node.edges = Vec::new();
            }
            if i != j {
                self.nodes.swap(i, j);
            }
            j += 1;
        }
        for i in j..len {
            self.edge_slots -= self.nodes[i].edges.capacity();
        }
        self.nodes.truncate(j);
        for i in 0..j {
            for e in &mut self.nodes[i].edges {
                if e.child != NONE {
                    e.child = remap[e.child as usize];
                    debug_assert_ne!(e.child, NONE, "a kept node's child was dropped");
                }
            }
        }
        self.index.retain(|_, id| {
            *id = remap[*id as usize];
            *id != NONE
        });
        self.roots = self.roots.iter().map(|&r| remap[r as usize]).filter(|&r| r != NONE).collect();
        self.root = if self.root == NONE { NONE } else { remap[self.root as usize] };
        self.pending = NONE;
    }

    /// The node waiting for an evaluation.
    pub fn pending_node(&self) -> u32 {
        self.pending
    }

    /// Runs up to `max` playouts, gathering distinct leaves to evaluate in
    /// one batch. A leaf waiting for its evaluation counts as a loss to the
    /// parent choosing it again (virtual loss), and a playout that reaches
    /// one anyway ends the gathering (its visits are taken back). Returns
    /// the leaves, in the order [`Tree::expand_gathered`] wants their
    /// outputs, and the number of playouts that ended without needing one.
    pub fn gather(&mut self, reps: &impl Repetitions, cfg: &SearchConfig, max: usize) -> (Vec<u32>, u32) {
        if cfg.max_memory > 0 && self.batch.is_empty() && self.bytes() > cfg.max_memory {
            self.shrink(cfg.max_memory);
        }
        let mut done = 0;
        for _ in 0..max {
            match self.playout(reps, cfg) {
                Playout::Done => done += 1,
                Playout::Evaluate(id) => {
                    self.pending = NONE;
                    if self.nodes[id as usize].pending {
                        for &(n, e) in &self.path {
                            self.nodes[n as usize].edges[e].n -= 1;
                        }
                        self.path.clear();
                        break;
                    }
                    self.nodes[id as usize].pending = true;
                    let path = std::mem::take(&mut self.path);
                    self.batch.push((id, path));
                }
            }
        }
        (self.batch.iter().map(|b| b.0).collect(), done)
    }

    /// Evaluations for the gathered leaves, in order: `logits` is
    /// leaves × `NUM_ACTIONS`, and `turns` is the turns left in the game
    /// for each leaf, or empty from a network that doesn't give them.
    pub fn expand_gathered(
        &mut self,
        reps: &impl Repetitions,
        logits: &[f32],
        values: &[f32],
        turns: &[f32],
    ) {
        self.turns_known = !turns.is_empty();
        let batch = std::mem::take(&mut self.batch);
        let width = clew_core::NUM_ACTIONS;
        for (k, (id, path)) in batch.into_iter().enumerate() {
            self.nodes[id as usize].pending = false;
            self.pending = id;
            self.path = path;
            let left = turns.get(k).copied().unwrap_or(0.0).max(0.0);
            self.expand_with_turns(reps, &logits[k * width..(k + 1) * width], values[k], left);
        }
    }

    /// Runs one playout from the root until it needs an evaluation or ends.
    pub fn playout(&mut self, reps: &impl Repetitions, cfg: &SearchConfig) -> Playout {
        self.path.clear();
        let mut id = self.root;
        loop {
            let node = &self.nodes[id as usize];
            if node.terminal.is_some() {
                // A terminal root, or a terminal reached directly.
                self.backup();
                return Playout::Done;
            }
            if !node.evaluated || node.collapsed {
                self.pending = id;
                return Playout::Evaluate(id);
            }
            if node.edges.is_empty() {
                // No legal action but not terminal can't happen: expand()
                // marks such nodes lost.
                self.backup();
                return Playout::Done;
            }
            let is_root = id == self.root;
            let e = self.select(id, is_root, cfg);
            let (action, child) = {
                let edge = &mut self.nodes[id as usize].edges[e];
                edge.n += 1;
                (edge.action, edge.child)
            };
            self.path.push((id, e));
            let child = if child == NONE {
                let state = self.nodes[id as usize].state;
                let starts = self.path_starts(NONE);
                let Some(next) = state.play(action, &PathReps { game: reps, path: &starts }) else {
                    // Legal when the node was expanded, but not now (a
                    // root whose history the key doesn't tell apart, as
                    // a position set up with none): drop the edge.
                    self.path.pop();
                    self.nodes[id as usize].edges.remove(e);
                    self.backup();
                    return Playout::Done;
                };
                let c = self.node_for(next);
                self.nodes[id as usize].edges[e].child = c;
                c
            } else {
                child
            };
            let edge_n = self.nodes[id as usize].edges[e].n;
            let cn = &mut self.nodes[child as usize];
            if cn.terminal.is_some() {
                cn.n += 1;
                self.backup();
                return Playout::Done;
            }
            if cn.evaluated && cn.n >= edge_n {
                // The child already has the visits this edge asks of it.
                self.backup();
                return Playout::Done;
            }
            id = child;
        }
    }

    fn select(&mut self, id: u32, is_root: bool, cfg: &SearchConfig) -> usize {
        if cfg.gumbel {
            return if is_root && self.gumbel.is_some() {
                self.select_gumbel_root(cfg)
            } else {
                self.select_gumbel(id, cfg)
            };
        }
        let node = &self.nodes[id as usize];
        let total: u32 = node.edges.iter().map(|e| e.n).sum();
        let sqrt_total = (total.max(1) as f32).sqrt();
        if is_root && self.forced {
            // Forced playouts: the most prior-weighted edge below its quota.
            let mut best = None;
            for (i, e) in node.edges.iter().enumerate() {
                let quota = (cfg.forced_k * e.prior * total as f32).sqrt();
                if e.n > 0 && (e.n as f32) < quota && best.is_none_or(|(_, p)| e.prior > p) {
                    best = Some((i, e.prior));
                }
            }
            if let Some((i, _)) = best {
                return i;
            }
        }
        let visited_policy: f32 = node.edges.iter().filter(|e| e.n > 0).map(|e| e.prior).sum();
        let reduction = if is_root { cfg.root_fpu_reduction } else { cfg.fpu_reduction };
        let fpu = node.q - reduction * visited_policy.sqrt();
        let sooner = cfg.turns_slope > 0.0 && self.turns_known;
        let c = cfg.explore_c(node, total);
        // Edges proven lost need no more playouts while another is open.
        let open = node.edges.iter().any(|e| !self.edge_lost(e));
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges.iter().enumerate() {
            if open && self.edge_lost(e) {
                continue;
            }
            let q = if e.n == 0 || e.child == NONE {
                fpu
            } else if !self.nodes[e.child as usize].evaluated || self.nodes[e.child as usize].pending {
                // Waiting for its evaluation: a virtual loss.
                -1.0
            } else {
                let q = self.child_q(e);
                if sooner && q.abs() >= cfg.turns_threshold {
                    let gain = cfg.turns_slope * (node.turns - self.edge_turns(e));
                    q + gain.clamp(-cfg.turns_cap, cfg.turns_cap) * q.signum()
                } else {
                    q
                }
            };
            let score = puct(q, e.prior, e.n, sqrt_total, c);
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// Completed Q-values of a node's edges (parent's view): the child's
    /// value where visited, else the mixed value v_mix.
    fn completed_q(&self, id: u32) -> Vec<f32> {
        let node = &self.nodes[id as usize];
        let mut total_n = 0u32;
        let mut weighted = 0.0;
        let mut visited_p = 0.0;
        let visited: Vec<bool> = node
            .edges
            .iter()
            .map(|e| e.n > 0 && e.child != NONE && self.nodes[e.child as usize].evaluated)
            .collect();
        for (e, &v) in node.edges.iter().zip(&visited) {
            if v {
                total_n += e.n;
                weighted += e.prior * self.child_q(e);
                visited_p += e.prior;
            }
        }
        let v_mix = if visited_p > 0.0 {
            (node.u + total_n as f32 * weighted / visited_p) / (total_n as f32 + 1.0)
        } else {
            node.u
        };
        node.edges.iter().zip(&visited).map(|(e, &v)| if v { self.child_q(e) } else { v_mix }).collect()
    }

    /// σ(q) of the Gumbel paper, with values mapped from [-1, 1] to [0, 1].
    fn sigma(cfg: &SearchConfig, max_n: u32, q: f32) -> f32 {
        (cfg.c_visit + max_n as f32) * cfg.c_scale * (q + 1.0) * 0.5
    }

    /// Logits plus σ(completed Q): the improved policy's logits.
    fn improved_logits(&self, id: u32, cfg: &SearchConfig) -> Vec<f32> {
        let node = &self.nodes[id as usize];
        let max_n = node.edges.iter().map(|e| e.n).max().unwrap_or(0);
        let cq = self.completed_q(id);
        node.edges.iter().zip(cq).map(|(e, q)| e.logit + Self::sigma(cfg, max_n, q)).collect()
    }

    /// Below the root: argmax of π'(a) − N(a)/(1 + ΣN).
    fn select_gumbel(&self, id: u32, cfg: &SearchConfig) -> usize {
        let logits = self.improved_logits(id, cfg);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let node = &self.nodes[id as usize];
        let total: u32 = node.edges.iter().map(|e| e.n).sum();
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges.iter().enumerate() {
            let score = exps[i] / sum - e.n as f32 / (1.0 + total as f32);
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// At the root: sequential halving over the Gumbel-top-m actions.
    fn select_gumbel_root(&mut self, cfg: &SearchConfig) -> usize {
        let root = self.root;
        let logits = self.improved_logits(root, cfg);
        let gr = self.gumbel.as_mut().unwrap();
        let node = &self.nodes[root as usize];
        let max_n = node.edges.iter().map(|e| e.n).max().unwrap_or(0);
        let target = gr.schedule.get(gr.sims).copied().unwrap_or(max_n);
        gr.sims += 1;
        let mut best = None;
        for (i, e) in node.edges.iter().enumerate() {
            if e.n != target {
                continue;
            }
            let score = gr.g[i] + logits[i];
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((i, score));
            }
        }
        // Past the schedule (or after edges were dropped): the best of the
        // most visited.
        best.map_or_else(|| self.gumbel_choice(cfg), |(i, _)| i)
    }

    /// The Gumbel search's choice: the most visited actions' best
    /// g + logit + σ(q̂).
    pub fn gumbel_choice(&self, cfg: &SearchConfig) -> usize {
        let root = self.root_node();
        let logits = self.improved_logits(self.root, cfg);
        let max_n = root.edges.iter().map(|e| e.n).max().unwrap_or(0);
        let g = self.gumbel.as_ref().map(|gr| &gr.g);
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in root.edges.iter().enumerate() {
            if e.n != max_n {
                continue;
            }
            let score = g.map_or(0.0, |g| g.get(i).copied().unwrap_or(0.0)) + logits[i];
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// Prepares a Gumbel search at the (evaluated) root: priors at
    /// temperature 1, Gumbel noise (scale `noise`, 0 to play best), and the
    /// halving schedule for `budget` simulations.
    pub fn prepare_gumbel_root(&mut self, cfg: &SearchConfig, budget: u32, noise: f32, rng: &mut Rng) {
        self.forced = false;
        let root = &mut self.nodes[self.root as usize];
        set_priors(&mut root.edges, 1.0);
        let k = root.edges.len();
        let g = (0..k)
            .map(|_| {
                let u = rng.uniform().clamp(1e-12, 1.0 - 1e-12);
                noise * (-(-u.ln()).ln()) as f32
            })
            .collect();
        let m = cfg.gumbel_m.min(k);
        self.gumbel = Some(GumbelRoot { g, schedule: halving_schedule(m, budget as usize), sims: 0 });
    }

    /// The Gumbel search's policy target: softmax(logits + σ(completed Q))
    /// over the root's legal actions.
    pub fn gumbel_policy_target(&self, cfg: &SearchConfig) -> Vec<(u16, f32)> {
        let root = self.root_node();
        // A proven win keeps only its winning edge; a proven loss's target
        // is the search's as usual.
        if root.terminal == Some(1.0) {
            return root.edges.iter().take(1).map(|e| (e.action.index() as u16, 1.0)).collect();
        }
        let logits = self.improved_logits(self.root, cfg);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        root.edges.iter().zip(exps).map(|(e, x)| (e.action.index() as u16, x / sum)).collect()
    }

    /// The child's value from the parent's view.
    fn child_q(&self, e: &Edge) -> f32 {
        let q = self.nodes[e.child as usize].q;
        if e.flips { -q } else { q }
    }

    /// The value of taking an edge, from the view of the side choosing it,
    /// once its child has been evaluated.
    pub fn edge_value(&self, e: &Edge) -> Option<f32> {
        (e.child != NONE && self.nodes[e.child as usize].evaluated).then(|| self.child_q(e))
    }

    /// Turns left in the game after taking an edge to an evaluated child.
    fn edge_turns(&self, e: &Edge) -> f32 {
        self.nodes[e.child as usize].turns + if e.flips { 1.0 } else { 0.0 }
    }

    /// The edge leads to a proven win for the side choosing it.
    fn edge_won(&self, e: &Edge) -> bool {
        e.child != NONE && self.nodes[e.child as usize].terminal.is_some() && self.child_q(e) >= 1.0
    }

    /// The edge leads to a proven loss for the side choosing it.
    fn edge_lost(&self, e: &Edge) -> bool {
        e.child != NONE && self.nodes[e.child as usize].terminal.is_some() && self.child_q(e) <= -1.0
    }

    /// Weights for sampling the edge to take at node `id` at temperature
    /// `temp` (above 0): each edge's visits to the power 1/`temp`, or its
    /// prior's when no edge has a visit (a search of one playout), and 0
    /// for an edge proven lost. None where the choice should be
    /// [`Tree::best_edge`]'s: a proven node, or nothing left to sample.
    pub fn move_weights(&self, id: u32, temp: f64) -> Option<Vec<f64>> {
        let node = &self.nodes[id as usize];
        if temp <= 0.0 || node.terminal.is_some() || node.edges.len() < 2 {
            return None;
        }
        let visited = node.edges.iter().any(|e| e.n > 0);
        let w: Vec<f64> = node
            .edges
            .iter()
            .map(|e| {
                if self.edge_lost(e) {
                    return 0.0;
                }
                let base = if visited { e.n as f64 } else { e.prior as f64 };
                base.powf(1.0 / temp)
            })
            .collect();
        (w.iter().sum::<f64>() > 0.0 && w.iter().all(|x| x.is_finite())).then_some(w)
    }

    /// The edge to take at node `id`: the most visited (the higher prior on
    /// a tie, then the first) of those not proven lost, or, at a proven
    /// loss, the one that holds out longest. An edge proven lost keeps the
    /// visits it had before its proof, and can still have the most.
    pub fn best_edge(&self, id: u32) -> Option<usize> {
        let node = &self.nodes[id as usize];
        let lost = node.terminal == Some(-1.0) && node.state.terminal_value().is_none();
        let open = node.edges.iter().any(|e| !self.edge_lost(e));
        (0..node.edges.len()).filter(|&i| !(open && self.edge_lost(&node.edges[i]))).max_by(|&a, &b| {
            let (x, y) = (&node.edges[a], &node.edges[b]);
            let longer = if lost {
                let turns = |e: &Edge| if e.child == NONE { 0.0 } else { self.edge_turns(e) };
                turns(x).total_cmp(&turns(y))
            } else {
                std::cmp::Ordering::Equal
            };
            longer.then(x.n.cmp(&y.n)).then(x.prior.total_cmp(&y.prior)).then(b.cmp(&a))
        })
    }

    /// Recomputes N and Q along the current path, leaf first, and gives
    /// each node on it the playout's turns left. A node with a child proven
    /// won for it becomes proven won too, and one whose every child is
    /// proven lost for it becomes proven lost, as far off as the longest.
    fn backup(&mut self) {
        let depth = self.path.len();
        self.depth_playouts += 1;
        self.depth_sum += depth as u64;
        self.depth_max = self.depth_max.max(depth);
        // Turns left where the playout ended: a new leaf's estimate, 0 at
        // a terminal, or what a child that needed no more visits has.
        let mut left = self.path.last().map_or(0.0, |&(id, e)| {
            let child = self.nodes[id as usize].edges.get(e).map_or(NONE, |e| e.child);
            if child == NONE { self.nodes[id as usize].turns } else { self.nodes[child as usize].turns }
        });
        for i in (0..self.path.len()).rev() {
            let (id, e) = self.path[i];
            let node = &self.nodes[id as usize];
            // (A node proven won since this path was gathered has lost
            // the edge; its own turns left stand.)
            if node.edges.get(e).is_some_and(|e| e.flips) {
                left += 1.0;
            }
            if node.terminal.is_none() && !self.no_proofs {
                if let Some(w) = node.edges.iter().position(|e| self.edge_won(e)) {
                    let turns = self.edge_turns(&node.edges[w]);
                    self.edge_slots -= node.edges.capacity() - 1;
                    prove_win(&mut self.nodes[id as usize], w, turns);
                    left = turns;
                    continue;
                }
                if !node.edges.is_empty() && node.edges.iter().all(|e| self.edge_lost(e)) {
                    let turns = node.edges.iter().map(|e| self.edge_turns(e)).fold(0.0, f32::max);
                    let node = &mut self.nodes[id as usize];
                    node.terminal = Some(-1.0);
                    node.u = -1.0;
                    node.q = -1.0;
                    node.turns = turns;
                    left = turns;
                    continue;
                }
            }
            let node = &self.nodes[id as usize];
            let mut n = 1u32;
            let mut sum = node.u;
            let mut sum_sq = node.u * node.u;
            for e in &node.edges {
                if e.n > 0 && e.child != NONE {
                    let child = &self.nodes[e.child as usize];
                    if child.evaluated {
                        n += e.n;
                        sum += e.n as f32 * self.child_q(e);
                        sum_sq += e.n as f32 * child.mean_square();
                    }
                }
            }
            // A pruned subtree's visits count until new ones replace them.
            let ghost = node.ghost_n.saturating_sub(n - 1);
            n += ghost;
            sum += ghost as f32 * node.ghost_q;
            sum_sq += ghost as f32 * node.ghost_q_sq;
            let node = &mut self.nodes[id as usize];
            node.n = n;
            node.q = sum / n as f32;
            node.q_sq = sum_sq / n as f32;
            if node.terminal.is_some() {
                left = node.turns;
            } else {
                node.turns_n += 1;
                node.turns += (left - node.turns) / node.turns_n as f32;
            }
        }
        self.path.clear();
    }

    /// Gives the pending node its evaluation: `logits` over all action
    /// indices and the value for its side to move. Then backs up.
    pub fn expand(&mut self, reps: &impl Repetitions, logits: &[f32], value: f32) {
        self.expand_with_turns(reps, logits, value, 0.0);
    }

    /// [`Tree::expand`] with the network's turns left in the game.
    pub fn expand_with_turns(&mut self, reps: &impl Repetitions, logits: &[f32], value: f32, turns: f32) {
        let id = self.pending;
        assert_ne!(id, NONE, "no evaluation pending");
        self.pending = NONE;
        let state = self.nodes[id as usize].state;
        let starts = self.path_starts(id);
        let legal = state.legal_actions(&PathReps { game: reps, path: &starts });
        let node = &mut self.nodes[id as usize];
        let collapsed = std::mem::take(&mut node.collapsed);
        if collapsed {
            // Expanded again after pruning: what its subtree had found
            // stays as a ghost beside the new children, and so do its
            // turns left.
            let (n, q, u) = (node.n, node.q, node.u);
            let q_sq = node.mean_square();
            node.ghost_n = n.saturating_sub(1);
            node.ghost_q = if n > 1 { ((q * n as f32 - u) / (n - 1) as f32).clamp(-1.0, 1.0) } else { 0.0 };
            node.ghost_q_sq =
                if n > 1 { ((q_sq * n as f32 - u * u) / (n - 1) as f32).clamp(0.0, 1.0) } else { 0.0 };
        }
        node.evaluated = true;
        node.n = 1 + node.ghost_n;
        node.u = value;
        node.q = (value + node.ghost_n as f32 * node.ghost_q) / node.n as f32;
        node.q_sq = (value * value + node.ghost_n as f32 * node.ghost_q_sq) / node.n as f32;
        if !collapsed {
            node.turns = turns;
            node.turns_n = 1;
        }
        if legal.is_empty() {
            // Every continuation is closed off (by repetition): a loss.
            node.terminal = Some(-1.0);
            node.u = -1.0;
            node.q = -1.0;
            node.turns = 0.0;
        }
        node.edges = legal
            .iter()
            .map(|(a, next)| Edge {
                action: *a,
                logit: logits[a.index()],
                prior: 0.0,
                n: 0,
                child: NONE,
                flips: next.side != state.side,
            })
            .collect();
        set_priors(&mut node.edges, 1.0);
        self.edge_slots += node.edges.capacity();
        // An action that wins at once (the turn ends with our goal, their
        // last rabbit gone, or them immobilized) makes the node a proven
        // win, with no search needed: exact lookahead from the rules.
        let proofs = !self.no_proofs;
        if let Some(i) = legal
            .iter()
            .position(|(_, next)| proofs && next.side != state.side && next.terminal_value() == Some(-1.0))
        {
            self.edge_slots -= node.edges.capacity() - 1;
            prove_win(node, i, 1.0);
        }
        self.backup();
    }

    /// Prepares the (evaluated) root for a search: its priors at the root
    /// temperature, with Dirichlet noise for full searches.
    pub fn prepare_root(&mut self, cfg: &SearchConfig, full: bool, rng: &mut Rng) {
        self.gumbel = None;
        self.forced = full;
        let root = &mut self.nodes[self.root as usize];
        let temp = if full { cfg.root_policy_temp } else { 1.0 };
        set_priors(&mut root.edges, temp);
        if full && root.edges.len() > 1 {
            let alpha = cfg.dirichlet_total_alpha / root.edges.len() as f64;
            let noise = rng.dirichlet(alpha, root.edges.len());
            for (e, x) in root.edges.iter_mut().zip(noise) {
                e.prior = (1.0 - cfg.noise_fraction) * e.prior + cfg.noise_fraction * x as f32;
            }
        }
    }

    /// The root's visit counts with forced playouts pruned (KataGo's policy
    /// target pruning), as (action index, visits).
    pub fn policy_target(&self, cfg: &SearchConfig) -> Vec<(u16, f32)> {
        let root = self.root_node();
        // A proven win keeps only its winning edge; a proven loss's target
        // is the search's as usual.
        if root.terminal == Some(1.0) {
            return root.edges.iter().take(1).map(|e| (e.action.index() as u16, 1.0)).collect();
        }
        let total: u32 = root.edges.iter().map(|e| e.n).sum();
        let Some(best) = (0..root.edges.len()).max_by_key(|&i| root.edges[i].n) else { return Vec::new() };
        let sqrt_total = (total.max(1) as f32).sqrt();
        let c = cfg.explore_c(root, total);
        let b = &root.edges[best];
        let best_score = puct(self.edge_q(b), b.prior, b.n, sqrt_total, c);
        root.edges
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.n == 0 {
                    return None;
                }
                let mut n = e.n as f32;
                if i != best && self.forced {
                    let forced = (cfg.forced_k * e.prior * total as f32).sqrt().floor() as u32;
                    let q = self.edge_q(e);
                    let mut m = forced.min(e.n);
                    while m > 0 && puct(q, e.prior, e.n - m, sqrt_total, c) >= best_score {
                        m -= 1;
                    }
                    n = (e.n - m) as f32;
                    if n <= 1.0 {
                        return None;
                    }
                }
                Some((e.action.index() as u16, n))
            })
            .collect()
    }

    fn edge_q(&self, e: &Edge) -> f32 {
        if e.child == NONE || !self.nodes[e.child as usize].evaluated {
            self.root_node().q
        } else {
            self.child_q(e)
        }
    }
}

/// Makes `node` a proven win through edge `i`, `turns` turns away: that
/// edge alone remains.
fn prove_win(node: &mut Node, i: usize, turns: f32) {
    let mut e = node.edges.swap_remove(i);
    e.prior = 1.0;
    node.edges = vec![e];
    node.terminal = Some(1.0);
    node.u = 1.0;
    node.q = 1.0;
    node.turns = turns;
}

/// Priors from the edges' logits at temperature `temp`.
fn set_priors(edges: &mut [Edge], temp: f32) {
    if edges.is_empty() {
        return;
    }
    let max = edges.iter().map(|e| e.logit).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for e in edges.iter_mut() {
        e.prior = ((e.logit - max) / temp).exp();
        sum += e.prior;
    }
    for e in edges.iter_mut() {
        e.prior /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clew_core::{Game, NUM_ACTIONS, NoRepetitions};

    /// Every position has stood twice: no turn may end anywhere.
    struct AllRepeated;

    impl Repetitions for AllRepeated {
        fn count(&self, _key: u64) -> u32 {
            2
        }
    }

    /// A node proven in an earlier search, reused as the root after the
    /// history grew, loses its now-illegal edges and its proof with them.
    #[test]
    fn a_reused_proven_root_drops_edges_the_history_forbids() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["      r ", "        ", "        ", "        ", "    e   ", "        ", "        ", "     ERR"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let start = State::at_turn_start(from_position(&pos), Color::Gold);
        // One step into the turn, so passing ends it.
        let (_, mid) =
            start.legal_actions(&NoRepetitions).into_iter().find(|(a, _)| *a != Action::Pass).unwrap();
        let cfg = SearchConfig::default();
        let mut tree = Tree::new();
        tree.set_root(mid, &NoRepetitions, cfg.max_nodes);
        assert!(matches!(tree.playout(&NoRepetitions, &cfg), Playout::Evaluate(_)));
        tree.expand(&NoRepetitions, &vec![0.0; NUM_ACTIONS], 0.0);
        assert!(tree.root_node().edges.iter().any(|e| e.action == Action::Pass));
        let root = tree.root as usize;
        tree.nodes[root].terminal = Some(1.0);
        tree.set_root(mid, &AllRepeated, cfg.max_nodes);
        let root = tree.root_node();
        assert!(root.edges.iter().all(|e| e.action != Action::Pass), "pass would end on a third repetition");
        assert!(!root.edges.is_empty());
        assert_eq!(root.terminal, None, "the proof may have used the pass");
    }

    /// Repetition in the search: on a sparse board, after the game has
    /// already been back to its start once, every node's edges are the
    /// turns legal after the game's history plus whichever path reached
    /// it, and its repetition input is right, so nodes shared by several
    /// paths are right for each of them.
    #[test]
    fn the_search_applies_repetition_along_its_paths() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["r      r", "   e    ", "        ", "        ", "        ", "        ", "   E    ", "R      R"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let mut game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        // Each elephant a step out (d2 and d7 are square 11 to their
        // side), then back.
        for dir in [clew_core::Dir::N, clew_core::Dir::N, clew_core::Dir::S, clew_core::Dir::S] {
            let from = if dir == clew_core::Dir::N { 11 } else { 19 };
            assert!(game.play(Action::Step { from, dir }));
            assert!(game.play(Action::Pass));
        }
        assert_eq!(game.state.board, game.moves[0].0.board, "back at the start");
        assert!(game.state.repeated);

        let cfg = SearchConfig { prove_wins: false, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.set_root(game.state, &game.reps, usize::MAX);
        // A net that likes the elephants' shuffle, so the search follows
        // it into repetitions.
        let mut liked = vec![0.0; NUM_ACTIONS];
        for a in [
            Action::Step { from: 11, dir: clew_core::Dir::N },
            Action::Step { from: 19, dir: clew_core::Dir::S },
            Action::Pass,
        ] {
            liked[a.index()] = 6.0;
        }
        let mut done = 0;
        while done < 20_000 {
            let (leaves, finished) = tree.gather(&game.reps, &cfg, 16);
            done += finished + leaves.len() as u32;
            if !leaves.is_empty() {
                let logits = liked.repeat(leaves.len());
                tree.expand_gathered(&game.reps, &logits, &vec![0.0; leaves.len()], &[]);
            }
        }

        // Every path from the root (up to a bound), with its turn starts.
        let (mut checked, mut banned, mut repeated) = (0, 0, 0);
        let mut stack = vec![(tree.root, Vec::<u64>::new())];
        while let Some((id, mut path)) = stack.pop() {
            if checked >= 200_000 {
                break;
            }
            let node = &tree.nodes[id as usize];
            let s = node.state;
            if id != tree.root && s.is_turn_start() {
                let key = repetition_key(&s.board, s.side);
                let before = game.reps.count(key) + path.iter().filter(|&&k| k == key).count() as u32;
                assert_eq!(s.repeated, before > 0, "repetition input");
                repeated += usize::from(s.repeated);
                path.push(key);
            }
            if !node.evaluated || node.terminal.is_some() {
                continue;
            }
            checked += 1;
            let reps = PathReps { game: &game.reps, path: &path };
            let legal: std::collections::HashSet<Action> =
                s.legal_actions(&reps).into_iter().map(|(a, _)| a).collect();
            let edges: std::collections::HashSet<Action> = node.edges.iter().map(|e| e.action).collect();
            assert_eq!(edges, legal, "a node's edges after its path");
            let game_only: std::collections::HashSet<Action> =
                s.legal_actions(&game.reps).into_iter().map(|(a, _)| a).collect();
            banned += usize::from(game_only != legal);
            for e in &node.edges {
                if e.child != NONE {
                    stack.push((e.child, path.clone()));
                }
            }
        }
        assert!(banned > 0, "no path ever banned a turn the game alone allows");
        assert!(repeated > 0, "no position below the root stood before");
    }

    /// Gathered batches with virtual loss: distinct leaves per batch, visit
    /// counts that add up, and the same goal found.
    #[test]
    fn gathered_batches_search_soundly() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["      r ", "        ", "R       ", "        ", "    e   ", "        ", "        ", "     ERR"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let cfg = SearchConfig { prove_wins: false, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let mut done = 0u32;
        let mut batches = 0;
        let mut rng = Rng::new(9);
        let mut prepared = false;
        while done < 2000 {
            if !prepared && tree.root_node().evaluated {
                tree.prepare_root(&cfg, false, &mut rng);
                prepared = true;
            }
            let (leaves, finished) = tree.gather(&game.reps, &cfg, 16);
            let mut seen = std::collections::HashSet::new();
            assert!(leaves.iter().all(|l| seen.insert(*l)), "a leaf twice in one batch");
            done += finished + leaves.len() as u32;
            if !leaves.is_empty() {
                batches += 1;
                let logits = vec![0.0; leaves.len() * NUM_ACTIONS];
                tree.expand_gathered(&game.reps, &logits, &vec![0.0; leaves.len()], &[]);
            }
        }
        assert!(batches < 400, "{batches} batches for 2000 playouts");
        let root = tree.root_node();
        let visits: u32 = root.edges.iter().map(|e| e.n).sum();
        assert_eq!(root.n, 1 + visits);
        assert!(tree.nodes.iter().all(|n| !n.pending));
        let best = root.edges.iter().max_by_key(|e| e.n).unwrap();
        assert_eq!(best.action, Action::Step { from: 40, dir: clew_core::Dir::N });
    }

    /// Runs `playouts` in batches of 16 with a made-up network: a value
    /// and logits from each position's key, so that the tree is uneven.
    fn search_hashed(tree: &mut Tree, game: &Game, cfg: &SearchConfig, playouts: u32, rng: &mut Rng) {
        let mut done = 0u32;
        let mut prepared = false;
        while done < playouts {
            if !prepared && tree.root_node().evaluated {
                tree.prepare_root(cfg, false, rng);
                prepared = true;
            }
            let (leaves, finished) = tree.gather(&game.reps, cfg, 16);
            done += finished + leaves.len() as u32;
            if leaves.is_empty() {
                continue;
            }
            let mut logits = vec![0.0; leaves.len() * NUM_ACTIONS];
            let mut values = Vec::new();
            for (k, &id) in leaves.iter().enumerate() {
                let key = tree.nodes[id as usize].state.key();
                values.push(((key % 2001) as f32 / 1000.0 - 1.0) * 0.6);
                for (a, l) in logits[k * NUM_ACTIONS..(k + 1) * NUM_ACTIONS].iter_mut().enumerate() {
                    *l = ((key.rotate_left(a as u32 % 64) ^ a as u64) % 7) as f32 * 0.5;
                }
            }
            tree.expand_gathered(&game.reps, &logits, &values, &[]);
        }
    }

    /// The graph's bookkeeping holds: the index finds every node, edges
    /// lead to nodes, collapsed nodes have no edges, and each expanded
    /// node's N counts its edges' visits and what's left of its ghost.
    fn check_graph(tree: &Tree) {
        assert_eq!(tree.index.len(), tree.nodes.len());
        let mut slots = 0;
        for (i, node) in tree.nodes.iter().enumerate() {
            assert_eq!(tree.index.get(&node.state.key()), Some(&(i as u32)));
            slots += node.edges.capacity();
            assert!(!node.collapsed || node.edges.is_empty());
            for e in &node.edges {
                assert!(e.child == NONE || (e.child as usize) < tree.nodes.len());
            }
            if node.evaluated && !node.collapsed && node.terminal.is_none() && !node.edges.is_empty() {
                let visits: u32 = node
                    .edges
                    .iter()
                    .filter(|e| e.child != NONE && tree.nodes[e.child as usize].evaluated)
                    .map(|e| e.n)
                    .sum();
                assert_eq!(node.n, 1 + visits + node.ghost_n.saturating_sub(visits), "node {i}");
            }
        }
        assert_eq!(slots, tree.edge_slots);
    }

    fn pruning_game() -> Game {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["r r  r r", " c dh  m", "  r    e", "        ", "    E   ", "R  H    ", " C D  M ", "R R  R R"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0)
    }

    #[test]
    fn shrinking_keeps_what_the_root_knows() {
        let game = pruning_game();
        let cfg = SearchConfig { prove_wins: false, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.set_root(game.state, &game.reps, usize::MAX);
        let mut rng = Rng::new(3);
        search_hashed(&mut tree, &game, &cfg, 6000, &mut rng);
        check_graph(&tree);
        let before = tree.bytes();
        let len = tree.nodes.len();
        let root = tree.root_node().clone();
        let children: Vec<(u32, f32)> = root
            .edges
            .iter()
            .filter(|e| e.child != NONE)
            .map(|e| (tree.nodes[e.child as usize].n, tree.nodes[e.child as usize].q))
            .collect();

        tree.shrink(before / 3);
        check_graph(&tree);
        assert!(tree.shrink_cutoff > 1, "cutoff {}", tree.shrink_cutoff);
        assert!(tree.bytes() < before / 3, "{} of {before} bytes", tree.bytes());
        assert!(tree.nodes.len() < len / 2, "{} of {len} nodes", tree.nodes.len());
        let kept = tree.root_node();
        assert_eq!((kept.n, kept.q), (root.n, root.q));
        assert_eq!(kept.edges.len(), root.edges.len());
        let after: Vec<(u32, f32)> = kept
            .edges
            .iter()
            .filter(|e| e.child != NONE)
            .map(|e| (tree.nodes[e.child as usize].n, tree.nodes[e.child as usize].q))
            .collect();
        assert_eq!(after, children);
        assert!(tree.nodes.iter().any(|n| n.collapsed));

        // Searching on expands shells again, their ghosts carrying their
        // old visits, and the cap holds.
        let cap = before / 3;
        let cfg = SearchConfig { max_memory: cap, ..cfg };
        let shrinks = tree.shrinks;
        search_hashed(&mut tree, &game, &cfg, 6000, &mut rng);
        check_graph(&tree);
        assert!(tree.shrinks > shrinks + 1, "{} shrinks", tree.shrinks - shrinks);
        assert!(tree.bytes() < cap + cap / 4, "{} bytes, cap {cap}", tree.bytes());
        assert!(tree.nodes.iter().any(|n| n.ghost_n > 0 && !n.collapsed && !n.edges.is_empty()));
        assert!(tree.root_node().n > root.n + 5000);
    }

    #[test]
    fn a_collapsed_root_is_searched_again() {
        let game = pruning_game();
        let cfg = SearchConfig { prove_wins: false, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.set_root(game.state, &game.reps, usize::MAX);
        let mut rng = Rng::new(5);
        search_hashed(&mut tree, &game, &cfg, 4000, &mut rng);
        tree.shrink(tree.bytes() / 3);
        // The most visited shell: a position the search knew something of.
        let (id, shell) = tree
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.collapsed && n.terminal.is_none())
            .max_by_key(|(_, n)| n.n)
            .map(|(i, n)| (i as u32, n.clone()))
            .unwrap();
        assert!(shell.n > 1);
        tree.set_root(shell.state, &game.reps, usize::MAX);
        assert_eq!(tree.root, id);
        assert!(!tree.root_node().evaluated);
        search_hashed(&mut tree, &game, &cfg, 200, &mut rng);
        check_graph(&tree);
        let root = tree.root_node();
        assert!(root.evaluated && !root.collapsed && !root.edges.is_empty());
        assert_eq!(root.ghost_n, shell.n - 1);
        assert!(root.n >= shell.n + 150, "{} visits, {} before", root.n, shell.n);
    }

    /// Root visits after `playouts` with a network that calls every
    /// position `value` for gold, with a uniform policy, and says the game
    /// ends sooner the further north gold's elephant is.
    fn visits_with_turns_left(cfg: &SearchConfig, value: f32, playouts: u32) -> Vec<(Action, u32)> {
        use clew_core::board::{ELEPHANT, THEM, US};
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["r     er", "        ", "        ", "        ", "        ", "        ", "   E    ", "R      R"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.turns_known = true;
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let logits = vec![0.0; NUM_ACTIONS];
        for _ in 0..playouts {
            if let Playout::Evaluate(id) = tree.playout(&game.reps, cfg) {
                let s = &tree.nodes[id as usize].state;
                let gold = s.side == Color::Gold;
                let elephant = s.board.bb[if gold { US } else { THEM }][ELEPHANT];
                let sq = elephant.trailing_zeros() as usize;
                // Rank 1 is 0; a captured elephant counts as far behind.
                let rank = if elephant == 0 {
                    -4
                } else if gold {
                    (sq / 8) as i32
                } else {
                    7 - (sq / 8) as i32
                };
                let turns = 4.0 + 2.0 * (7 - rank) as f32;
                tree.expand_with_turns(&game.reps, &logits, if gold { value } else { -value }, turns);
            }
        }
        tree.root_node().edges.iter().map(|e| (e.action, e.n)).collect()
    }

    /// In a won position the turns-left utility sends the search toward
    /// the actions that end the game sooner; without it they look alike.
    #[test]
    fn turns_left_utility_prefers_the_sooner_win() {
        let north = Action::Step { from: 11, dir: clew_core::Dir::N };
        let share = |v: &[(Action, u32)]| {
            let total: u32 = v.iter().map(|e| e.1).sum();
            v.iter().find(|e| e.0 == north).unwrap().1 as f32 / total as f32
        };
        let off = visits_with_turns_left(&SearchConfig::default(), 0.98, 3000);
        let cfg = SearchConfig { turns_slope: 0.01, ..SearchConfig::default() };
        let on = visits_with_turns_left(&cfg, 0.98, 3000);
        assert_eq!(on.iter().max_by_key(|e| e.1).unwrap().0, north, "{on:?}");
        assert!(share(&on) > 1.5 * share(&off), "on {} off {}", share(&on), share(&off));
    }

    /// The utility leaves positions that aren't decided alone.
    #[test]
    fn turns_left_utility_is_off_below_its_threshold() {
        let cfg = SearchConfig { turns_slope: 0.01, ..SearchConfig::default() };
        assert_eq!(
            visits_with_turns_left(&cfg, 0.5, 1000),
            visits_with_turns_left(&SearchConfig::default(), 0.5, 1000)
        );
    }

    #[test]
    fn halving_schedule_matches_mctx() {
        assert_eq!(halving_schedule(4, 8), vec![0, 0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(halving_schedule(1, 3), vec![0, 1, 2]);
        let s = halving_schedule(16, 64);
        assert_eq!(s.len(), 64);
        assert_eq!(&s[..16], &[0; 16]);
    }

    #[test]
    fn gumbel_search_finds_a_goal_with_a_blind_network() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["      r ", "        ", "R       ", "        ", "    e   ", "        ", "        ", "     ERR"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let cfg = SearchConfig { gumbel: true, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let logits = vec![0.0; NUM_ACTIONS];
        let mut rng = Rng::new(3);
        let mut prepared = false;
        for _ in 0..200 {
            if !prepared && tree.root_node().evaluated {
                tree.prepare_gumbel_root(&cfg, 199, 1.0, &mut rng);
                prepared = true;
            }
            if let Playout::Evaluate(_) = tree.playout(&game.reps, &cfg) {
                tree.expand(&game.reps, &logits, 0.0);
            }
        }
        let best = tree.gumbel_choice(&cfg);
        assert_eq!(tree.root_node().edges[best].action, Action::Step { from: 40, dir: clew_core::Dir::N });
        let target = tree.gumbel_policy_target(&cfg);
        let sum: f32 = target.iter().map(|t| t.1).sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    /// Searches gold to move on `ranks` (rank 8 first) with a uniform
    /// policy and zero values until the root is proven or `max` playouts.
    fn prove_blind(ranks: [&str; 8], max: u32) -> (Tree, u32) {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let cfg = SearchConfig::default();
        let mut tree = Tree::new();
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let logits = vec![0.0; NUM_ACTIONS];
        let mut rng = Rng::new(5);
        let mut prepared = false;
        let mut done = 0;
        while done < max && !(prepared && tree.root_node().terminal.is_some()) {
            if let Playout::Evaluate(_) = tree.playout(&game.reps, &cfg) {
                tree.expand(&game.reps, &logits, 0.0);
            }
            if !prepared && tree.root_node().evaluated {
                tree.prepare_root(&cfg, false, &mut rng);
                prepared = true;
            }
            done += 1;
        }
        (tree, done)
    }

    /// Silver's rabbit on a2 reaches a1 next turn whatever gold's rabbit
    /// on h1 does: every gold continuation is proven lost, so the root is.
    #[test]
    fn proves_a_loss_next_turn() {
        let ranks =
            ["        ", "        ", "        ", "        ", "        ", "        ", "r       ", "       R"];
        let (tree, done) = prove_blind(ranks, 50_000);
        let root = tree.root_node();
        assert_eq!(root.terminal, Some(-1.0), "not proven after {done} playouts, q {}", root.q);
        assert_eq!(root.q, -1.0);
        // Gold's turn and silver's: two turns left.
        assert_eq!(root.turns, 2.0);
        // Every first step is kept, and one is still chosen.
        assert!(root.edges.len() > 1);
        assert!(tree.best_edge(tree.root).is_some());
    }

    /// The most visited edge isn't chosen once it is proven lost (its
    /// visits stay from before the proof), while another edge is open.
    #[test]
    fn best_edge_skips_an_edge_proven_lost() {
        let ranks =
            ["        ", "        ", "        ", "   r    ", "        ", "        ", "        ", "R      E"];
        let (mut tree, _) = prove_blind(ranks, 2_000);
        let root = tree.root;
        let n = tree.nodes[root as usize].edges.len();
        let lost = (0..n)
            .find(|&i| {
                let e = &tree.nodes[root as usize].edges[i];
                e.child != NONE && !e.flips && tree.nodes[e.child as usize].evaluated
            })
            .expect("a step searched");
        let child = tree.nodes[root as usize].edges[lost].child as usize;
        tree.nodes[child].terminal = Some(-1.0);
        tree.nodes[child].q = -1.0;
        tree.nodes[root as usize].edges[lost].n = 1_000_000;
        let best = tree.best_edge(root).unwrap();
        assert_ne!(best, lost);
        assert!(!tree.edge_lost(&tree.nodes[root as usize].edges[best]));
    }

    /// Gold's rabbit on a3 walks to a7 this turn, and silver's rabbit on
    /// h7 can't stop it reaching a8 the turn after: a win in gold's second
    /// turn, which needs every silver reply proven lost.
    #[test]
    fn proves_a_win_in_two_turns() {
        let ranks =
            ["        ", "       r", "        ", "        ", "        ", "R       ", "        ", "        "];
        let (tree, done) = prove_blind(ranks, 50_000);
        let root = tree.root_node();
        assert_eq!(root.terminal, Some(1.0), "not proven after {done} playouts, q {}", root.q);
        // Gold, silver, gold.
        assert_eq!(root.turns, 3.0);
        assert_eq!(root.edges[0].action, Action::Step { from: 16, dir: clew_core::Dir::N });
    }

    /// Without proofs neither result is claimed.
    #[test]
    fn no_proofs_claims_no_loss() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        let ranks =
            ["        ", "        ", "        ", "        ", "        ", "        ", "r       ", "       R"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let cfg = SearchConfig::default();
        let mut tree = Tree::new();
        tree.no_proofs = true;
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let logits = vec![0.0; NUM_ACTIONS];
        for _ in 0..5000 {
            if let Playout::Evaluate(_) = tree.playout(&game.reps, &cfg) {
                tree.expand(&game.reps, &logits, 0.0);
            }
        }
        assert_eq!(tree.root_node().terminal, None);
    }

    /// A search with a uniform policy and zero values must still find a
    /// goal in one: the terminal win dominates.
    #[test]
    fn finds_a_goal_with_a_blind_network() {
        use clew_core::convert::from_position;
        use howdah_arimaa::{Color, Position};
        // Gold rabbit on a6 can walk to a8 in two steps; silver elephant far
        // away.
        let ranks =
            ["      r ", "        ", "R       ", "        ", "    e   ", "        ", "        ", "     ERR"];
        let pos = Position::from_short_string(Color::Gold, &format!("[{}]", ranks.concat())).unwrap();
        let game = Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0);
        let cfg = SearchConfig::default();
        let mut tree = Tree::new();
        tree.set_root(game.state, &game.reps, cfg.max_nodes);
        let logits = vec![0.0; NUM_ACTIONS];
        let mut rng = Rng::new(3);
        let mut prepared = false;
        let mut done = 0;
        while done < 3000 {
            match tree.playout(&game.reps, &cfg) {
                Playout::Evaluate(_) => tree.expand(&game.reps, &logits, 0.0),
                Playout::Done => {}
            }
            if !prepared && tree.root_node().evaluated {
                tree.prepare_root(&cfg, false, &mut rng);
                prepared = true;
            }
            done += 1;
        }
        let root = tree.root_node();
        assert!(root.q > 0.9, "root q {}", root.q);
        // The goal is proven, not just likely: the root keeps only the
        // winning first step.
        assert_eq!(root.terminal, Some(1.0));
        assert_eq!(root.edges.len(), 1);
        let best = root.edges.iter().max_by_key(|e| e.n).unwrap();
        // The first step of the goal: the rabbit north.
        assert_eq!(best.action, Action::Step { from: 40, dir: clew_core::Dir::N }, "{root:?}");
    }

    /// [`Node::stdev`] is KataGo's estimate, written another way.
    #[test]
    fn stdev_is_katagos() {
        let mut node = Node::new(pruning_game().state);
        node.terminal = None;
        assert_eq!(node.stdev(0.4, 2.0), 0.4, "the prior before any playout");
        for (n, q, q_sq) in [(2u32, 0.5f32, 0.3f32), (10, -0.2, 0.2), (500, 0.9, 0.82)] {
            (node.n, node.q, node.q_sq) = (n, q, q_sq);
            let (w, nf) = (2.0, n as f32);
            let kata = (((q * q + 0.16) * w + q_sq * nf) / (w + nf - 1.0) - q * q).sqrt();
            assert!((node.stdev(0.4, w) - kata).abs() < 1e-5, "{} {kata}", node.stdev(0.4, w));
        }
    }

    #[test]
    fn dynamic_c_puct() {
        let mut node = Node::new(pruning_game().state);
        (node.n, node.q, node.q_sq) = (1000, 0.0, 0.04);
        let fixed = SearchConfig::default();
        assert_eq!(fixed.explore_c(&node, 999), fixed.c_puct, "off by default");
        let log = SearchConfig { c_puct_log: 0.45, ..SearchConfig::default() };
        assert!((log.explore_c(&node, 1000) - (1.1 + 0.45 * 3f32.ln())).abs() < 1e-5);
        // A spread of 0.2, half the prior: a little over half of c.
        let var = SearchConfig { stdev_scale: 1.0, ..SearchConfig::default() };
        assert!((var.explore_c(&node, 999) / 0.55 - 1.0).abs() < 0.01);
        node.q_sq = 0.64;
        assert!(var.explore_c(&node, 999) > 2.1);
    }

    /// Every node's mean square is at least its mean's square and at most
    /// 1, through batches, proofs, memory pruning and expansion again.
    #[test]
    fn mean_squares_hold_through_pruning() {
        let game = pruning_game();
        let cfg = SearchConfig { stdev_scale: 0.85, c_puct_log: 0.45, ..SearchConfig::default() };
        let mut tree = Tree::new();
        tree.set_root(game.state, &game.reps, usize::MAX);
        let mut rng = Rng::new(3);
        for _ in 0..4 {
            search_hashed(&mut tree, &game, &cfg, 3000, &mut rng);
            for n in tree.nodes.iter().filter(|n| n.evaluated && n.n > 0) {
                let sq = n.mean_square();
                assert!(sq >= n.q * n.q - 1e-4 && sq <= 1.0 + 1e-4, "{sq} {}", n.q);
            }
            check_graph(&tree);
            let half = tree.bytes() / 2;
            tree.shrink(half);
        }
        assert!(tree.nodes.iter().any(|n| n.ghost_n > 0), "nothing was expanded again");
    }
}
