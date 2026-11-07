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
//! One evaluation at a time per tree: the caller runs many trees (games)
//! side by side and batches their leaves for the network.

use std::collections::HashMap;

use clew_core::{Action, Repetitions, State};

use crate::rng::Rng;

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub c_puct: f32,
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
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            c_puct: 1.1,
            fpu_reduction: 0.2,
            root_fpu_reduction: 0.0,
            dirichlet_total_alpha: 10.0,
            noise_fraction: 0.25,
            root_policy_temp: 1.1,
            forced_k: 2.0,
            max_nodes: 5_000,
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
    pub evaluated: bool,
    pub terminal: Option<f32>,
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
            evaluated: terminal.is_some(),
            terminal,
        }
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

#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub nodes: Vec<Node>,
    index: HashMap<u64, u32>,
    pub root: u32,
    path: Vec<(u32, usize)>,
    pending: u32,
    /// Forced playouts at the root (full searches).
    pub forced: bool,
}

fn puct(q: f32, prior: f32, n: u32, sqrt_total: f32, c: f32) -> f32 {
    q + c * prior * sqrt_total / (1.0 + n as f32)
}

impl Tree {
    pub fn new() -> Tree {
        Tree { root: NONE, pending: NONE, ..Default::default() }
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
        self.root = self.node_for(state);
        // The node may come from a transposition with a different history,
        // and the game's history has grown since it was expanded: drop
        // edges the repetition rule now forbids.
        let root = &mut self.nodes[self.root as usize];
        root.state = state;
        if root.evaluated && root.terminal.is_none() {
            let legal: Vec<Action> = state.legal_actions(reps).into_iter().map(|(a, _)| a).collect();
            root.edges.retain(|e| legal.contains(&e.action));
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
        let mut remap = vec![NONE; self.nodes.len()];
        let mut order = vec![self.root];
        remap[self.root as usize] = 0;
        let mut i = 0;
        while i < order.len() {
            let id = order[i] as usize;
            i += 1;
            for e in &self.nodes[id].edges {
                if e.child != NONE && remap[e.child as usize] == NONE {
                    remap[e.child as usize] = order.len() as u32;
                    order.push(e.child);
                }
            }
        }
        let mut nodes = Vec::with_capacity(order.len());
        for &id in &order {
            let mut n = std::mem::replace(&mut self.nodes[id as usize], Node::new(State::new()));
            for e in &mut n.edges {
                if e.child != NONE {
                    e.child = remap[e.child as usize];
                }
            }
            nodes.push(n);
        }
        self.nodes = nodes;
        self.index = self.nodes.iter().enumerate().map(|(i, n)| (n.state.key(), i as u32)).collect();
        self.root = 0;
        self.pending = NONE;
    }

    /// The node waiting for an evaluation.
    pub fn pending_node(&self) -> u32 {
        self.pending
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
            if !node.evaluated {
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
                let Some(next) = state.play(action, reps) else {
                    // Legal when the node was expanded, but the game's
                    // history has grown since (repetition): drop the edge.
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

    fn select(&self, id: u32, is_root: bool, cfg: &SearchConfig) -> usize {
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
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges.iter().enumerate() {
            let q = if e.n == 0 || e.child == NONE { fpu } else { self.child_q(e) };
            let score = puct(q, e.prior, e.n, sqrt_total, cfg.c_puct);
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// The child's value from the parent's view.
    fn child_q(&self, e: &Edge) -> f32 {
        let q = self.nodes[e.child as usize].q;
        if e.flips { -q } else { q }
    }

    /// Recomputes N and Q along the current path, leaf first. A node with a
    /// child proven won for it becomes proven won too.
    fn backup(&mut self) {
        for i in (0..self.path.len()).rev() {
            let (id, _) = self.path[i];
            let node = &self.nodes[id as usize];
            if node.terminal.is_none() {
                let won = node.edges.iter().position(|e| {
                    e.child != NONE && {
                        let c = &self.nodes[e.child as usize];
                        c.terminal.is_some() && (if e.flips { -c.q } else { c.q }) >= 1.0
                    }
                });
                if let Some(w) = won {
                    prove_win(&mut self.nodes[id as usize], w);
                    continue;
                }
            }
            let node = &self.nodes[id as usize];
            let mut n = 1u32;
            let mut sum = node.u;
            for e in &node.edges {
                if e.n > 0 && e.child != NONE {
                    let child = &self.nodes[e.child as usize];
                    if child.evaluated {
                        n += e.n;
                        sum += e.n as f32 * self.child_q(e);
                    }
                }
            }
            let node = &mut self.nodes[id as usize];
            node.n = n;
            node.q = sum / n as f32;
        }
        self.path.clear();
    }

    /// Gives the pending node its evaluation: `logits` over all action
    /// indices and the value for its side to move. Then backs up.
    pub fn expand(&mut self, reps: &impl Repetitions, logits: &[f32], value: f32) {
        let id = self.pending;
        assert_ne!(id, NONE, "no evaluation pending");
        self.pending = NONE;
        let state = self.nodes[id as usize].state;
        let legal = state.legal_actions(reps);
        let node = &mut self.nodes[id as usize];
        node.evaluated = true;
        node.n = 1;
        node.u = value;
        node.q = value;
        if legal.is_empty() {
            // Every continuation is closed off (by repetition): a loss.
            node.terminal = Some(-1.0);
            node.u = -1.0;
            node.q = -1.0;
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
        // An action that wins at once (the turn ends with our goal, their
        // last rabbit gone, or them immobilized) makes the node a proven
        // win, with no search needed: exact lookahead from the rules.
        if let Some(i) =
            legal.iter().position(|(_, next)| next.side != state.side && next.terminal_value() == Some(-1.0))
        {
            prove_win(node, i);
        }
        self.backup();
    }

    /// Prepares the (evaluated) root for a search: its priors at the root
    /// temperature, with Dirichlet noise for full searches.
    pub fn prepare_root(&mut self, cfg: &SearchConfig, full: bool, rng: &mut Rng) {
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
        if root.terminal.is_some() {
            return root.edges.iter().take(1).map(|e| (e.action.index() as u16, 1.0)).collect();
        }
        let total: u32 = root.edges.iter().map(|e| e.n).sum();
        let Some(best) = (0..root.edges.len()).max_by_key(|&i| root.edges[i].n) else { return Vec::new() };
        let sqrt_total = (total.max(1) as f32).sqrt();
        let b = &root.edges[best];
        let best_score = puct(self.edge_q(b), b.prior, b.n, sqrt_total, cfg.c_puct);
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
                    while m > 0 && puct(q, e.prior, e.n - m, sqrt_total, cfg.c_puct) >= best_score {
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

/// Makes `node` a proven win through edge `i`: that edge alone remains.
fn prove_win(node: &mut Node, i: usize) {
    let mut e = node.edges.swap_remove(i);
    e.prior = 1.0;
    node.edges = vec![e];
    node.terminal = Some(1.0);
    node.u = 1.0;
    node.q = 1.0;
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
    use clew_core::{Game, NUM_ACTIONS};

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
}
