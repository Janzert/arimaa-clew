//! Atomic actions: the edges of Clew's search tree.
//!
//! A turn is a sequence of atomic actions: a simple step of one of our
//! pieces (one step), a whole push or a whole pull of an enemy piece (two
//! steps), or "pass" to end the turn early. During setup an action places
//! one piece. Pushes and pulls are single actions so that every state in
//! the tree is one a turn can pause in (no half-finished pushes).
//!
//! Each action has an index into the policy output: a plane times 64 plus
//! a square, in the relative frame of [`crate::board`].
//!
//! | planes | action | square |
//! |---|---|---|
//! | 0–3 | step of our piece in direction d | the piece |
//! | 4–15 | push: the enemy moves in d1, our piece arrives from neighbour d2 ≠ d1 | the enemy |
//! | 16–27 | pull: our piece moves in d1, the enemy follows from neighbour d2 ≠ d1 | our piece |
//! | 28–33 | setup: place a piece of kind k | the square |
//! | 34×64 | pass (end the turn) | – |

use crate::board::{Board, Dir, NKINDS, RABBIT, THEM, US, neighbors, north};

pub const MOVE_PLANES: usize = 28;
pub const SETUP_PLANES: usize = NKINDS;
pub const PLANES: usize = MOVE_PLANES + SETUP_PLANES;
pub const PASS_INDEX: usize = PLANES * 64;
/// Size of the policy output.
pub const NUM_ACTIONS: usize = PASS_INDEX + 1;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    /// Our piece on `from` steps in `dir`.
    Step { from: u8, dir: Dir },
    /// The enemy on `victim` is pushed in `dir`, and our piece on the
    /// neighbour of `victim` in direction `pusher` moves into its square.
    Push { victim: u8, dir: Dir, pusher: Dir },
    /// Our piece on `from` steps in `dir`, and the enemy on the neighbour
    /// of `from` in direction `victim` follows into `from`.
    Pull { from: u8, dir: Dir, victim: Dir },
    /// Ends the turn before all four steps are used.
    Pass,
    /// Setup: places a piece of `kind` on the next setup square.
    Place { kind: u8, square: u8 },
}

/// Index of `other` among the three directions other than `d`.
fn other_index(d: Dir, other: Dir) -> usize {
    let o = other.index();
    let d = d.index();
    debug_assert_ne!(o, d);
    if o < d { o } else { o - 1 }
}

fn other_from_index(d: Dir, i: usize) -> Dir {
    let d = d.index();
    Dir::from_index(if i < d { i } else { i + 1 })
}

/// A primitive step: (relative color, kind, from, to).
pub type RawStep = (usize, usize, usize, usize);

impl Action {
    /// Steps of the turn this action uses.
    pub fn steps(self) -> u8 {
        match self {
            Action::Step { .. } => 1,
            Action::Push { .. } | Action::Pull { .. } => 2,
            Action::Pass | Action::Place { .. } => 0,
        }
    }

    pub fn index(self) -> usize {
        match self {
            Action::Step { from, dir } => dir.index() * 64 + from as usize,
            Action::Push { victim, dir, pusher } => {
                (4 + dir.index() * 3 + other_index(dir, pusher)) * 64 + victim as usize
            }
            Action::Pull { from, dir, victim } => {
                (16 + dir.index() * 3 + other_index(dir, victim)) * 64 + from as usize
            }
            Action::Place { kind, square } => (MOVE_PLANES + kind as usize) * 64 + square as usize,
            Action::Pass => PASS_INDEX,
        }
    }

    pub fn from_index(index: usize) -> Option<Action> {
        if index == PASS_INDEX {
            return Some(Action::Pass);
        }
        if index > PASS_INDEX {
            return None;
        }
        let (plane, sq) = (index / 64, (index % 64) as u8);
        Some(match plane {
            0..4 => Action::Step { from: sq, dir: Dir::from_index(plane) },
            4..16 => {
                let dir = Dir::from_index((plane - 4) / 3);
                Action::Push { victim: sq, dir, pusher: other_from_index(dir, (plane - 4) % 3) }
            }
            16..28 => {
                let dir = Dir::from_index((plane - 16) / 3);
                Action::Pull { from: sq, dir, victim: other_from_index(dir, (plane - 16) % 3) }
            }
            _ => Action::Place { kind: (plane - MOVE_PLANES) as u8, square: sq },
        })
    }

    /// The same action on the board mirrored east to west.
    pub fn mirrored(self) -> Action {
        match self {
            Action::Step { from, dir } => Action::Step { from: from ^ 7, dir: dir.mirrored() },
            Action::Push { victim, dir, pusher } => {
                Action::Push { victim: victim ^ 7, dir: dir.mirrored(), pusher: pusher.mirrored() }
            }
            Action::Pull { from, dir, victim } => {
                Action::Pull { from: from ^ 7, dir: dir.mirrored(), victim: victim.mirrored() }
            }
            Action::Place { kind, square } => Action::Place { kind, square: square ^ 7 },
            Action::Pass => Action::Pass,
        }
    }

    /// The primitive steps of the action on `board`, in order.
    pub fn raw_steps(self, board: &Board) -> Vec<RawStep> {
        match self {
            Action::Step { from, dir } => {
                // Our piece, or (in single-step mode) the enemy's.
                let (from, to) = (from as usize, dir.step(from as usize).unwrap());
                let (c, k) = board.piece_at(from).unwrap();
                vec![(c, k, from, to)]
            }
            Action::Push { victim, dir, pusher } => {
                let v = victim as usize;
                let p = pusher.step(v).unwrap();
                vec![
                    (THEM, board.kind_at(THEM, v).unwrap(), v, dir.step(v).unwrap()),
                    (US, board.kind_at(US, p).unwrap(), p, v),
                ]
            }
            Action::Pull { from, dir, victim } => {
                let f = from as usize;
                let v = victim.step(f).unwrap();
                vec![
                    (US, board.kind_at(US, f).unwrap(), f, dir.step(f).unwrap()),
                    (THEM, board.kind_at(THEM, v).unwrap(), v, f),
                ]
            }
            Action::Pass | Action::Place { .. } => Vec::new(),
        }
    }

    /// Plays the action's steps on `board`, resolving traps after each.
    /// Doesn't check legality.
    pub fn apply(self, board: &mut Board) {
        for (c, k, from, to) in self.raw_steps(board) {
            board.shift(c, k, from, to);
            board.captures_near(from);
        }
    }

    /// Short text for logs: `Ea2n`, `push c3s from n`, …
    pub fn describe(self) -> String {
        const DIRS: [char; 4] = ['n', 'e', 's', 'w'];
        let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, s / 8 + 1);
        match self {
            Action::Step { from, dir } => format!("step {}{}", sq(from), DIRS[dir.index()]),
            Action::Push { victim, dir, pusher } => {
                format!("push {}{} from {}", sq(victim), DIRS[dir.index()], DIRS[pusher.index()])
            }
            Action::Pull { from, dir, victim } => {
                format!("pull {}{} with {}", sq(from), DIRS[dir.index()], DIRS[victim.index()])
            }
            Action::Pass => "pass".to_string(),
            Action::Place { kind, square } => {
                format!("place {} {}", ['R', 'C', 'D', 'H', 'M', 'E'][kind as usize], sq(square))
            }
        }
    }
}

/// Calls `f(action, board_after)` for every step, push and pull of the side
/// to move that fits in `steps_left`. Pass and the end-of-turn rules are
/// [`crate::State`]'s business.
#[inline]
pub fn for_each_move(board: &Board, steps_left: u8, mut f: impl FnMut(Action, &Board)) {
    let empty = !board.all();
    let free = board.unfrozen(US);
    for k in 0..NKINDS {
        let mut movers = board.bb[US][k] & free;
        let weaker = board.weaker_enemies(US, k);
        while movers != 0 {
            let from = movers.trailing_zeros() as usize;
            movers &= movers - 1;
            let fb = 1u64 << from;
            // Rabbits can't step backward (south, in our frame).
            let back = if k == RABBIT { fb >> 8 } else { 0 };
            let mut dests = neighbors(fb) & empty & !back;
            let victims = if steps_left >= 2 { neighbors(fb) & weaker } else { 0 };
            while dests != 0 {
                let to = dests.trailing_zeros() as usize;
                dests &= dests - 1;
                let dir = Dir::between(from, to).unwrap();
                let mut q = *board;
                q.shift(US, k, from, to);
                q.captures_near(from);
                f(Action::Step { from: from as u8, dir }, &q);
                // Pulls: a weaker enemy next to `from` follows into it.
                let mut vs = victims;
                while vs != 0 {
                    let v = vs.trailing_zeros() as usize;
                    vs &= vs - 1;
                    let vk = board.kind_at(THEM, v).unwrap();
                    let mut r = q;
                    r.shift(THEM, vk, v, from);
                    r.captures_near(v);
                    f(Action::Pull { from: from as u8, dir, victim: Dir::between(from, v).unwrap() }, &r);
                }
            }
            // Pushes: a weaker enemy moves to an empty square and we follow.
            let mut vs = victims;
            while vs != 0 {
                let v = vs.trailing_zeros() as usize;
                vs &= vs - 1;
                let vk = board.kind_at(THEM, v).unwrap();
                let mut pd = neighbors(1u64 << v) & empty;
                while pd != 0 {
                    let to = pd.trailing_zeros() as usize;
                    pd &= pd - 1;
                    let mut q = *board;
                    q.shift(THEM, vk, v, to);
                    q.captures_near(v);
                    q.shift(US, k, from, v);
                    q.captures_near(from);
                    let action = Action::Push {
                        victim: v as u8,
                        dir: Dir::between(v, to).unwrap(),
                        pusher: Dir::between(v, from).unwrap(),
                    };
                    f(action, &q);
                }
            }
        }
    }
}

/// True if the side to move has a rabbit on its goal (rank 8).
#[inline]
pub fn our_goal(board: &Board) -> bool {
    board.bb[US][RABBIT] & crate::board::RANK_8 != 0
}

/// True if the opponent has a rabbit on its goal (our rank 1).
#[inline]
pub fn their_goal(board: &Board) -> bool {
    board.bb[THEM][RABBIT] & crate::board::RANK_1 != 0
}

/// True if the side to move has any legal step (ignoring repetition).
pub fn can_move(board: &Board) -> bool {
    let empty = !board.all();
    let free = board.unfrozen(US);
    if free == 0 {
        return false;
    }
    // A simple step to an empty square (rabbits not backward).
    let rabbits = board.bb[US][RABBIT] & free;
    let others = free & !rabbits;
    if neighbors(others) & empty != 0 {
        return true;
    }
    let rabbit_dests = north(rabbits) | crate::board::east(rabbits) | crate::board::west(rabbits);
    if rabbit_dests & empty != 0 {
        return true;
    }
    // A push: an unfrozen piece next to a weaker enemy that has an empty
    // neighbour. (A pull needs an empty square for our piece, which the
    // test above would have found.)
    for k in 1..NKINDS {
        let pushers = board.bb[US][k] & free;
        if pushers == 0 {
            continue;
        }
        let victims = neighbors(pushers) & board.weaker_enemies(US, k);
        if neighbors(victims) & empty != 0 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_round_trip() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..NUM_ACTIONS {
            let a = Action::from_index(i).unwrap();
            assert_eq!(a.index(), i, "{a:?}");
            assert!(seen.insert(a));
            assert_eq!(a.mirrored().mirrored(), a);
            assert!(a.mirrored().index() < NUM_ACTIONS);
        }
        assert_eq!(Action::from_index(NUM_ACTIONS), None);
    }
}
