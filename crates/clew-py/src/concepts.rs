//! Strategic concepts as labels for probing: hostages, frames, blockades
//! and the mobility of strong pieces, and the free pieces they leave.
//!
//! Everything is computed on a board in the side to move's frame (color 0
//! moves next). A concept about a piece of either color is found by
//! looking at the board from the other side as well (`Board::flipped`,
//! squares `^ 56`), so the code only ever asks what color 0 can do to, or
//! with, a piece.
//!
//! The definitions follow Arimaa players' usage:
//!
//! - **Hostage**: a non-rabbit beside a trap (within two steps of it, not
//!   on it) that its opponent could capture there in one turn if the
//!   piece's friends guarding that trap were gone. Tiers: *loose*, the
//!   piece also can't move on its own and has no friend beside it (frozen,
//!   or blocked by enemies it can't push); *standard*, it also isn't
//!   capturable in one turn as things stand; *strict*, its own side also
//!   can't rescue it in one turn (no turn of its leaves it out of reach of
//!   such a capture). The **holder** is the weakest enemy piece beside it
//!   that is stronger than it; a **tied defender** is a friend guarding
//!   the trap whose removal alone makes it capturable in one turn.
//! - **Frame**: a piece on a trap with exactly one friend beside it (the
//!   **pinned** piece) and an enemy it can't push away on each of the
//!   other three sides (the **framers**), not capturable in one turn.
//! - **Blockade** and **mobility** of camels and elephants: the actions
//!   the piece has now; its **confinement**, the region it could reach if
//!   its friends stepped aside (through empty squares, the squares of
//!   friends that can move, guarded traps, and weaker enemies it could
//!   push away); the **escape
//!   cost** in steps to the centre or three squares away, and the reach
//!   within one turn's four steps, by the same costs (an estimate); a
//!   **full blockade** when it can't leave its square in one turn even
//!   with every friend helping (an exact search) and isn't on a trap; a
//!   **near blockade** when it isn't fully blockaded but its confinement
//!   is at most four squares, or its escape cost is over four steps and
//!   at least three of its sides are walls (the board's edge, or enemies
//!   it can't push away). A piece slow to develop behind its own lines
//!   has a high escape cost without being walled in. The
//!   **blockaders** are the enemy pieces bordering its confinement.
//! - A piece is **tied** if it's a hostage, holder or tied defender (at
//!   the standard tier or above), framed, pinned or a framer, or fully or
//!   nearly blockaded or a blockader. The **strongest free piece** of each
//!   side is the strongest piece that isn't tied.

use std::collections::HashSet;

use clew_core::Action;
use clew_core::action::for_each_move;
use clew_core::board::{Board, CAMEL, ELEPHANT, NKINDS, RABBIT, THEM, TRAPS, US, neighbors};

const CENTRE: u64 = (1 << 27) | (1 << 28) | (1 << 35) | (1 << 36);

fn manhattan(a: usize, b: usize) -> usize {
    let (af, ar) = ((a % 8) as i32, (a / 8) as i32);
    let (bf, br) = ((b % 8) as i32, (b / 8) as i32);
    ((af - bf).abs() + (ar - br).abs()) as usize
}

fn bits(mut b: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if b == 0 {
            return None;
        }
        let sq = b.trailing_zeros() as usize;
        b &= b - 1;
        Some(sq)
    })
}

fn trap_dist(sq: usize) -> usize {
    bits(TRAPS).map(|t| manhattan(sq, t)).min().unwrap()
}

/// The square of a piece once color 0 has played `a`, `x` being where it
/// stood before (`ours`: the piece is color 0's).
fn track(a: Action, x: usize, ours: bool) -> usize {
    match a {
        Action::Step { from, dir } if ours && from as usize == x => dir.step(x).unwrap(),
        Action::Push { victim, dir, pusher } => {
            let v = victim as usize;
            if !ours && v == x {
                dir.step(v).unwrap()
            } else if ours && pusher.step(v) == Some(x) {
                v
            } else {
                x
            }
        }
        Action::Pull { from, dir, victim } => {
            let f = from as usize;
            if ours && f == x {
                dir.step(f).unwrap()
            } else if !ours && victim.step(f) == Some(x) {
                f
            } else {
                x
            }
        }
        _ => x,
    }
}

/// The square of color 0's piece that acts in `a` (the one that steps,
/// pushes or pulls).
fn actor(a: Action) -> Option<usize> {
    match a {
        Action::Step { from, .. } | Action::Pull { from, .. } => Some(from as usize),
        Action::Push { victim, pusher, .. } => pusher.step(victim as usize),
        _ => None,
    }
}

/// Whether color 0 can capture color 1's piece of kind `k` on `x` within
/// `steps` steps.
pub fn can_capture(board: &Board, x: usize, k: usize, steps: u8) -> bool {
    let mut seen = HashSet::new();
    capture_search(board, x, k, steps, &mut seen)
}

fn capture_search(board: &Board, x: usize, k: usize, steps: u8, seen: &mut HashSet<(u64, u8, u8)>) -> bool {
    // A piece moves only by being pushed or pulled, two steps a square; on
    // a trap it dies once its last guard goes, which also takes a push
    // or pull.
    // A push or pull also needs a stronger piece of color 0 beside it,
    // which takes a step a square to bring up.
    let near = bits(board.bb[US][k + 1..].iter().fold(0, |a, b| a | b))
        .map(|p| manhattan(p, x).saturating_sub(1))
        .min();
    // On a trap it only takes its guards' removal, by any pieces.
    let need = if TRAPS >> x & 1 != 0 {
        2
    } else {
        let Some(near) = near else { return false };
        2 * trap_dist(x) + near
    };
    if need as u8 > steps || !seen.insert((board.hash, steps, x as u8)) {
        return false;
    }
    let mut found = false;
    for_each_move(board, steps, |a, after| {
        if found {
            return;
        }
        let nx = track(a, x, false);
        if after.kind_at(THEM, nx) != Some(k) {
            found = true;
        } else if steps > a.steps() {
            found = capture_search(after, nx, k, steps - a.steps(), seen);
        }
    });
    found
}

/// Color 0's actions in which its piece on `x` acts.
fn actor_moves(board: &Board, x: usize) -> u32 {
    let mut n = 0;
    for_each_move(board, 4, |a, _| {
        if actor(a) == Some(x) {
            n += 1;
        }
    });
    n
}

/// Whether color 0's piece on `x` can leave its square, and live, in one
/// turn with every other piece of color 0 free to help.
fn can_leave(board: &Board, x: usize, k: usize) -> bool {
    let mut seen = HashSet::new();
    leave_search(board, x, k, 4, &mut seen)
}

fn leave_search(board: &Board, x: usize, k: usize, steps: u8, seen: &mut HashSet<(u64, u8)>) -> bool {
    if !seen.insert((board.hash, steps)) {
        return false;
    }
    let mut found = false;
    for_each_move(board, steps, |a, after| {
        if found {
            return;
        }
        let nx = track(a, x, true);
        if after.kind_at(US, nx) != Some(k) {
            return; // lost
        }
        if nx != x {
            found = true;
        } else if steps > a.steps() {
            found = leave_search(after, nx, k, steps - a.steps(), seen);
        }
    });
    found
}

/// Color 1's piece on `x` with color 1's guards of trap `t` taken off.
fn barred(board: &Board, x: usize, t: usize) -> Board {
    let mut b = *board;
    for g in bits(neighbors(1u64 << t) & board.occ[THEM] & !(1u64 << x)) {
        let k = b.kind_at(THEM, g).unwrap();
        b.remove(THEM, k, g);
    }
    b
}

/// Traps within two steps of `x` (not `x` itself) at which color 0 could
/// capture color 1's piece on `x` in one turn if color 1's guards of that
/// trap were gone.
fn barred_traps(board: &Board, x: usize, k: usize) -> u64 {
    let mut out = 0;
    for t in bits(TRAPS) {
        let d = manhattan(x, t);
        if d == 0 || d > 2 {
            continue;
        }
        if can_capture(&barred(board, x, t), x, k, 4) {
            out |= 1u64 << t;
        }
    }
    out
}

/// Whether color 0, to move, can play a turn after which its piece of
/// kind `k` on `x` is alive and no longer within reach of a capture
/// barring defenders (`x` and the board are in color 0's frame).
fn can_rescue(board: &Board, x: usize, k: usize) -> bool {
    let mut seen = HashSet::new();
    rescue_search(board, x, k, 4, &mut seen)
}

fn rescue_search(board: &Board, x: usize, k: usize, steps: u8, seen: &mut HashSet<(u64, u8)>) -> bool {
    if !seen.insert((board.hash, steps)) {
        return false;
    }
    let mut found = false;
    for_each_move(board, steps, |a, after| {
        if found {
            return;
        }
        let nx = track(a, x, true);
        if after.kind_at(US, nx) != Some(k) {
            return;
        }
        // The turn may stop here. Only a move of the piece itself, or a
        // push or pull of an enemy (the holder, say), can take it out of
        // reach; a friend merely stepping beside it can't.
        let pushes = matches!(a, Action::Push { .. } | Action::Pull { .. });
        if nx != x || pushes {
            let opp = after.flipped();
            if barred_traps(&opp, nx ^ 56, k) == 0 {
                found = true;
                return;
            }
        }
        if steps > a.steps() {
            found = rescue_search(after, nx, k, steps - a.steps(), seen);
        }
    });
    found
}

/// Per-square labels and per-side values for one board (color 0 to
/// move). Squares are in that board's frame.
#[derive(Clone)]
pub struct Labels {
    /// Hostage tier of the piece on the square: 0 none, 1 loose, 2
    /// standard, 3 strict.
    pub hostage: [u8; 64],
    /// The best tier among the hostages this piece holds.
    pub holder: [u8; 64],
    /// The best tier among the hostages this piece is a tied defender of.
    pub defender: [u8; 64],
    pub framed: [u8; 64],
    pub pinned: [u8; 64],
    pub framer: [u8; 64],
    /// Camels and elephants: 0 free, 1 near blockade, 2 full blockade.
    pub blockade: [u8; 64],
    pub blockader: [u8; 64],
    /// Camels and elephants: actions it can make now, confinement size
    /// (capped at 16), escape cost in steps (capped at 16) and the squares
    /// it reaches within 4 steps by those costs. 0 on other squares.
    pub moves_now: [u8; 64],
    pub confinement: [u8; 64],
    pub escape: [u8; 64],
    pub reach: [u8; 64],
    pub tied: [u8; 64],
    /// Per relative color, the strongest free piece's kind, or -1.
    pub strongest_free: [i8; 2],
}

impl Default for Labels {
    fn default() -> Self {
        Labels {
            hostage: [0; 64],
            holder: [0; 64],
            defender: [0; 64],
            framed: [0; 64],
            pinned: [0; 64],
            framer: [0; 64],
            blockade: [0; 64],
            blockader: [0; 64],
            moves_now: [0; 64],
            confinement: [0; 64],
            escape: [0; 64],
            reach: [0; 64],
            tied: [0; 64],
            strongest_free: [-1; 2],
        }
    }
}

/// Confinement, escape cost and estimated reach for color 0's piece of
/// kind `k` on `x`.
fn confinement(board: &Board, x: usize, k: usize) -> (u64, u32, u32) {
    let weaker = board.weaker_enemies(US, k);
    let empty = !board.all();
    // Friends that can step aside: those with a move of their own.
    let mut movers = 0u64;
    for_each_move(board, 4, |a, _| {
        if let Some(f) = actor(a) {
            movers |= 1u64 << f;
        }
    });
    // Squares it may enter and what each costs: an empty square one step,
    // the square of a friend that can move, or of an enemy it can push, two
    // (the friend must step aside, or the enemy be pushed). A trap only
    // with a friend beside it.
    let cost = |sq: usize| -> Option<u32> {
        let b = 1u64 << sq;
        if TRAPS & b != 0 && neighbors(b) & board.occ[US] & !(1u64 << x) == 0 {
            return None;
        }
        if empty & b != 0 {
            Some(1)
        } else if board.occ[US] & movers & b != 0 {
            Some(2)
        } else if weaker & b != 0 && neighbors(b) & empty != 0 {
            Some(2)
        } else {
            None
        }
    };
    let mut dist = [u32::MAX; 64];
    dist[x] = 0;
    let mut region = 1u64 << x;
    let mut frontier = vec![(0u32, x)];
    while let Some(i) = (0..frontier.len()).min_by_key(|&i| frontier[i].0) {
        let (d, sq) = frontier.swap_remove(i);
        if d > dist[sq] {
            continue;
        }
        for n in bits(neighbors(1u64 << sq)) {
            if let Some(c) = cost(n) {
                let nd = d + c;
                if nd < dist[n] {
                    dist[n] = nd;
                    region |= 1u64 << n;
                    frontier.push((nd, n));
                }
            }
        }
    }
    let target = (CENTRE | bits(!0).filter(|&s| manhattan(s, x) >= 3).fold(0u64, |a, s| a | 1u64 << s)) & !(1u64 << x);
    let escape = if CENTRE >> x & 1 != 0 {
        0
    } else {
        bits(target).map(|s| dist[s]).min().unwrap_or(u32::MAX)
    };
    let reach = (0..64).filter(|&s| dist[s] <= 4).count() as u32;
    (region, escape, reach)
}

/// Adds the concepts about color 1's pieces as color 0 sees them, and
/// about color 0's own camels and elephants, to `l` (squares mapped by
/// `m`, which takes this frame's squares to the labels' frame).
fn label_frame(board: &Board, l: &mut Labels, m: impl Fn(usize) -> usize, strict: bool) {
    let them_view = board.flipped();
    // Hostages: color 1's non-rabbits.
    for k in RABBIT + 1..NKINDS {
        for x in bits(board.bb[THEM][k] & !TRAPS) {
            if trap_dist(x) > 2 {
                continue;
            }
            // Stuck: held by the enemy, with no move of its own and no
            // friend beside it (a piece boxed in by friends is free as soon
            // as one steps aside).
            if neighbors(1u64 << x) & board.occ[THEM] != 0 || actor_moves(&them_view, x ^ 56) != 0 {
                continue;
            }
            let traps = barred_traps(board, x, k);
            if traps == 0 {
                continue;
            }
            let capturable = can_capture(board, x, k, 4);
            let mut tier = 1;
            if !capturable {
                tier = 2;
                if strict && !can_rescue(&them_view, x ^ 56, k) {
                    tier = 3;
                }
            }
            let mx = m(x);
            l.hostage[mx] = l.hostage[mx].max(tier);
            // Holder: the weakest stronger enemy beside it.
            if let Some(h) = bits(neighbors(1u64 << x) & board.occ[US])
                .filter_map(|s| board.kind_at(US, s).map(|hk| (hk, s)))
                .filter(|&(hk, _)| hk > k)
                .min()
            {
                l.holder[m(h.1)] = l.holder[m(h.1)].max(tier);
            }
            if tier >= 2 {
                for t in bits(traps) {
                    for g in bits(neighbors(1u64 << t) & board.occ[THEM] & !(1u64 << x)) {
                        let mut b = *board;
                        let gk = b.kind_at(THEM, g).unwrap();
                        b.remove(THEM, gk, g);
                        if can_capture(&b, x, k, 4) {
                            l.defender[m(g)] = l.defender[m(g)].max(tier);
                        }
                    }
                }
            }
        }
    }
    // Frames: color 1's pieces on traps.
    for t in bits(TRAPS & board.occ[THEM]) {
        let k = board.kind_at(THEM, t).unwrap();
        let around = neighbors(1u64 << t);
        let friends = around & board.occ[THEM];
        let enemies = around & board.occ[US];
        if friends.count_ones() != 1 || enemies.count_ones() != 3 {
            continue;
        }
        let empty = !board.all();
        let held = bits(enemies).all(|e| {
            let ek = board.kind_at(US, e).unwrap();
            ek >= k || neighbors(1u64 << e) & empty == 0
        });
        if !held || can_capture(board, t, k, 4) {
            continue;
        }
        l.framed[m(t)] = 1;
        for f in bits(friends) {
            l.pinned[m(f)] = 1;
        }
        for e in bits(enemies) {
            l.framer[m(e)] = 1;
        }
    }
    // Blockades and mobility: color 0's camels and elephants.
    for k in [CAMEL, ELEPHANT] {
        for x in bits(board.bb[US][k]) {
            let mx = m(x);
            let moves = actor_moves(board, x);
            let (region, escape, reach) = confinement(board, x, k);
            let size = region.count_ones();
            l.moves_now[mx] = moves.min(255) as u8;
            l.confinement[mx] = size.min(16) as u8;
            l.escape[mx] = escape.min(16) as u8;
            l.reach[mx] = reach.min(255) as u8;
            let empty = !board.all();
            let weaker = board.weaker_enemies(US, k);
            let open = bits(neighbors(1u64 << x)).any(|n| {
                empty >> n & 1 != 0 || (weaker >> n & 1 != 0 && neighbors(1u64 << n) & empty != 0)
            });
            let full = TRAPS >> x & 1 == 0 && !open && !can_leave(board, x, k);
            // Walls: sides that are off the board or held by an enemy it
            // can't push away.
            let walls = 4 - neighbors(1u64 << x).count_ones()
                + bits(neighbors(1u64 << x) & board.occ[THEM])
                    .filter(|&n| weaker >> n & 1 == 0 || neighbors(1u64 << n) & empty == 0)
                    .count() as u32;
            let near = !full && (size <= 4 || (escape > 4 && walls >= 3));
            if full || near {
                l.blockade[mx] = if full { 2 } else { 1 };
                for b in bits(neighbors(region) & !region & board.occ[THEM]) {
                    l.blockader[m(b)] = 1;
                }
            }
        }
    }
}

/// All labels for a board, color 0 to move. `strict` runs the rescue
/// search for the strict hostage tier.
pub fn labels(board: &Board, strict: bool) -> Labels {
    let mut l = Labels::default();
    label_frame(board, &mut l, |s| s, strict);
    label_frame(&board.flipped(), &mut l, |s| s ^ 56, strict);
    for sq in 0..64 {
        let tied = l.hostage[sq] >= 2
            || l.holder[sq] >= 2
            || l.defender[sq] >= 2
            || l.framed[sq] != 0
            || l.pinned[sq] != 0
            || l.framer[sq] != 0
            || l.blockade[sq] != 0
            || l.blockader[sq] != 0;
        l.tied[sq] = tied as u8;
    }
    for c in 0..2 {
        l.strongest_free[c] = (0..NKINDS)
            .rev()
            .find(|&k| bits(board.bb[c][k]).any(|s| l.tied[s] == 0))
            .map_or(-1, |k| k as i8);
    }
    l
}
