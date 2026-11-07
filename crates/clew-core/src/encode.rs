//! The network's input: 8×8 planes, from the side to move's view.
//!
//! Strict zero: only the board, the turn's progress, history and the
//! repetition flag; no features derived from the rules (frozen pieces, trap
//! safety, threats).
//!
//! | planes | content |
//! |---|---|
//! | 0–11 | the board: our pieces by kind (rabbit to elephant), then theirs |
//! | 12–23 | the board at the start of this turn, the same way |
//! | 24–35 | the board at the start of the previous turn (the opponent's) |
//! | 36–47 | the board at the start of the turn before that (ours) |
//! | 48–51 | steps left: 4, 3, 2, 1 (one plane on) |
//! | 52 | setup in progress |
//! | 53 | the square the next setup piece goes on |
//! | 54 | the position at the start of this turn has stood before |
//! | 55 | constant 1 |
//!
//! Single-step mode (experiment E3) adds two planes:
//!
//! | 56 | the square a pending push must be finished on |
//! | 57 | the square a pull may follow into |
//!
//! Rules-derived features (experiment E10, outside strict zero, to price
//! it) add six after those: our frozen pieces, theirs, each trap's guards
//! (ours, theirs, as a quarter per guard on the trap square), their pieces
//! one of our actions captures, and ours one of theirs would capture at
//! their next turn.

use crate::board::{Board, NKINDS};
use crate::state::{Phase, State};

pub const NUM_PLANES: usize = 56;
pub const INPUT_SIZE: usize = NUM_PLANES * 64;
pub const NUM_PLANES_SINGLE: usize = 58;

pub const FEATURE_PLANES: usize = 6;

/// Input planes for states of a mode.
pub fn planes(single: bool) -> usize {
    if single { NUM_PLANES_SINGLE } else { NUM_PLANES }
}

/// Input planes for a state, features included.
pub fn state_planes(state: &State) -> usize {
    planes(state.single) + if state.features { FEATURE_PLANES } else { 0 }
}

fn put_bits(out: &mut [f32], plane: usize, mut bits: u64, value: f32, mirror: bool) {
    while bits != 0 {
        let sq = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        out[plane * 64 + if mirror { sq ^ 7 } else { sq }] = value;
    }
}

/// Pieces of color 1 on `board` that some action of color 0 captures: for
/// an action that takes a piece of a kind, the squares that kind no longer
/// holds afterward (where it was pushed or pulled from, or stood).
fn capturable(board: &Board, steps: u8) -> u64 {
    let mut out = 0;
    crate::action::for_each_move(board, steps.max(1), |_, after| {
        for k in 0..NKINDS {
            if after.bb[1][k].count_ones() < board.bb[1][k].count_ones() {
                out |= board.bb[1][k] & !after.bb[1][k];
            }
        }
    });
    out
}

fn put_features(state: &State, plane: usize, mirror: bool, out: &mut [f32]) {
    use crate::board::{TRAPS, neighbors};
    let b = &state.board;
    put_bits(out, plane, b.occ[0] & !b.unfrozen(0), 1.0, mirror);
    put_bits(out, plane + 1, b.occ[1] & !b.unfrozen(1), 1.0, mirror);
    let mut traps = TRAPS;
    while traps != 0 {
        let t = traps.trailing_zeros() as usize;
        traps &= traps - 1;
        let around = neighbors(1u64 << t);
        for c in 0..2 {
            let guards = (around & b.occ[c]).count_ones() as f32 / 4.0;
            put_bits(out, plane + 2 + c, 1u64 << t, guards, mirror);
        }
    }
    if !state.is_setup() {
        put_bits(out, plane + 4, capturable(b, state.steps_left), 1.0, mirror);
        // Ours at risk: their actions at the start of their turn.
        let flipped = b.flipped();
        put_bits(out, plane + 5, capturable(&flipped, 4).swap_bytes(), 1.0, mirror);
    }
}

fn put_board(out: &mut [f32], plane: usize, board: &Board, mirror: bool) {
    for c in 0..2 {
        for k in 0..NKINDS {
            let mut bits = board.bb[c][k];
            let base = (plane + c * NKINDS + k) * 64;
            while bits != 0 {
                let sq = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out[base + if mirror { sq ^ 7 } else { sq }] = 1.0;
            }
        }
    }
}

fn fill(out: &mut [f32], plane: usize) {
    out[plane * 64..(plane + 1) * 64].fill(1.0);
}

/// Writes `state`'s planes into `out` (`INPUT_SIZE` floats), mirrored east to
/// west if `mirror`. `repeated` says whether the turn's starting position
/// stood before in the game.
pub fn encode(state: &State, repeated: bool, mirror: bool, out: &mut [f32]) {
    assert_eq!(out.len(), state_planes(state) * 64);
    out.fill(0.0);
    put_board(out, 0, &state.board, mirror);
    match state.phase {
        Phase::Setup { placed } => {
            fill(out, 52);
            let sq = (placed % 16) as usize;
            out[53 * 64 + if mirror { sq ^ 7 } else { sq }] = 1.0;
        }
        Phase::Move => {
            put_board(out, 12, &state.start, mirror);
            put_board(out, 24, &state.prev[0], mirror);
            put_board(out, 36, &state.prev[1], mirror);
            let left = state.steps_left.clamp(1, 4) as usize;
            fill(out, 48 + (4 - left));
        }
    }
    if repeated {
        fill(out, 54);
    }
    fill(out, 55);
    if state.single {
        for (plane, sq) in [(56, state.push_to), (57, state.pull_from)] {
            if sq != crate::state::NO_SQ {
                let sq = sq as usize;
                out[plane * 64 + if mirror { sq ^ 7 } else { sq }] = 1.0;
            }
        }
    }
    if state.features {
        put_features(state, planes(state.single), mirror, out);
    }
}
