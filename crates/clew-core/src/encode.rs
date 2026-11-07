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

use crate::board::{Board, NKINDS};
use crate::state::{Phase, State};

pub const NUM_PLANES: usize = 56;
pub const INPUT_SIZE: usize = NUM_PLANES * 64;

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
    assert_eq!(out.len(), INPUT_SIZE);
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
}
