//! Training records: one per full search, with targets filled in when the
//! game ends.
//!
//! Auxiliary targets (all tiers of the plan's section 0.1), read off the
//! game itself:
//! - tier 1: short-term values (the search's value a few turns on), turns
//!   left, the opponent's next action;
//! - tier 2: the board some turns ahead, and at the end;
//! - tier 3: pieces lost within those turns, and how the game ended.

use clew_core::board::{Board, NKINDS};
use clew_core::state::{Outcome, Reason, State};
use howdah_arimaa::Color;

use crate::selfplay::Pending;

/// Turns ahead for the future-board and losses targets.
pub const FUTURE_TURNS: u32 = 8;
/// Short-term value horizons, in decisions (about 3, 8 and 25 turns).
pub const STV_HORIZONS: [f32; 3] = [10.0, 26.0, 82.0];

#[derive(Clone, Debug)]
pub struct Record {
    pub state: State,
    pub repeated: bool,
    /// The pruned visit distribution over action indices, summing to 1.
    pub policy: Vec<(u16, f32)>,
    pub root_q: f32,
    /// The result from the mover's view: 1, -1, or 0 (capped).
    pub z: f32,
    pub stv: [f32; 3],
    pub turns_left: f32,
    /// The board `FUTURE_TURNS` turns on (or at the end), from the mover's
    /// view.
    pub future: Board,
    pub final_board: Board,
    /// Pieces lost by the time of `future`, by (us, them) × kind.
    pub losses: [u8; 2 * NKINDS],
    /// 0 goal, 1 elimination, 2 immobilization, 3 cap, 255 resigned.
    pub reason: u8,
    /// The opponent's first action after this turn, in its frame; -1 if none.
    pub opp_action: i32,
    /// Sampling weight (policy surprise weighting).
    pub weight: f32,
}

fn oriented(board: &Board, side: Color, to: Color) -> Board {
    if side == to { *board } else { board.flipped() }
}

pub fn finish_records(
    pending: Vec<Pending>,
    root_qs: &[(f32, Color)],
    played: &[(u16, Color, u32)],
    turn_boards: &[(Board, Color)],
    outcome: Outcome,
    resigned: bool,
    final_turn: u32,
) -> Vec<Record> {
    let mean_surprise = if pending.is_empty() {
        0.0
    } else {
        pending.iter().map(|p| p.surprise.max(0.0)).sum::<f32>() / pending.len() as f32
    };
    let (last_board, last_side) = *turn_boards.last().unwrap();
    pending
        .into_iter()
        .map(|p| {
            let me = p.state.side;
            let z = match outcome.winner {
                None => 0.0,
                Some(w) if w == me => 1.0,
                Some(_) => -1.0,
            };
            let mut stv = [0.0; 3];
            for (h, &horizon) in STV_HORIZONS.iter().enumerate() {
                let lambda = 1.0 - 1.0 / horizon;
                let mut acc = 0.0;
                let mut w = 1.0 - lambda;
                for &(q, side) in &root_qs[p.decision..] {
                    acc += w * if side == me { q } else { -q };
                    w *= lambda;
                }
                // The rest of the weight goes to the result.
                acc += w / (1.0 - lambda) * z;
                stv[h] = acc;
            }
            let t = p.state.turn;
            let fi = ((t + FUTURE_TURNS) as usize).min(turn_boards.len() - 1);
            let (fb, fside) = turn_boards[fi];
            let future = oriented(&fb, fside, me);
            let final_board = oriented(&last_board, last_side, me);
            let mut losses = [0u8; 2 * NKINDS];
            for c in 0..2 {
                for k in 0..NKINDS {
                    let now = p.state.board.count(c, k);
                    let then = future.count(c, k);
                    losses[c * NKINDS + k] = now.saturating_sub(then) as u8;
                }
            }
            let opp_action = played[p.decision + 1..]
                .iter()
                .find(|&&(_, side, _)| side != me)
                .map_or(-1, |&(idx, _, _)| idx as i32);
            let total: f32 = p.policy.iter().map(|x| x.1).sum();
            let policy = p.policy.iter().map(|&(i, n)| (i, n / total.max(1e-9))).collect();
            let weight =
                if mean_surprise > 0.0 { 0.5 + 0.5 * p.surprise.max(0.0) / mean_surprise } else { 1.0 };
            Record {
                state: p.state,
                repeated: p.repeated,
                policy,
                root_q: p.root_q,
                z,
                stv,
                turns_left: final_turn.saturating_sub(t) as f32,
                future,
                final_board,
                losses,
                // A resigned game's reason is unknown (255: no target).
                reason: if resigned {
                    255
                } else {
                    match outcome.reason {
                        Reason::Goal => 0,
                        Reason::Elimination => 1,
                        Reason::Immobilization => 2,
                        Reason::Cap => 3,
                    }
                },
                opp_action,
                weight,
            }
        })
        .collect()
}
