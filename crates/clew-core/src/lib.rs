//! Arimaa rules for Clew.
//!
//! - [`board`]: a bitboard relative to the side to move.
//! - [`action`]: atomic actions (step, push, pull, pass, setup placement),
//!   their policy indices and their generation.
//! - [`state`]: the turn state the search works on, with the end-of-turn
//!   rules (no null turn, repetition, goal, elimination, immobilization).
//! - [`game`]: a game with its history.
//! - [`convert`]: to and from howdah-arimaa's absolute positions and
//!   notation, which stay the rules authority (the tests check Clew against
//!   them).
//! - [`encode`]: the network's input planes.

#![allow(clippy::needless_range_loop)]

pub mod action;
pub mod board;
pub mod convert;
pub mod encode;
pub mod game;
pub mod state;

pub use action::{Action, NUM_ACTIONS};
pub use board::{Board, Dir};
pub use game::Game;
pub use state::{NoRepetitions, Outcome, Phase, Reason, Repetitions, State};
