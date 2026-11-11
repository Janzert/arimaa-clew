//! Clew's search and self-play.
//!
//! - [`mcts`]: Monte-Carlo graph search over atomic actions.
//! - [`selfplay`]: many games at once with batched evaluations.
//! - [`record`]: training records and their targets.
//! - [`player`]: the playing engine's game and turn search, over an [`player::Evaluator`].

#![allow(clippy::needless_range_loop)]

pub mod arena;
pub mod mcts;
pub mod player;
pub mod record;
pub mod rng;
pub mod selfplay;
