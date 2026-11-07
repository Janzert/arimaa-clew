//! Self-play with a blind network (uniform policy, zero value), to measure
//! the search's CPU cost per evaluation and check the game loop.
//!
//! Usage: cpu_selfplay [GAMES_AT_ONCE] [GAMES_TO_FINISH]

use std::time::Instant;

use clew_core::NUM_ACTIONS;
use clew_search::selfplay::{SelfPlay, SelfPlayConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: usize = args.get(1).map_or(64, |s| s.parse().unwrap());
    let finish: u64 = args.get(2).map_or(20, |s| s.parse().unwrap());
    let cfg =
        SelfPlayConfig { games, full_visits: 100, fast_visits: 20, turn_cap: 120, ..Default::default() };
    let mut sp = SelfPlay::new(cfg);
    let t = Instant::now();
    let mut records = 0;
    let mut logits = Vec::new();
    let mut values = Vec::new();
    while sp.games_finished < finish {
        let b = sp.fill_batch();
        logits.clear();
        logits.resize(b * NUM_ACTIONS, 0.0);
        values.clear();
        values.resize(b, 0.0);
        sp.submit(&logits, &values);
        records += sp.take_records().len();
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{} games, {} records, {} evals, {} decisions in {dt:.1}s: {:.0} evals/s, {:.1} µs/eval; results {:?}, mean turns {:.0}",
        sp.games_finished,
        records,
        sp.evals,
        sp.decisions,
        sp.evals as f64 / dt,
        dt * 1e6 / sp.evals as f64,
        sp.results,
        sp.game_turns as f64 / sp.games_finished as f64
    );
}
