//! Self-play with a blind network: games finish, and their records' targets
//! are consistent.

use clew_core::board::ARMY;
use clew_core::{Action, NUM_ACTIONS};
use clew_search::selfplay::{SelfPlay, SelfPlayConfig};

#[test]
fn records_have_sane_targets() {
    check(SelfPlayConfig {
        games: 8,
        full_visits: 40,
        fast_visits: 10,
        turn_cap: 80,
        seed: 5,
        ..Default::default()
    });
}

#[test]
fn gumbel_records_have_sane_targets() {
    let mut cfg = SelfPlayConfig {
        games: 8,
        full_visits: 16,
        fast_visits: 8,
        turn_cap: 80,
        seed: 6,
        ..Default::default()
    };
    cfg.search.gumbel = true;
    check(cfg);
}

#[test]
fn single_step_records_have_sane_targets() {
    let cfg = SelfPlayConfig {
        games: 8,
        full_visits: 40,
        fast_visits: 10,
        turn_cap: 80,
        seed: 7,
        single: true,
        ..Default::default()
    };
    check(cfg);
}

fn check(cfg: SelfPlayConfig) {
    let mut sp = SelfPlay::new(cfg);
    let mut records = Vec::new();
    while sp.games_finished < 12 {
        let b = sp.fill_batch();
        assert_eq!(sp.inputs().len(), b * sp.planes() * 64);
        sp.submit(&vec![0.0; b * NUM_ACTIONS], &vec![0.0; b]);
        records.extend(sp.take_records());
    }
    assert!(records.len() > 100, "{} records", records.len());
    let mut setups = 0;
    for r in &records {
        let sum: f32 = r.policy.iter().map(|p| p.1).sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(r.policy.iter().all(|&(i, _)| (i as usize) < NUM_ACTIONS));
        // Every target action is legal in the recorded state.
        let legal: Vec<usize> =
            r.state.legal_actions(&clew_core::NoRepetitions).iter().map(|(a, _)| a.index()).collect();
        for &(i, _) in &r.policy {
            assert!(legal.contains(&(i as usize)), "{:?}", Action::from_index(i as usize));
        }
        assert!([-1.0, 0.0, 1.0].contains(&r.z));
        for v in r.stv {
            assert!((-1.0..=1.0).contains(&v), "stv {v}");
        }
        for (i, &l) in r.losses.iter().enumerate() {
            assert!(l <= ARMY[i % 6]);
        }
        assert!(r.weight > 0.0);
        if r.state.is_setup() {
            setups += 1;
        }
        if r.reason != 3 {
            // Decided games: the last record's side either won or lost.
            assert_ne!(r.z, 0.0);
        }
    }
    assert!(setups > 0);
}
