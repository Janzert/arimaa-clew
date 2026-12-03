//! Rules that random games rarely reach: repetition, the no-null-turn rule,
//! and the mirror symmetry the encoder and training rely on.

use std::collections::HashSet;

use clew_core::board::Dir;
use clew_core::convert::from_position;
use clew_core::encode::{INPUT_SIZE, encode};
use clew_core::{Action, Game, NoRepetitions, State};
use howdah_arimaa::{Color, Position};

fn game_from(short: &str) -> Game {
    let pos = Position::from_short_string(Color::Gold, short).unwrap();
    Game::from_state(State::at_turn_start(from_position(&pos), Color::Gold), 0)
}

fn short(rank8_to_1: [&str; 8]) -> String {
    format!("[{}]", rank8_to_1.concat())
}

#[test]
fn third_repetition_is_refused() {
    let board = short([
        "      rr", "        ", "        ", "       e", "E       ", "        ", "        ", "RR      ",
    ]);
    let mut g = game_from(&board);
    let step = |sq: u8, dir| Action::Step { from: sq, dir };
    // Gold's elephant goes a4-a5 and back, silver's h5-h4 and back.
    // Silver's moves are in its own frame, ranks mirrored: h5 (39) is its
    // square 31, and its "north" is toward rank 1.
    let cycle = [
        (step(24, Dir::N), true),
        (step(39 ^ 56, Dir::N), true),
        (step(32, Dir::S), true),
        (step(31 ^ 56, Dir::S), true),
    ];
    // The start position stands for the first time; after one cycle, the
    // second. A second cycle can't finish: its last move would make the
    // third.
    for round in 0..2 {
        for (i, (a, _)) in cycle.iter().enumerate() {
            let last = round == 1 && i == 3;
            assert!(g.play(*a), "round {round} move {i}: {a:?}");
            let legal_pass = g.state.play(Action::Pass, &g.reps).is_some();
            assert_eq!(legal_pass, !last, "round {round} move {i}: pass");
            if !last {
                assert!(g.play(Action::Pass));
            }
        }
    }
}

#[test]
fn a_turn_must_change_the_board() {
    let board = short([
        "      rr", "        ", "        ", "       e", "E       ", "        ", "        ", "RR      ",
    ]);
    let g = game_from(&board);
    let s = g.state.play(Action::Step { from: 24, dir: Dir::N }, &NoRepetitions).unwrap();
    let s = s.play(Action::Step { from: 32, dir: Dir::S }, &NoRepetitions).unwrap();
    // Back where it started, with two steps left: no pass, but more steps.
    assert_eq!(s.board, s.start);
    assert!(s.play(Action::Pass, &NoRepetitions).is_none());
    let s = s.play(Action::Step { from: 24, dir: Dir::N }, &NoRepetitions).unwrap();
    // The fourth step can't return to the start either.
    assert!(s.play(Action::Step { from: 32, dir: Dir::S }, &NoRepetitions).is_none());
    assert!(s.play(Action::Pass, &NoRepetitions).is_some());
}

fn random_states(seed: u64, n: usize) -> Vec<State> {
    let mut rng = seed;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut out = Vec::new();
    while out.len() < n {
        let mut g = Game::new(300);
        while !g.state.is_terminal() && out.len() < n {
            let legal = g.legal_actions();
            let (a, s) = legal[(next() % legal.len() as u64) as usize];
            g.advance(a, s);
            if !g.state.is_setup() && next() % 5 == 0 {
                out.push(g.state);
            }
        }
    }
    out
}

#[test]
fn mirroring_maps_legal_actions_and_planes() {
    let atomic = random_states(42, 400);
    // Single-step states, some mid-push or mid-pull.
    let mut single = Vec::new();
    for s in random_states(43, 200) {
        let s = s.with_single(true);
        single.push(s);
        for (_, n) in s.legal_actions(&NoRepetitions).into_iter().take(12) {
            if !n.is_terminal() && n.side == s.side {
                single.push(n);
            }
        }
    }
    assert!(single.iter().any(|s| s.push_to != clew_core::state::NO_SQ));
    assert!(single.iter().any(|s| s.pull_from != clew_core::state::NO_SQ));
    for s in atomic.into_iter().chain(single) {
        let m = s.mirrored();
        // The history hash isn't mirrored (it hashes the boards as played).
        let key = |n: State| State { history: 0, ..n }.key();
        let ours: HashSet<(usize, u64)> = s
            .legal_actions(&NoRepetitions)
            .iter()
            .map(|(a, n)| (a.mirrored().index(), key(n.mirrored())))
            .collect();
        let theirs: HashSet<(usize, u64)> =
            m.legal_actions(&NoRepetitions).iter().map(|(a, n)| (a.index(), key(*n))).collect();
        assert_eq!(ours, theirs, "\n{}", s.board.diagram());
        let n = clew_core::encode::planes(s.single) * 64;
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        encode(&s, false, true, &mut a);
        encode(&m, false, false, &mut b);
        assert_eq!(a, b);
    }
}

#[test]
fn encoding_marks_steps_left_and_setup() {
    let mut a = vec![0.0; INPUT_SIZE];
    encode(&State::new(), false, false, &mut a);
    assert!(a[52 * 64..53 * 64].iter().all(|&x| x == 1.0));
    assert_eq!(a[53 * 64], 1.0);
    assert!(a[48 * 64..52 * 64].iter().all(|&x| x == 0.0));
    for s in random_states(7, 50) {
        encode(&s, true, false, &mut a);
        let plane = 48 + (4 - s.steps_left as usize);
        assert!(a[plane * 64..(plane + 1) * 64].iter().all(|&x| x == 1.0));
        assert!(a[54 * 64..55 * 64].iter().all(|&x| x == 1.0));
        let pieces: f32 = a[..12 * 64].iter().sum();
        assert_eq!(pieces as u32, s.board.all().count_ones());
    }
}

#[test]
fn the_score_rule_decides_a_capped_game() {
    // Gold has an extra rabbit.
    let board = short([
        "      rr", "        ", "        ", "       e", "E       ", "        ", "        ", "RRR     ",
    ]);
    let pos = Position::from_short_string(Color::Gold, &board).unwrap();
    let start = State::at_turn_start(from_position(&pos), Color::Gold);
    for (cap_score, winner) in [(false, None), (true, Some(Color::Gold))] {
        let mut g = Game::from_state(start, 1);
        g.cap_score = cap_score;
        assert!(g.play(Action::Step { from: 24, dir: Dir::N }));
        assert!(g.play(Action::Pass));
        let o = g.state.outcome.expect("capped");
        assert_eq!(o.reason, clew_core::Reason::Cap);
        assert_eq!(o.winner, winner);
    }
}

#[test]
fn feature_planes_mark_frozen_pieces_guards_and_captures() {
    // Gold elephant d4 beside a silver cat on c3's trap side: the cat on
    // c4 can be pushed onto c3 (no silver guard) and captured.
    let board = short([
        "      rr", "        ", "        ", "        ", "  cE    ", "        ", "        ", "RR      ",
    ]);
    let pos = Position::from_short_string(Color::Gold, &board).unwrap();
    let s = State { features: true, ..State::at_turn_start(from_position(&pos), Color::Gold) };
    let n = clew_core::encode::state_planes(&s);
    assert_eq!(n, clew_core::encode::NUM_PLANES + clew_core::encode::FEATURE_PLANES);
    let mut x = vec![0.0; n * 64];
    encode(&s, false, false, &mut x);
    let base = clew_core::encode::NUM_PLANES;
    let plane = |p: usize| &x[(base + p) * 64..(base + p + 1) * 64];
    // The cat on c4 (square 26) is frozen by the elephant.
    assert_eq!(plane(1)[26], 1.0);
    assert_eq!(plane(0).iter().sum::<f32>(), 0.0);
    // Trap c3 (18): one gold guard? d4 isn't next to c3; c4 is silver's.
    assert_eq!(plane(3)[18], 0.25);
    // The cat can be captured by a push onto c3.
    assert_eq!(plane(4)[26], 1.0);
}
