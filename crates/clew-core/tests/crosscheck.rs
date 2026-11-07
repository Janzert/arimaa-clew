//! Clew's rules against howdah-arimaa's, which are themselves checked
//! against pyrimaa.
//!
//! - Random games: every move Clew makes is played into a howdah `Game`
//!   from its notation; the positions and results must agree.
//! - Unique moves: from positions met in those games, the set of boards a
//!   turn can end on must be the same as `TurnBuilder`'s, step by step.

use std::collections::HashSet;

use clew_core::convert::{from_position, to_position};
use clew_core::state::Reason;
use clew_core::{Action, Game, NoRepetitions, State};
use howdah_arimaa::{Color, StepKind, TurnBuilder, WinReason};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Picks a random legal action, preferring captures and goals a little so
/// games reach their endings.
fn random_action(game: &Game, rng: &mut Rng) -> Option<(Action, State)> {
    let legal = game.legal_actions();
    if legal.is_empty() {
        return None;
    }
    if rng.below(4) == 0 {
        // Prefer an action that ends the game or takes a piece.
        let count = |s: &State| s.board.occ[0].count_ones() + s.board.occ[1].count_ones();
        let now = count(&game.state);
        if let Some(x) = legal.iter().find(|(_, s)| s.is_terminal() || count(s) < now) {
            return Some(*x);
        }
    }
    Some(legal[rng.below(legal.len())])
}

fn reason_matches(clew: Reason, howdah: WinReason) -> bool {
    matches!(
        (clew, howdah),
        (Reason::Goal, WinReason::Goal)
            | (Reason::Elimination, WinReason::Elimination)
            | (Reason::Immobilization, WinReason::Immobilization)
    )
}

#[test]
fn random_games_agree_with_howdah() {
    let mut rng = Rng(12345);
    let mut results = [0usize; 4];
    for g in 0..300 {
        let mut game = Game::new(400);
        let mut reference = howdah_arimaa::Game::new();
        let mut moves_seen = 0;
        while !game.state.is_terminal() {
            let Some((a, next)) = random_action(&game, &mut rng) else {
                panic!("game {g}: no legal action but no result\n{}", game.state.board.diagram());
            };
            game.advance(a, next);
            if game.moves.len() > moves_seen {
                moves_seen = game.moves.len();
                let notation = game.notation().pop().unwrap();
                let result = reference.play_notation(&notation).unwrap_or_else(|e| {
                    panic!("game {g}: howdah refused {notation:?}: {e}\n{}", game.record())
                });
                let pos = reference.current_position();
                assert_eq!(
                    &to_position(&game.state.board, game.state.side),
                    pos,
                    "game {g} after {notation}"
                );
                match (game.state.outcome, result) {
                    (None, None) => {}
                    (Some(o), _) if o.reason == Reason::Cap => {}
                    (Some(o), Some(r)) => {
                        assert_eq!(o.winner, Some(r.winner), "game {g}: winner\n{}", game.record());
                        assert!(reason_matches(o.reason, r.reason), "game {g}: {o:?} vs {r:?}");
                    }
                    (o, r) => panic!("game {g}: clew {o:?}, howdah {r:?}\n{}", game.record()),
                }
            }
        }
        let o = game.state.outcome.unwrap();
        results[o.reason as usize] += 1;
    }
    eprintln!("goal, elimination, immobilization, cap: {results:?}");
    assert!(results[0] > 0 && results[1] > 0);
}

/// The boards a turn from `pos` can end on, other than `pos`'s own, by
/// howdah's step-by-step rules (repetition ignored).
fn reference_finals(pos: &howdah_arimaa::Position) -> HashSet<String> {
    type Key = (
        String,
        usize,
        Option<howdah_arimaa::Square>,
        Option<(howdah_arimaa::Square, howdah_arimaa::PieceKind)>,
    );
    fn dfs(tb: &mut TurnBuilder, seen: &mut HashSet<Key>, finals: &mut HashSet<String>) {
        for (step, _) in tb.legal_steps() {
            tb.try_step(step).expect("legal step");
            let last = tb.steps().last().unwrap();
            let pull = (last.kind == StepKind::Simple)
                .then_some((last.effect.step.from, last.effect.step.piece.kind));
            let board = tb.position().to_short_string();
            if tb.can_finish().is_ok() {
                finals.insert(board.clone());
            }
            let key = (board, tb.steps_left(), tb.push_pending(), pull);
            if tb.steps_left() > 0 && seen.insert(key) {
                dfs(tb, seen, finals);
            }
            tb.undo();
        }
    }
    let mut finals = HashSet::new();
    dfs(&mut TurnBuilder::new(pos), &mut HashSet::new(), &mut finals);
    finals
}

/// The same set by Clew's atomic actions, through states (so the end-of-turn
/// rules are the state's, not the test's).
fn clew_finals(state: &State) -> HashSet<String> {
    fn dfs(s: &State, seen: &mut HashSet<u64>, finals: &mut HashSet<String>) {
        for (_, next) in s.legal_actions(&NoRepetitions) {
            if next.side != s.side {
                // The turn ended: `next` is from the opponent's view.
                let mut pos = to_position(&next.board, next.side);
                pos.set_side_to_move(s.side);
                finals.insert(pos.to_short_string());
            } else if seen.insert(next.key()) {
                dfs(&next, seen, finals);
            }
        }
    }
    let mut finals = HashSet::new();
    dfs(state, &mut HashSet::new(), &mut finals);
    finals
}

#[test]
fn unique_moves_agree_with_turn_builder() {
    let mut rng = Rng(777);
    let mut checked = 0;
    let mut total = 0;
    'games: for _ in 0..40 {
        let mut game = Game::new(200);
        while !game.state.is_terminal() {
            if game.state.is_turn_start() && rng.below(6) == 0 {
                let pos = to_position(&game.state.board, game.state.side);
                assert_eq!(from_position(&pos), game.state.board);
                let theirs = reference_finals(&pos);
                let ours = clew_finals(&game.state);
                assert_eq!(ours.len(), theirs.len(), "unique moves from {}", pos.to_short_string());
                assert_eq!(ours, theirs);
                checked += 1;
                total += ours.len();
                if checked >= 60 {
                    break 'games;
                }
            }
            let Some((a, next)) = random_action(&game, &mut rng) else { break };
            game.advance(a, next);
        }
    }
    eprintln!("{checked} positions, {total} unique moves");
    assert!(checked >= 30);
}

#[test]
fn silver_frame_round_trips() {
    let mut rng = Rng(99);
    let mut game = Game::new(50);
    while !game.state.is_terminal() {
        if game.state.side == Color::Silver && game.state.is_turn_start() {
            let pos = to_position(&game.state.board, game.state.side);
            assert_eq!(pos.side_to_move(), Color::Silver);
            assert_eq!(from_position(&pos), game.state.board);
        }
        let Some((a, next)) = random_action(&game, &mut rng) else { break };
        game.advance(a, next);
    }
}

/// The engine rebuilds Clew's state from howdah's game before each search;
/// it must be the state Clew's own game reached, history and repetition
/// counts included.
#[test]
fn state_from_a_howdah_game_matches_clews() {
    let mut rng = Rng(4242);
    for _ in 0..30 {
        let mut game = Game::new(120);
        let mut reference = howdah_arimaa::Game::new();
        let mut moves_seen = 0;
        while !game.state.is_terminal() {
            if game.state.phase != clew_core::Phase::Move || game.state.is_turn_start() {
                let at_move_start = game.current.is_empty();
                if at_move_start {
                    let (s, reps) = clew_core::convert::state_from_game(&reference);
                    assert_eq!(s.board, game.state.board, "board");
                    assert_eq!(s.side, game.state.side);
                    assert_eq!(s.phase, game.state.phase);
                    if !s.is_setup() {
                        assert_eq!(s.start, game.state.start, "start");
                        assert_eq!(s.prev, game.state.prev, "previous turns' boards");
                        assert_eq!(s.turn, game.state.turn);
                        assert_eq!(s.steps_left, 4);
                        assert_eq!(reps, game.reps, "repetition counts");
                    }
                }
            }
            let Some((a, next)) = random_action(&game, &mut rng) else { break };
            game.advance(a, next);
            if game.moves.len() > moves_seen {
                moves_seen = game.moves.len();
                if game.state.is_terminal() {
                    break;
                }
                reference.play_notation(&game.notation().pop().unwrap()).unwrap();
            }
        }
    }
}

/// Single-step mode reaches exactly the same set of turns.
fn clew_finals_single(state: &State) -> HashSet<String> {
    clew_finals(&state.with_single(true))
}

#[test]
fn single_step_unique_moves_agree_with_turn_builder() {
    let mut rng = Rng(31337);
    let mut checked = 0;
    'games: for _ in 0..40 {
        let mut game = Game::new(200);
        while !game.state.is_terminal() {
            if game.state.is_turn_start() && rng.below(6) == 0 {
                let pos = to_position(&game.state.board, game.state.side);
                let theirs = reference_finals(&pos);
                let ours = clew_finals_single(&game.state);
                assert_eq!(ours, theirs, "single steps from {}", pos.to_short_string());
                checked += 1;
                if checked >= 50 {
                    break 'games;
                }
            }
            let Some((a, next)) = random_action(&game, &mut rng) else { break };
            game.advance(a, next);
        }
    }
    assert!(checked >= 30);
}

#[test]
fn single_step_games_agree_with_howdah() {
    let mut rng = Rng(2718);
    for g in 0..150 {
        let mut game = Game::new(300);
        game.set_single(true);
        let mut reference = howdah_arimaa::Game::new();
        let mut moves_seen = 0;
        while !game.state.is_terminal() {
            let Some((a, next)) = random_action(&game, &mut rng) else {
                panic!("game {g}: stuck\n{}", game.state.board.diagram());
            };
            game.advance(a, next);
            if game.moves.len() > moves_seen {
                moves_seen = game.moves.len();
                let notation = game.notation().pop().unwrap();
                let result = reference.play_notation(&notation).unwrap_or_else(|e| {
                    panic!("game {g}: howdah refused {notation:?}: {e}\n{}", game.record())
                });
                assert_eq!(&to_position(&game.state.board, game.state.side), reference.current_position());
                if let (Some(o), Some(r)) = (game.state.outcome, result) {
                    assert_eq!(o.winner, Some(r.winner), "game {g}");
                }
            }
        }
    }
}
