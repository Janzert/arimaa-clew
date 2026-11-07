//! A whole game: the state plus its repetition history and the moves played,
//! as self-play and the engine keep it.

use std::collections::HashMap;

use howdah_arimaa::Color;

use crate::action::Action;
use crate::convert::move_notation;
use crate::state::{Repetitions, State, repetition_key};

#[derive(Clone, Debug)]
pub struct Game {
    pub state: State,
    /// Positions at the start of each movement turn so far, by repetition
    /// key.
    pub reps: HashMap<u64, u32>,
    /// Completed moves (setups, then turns): their start state and actions.
    pub moves: Vec<(State, Vec<Action>)>,
    /// The move being made.
    pub current: Vec<Action>,
    current_start: State,
    /// Movement turns after which the game is capped (0 for none).
    pub turn_cap: u32,
    /// Decide a capped game by arimaa.com's score rule (more pieces at the
    /// latest turn where the counts differ, else silver) instead of no
    /// result.
    pub cap_score: bool,
    /// Gold's and silver's piece counts at the start of each turn.
    counts: Vec<(u32, u32)>,
}

impl Default for Game {
    fn default() -> Self {
        Game::new(0)
    }
}

impl Game {
    pub fn new(turn_cap: u32) -> Game {
        let state = State::new();
        Game {
            state,
            reps: HashMap::new(),
            moves: Vec::new(),
            current: Vec::new(),
            current_start: state,
            turn_cap,
            cap_score: false,
            counts: Vec::new(),
        }
    }

    /// A game from a turn start (no setups recorded).
    pub fn from_state(state: State, turn_cap: u32) -> Game {
        let mut g = Game {
            state,
            reps: HashMap::new(),
            moves: Vec::new(),
            current: Vec::new(),
            current_start: state,
            turn_cap,
            cap_score: false,
            counts: Vec::new(),
        };
        if state.is_turn_start() {
            *g.reps.entry(repetition_key(&state.board, state.side)).or_default() += 1;
        }
        g
    }

    /// Switches the game to single-step actions (experiment E3).
    pub fn set_single(&mut self, single: bool) {
        self.state.single = single;
        self.current_start.single = single;
    }

    /// Adds the rules-derived input features (experiment E10).
    pub fn set_features(&mut self, features: bool) {
        self.state.features = features;
        self.current_start.features = features;
    }

    pub fn legal_actions(&self) -> Vec<(Action, State)> {
        self.state.legal_actions(&self.reps)
    }

    /// Plays `action`; false if it isn't legal.
    pub fn play(&mut self, action: Action) -> bool {
        let Some(next) = self.state.play(action, &self.reps) else { return false };
        self.advance(action, next);
        true
    }

    /// Moves to `next`, the state after `action` (from
    /// [`State::legal_actions`]), without checking it.
    pub fn advance(&mut self, action: Action, next: State) {
        let before = self.state;
        self.current.push(action);
        self.state = next;
        let move_done = before.side != next.side;
        if move_done {
            let actions = std::mem::take(&mut self.current);
            self.moves.push((self.current_start, actions));
            self.current_start = next;
            if next.is_turn_start() {
                *self.reps.entry(repetition_key(&next.board, next.side)).or_default() += 1;
                let (us, them) = (next.board.occ[0].count_ones(), next.board.occ[1].count_ones());
                self.counts.push(if next.side == Color::Gold { (us, them) } else { (them, us) });
                if self.turn_cap > 0 && next.turn >= self.turn_cap && next.outcome.is_none() {
                    self.state.cap();
                    if self.cap_score {
                        let winner =
                            self.counts.iter().rev().find(|(g, s)| g != s).map_or(Color::Silver, |(g, s)| {
                                if g > s { Color::Gold } else { Color::Silver }
                            });
                        self.state.outcome.as_mut().unwrap().winner = Some(winner);
                    }
                }
            }
        }
    }

    /// The moves in notation, setups first.
    pub fn notation(&self) -> Vec<String> {
        self.moves.iter().map(|(s, a)| move_notation(s, a)).collect()
    }

    /// The game as a record: one `<n><g|s> <move>` line per move.
    pub fn record(&self) -> String {
        let mut out = String::new();
        for (i, m) in self.notation().iter().enumerate() {
            out.push_str(&format!("{}{} {}\n", i / 2 + 1, if i % 2 == 0 { 'g' } else { 's' }, m));
        }
        out
    }
}

impl Repetitions for Game {
    fn count(&self, key: u64) -> u32 {
        self.reps.count(key)
    }
}
