//! The game state Clew searches over: the relative board, where in the turn
//! (or the setup) the side to move is, and the boards the network sees as
//! history.

use howdah_arimaa::Color;

use crate::action::{Action, can_move, for_each_move, our_goal, their_goal};
use crate::board::{ARMY, Board, KEYS, NKINDS, RABBIT, THEM, US};

/// How a finished game was decided.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Reason {
    Goal,
    Elimination,
    Immobilization,
    /// The turn cap: no result.
    Cap,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Outcome {
    /// `None` for a capped game.
    pub winner: Option<Color>,
    pub reason: Reason,
}

/// Counts of earlier positions, for the repetition rule: a turn may not end
/// on a position (board and side to move) that has stood twice before.
pub trait Repetitions {
    fn count(&self, key: u64) -> u32;
}

/// No history: repetition never applies.
pub struct NoRepetitions;

impl Repetitions for NoRepetitions {
    fn count(&self, _key: u64) -> u32 {
        0
    }
}

impl<S: std::hash::BuildHasher> Repetitions for std::collections::HashMap<u64, u32, S> {
    fn count(&self, key: u64) -> u32 {
        self.get(&key).copied().unwrap_or(0)
    }
}

/// The repetition key of a position: the board relative to `side`, which is
/// to move.
pub fn repetition_key(board: &Board, side: Color) -> u64 {
    board.hash ^ KEYS.misc[side.index()]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Phase {
    /// `placed` pieces of the 32 placed so far (gold's 16, then silver's).
    Setup {
        placed: u8,
    },
    Move,
}

/// Where a game stands, from the side to move's point of view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct State {
    /// The board relative to the side to move.
    pub board: Board,
    /// The side to move, absolutely.
    pub side: Color,
    pub phase: Phase,
    /// Steps left in this turn (4 at its start).
    pub steps_left: u8,
    /// The board at the start of this turn.
    pub start: Board,
    /// The boards at the start of the previous two turns (the opponent's
    /// last turn, then ours), relative to the side to move. Empty boards
    /// before the game has that many turns.
    pub prev: [Board; 2],
    /// Movement turns completed (plies after the setups).
    pub turn: u32,
    pub outcome: Option<Outcome>,
}

impl Default for State {
    fn default() -> Self {
        State::new()
    }
}

/// The relative square of setup placement `n` (0..16): rank 1 from a to h,
/// then rank 2.
pub fn setup_square(n: u8) -> u8 {
    n
}

impl State {
    /// The start of a game: gold to set up on an empty board.
    pub fn new() -> State {
        State {
            board: Board::empty(),
            side: Color::Gold,
            phase: Phase::Setup { placed: 0 },
            steps_left: 4,
            start: Board::empty(),
            prev: [Board::empty(); 2],
            turn: 0,
            outcome: None,
        }
    }

    /// A state at the start of a movement turn on `board` (relative to
    /// `side`), with no history.
    pub fn at_turn_start(board: Board, side: Color) -> State {
        let mut s = State {
            board,
            side,
            phase: Phase::Move,
            steps_left: 4,
            start: board,
            prev: [Board::empty(); 2],
            turn: 0,
            outcome: None,
        };
        if !can_move(&board) {
            s.outcome = Some(Outcome { winner: Some(side.opponent()), reason: Reason::Immobilization });
        }
        s
    }

    pub fn is_setup(&self) -> bool {
        matches!(self.phase, Phase::Setup { .. })
    }

    pub fn is_turn_start(&self) -> bool {
        self.phase == Phase::Move && self.steps_left == 4
    }

    pub fn is_terminal(&self) -> bool {
        self.outcome.is_some()
    }

    /// The game's result from the side to move's view: 1 won, -1 lost, 0
    /// no result (capped). `None` while the game goes on.
    pub fn terminal_value(&self) -> Option<f32> {
        self.outcome.map(|o| match o.winner {
            None => 0.0,
            Some(w) if w == self.side => 1.0,
            Some(_) => -1.0,
        })
    }

    /// A key for the search graph: everything legal moves and the result
    /// depend on, apart from repetition history.
    pub fn key(&self) -> u64 {
        match self.phase {
            Phase::Setup { placed } => self.board.hash ^ KEYS.setup[placed as usize],
            Phase::Move => {
                self.board.hash
                    ^ KEYS.steps_left[self.steps_left as usize]
                    ^ self.start.hash.rotate_left(29)
                    ^ KEYS.misc[2]
            }
        }
    }

    /// Pieces of each kind still to place during setup.
    pub fn setup_remaining(&self) -> [u8; NKINDS] {
        let mut r = ARMY;
        for (k, n) in r.iter_mut().enumerate() {
            *n -= self.board.count(US, k) as u8;
        }
        r
    }

    /// Calls `f(action, next)` for every legal action. `reps` gives the
    /// repetition counts of the game so far (and of the search path).
    pub fn for_each_legal(&self, reps: &impl Repetitions, mut f: impl FnMut(Action, State)) {
        if self.outcome.is_some() {
            return;
        }
        match self.phase {
            Phase::Setup { placed } => {
                let square = setup_square(placed % 16);
                let remaining = self.setup_remaining();
                for (kind, &n) in remaining.iter().enumerate() {
                    if n > 0 {
                        let a = Action::Place { kind: kind as u8, square };
                        let mut next = *self;
                        next.board.put(US, kind, square as usize);
                        next.after_place();
                        f(a, next);
                    }
                }
            }
            Phase::Move => {
                let steps = self.steps_left;
                for_each_move(&self.board, steps, |a, board| {
                    let left = steps - a.steps();
                    if left == 0 && !self.can_end_on(board, reps) {
                        return;
                    }
                    let mut next = *self;
                    next.board = *board;
                    next.steps_left = left;
                    if left == 0 {
                        next.end_turn();
                    }
                    f(a, next);
                });
                if steps < 4 && self.can_end_on(&self.board, reps) {
                    let mut next = *self;
                    next.end_turn();
                    f(Action::Pass, next);
                }
            }
        }
    }

    pub fn legal_actions(&self, reps: &impl Repetitions) -> Vec<(Action, State)> {
        let mut out = Vec::with_capacity(64);
        self.for_each_legal(reps, |a, s| out.push((a, s)));
        out
    }

    /// The state after `action`, if it's legal.
    pub fn play(&self, action: Action, reps: &impl Repetitions) -> Option<State> {
        let mut found = None;
        self.for_each_legal(reps, |a, s| {
            if a == action {
                found = Some(s);
            }
        });
        found
    }

    /// Whether the turn may end with `board`: it must differ from the
    /// turn's start and not repeat a position for the third time.
    fn can_end_on(&self, board: &Board, reps: &impl Repetitions) -> bool {
        if board == &self.start {
            return false;
        }
        reps.count(repetition_key(&board.flipped(), self.side.opponent())) < 2
    }

    fn after_place(&mut self) {
        let Phase::Setup { placed } = self.phase else { unreachable!() };
        let placed = placed + 1;
        if placed % 16 != 0 {
            self.phase = Phase::Setup { placed };
            return;
        }
        // This side's setup is done.
        self.board = self.board.flipped();
        self.side = self.side.opponent();
        self.phase = if placed == 32 { Phase::Move } else { Phase::Setup { placed } };
        self.steps_left = 4;
        self.start = self.board;
    }

    /// Ends the turn: checks how the game ended, then turns the board to the
    /// opponent.
    pub(crate) fn end_turn(&mut self) {
        let mover = self.side;
        let opp = mover.opponent();
        let b = &self.board;
        let ended = |winner, reason| Some(Outcome { winner: Some(winner), reason });
        self.outcome = if our_goal(b) {
            ended(mover, Reason::Goal)
        } else if their_goal(b) {
            ended(opp, Reason::Goal)
        } else if b.bb[THEM][RABBIT] == 0 {
            ended(mover, Reason::Elimination)
        } else if b.bb[US][RABBIT] == 0 {
            ended(opp, Reason::Elimination)
        } else {
            None
        };
        let finished_start = self.start;
        self.board = self.board.flipped();
        self.side = opp;
        self.prev = [finished_start.flipped(), self.prev[0].flipped()];
        self.start = self.board;
        self.steps_left = 4;
        self.turn += 1;
        if self.outcome.is_none() && !can_move(&self.board) {
            self.outcome = Some(Outcome { winner: Some(mover), reason: Reason::Immobilization });
        }
    }

    /// The state mirrored east to west, a symmetry of the rules. (Setup
    /// states mirror too, but the mirror of one isn't reached in Clew's
    /// fixed placement order, so training leaves them unmirrored.)
    pub fn mirrored(&self) -> State {
        State {
            board: self.board.mirrored(),
            start: self.start.mirrored(),
            prev: [self.prev[0].mirrored(), self.prev[1].mirrored()],
            ..*self
        }
    }

    /// Ends the game on the turn cap.
    pub fn cap(&mut self) {
        self.outcome = Some(Outcome { winner: None, reason: Reason::Cap });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_fills_both_home_ranks() {
        let mut s = State::new();
        let reps = NoRepetitions;
        while s.is_setup() {
            let (_, next) = s.legal_actions(&reps)[0];
            s = next;
        }
        assert_eq!(s.side, Color::Gold);
        assert!(s.is_turn_start());
        assert_eq!(s.board.occ[US], 0xFFFF);
        assert_eq!(s.board.occ[THEM], 0xFFFF << 48);
        for k in 0..NKINDS {
            assert_eq!(s.board.count(US, k), ARMY[k] as u32);
            assert_eq!(s.board.count(THEM, k), ARMY[k] as u32);
        }
    }
}
