//! The game state Clew searches over: the relative board, where in the turn
//! (or the setup) the side to move is, and the boards the network sees as
//! history.

use howdah_arimaa::Color;

use crate::action::{Action, can_move, for_each_move, our_goal, their_goal};
use crate::board::{ARMY, Board, Dir, KEYS, NKINDS, RABBIT, THEM, US, neighbors};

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
/// on a position (board and side to move) that has stood twice before. A
/// search adds the turn starts along its path to the game's.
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

/// The term a position's `nth` occurrence adds to [`State::history`].
fn occurrence(key: u64, nth: u32) -> u64 {
    // splitmix64's finalizer.
    let mut z = key ^ (nth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// [`State::history`] for a game's turn starts (repetition keys, oldest
/// first, the current one last; each a board relative to its side to
/// move, with its piece count).
pub fn history_of(starts: &[(u64, u32)]) -> (u64, bool) {
    let Some(&(_, pieces)) = starts.last() else { return (0, false) };
    // Positions from before the last capture can't stand again.
    let since = starts.iter().rposition(|&(_, p)| p != pieces).map_or(0, |i| i + 1);
    let mut counts: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    let mut h = 0;
    let mut repeated = false;
    for &(key, _) in &starts[since..] {
        let n = counts.entry(key).or_default();
        *n += 1;
        h ^= occurrence(key, *n);
        repeated = *n > 1;
    }
    (h, repeated)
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
    /// Single-step mode (experiment E3): each action is one step, the
    /// enemy's steps of pushes and pulls included, with what a push or
    /// pull in progress allows kept in the fields below. Off: atomic
    /// actions (a push or pull is one action).
    pub single: bool,
    /// Rules-derived input features (experiment E10, outside strict zero):
    /// six more input planes. Only the encoder reads it.
    pub features: bool,
    /// Single-step mode: a push begun (the enemy left `push_to`), which one
    /// of our pieces stronger than kind `push_kind` must finish next.
    pub push_to: u8,
    pub push_kind: u8,
    /// Single-step mode: our piece of kind `pull_kind` just left
    /// `pull_from` by a simple step; a weaker enemy beside it may follow.
    pub pull_from: u8,
    pub pull_kind: u8,
    /// The turn starts since the last capture (positions from before it
    /// can't stand again), this turn's included, as a multiset hash: what
    /// the repetition rule needs of the history, so the search graph keys
    /// it ([`State::key`]). Kept by [`State::for_each_legal`] from the
    /// counts its `reps` gives; set by whoever builds a state mid-game.
    pub history: u64,
    /// This turn's start stood before (the net's repetition input).
    pub repeated: bool,
}

/// No square (for the single-step fields).
pub const NO_SQ: u8 = 255;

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
            single: false,
            features: false,
            push_to: NO_SQ,
            push_kind: 0,
            pull_from: NO_SQ,
            pull_kind: 0,
            history: 0,
            repeated: false,
        }
    }

    /// This state in single-step mode (or back to atomic actions).
    pub fn with_single(mut self, single: bool) -> State {
        self.single = single;
        self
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
            single: false,
            features: false,
            push_to: NO_SQ,
            push_kind: 0,
            pull_from: NO_SQ,
            pull_kind: 0,
            history: occurrence(repetition_key(&board, side), 1),
            repeated: false,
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

    /// A key for the search graph: everything legal moves, the result and
    /// the net's repetition input depend on (the history as
    /// [`State::history`] has it). The earlier turns' boards the net also
    /// sees aren't in it.
    pub fn key(&self) -> u64 {
        match self.phase {
            Phase::Setup { placed } => self.board.hash ^ KEYS.setup[placed as usize],
            Phase::Move => {
                let mut k = self.board.hash
                    ^ KEYS.steps_left[self.steps_left as usize]
                    ^ self.start.hash.rotate_left(29)
                    ^ self.history.rotate_left(43)
                    ^ KEYS.misc[2];
                if self.single {
                    let pending = self.push_to as u64
                        | (self.push_kind as u64) << 8
                        | (self.pull_from as u64) << 16
                        | (self.pull_kind as u64) << 24;
                    k ^= KEYS.misc[3] ^ (pending + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
                }
                k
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
            Phase::Move if self.single => self.single_steps(reps, &mut f),
            Phase::Move => {
                let steps = self.steps_left;
                for_each_move(&self.board, steps, |a, board| {
                    let left = steps - a.steps();
                    let mut next = *self;
                    next.board = *board;
                    next.steps_left = left;
                    if left == 0 {
                        let Some(seen) = self.end_count(board, reps) else { return };
                        next.end_turn_seen(seen);
                    }
                    f(a, next);
                });
                if steps < 4
                    && let Some(seen) = self.end_count(&self.board, reps)
                {
                    let mut next = *self;
                    next.end_turn_seen(seen);
                    f(Action::Pass, next);
                }
            }
        }
    }

    /// Single-step mode's legal steps: our simple steps, the enemy's steps
    /// that finish a pull or start a push, the step that finishes a pending
    /// push, and pass.
    fn single_steps(&self, reps: &impl Repetitions, f: &mut impl FnMut(Action, State)) {
        let steps = self.steps_left;
        let b = &self.board;
        let empty = !b.all();
        let free = b.unfrozen(US);
        // After a step: the end of the turn, if it was the last (and legal).
        let emit = |f: &mut dyn FnMut(Action, State), a: Action, mut next: State| {
            if next.steps_left == 0 {
                let Some(seen) = self.end_count(&next.board, reps) else { return };
                next.end_turn_seen(seen);
            }
            f(a, next);
        };
        let base = |board: Board| State {
            board,
            steps_left: steps - 1,
            push_to: NO_SQ,
            push_kind: 0,
            pull_from: NO_SQ,
            pull_kind: 0,
            ..*self
        };
        if self.push_to != NO_SQ {
            let t = self.push_to as usize;
            for k in (self.push_kind as usize + 1)..NKINDS {
                let mut ps = b.bb[US][k] & free & neighbors(1u64 << t);
                while ps != 0 {
                    let p = ps.trailing_zeros() as usize;
                    ps &= ps - 1;
                    let mut nb = *b;
                    nb.shift(US, k, p, t);
                    nb.captures_near(p);
                    emit(f, Action::Step { from: p as u8, dir: Dir::between(p, t).unwrap() }, base(nb));
                }
            }
            return;
        }
        // Our simple steps.
        for k in 0..NKINDS {
            let mut movers = b.bb[US][k] & free;
            while movers != 0 {
                let p = movers.trailing_zeros() as usize;
                movers &= movers - 1;
                let pb = 1u64 << p;
                let back = if k == RABBIT { pb >> 8 } else { 0 };
                let mut dests = neighbors(pb) & empty & !back;
                while dests != 0 {
                    let t = dests.trailing_zeros() as usize;
                    dests &= dests - 1;
                    let mut nb = *b;
                    nb.shift(US, k, p, t);
                    nb.captures_near(p);
                    let mut next = base(nb);
                    next.pull_from = p as u8;
                    next.pull_kind = k as u8;
                    emit(f, Action::Step { from: p as u8, dir: Dir::between(p, t).unwrap() }, next);
                }
            }
        }
        // Enemy steps: finishing a pull, or starting a push.
        for ke in 0..NKINDS - 1 {
            let mut victims = b.bb[THEM][ke];
            let stronger: u64 = b.bb[US][ke + 1..].iter().fold(0, |a, x| a | x) & free;
            while victims != 0 {
                let v = victims.trailing_zeros() as usize;
                victims &= victims - 1;
                let vb = 1u64 << v;
                let can_push = steps >= 2 && neighbors(vb) & stronger != 0;
                let mut dests = neighbors(vb) & empty;
                while dests != 0 {
                    let t = dests.trailing_zeros() as usize;
                    dests &= dests - 1;
                    let is_pull = self.pull_from as usize == t && ke < self.pull_kind as usize;
                    if !is_pull && !can_push {
                        continue;
                    }
                    let mut nb = *b;
                    nb.shift(THEM, ke, v, t);
                    nb.captures_near(v);
                    let mut next = base(nb);
                    if !is_pull {
                        next.push_to = v as u8;
                        next.push_kind = ke as u8;
                    }
                    emit(f, Action::Step { from: v as u8, dir: Dir::between(v, t).unwrap() }, next);
                }
            }
        }
        if steps < 4
            && let Some(seen) = self.end_count(&self.board, reps)
        {
            let mut next = base(self.board);
            next.steps_left = steps;
            next.end_turn_seen(seen);
            f(Action::Pass, next);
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
    /// turn's start and not repeat a position for the third time. Some(the
    /// times the position has stood before) if it may.
    fn end_count(&self, board: &Board, reps: &impl Repetitions) -> Option<u32> {
        if board == &self.start {
            return None;
        }
        let n = reps.count(repetition_key(&board.flipped(), self.side.opponent()));
        (n < 2).then_some(n)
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
        if placed == 32 {
            self.history = occurrence(repetition_key(&self.board, self.side), 1);
        }
    }

    /// [`State::end_turn`] onto a position that has stood `seen` times
    /// before: keeps the history.
    fn end_turn_seen(&mut self, seen: u32) {
        let captured = self.board.all().count_ones() < self.start.all().count_ones();
        self.end_turn();
        let term = occurrence(repetition_key(&self.board, self.side), seen + 1);
        self.history = if captured { term } else { self.history ^ term };
        self.repeated = seen > 0;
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
        self.push_to = NO_SQ;
        self.pull_from = NO_SQ;
        if self.outcome.is_none() && !can_move(&self.board) {
            self.outcome = Some(Outcome { winner: Some(mover), reason: Reason::Immobilization });
        }
    }

    /// The state mirrored east to west, a symmetry of the rules. (Setup
    /// states mirror too, but the mirror of one isn't reached in Clew's
    /// fixed placement order, so training leaves them unmirrored.) The
    /// `history` hash stays as it was: mirrors are for training, not the
    /// search graph.
    pub fn mirrored(&self) -> State {
        State {
            board: self.board.mirrored(),
            start: self.start.mirrored(),
            prev: [self.prev[0].mirrored(), self.prev[1].mirrored()],
            push_to: if self.push_to == NO_SQ { NO_SQ } else { self.push_to ^ 7 },
            pull_from: if self.pull_from == NO_SQ { NO_SQ } else { self.pull_from ^ 7 },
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
