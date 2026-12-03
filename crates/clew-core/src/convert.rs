//! Between Clew's relative frame and howdah-arimaa's absolute positions and
//! notation.

use howdah_arimaa::{Color, Piece, PieceKind, Placement, Position, Square, Step, notation};

use crate::action::Action;
use crate::board::{Board, Dir, NKINDS, THEM, US};
use std::collections::HashMap;

use crate::state::{Phase, State, history_of, repetition_key};

pub const KINDS: [PieceKind; NKINDS] = [
    PieceKind::Rabbit,
    PieceKind::Cat,
    PieceKind::Dog,
    PieceKind::Horse,
    PieceKind::Camel,
    PieceKind::Elephant,
];

/// The absolute square of relative square `sq` for `side` to move.
pub fn abs_square(sq: usize, side: Color) -> usize {
    match side {
        Color::Gold => sq,
        Color::Silver => sq ^ 56,
    }
}

fn abs_dir(dir: Dir, side: Color) -> howdah_arimaa::Dir {
    let d = if side == Color::Silver { dir.flipped() } else { dir };
    match d {
        Dir::N => howdah_arimaa::Dir::N,
        Dir::S => howdah_arimaa::Dir::S,
        Dir::E => howdah_arimaa::Dir::E,
        Dir::W => howdah_arimaa::Dir::W,
    }
}

fn color_of(c: usize, side: Color) -> Color {
    if c == US { side } else { side.opponent() }
}

/// The absolute position of a relative board with `side` to move.
pub fn to_position(board: &Board, side: Color) -> Position {
    let mut pos = Position::empty(side);
    for c in 0..2 {
        for k in 0..NKINDS {
            let mut bits = board.bb[c][k];
            while bits != 0 {
                let sq = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let abs = Square::new(abs_square(sq, side) as u8).unwrap();
                pos.set(abs, Some(Piece::new(color_of(c, side), KINDS[k])));
            }
        }
    }
    pos
}

/// The board of `pos` relative to its side to move.
pub fn from_position(pos: &Position) -> Board {
    let side = pos.side_to_move();
    let mut b = Board::empty();
    for (sq, piece) in pos.pieces() {
        let c = if piece.color == side { US } else { THEM };
        b.put(c, piece.kind.index(), abs_square(sq.index() as usize, side));
    }
    b
}

/// The state at the start of the turn of `pos`'s side to move, with the
/// boards that started the previous two turns, oldest first (`earlier` may
/// be shorter).
pub fn state_from_positions(pos: &Position, earlier: &[Position], turn: u32) -> State {
    let mut s = State::at_turn_start(from_position(pos), pos.side_to_move());
    s.turn = turn;
    let n = earlier.len();
    if n >= 1 {
        s.prev[0] = relative_to(&earlier[n - 1], pos.side_to_move());
    }
    if n >= 2 {
        s.prev[1] = relative_to(&earlier[n - 2], pos.side_to_move());
    }
    s
}

/// `pos`'s board seen from `side`.
fn relative_to(pos: &Position, side: Color) -> Board {
    let b = from_position(pos);
    if pos.side_to_move() == side { b } else { b.flipped() }
}

/// The move's notation, from the state where the turn (or setup) began and
/// its actions: steps with capture tokens (`Ed2n Ec3x`), or placements.
pub fn move_notation(start: &State, actions: &[Action]) -> String {
    let side = start.side;
    if start.is_setup() {
        let placements: Vec<Placement> = actions
            .iter()
            .filter_map(|a| match *a {
                Action::Place { kind, square } => Some(Placement {
                    piece: Piece::new(side, KINDS[kind as usize]),
                    square: Square::new(abs_square(square as usize, side) as u8).unwrap(),
                }),
                _ => None,
            })
            .collect();
        return notation::format_placements(&placements);
    }
    let mut board = start.board;
    let mut pos = to_position(&board, side);
    let mut effects = Vec::new();
    for &a in actions {
        for (c, k, from, to) in a.raw_steps(&board) {
            let piece = Piece::new(color_of(c, side), KINDS[k]);
            let dir = abs_dir(Dir::between(from, to).unwrap(), side);
            let step = Step::new(piece, Square::new(abs_square(from, side) as u8).unwrap(), dir);
            effects.push(pos.apply_step(step).expect("a generated step applies"));
        }
        a.apply(&mut board);
    }
    notation::format_steps(&effects)
}

/// Clew's state at the end of a howdah game, with the repetition counts of
/// the positions since the setups (the current one included).
pub fn state_from_game(g: &howdah_arimaa::Game) -> (State, HashMap<u64, u32>) {
    let abs = g.start_ply() + g.ply_count();
    let pos = g.current_position();
    let mut reps = HashMap::new();
    if abs == 0 {
        return (State::new(), reps);
    }
    if abs == 1 {
        // Silver to set up, gold's pieces placed.
        let mut s = State::new();
        s.board = from_position(pos);
        s.side = Color::Silver;
        s.phase = Phase::Setup { placed: 16 };
        return (s, reps);
    }
    let first = 2usize.saturating_sub(g.start_ply());
    let mut earlier = Vec::new();
    let mut starts = Vec::new();
    for ply in first..=g.ply_count() {
        let p = g.position_at(ply).unwrap();
        let board = from_position(p);
        let key = repetition_key(&board, p.side_to_move());
        *reps.entry(key).or_insert(0) += 1;
        starts.push((key, board.all().count_ones()));
        if ply < g.ply_count() {
            earlier.push(p.clone());
        }
    }
    let mut s = state_from_positions(pos, &earlier, (abs - 2) as u32);
    (s.history, s.repeated) = history_of(&starts);
    (s, reps)
}
