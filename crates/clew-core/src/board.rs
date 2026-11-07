//! A bitboard seen from the side to move.
//!
//! Color 0 is always the side to move ("us") and moves north, toward rank 8;
//! color 1 is the opponent. At the end of a turn the board is turned around
//! with [`Board::flipped`] (ranks mirrored, colors swapped), so the next
//! side to move is color 0 again. Squares are 0 = a1 to 63 = h8 in this
//! relative frame.

pub const US: usize = 0;
pub const THEM: usize = 1;
pub const RABBIT: usize = 0;
pub const CAT: usize = 1;
pub const DOG: usize = 2;
pub const HORSE: usize = 3;
pub const CAMEL: usize = 4;
pub const ELEPHANT: usize = 5;
pub const NKINDS: usize = 6;
/// Pieces of each kind in a full army.
pub const ARMY: [u8; NKINDS] = [8, 2, 2, 2, 1, 1];

pub const TRAPS: u64 = (1 << 18) | (1 << 21) | (1 << 42) | (1 << 45);
pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xFF;
pub const RANK_8: u64 = 0xFF << 56;

/// Directions in the relative frame: north is toward the side to move's
/// goal.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Dir {
    N = 0,
    E = 1,
    S = 2,
    W = 3,
}

impl Dir {
    pub const ALL: [Dir; 4] = [Dir::N, Dir::E, Dir::S, Dir::W];

    pub fn from_index(i: usize) -> Dir {
        Dir::ALL[i]
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn opposite(self) -> Dir {
        Dir::ALL[(self as usize + 2) % 4]
    }

    /// The direction seen in a board mirrored east to west.
    pub fn mirrored(self) -> Dir {
        match self {
            Dir::E => Dir::W,
            Dir::W => Dir::E,
            d => d,
        }
    }

    /// The direction seen after [`Board::flipped`] (ranks mirrored).
    pub fn flipped(self) -> Dir {
        match self {
            Dir::N => Dir::S,
            Dir::S => Dir::N,
            d => d,
        }
    }

    /// The square one step from `sq`, if it's on the board.
    #[inline]
    pub fn step(self, sq: usize) -> Option<usize> {
        let (f, r) = (sq % 8, sq / 8);
        match self {
            Dir::N if r < 7 => Some(sq + 8),
            Dir::S if r > 0 => Some(sq - 8),
            Dir::E if f < 7 => Some(sq + 1),
            Dir::W if f > 0 => Some(sq - 1),
            _ => None,
        }
    }

    /// The direction from `from` to its neighbour `to`.
    pub fn between(from: usize, to: usize) -> Option<Dir> {
        Dir::ALL.into_iter().find(|d| d.step(from) == Some(to))
    }
}

#[inline]
pub fn north(b: u64) -> u64 {
    b << 8
}
#[inline]
pub fn south(b: u64) -> u64 {
    b >> 8
}
#[inline]
pub fn east(b: u64) -> u64 {
    (b & !FILE_H) << 1
}
#[inline]
pub fn west(b: u64) -> u64 {
    (b & !FILE_A) >> 1
}
#[inline]
pub fn neighbors(b: u64) -> u64 {
    north(b) | south(b) | east(b) | west(b)
}

/// The board mirrored east to west.
#[inline]
pub fn mirror_files(b: u64) -> u64 {
    // Reverse the bits within each byte (each rank).
    let b = ((b >> 1) & 0x5555_5555_5555_5555) | ((b & 0x5555_5555_5555_5555) << 1);
    let b = ((b >> 2) & 0x3333_3333_3333_3333) | ((b & 0x3333_3333_3333_3333) << 2);
    ((b >> 4) & 0x0F0F_0F0F_0F0F_0F0F) | ((b & 0x0F0F_0F0F_0F0F_0F0F) << 4)
}

const fn splitmix64(state: u64) -> (u64, u64) {
    let state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

/// Zobrist keys: pieces by relative color, kind and square, plus keys for
/// the turn state (steps left, setup progress, repetition).
pub struct Keys {
    pub pieces: [[[u64; 64]; NKINDS]; 2],
    pub steps_left: [u64; 5],
    pub setup: [u64; 33],
    pub misc: [u64; 8],
}

pub const KEYS: Keys = {
    let mut pieces = [[[0u64; 64]; NKINDS]; 2];
    let mut state = 0x636C_6577_2D7A_6B65_u64;
    let mut i = 0;
    while i < 2 * NKINDS * 64 {
        let (next, key) = splitmix64(state);
        state = next;
        pieces[i / (NKINDS * 64)][i / 64 % NKINDS][i % 64] = key;
        i += 1;
    }
    let mut steps_left = [0u64; 5];
    let mut j = 0;
    while j < 5 {
        let (next, key) = splitmix64(state);
        state = next;
        steps_left[j] = key;
        j += 1;
    }
    let mut setup = [0u64; 33];
    let mut j = 0;
    while j < 33 {
        let (next, key) = splitmix64(state);
        state = next;
        setup[j] = key;
        j += 1;
    }
    let mut misc = [0u64; 8];
    let mut j = 0;
    while j < 8 {
        let (next, key) = splitmix64(state);
        state = next;
        misc[j] = key;
        j += 1;
    }
    Keys { pieces, steps_left, setup, misc }
};

/// Bitboards by relative color and kind, with a Zobrist hash of the pieces.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Board {
    pub bb: [[u64; NKINDS]; 2],
    pub occ: [u64; 2],
    pub hash: u64,
}

impl Default for Board {
    fn default() -> Self {
        Board::empty()
    }
}

impl Board {
    pub const fn empty() -> Board {
        Board { bb: [[0; NKINDS]; 2], occ: [0; 2], hash: 0 }
    }

    #[inline]
    pub fn all(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }

    #[inline]
    pub fn put(&mut self, c: usize, k: usize, sq: usize) {
        let b = 1u64 << sq;
        debug_assert!(self.all() & b == 0, "square {sq} taken");
        self.bb[c][k] |= b;
        self.occ[c] |= b;
        self.hash ^= KEYS.pieces[c][k][sq];
    }

    #[inline]
    pub fn remove(&mut self, c: usize, k: usize, sq: usize) {
        let b = 1u64 << sq;
        self.bb[c][k] &= !b;
        self.occ[c] &= !b;
        self.hash ^= KEYS.pieces[c][k][sq];
    }

    #[inline]
    pub fn shift(&mut self, c: usize, k: usize, from: usize, to: usize) {
        let bits = (1u64 << from) | (1u64 << to);
        self.bb[c][k] ^= bits;
        self.occ[c] ^= bits;
        self.hash ^= KEYS.pieces[c][k][from] ^ KEYS.pieces[c][k][to];
    }

    #[inline]
    pub fn kind_at(&self, c: usize, sq: usize) -> Option<usize> {
        let b = 1u64 << sq;
        if self.occ[c] & b == 0 {
            return None;
        }
        (0..NKINDS).find(|&k| self.bb[c][k] & b != 0)
    }

    /// The piece on `sq` as (relative color, kind).
    pub fn piece_at(&self, sq: usize) -> Option<(usize, usize)> {
        (0..2).find_map(|c| self.kind_at(c, sq).map(|k| (c, k)))
    }

    pub fn count(&self, c: usize, k: usize) -> u32 {
        self.bb[c][k].count_ones()
    }

    /// Removes an unguarded piece from the trap next to `sq` (the square a
    /// piece just left), returning it as (color, kind, square). A square
    /// touches at most one trap.
    #[inline]
    pub fn captures_near(&mut self, sq: usize) -> Option<(usize, usize, usize)> {
        let traps = TRAPS & neighbors(1u64 << sq) & self.all();
        if traps == 0 {
            return None;
        }
        let t = traps.trailing_zeros() as usize;
        let c = if self.occ[0] >> t & 1 != 0 { 0 } else { 1 };
        if neighbors(1u64 << t) & self.occ[c] == 0 {
            let k = self.kind_at(c, t).unwrap();
            self.remove(c, k, t);
            return Some((c, k, t));
        }
        None
    }

    /// Pieces of color `c` that aren't frozen: next to a friend, or not
    /// next to a stronger enemy.
    pub fn unfrozen(&self, c: usize) -> u64 {
        let op = 1 - c;
        let friends = neighbors(self.occ[c]);
        let mut stronger = 0;
        let mut free = 0;
        for k in (0..NKINDS).rev() {
            free |= self.bb[c][k] & (friends | !neighbors(stronger));
            stronger |= self.bb[op][k];
        }
        free
    }

    /// Enemy pieces weaker than kind `k`.
    #[inline]
    pub fn weaker_enemies(&self, c: usize, k: usize) -> u64 {
        self.bb[1 - c][..k].iter().fold(0, |a, b| a | b)
    }

    /// The board seen by the other side: ranks mirrored, colors swapped.
    pub fn flipped(&self) -> Board {
        let mut b = Board::empty();
        for c in 0..2 {
            for k in 0..NKINDS {
                let bits = self.bb[c][k].swap_bytes();
                b.bb[1 - c][k] = bits;
            }
            b.occ[1 - c] = self.occ[c].swap_bytes();
        }
        b.hash = b.compute_hash();
        b
    }

    /// The board mirrored east to west (a symmetry of the rules).
    pub fn mirrored(&self) -> Board {
        let mut b = Board::empty();
        for c in 0..2 {
            for k in 0..NKINDS {
                b.bb[c][k] = mirror_files(self.bb[c][k]);
            }
            b.occ[c] = mirror_files(self.occ[c]);
        }
        b.hash = b.compute_hash();
        b
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0;
        for c in 0..2 {
            for k in 0..NKINDS {
                let mut bits = self.bb[c][k];
                while bits != 0 {
                    let sq = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    h ^= KEYS.pieces[c][k][sq];
                }
            }
        }
        h
    }

    /// Checks the bitboards agree with each other and with the hash.
    pub fn is_consistent(&self) -> bool {
        let mut seen = 0u64;
        for c in 0..2 {
            let mut occ = 0;
            for k in 0..NKINDS {
                if self.bb[c][k] & seen != 0 {
                    return false;
                }
                seen |= self.bb[c][k];
                occ |= self.bb[c][k];
            }
            if occ != self.occ[c] {
                return false;
            }
        }
        self.hash == self.compute_hash()
    }

    /// Board diagram, `x` for empty traps, with color 0 as gold (upper
    /// case).
    pub fn diagram(&self) -> String {
        const LETTERS: [[char; NKINDS]; 2] = [['R', 'C', 'D', 'H', 'M', 'E'], ['r', 'c', 'd', 'h', 'm', 'e']];
        let mut s = String::from(" +-----------------+\n");
        for r in (0..8).rev() {
            s.push_str(&format!("{}|", r + 1));
            for f in 0..8 {
                let sq = r * 8 + f;
                let ch = match self.piece_at(sq) {
                    Some((c, k)) => LETTERS[c][k],
                    None if TRAPS >> sq & 1 != 0 => 'x',
                    None => '.',
                };
                s.push(' ');
                s.push(ch);
            }
            s.push_str(" |\n");
        }
        s.push_str(" +-----------------+\n   a b c d e f g h\n");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_files_reverses_each_rank() {
        assert_eq!(mirror_files(1), 1 << 7);
        assert_eq!(mirror_files(1 << 9), 1 << 14);
        assert_eq!(mirror_files(FILE_A), FILE_H);
        let x = 0x0123_4567_89AB_CDEF;
        assert_eq!(mirror_files(mirror_files(x)), x);
    }

    #[test]
    fn flip_and_mirror_keep_the_board_consistent() {
        let mut b = Board::empty();
        b.put(US, ELEPHANT, 12);
        b.put(THEM, RABBIT, 50);
        b.put(US, CAT, 7);
        let f = b.flipped();
        assert!(f.is_consistent());
        assert_eq!(f.kind_at(THEM, 12 ^ 56), Some(ELEPHANT));
        assert_eq!(f.kind_at(US, 50 ^ 56), Some(RABBIT));
        assert_eq!(f.flipped(), b);
        let m = b.mirrored();
        assert!(m.is_consistent());
        assert_eq!(m.kind_at(US, 12 ^ 7), Some(ELEPHANT));
        assert_eq!(m.mirrored(), b);
    }

    #[test]
    fn dirs_step_and_mirror() {
        assert_eq!(Dir::N.step(56), None);
        assert_eq!(Dir::E.step(7), None);
        assert_eq!(Dir::W.step(9), Some(8));
        assert_eq!(Dir::between(9, 17), Some(Dir::N));
        for d in Dir::ALL {
            assert_eq!(d.mirrored().mirrored(), d);
            assert_eq!(d.opposite().opposite(), d);
        }
    }
}
