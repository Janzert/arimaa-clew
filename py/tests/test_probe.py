import numpy as np

from clew import probe_targets
from clew.probe import auc

RABBIT, CAMEL, ELEPHANT = 0, 4, 5


def position(pieces, steps=4):
    """One stored movement-phase state: `pieces` is (color, kind, square)
    in the side to move's frame (color 0 is the side to move, a1 = 0)."""
    boards = np.zeros((1, 4, 12), np.uint64)
    for c, k, sq in pieces:
        boards[0, :, c * 6 + k] |= np.uint64(1 << sq)
    meta = np.zeros((1, 8), np.uint8)
    meta[0, 0] = steps
    meta[0, 1] = 255
    meta[0, 5:7] = 255
    return boards, meta, np.array([10], np.uint32)


def test_goal_needs_the_steps_and_an_unfrozen_rabbit():
    # Our rabbit on a6 (40) needs two steps to reach a8.
    pieces = [(0, RABBIT, 40), (0, ELEPHANT, 3), (1, ELEPHANT, 7), (1, RABBIT, 15)]
    for steps, can in ((1, False), (2, True), (4, True)):
        g_us, _, _, _ = probe_targets(*position(pieces, steps))
        assert g_us[0] == can
    # Their camel beside it on b6 (41) freezes it.
    g_us, _, _, _ = probe_targets(*position(pieces + [(1, CAMEL, 41)]))
    assert not g_us[0]


def test_their_goal_is_from_the_board_as_it_stands():
    # Their rabbit on h3 (23) is three of their steps from h1 (7).
    pieces = [(0, ELEPHANT, 3), (0, RABBIT, 56), (1, RABBIT, 23), (1, ELEPHANT, 60)]
    _, g_them, _, _ = probe_targets(*position(pieces))
    assert g_them[0]
    # Our camel beside it on h2 (15) freezes it.
    _, g_them, _, _ = probe_targets(*position(pieces + [(0, CAMEL, 15)]))
    assert not g_them[0]


def test_mobility_counts_steps_pushes_and_pulls():
    # A lone elephant on d4 (27) with one step left has four steps.
    _, _, mob_us, _ = probe_targets(*position([(0, ELEPHANT, 27), (1, ELEPHANT, 63)], steps=1))
    assert mob_us[0] == 4
    # A rabbit can't step backward: a2 (8) has north and east.
    _, _, mob_us, _ = probe_targets(*position([(0, RABBIT, 8), (1, ELEPHANT, 63)], steps=1))
    assert mob_us[0] == 2


def test_auc():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.3, 0.4]), y) == 1.0
    assert auc(np.array([0.4, 0.3, 0.2, 0.1]), y) == 0.0
    assert auc(np.zeros(4), y) == 0.5


def test_legal_mask_matches_the_mobility_count():
    from clew import legal_mask

    pos = position([(0, ELEPHANT, 27), (0, RABBIT, 8), (1, ELEPHANT, 63)])
    _, _, mob_us, _ = probe_targets(*pos)
    assert legal_mask(*pos).sum() == mob_us[0]


def test_explorer_moves_are_in_absolute_squares():
    from clew import NUM_ACTIONS, legal_mask
    from clew.explorer import action_arrows, gallery_arrays

    def moves(board, side):
        boards, meta, turn = gallery_arrays([{"board": board, "side": side}])
        legal = np.nonzero(legal_mask(boards, meta, turn)[0])[0]
        assert legal.max() < NUM_ACTIONS
        return {action_arrows(int(a), side, board)[0] for a in legal}

    # Gold elephant d4 (row 4 of the AEI string), silver elephant h8.
    cells = [" "] * 64
    cells[4 * 8 + 3] = "E"
    cells[0 * 8 + 7] = "e"
    board = "[" + "".join(cells) + "]"
    assert moves(board, "g") == {"Ed4n", "Ed4s", "Ed4e", "Ed4w"}
    # Silver to move: its elephant on h8 can go south or west.
    assert moves(board, "s") == {"eh8s", "eh8w"}
