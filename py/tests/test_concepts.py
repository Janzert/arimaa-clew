from clew import concept_labels

from tests.test_probe import position

R, C, D, H, M, E = range(6)
US, THEM = 0, 1


def labels(pieces, steps=4):
    out = concept_labels(*position(pieces, steps))
    return {k: v[0] for k, v in out.items()}


# Squares, side to move's frame (a1 = 0).
a1, b1, c1, a2, b2, c2, d2 = 0, 1, 2, 8, 9, 10, 11
a3, b3, c3, d3 = 16, 17, 18, 19
b4, c4, d4 = 25, 26, 27
h8 = 63

# Their camel on b3 frozen by our elephant on b4 beside the c3 trap, which
# their elephant on d3 guards.
HOSTAGE = [(US, E, b4), (THEM, M, b3), (THEM, E, d3), (US, R, h8 - 7), (THEM, R, h8)]


def test_camel_hostage_with_holder_and_defender():
    l = labels(HOSTAGE)
    assert l["hostage"][b3] >= 2
    assert l["holder"][b4] >= 2
    assert l["defender"][d3] >= 2
    assert l["tied"][b4] and l["tied"][d3]


def test_a_piece_that_can_move_is_no_hostage():
    # A friend beside it unfreezes it, and it can step away.
    l = labels(HOSTAGE + [(THEM, R, a3)])
    assert l["hostage"][b3] == 0


def test_frame_pinned_and_framers():
    # Their cat on c3 with their elephant on c2 behind it; our dog, horse
    # and elephant on the other three sides.
    l = labels([(THEM, C, c3), (THEM, E, c2), (US, D, b3), (US, H, d3), (US, E, c4), (THEM, R, h8), (US, R, h8 - 7)])
    assert l["framed"][c3] == 1
    assert l["pinned"][c2] == 1
    assert all(l["framer"][s] == 1 for s in (b3, d3, c4))


def test_full_blockade_in_the_corner():
    # Our elephant on a1; their camel on a2 and dog on b1 can't be pushed
    # (no empty square beside either).
    l = labels([(US, E, a1), (THEM, M, a2), (THEM, H, a3), (THEM, H, b2), (THEM, D, b1), (THEM, C, c1), (US, R, h8 - 7)])
    assert l["blockade"][a1] == 2
    assert l["moves_now"][a1] == 0
    assert l["confinement"][a1] == 1
    assert l["blockader"][a2] == 1 and l["blockader"][b1] == 1
    assert l["strongest_free"][0] == R


def test_free_elephant_in_the_centre():
    l = labels([(US, E, d4), (THEM, E, h8)])
    assert l["blockade"][d4] == 0
    assert l["moves_now"][d4] == 4
    assert l["confinement"][d4] == 16
    assert l["escape"][d4] == 0
    assert l["strongest_free"][0] == E
