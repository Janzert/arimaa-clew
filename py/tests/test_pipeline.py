"""The data pipeline agrees with itself: stored records turn back into the
planes self-play encoded, mirroring moves inputs and targets together, and
the batch's targets are the records'."""

import numpy as np
import pytest
import torch

import clew
from clew.data import (
    FIELDS,
    Window,
    compact,
    make_batch,
    pack_boards,
    save_shard,
    take_rows,
    unpack_board,
    unpack_planes,
)
from clew.model import Net, NetConfig, count_flops


def records(n_games=6, seed=3):
    sp = clew.SelfPlay(games=4, full_visits=16, fast_visits=4, turn_cap=60, seed=seed)
    parts = []
    while sp.stats()["games"] < n_games:
        x = sp.fill_batch()
        sp.submit(np.zeros((len(x), clew.NUM_ACTIONS), np.float32), np.zeros(len(x), np.float32))
        r = sp.take_records()
        if len(r["z"]):
            parts.append(r)
    from clew.data import _concat

    return _concat(parts)


def test_records_round_trip_through_the_encoder():
    r = records()
    n = len(r["z"])
    assert n > 20
    x = clew.encode_states(r["boards"], r["meta"], r["turn"], np.zeros(n, bool))
    assert x.shape == (n, clew.NUM_PLANES, 8, 8)
    # Pieces on the board planes match the stored bitboards.
    pieces = x[:, :12].reshape(n, 12, 64).sum(axis=2)
    counts = np.array([[bin(int(w)).count("1") for w in row] for row in r["boards"][:, 0]])
    assert (pieces == counts).all()


def test_mirroring_moves_inputs_and_policy_together(tmp_path):
    r = records()
    save_shard(str(tmp_path / "000000.npz"), r)
    w = Window(str(tmp_path))
    w.load(len(r["z"]))
    rng = np.random.default_rng(0)
    b = make_batch(w, 64, rng, "cpu")
    # Each sample's policy mass is on actions whose piece square holds a
    # piece of ours in the (possibly mirrored) input, for steps and pulls.
    x = b["x"].numpy()
    pol = b["policy"].numpy()
    ours = x[:, :6].sum(axis=1).reshape(len(x), 64) > 0
    setup = x[:, 52, 0, 0] > 0
    checked = 0
    for i in range(len(x)):
        if setup[i]:
            continue
        for a in np.nonzero(pol[i])[0]:
            plane, sq = divmod(int(a), 64)
            if plane < 4 or 16 <= plane < 28:
                assert ours[i, sq], (i, clew.describe_action(int(a)))
                checked += 1
    assert checked > 10
    assert np.allclose(pol.sum(axis=1), 1.0, atol=1e-4)


def test_future_board_classes():
    words = np.zeros((2, 12), np.uint64)
    words[0, 5] = np.uint64(1)  # our elephant on a1
    words[1, 6] = np.uint64(1) << np.uint64(63)  # their rabbit on h8
    c = unpack_board(words, np.array([False, True]))
    assert c[0, 0] == 6 and c[0].sum() == 6
    # Mirrored: h8 becomes a8 (square 56).
    assert c[1, 56] == 7 and c[1].sum() == 7


def test_heads_and_flops():
    net = Net(NetConfig(blocks=2, channels=16)).eval()
    out = net(torch.zeros(3, clew.NUM_PLANES, 8, 8), aux=True)
    assert out["policy"].shape == (3, clew.NUM_ACTIONS)
    assert out["future"].shape == (3, 13, 8, 8)
    assert count_flops(net, aux=True) > count_flops(net, aux=False) > 0
    assert set(FIELDS) >= {"boards", "policy_idx", "weight"}


def test_single_step_records_encode_with_their_pending_squares(tmp_path):
    sp = clew.SelfPlay(games=4, full_visits=16, fast_visits=4, turn_cap=60, seed=5, single=True)
    parts = []
    while sp.stats()["games"] < 6:
        x = sp.fill_batch()
        assert x.shape[1] == clew.NUM_PLANES_SINGLE
        sp.submit(np.zeros((len(x), clew.NUM_ACTIONS), np.float32), np.zeros(len(x), np.float32))
        r = sp.take_records()
        if len(r["z"]):
            parts.append(r)
    from clew.data import _concat

    r = _concat(parts)
    n = len(r["z"])
    x = clew.encode_states(r["boards"], r["meta"], r["turn"], np.zeros(n, bool), True)
    assert x.shape == (n, clew.NUM_PLANES_SINGLE, 8, 8)
    # Records mid-pull (a push's finish is usually forced, so seldom
    # recorded): the pull plane marks the square.
    checked = 0
    for col, plane in ((5, 56), (6, 57)):
        pending = r["meta"][:, col] != 255
        for i in np.nonzero(pending)[0][:20]:
            sq = int(r["meta"][i, col])
            assert x[i, plane].reshape(64)[sq] == 1.0
            assert x[i, plane].sum() == 1.0
            checked += 1
    assert checked > 0, "no record mid-push or mid-pull"
    # Single-step nets take the extra planes.
    net = Net(NetConfig(blocks=1, channels=8, in_planes=clew.NUM_PLANES_SINGLE)).eval()
    p, v = net(torch.from_numpy(x[:4]))
    assert p.shape == (4, clew.NUM_ACTIONS)


def test_feature_planes_through_the_pipeline():
    sp = clew.SelfPlay(games=2, full_visits=8, fast_visits=4, turn_cap=40, seed=8, features=True)
    x = sp.fill_batch()
    assert x.shape[1] == clew.NUM_PLANES + clew.FEATURE_PLANES
    from clew.model import input_mode

    assert input_mode(clew.NUM_PLANES + clew.FEATURE_PLANES) == (False, True)
    assert input_mode(clew.NUM_PLANES_SINGLE) == (True, False)


def test_nested_bottleneck_net():
    net = Net(NetConfig(blocks=3, channels=96, block="nbt", gpool_every=1)).eval()
    p, v = net(torch.zeros(2, clew.NUM_PLANES, 8, 8))
    assert p.shape == (2, clew.NUM_ACTIONS)
    default = count_flops(Net(NetConfig()), aux=False)
    nbt = count_flops(net, aux=False)
    assert 0.5 < nbt / default < 2.0, (nbt, default)


def test_transformer_net():
    import copy

    cfg = NetConfig(blocks=2, channels=32, block="tf", heads=4, ffn_mult=2)
    net = Net(cfg).eval()
    p, v = net(torch.zeros(2, clew.NUM_PLANES, 8, 8))
    assert p.shape == (2, clew.NUM_ACTIONS) and v.shape == (2,)
    out = net(torch.zeros(2, clew.NUM_PLANES, 8, 8), aux=True)
    assert out["future"].shape == (2, 13, 8, 8)
    # Each linear layer is counted once per square, and attention's two
    # products are counted too.
    d, t = 32, 64
    layer = t * (d * 3 * d + d * d + 2 * d * 2 * d) + 2 * t * t * d
    heads_only = count_flops(net, aux=False) // 2 - t * clew.NUM_PLANES * d - 2 * layer
    assert 0 < heads_only < count_flops(Net(NetConfig()), aux=False) // 2
    # Smolgen's shared layer is one set of weights, kept that way by a copy
    # (the EMA) and a state-dict round trip.
    sg = Net(NetConfig(blocks=3, channels=32, block="tf", smolgen=16)).eval()
    shared = sg.blocks.smolgen_shared
    assert all(layer.attn.smolgen.shared[0] is shared for layer in sg.blocks.layers)
    assert sum(1 for k in sg.state_dict() if "smolgen_shared" in k) == 2
    ema = copy.deepcopy(sg)
    assert ema.blocks.layers[2].attn.smolgen.shared[0] is ema.blocks.smolgen_shared
    assert ema.blocks.smolgen_shared is not shared
    again = Net(sg.cfg)
    again.load_state_dict(sg.state_dict())
    x = torch.rand(2, clew.NUM_PLANES, 8, 8)
    with torch.no_grad():
        assert torch.allclose(again.eval()(x)[0], sg(x)[0])
    # A convolutional stem in front: the encoder embeds its channels.
    hy = Net(NetConfig(blocks=2, channels=32, block="tf", stem_blocks=1)).eval()
    assert hy.blocks.embed.in_features == 32
    assert hy(x)[0].shape == (2, clew.NUM_ACTIONS)
    plain = count_flops(Net(NetConfig(blocks=2, channels=32, block="tf")), aux=False)
    stem = 2 * 64 * (9 * clew.NUM_PLANES * 32 + 2 * 9 * 32 * 32 + 32 * 32 - clew.NUM_PLANES * 32)
    assert count_flops(hy, aux=False) - plain == stem
    z = Net(NetConfig(blocks=2, channels=32, block="tf", zero_value_init=True)).eval()
    with torch.no_grad():
        assert torch.all(z(x)[1] == 0)


def _fake_boards(rng, *shape):
    """Bitboards of random boards, each square empty or one piece."""
    classes = rng.integers(0, 13, (*shape, 64))
    bits = classes[..., None, :] == np.arange(1, 13)[:, None]
    return (bits.astype(np.uint64) << np.arange(64, dtype=np.uint64)).sum(axis=-1, dtype=np.uint64)


def _fake_shard(rng, n, width):
    # Policy rows as self-play writes them: the padding (-1, 0) last.
    pad = np.arange(width) >= rng.integers(0, width + 1, n)[:, None]
    r = {
        "boards": _fake_boards(rng, n, 4),
        "meta": rng.integers(0, 255, (n, 8), dtype=np.uint8),
        "turn": rng.integers(0, 300, n).astype(np.uint32),
        "policy_idx": np.where(pad, -1, rng.integers(0, clew.NUM_ACTIONS, (n, width))).astype(np.int16),
        "policy_p": np.where(pad, 0, rng.random((n, width), dtype=np.float32)),
        "root_q": rng.random(n, dtype=np.float32),
        "z": rng.random(n, dtype=np.float32),
        "stv": rng.random((n, 3), dtype=np.float32),
        "turns_left": rng.random(n, dtype=np.float32),
        "future": _fake_boards(rng, n),
        "final": _fake_boards(rng, n),
        "losses": rng.integers(0, 2, (n, 12), dtype=np.uint8),
        "opp_action": rng.integers(-1, clew.NUM_ACTIONS, n).astype(np.int32),
        "weight": rng.random(n, dtype=np.float32) + 0.1,
    }
    return r


def test_window_keeps_the_newest_shards_across_loads(tmp_path, monkeypatch):
    from clew import data
    from clew.data import _concat

    rng = np.random.default_rng(5)
    w = Window(str(tmp_path))
    shards, total = [], 0
    # The window's size moves up and down so shards drop off the front,
    # and older ones come back in.
    for g, want in enumerate([40, 70, 90, 60, 200, 120, 30, 500]):
        r = _fake_shard(rng, int(rng.integers(10, 40)), int(rng.integers(3, 9)))
        save_shard(str(tmp_path / f"{g:06d}.npz"), r)
        shards.append(r)
        total += len(r["z"])
        monkeypatch.setattr(data, "window_size", lambda t, want=want: min(t, want))
        size = w.load(total)
        newest, n = [], 0
        for s in reversed(shards):
            newest.insert(0, s)
            n += len(s["z"])
            if n >= min(total, want):
                break
        expect = _concat(newest)
        assert size == n
        got = take_rows(w.data, np.arange(n))
        for k in FIELDS:
            want_k = expect[k]
            if k in ("policy_idx", "policy_p"):
                width = got[k].shape[1]
                assert (want_k[:, width:] == (-1 if k == "policy_idx" else 0)).all()
                want_k = want_k[:, :width]
            assert got[k].dtype == want_k.dtype and np.array_equal(got[k], want_k), (g, k)
        assert np.allclose(w.probs, expect["weight"] / expect["weight"].sum())


def test_packed_boards_unpack_to_the_same_bitboards():
    boards = _fake_boards(np.random.default_rng(3), 50, 4)
    planes = pack_boards(boards)
    assert planes.nbytes * 3 == boards.nbytes
    assert np.array_equal(unpack_planes(planes), boards)
    boards[7, 2, :2] = 1  # two pieces on one square can't be packed
    with pytest.raises(ValueError):
        pack_boards(boards)


def test_batches_sample_the_window_as_rng_choice_would(tmp_path):
    """make_batch's cached CDF draws the same rows as rng.choice(p=probs)."""
    r = records()
    save_shard(str(tmp_path / "000000.npz"), r)
    w = Window(str(tmp_path))
    w.load(len(r["z"]))
    assert w.cdf is not None and w.probs.std() > 0
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    for _ in range(5):
        want = rng_a.choice(w.size, size=64, p=w.probs)
        got = w.cdf.searchsorted(rng_b.random(64), side="right")
        assert np.array_equal(got, want)
    plain = Window.__new__(Window)
    plain.data, plain.size, plain.probs, plain.cdf = w.data, w.size, w.probs, None
    a = make_batch(w, 64, np.random.default_rng(9), "cpu")
    b = make_batch(plain, 64, np.random.default_rng(9), "cpu")
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_play_outputs_give_the_turns_left_head_in_turns():
    from clew.model import TURNS_LEFT_SCALE, play_outputs

    torch.manual_seed(2)
    net = Net(NetConfig(blocks=2, channels=16, head_channels=8, value_hidden=16)).eval()
    x = (torch.rand(5, net.cfg.in_planes, 8, 8) < 0.1).float()
    with torch.inference_mode():
        p, v, t = play_outputs(net, x)
        out = net(x, aux=True)
    assert torch.allclose(p, out["policy"], atol=1e-6)
    assert torch.allclose(v, torch.tanh(out["value"]), atol=1e-6)
    assert torch.allclose(t, out["turns_left"].clamp(min=0) * TURNS_LEFT_SCALE, atol=1e-5)


def test_dense_saves_follow_their_own_schedule():
    from clew.run import due_saves

    tc = {"checkpoint_factor": 1.4, "dense_from": 100.0, "dense_factor": 1.05}
    st = {"next_checkpoint": 0.0}
    saved = {}
    total = 1.0
    while total < 1000:
        for sub in due_saves(st, total, tc, stop=False):
            saved.setdefault(sub, []).append(total)
        total *= 1.01
    assert saved[""][0] == 1.0 and all(b / a >= 1.4 for a, b in zip(saved[""], saved[""][1:]))
    dense = saved["dense"]
    assert dense[0] >= 100 and dense[0] < 101.01
    assert all(1.05 <= b / a < 1.07 for a, b in zip(dense, dense[1:]))
    # The last generation is always saved to nets/, and old configs get the defaults.
    assert "" in due_saves(st, total, tc, stop=True)
    assert due_saves({"next_checkpoint": 1e30}, 2e16, {"checkpoint_factor": 1.4}, stop=False) == ["dense"]


def test_ema_moves_weights_and_batch_norm_stats_toward_the_model():
    import copy

    from clew.train import ema_update

    torch.manual_seed(0)
    model = Net(NetConfig(blocks=1, channels=8, in_planes=clew.NUM_PLANES))
    ema = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    model.train()
    model(torch.randn(4, clew.NUM_PLANES, 8, 8))  # moves running stats and the batch count
    before = [t.clone() for t in ema.state_dict().values()]
    ema_update(ema, model, 0.75)
    for (k, e), b, m in zip(ema.state_dict().items(), before, model.state_dict().values()):
        if e.dtype.is_floating_point:
            assert torch.allclose(e, 0.75 * b + 0.25 * m, atol=1e-6), k
        else:
            assert torch.equal(e, m), k


def test_ema_decay_warms_up_to_its_limit():
    from clew.train import ema_decay

    assert ema_decay(0.9998, 0, 10) == 0.1
    assert abs(ema_decay(0.9998, 1000, 10) - 1001 / 1010) < 1e-12
    assert ema_decay(0.9998, 10**6, 10) == 0.9998
    assert ema_decay(0.9998, 0, 0) == 0.9998


def play_out(sp, n_games):
    parts = []
    while sp.stats()["games"] < n_games:
        x = sp.fill_batch()
        sp.submit(np.zeros((len(x), clew.NUM_ACTIONS), np.float32), np.zeros(len(x), np.float32))
        r = sp.take_records()
        if len(r["z"]):
            parts.append(r)
    from clew.data import _concat

    return _concat(parts)


def test_resignation_ends_games_and_check_games_count_it(tmp_path):
    # A threshold of 1 makes every turn look lost: with resign_turns=1 each
    # side resigns at its first movement turn.
    sp = clew.SelfPlay(games=4, full_visits=8, fast_visits=4, turn_cap=60, seed=4,
                       resign_threshold=1.0, resign_turns=1, resign_check=0.0)
    r = play_out(sp, 6)
    st = sp.stats()
    assert st["resigned"] == st["games"] and sum(st["results"]) == 0
    assert (r["meta"][:, 4] == 255).all() and (r["z"] != 0).all()
    save_shard(str(tmp_path / "000000.npz"), r)
    w = Window(str(tmp_path))
    w.load(len(r["z"]))
    b = make_batch(w, 32, np.random.default_rng(0), "cpu")
    assert (b["reason"] == -100).all()
    # Played out instead, every game counts as a would-be resignation.
    sp = clew.SelfPlay(games=4, full_visits=8, fast_visits=4, turn_cap=60, seed=4,
                       resign_threshold=1.0, resign_turns=1, resign_check=1.0)
    play_out(sp, 6)
    st = sp.stats()
    assert st["resigned"] == 0 and st["check_resigns"] == st["games"] >= 6
    assert 0 <= st["check_wrong"] <= st["check_resigns"]
    # The same games by how they ended: every check game, and the wrong
    # ones (the would-be resigner won, or the cap) among them.
    assert st["check_results"] == st["results"]
    assert sum(st["check_wrong_results"]) == st["check_wrong"]
    assert all(0 <= w <= c for w, c in zip(st["check_wrong_results"], st["check_results"]))


def test_whole_turn_self_play_records_every_decision_of_a_full_turn():
    sp = clew.SelfPlay(games=4, full_visits=16, fast_visits=4, turn_cap=40, seed=6, whole_turn=True,
                       full_fraction=0.5)
    r = play_out(sp, 6)
    assert len(r["z"]) > 20
    # Records one step or more into a turn come from the turn's search.
    assert (r["meta"][:, 0] < 4).any()
    assert np.isfinite(r["policy_p"]).all()


def test_resigned_records_leave_out_their_truncated_targets():
    from clew.train import LossWeights, losses

    torch.manual_seed(0)
    net = Net(NetConfig(blocks=1, channels=16))
    r = records()
    n = len(r["z"])
    w = Window.__new__(Window)
    w.data, w.size, w.probs = compact(r), n, None
    b = make_batch(w, 64, np.random.default_rng(1), "cpu")
    with torch.no_grad():
        out = net(b["x"], aux=True)
    _, base = losses(out, b, LossWeights())
    # Marking every sample resigned leaves turns-left and the final board
    # out entirely; with garbage targets the loss doesn't change.
    b2 = dict(b, resigned=torch.ones(64, dtype=torch.bool), turns_left=b["turns_left"] * 0 + 1e4,
              final=b["final"].flip(0))
    _, t2 = losses(out, b2, LossWeights())
    assert float(t2["turns_left"]) == 0.0 and float(t2["final"]) == 0.0
    # Far from the resignation the future board still counts; near it, not.
    assert torch.isclose(t2["future"], base["future"])
    b3 = dict(b2, turns_left=b["turns_left"] * 0 + 3)
    _, t3 = losses(out, b3, LossWeights())
    assert float(t3["future"]) == 0.0 and float(t3["losses"]) == 0.0
    assert torch.isclose(t3["policy"], base["policy"])
