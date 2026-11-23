"""Linear probes: where in a net's trunk the rules-derived concepts are.

Strict zero never gives the net frozen pieces, trap guards, captures or
goal threats. A linear probe, fitted on one layer's activations and
scored on held-out positions, shows whether that layer represents the
concept in a linearly readable form, and how the answer changes through
the trunk and over training.

Concepts (all from the side to move's view, movement phase only):

- per square, read from the 64 channels at that square with one shared
  linear map: ``frozen_us`` and ``frozen_them`` (on that side's pieces),
  ``guards_us`` and ``guards_them`` (on the four traps: the number of
  that side's pieces beside it, a regression), ``capturable`` (their
  pieces one of our actions captures, within our steps left) and
  ``at_risk`` (ours one of their actions would capture at the start of
  their turn);
- per position, read from the layer's mean and max over the board:
  ``goal_us`` (we can reach our goal within our steps left),
  ``goal_them`` (they could at the start of their turn, on the board as
  it stands), ``mob_us`` and ``mob_them`` (how many steps, pushes and
  pulls each side has; regressions).

Layers: the stem, each block's output (the residual
stream), and the trunk's output after its batch norm. Two baselines:
``input``, the input planes themselves (what a probe reads without any
computation), and with ``--untrained`` a net of the same shape at random
weights.

With ``--strategic``, the concepts are instead those of
``clew.concept_labels``: hostages (``hostage_them``, its strict tier,
``hostage_us``, ``holder_us``, ``defender_them``), frames (``framed``,
``pinned``, ``framer``), camel and elephant blockades (``blockade_us``,
``blockade_them``, ``blockader``) and mobility (``moves_now``,
``escape``, ``reach``, counts; ``confined``, to 8 squares or fewer),
tied pieces, and per position whether our strongest free piece is the
elephant, whether it is stronger than theirs, and whether there is a
hostage, frame or blockade. ``--labelled FILE`` adds the
positions of a label.py file (turn starts without history), a fifth of
its games held out.

Scores are AUC for yes-or-no concepts and R^2 for counts, on the
positions held out from fitting (the last fifth of each shard).

    python -m clew.probe NET.pt [NET.pt ...] --shards DIR [--untrained] [--strategic] [--labelled FILE]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import NUM_PLANES, concept_labels, encode_states, probe_targets
from .match import load
from .model import Net, NetConfig

# Where nets run and probes are fitted (``--device``).
DEVICE = "cpu"

# Feature planes (after the 56 input planes) and the squares each concept
# is scored on.
SQUARE_CONCEPTS = {
    "frozen_us": (0, "us", False),
    "frozen_them": (1, "them", False),
    "guards_us": (2, "traps", True),
    "guards_them": (3, "traps", True),
    "capturable": (4, "them", False),
    "at_risk": (5, "us", False),
}
SCALAR_CONCEPTS = {"goal_us": False, "goal_them": False, "mob_us": True, "mob_them": True}
TRAPS = np.array([18, 21, 42, 45])

# Whether each concept of the set being probed is a count (R^2) rather
# than yes or no (AUC); `targets` and `strategic_targets` fill them.
SQUARE_REG = {c: v[2] for c, v in SQUARE_CONCEPTS.items()}
SCALAR_REG = dict(SCALAR_CONCEPTS)


def load_positions(shard_dir, test_share=0.2):
    """Movement-phase records of every shard in `shard_dir`, and whether
    each is held out (the last `test_share` of its shard)."""
    parts, test = [], []
    for f in sorted(glob.glob(os.path.join(shard_dir, "*.npz"))):
        with np.load(f) as z:
            keep = z["meta"][:, 1] == 255
            part = {k: z[k][keep] for k in ("boards", "meta", "turn")}
        n = len(part["turn"])
        parts.append(part)
        test.append(np.arange(n) >= int(n * (1 - test_share)))
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return data, np.concatenate(test)


def load_labelled(path, test_share=0.2):
    """Positions of a label.py file (turn starts without history, as the
    engine takes a position it is given), and whether each is held out
    (a `test_share` of the games, by a hash of the game id)."""
    import zlib

    from .explorer import gallery_arrays

    lines = [l for l in open(path) if "[" in l]
    gallery = [{"board": l[l.index("[") : l.rindex("]") + 1], "side": l.split()[2]} for l in lines]
    boards, meta, turn = gallery_arrays(gallery)
    test = np.array([zlib.crc32(l.split()[0].encode()) % 100 < 100 * test_share for l in lines])
    return {"boards": boards, "meta": meta, "turn": turn}, test


def targets(data):
    n = len(data["turn"])
    x = encode_states(data["boards"], data["meta"], data["turn"], np.zeros(n, bool), False, True)
    x = x.reshape(n, -1, 64)
    inputs = x[:, :NUM_PLANES]
    feats = x[:, NUM_PLANES:]
    us = inputs[:, 0:6].sum(axis=1) > 0
    them = inputs[:, 6:12].sum(axis=1) > 0
    traps = np.zeros((n, 64), bool)
    traps[:, TRAPS] = True
    masks = {"us": us, "them": them, "traps": traps}
    goal_us, goal_them, mob_us, mob_them = probe_targets(data["boards"], data["meta"], data["turn"])
    scalars = {"goal_us": goal_us, "goal_them": goal_them, "mob_us": mob_us, "mob_them": mob_them}
    squares = {}
    for name, (plane, mask, _) in SQUARE_CONCEPTS.items():
        pos, sq = np.nonzero(masks[mask])
        y = feats[pos, plane, sq]
        if name.startswith("guards"):
            y = y * 4
        squares[name] = (pos, sq, y)
    return inputs, squares, {k: v.astype(np.float32) for k, v in scalars.items()}


def strategic_targets(data, threads=8):
    """Inputs and targets for the strategic concepts of
    `clew.concept_labels`: hostages, frames, blockades, the mobility of
    camels and elephants, tied pieces and the strongest free piece. Fills
    SQUARE_REG and SCALAR_REG."""
    n = len(data["turn"])
    x = encode_states(data["boards"], data["meta"], data["turn"], np.zeros(n, bool), False, False)
    inputs = x.reshape(n, -1, 64).astype(np.uint8)  # all planes are 0 or 1
    us_k = inputs[:, 0:6] > 0
    them_k = inputs[:, 6:12] > 0
    us, them = us_k.any(1), them_k.any(1)
    pieces = us | them
    traps = np.zeros((n, 64), bool)
    traps[:, TRAPS] = True
    near_trap = np.zeros((n, 64), bool)
    for t in TRAPS:
        for d in (-8, 8, -1, 1):
            near_trap[:, t + d] = True
    em_us = us_k[:, 4:6].any(1)
    em_them = them_k[:, 4:6].any(1)
    lab = concept_labels(data["boards"], data["meta"], data["turn"], True, threads)
    defs = {
        "hostage_them": (lab["hostage"] >= 2, them_k[:, 1:].any(1), False),
        "hostage_them_strict": (lab["hostage"] >= 3, them_k[:, 1:].any(1), False),
        "hostage_us": (lab["hostage"] >= 2, us_k[:, 1:].any(1), False),
        "holder_us": (lab["holder"] >= 2, us, False),
        "defender_them": (lab["defender"] >= 2, them, False),
        "framed": (lab["framed"] > 0, pieces & traps, False),
        "pinned": (lab["pinned"] > 0, pieces & near_trap, False),
        "framer": (lab["framer"] > 0, pieces, False),
        "blockade_us": (lab["blockade"] > 0, em_us, False),
        "blockade_them": (lab["blockade"] > 0, em_them, False),
        "blockader": (lab["blockader"] > 0, pieces, False),
        "tied_us": (lab["tied"] > 0, us, False),
        "tied_them": (lab["tied"] > 0, them, False),
        "moves_now": (lab["moves_now"], em_us | em_them, True),
        "confined": (lab["confinement"] <= 8, em_us | em_them, False),
        "escape": (lab["escape"], em_us | em_them, True),
        "reach": (lab["reach"], em_us | em_them, True),
    }
    squares = {}
    SQUARE_REG.clear()
    for name, (y, mask, reg) in defs.items():
        pos, sq = np.nonzero(mask)
        squares[name] = (pos, sq, y[pos, sq].astype(np.float32))
        SQUARE_REG[name] = reg
    sf = lab["strongest_free"]
    scalars = {
        "free_us_elephant": (sf[:, 0] == 5).astype(np.float32),
        "free_ahead": (sf[:, 0] > sf[:, 1]).astype(np.float32),
        "any_hostage_them": ((lab["hostage"] >= 2) & them_k[:, 1:].any(1)).any(1).astype(np.float32),
        "any_frame": (lab["framed"] > 0).any(1).astype(np.float32),
        "any_blockade": ((lab["blockade"] > 0) & (em_us | em_them)).any(1).astype(np.float32),
    }
    SCALAR_REG.clear()
    SCALAR_REG.update({c: False for c in scalars})
    return inputs, squares, scalars


def sample(pos, y, binary, test, cap, rng):
    """Indices into a concept's samples: up to `cap` training ones and
    `cap // 4` held-out ones. A yes-or-no concept keeps every yes (or
    half, if yes is common) and fills the rest with no's (AUC doesn't
    depend on the mix)."""
    held = test[pos]
    out = []
    for split, n in ((~held, cap), (held, cap // 4)):
        idx = np.nonzero(split)[0]
        if binary:
            yes = idx[y[idx] > 0]
            no = idx[y[idx] <= 0]
            k = min(len(yes), max(n // 2, n - len(no)))
            idx = np.concatenate([
                rng.choice(yes, k, replace=False),
                rng.choice(no, min(n - k, len(no)), replace=False),
            ])
        else:
            idx = rng.choice(idx, min(n, len(idx)), replace=False)
        out.append(np.sort(idx))
    return out


def layer_outputs(net, x):
    """{layer name: (B, C, 64)} for the stem, each block and the trunk."""
    out = {}
    h = net.stem(x)
    out["stem"] = h
    for i, b in enumerate(net.blocks):
        h = b(h)
        out[f"block{i + 1}"] = h
    out["trunk"] = F.relu(net.trunk_bn(h))
    return {k: v.flatten(2) for k, v in out.items()}


def pooled(h):
    return torch.cat([h.mean(2), h.amax(2)], 1)


def collect(net, inputs, squares, picks, batch=1024):
    """Activations at each concept's sampled squares, and pooled over the
    board for every position, for each layer (float16)."""
    n = len(inputs)
    feats = {}
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(n, s + batch)
            xb = torch.as_tensor(inputs[s:e], device=DEVICE).float().view(-1, NUM_PLANES, 8, 8)
            layers = {"input": xb.flatten(2)} if net is None else layer_outputs(net, xb)
            for name, h in layers.items():
                f = feats.setdefault(name, {"pooled": [], "sq": {}})
                f["pooled"].append(pooled(h).half().cpu().numpy())
                hn = h.cpu().numpy()
                for c, (pos, sq, _) in squares.items():
                    idx = picks[c]
                    sel = idx[(pos[idx] >= s) & (pos[idx] < e)]
                    f["sq"].setdefault(c, []).append(hn[pos[sel] - s, :, sq[sel]].astype(np.float16))
    for f in feats.values():
        f["pooled"] = np.concatenate(f["pooled"])
        f["sq"] = {c: np.concatenate(v) for c, v in f["sq"].items()}
    return feats


def fit(xtr, ytr, xte, yte, regression, l2=1e-4, iters=200, weights=False):
    """A linear probe by full-batch L-BFGS on standardized inputs; its score
    on the held-out samples (R^2 or AUC). With `weights`, also the probe
    on the raw inputs, (w, b): a logit, or the count itself, is x @ w + b."""
    xtr = torch.as_tensor(xtr, dtype=torch.float32, device=DEVICE)
    xte = torch.as_tensor(xte, dtype=torch.float32, device=DEVICE)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-4
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    ytr = torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)
    if regression:
        ym, ys = ytr.mean(), ytr.std() + 1e-6
        ytr = (ytr - ym) / ys
    lin = torch.nn.Linear(xtr.shape[1], 1).to(DEVICE)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    if not regression:
        p = ytr.mean().clamp(1e-4, 1 - 1e-4)
        torch.nn.init.zeros_(lin.weight)
        lin.bias.data.fill_(float(torch.log(p / (1 - p))))

    def closure():
        opt.zero_grad()
        z = lin(xtr).squeeze(1)
        loss = F.mse_loss(z, ytr) if regression else F.binary_cross_entropy_with_logits(z, ytr)
        loss = loss + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        z = lin(xte).squeeze(1).cpu().numpy()
    if regression:
        z = z * float(ys) + float(ym)
        score = float(1 - ((z - yte) ** 2).mean() / max(yte.var(), 1e-9))
    else:
        score = auc(z, yte)
    if not weights:
        return score
    with torch.no_grad():
        w = lin.weight[0] / sd
        b = lin.bias[0] - (w * mu).sum()
        if regression:
            w, b = w * ys, b * ys + ym
    return score, w.cpu().numpy(), float(b)


def auc(score, y):
    y = y.astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="mergesort")
    ranks[order] = np.arange(1, len(score) + 1)
    # Ties share their mean rank.
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def probe_net(net, inputs, squares, scalars, picks, splits, scalar_split):
    feats = collect(net, inputs, squares, picks)
    out = {}
    for layer, f in feats.items():
        row = {}
        for c, (pos, sq, y) in squares.items():
            tr, te = splits[c]
            xs = f["sq"][c]
            row[c] = fit(xs[tr], y[picks[c]][tr], xs[te], y[picks[c]][te], SQUARE_REG[c])
        tr, te = scalar_split
        for c, y in scalars.items():
            row[c] = fit(f["pooled"][tr], y[tr], f["pooled"][te], y[te], SCALAR_REG[c])
        out[layer] = row
        print(f"  {layer:7s} " + " ".join(f"{c}={v:.3f}" for c, v in row.items()), file=sys.stderr, flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--shards", required=True, help="directory of self-play shards to take positions from")
    ap.add_argument("--labelled", help="also take the positions of this label.py file")
    ap.add_argument("--strategic", action="store_true", help="probe the strategic concepts (concept_labels)")
    ap.add_argument("--untrained", action="store_true", help="also probe a net at random weights")
    ap.add_argument("--cap", type=int, default=60000, help="training samples per concept")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="write the scores here as JSON")
    args = ap.parse_args(argv)
    global DEVICE
    DEVICE = args.device
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    data, test = load_positions(args.shards)
    if args.labelled:
        extra, extra_test = load_labelled(args.labelled)
        data = {k: np.concatenate([data[k], extra[k]]) for k in data}
        test = np.concatenate([test, extra_test])
    inputs, squares, scalars = strategic_targets(data, args.threads) if args.strategic else targets(data)
    print(f"{len(inputs)} positions, {test.sum()} held out", file=sys.stderr)
    picks, splits = {}, {}
    for c, (pos, _, y) in squares.items():
        tr, te = sample(pos, y, not SQUARE_REG[c], test, args.cap, rng)
        idx = np.concatenate([tr, te])
        order = np.argsort(idx)
        picks[c] = idx[order]
        # Positions of the training and held-out samples within picks[c].
        is_te = np.isin(picks[c], te)
        splits[c] = (np.nonzero(~is_te)[0], np.nonzero(is_te)[0])
    scalar_split = (np.nonzero(~test)[0], np.nonzero(test)[0])
    rates = {c: float(y.mean()) for c, (_, _, y) in squares.items()}
    rates.update({c: float(y.mean()) for c, y in scalars.items()})
    print("mean target: " + " ".join(f"{c}={v:.4f}" for c, v in rates.items()), file=sys.stderr)
    yes = {c: int((y[picks[c]] > 0).sum()) for c, (_, _, y) in squares.items() if not SQUARE_REG[c]}
    yes.update({c: int(y.sum()) for c, y in scalars.items() if not SCALAR_REG[c]})
    print("yes samples: " + " ".join(f"{c}={v}" for c, v in yes.items()), file=sys.stderr)

    results = {"positions": len(inputs), "held_out": int(test.sum()), "mean_target": rates, "yes": yes, "nets": {}}
    nets = ["input"] + list(args.nets)
    if args.untrained:
        nets.append("untrained")
    for path in nets:
        print(path, file=sys.stderr, flush=True)
        if path == "input":
            net = None
        elif path == "untrained":
            torch.manual_seed(args.seed)
            net = Net(NetConfig()).to(DEVICE).eval()
        else:
            net = load(path, DEVICE)
        results["nets"][os.path.basename(path)] = probe_net(
            net, inputs, squares, scalars, picks, splits, scalar_split
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    print(json.dumps(results["nets"], indent=1))


if __name__ == "__main__":
    main()
