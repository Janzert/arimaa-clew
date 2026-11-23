"""Data for the position explorer: what each net says about a gallery of
positions, and what linear probes read from each layer of its trunk.

    python -m clew.explorer OUT.json --gallery GALLERY.jsonl --shards DIR \\
        --net NAME=NET.pt [--net ...] [--device cuda]

GALLERY.jsonl has one position a line: ``{"id", "board", "side"}``, the
board as an AEI string (``[...]``, a8 first) and the side to move as
``g`` or ``s``, plus anything else to carry through to the page (tags, a
note, a search score, the game's result). Positions are taken at the
start of a turn without history, as the engine takes a position it is
given.

For each net and position, OUT.json has:

- the value (gold's win chance) and turns-left estimate;
- the policy over the first action of the turn, legal actions only, as
  the top actions with arrows;
- the future-board head's board 8 turns on and the final-board head's
  board, as each square's likeliest piece and its probability;
- the losses head: pieces of each kind each side is expected to lose in
  the next 8 turns;
- for each layer and concept of ``clew.probe``, the probe's reading of
  every square (a probability, or a count for trap guards) and of the
  whole position, from probes fitted on the self-play shards in DIR.

Every square and color is absolute (a1 = 0, gold and silver), whatever
the side to move.
"""

import argparse
import base64
import json
import sys

import numpy as np
import torch

from . import NUM_PLANES, describe_action, encode_states, legal_mask, probe_targets
from . import probe
from .match import load
from .model import TURNS_LEFT_SCALE

KINDS = "rcdhme"
DIRS = {"n": 8, "s": -8, "e": 1, "w": -1}
# The same direction with ranks flipped (silver's frame), and reversed.
FLIP_DIR = {"n": "s", "s": "n", "e": "e", "w": "w"}
OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e"}


def stored(board, side):
    """An AEI board string and side to move -> one stored state (boards
    (4, 12), meta (8,)) in the side to move's frame, without history."""
    words = np.zeros(12, np.uint64)
    for i, ch in enumerate(board.strip("[]")):
        if ch == " ":
            continue
        sq = (7 - i // 8) * 8 + i % 8
        ours = ch.isupper() == (side == "g")
        if side == "s":
            sq ^= 56
        words[(0 if ours else 1) * 6 + KINDS.index(ch.lower())] |= np.uint64(1 << sq)
    boards = np.zeros((4, 12), np.uint64)
    boards[0] = boards[1] = words
    meta = np.array([4, 255, 0, 0 if side == "g" else 1, 0, 255, 255, 0], np.uint8)
    return boards, meta


def gallery_arrays(gallery):
    boards, meta = zip(*(stored(g["board"], g["side"]) for g in gallery))
    return np.stack(boards), np.stack(meta), np.full(len(gallery), 10, np.uint32)


def absolute(sq, side):
    return sq ^ 56 if side == "s" else sq


def square_name(sq):
    return "abcdefgh"[sq % 8] + str(sq // 8 + 1)


def action_arrows(index, side, board):
    """(notation, [(from, to), ...]) of an action, in absolute squares."""
    text = describe_action(index)
    if text == "pass":
        return "pass", []
    parts = text.split()
    sq = lambda s: (int(s[1]) - 1) * 8 + "abcdefgh".index(s[0])  # noqa: E731
    if parts[0] == "step":
        f, d = sq(parts[1][:2]), parts[1][2]
        moves = [(f, f + DIRS[d], d)]
    elif parts[0] == "push":
        v, d, pd = sq(parts[1][:2]), parts[1][2], parts[3]
        # The pusher stands at `pd` from the victim and follows into its square.
        moves = [(v, v + DIRS[d], d), (v + DIRS[pd], v, OPPOSITE[pd])]
    else:
        f, d, vd = sq(parts[1][:2]), parts[1][2], parts[3]
        # The victim stands at `vd` from the puller and follows into its square.
        moves = [(f, f + DIRS[d], d), (f + DIRS[vd], f, OPPOSITE[vd])]
    cells = board.strip("[]")
    arrows, notes = [], []
    for a, b, d in moves:
        fa, fb = absolute(a, side), absolute(b, side)
        piece = cells[(7 - fa // 8) * 8 + fa % 8]
        notes.append(piece + square_name(fa) + (FLIP_DIR[d] if side == "s" else d))
        arrows.append((fa, fb))
    return " ".join(notes), arrows


def to_absolute_planes(planes, side):
    """(..., 64) in the side to move's frame -> absolute squares."""
    return planes[..., np.arange(64) ^ 56] if side == "s" else planes


def piece_letter(cls, side):
    """Board class (0 empty, then 1 + color * 6 + kind, color 0 the side to
    move) -> an AEI letter, or ' '."""
    if cls == 0:
        return " "
    c, k = divmod(cls - 1, 6)
    gold = (c == 0) == (side == "g")
    return KINDS[k].upper() if gold else KINDS[k]


def b64(a):
    return base64.b64encode(np.clip(np.round(a * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def fit_probes(net, inputs, squares, scalars, picks, splits, scalar_split):
    """{layer: {concept: (score, w, b)}} for every layer and concept."""
    feats = probe.collect(net, inputs, squares, picks)
    out = {}
    for layer, f in feats.items():
        row = {}
        for c, (_, _, y) in squares.items():
            tr, te = splits[c]
            xs, yc = f["sq"][c], y[picks[c]]
            row[c] = probe.fit(xs[tr], yc[tr], xs[te], yc[te], probe.SQUARE_CONCEPTS[c][2], weights=True)
        tr, te = scalar_split
        for c, y in scalars.items():
            row[c] = probe.fit(f["pooled"][tr], y[tr], f["pooled"][te], y[te], probe.SCALAR_CONCEPTS[c], weights=True)
        out[layer] = row
        print(f"  {layer:7s} " + " ".join(f"{c}={v[0]:.3f}" for c, v in row.items()), file=sys.stderr, flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--net", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--cap", type=int, default=60000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--top", type=int, default=12, help="policy actions kept a position")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    probe.DEVICE = args.device
    rng = np.random.default_rng(args.seed)

    gallery = [json.loads(line) for line in open(args.gallery) if line.strip()]
    gb, gm, gt = gallery_arrays(gallery)
    n = len(gallery)
    gx = encode_states(gb, gm, gt, np.zeros(n, bool), False, True).reshape(n, -1, 64)
    gin = gx[:, :NUM_PLANES]
    legal = legal_mask(gb, gm, gt)
    goal_us, goal_them, mob_us, mob_them = probe_targets(gb, gm, gt)
    sides = [g["side"] for g in gallery]

    # Probe training data, as clew.probe takes it.
    data, test = probe.load_positions(args.shards)
    inputs, squares, scalars = probe.targets(data)
    picks, splits = {}, {}
    for c, (pos, _, y) in squares.items():
        tr, te = probe.sample(pos, y, not probe.SQUARE_CONCEPTS[c][2], test, args.cap, rng)
        picks[c] = np.sort(np.concatenate([tr, te]))
        is_te = np.isin(picks[c], te)
        splits[c] = (np.nonzero(~is_te)[0], np.nonzero(is_te)[0])
    scalar_split = (np.nonzero(~test)[0], np.nonzero(test)[0])
    print(f"{len(inputs)} probe positions, {n} in the gallery", file=sys.stderr)

    concepts = list(probe.SQUARE_CONCEPTS)
    scalar_concepts = list(probe.SCALAR_CONCEPTS)
    positions = []
    for i, g in enumerate(gallery):
        side = sides[i]
        truth = {}
        for c, (plane, _, regression) in probe.SQUARE_CONCEPTS.items():
            v = to_absolute_planes(gx[i, NUM_PLANES + plane], side)
            truth[c] = [round(float(x) * (4 if regression else 1), 2) for x in v]
        st = {"goal_us": bool(goal_us[i]), "goal_them": bool(goal_them[i]), "mob_us": int(mob_us[i]), "mob_them": int(mob_them[i])}
        positions.append({**g, "truth": truth, "scalar_truth": st, "nets": {}})

    meta = {"nets": [], "concepts": concepts, "scalar_concepts": scalar_concepts, "layers": None, "scores": {}}
    for spec in args.net:
        name, path = spec.split("=", 1)
        print(name, file=sys.stderr, flush=True)
        net = load(path, args.device)
        probes = fit_probes(net, inputs, squares, scalars, picks, splits, scalar_split)
        layers = list(probes)
        meta["layers"] = layers
        meta["nets"].append(name)
        meta["scores"][name] = {l: {c: round(v[0], 4) for c, v in row.items()} for l, row in probes.items()}
        with torch.no_grad():
            x = torch.as_tensor(gin, device=args.device).view(n, NUM_PLANES, 8, 8)
            acts = {k: v.float().cpu().numpy() for k, v in probe.layer_outputs(net, x).items()}
            out = net(x, aux=True)
        logits = out["policy"].float().cpu().numpy()
        # As play takes them (model.play_outputs).
        value = torch.tanh(out["value"].float()).cpu().numpy()
        turns = torch.relu(out["turns_left"].float()).cpu().numpy() * TURNS_LEFT_SCALE
        future = torch.softmax(out["future"].float(), 1).cpu().numpy().reshape(n, -1, 64)
        final = torch.softmax(out["final"].float(), 1).cpu().numpy().reshape(n, -1, 64)
        lossv = out["losses"].float().cpu().numpy()
        for i, pos in enumerate(positions):
            side = sides[i]
            lg = np.where(legal[i], logits[i], -np.inf)
            p = np.exp(lg - lg.max())
            p /= p.sum()
            top = np.argsort(-p)[: args.top]
            policy = []
            for a in top:
                if p[a] < 0.005 and policy:
                    break
                note, arrows = action_arrows(int(a), side, pos["board"])
                policy.append({"move": note, "p": round(float(p[a]), 4), "arrows": arrows})

            def board_of(probs):
                cls = probs.argmax(0)
                conf = probs.max(0)
                letters = [piece_letter(int(c), side) for c in cls]
                pr = [round(float(c), 2) for c in conf]
                return to_absolute_list(letters, side), to_absolute_list(pr, side)

            fb, fp = board_of(future[i])
            lb, lp = board_of(final[i])
            v_gold = float(value[i]) * (1 if side == "g" else -1)
            ours, theirs = lossv[i, :6], lossv[i, 6:]
            gold_l, silver_l = (ours, theirs) if side == "g" else (theirs, ours)
            pr_sq, pr_sc = {}, {}
            for layer in layers:
                h = acts[layer][i]
                pooled_h = np.concatenate([h.mean(1), h.max(1)])
                row, srow = {}, {}
                for c in concepts:
                    _, w, b = probes[layer][c]
                    z = w @ h + b
                    if probe.SQUARE_CONCEPTS[c][2]:
                        row[c] = b64(to_absolute_planes(np.clip(z / 4, 0, 1), side))
                    else:
                        row[c] = b64(to_absolute_planes(1 / (1 + np.exp(-z)), side))
                for c in scalar_concepts:
                    _, w, b = probes[layer][c]
                    z = float(w @ pooled_h + b)
                    srow[c] = round(z if probe.SCALAR_CONCEPTS[c] else 1 / (1 + np.exp(-z)), 3)
                pr_sq[layer], pr_sc[layer] = row, srow
            pos["nets"][name] = {
                "value": round((v_gold + 1) / 2, 4),
                "turns": round(float(turns[i]), 1),
                "policy": policy,
                "future": fb, "future_p": fp,
                "final": lb, "final_p": lp,
                "losses": {"g": [round(float(x), 2) for x in gold_l], "s": [round(float(x), 2) for x in silver_l]},
                "probes": pr_sq,
                "scalars": pr_sc,
            }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "positions": positions}, f, separators=(",", ":"))
    print(f"wrote {args.out}", file=sys.stderr)


def to_absolute_list(values, side):
    return [values[sq ^ 56] for sq in range(64)] if side == "s" else list(values)


if __name__ == "__main__":
    main()
