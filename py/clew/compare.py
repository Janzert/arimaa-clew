"""Two runs at equal training compute.

    python -m clew.compare RUN_A RUN_B [--games 100] [--visits 64]

For each of A's saved nets, finds B's net nearest in compute (within a
factor of 1.5) and plays them, so the score says which recipe is ahead at
that compute. Appends to ``compare.jsonl`` in RUN_A, reusing matches
already played.
"""

import argparse
import json
import math
import os

import torch

from .ladder import nets_by_flops
from .match import load, play, summarize


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--visits", type=int, default=64)
    ap.add_argument("--min-flops", type=float, default=0)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    a_nets, b_nets = nets_by_flops(args.run_a), nets_by_flops(args.run_b)
    path = os.path.join(args.run_a, "compare.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                done[(e["a"], e["b"], e["games"], e["visits"])] = e
    print(f"A {args.run_a}\nB {args.run_b}")
    with open(path, "a") as out:
        for fa, _, a in a_nets:
            if fa < args.min_flops or not b_nets:
                continue
            fb, _, b = min(b_nets, key=lambda n: abs(math.log(n[0] / fa)))
            if abs(math.log(fb / fa)) > math.log(1.5):
                continue
            key = (a, b, args.games, args.visits)
            if key in done:
                e = done[key]
            else:
                res = play([load(a, device), load(b, device)], args.games, (args.visits, args.visits), device)
                s, (d, lo, hi) = summarize(res)
                e = {"a": a, "b": b, "flops_a": fa, "flops_b": fb, "games": args.games, "visits": args.visits,
                     "score": s, "elo": d, "lo": lo, "hi": hi}
                out.write(json.dumps(e) + "\n")
                out.flush()
            print(f"{fa:.2e} vs {fb:.2e} FLOP: A scores {e['score']:.3f}, {e['elo']:+.0f} "
                  f"[{e['lo']:+.0f}, {e['hi']:+.0f}]", flush=True)


if __name__ == "__main__":
    main()
