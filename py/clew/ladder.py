"""A run's strength against its training compute.

    python -m clew.ladder RUN_DIR [--games 100] [--visits 64] [--every 1]

Plays each saved net (in ``nets/``, log-spaced in compute) against the one
before it, starting from the blind ``uniform`` net, and chains the results
into Elo above uniform. Writes ``ladder.jsonl`` in the run directory, one
line per net: compute, the match's score and Elo, and the cumulative Elo.
Matches already in the file are reused.
"""

import argparse
import glob
import json
import os
import re

import torch

from .match import load, play, summarize


def nets_by_flops(run_dir):
    out = []
    for f in glob.glob(os.path.join(run_dir, "nets", "net-*.pt")):
        m = re.search(r"net-(\d+)-([0-9.e+]+)\.pt$", f)
        if m:
            out.append((float(m.group(2)), int(m.group(1)), f))
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--visits", type=int, default=64)
    ap.add_argument("--every", type=int, default=1, help="use every n-th saved net")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(args.run_dir, "ladder.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                done[(e["a"], e["b"], e["games"], e["visits"])] = e
    nets = nets_by_flops(args.run_dir)[:: args.every]
    prev, total = "uniform", 0.0
    with open(path, "a") as out:
        for flops, gen, f in nets:
            key = (f, prev, args.games, args.visits)
            if key in done:
                e = done[key]
            else:
                res = play([load(f, device), load(prev, device)], args.games, (args.visits, args.visits), device)
                s, (d, lo, hi) = summarize(res)
                e = {"a": f, "b": prev, "games": args.games, "visits": args.visits, "flops": flops,
                     "generation": gen, "score": s, "elo": d, "lo": lo, "hi": hi,
                     "turns": sum(r[4] for r in res) / len(res)}
                out.write(json.dumps(e) + "\n")
                out.flush()
            total += e["elo"]
            print(f"gen {gen:5d} {flops:.3e} FLOP: {e['score']:.3f} vs previous ({e['elo']:+.0f} "
                  f"[{e['lo']:+.0f}, {e['hi']:+.0f}]), {total:+.0f} above uniform, {e['turns']:.0f} turns",
                  flush=True)
            prev = f


if __name__ == "__main__":
    main()
