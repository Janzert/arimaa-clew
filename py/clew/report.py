"""A run's ledger in brief.

    python -m clew.report RUN_DIR [--every 5]

One line per generation (every n-th): compute, samples, games and their
length and how they ended (goal, elimination, immobilization, turn cap,
resignation), throughput, and the main losses.
"""

import argparse
import json
import os


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args(argv)
    with open(os.path.join(args.run_dir, "ledger.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    print("gen      FLOP  samples  games turns  gl/el/im/cap/res  evals/s  policy  value   stv  future  pass1")
    for i, e in enumerate(rows):
        if i % args.every and i != len(rows) - 1:
            continue
        loss = e.get("loss", {})
        # A resigned game counts only under resigned, not under its reason.
        res = "/".join(str(x) for x in e.get("results", []) + [e.get("resigned", 0)])
        print(f"{e['generation']:4d} {e['flops']:9.3e} {e['samples']:8d} {e['games_this_gen']:6d} "
              f"{e['mean_turns']:5.0f}  {res:>16}  {e['evals_per_s']:7.0f}  {loss.get('policy', 0):6.3f} "
              f"{loss.get('value', 0):6.3f} {loss.get('stv', 0):5.3f} {loss.get('future', 0):7.3f}  "
              f"{e.get('pass_after_one', float('nan')):5.2f}")


if __name__ == "__main__":
    main()
