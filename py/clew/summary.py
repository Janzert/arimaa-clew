"""Every run under a directory, in brief.

    python -m clew.summary RUNS_DIR

For each run: its compute, generations, games, recent game length and
losses, the pass diagnostic, its ladder's Elo above the blind net, and any
equal-compute comparisons it has.
"""

import glob
import json
import os
import sys


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    root = argv[0]
    for ledger in sorted(glob.glob(os.path.join(root, "*", "ledger.jsonl"))):
        run = os.path.dirname(ledger)
        rows = read_jsonl(ledger)
        if not rows:
            continue
        last = rows[-1]
        recent = rows[-5:]
        turns = sum(r["mean_turns"] for r in recent) / len(recent)
        loss = last.get("loss", {})
        passes = [r["pass_after_one"] for r in recent if "pass_after_one" in r]
        try:
            with open(os.path.join(run, "config.json")) as f:
                cfg = json.load(f)
        except OSError:
            cfg = {}
        sp = cfg.get("selfplay", {})
        what = []
        if sp.get("gumbel"):
            what.append("gumbel")
        if sp.get("single"):
            what.append("single steps")
        net = cfg.get("net", {})
        what.append(f"b{net.get('blocks', '?')}c{net.get('channels', '?')}")
        print(f"{os.path.basename(run)} ({', '.join(what)}): {last['flops']:.2e} FLOP, {last['generation']} "
              f"generations, {last['games']} games, {last['samples']} samples")
        print(f"  recent games {turns:.0f} turns; policy loss {loss.get('policy', 0):.3f}, value "
              f"{loss.get('value', 0):.3f}" + (f"; pass after one step {sum(passes) / len(passes):.2f}" if passes else ""))
        ladder = read_jsonl(os.path.join(run, "ladder.jsonl"))
        if ladder:
            total = sum(e["elo"] for e in ladder)
            print(f"  ladder: {len(ladder)} nets, {total:+.0f} Elo above the blind net at {ladder[-1]['flops']:.2e} FLOP")
        for e in read_jsonl(os.path.join(run, "compare.jsonl")):
            other = os.path.basename(os.path.dirname(os.path.dirname(e["b"])))
            print(f"  vs {other} at {e['flops_a']:.2e}/{e['flops_b']:.2e} FLOP: {e['score']:.3f} "
                  f"({e['elo']:+.0f} [{e['lo']:+.0f}, {e['hi']:+.0f}])")


if __name__ == "__main__":
    main()
