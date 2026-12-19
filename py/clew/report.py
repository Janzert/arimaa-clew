"""A run's ledger in brief, or clew.distill's evaluations.

    python -m clew.report RUN_DIR [--every 5]
    python -m clew.report DISTILL_DIR [--every 5]
    python -m clew.report DISTILL_DIR DISTILL_DIR... [--net ema|raw]

For a run (``ledger.jsonl``): one line per generation (every n-th):
compute, samples, games and their length and how they ended (goal,
elimination, immobilization, turn cap, resignation), throughput, and the
main losses.

For a ``clew.distill`` directory (``eval.jsonl``): one line per evaluation,
the raw net's and the EMA's held-out value and policy loss and their gaps
(held out minus seen: a net memorizing its window has a wide value gap).

For several ``clew.distill`` directories (other paths among them, such as
the arms' log files a glob catches, are skipped with a warning): each one's evaluation at the
latest step they all have, side by side (the EMA by default). The b6c64
directories are the control: each other arm is shown minus the controls'
mean, and with two or more controls their spread (largest minus smallest)
is the noise an arm has to beat.
"""

import argparse
import json
import os
import sys


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gen_stats(e):
    """A ledger entry's games, mean turns, results by reason and resigned
    games, counting the workers' shards (``remote``) with the run's own.
    The run's own games are counted from its results: ``games_this_gen`` is
    at least 1, even in a generation of worker shards alone."""
    results = list(e.get("results", []))
    resigned = e.get("resigned", 0)
    games = sum(results) + resigned if results else e["games_this_gen"]
    turns = e["mean_turns"] * games
    r = e.get("remote")
    if r:
        results = [a + b for a, b in zip(results, r["results"])]
        resigned += r["resigned"]
        games += r["games"]
        turns += r["turns"]
    return games, turns / max(games, 1), results, resigned


# clew.run's collapse warning: pass is the top policy target one step into a
# turn in more than this share of positions for this many generations running.
PASS_LIMIT, PASS_RUN = 0.7, 3


def pass_collapses(rows):
    """Spans of at least ``PASS_RUN`` generations in a row whose
    ``pass_after_one`` is over ``PASS_LIMIT``, as (first, last, lowest share)."""
    out, span = [], []
    for e in rows + [{}]:
        if e.get("pass_after_one", 0.0) > PASS_LIMIT:
            span.append(e)
            continue
        if len(span) >= PASS_RUN:
            out.append((span[0]["generation"], span[-1]["generation"], min(x["pass_after_one"] for x in span)))
        span = []
    return out


def ledger_report(run_dir, every):
    """One line a generation (every ``every``th, and the last): games,
    turns and results include the workers' (``clew.run --remote``); evals/s
    is the run's own self-play; wk% is the share of samples from workers.
    Below them, a warning for every span of generations, shown or not, where
    self-play looks to be collapsing into passing (as clew.run warns)."""
    rows = read_jsonl(os.path.join(run_dir, "ledger.jsonl"))
    print("gen      FLOP  samples  games turns  gl/el/im/cap/res  evals/s  wk%  policy  value   stv  future")
    for i, e in enumerate(rows):
        if i % every and i != len(rows) - 1:
            continue
        loss = e.get("loss", {})
        games, turns, results, resigned = gen_stats(e)
        # A resigned game counts only under resigned, not under its reason.
        res = "/".join(str(x) for x in results + [resigned])
        # The generation's records: its rise in the running total (unknown
        # for a ledger's first entry, which may follow --init's).
        n = e["samples"] - rows[i - 1]["samples"] if i else 0
        wk = (e.get("remote") or {}).get("samples", 0) / n if n > 0 else 0.0
        print(f"{e['generation']:4d} {e['flops']:9.3e} {e['samples']:8d} {games:6d} "
              f"{turns:5.0f}  {res:>16}  {e['evals_per_s']:7.0f} {wk:4.0%}  {loss.get('policy', 0):6.3f} "
              f"{loss.get('value', 0):6.3f} {loss.get('stv', 0):5.3f} {loss.get('future', 0):7.3f}")
    for first, last, low in pass_collapses(rows):
        print(f"WARNING: generations {first}-{last}: pass is the top target one step into a turn in "
              f"{low:.0%}+ of positions: self-play may be collapsing (see docs/DESIGN.md)")


def distill_info(d):
    """(config, evaluation rows) of a clew.distill directory."""
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    path = os.path.join(d, "eval.jsonl")
    return cfg, (read_jsonl(path) if os.path.exists(path) else [])


def net_name(cfg):
    n = cfg["net"]
    name = f"b{n['blocks']}c{n['channels']}"
    return name if n.get("block", "res") == "res" else f"{name}-{n['block']}"


def distill_report(d, every):
    cfg, rows = distill_info(d)
    steps = cfg.get("distill", {}).get("steps", 0)
    print(f"{os.path.basename(os.path.normpath(d))}: {net_name(cfg)}, seed {cfg.get('seed')}, {steps} steps")
    if not rows:
        print("no evaluations yet")
        return
    print("  step   done      FLOP | raw: value  policy  gap v    gap p | ema: value  policy  gap v    gap p")
    for i, e in enumerate(rows):
        if i % every and i != len(rows) - 1:
            continue
        line = f"{e['step']:6d} {e['step'] / max(steps, 1):6.1%} {e['flops']:9.3e}"
        for name in ("raw", "ema"):
            r = e.get(name)
            line += " |     " + (f"{r['held']['value']:.4f}  {r['held']['policy']:.4f}  {r['value_gap']:+.4f}  "
                                 f"{r['policy_gap']:+.4f}" if r else " " * 34)
        print(line)


def is_control(cfg):
    n = cfg["net"]
    return n["blocks"] == 6 and n["channels"] == 64 and n.get("block", "res") == "res"


def compare_report(dirs, which):
    arms = []
    for d in dirs:
        cfg, rows = distill_info(d)
        arms.append((os.path.basename(os.path.normpath(d)), cfg, {e["step"]: e for e in rows}))
    common = set.intersection(*(set(a[2]) for a in arms))
    if not common:
        print("no step that every directory has evaluated yet; latest steps: "
              + ", ".join(f"{name} {max(ev) if ev else 0}" for name, _, ev in arms))
        return
    step = max(common)
    print(f"{which} nets at step {step} (the latest all have evaluated)")

    def get(arm):
        e = arm[2][step]
        return e.get(which) or e["raw"]

    print(f"{'arm':16s} {'net':8s} seed   done  held value  policy   gap v    gap p")
    for name, cfg, ev in arms:
        r = get((name, cfg, ev))
        steps = cfg.get("distill", {}).get("steps", 0)
        print(f"{name:16s} {net_name(cfg):8s} {cfg.get('seed', ''):>4} {step / max(steps, 1):6.1%}"
              f"      {r['held']['value']:.4f}  {r['held']['policy']:.4f}  {r['value_gap']:+.4f}  {r['policy_gap']:+.4f}")
    controls = [get(a) for a in arms if is_control(a[1])]
    if not controls:
        print("no b6c64 control among them")
        return
    mean = {k: sum(c["held"][k] for c in controls) / len(controls) for k in ("value", "policy")}
    gap = sum(c["value_gap"] for c in controls) / len(controls)
    spread = None
    if len(controls) > 1:
        spread = {k: max(c["held"][k] for c in controls) - min(c["held"][k] for c in controls)
                  for k in ("value", "policy")}
        print(f"control ({len(controls)} seeds): value {mean['value']:.4f}, policy {mean['policy']:.4f}; "
              f"spread value {spread['value']:.4f}, policy {spread['policy']:.4f}")
    else:
        print(f"control (1 seed, no spread yet): value {mean['value']:.4f}, policy {mean['policy']:.4f}")
    others = [a for a in arms if not is_control(a[1])]
    if not others:
        return
    print("minus the control's mean (negative is better):")
    for a in others:
        r = get(a)
        dv, dp = r["held"]["value"] - mean["value"], r["held"]["policy"] - mean["policy"]
        line = f"  {a[0]:16s} value {dv:+.4f}  policy {dp:+.4f}  value gap {r['value_gap'] - gap:+.4f} wider"
        if spread is not None:
            ahead = dv < -spread["value"] and dp < -spread["policy"]
            line += f"; ahead by more than the spread on both: {'yes' if ahead else 'no'}"
        print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", metavar="DIR")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--net", choices=("ema", "raw"), default="ema", help="which net to compare (several dirs)")
    args = ap.parse_args(argv)
    if len(args.dirs) == 1:
        d = args.dirs[0]
        if os.path.exists(os.path.join(d, "ledger.jsonl")):
            ledger_report(d, args.every)
        elif os.path.exists(os.path.join(d, "config.json")) and "distill" in distill_info(d)[0]:
            distill_report(d, args.every)
        else:
            raise SystemExit(f"{d} has neither a run's ledger.jsonl nor a clew.distill config.json")
        return
    # A glob such as e6s-* also catches the arms' log files: skip anything
    # that isn't a clew.distill directory, with a warning.
    dirs = []
    for d in args.dirs:
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json")) and "distill" in distill_info(d)[0]:
            dirs.append(d)
        else:
            print(f"skipped {d}: not a clew.distill directory", file=sys.stderr)
    if not dirs:
        raise SystemExit("no clew.distill directories among them")
    if len(dirs) == 1:
        distill_report(dirs[0], args.every)
    else:
        compare_report(dirs, args.net)


if __name__ == "__main__":
    main()
