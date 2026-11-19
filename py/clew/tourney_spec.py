"""A howdah-tourney test spec for a Clew net against another AEI engine.

    python -m clew.tourney_spec NET.pt --launcher PATH --opponent PROGRAM \\
        [--opponent-option depth=4 ...] [--visits 1024 | --visits 0 (by time)] [--pairs 50] [--tc 30s/2m/100/0/150t]

Prints the TOML, following docs/EVALUATION.md: visits count the whole turn,
and setups are searched a placement at a time (``whole_setup`` 0,
``--setup-visits`` 64) and sampled at ``setup_temp`` 0.5, so games differ. ``--launcher`` is a script that runs ``python -m clew.aei``
with the right interpreter (howdah-tourney copies an engine's program, so
the interpreter itself can't be the program). Clew is engine 0, as the
engine under test.
"""

import argparse
import os


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--opponent-name")
    ap.add_argument("--opponent-arg", action="append", default=[])
    ap.add_argument("--opponent-option", action="append", default=[], help="NAME=VALUE")
    ap.add_argument("--visits", type=int, default=1024, help="playouts a turn; 0 searches by time")
    ap.add_argument("--setup-visits", type=int, default=64)
    ap.add_argument("--setup-temp", default="0.5")
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--tc", default="30s/2m/100/0/150t")
    ap.add_argument("--name")
    args = ap.parse_args(argv)
    net = os.path.abspath(args.net)
    clew_name = f"Clew {os.path.basename(net)} " + (f"v{args.visits}" if args.visits > 0 else "by time")
    opp_name = args.opponent_name or os.path.basename(args.opponent)
    lines = [
        f"name = {quote(args.name or f'{clew_name} vs {opp_name}')}",
        f"time_control = {quote(args.tc)}",
        f"max_pairs = {args.pairs}",
        f"concurrency = {args.concurrency}",
        "",
        "[[engines]]",
        f"name = {quote(clew_name)}",
        f"program = {quote(os.path.abspath(args.launcher))}",
        f"args = [{', '.join(quote(a) for a in ['--net', net, '--visits', str(args.visits), '--setup-visits', str(args.setup_visits)])}]",
        f"options = {{ setup_temp = {args.setup_temp}, whole_setup = 0 }}",
        "",
        "[[engines]]",
        f"name = {quote(opp_name)}",
        f"program = {quote(os.path.abspath(args.opponent))}",
        f"working_dir = {quote(os.path.dirname(os.path.abspath(args.opponent)))}",
    ]
    if args.opponent_arg:
        lines.append(f"args = [{', '.join(quote(a) for a in args.opponent_arg)}]")
    if args.opponent_option:
        lines += ["", "[engines.options]"]
        for opt in args.opponent_option:
            k, _, v = opt.partition("=")
            lines.append(f"{k} = {quote(v)}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
