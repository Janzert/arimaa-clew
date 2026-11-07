"""Network FLOPs over the whole development, not just a final net's run.

Runs keep their own ``ledger.jsonl``. Everything else that evaluates nets
(matches, ladders, AEI games) appends what it used to the file named by
``CLEW_DEV_LEDGER``, if set, one JSON line each: time, kind, FLOPs.

    python -m clew.devflops RUNS_DIR [EVAL_LEDGER]

sums the last entry of every run's ledger under RUNS_DIR (finished,
stopped or abandoned) and the evaluation ledger.
"""

import glob
import json
import os
import sys
import time


def log(kind, flops, **extra):
    """Appends an evaluation's FLOPs to $CLEW_DEV_LEDGER, if set."""
    path = os.environ.get("CLEW_DEV_LEDGER")
    if not path or flops <= 0:
        return
    with open(path, "a") as f:
        f.write(json.dumps({"time": time.time(), "kind": kind, "flops": float(flops), **extra}) + "\n")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    runs_dir = argv[0]
    ledger = argv[1] if len(argv) > 1 else os.environ.get("CLEW_DEV_LEDGER")
    total = 0.0
    for path in sorted(glob.glob(os.path.join(runs_dir, "**", "ledger.jsonl"), recursive=True)):
        last = None
        with open(path) as f:
            for line in f:
                last = json.loads(line)
        if last:
            total += last["flops"]
            print(f"{last['flops']:10.3e}  {os.path.dirname(path)} ({last['generation']} generations)")
    evals = 0.0
    if ledger and os.path.exists(ledger):
        with open(ledger) as f:
            for line in f:
                evals += json.loads(line)["flops"]
        print(f"{evals:10.3e}  evaluation ({ledger})")
    print(f"{total + evals:10.3e}  in all")


if __name__ == "__main__":
    main()
