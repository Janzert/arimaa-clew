"""Checks the standalone engine (``clew-engine``) against the Python one.

    python -m clew.check_engine NET.pt NET.onnx [--engine PATH] [--turns 20]
        [--visits 100] [--backend ort]

Plays a game with Python's engine (PyTorch) at fixed visits, keeping every
batch of positions it sends to the net. Then:

- the batches go through ``clew eval`` and its outputs are compared with
  PyTorch's;
- at each position of the game, the standalone engine searches over AEI
  with the same visits, and its moves are compared with Python's.

Rounding differs between the backends, so a search can tip the other way
where two actions are close; the move agreement is reported, not required.
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

from . import NUM_ACTIONS
from .aei import Aei

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_ENGINE = os.path.join(ROOT, "target", "release", "clew")


class Recorder:
    """Wraps an Aei's evaluate, keeping inputs and outputs."""

    def __init__(self, aei):
        self.inner = aei.evaluate
        self.inputs, self.logits, self.values = [], [], []
        aei.evaluate = self

    def __call__(self, x):
        out = self.inner(x)
        self.inputs.append(x.copy())
        self.logits.append(out[0].copy())
        self.values.append(out[1].copy())
        return out


def python_game(net, turns, visits):
    """Moves of a game by Python's engine, with the recorder."""
    a = Aei(net, "cpu", visits, visits)
    rec = Recorder(a)
    a.engine.new_game()
    moves = []
    for _ in range(turns):
        move, _, _ = a.engine.search_turn(a.evaluate, visits, 0.0, visits, a.batch)
        moves.append(move)
        a.engine.make_move(move)
    return moves, rec


def compare_eval(engine, onnx, backend, rec):
    x = np.concatenate(rec.inputs)
    p = np.concatenate(rec.logits)
    v = np.concatenate(rec.values)
    n = len(x)
    out = subprocess.run(
        [engine, "eval", str(n), "--net", onnx, "--backend", backend],
        input=x.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    y = np.frombuffer(out, dtype="<f4")
    rp, rv = y[: n * NUM_ACTIONS].reshape(n, NUM_ACTIONS), y[n * NUM_ACTIONS :]
    return n, float(np.abs(rp - p).max()), float(np.abs(rv - v).max())


def rust_moves(engine, onnx, backend, moves, visits):
    """The standalone engine's move at each position of the game."""
    proc = subprocess.Popen(
        [engine, "--net", onnx, "--backend", backend, "--visits", str(visits), "--setup-visits", str(visits)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def until(prefix):
        while True:
            line = proc.stdout.readline()
            if not line:
                raise SystemExit("the engine quit")
            if line.startswith("log Error"):
                raise SystemExit(line.strip())
            if line.startswith(prefix):
                return line.strip()

    send("aei")
    until("aeiok")
    send("setoption name batch value 32")
    send("newgame")
    out = []
    for m in moves:
        send("go")
        out.append(until("bestmove")[len("bestmove ") :])
        send(f"makemove {m}")
    send("quit")
    proc.wait()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("onnx")
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--backend", default="ort")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--visits", type=int, default=100)
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    moves, rec = python_game(args.net, args.turns, args.visits)
    n, dp, dv = compare_eval(args.engine, args.onnx, args.backend, rec)
    print(f"{n} positions: logits max diff {dp:.2e}, value max diff {dv:.2e}")
    theirs = rust_moves(args.engine, args.onnx, args.backend, moves, args.visits)
    same = sum(a == b for a, b in zip(moves, theirs))
    print(f"moves: {same}/{len(moves)} the same")
    for i, (a, b) in enumerate(zip(moves, theirs)):
        if a != b:
            print(f"  turn {i}: python {a} / standalone {b}")
    if dp > 1e-3 or dv > 1e-4:
        sys.exit("the outputs differ")


if __name__ == "__main__":
    main()
