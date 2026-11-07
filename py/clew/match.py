"""Games between two nets at fixed visits per decision.

    python -m clew.match NET_A NET_B [--games 200] [--visits 100] [--visits-b N]

A NET is a checkpoint from a run's ``nets/`` or ``state.pt``, or ``uniform``
(a blind net: uniform policy, zero value). Prints the score of A against B
with an Elo estimate, and writes the games' records with ``--records``.
"""

import argparse
import math
import time

import torch

from . import NUM_ACTIONS, Arena
from . import devflops
from .model import Net, NetConfig, count_flops, input_mode


class Uniform:
    def __call__(self, x):
        n = x.shape[0]
        return torch.zeros(n, NUM_ACTIONS, device=x.device), torch.zeros(n, device=x.device)

    def eval(self):
        return self


def load(path, device):
    if path == "uniform":
        return Uniform()
    saved = torch.load(path, map_location=device, weights_only=False)
    net = Net(NetConfig(**saved["cfg"]["net"])).to(device)
    net.load_state_dict(saved["model"])
    return net.eval()


def elo(score):
    score = min(max(score, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / score - 1)


def mode(net):
    """(single steps, features) a net was trained with."""
    cfg = getattr(net, "cfg", None)
    return input_mode(cfg.in_planes) if cfg is not None else (False, False)


def is_single(net):
    """Whether a net was trained on single-step actions (experiment E3)."""
    return mode(net)[0]


def play(nets, games, visits, device, parallel=128, seed=1, turn_cap=300, gumbel=False):
    arena = Arena(games, visits[0], visits[1], parallel=parallel, turn_cap=turn_cap, gumbel=gumbel,
                  single0=mode(nets[0])[0], single1=mode(nets[1])[0],
                  features0=mode(nets[0])[1], features1=mode(nets[1])[1], seed=seed)
    results = []
    evals = [0, 0]
    with torch.inference_mode():
        while not arena.done():
            sizes = arena.fill_batches()
            for p in (0, 1):
                if sizes[p] == 0:
                    continue
                evals[p] += sizes[p]
                x = torch.from_numpy(arena.inputs(p)).to(device)
                logits, v = nets[p](x)
                arena.submit(p, logits.float().cpu().numpy(), torch.tanh(v).float().cpu().numpy())
            results.extend(arena.take_results())
    flops = sum(count_flops(n, aux=False) * e for n, e in zip(nets, evals) if isinstance(n, Net))
    devflops.log("match", flops, games=games, visits=list(visits))
    return sorted(results)


def summarize(results):
    """Score of player 0, with a normal-approximation interval on pairs."""
    pts = [1.0 if w == 0 else 0.0 if w == 1 else 0.5 for _, _, w, _, _, _ in results]
    n = len(pts)
    s = sum(pts) / n
    # Pairs (games 2k and 2k+1 share nothing but color order, so treat the
    # pair as the unit for variance).
    pairs = [(pts[i] + pts[i + 1]) / 2 for i in range(0, n - 1, 2)]
    m = len(pairs)
    var = sum((p - s) ** 2 for p in pairs) / max(1, m - 1) / max(1, m)
    half = 1.96 * math.sqrt(var)
    return s, (elo(s), elo(max(s - half, 0)), elo(min(s + half, 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--visits", type=int, default=100)
    ap.add_argument("--visits-b", type=int)
    ap.add_argument("--parallel", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--records")
    ap.add_argument("--gumbel", action="store_true", help="search both sides with Gumbel")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    nets = [load(args.a, device), load(args.b, device)]
    t = time.time()
    results = play(nets, args.games, (args.visits, args.visits_b or args.visits), device, args.parallel,
                   args.seed, gumbel=args.gumbel)
    s, (e, lo, hi) = summarize(results)
    reasons = {}
    for _, _, _, r, _, _ in results:
        reasons[r] = reasons.get(r, 0) + 1
    turns = sum(r[4] for r in results) / len(results)
    gold_wins = sum(1 for _, g, w, _, _, _ in results if w is not None and w == g) / len(results)
    print(f"A {args.a} vs B {args.b}: {len(results)} games in {time.time() - t:.0f}s")
    print(f"score A {s:.3f}, Elo {e:+.0f} [{lo:+.0f}, {hi:+.0f}]; gold won {gold_wins:.2f}; "
          f"mean turns {turns:.0f}; {reasons}")
    if args.records:
        with open(args.records, "w") as f:
            for idx, gold, w, reason, turns, rec in results:
                f.write(f"# game {idx}: gold {'AB'[gold]}, winner {'AB'[w] if w is not None else '-'}, {reason}\n{rec}\n")


if __name__ == "__main__":
    main()
