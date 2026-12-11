"""Train a net from random on another run's self-play records (E6 at scale).

    python -m clew.distill OUT_DIR --shards RUN/shards [--config CONFIG.json]
        [--hold-out 2] [--passes 4] [--seed S]

The training window is the newest shards of ``--shards`` up to the size
the source run's window had (``window_size`` of its samples so far, from
its ``ledger.jsonl`` or by counting), leaving out the newest ``--hold-out``
shards, which no net here trains on. Training is the run's own: the
config's net, optimizer, learning rate, batch, q/z mix, surprise weighting,
mirroring, loss weights and EMA (merged onto ``clew.run``'s defaults, as a
run's config is), for ``--passes`` passes over the window.

Every ``--eval-every`` steps and at the end, the raw net and the EMA are
measured on the held-out shards and on the newest training shards (the same
number of shards, so the same era of play): policy, value and total loss,
and the gap between the two (a net memorizing its window shows a wide value
gap, as E6's first transformer did). Lines go to ``OUT_DIR/eval.jsonl``.

OUT_DIR gets ``config.json``, ``eval.jsonl``, ``state.pt`` (model,
optimizer, EMA and counters, to resume an interrupted run of this tool or
to start a run from with ``clew.run --init``) and ``net-final.pt`` (the EMA,
or the raw net without one, in a run's net format, so ``clew.compare``,
``clew.export`` and the engine take it). Its FLOPs are this training's
alone, as ``distill_flops``; ``clew.run --init-flops`` adds the source
run's.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from . import NUM_PLANES
from .data import Window, make_batch, shard_files, source_samples, window_size
from .model import Net, NetConfig, count_flops
from .run import DEFAULTS, log, merge
from .train import LossWeights, ema_decay, ema_update, losses, make_optimizer, train_step


def split(files, hold_out):
    """(training files, held-out files): the newest ``hold_out`` shards
    are held out; the Window then takes the newest of the rest up to the
    window size."""
    if hold_out < 0 or hold_out >= len(files):
        raise SystemExit(f"--hold-out {hold_out} leaves no shards to train on ({len(files)} in all)")
    return files[:len(files) - hold_out], files[len(files) - hold_out:]


def eval_batches(files, n, batch, cfg, device, seed=5):
    """Fixed batches drawn uniformly (no surprise weighting, no mirroring)
    from ``files``, so every evaluation sees the same samples."""
    w = Window(None, files)
    w.load(10**12, surprise=False)
    rng = np.random.default_rng(seed)
    tc = cfg["train"]
    return [make_batch(w, batch, rng, device, tc["q_mix"], mirror_aug=False) for _ in range(max(1, n // batch))]


@torch.no_grad()
def evaluate(net, batches, weights):
    net.eval()
    acc = {}
    for b in batches:
        total, terms = losses(net(b["x"], aux=True), b, weights)
        for k, v in (("total", total), ("policy", terms["policy"]), ("value", terms["value"])):
            acc[k] = acc.get(k, 0.0) + float(v) / len(batches)
    return acc


def report(nets, seen, held, weights):
    out = {}
    for name, net in nets.items():
        s, h = evaluate(net, seen, weights), evaluate(net, held, weights)
        out[name] = {"seen": s, "held": h, "value_gap": h["value"] - s["value"],
                     "policy_gap": h["policy"] - s["policy"]}
    return out


def fmt(rep):
    return "; ".join(
        f"{name}: held value {r['held']['value']:.4f} policy {r['held']['policy']:.4f} total {r['held']['total']:.3f}, "
        f"gap value {r['value_gap']:+.4f} policy {r['policy_gap']:+.4f}"
        for name, r in rep.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--shards", required=True, help="the source run's shards directory")
    ap.add_argument("--config", help="net and training settings, merged onto clew.run's defaults")
    ap.add_argument("--hold-out", type=int, default=2, help="newest shards left out of training")
    ap.add_argument("--passes", type=float, default=4.0, help="passes over the window (steps x batch / window)")
    ap.add_argument("--samples", type=int, default=0,
                    help="the source run's samples so far, for its window size (default: its ledger, or counted)")
    ap.add_argument("--eval-every", type=int, default=10_000, help="training steps between evaluations")
    ap.add_argument("--eval-samples", type=int, default=16_384, help="samples in each evaluation set")
    ap.add_argument("--seed", type=int, help="overrides the config's seed")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    cfg_path = os.path.join(args.out_dir, "config.json")
    state_path = os.path.join(args.out_dir, "state.pt")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        over = {}
        if args.config:
            with open(args.config) as f:
                over = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        cfg = merge(DEFAULTS, over)
        if args.seed is not None:
            cfg["seed"] = args.seed
    if cfg["selfplay"].get("single") or cfg["selfplay"].get("features"):
        raise SystemExit("clew.distill trains the default inputs only (no single steps, no feature planes)")
    cfg["net"]["in_planes"] = NUM_PLANES

    files = shard_files(args.shards)
    if not files:
        raise SystemExit(f"no shards in {args.shards}")
    total = args.samples or source_samples(args.shards, files)
    train_files, held_files = split(files, args.hold_out)
    window = Window(None, train_files)
    size = window.load(total, cfg["train"].get("surprise", True))
    in_window = [f for f in train_files if f in window.spans]
    seen_files = in_window[-max(1, len(held_files)):]
    tc, weights = cfg["train"], LossWeights(**cfg["loss"])
    steps = max(1, int(args.passes * size / tc["batch"]))
    cfg["distill"] = {
        "shards": os.path.abspath(args.shards),
        "source_samples": total,
        "window_size": window_size(total),
        "window": size,
        "first_shard": os.path.basename(in_window[0]),
        "last_shard": os.path.basename(in_window[-1]),
        "held_out": [os.path.basename(f) for f in held_files],
        "passes": args.passes,
        "steps": steps,
    }
    if not os.path.exists(cfg_path):
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
    log(f"window {size} samples in {len(in_window)} shards ({cfg['distill']['first_shard']} to "
        f"{cfg['distill']['last_shard']}), source samples {total}; held out {cfg['distill']['held_out']}; "
        f"{steps} steps of {tc['batch']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = Net(NetConfig(**cfg["net"])).to(device)
    opt = make_optimizer(model, tc["lr"], tc.get("optimizer", "sgd"))
    decay, warmup = tc.get("ema", 0.0), tc.get("ema_warmup", 0)
    ema = copy.deepcopy(model).requires_grad_(False) if decay else None
    train_flops = count_flops(model, aux=True)
    st = {"step": 0, "train_samples": 0, "distill_flops": 0.0}
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        if ema is not None and saved.get("ema"):
            ema.load_state_dict(saved["ema"])
        st = saved["st"]
        # Resumed draws differ from an uninterrupted run's; that's fine.
        rng = np.random.default_rng([cfg["seed"], st["step"]])
        log(f"resumed at step {st['step']}")
    log(f"net {cfg['net']}: {count_flops(model, aux=False) / 1e6:.1f} MFLOP per evaluation, "
        f"{train_flops / 1e6:.1f} per training forward")

    seen = eval_batches(seen_files, args.eval_samples, 1024, cfg, device)
    held = eval_batches(held_files, args.eval_samples, 1024, cfg, device)

    def save(final):
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "st": st, "cfg": cfg}
        if ema is not None:
            state["ema"] = ema.state_dict()
        torch.save(state, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        if final:
            play = ema if ema is not None else model
            path = os.path.join(args.out_dir, "net-final.pt")
            torch.save({"model": play.state_dict(), "cfg": cfg, "flops": st["distill_flops"],
                        "distill_flops": st["distill_flops"], "st": dict(st)}, path + ".tmp")
            os.replace(path + ".tmp", path)

    out = open(os.path.join(args.out_dir, "eval.jsonl"), "a")

    def measure():
        nets = {"raw": model}
        if ema is not None:
            nets["ema"] = ema
        rep = report(nets, seen, held, weights)
        out.write(json.dumps({"step": st["step"], "time": time.time(), "flops": st["distill_flops"], **rep}) + "\n")
        out.flush()
        log(f"step {st['step']}: {fmt(rep)}")
        return rep

    t0, terms_avg, n_avg = time.time(), {}, 0
    while st["step"] < steps:
        batch = make_batch(window, tc["batch"], rng, device, tc["q_mix"], False, tc.get("mirror", True))
        _, terms = train_step(model, opt, batch, weights)
        if ema is not None:
            ema_update(ema, model, ema_decay(decay, st["step"], warmup))
        st["step"] += 1
        st["train_samples"] += tc["batch"]
        st["distill_flops"] += 3.0 * tc["batch"] * train_flops
        for k, v in terms.items():
            terms_avg[k] = terms_avg.get(k, 0.0) + v
        n_avg += 1
        if st["step"] % args.eval_every == 0 or st["step"] == steps:
            rate = n_avg * tc["batch"] / max(time.time() - t0, 1e-9)
            log(f"step {st['step']}/{steps}, {rate:.0f} samples/s, {st['distill_flops']:.3e} FLOP; train "
                + " ".join(f"{k}={v / n_avg:.3f}" for k, v in terms_avg.items()))
            measure()
            save(st["step"] == steps)
            t0, terms_avg, n_avg = time.time(), {}, 0
    if not os.path.exists(os.path.join(args.out_dir, "net-final.pt")):
        measure()
        save(True)


if __name__ == "__main__":
    main()
