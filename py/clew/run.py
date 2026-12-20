"""A training run: self-play and training in turns, on one GPU.

    python -m clew.run RUN_DIR [--config CONFIG.json] [--max-hours H]
        [--init NET_OR_STATE.pt --shards OTHER/shards --init-flops F]

``--init`` starts a new run from given weights instead of random ones (E6 at
scale: a net trained by ``clew.distill`` on another run's records): a
``state.pt`` gives the raw weights and its EMA, a saved net its weights for
both. ``--shards`` links another run's shards in as this run's first window,
and the run goes on from that run's sample count and generation numbers, so
its window is the one that run would have had. Its compute starts at
``--init-flops`` (the other run's) plus the init file's ``distill_flops``.
These apply only when RUN_DIR has no ``state.pt`` yet; a resumed run ignores
them.

RUN_DIR keeps ``config.json``, ``shards/`` (self-play records), ``nets/``
(nets saved at log-spaced training compute, and the last one; ``nets/dense/``
has more from ``dense_from`` FLOPs on, every ``dense_factor``, to choose a final
net among), ``state.pt`` (the latest net
and optimizer, and the EMA of the weights if ``ema`` is on, to resume), and ``ledger.jsonl``: after each generation, the
compute so far in nominal network FLOPs (self-play inference plus training,
three times a forward pass per sample) with the losses and game stats.

``--remote`` lets self-play workers on other machines (``clew.worker``) help:
the run publishes the net it plays with in ``play/`` each generation and takes
the workers' shards from ``incoming/`` (``clew.remote`` has the formats). Their
records fill a generation's samples before its own self-play does, so its
generations come sooner but keep their size and the recipe; a shard that
arrives during a generation's self-play counts at once. Their evaluations
count into ``selfplay_flops`` as the run's own do, and the ledger gives them
apart under ``remote``. A shard whose net is more than ``--max-lag``
generations old is set aside. Pass ``--remote`` again when resuming.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from . import FEATURE_PLANES, NUM_ACTIONS, NUM_PLANES, NUM_PLANES_SINGLE, SelfPlay

PASS_INDEX = NUM_ACTIONS - 1
from .data import FIELDS, Window, _concat, make_batch, save_shard, shard_files, source_samples
from .model import GraphedInference, Net, NetConfig, count_flops
from .remote import ARRAYS, Incoming, publish_net, summarize
from .train import LossWeights, ema_decay, ema_update, make_optimizer, train_step

DEFAULTS = {
    "net": NetConfig().to_dict(),
    "selfplay": {
        "games": 256, "full_visits": 200, "fast_visits": 40, "turn_cap": 300,
        # A side whose turn-start root value gives it under a 5% win chance
        # for two of its turns in a row resigns; 10% of games are played
        # out instead, to count resignations that would have been wrong.
        # From 1.5e16 to 1e17 FLOPs at b6c64 this gave 6.7% more games per
        # FLOP (rising to ~9% by 1e17) at no measurable cost in strength
        # (-5 [-33, +23] Elo over six matched nets), and 1.0% of the
        # would-be resignations in played-out games didn't lose (E1).
        # A run whose config.json predates these keys doesn't resign.
        "resign_threshold": 0.05, "resign_turns": 2, "resign_check": 0.1,
    },
    "train": {
        "batch": 256,
        "lr": 0.01,
        # "sgd" (Nesterov momentum 0.9) or "adamw" (for E6's transformer;
        # its learning rate wants to be ~10x smaller).
        "optimizer": "sgd",
        "reuse": 8.0,
        "q_mix": 0.5,
        "shard_samples": 20000,
        "min_samples": 20000,
        "checkpoint_factor": 1.4,
        # Late in a run, also save a net every 5% of compute (nets/dense/):
        # one late net can be much worse than its neighbours, so the final
        # net is chosen by matches among the last few.
        "dense_from": 1e16,
        "dense_factor": 1.05,
        # Above 0, self-play and the saved nets use an exponential moving
        # average of the weights with this decay per training step (0.9998
        # is ~8 generations at b6c64); the optimizer still trains the raw
        # weights. 0 means off. At a constant learning rate, neighbouring
        # late nets without it differed by up to ~200 Elo; with it, they
        # differed only by match noise, and were stronger (experiment E13).
        # A run whose config.json predates this key keeps it off.
        "ema": 0.9998,
        # Early in a run the decay is min(ema, (1 + t) / (ema_warmup + t))
        # at training step t, so the EMA averages over about the last
        # ninth of training instead of lagging a fast-changing net by ~8
        # generations; it reaches 0.9998 after ~45,000 steps (~70
        # generations at b6c64). 0 means the full decay from the start.
        "ema_warmup": 10,
        # Sample by surprise weight (KataGo) and mirror half the samples.
        "surprise": True,
        "mirror": True,
    },
    "loss": LossWeights().to_dict(),
    "seed": 1,
}


def merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def generate(sps, model, device, want, graphs=None, take=None, take_every=10.0):
    """Plays until `want` records have come out; returns them merged (None
    if there are none) and the workers' shards taken on the way.

    `sps` is two SelfPlay groups: while the GPU evaluates one group's batch
    (CUDA runs asynchronously), the CPU advances the other's games.
    `take(k)`, if given, returns up to about `k` records' worth of worker
    shards as `(records, meta, path)`; it is asked at the start and every
    `take_every` seconds, and its records count towards `want`."""
    parts, n = [], 0
    taken = list(take(want)) if take else []
    r = sum(len(x[0]["z"]) for x in taken)
    model.eval()
    inflight = [None, None]
    t0 = last = last_take = time.time()
    with torch.inference_mode():
        while n + r < want:
            if take and time.time() - last_take > take_every:
                last_take = time.time()
                got = take(want - n - r)
                taken += got
                r += sum(len(x[0]["z"]) for x in got)
            if time.time() - last > 300:
                last = time.time()
                st = combined_stats(sps)
                log(f"  ... {n} records, {st['games']} games finished, {st['evals']} evals "
                    f"({st['evals'] / (last - t0):.0f}/s this call incl. earlier), "
                    f"mean turns {st['turns'] / max(1, st['games']):.0f}")
            for g, sp in enumerate(sps):
                if inflight[g] is not None:
                    sp.submit(*fetch(inflight[g], graphs, g))
                    inflight[g] = None
                    recs = sp.take_records()
                    if len(recs["z"]):
                        parts.append(recs)
                        n += len(recs["z"])
                x = sp.fill_batch()
                if len(x):
                    inflight[g] = launch(model, graphs, g, x, device)
        for g, sp in enumerate(sps):
            if inflight[g] is not None:
                sp.submit(*fetch(inflight[g], graphs, g))
    return (_concat(parts) if parts else None), taken


def launch(model, graphs, g, x, device):
    if graphs is not None:
        graphs[g].launch(x)
        return True
    return model(torch.from_numpy(x).to(device, non_blocking=True))


def fetch(handle, graphs, g):
    if graphs is not None:
        return graphs[g].fetch()
    p, v = handle
    return p.float().cpu().numpy(), torch.tanh(v).float().cpu().numpy()


def pass_after_one_step(recs):
    """Share of records one step into a turn whose top policy target is
    pass (a diagnostic: the nets learn to cut turns short)."""
    meta, pidx, pp = recs["meta"], recs["policy_idx"], recs["policy_p"]
    m = (meta[:, 1] == 255) & (meta[:, 0] == 3)
    if not m.any():
        return 0.0
    best = pidx[np.arange(len(pidx)), pp.argmax(axis=1)]
    return float((best[m] == PASS_INDEX).mean())


def combined_stats(sps):
    out = {"games": 0, "evals": 0, "decisions": 0, "turns": 0,
           "resigned": 0, "check_resigns": 0, "check_wrong": 0}
    out.update({k: [0, 0, 0, 0] for k in ARRAYS})
    for sp in sps:
        st = sp.stats()
        for k in ("games", "evals", "decisions", "turns", "resigned", "check_resigns", "check_wrong"):
            out[k] += st[k]
        for k in ARRAYS:
            out[k] = [a + b for a, b in zip(out[k], st[k])]
    return out


def due_saves(st, total, tc, stop):
    """Where to save the net after a generation that reached `total` FLOPs:
    "" (nets/) at each log-spaced point and at the end, so a run stopped
    between points still ends with its final net there, and "dense" from
    `dense_from` on every `dense_factor`. Advances the schedule in `st`."""
    out = []
    if total >= st["next_checkpoint"] or stop:
        out.append("")
        if total >= st["next_checkpoint"]:
            st["next_checkpoint"] = max(total, 1.0) * tc["checkpoint_factor"]
    # Runs whose config.json predates dense saves get the defaults.
    factor = tc.get("dense_factor", DEFAULTS["train"]["dense_factor"])
    if factor:
        nxt = st.get("next_dense", 0.0)
        if total >= max(nxt, tc.get("dense_from", DEFAULTS["train"]["dense_from"])):
            out.append("dense")
            st["next_dense"] = total * factor
    return out


def init_run(run_dir, cfg, args, model, ema, st, device):
    """Start a fresh run from ``args.init``'s weights and ``args.shards``'
    records (see the module's doc). Updates ``model``, ``ema``, ``st`` and
    ``cfg`` in place."""
    saved = torch.load(args.init, map_location=device, weights_only=False)
    theirs = {k: v for k, v in saved["cfg"]["net"].items() if k != "in_planes"}
    ours = {k: v for k, v in cfg["net"].items() if k != "in_planes"}
    if theirs != ours:
        raise SystemExit(f"--init net {theirs} differs from the config's {ours}")
    model.load_state_dict(saved["model"])
    if ema is not None:
        # A state.pt's raw weights train on; its EMA (or, from a saved net,
        # the same weights) plays. The EMA's step count carries over, so its
        # decay doesn't warm up again from a fast-moving start.
        ema.load_state_dict(saved.get("ema") or saved["model"])
        st["train_samples"] = int(saved.get("st", {}).get("train_samples", 0))
    st["init_flops"] = float(args.init_flops) + float(saved.get("distill_flops", saved.get("st", {}).get("distill_flops", 0.0)))
    info = {"net": os.path.abspath(args.init), "init_flops": st["init_flops"]}
    if args.shards:
        files = shard_files(args.shards)
        if not files:
            raise SystemExit(f"no shards in {args.shards}")
        dest = os.path.join(run_dir, "shards")
        for f in files:
            link = os.path.join(dest, os.path.basename(f))
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(f), link)
        # New shards are named by generation and must sort after the
        # linked ones, so the window takes them as the newest.
        st["generation"] = int(os.path.splitext(os.path.basename(files[-1]))[0]) + 1
        st["samples"] = int(args.init_samples or source_samples(args.shards, files))
        info.update({"shards": os.path.abspath(args.shards), "samples": st["samples"],
                     "first_generation": st["generation"]})
    cfg["init"] = info
    log(f"started from {args.init}: {info}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--config")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--max-flops", type=float, default=0)
    ap.add_argument("--init", help="a state.pt or saved net to start a new run from")
    ap.add_argument("--shards", help="another run's shards directory, linked in as the first window (with --init)")
    ap.add_argument("--init-flops", type=float, default=0.0,
                    help="compute behind --init and --shards, counted into this run's FLOPs")
    ap.add_argument("--init-samples", type=int, default=0,
                    help="the --shards run's samples so far (default: its ledger, or counted)")
    ap.add_argument("--remote", action="store_true",
                    help="publish the net in RUN_DIR/play/ and take workers' shards from RUN_DIR/incoming/")
    ap.add_argument("--max-lag", type=int, default=4,
                    help="with --remote, set aside a worker shard whose net is more generations old than this")
    args = ap.parse_args(argv)
    if args.shards and not args.init:
        ap.error("--shards needs --init")
    os.makedirs(os.path.join(args.run_dir, "shards"), exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "nets"), exist_ok=True)
    cfg_path = os.path.join(args.run_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        cfg = DEFAULTS
        if args.config:
            with open(args.config) as f:
                cfg = merge(DEFAULTS, {k: v for k, v in json.load(f).items() if not k.startswith("_")})
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
    tc, weights = cfg["train"], LossWeights(**cfg["loss"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    single = bool(cfg["selfplay"].get("single", False))
    features = bool(cfg["selfplay"].get("features", False))
    cfg["net"]["in_planes"] = (NUM_PLANES_SINGLE if single else NUM_PLANES) + (FEATURE_PLANES if features else 0)
    model = Net(NetConfig(**cfg["net"])).to(device)
    opt = make_optimizer(model, tc["lr"], tc.get("optimizer", "sgd"))
    infer_flops = count_flops(model, aux=False)
    train_flops = count_flops(model, aux=True)
    st = {"generation": 0, "samples": 0, "evals": 0, "selfplay_flops": 0.0, "train_flops": 0.0,
          "train_samples": 0, "next_checkpoint": 0.0, "games": 0}
    state_path = os.path.join(args.run_dir, "state.pt")
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        st = saved["st"]
        log(f"resumed at generation {st['generation']}")
        # The optimizer's state carries the learning rate it was saved
        # with; the config's wins, so a run can be extended at a new rate.
        for g in opt.param_groups:
            if g["lr"] != tc["lr"]:
                log(f"learning rate {g['lr']} -> {tc['lr']} (config)")
                g["lr"] = tc["lr"]
    # The net that plays self-play and is saved: the EMA if there is one.
    decay = tc.get("ema", 0.0)
    warmup = tc.get("ema_warmup", 0)
    ema = None
    if decay:
        ema = copy.deepcopy(model)
        if os.path.exists(state_path) and saved.get("ema"):
            ema.load_state_dict(saved["ema"])
        else:
            log(f"EMA of the weights (decay {decay}, warmup {warmup}) starts from the current weights")
        ema.requires_grad_(False)
    if args.init:
        if os.path.exists(state_path):
            log("--init ignored: the run has started already")
        else:
            init_run(args.run_dir, cfg, args, model, ema, st, device)
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)
    play = ema if ema is not None else model
    log(f"net {cfg['net']}: {infer_flops / 1e6:.1f} MFLOP per evaluation, {train_flops / 1e6:.1f} per training forward")
    spc = {k: v for k, v in cfg["selfplay"].items() if not k.startswith("_")}
    half = max(1, spc.pop("games") // 2)
    sps = [SelfPlay(games=half, seed=cfg["seed"] * 1000 + st["generation"] * 2 + g, **spc) for g in (0, 1)]
    window = Window(os.path.join(args.run_dir, "shards"))
    graphs = None
    if device == "cuda" and cfg.get("cuda_graphs", True):
        graphs = [GraphedInference(play, half, device) for _ in sps]
    incoming = None
    if args.remote:
        incoming = Incoming(args.run_dir, cfg["net"], args.max_lag)
        publish_net(args.run_dir, play, cfg, st["generation"],
                    st.get("init_flops", 0.0) + st["selfplay_flops"] + st["train_flops"])
        log(f"remote self-play on: net published in play/, worker shards from incoming/ (max lag {args.max_lag})")
    t_start = time.time()
    ledger = open(os.path.join(args.run_dir, "ledger.jsonl"), "a")
    while True:
        t0 = time.time()
        before = combined_stats(sps)
        evals0, games0 = before["evals"], before["games"]
        take = None
        if incoming is not None:
            incoming.reset_counts()
            take = lambda k: incoming.take(st["generation"], k)  # noqa: E731
        local, taken = generate(sps, play, device, tc["shard_samples"], graphs, take)
        stats = combined_stats(sps)
        recs = _concat(([local] if local is not None else []) + [t[0] for t in taken])
        n = len(recs["z"])
        pass_share = pass_after_one_step(recs)
        evals = stats["evals"] - evals0
        remote = summarize(taken, st["generation"], incoming.set_aside) if incoming is not None else None
        remote_evals = remote["evals"] if remote else 0
        st["evals"] += evals + remote_evals
        st["selfplay_flops"] += (evals + remote_evals) * infer_flops
        st["samples"] += n
        st["games"] += stats["games"] - games0 + (remote["games"] if remote else 0)
        if remote:
            for k in ("samples", "evals", "games"):
                st[f"remote_{k}"] = st.get(f"remote_{k}", 0) + remote[k]
        save_shard(os.path.join(args.run_dir, "shards", f"{st['generation']:06d}.npz"), recs)
        Incoming.done(taken)
        t1 = time.time()
        terms_avg, steps = {}, 0
        if st["samples"] >= tc["min_samples"]:
            window.load(st["samples"], tc.get("surprise", True))
            steps = max(1, int(n * tc["reuse"] / tc["batch"]))
            step0 = st["train_samples"] // tc["batch"]
            for i in range(steps):
                batch = make_batch(window, tc["batch"], rng, device, tc["q_mix"], single, tc.get("mirror", True),
                                   features)
                _, terms = train_step(model, opt, batch, weights)
                if ema is not None:
                    ema_update(ema, model, ema_decay(decay, step0 + i, warmup))
                for k, v in terms.items():
                    terms_avg[k] = terms_avg.get(k, 0.0) + v / steps
            st["train_samples"] += steps * tc["batch"]
            st["train_flops"] += 3.0 * steps * tc["batch"] * train_flops
        t2 = time.time()
        st["generation"] += 1
        total = st.get("init_flops", 0.0) + st["selfplay_flops"] + st["train_flops"]
        game_n = max(1, stats["games"] - games0)
        entry = {
            "generation": st["generation"],
            "time": time.time(),
            "flops": total,
            "init_flops": st.get("init_flops", 0.0),
            "selfplay_flops": st["selfplay_flops"],
            "train_flops": st["train_flops"],
            "samples": st["samples"],
            "games": st["games"],
            "window": window.size if steps else 0,
            "steps": steps,
            "selfplay_s": t1 - t0,
            "train_s": t2 - t1,
            "evals_per_s": evals / max(t1 - t0, 1e-9),
            "results": [a - b for a, b in zip(stats["results"], before["results"])],
            "mean_turns": (stats["turns"] - before["turns"]) / game_n,
            "games_this_gen": game_n,
            "pass_after_one": pass_share,
            "resigned": stats["resigned"] - before["resigned"],
            "check_resigns": stats["check_resigns"] - before["check_resigns"],
            "check_wrong": stats["check_wrong"] - before["check_wrong"],
            # check_resigns and check_wrong by how the game ended (as results)
            "check_results": [a - b for a, b in zip(stats["check_results"], before["check_results"])],
            "check_wrong_results": [a - b for a, b in zip(stats["check_wrong_results"],
                                                          before["check_wrong_results"])],
            "loss": terms_avg,
        }
        if remote is not None:
            # The fields above count this machine's self-play alone (games,
            # results, turns, evals/s); "samples", "games" and the FLOPs
            # include the workers'.
            entry["remote"] = remote
        ledger.write(json.dumps(entry) + "\n")
        ledger.flush()
        lt = " ".join(f"{k}={v:.3f}" for k, v in terms_avg.items())
        if remote is not None:
            log(f"  workers: {remote['samples']} samples in {remote['shards']} shards {remote['workers']}, "
                f"{remote['evals']} evals, net lag up to {remote['max_lag']}, set aside {remote['set_aside']}")
        log(f"gen {st['generation']}: {n} samples, {game_n} games ({entry['mean_turns']:.0f} turns, "
            f"results {entry['results']}), {entry['evals_per_s']:.0f} evals/s, "
            f"{total:.3e} FLOP, self-play {t1 - t0:.0f}s, train {steps} steps {t2 - t1:.0f}s; {lt}")
        recent_pass = st.setdefault("recent_pass", [])
        recent_pass.append(pass_share)
        del recent_pass[:-3]
        if len(recent_pass) == 3 and min(recent_pass) > 0.7:
            log(f"WARNING: pass is the top target one step into a turn in {min(recent_pass):.0%}+ of positions "
                f"for three generations: self-play may be collapsing (see docs/DESIGN.md)")
        stop = bool((args.max_hours and time.time() - t_start > args.max_hours * 3600)
                    or (args.max_flops and total >= args.max_flops))
        for sub in due_saves(st, total, tc, stop) if steps else ():
            d = os.path.join(args.run_dir, "nets", sub)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"net-{st['generation']:06d}-{total:.3e}.pt")
            torch.save({"model": play.state_dict(), "cfg": cfg, "flops": total, "st": dict(st)}, path)
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "st": st, "cfg": cfg}
        if ema is not None:
            state["ema"] = ema.state_dict()
        torch.save(state, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        if incoming is not None:
            publish_net(args.run_dir, play, cfg, st["generation"], total)
        if stop:
            break


if __name__ == "__main__":
    main()
