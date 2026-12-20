"""A self-play worker for a run on another machine (``clew.run --remote``).

    python -m clew.worker WORK_DIR --run [HOST:]RUN_DIR [--name NAME]
        [--device cpu] [--threads 7] [--games 256] [--shard-samples 5000]
        [--check 60] [--pause-cmd CMD] [--pause-file PATH] [--stop-file PATH]
        [--play-cmd CMD] [--idle-cmd CMD] [--max-ahead 40000] [--max-hours H]

It plays the run's self-play with the net the run last published, and sends
its records back in shards of ``--shard-samples`` (``clew.remote`` has the
formats). ``--run`` is the run's directory, on this machine or, as
``HOST:RUN_DIR``, on a host reached with ``ssh`` and ``sftp`` (keys, no
passwords). WORK_DIR keeps the net (``net.pt``), shards not yet sent
(``outbox/``, sent oldest first, kept and retried while the run can't be
reached) and the log's counters.

Every ``--check`` seconds it looks for a newer net, which its games go on
with (the run's own games carry over between generations the same way), and
asks whether to pause: while ``--pause-file`` exists, or while ``--pause-cmd``
(run through the shell) exits with 0. A pause keeps the games in memory; one
of more than ``--discard-after`` seconds (600) drops them instead, as their
early turns would be from an old net.

It also holds, as for a pause, once it has written ``--max-ahead`` samples
(40,000, about two generations; 0 for no limit) with the same net, until the
run publishes a newer one. Without this a worker would play on while the run
is stopped or frozen, and most of what it sent would be too old when the run
went on (the run sets aside shards more than ``--max-lag`` generations
behind). In normal running a worker writes far less than that between nets.

Stopping it loses only the games in
progress; it stops cleanly (sending what it has) once ``--stop-file`` exists.

``--play-cmd`` runs (through the shell) whenever it starts or resumes playing,
and ``--idle-cmd`` whenever it pauses or stops, also on an error: for example
to suspend and resume another program that shares the GPU. Killed outright,
it can't run ``--idle-cmd``: stop it with the stop file.

On a GPU (``--device cuda``) each half's batch runs as a CUDA graph, as in
``clew.run``.

The two halves of ``--games`` take turns: torch evaluates one half's batch
(on ``--threads`` threads, on the CPU) on a thread of its own while the
other half's tree search runs, so the worker uses ``--threads`` + 1 threads.
"""

import argparse
import concurrent.futures
import json
import os
import posixpath
import random
import shutil
import subprocess
import time

import torch

from . import SelfPlay
from .data import _concat
from .model import GraphedInference, Net, NetConfig
from .remote import ARRAYS, STATS, save_worker_shard


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


class LocalRun:
    """A run directory on this machine."""

    def __init__(self, run_dir):
        self.dir = run_dir

    def net_info(self):
        with open(os.path.join(self.dir, "play", "net.json")) as f:
            return json.load(f)

    def fetch_net(self, dest):
        shutil.copyfile(os.path.join(self.dir, "play", "net.pt"), dest)

    def send(self, path):
        inc = os.path.join(self.dir, "incoming")
        name = os.path.basename(path)
        part = os.path.join(inc, "." + name + ".part")
        shutil.copyfile(path, part)
        os.replace(part, os.path.join(inc, name))


class SshRun:
    """A run directory on HOST, over ssh and sftp."""

    def __init__(self, host, run_dir, timeout=120):
        self.host, self.dir, self.timeout = host, run_dir, timeout

    def _run(self, args, data=None):
        r = subprocess.run(args, input=data, capture_output=True, text=True, timeout=self.timeout)
        if r.returncode:
            raise OSError(f"{' '.join(args[:2])}: exit {r.returncode}: {r.stderr.strip()[-300:]}")
        return r.stdout

    def net_info(self):
        return json.loads(self._run(["ssh", "-o", "BatchMode=yes", self.host,
                                     "cat " + posixpath.join(self.dir, "play", "net.json")]))

    def _sftp(self, script):
        self._run(["sftp", "-o", "BatchMode=yes", "-b", "-", self.host], data=script)

    def fetch_net(self, dest):
        self._sftp(f'get "{posixpath.join(self.dir, "play", "net.pt")}" "{dest}"\n')

    def send(self, path):
        name = os.path.basename(path)
        inc = posixpath.join(self.dir, "incoming")
        part = posixpath.join(inc, "." + name + ".part")
        # A .part left by a failed send is overwritten; the rename publishes it.
        self._sftp(f'put "{path}" "{part}"\nrename "{part}" "{posixpath.join(inc, name)}"\n')


def open_run(spec):
    # HOST:/path, not a Windows drive letter (C:\...).
    if ":" in spec and not (len(spec) > 1 and spec[1] == ":" and spec[0].isalpha()):
        host, d = spec.split(":", 1)
        return SshRun(host, d)
    return LocalRun(spec)


def stop_asked(args):
    return bool(args.stop_file) and os.path.exists(args.stop_file)


def hook(cmd, what):
    if cmd:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        log(f"{what}: exit {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}")


def paused(args):
    if args.pause_file and os.path.exists(args.pause_file):
        return True
    if args.pause_cmd:
        try:
            return subprocess.run(args.pause_cmd, shell=True, capture_output=True, timeout=60).returncode == 0
        except subprocess.TimeoutExpired:
            return True
    return False


class Worker:
    def __init__(self, args):
        self.args = args
        self.run = open_run(args.run)
        self.outbox = os.path.join(args.work_dir, "outbox")
        os.makedirs(self.outbox, exist_ok=True)
        self.net_path = os.path.join(args.work_dir, "net.pt")
        self.device = args.device
        # On a GPU torch still does some work on the CPU: keep it to --threads too.
        torch.set_num_threads(args.threads)
        self.model = None
        self.net_cfg = None
        self.generation = -1
        self.sps = None
        self.graphs = None
        self.seq = 0
        self.sent = 0
        self.ahead = 0  # samples written with the current net

    # --- the net -------------------------------------------------------
    def update_net(self):
        """Load the run's net if it's newer than ours: True if it did,
        "reshaped" (loading nothing) if the run's net has a new shape."""
        try:
            info = self.run.net_info()
        except Exception as e:
            log(f"can't read the run's net: {e}")
            return False
        if info["generation"] <= self.generation:
            return False
        tmp = self.net_path + ".part"
        try:
            self.run.fetch_net(tmp)
            saved = torch.load(tmp, map_location="cpu", weights_only=False)
        except Exception as e:
            log(f"can't fetch the net: {e}")
            return False
        os.replace(tmp, self.net_path)
        cfg = saved["cfg"]
        if self.model is not None and cfg["net"] != self.net_cfg:
            return "reshaped"
        if self.model is None:
            self.net_cfg = cfg["net"]
            self.cfg = cfg
            self.model = Net(NetConfig(**cfg["net"])).to(self.device)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.generation = int(saved["generation"])
        self.ahead = 0
        log(f"net of generation {self.generation} ({saved['flops']:.3e} FLOP)")
        return True

    def new_games(self):
        spc = {k: v for k, v in self.cfg["selfplay"].items() if not k.startswith("_")}
        spc.pop("games")
        half = max(1, self.args.games // 2)
        seed = random.SystemRandom().getrandbits(62)
        self.sps = [SelfPlay(games=half, seed=seed + g, **spc) for g in (0, 1)]
        if self.device.startswith("cuda") and self.graphs is None:
            # The graphs read the model's parameters in place, so loading a
            # newer net into the same model updates them.
            self.graphs = [GraphedInference(self.model, half, self.device) for _ in (0, 1)]
        log(f"{2 * half} games started (seed {seed})")

    # --- shards --------------------------------------------------------
    def stats(self):
        out = {k: 0 for k in STATS}
        out.update({k: [0, 0, 0, 0] for k in ARRAYS})
        for sp in self.sps:
            st = sp.stats()
            for k in STATS:
                out[k] += st[k]
            for k in ARRAYS:
                out[k] = [a + b for a, b in zip(out[k], st[k])]
        return out

    def begin_shard(self):
        self.parts, self.n = [], 0
        self.start, self.gen_start, self.t0 = self.stats(), self.generation, time.time()

    def end_shard(self):
        """Write the records since ``begin_shard`` to the outbox, with the
        self-play counters over the same span (so every evaluation is in
        exactly one shard, finished games or not)."""
        recs = _concat(self.parts)
        now = self.stats()
        meta = {k: now[k] - self.start[k] for k in STATS}
        for k in ARRAYS:
            meta[k] = [a - b for a, b in zip(now[k], self.start[k])]
        meta.update(name=self.args.name, generation=self.generation, generation_start=self.gen_start,
                    net=self.net_cfg, samples=int(len(recs["z"])), seconds=round(time.time() - self.t0, 1),
                    device=self.device, time=time.time())
        self.seq += 1
        name = f"{self.args.name}-{time.strftime('%Y%m%d-%H%M%S')}-{self.seq:05d}.npz"
        save_worker_shard(os.path.join(self.outbox, name), recs, meta)
        self.ahead += meta["samples"]
        log(f"shard {name}: {meta['samples']} samples, {meta['games']} games, {meta['evals']} evals "
            f"in {meta['seconds']:.0f}s ({meta['evals'] / max(meta['seconds'], 1e-9):.0f}/s), "
            f"nets {self.gen_start}-{self.generation}")

    def send_outbox(self):
        for name in sorted(os.listdir(self.outbox)):
            if not name.endswith(".npz") or name.endswith(".tmp.npz"):
                continue
            path = os.path.join(self.outbox, name)
            try:
                self.run.send(path)
            except Exception as e:
                log(f"can't send {name} (kept to retry): {e}")
                return
            os.remove(path)
            self.sent += 1

    # --- play ----------------------------------------------------------
    def infer(self, x, g):
        """Group ``g``'s batch's evaluation, or None for an empty batch."""
        if not len(x):
            return None
        if self.graphs is not None:
            self.graphs[g].launch(x)
            return self.graphs[g].fetch()
        with torch.inference_mode():
            p, v = self.model(torch.from_numpy(x).to(self.device))
            return p.float().cpu().numpy(), torch.tanh(v).float().cpu().numpy()

    def main(self):
        try:
            self.play()
        finally:
            hook(self.args.idle_cmd, "idle")

    def play(self):
        """Play, one group's batch evaluated on a thread while this thread
        runs the other group's search (``SelfPlay`` stays on the thread that
        made it): ``ready`` is group ``g``'s evaluation, done and waiting to
        be submitted, and ``pending`` group ``1 - g``'s, in flight."""
        a = self.args
        t_end = time.time() + a.max_hours * 3600 if a.max_hours else None
        while not self.update_net():
            log("waiting for the run's net")
            time.sleep(a.check)
        pool = concurrent.futures.ThreadPoolExecutor(1)

        def start_games():
            self.new_games()
            self.begin_shard()
            first = pool.submit(self.infer, self.sps[0].fill_batch(), 0)
            batch = self.sps[1].fill_batch()
            ready = first.result()
            return ready, pool.submit(self.infer, batch, 1), 0

        def done(value):
            f = concurrent.futures.Future()
            f.set_result(value)
            return f

        if paused(a):  # don't start into a pause (the first check is --check seconds away)
            self.hold("pause", t_end)
            if stop_asked(a):
                return
        hook(a.play_cmd, "play")
        ready, pending, g = start_games()
        last_check = last_report = time.time()
        while (t_end is None or time.time() < t_end) and not stop_asked(a):
            sp = self.sps[g]
            if ready is not None:
                sp.submit(*ready)
            r = sp.take_records()
            if len(r["z"]):
                self.parts.append(r)
                self.n += len(r["z"])
            batch = sp.fill_batch()
            ready = pending.result()
            pending = pool.submit(self.infer, batch, g)
            g = 1 - g
            if self.n >= a.shard_samples:
                self.end_shard()
                self.send_outbox()
                self.begin_shard()
                if self.too_far_ahead():
                    last_check = 0.0  # hold now, not at the next check
            if time.time() - last_report > 300:
                last_report = time.time()
                st = self.stats()
                secs = time.time() - self.t0
                log(f"  ... {self.n} samples, {st['games'] - self.start['games']} games, "
                    f"{(st['evals'] - self.start['evals']) / max(secs, 1e-9):.0f} evals/s this shard")
            if time.time() - last_check > a.check:
                last_check = time.time()
                # Nothing in flight from here on: a newer net loads into the
                # same model, which mustn't change under an evaluation.
                pending = done(pending.result())
                why = "pause" if paused(a) else "ahead" if self.too_far_ahead() else None
                if why:
                    hook(a.idle_cmd, "idle")
                    long = self.hold(why, t_end)
                    if stop_asked(a) or (t_end is not None and time.time() >= t_end):
                        break
                    hook(a.play_cmd, "play")
                    if long:
                        # The games' early turns are from an old net: keep the
                        # finished games' records, drop the rest.
                        if self.n:
                            self.end_shard()
                        ready, pending, g = start_games()
                if self.update_net() == "reshaped":
                    raise SystemExit("the run's net changed shape: restart the worker")
                self.send_outbox()
        # Submit both evaluations, so the shard's counters cover every batch.
        if ready is not None:
            self.sps[g].submit(*ready)
        other = pending.result()
        if other is not None:
            self.sps[1 - g].submit(*other)
        pool.shutdown()
        for sp in self.sps:
            r = sp.take_records()
            if len(r["z"]):
                self.parts.append(r)
                self.n += len(r["z"])
        if self.n:
            self.end_shard()
        self.send_outbox()
        log(f"done: {self.sent} shards sent")

    def too_far_ahead(self):
        return bool(self.args.max_ahead) and self.ahead >= self.args.max_ahead

    def hold(self, why, t_end=None):
        """Wait while paused (``why`` "pause"), or until the run publishes a
        newer net (``why`` "ahead"), or to a stop; True if the wait was long
        enough to drop the games."""
        t0 = time.time()
        log("paused" if why == "pause" else f"holding: {self.ahead} samples written with net {self.generation}")
        while not stop_asked(self.args) and (t_end is None or time.time() < t_end):
            if why == "pause" and not paused(self.args):
                break
            if why == "ahead" and self.update_net():
                break
            time.sleep(self.args.check)
        secs = time.time() - t0
        log(f"resumed after {secs:.0f}s")
        if why == "pause":
            self.update_net()
        return secs > self.args.discard_after


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--run", required=True, help="the run's directory, or HOST:RUN_DIR over ssh")
    ap.add_argument("--name", default=os.environ.get("COMPUTERNAME") or os.uname().nodename)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=7, help="torch's threads (one more runs the search); 1 is enough on a GPU")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--shard-samples", type=int, default=5000)
    ap.add_argument("--check", type=float, default=60.0, help="seconds between looks for a net and for a pause")
    ap.add_argument("--pause-cmd")
    ap.add_argument("--pause-file")
    ap.add_argument("--discard-after", type=float, default=600.0)
    ap.add_argument("--stop-file", help="stop cleanly once this file exists")
    ap.add_argument("--play-cmd", help="run when it starts or resumes playing")
    ap.add_argument("--idle-cmd", help="run when it pauses or stops")
    ap.add_argument("--max-ahead", type=int, default=40000,
                    help="hold after writing this many samples with one net, until a newer one (0: no limit)")
    ap.add_argument("--max-hours", type=float, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.work_dir, exist_ok=True)
    Worker(args).main()


if __name__ == "__main__":
    main()
