"""Self-play on other machines: workers (``clew.worker``) play with a run's
newest net and send their records back, and the run takes them into its
generations as if it had played them.

The run (``clew.run --remote``) publishes the net it plays with in
``RUN_DIR/play/``: ``net.pt`` (the weights, the run's config, the generation
and the FLOPs so far), then ``net.json`` (the generation and FLOPs alone),
each replaced in one rename, so a worker reads ``net.json`` to see cheaply
whether there's a newer net.

A worker sends a shard by writing ``RUN_DIR/incoming/.NAME.part`` and
renaming it to ``NAME.npz``; the run reads no name that starts with a dot. A
worker's shard holds the record fields of an ordinary shard and
``worker_meta``, a JSON string: the worker's ``name``, the net generation it
was playing with when it began the shard (``generation_start``) and when it
finished it (``generation``), the net's shape (``net``, which must be the
run's), the record count (``samples``), and the self-play counters over the
shard (``STATS``, and ``results`` by how games ended), so the run counts the
worker's evaluations into its compute as it counts its own.

The run takes shards oldest first until a generation has its samples, leaving
the rest for the next one. It sets aside, unread into training, a shard whose
``generation`` is more than ``max_lag`` behind its own (``incoming/stale/``),
and one it can't read or that doesn't fit the run (``incoming/bad/``). A
taken shard moves at once to ``incoming/.taken/GENERATION/``, so it is taken
only once, and is deleted once the generation's own shard, which includes its
records, is saved. A run that starts again finds any shards left there: it
deletes those whose generation's shard was saved, and puts the rest back.
"""

import glob
import json
import os
import shutil
import time

import numpy as np
import torch

from .data import FIELDS

STATS = ("games", "evals", "decisions", "turns", "resigned", "check_resigns", "check_wrong")
# Counters by reason (goal, elimination, immobilization, cap). A shard must
# have "results"; one from a worker older than the check counters lacks the
# other two, and counts as zeros there.
ARRAYS = ("results", "check_results", "check_wrong_results")


def publish_net(run_dir, net, cfg, generation, flops):
    """Write ``net``'s weights for the workers (see the module's doc)."""
    d = os.path.join(run_dir, "play")
    os.makedirs(d, exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    tmp = os.path.join(d, ".net.pt.tmp")
    torch.save({"model": weights, "cfg": cfg, "generation": generation, "flops": flops}, tmp)
    os.replace(tmp, os.path.join(d, "net.pt"))
    tmp = os.path.join(d, ".net.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"generation": generation, "flops": flops, "time": time.time()}, f)
    os.replace(tmp, os.path.join(d, "net.json"))


def save_worker_shard(path, recs, meta):
    """A worker's shard: the records and ``worker_meta``, replaced in one rename."""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, worker_meta=np.array(json.dumps(meta)), **{k: recs[k] for k in FIELDS})
    os.replace(tmp, path)


def load_worker_shard(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["worker_meta"]))
        recs = {k: z[k] for k in FIELDS}
    return recs, meta


class Incoming:
    """The run's side: worker shards arriving in ``RUN_DIR/incoming/``."""

    def __init__(self, run_dir, net_cfg, max_lag):
        self.dir = os.path.join(run_dir, "incoming")
        self.shard_dir = os.path.join(run_dir, "shards")
        self.taken_dir = os.path.join(self.dir, ".taken")
        os.makedirs(self.dir, exist_ok=True)
        self.net_cfg = dict(net_cfg)
        self.max_lag = max_lag
        self.reset_counts()
        self.recover()

    def recover(self):
        """Shards taken by a run that stopped before finishing with them:
        delete those already in a saved generation shard, put the rest back."""
        if not os.path.isdir(self.taken_dir):
            return
        for gen in os.listdir(self.taken_dir):
            d = os.path.join(self.taken_dir, gen)
            saved = gen.isdigit() and os.path.exists(os.path.join(self.shard_dir, f"{int(gen):06d}.npz"))
            for name in os.listdir(d):
                if saved:
                    os.remove(os.path.join(d, name))
                else:
                    os.replace(os.path.join(d, name), os.path.join(self.dir, name))
            os.rmdir(d)
        os.rmdir(self.taken_dir)

    def reset_counts(self):
        """Start counting set-aside shards afresh (once a generation)."""
        self.set_aside = {"bad": 0, "stale": 0}

    def waiting(self):
        """Shards ready to take, oldest first."""
        files = [f for f in glob.glob(os.path.join(self.dir, "*.npz")) if not os.path.basename(f).startswith(".")]
        return sorted(files, key=lambda f: (os.path.getmtime(f), f))

    def _aside(self, path, why):
        d = os.path.join(self.dir, why)
        os.makedirs(d, exist_ok=True)
        shutil.move(path, os.path.join(d, os.path.basename(path)))

    def take(self, generation, want):
        """Shards, oldest first, until their records reach ``want``, as
        ``(records, meta, path)``; ``generation`` is the run's own. Stale
        and unfit shards are moved aside on the way, and counted in
        ``self.set_aside``."""
        out, n = [], 0
        for path in self.waiting():
            if n >= want:
                break
            try:
                recs, meta = load_worker_shard(path)
                rows = {len(recs[k]) for k in FIELDS}
                fits = (len(rows) == 1 and rows.pop() == meta["samples"] and meta["net"] == self.net_cfg
                        and all(k in meta for k in STATS + ("results", "generation", "name")))
            except Exception as e:  # unreadable or half-formed: keep it for a look
                print(f"incoming: {path}: {e}", flush=True)
                fits = False
            if not fits:
                self._aside(path, "bad")
                self.set_aside["bad"] += 1
                continue
            if meta["generation"] < generation - self.max_lag:
                self._aside(path, "stale")
                self.set_aside["stale"] += 1
                continue
            claimed = os.path.join(self.taken_dir, str(generation))
            os.makedirs(claimed, exist_ok=True)
            claimed = os.path.join(claimed, os.path.basename(path))
            os.replace(path, claimed)
            out.append((recs, meta, claimed))
            n += meta["samples"]
        return out

    @staticmethod
    def done(taken):
        """Delete the taken shards (their records are in the run's shard now)."""
        for _, _, path in taken:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        dirs = {os.path.dirname(p) for _, _, p in taken}
        for d in sorted(dirs | {os.path.dirname(d) for d in dirs}, key=len, reverse=True):  # deepest first
            try:
                os.rmdir(d)
            except OSError:
                pass


def summarize(taken, generation, set_aside):
    """The ledger's account of a generation's worker shards."""
    out = {k: 0 for k in STATS}
    out.update(samples=0, shards=len(taken), workers={}, set_aside=dict(set_aside or {}))
    out.update({k: [0, 0, 0, 0] for k in ARRAYS})
    lags = []
    for _, meta, _ in taken:
        for k in STATS:
            out[k] += int(meta[k])
        out["samples"] += int(meta["samples"])
        for k in ARRAYS:
            out[k] = [a + b for a, b in zip(out[k], meta.get(k, [0, 0, 0, 0]))]
        out["workers"][meta["name"]] = out["workers"].get(meta["name"], 0) + int(meta["samples"])
        lags.append(generation - int(meta.get("generation_start", meta["generation"])))
    out["max_lag"] = max(lags) if lags else 0
    return out
