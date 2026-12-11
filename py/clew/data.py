"""Self-play records on disk, the replay window, and training batches.

Records come from ``SelfPlay.take_records()`` as a dict of arrays and are
saved as compressed ``.npz`` shards. Training samples the newest shards
(KataGo's growing window), weighted by each record's surprise weight, with
a random east-west mirror per sample.
"""

import glob
import json
import os

import numpy as np
import torch

from . import NUM_ACTIONS, encode_states, mirror_table

FIELDS = (
    "boards",
    "meta",
    "turn",
    "policy_idx",
    "policy_p",
    "root_q",
    "z",
    "stv",
    "turns_left",
    "future",
    "final",
    "losses",
    "opp_action",
    "weight",
)

_MIRROR = None
_SQ_MIRROR = np.arange(64) ^ 7
_SHIFTS = np.arange(64, dtype=np.uint64)


def mirror():
    global _MIRROR
    if _MIRROR is None:
        _MIRROR = mirror_table()
    return _MIRROR


def save_shard(path, recs):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **{k: recs[k] for k in FIELDS})
    os.replace(tmp, path)


def window_size(total, c=250_000, alpha=0.75, beta=0.4):
    """KataGo's replay window: grows sublinearly with the samples so far."""
    if total <= c:
        return total
    return int(c * (1 + beta * ((total / c) ** alpha - 1) / alpha))


def shard_files(shard_dir):
    """A run's shards, oldest first: ``NNNNNN.npz`` by generation (a
    half-written ``.tmp.npz`` is left out)."""
    return sorted(f for f in glob.glob(os.path.join(shard_dir, "*.npz"))
                  if os.path.basename(f)[:-4].isdigit())


def source_samples(shard_dir, files):
    """The source run's samples so far: its ledger's last count, or the
    shards' rows counted."""
    ledger = os.path.join(os.path.dirname(os.path.abspath(shard_dir)), "ledger.jsonl")
    if os.path.exists(ledger):
        last = None
        with open(ledger) as f:
            for line in f:
                if line.strip():
                    last = line
        if last is not None:
            return int(json.loads(last)["samples"])
    n = 0
    for f in files:
        with np.load(f) as z:
            n += len(z["z"])
    return n


def _concat_field(k, arrs):
    if k not in ("policy_idx", "policy_p"):
        return np.concatenate(arrs)
    width = max(a.shape[1] for a in arrs)
    fill = -1 if k == "policy_idx" else 0
    out = np.full((sum(len(a) for a in arrs), width), fill, dtype=arrs[0].dtype)
    at = 0
    for a in arrs:
        out[at:at + len(a), :a.shape[1]] = a
        at += len(a)
    return out


def _trim_heap():
    """Hand freed heap back to the OS (glibc only). Shard arrays are small
    enough to come from the heap, and without this the shards read on the
    first load stay resident after they're joined."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _concat(parts):
    return {k: _concat_field(k, [p[k] for p in parts]) for k in FIELDS}


class Window:
    """The newest shards in a directory, up to the window size.

    Only the joined arrays are kept: a shard already in the window is a
    slice of them, and each field is rebuilt and the old one dropped before
    the next, so memory is about one copy of the window plus one field.
    """

    def __init__(self, shard_dir, files=None):
        """``files``, if given, are the shards to choose from (oldest
        first) instead of every shard in ``shard_dir``."""
        self.dir = shard_dir
        self.files = list(files) if files is not None else None
        self.data = None
        self.spans = {}  # shard path -> (start, stop) rows in self.data
        self.cdf = None

    def load(self, total_samples, surprise=True):
        files = self.files if self.files is not None else sorted(glob.glob(os.path.join(self.dir, "*.npz")))
        want = window_size(total_samples)
        chosen, fresh, n = [], {}, 0
        for f in reversed(files):
            if f in self.spans:
                start, stop = self.spans[f]
                rows = stop - start
            else:
                with np.load(f) as z:
                    fresh[f] = {k: z[k] for k in FIELDS}
                rows = len(fresh[f]["z"])
            chosen.append(f)
            n += rows
            if n >= want:
                break
        chosen.reverse()
        old, old_spans = self.data, self.spans

        def part(f, k):
            if f in fresh:
                return fresh[f][k]
            start, stop = old_spans[f]
            return old[k][start:stop]

        if chosen:
            data = {}
            for k in FIELDS:
                data[k] = _concat_field(k, [part(f, k) for f in chosen])
                if old is not None:
                    old[k] = None
            spans, at = {}, 0
            for f in chosen:
                rows = len(fresh[f]["z"]) if f in fresh else old_spans[f][1] - old_spans[f][0]
                spans[f] = (at, at + rows)
                at += rows
            self.data, self.spans = data, spans
        else:
            self.data, self.spans = None, {}
        del fresh, old, part
        _trim_heap()
        self.size = n
        if self.data is not None:
            # Surprise weighting (KataGo), or uniform sampling.
            w = self.data["weight"].astype(np.float64) if surprise else np.ones(n)
            self.probs = w / w.sum()
            # make_batch samples by this CDF: what rng.choice(p=probs) does
            # inside (same draws, same indices), without rebuilding it over
            # the whole window for every batch.
            self.cdf = self.probs.cumsum()
            self.cdf /= self.cdf[-1]
        return self.size


def unpack_board(words, mirror_mask):
    """uint64 (B, 12) bitboards -> int64 (B, 64) classes: 0 empty, then
    1 + color * 6 + kind."""
    bits = (words[:, :, None] >> _SHIFTS[None, None, :]) & np.uint64(1)
    bits = bits.astype(np.int64)
    classes = (bits * np.arange(1, 13)[None, :, None]).sum(axis=1)
    if mirror_mask.any():
        classes[mirror_mask] = classes[mirror_mask][:, _SQ_MIRROR]
    return classes


def make_batch(window, batch_size, rng, device, q_mix=0.5, single=False, mirror_aug=True, features=False):
    d = window.data
    cdf = getattr(window, "cdf", None)
    if cdf is not None:
        idx = cdf.searchsorted(rng.random(batch_size), side="right")
    else:
        idx = rng.choice(window.size, size=batch_size, p=window.probs)
    meta = d["meta"][idx]
    setup = meta[:, 1] != 255
    mir = (rng.random(batch_size) < (0.5 if mirror_aug else 0.0)) & ~setup
    x = encode_states(d["boards"][idx], meta, d["turn"][idx], mir, single, features)
    pidx = d["policy_idx"][idx].astype(np.int64)
    pval = d["policy_p"][idx]
    valid = pidx >= 0
    table = mirror()
    pidx_m = np.where(mir[:, None] & valid, table[np.clip(pidx, 0, None)], pidx)
    rows = np.repeat(np.arange(batch_size)[:, None], pidx.shape[1], axis=1)
    policy = np.zeros((batch_size, NUM_ACTIONS), dtype=np.float32)
    policy[rows[valid], pidx_m[valid]] = pval[valid]
    soft = np.zeros_like(policy)
    soft[rows[valid], pidx_m[valid]] = pval[valid] ** 0.25
    soft /= np.maximum(soft.sum(axis=1, keepdims=True), 1e-9)
    opp = d["opp_action"][idx].astype(np.int64)
    opp = np.where(mir & (opp >= 0), table[np.clip(opp, 0, None)], opp)
    z = d["z"][idx]
    value = (1 - q_mix) * z + q_mix * d["root_q"][idx]
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    return {
        "x": t(x),
        "policy": t(policy),
        "soft_policy": t(soft),
        "opp_action": t(opp, torch.int64),
        "value": t(value),
        "stv": t(d["stv"][idx]),
        "turns_left": t(d["turns_left"][idx]),
        # 255 (a resigned game: reason unknown) is no target.
        "reason": t(np.where(meta[:, 4] == 255, -100, meta[:, 4].astype(np.int64)), torch.int64),
        # A resigned game's turns left count to the resignation, and its
        # final board (and a future board past the resignation) is the
        # board it resigned on: train.losses leaves those targets out.
        "resigned": t(meta[:, 4] == 255, torch.bool),
        "losses": t(d["losses"][idx].astype(np.float32)),
        "future": t(unpack_board(d["future"][idx], mir), torch.int64),
        "final": t(unpack_board(d["final"][idx], mir), torch.int64),
    }
