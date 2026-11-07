"""Self-play records on disk, the replay window, and training batches.

Records come from ``SelfPlay.take_records()`` as a dict of arrays and are
saved as compressed ``.npz`` shards. Training samples the newest shards
(KataGo's growing window), weighted by each record's surprise weight, with
a random east-west mirror per sample.
"""

import os
import glob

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


def _concat(parts):
    out = {}
    for k in FIELDS:
        arrs = [p[k] for p in parts]
        if k in ("policy_idx", "policy_p"):
            width = max(a.shape[1] for a in arrs)
            fill = -1 if k == "policy_idx" else 0
            arrs = [np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=fill) for a in arrs]
        out[k] = np.concatenate(arrs)
    return out


class Window:
    """The newest shards in a directory, up to the window size."""

    def __init__(self, shard_dir):
        self.dir = shard_dir
        self.cache = {}

    def load(self, total_samples, surprise=True):
        files = sorted(glob.glob(os.path.join(self.dir, "*.npz")))
        want = window_size(total_samples)
        chosen, n = [], 0
        for f in reversed(files):
            if f not in self.cache:
                with np.load(f) as z:
                    self.cache[f] = {k: z[k] for k in FIELDS}
            chosen.append(f)
            n += len(self.cache[f]["z"])
            if n >= want:
                break
        for f in list(self.cache):
            if f not in chosen:
                del self.cache[f]
        self.data = _concat([self.cache[f] for f in reversed(chosen)]) if chosen else None
        self.size = n
        if self.data is not None:
            # Surprise weighting (KataGo), or uniform sampling.
            w = self.data["weight"].astype(np.float64) if surprise else np.ones(n)
            self.probs = w / w.sum()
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
        "reason": t(meta[:, 4].astype(np.int64), torch.int64),
        "losses": t(d["losses"][idx].astype(np.float32)),
        "future": t(unpack_board(d["future"][idx], mir), torch.int64),
        "final": t(unpack_board(d["final"][idx], mir), torch.int64),
    }
