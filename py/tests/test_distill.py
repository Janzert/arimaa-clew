"""clew.distill trains on another run's records, and clew.run --init starts a
run from its net with those records as the first window."""

import json
import os

import torch

from clew import distill, run
from clew.data import save_shard
from clew.match import load

from test_pipeline import records

TINY = {
    "net": {"blocks": 1, "channels": 8, "head_channels": 4, "value_hidden": 8, "gpool_channels": 4},
    "selfplay": {"games": 4, "full_visits": 8, "fast_visits": 4, "turn_cap": 40, "max_nodes": 200},
    "train": {"batch": 16, "shard_samples": 60, "min_samples": 60},
}


def source_run(tmp_path, shards=6):
    """A fake source run: shards 000003.. and a ledger with its sample count."""
    src = tmp_path / "src"
    (src / "shards").mkdir(parents=True)
    r = records(n_games=10, seed=7)
    n = len(r["z"])
    per = n // shards
    total = 0
    for i in range(shards):
        part = {k: v[i * per:(i + 1) * per] for k, v in r.items()}
        save_shard(str(src / "shards" / f"{i + 3:06d}.npz"), part)
        total += per
    (src / "shards" / "000099.tmp.npz").write_bytes(b"half-written")
    with open(src / "ledger.jsonl", "w") as f:
        f.write(json.dumps({"generation": shards, "samples": total + 1000}) + "\n")
    return src, per


def test_distill_trains_holds_out_the_newest_shards_and_saves_a_net(tmp_path):
    src, per = source_run(tmp_path)
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    out = tmp_path / "out"
    distill.main([str(out), "--shards", str(src / "shards"), "--config", str(cfg), "--hold-out", "2",
                  "--passes", "2", "--eval-every", "5", "--eval-samples", "32", "--seed", "3"])
    saved = json.loads((out / "config.json").read_text())
    d = saved["distill"]
    assert d["held_out"] == ["000007.npz", "000008.npz"]
    assert d["source_samples"] == 6 * per + 1000 and d["last_shard"] == "000006.npz"
    assert d["window"] <= 4 * per and d["steps"] == int(2 * d["window"] / 16)
    assert saved["seed"] == 3 and saved["net"]["channels"] == 8
    lines = [json.loads(x) for x in (out / "eval.jsonl").read_text().splitlines()]
    assert lines[-1]["step"] == d["steps"]
    for name in ("raw", "ema"):
        r = lines[-1][name]
        assert abs(r["value_gap"] - (r["held"]["value"] - r["seen"]["value"])) < 1e-9
    net = load(str(out / "net-final.pt"), "cpu")
    assert net.cfg.channels == 8
    st = torch.load(out / "state.pt", weights_only=False)
    assert st["st"]["step"] == d["steps"] and st["st"]["distill_flops"] > 0
    # Run again: it has finished, and resumes to nothing new.
    distill.main([str(out), "--shards", str(src / "shards"), "--passes", "2"])
    assert len((out / "eval.jsonl").read_text().splitlines()) == len(lines)


def test_run_init_starts_from_the_net_and_the_other_runs_window(tmp_path):
    src, per = source_run(tmp_path)
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    out = tmp_path / "distilled"
    distill.main([str(out), "--shards", str(src / "shards"), "--config", str(cfg), "--passes", "1",
                  "--eval-every", "1000", "--eval-samples", "16"])
    dst = torch.load(out / "state.pt", weights_only=False)
    rd = tmp_path / "grown"
    run.main([str(rd), "--config", str(cfg), "--init", str(out / "state.pt"), "--shards", str(src / "shards"),
              "--init-flops", "1e12", "--max-flops", "1"])
    shards = sorted(os.listdir(rd / "shards"))
    assert shards[:6] == [f"{i:06d}.npz" for i in range(3, 9)] and "000099.tmp.npz" not in shards
    assert os.path.islink(rd / "shards" / "000003.npz")
    assert shards[6:] == ["000009.npz"]  # the first new generation sorts after the linked ones
    c = json.loads((rd / "config.json").read_text())
    assert c["init"]["samples"] == 6 * per + 1000 and c["init"]["first_generation"] == 9
    assert c["init"]["init_flops"] == 1e12 + dst["st"]["distill_flops"]
    entry = json.loads((rd / "ledger.jsonl").read_text().splitlines()[0])
    assert entry["init_flops"] == c["init"]["init_flops"]
    assert entry["flops"] > entry["init_flops"] and entry["samples"] > 6 * per + 1000
    st = torch.load(rd / "state.pt", weights_only=False)
    assert st["st"]["generation"] == 10
    assert st["st"]["train_samples"] > dst["st"]["train_samples"] > 0
    # Resuming ignores --init.
    run.main([str(rd), "--init", str(out / "state.pt"), "--shards", str(src / "shards"), "--max-flops", "1"])
    assert json.loads((rd / "config.json").read_text())["init"] == c["init"]


def test_run_init_refuses_a_different_net(tmp_path):
    src, _ = source_run(tmp_path)
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    out = tmp_path / "distilled"
    distill.main([str(out), "--shards", str(src / "shards"), "--config", str(cfg), "--passes", "0.5",
                  "--eval-samples", "16"])
    other = dict(TINY, net=dict(TINY["net"], channels=16))
    cfg2 = tmp_path / "wide.json"
    cfg2.write_text(json.dumps(other))
    try:
        run.main([str(tmp_path / "r"), "--config", str(cfg2), "--init", str(out / "state.pt")])
    except SystemExit as e:
        assert "differs" in str(e)
    else:
        raise AssertionError("a different net was accepted")
