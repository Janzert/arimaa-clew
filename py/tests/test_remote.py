"""Self-play on other machines: clew.run --remote publishes its net and takes
workers' shards into its generations, counting their compute, and
clew.worker plays with the published net and sends shards back."""

import json
import os

import numpy as np
import torch

from clew import remote, run, worker
from clew.data import FIELDS
from clew.model import Net, NetConfig, count_flops

from test_distill import TINY
from test_pipeline import records


def tiny_cfg():
    cfg = run.merge(run.DEFAULTS, TINY)
    cfg["net"]["in_planes"] = run.NUM_PLANES
    return cfg


def worker_shard(path, n_games=4, seed=5, **meta):
    recs = records(n_games=n_games, seed=seed)
    m = {k: 1 for k in remote.STATS}
    m.update(evals=1000, games=n_games, results=[n_games, 0, 0, 0], name="w1", generation=3,
             generation_start=2, net=tiny_cfg()["net"], samples=len(recs["z"]))
    m.update(meta)
    remote.save_worker_shard(str(path), recs, m)
    return len(recs["z"])


def test_incoming_takes_oldest_first_up_to_what_is_wanted_and_sets_aside_the_rest(tmp_path):
    inc = remote.Incoming(str(tmp_path), tiny_cfg()["net"], max_lag=2)
    d = tmp_path / "incoming"
    a = worker_shard(d / "a.npz")
    b = worker_shard(d / "b.npz", seed=6, name="w2")
    worker_shard(d / "old.npz", generation=0)  # 3 behind generation 3 > max lag 2
    wrong = dict(tiny_cfg()["net"], channels=16)
    worker_shard(d / "wide.npz", net=wrong)
    (d / "junk.npz").write_bytes(b"not a zip")
    (d / ".c.npz.part").write_bytes(b"still arriving")
    t = 1_000_000
    for i, name in enumerate(["old", "wide", "junk", "a", "b"]):
        os.utime(d / f"{name}.npz", (t + i, t + i))
    got = inc.take(generation=3, want=1)  # one shard covers it; b waits
    assert [os.path.basename(p) for _, _, p in got] == ["a.npz"]
    assert inc.set_aside == {"bad": 2, "stale": 1}
    assert sorted(os.listdir(d / "stale")) == ["old.npz"] and sorted(os.listdir(d / "bad")) == ["junk.npz", "wide.npz"]
    s = remote.summarize(got, 3, inc.set_aside)
    assert s["samples"] == a and s["evals"] == 1000 and s["workers"] == {"w1": a} and s["max_lag"] == 1
    assert s["check_results"] == [0, 0, 0, 0]  # a worker from before the check counters
    assert inc.take(generation=3, want=1)[0][1]["name"] == "w2"  # a taken shard isn't taken again
    remote.Incoming.done(got)
    assert sorted(os.listdir(d)) == [".c.npz.part", ".taken", "bad", "stale"]
    assert os.listdir(d / ".taken") == ["3"]  # b, taken just now
    # A run that stops now and starts again gets b back (its generation's
    # shard wasn't saved); a shard of a saved generation is deleted.
    (tmp_path / "shards").mkdir()
    (tmp_path / "shards" / "000002.npz").write_bytes(b"")
    (d / ".taken" / "2").mkdir()
    worker_shard(d / ".taken" / "2" / "saved.npz")
    inc = remote.Incoming(str(tmp_path), tiny_cfg()["net"], max_lag=2)
    assert not os.path.exists(d / ".taken")
    got = inc.take(generation=3, want=10 ** 6)
    assert [m["name"] for _, m, _ in got] == ["w2"] and len(got[0][0]["z"]) == b
    assert inc.set_aside == {"bad": 0, "stale": 0}


def test_summarize_adds_the_check_counters_by_reason(tmp_path):
    inc = remote.Incoming(str(tmp_path), tiny_cfg()["net"], max_lag=2)
    d = tmp_path / "incoming"
    worker_shard(d / "a.npz", check_results=[3, 1, 0, 1], check_wrong_results=[0, 0, 0, 1])
    worker_shard(d / "b.npz", seed=6, check_results=[2, 0, 1, 0], check_wrong_results=[1, 0, 0, 0])
    worker_shard(d / "old.npz", seed=7)  # no check counters: counts as zeros
    s = remote.summarize(inc.take(generation=3, want=10 ** 6), 3, inc.set_aside)
    assert s["shards"] == 3 and inc.set_aside == {"bad": 0, "stale": 0}
    assert s["check_results"] == [5, 1, 1, 1] and s["check_wrong_results"] == [1, 0, 0, 1]


def test_run_takes_a_worker_shard_into_its_generation_and_counts_its_compute(tmp_path):
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    (rd / "incoming").mkdir(parents=True)
    n = worker_shard(rd / "incoming" / "w1-1.npz", generation=0, generation_start=0)
    assert n >= TINY["train"]["shard_samples"]  # enough that the run plays nothing itself
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    assert os.listdir(rd / "incoming") == []
    entry = json.loads((rd / "ledger.jsonl").read_text().splitlines()[0])
    infer = count_flops(Net(NetConfig(**tiny_cfg()["net"])), aux=False)
    r = entry["remote"]
    assert r["samples"] == n and r["shards"] == 1 and r["workers"] == {"w1": n}
    assert entry["samples"] == n and entry["games_this_gen"] == 1  # max(1, local games: none)
    assert entry["selfplay_flops"] == 1000 * infer
    with np.load(rd / "shards" / "000000.npz") as z:
        assert len(z["z"]) == n and set(z.files) == set(FIELDS)
    info = json.loads((rd / "play" / "net.json").read_text())
    assert info["generation"] == 1 and info["flops"] == entry["flops"]
    saved = torch.load(rd / "play" / "net.pt", weights_only=False)
    assert saved["generation"] == 1 and saved["cfg"]["net"]["channels"] == 8
    assert all(v.device.type == "cpu" for v in saved["model"].values())
    st = torch.load(rd / "state.pt", weights_only=False)["st"]
    assert st["remote_samples"] == n and st["remote_evals"] == 1000


def test_worker_plays_the_published_net_and_its_shards_go_into_the_run(tmp_path):
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    wd = tmp_path / "work"
    worker.main([str(wd), "--run", str(rd), "--name", "t", "--threads", "1", "--games", "4",
                 "--shard-samples", "30", "--check", "1", "--max-hours", str(8 / 3600)])
    sent = sorted(os.listdir(rd / "incoming"))
    assert sent and all(f.startswith("t-") and f.endswith(".npz") for f in sent)
    assert os.listdir(wd / "outbox") == []
    metas = [remote.load_worker_shard(str(rd / "incoming" / f))[1] for f in sent]
    assert all(m["generation"] == 1 and m["net"] == json.loads((rd / "config.json").read_text())["net"]
               for m in metas)
    assert all(m["samples"] >= 30 for m in metas[:-1]) and sum(m["evals"] for m in metas) > 0
    assert all(len(m[k]) == 4 for m in metas for k in remote.ARRAYS)
    run.main([str(rd), "--remote", "--max-flops", "1"])
    entry = json.loads((rd / "ledger.jsonl").read_text().splitlines()[-1])
    assert entry["remote"]["workers"]["t"] > 0 and entry["remote"]["set_aside"] == {"bad": 0, "stale": 0}
    assert all(len(e[k]) == 4 for e in (entry, entry["remote"]) for k in ("check_results", "check_wrong_results"))


def test_pause_file_holds_the_worker(tmp_path):
    class A:
        pause_file = str(tmp_path / "pause")
        pause_cmd = None
    assert not worker.paused(A)
    (tmp_path / "pause").write_text("")
    assert worker.paused(A)
    A.pause_file, A.pause_cmd = None, "exit 0"
    assert worker.paused(A)
    A.pause_cmd = "exit 3"
    assert not worker.paused(A)


def test_run_specs_tell_a_host_from_a_windows_drive():
    assert isinstance(worker.open_run("host:/home/x/run"), worker.SshRun)
    assert isinstance(worker.open_run(r"D:\runs\r026"), worker.LocalRun)
    assert isinstance(worker.open_run("/home/x/run"), worker.LocalRun)


def test_worker_runs_its_hooks_and_stops_on_the_stop_file(tmp_path):
    import sys
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    py = f'"{sys.executable}" -c'
    mark = lambda name: f"{py} \"open(r'{tmp_path / name}', 'a').write('x')\""  # noqa: E731
    stop = tmp_path / "stop"
    # The play hook asks it to stop at once: it plays one batch, then stops
    # cleanly with the idle hook, well before its hour is up.
    t0 = __import__("time").time()
    worker.main([str(tmp_path / "work"), "--run", str(rd), "--name", "h", "--threads", "1", "--games", "4",
                 "--check", "1", "--max-hours", "1", "--stop-file", str(stop),
                 "--play-cmd", f"{py} \"open(r'{stop}', 'w')\" && {mark('played')}",
                 "--idle-cmd", mark("idled")])
    assert __import__("time").time() - t0 < 60
    assert (tmp_path / "played").read_text() == "x" and (tmp_path / "idled").read_text() == "x"


def test_worker_on_a_gpu_plays_with_cuda_graphs(tmp_path):
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    worker.main([str(tmp_path / "work"), "--run", str(rd), "--name", "g", "--device", "cuda", "--games", "4",
                 "--shard-samples", "30", "--check", "1", "--max-hours", str(6 / 3600)])
    metas = [remote.load_worker_shard(str(rd / "incoming" / f))[1] for f in sorted(os.listdir(rd / "incoming"))]
    assert metas and all(m["device"] == "cuda" for m in metas) and sum(m["samples"] for m in metas) > 0


def test_a_shard_arriving_during_self_play_counts_once(tmp_path, monkeypatch):
    """The run looks for shards every few seconds: a shard taken early must
    not be taken again by the later looks of the same generation."""
    cfg = tmp_path / "tiny.json"
    big = dict(TINY, train=dict(TINY["train"], shard_samples=400, min_samples=400))
    cfg.write_text(json.dumps(big))
    rd = tmp_path / "run"
    (rd / "incoming").mkdir(parents=True)
    n = worker_shard(rd / "incoming" / "w1-1.npz", generation=0, generation_start=0)
    real = run.generate
    monkeypatch.setattr(run, "generate", lambda *a, **k: real(*a, **dict(k, take_every=0.0)))
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    r = json.loads((rd / "ledger.jsonl").read_text().splitlines()[0])["remote"]
    assert r["shards"] == 1 and r["samples"] == n and r["evals"] == 1000
    assert not os.path.exists(rd / "incoming" / ".taken" / "0")


def test_worker_waits_out_a_pause_before_starting(tmp_path):
    import sys
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    stop = tmp_path / "stop"
    py = f'"{sys.executable}" -c'
    # Paused from the start; the pause command asks it to stop: it never plays.
    worker.main([str(tmp_path / "work"), "--run", str(rd), "--name", "p", "--threads", "1", "--games", "4",
                 "--check", "0.2", "--max-hours", "1", "--stop-file", str(stop),
                 "--pause-cmd", f"{py} \"open(r'{stop}', 'w')\"",
                 "--play-cmd", f"{py} \"open(r'{tmp_path / 'played'}', 'w')\""])
    assert not (tmp_path / "played").exists() and not os.listdir(rd / "incoming")


def test_worker_holds_once_far_ahead_of_the_run_until_a_newer_net(tmp_path):
    """With the run stopped, a worker writes --max-ahead samples with its net
    and then waits (idle hook run) until the run publishes a newer net."""
    import sys
    import threading
    cfg = tmp_path / "tiny.json"
    cfg.write_text(json.dumps(TINY))
    rd = tmp_path / "run"
    run.main([str(rd), "--config", str(cfg), "--remote", "--max-flops", "1"])
    saved = torch.load(rd / "play" / "net.pt", weights_only=False)
    net = Net(NetConfig(**saved["cfg"]["net"]))
    net.load_state_dict(saved["model"])
    # The run "goes on" after a few seconds: a newer net appears.
    later = threading.Timer(4.0, remote.publish_net, (str(rd), net, saved["cfg"], 2, 1e9))
    later.start()
    py = f'"{sys.executable}" -c'
    worker.main([str(tmp_path / "work"), "--run", str(rd), "--name", "a", "--threads", "1", "--games", "4",
                 "--shard-samples", "30", "--max-ahead", "30", "--check", "0.3", "--max-hours", str(9 / 3600),
                 "--idle-cmd", f"{py} \"open(r'{tmp_path / 'idled'}', 'a').write('x')\""])
    later.join()
    metas = sorted((remote.load_worker_shard(str(rd / "incoming" / f))[1]
                    for f in os.listdir(rd / "incoming")), key=lambda m: m["time"])
    gens = [m["generation"] for m in metas]
    # One shard with net 1 (then held: the cap is one shard), the rest with net 2.
    assert gens[0] == 1 and gens.count(1) == 1 and 2 in gens
    assert len((tmp_path / "idled").read_text()) >= 2  # at the hold and at the end
