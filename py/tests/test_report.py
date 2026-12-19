"""clew.report on clew.distill directories: one directory's evaluations, and
several compared at their latest common step against the b6c64 control."""

import json

import pytest

from clew import report


def arm(tmp_path, name, blocks, channels, seed, values, steps=30):
    d = tmp_path / name
    d.mkdir()
    cfg = {"net": {"blocks": blocks, "channels": channels, "block": "res"}, "seed": seed,
           "distill": {"steps": steps}}
    (d / "config.json").write_text(json.dumps(cfg))
    with open(d / "eval.jsonl", "w") as f:
        for i, (v, p) in enumerate(values):
            r = {"held": {"value": v, "policy": p, "total": 0.0}, "seen": {"value": v, "policy": p, "total": 0.0},
                 "value_gap": 0.001 * i, "policy_gap": 0.0}
            f.write(json.dumps({"step": 10 * (i + 1), "flops": 1e12 * (i + 1), "raw": r, "ema": r}) + "\n")
    return str(d)


def test_one_distill_dir(tmp_path, capsys):
    d = arm(tmp_path, "e6s-b6c96", 6, 96, 1, [(0.30, 2.1), (0.25, 2.0)])
    report.main([d])
    out = capsys.readouterr().out
    assert "b6c96, seed 1, 30 steps" in out
    assert "    20  66.7%" in out and "0.2500  2.0000" in out


def test_compare_at_the_latest_common_step(tmp_path, capsys):
    wide = arm(tmp_path, "e6s-b6c96", 6, 96, 1, [(0.30, 2.1), (0.24, 1.95), (0.23, 1.90)])
    c1 = arm(tmp_path, "e6s-b6c64-s1", 6, 64, 1, [(0.31, 2.2), (0.26, 2.00)])
    c2 = arm(tmp_path, "e6s-b6c64-s2", 6, 64, 2, [(0.31, 2.2), (0.27, 2.02)])
    report.main([wide, c1, c2])
    out = capsys.readouterr().out
    assert "at step 20" in out
    assert "spread value 0.0100, policy 0.0200" in out
    # 0.24 - 0.265 = -0.025 and 1.95 - 2.01 = -0.06: beyond both spreads.
    assert "value -0.0250  policy -0.0600" in out and "both: yes" in out


def test_compare_with_one_control_and_none(tmp_path, capsys):
    wide = arm(tmp_path, "a", 6, 96, 1, [(0.30, 2.1)])
    c1 = arm(tmp_path, "c", 6, 64, 1, [(0.31, 2.2)])
    report.main([wide, c1])
    out = capsys.readouterr().out
    assert "1 seed, no spread yet" in out and "both:" not in out
    report.main([wide, arm(tmp_path, "b", 8, 96, 1, [])])
    assert "no step that every directory has evaluated yet" in capsys.readouterr().out


def test_not_a_distill_dir(tmp_path):
    with pytest.raises(SystemExit):
        report.main([str(tmp_path)])


def test_several_skip_what_isnt_a_distill_dir(tmp_path, capsys):
    wide = arm(tmp_path, "e6s-b6c96", 6, 96, 1, [(0.30, 2.1)])
    c1 = arm(tmp_path, "e6s-b6c64-s1", 6, 64, 1, [(0.31, 2.2)])
    log = tmp_path / "e6s-b6c96.log"
    log.write_text("a log\n")
    report.main([wide, str(log), c1])
    cap = capsys.readouterr()
    assert "skipped" in cap.err and "e6s-b6c96.log" in cap.err
    assert "at step 10" in cap.out
    # One directory left: its own report.
    report.main([wide, str(log)])
    assert "b6c96, seed 1, 30 steps" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        report.main([str(log), str(tmp_path / "missing")])


def test_ledger_counts_the_workers_games_with_the_runs_own(tmp_path, capsys):
    base = {"flops": 1e18, "evals_per_s": 100.0, "loss": {"policy": 1.0}, "pass_after_one": 0.0}
    rows = [
        dict(base, generation=1, samples=1000, games_this_gen=10, mean_turns=80, results=[4, 0, 0, 0], resigned=6),
        # Worker shards alone: the run's own games are none (games_this_gen says 1).
        dict(base, generation=2, samples=1500, games_this_gen=1, mean_turns=0, results=[0, 0, 0, 0], resigned=0,
             remote={"samples": 500, "games": 5, "turns": 300, "results": [2, 1, 0, 0], "resigned": 2}),
        # Half and half.
        dict(base, generation=3, samples=2500, games_this_gen=4, mean_turns=100, results=[2, 0, 0, 0], resigned=2,
             remote={"samples": 500, "games": 4, "turns": 200, "results": [1, 0, 0, 0], "resigned": 3}),
    ]
    with open(tmp_path / "ledger.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    report.ledger_report(str(tmp_path), 1)
    lines = capsys.readouterr().out.splitlines()[1:]
    assert lines[0].split()[3:6] == ["10", "80", "4/0/0/0/6"] and "  0%" in lines[0]
    assert lines[1].split()[3:6] == ["5", "60", "2/1/0/0/2"] and "100%" in lines[1]
    assert lines[2].split()[3:6] == ["8", "75", "3/0/0/0/5"] and " 50%" in lines[2]


def test_ledger_warns_of_a_pass_collapse_anywhere_in_the_run(tmp_path, capsys):
    base = {"flops": 1e18, "evals_per_s": 1.0, "games_this_gen": 1, "mean_turns": 1, "results": [1, 0, 0, 0],
            "resigned": 0, "loss": {}}
    passes = [0.0, 0.8, 0.9, 0.75, 0.1, 0.8, 0.8, 0.0, 0.9, 0.95, 0.99]  # 2-4, and 9-11 (the end)
    with open(tmp_path / "ledger.jsonl", "w") as f:
        for g, p in enumerate(passes, 1):
            f.write(json.dumps(dict(base, generation=g, samples=100 * g, pass_after_one=p)) + "\n")
    report.ledger_report(str(tmp_path), 5)  # the lines shown skip most of them
    out = capsys.readouterr().out
    assert "pass1" not in out.splitlines()[0]
    warn = [x for x in out.splitlines() if x.startswith("WARNING")]
    assert len(warn) == 2 and "generations 2-4" in warn[0] and "75%+" in warn[0] and "generations 9-11" in warn[1]
