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
