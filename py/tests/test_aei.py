"""Clew's AEI engine searches by time when its visits are 0."""

import time

from clew.aei import FALLBACK_VISITS, Aei


def bestmove(capsys):
    out = capsys.readouterr().out.splitlines()
    playouts = int(next(l for l in out if l.startswith("log playouts")).split()[2].rstrip(","))
    return next(l for l in out if l.startswith("bestmove"))[len("bestmove "):], playouts


def test_visits_zero_uses_the_turns_time(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    for _ in range(2):  # setups, at their own visits
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    a.tc.update(tcmove=1.0, tcreserve=0.0)
    budget = a.turn_seconds()
    t0 = time.time()
    a.go()
    took = time.time() - t0
    _, playouts = bestmove(capsys)
    assert 0.8 * budget <= took <= budget + 0.5
    assert playouts > 0


def test_visits_zero_without_a_clock_falls_back_to_a_visit_count(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    for _ in range(2):
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    a.go()
    assert bestmove(capsys)[1] >= FALLBACK_VISITS
