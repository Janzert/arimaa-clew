"""Clew's AEI engine searches by time when its visits are 0."""

import time

from clew.aei import FALLBACK_VISITS, Aei, centi_rabbits, engine_version, win_rate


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


def test_reserve_only_time_controls_get_time(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    for _ in range(2):
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    a.tc.update(tcmove=0.0, tcreserve=40.0, greserve=40.0, sreserve=40.0)
    assert abs(a.turn_seconds() - (40 * 0.05 - 0.3)) < 1e-9


def test_max_visits_caps_a_search_by_time(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.max_visits = 50
    a.engine.new_game()
    for _ in range(2):
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    a.tc.update(tcmove=30.0, tcreserve=0.0)
    t0 = time.time()
    a.go()
    assert time.time() - t0 < 5
    # A batch can overshoot the turn's 50, then the finishing searches of at
    # most 4 decisions (32 playouts and a batch each).
    assert bestmove(capsys)[1] <= 50 + 32 + 4 * (32 + 32)


def test_setposition_keeps_the_boards_empty_squares(capsys):
    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    board = "rrrrrrrrdhcm chd                     e   E    H MRDRRC H RDCRRRR"
    a.handle(f"setposition g [{board}]\n")
    assert "Error" not in capsys.readouterr().out
    assert a.engine.side_to_move() == "g"
    a.handle("go\n")
    move, playouts = bestmove(capsys)
    assert playouts >= 16 and len(move.split()) >= 1


def test_other_commands_keep_the_loop_going():
    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    assert a.handle("isready\n") and a.handle("\n")


def test_aei_is_answered_before_the_net_is_loaded(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8, lazy=True)
    assert a.handle("aei\n")
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "aeiok" and "id version 0.1.0 [uniform]" in out
    assert a.net is None
    assert a.handle("isready\n")
    assert capsys.readouterr().out.splitlines()[-1] == "readyok"
    assert a.net is not None


def test_scores_match_the_standalone_engine(capsys):
    assert win_rate(0.0) == 0.5 and win_rate(1.0) == 1.0 and win_rate(-1.0) == 0.0
    assert centi_rabbits(0.5) == 0
    assert centi_rabbits(1.0) == 2072 and centi_rabbits(0.0) == -2072
    # A rabbit up, about 58%, is about 100 on the eval bar.
    assert abs(centi_rabbits(0.58) - 97) <= 1
    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    a.engine.new_game()
    a.go()
    out = capsys.readouterr().out.splitlines()
    score = int(next(l for l in out if l.startswith("info score")).split()[2])
    rate = float(next(l for l in out if l.startswith("info winrate")).split()[2])
    assert 0.0 <= rate <= 1.0
    # The win rate is sent to 3 places, the score from the exact chance.
    assert centi_rabbits(rate - 0.0005) <= score <= centi_rabbits(rate + 0.0005)


def test_tcsetup_gives_the_setup_its_minimum():
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    a.tc.update(tcmove=2.0, tcreserve=30.0, greserve=30.0, tcturntime=10.0)
    plain = a.turn_seconds()
    a.tc["tcsetup"] = 60.0
    assert abs(a.turn_seconds() - (60 * 0.85 - 0.3)) < 1e-9, "the turn limit doesn't cut it short"
    a.setup_minimum = 90.0
    assert abs(a.turn_seconds() - (min(90 * 0.85 + 1.5, 90 * 0.85) - 0.3)) < 1e-9, "the option raises it"
    a.setup_minimum = 30.0
    assert abs(a.turn_seconds() - (60 * 0.85 - 0.3)) < 1e-9, "but doesn't lower it"
    a.tc["tcsetup"] = 0.0
    a.setup_minimum = 0.0
    assert a.turn_seconds() == plain


def test_turn_time_follows_tcmax_tcpercent_and_the_hard_limit(capsys):
    """The cases of clew-engine's tests, which share the rule."""
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    for _ in range(2):  # setups, at their own visits
        a.go()
        a.engine.make_move(bestmove(capsys)[0])

    def at(**tc):
        a.tc.clear()
        a.tc.update(tc)
        return a.turn_seconds()

    close = lambda x, y: abs(x - y) < 1e-9
    assert close(at(tcmove=30.0, greserve=50.0, tcmax=60.0), 25.5 + 2.5 - 0.3)
    assert close(at(tcmove=30.0, greserve=60.0, tcmax=60.0), 30.0), "a full reserve uses all the move time"
    assert close(at(tcmove=30.0, greserve=59.0, tcmax=60.0), 29.0)
    assert close(at(tcmove=30.0, greserve=39.8, tcmax=40.0, tcpercent=50.0), 29.6)
    assert close(at(tcmove=30.0, greserve=60.0, tcmax=60.0, moveused=10.0), 20.0)
    assert close(at(tcmove=30.0, greserve=60.0), 25.5 + 3.0 - 0.3), "no cap, no floor"
    assert close(at(tcmove=20.0, greserve=60.0, tcpercent=50.0), 18.5 + 3.0 - 0.3)
    assert close(at(tcmove=20.0, greserve=60.0, tcpercent=0.0), 20.0 + 3.0 - 0.3)
    assert close(at(tcmove=10.0, tcpercent=0.0), 10.0 - 1.3), "the lag margin"
    assert close(at(tcmove=60.0, tcpercent=0.0), 60.0 - 3.0)
    assert close(at(tcmove=10.0, greserve=300.0, tcturntime=12.0, moveused=5.0), 12.0 - 5.0 - 1.3)
    assert close(at(tcmove=2.0, greserve=30.0, tcturntime=10.0), 1.7 + 1.5 - 0.3)
    a.time_factor = 2.0
    assert close(at(tcmove=20.0, greserve=60.0), (17.0 + 3.0) * 2.0 - 0.3), "the time factor"
    assert close(at(tcmove=20.0, greserve=60.0, tcturntime=30.0), 25.5 - 0.3), "within the limits"
    a.time_factor = 5.0
    assert close(at(tcmove=20.0, greserve=60.0), 80.0 - 2.3)
    a.time_factor = 1.0
    a.reserve_share = 0.1
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 + 3.0 - 0.3), "the reserve share"
    a.reserve_share = 0.0
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 - 0.3)
    a.reserve_share = 2.0
    assert close(at(tcmove=2.0, greserve=30.0), 32.0 - 0.5), "within the limits"
    a.reserve_share = 0.05
    a.time_factor = 1.5
    a.reserve_floor = 5.0
    assert close(at(tcmove=10.0, greserve=3.0), 10.0), "the reserve floor: the move time alone"
    assert close(at(tcmove=10.0, greserve=8.0), 13.0), "what's above the floor"
    assert close(at(tcmove=10.0, greserve=20.0), 9.5 * 1.5 - 0.3), "well above it, the plan"
    assert close(at(tcmove=10.0, greserve=3.0, moveused=4.0), 6.0)
    a.reserve_floor = 50.0
    a.time_factor = 1.0
    assert close(at(tcmove=0.0, greserve=40.0), 2.0 - 0.3), "no move time, no floor"
    a.reserve_floor = 0.0
    a.time_factor = 1.5
    assert close(at(tcmove=10.0, greserve=3.0), 13.0 - 1.3), "no floor"
    a.time_factor = 1.0
    a.reserve_share = 0.1
    a.decided_share = 0.0
    side = a.engine.side_to_move()
    other = "s" if side == "g" else "g"
    a.last_value = {side: 0.95}
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 - 0.3), "decided: the decided share"
    a.last_value = {side: -0.95}
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 - 0.3), "decided either way"
    a.last_value = {side: 0.5}
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 + 3.0 - 0.3), "undecided: the usual share"
    a.last_value = {other: 0.95}
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 + 3.0 - 0.3), "the other side's search doesn't count"
    a.decided_share = -1.0
    a.last_value = {side: 0.95}
    assert close(at(tcmove=2.0, greserve=30.0), 1.7 + 3.0 - 0.3), "off by default"


def test_early_stop_and_time_factor_are_options(capsys):
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    a.engine.new_game()
    a.tc.update(tcmove=20.0, greserve=60.0)
    a.time_factor = 3.0
    a.reserve_share = 0.5
    a.reserve_floor = 100.0
    assert abs(a.turn_seconds() - (17.0 + 3.0 - 0.3)) < 1e-9, "not in a setup"
    import io

    a.run(io.StringIO("setoption name time_factor value 2\nsetoption name early_stop value 0.5\nsetoption name reserve_share value 0.1\nsetoption name reserve_floor value 10\nsetoption name decided_share value 0.01\nsetoption name decided_value value 0.95\nquit\n"))
    assert a.time_factor == 2.0 and a.reserve_share == 0.1 and a.reserve_floor == 10.0
    assert a.decided_share == 0.01 and a.decided_value == 0.95


def after_setups(capsys, a):
    a.engine.new_game()
    for _ in range(2):
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    a.go()  # gold's first move, so silver is to move and gold ponders
    gold = bestmove(capsys)[0]
    a.engine.make_move(gold)


def test_pondering_runs_until_a_command_arrives_and_answers_isready(capsys):
    import threading

    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    after_setups(capsys, a)

    def later():
        time.sleep(0.3)
        with a.arrived:
            a.pending.append("isready\n")
        time.sleep(0.3)
        with a.arrived:
            a.pending.append("stop\n")
            a.pending.append("makemove Ee2n\n")

    t = threading.Thread(target=later)
    t.start()
    t0 = time.time()
    a.handle("go ponder\n")
    took = time.time() - t0
    t.join()
    out = capsys.readouterr().out.splitlines()
    assert 0.5 < took < 3
    assert "readyok" in out
    assert not any(l.startswith("bestmove") for l in out)
    pondered = int(next(l for l in out if l.startswith("log pondered")).split()[2])
    assert pondered > 0
    # The stop that ended it is swallowed; the move is left for the loop.
    assert list(a.pending) == ["makemove Ee2n\n"]


def test_pondering_does_nothing_in_a_setup(capsys):
    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    a.engine.new_game()
    a.max_visits = 1000
    a.handle("go ponder\n")
    assert capsys.readouterr().out == ""


def test_run_reads_commands_while_pondering(capsys):
    import io

    a = Aei("uniform", "cpu", visits=16, setup_visits=8)
    after_setups(capsys, a)
    a.run(io.StringIO("go ponder\nisready\nquit\n"))
    out = capsys.readouterr().out.splitlines()
    assert "readyok" in out and not any(l.startswith("bestmove") for l in out)


def test_the_version_names_the_net(tmp_path):
    net = tmp_path / "net-000894-3.001e+17.pt"
    net.write_bytes(b"abc")
    # sha256("abc") starts ba7816bf.
    assert engine_version(str(net)) == "0.1.0 [net-000894-3.001e+17] ba7816bf"
    assert engine_version("uniform") == "0.1.0 [uniform]"


def test_a_pace_plays_at_its_own_time_control(capsys):
    """The cases of clew-engine's pace tests, which share the rule, and a
    paced game's reserve kept across turns."""
    from clew.aei import RESERVE_SHARE, pace_after, paced_seconds

    close = lambda x, y: abs(x - y) < 1e-9
    blitz = {"move": 15.0, "reserve": 150.0, "percent": 100.0, "max": 0.0, "turntime": 150.0}
    game = {"tcmove": 120.0, "greserve": 360.0}
    paced = paced_seconds(game, blitz, 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0)
    assert close(paced, 12.75 + 7.5 - 0.3)
    assert close(paced_seconds(game, blitz, 20.0, "s", 0.0, 1.0, RESERVE_SHARE, 0.0), 12.75 + 1.0 - 0.3)
    capped = dict(game, tcmax=360.0)
    assert close(paced_seconds(capped, blitz, 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), paced), "the game's cap"
    tight = dict(blitz, max=150.0)
    assert close(paced_seconds(game, tight, 150.0, "g", 0.0, 1.0, 0.0, 0.0), 15.0), "the pace's cap"
    assert close(paced_seconds(game, blitz, 150.0, "g", 60.0, 1.0, RESERVE_SHARE, 0.0), 51.0 + 7.5 - 0.3)
    assert close(paced_seconds({}, blitz, 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), paced)
    lightning = {"tcmove": 8.0, "greserve": 8.0}
    slow = dict(blitz, move=120.0, reserve=360.0, turntime=0.0)
    assert close(paced_seconds(lightning, slow, 360.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 6.8 + 0.4 - 0.3)

    assert close(pace_after(150.0, 5.0, blitz, False, 0.0), 160.0)
    assert close(pace_after(150.0, 25.0, blitz, False, 0.0), 140.0)
    assert close(pace_after(4.0, 25.0, blitz, False, 0.0), 0.0)
    half = dict(blitz, percent=50.0, max=155.0)
    assert close(pace_after(150.0, 5.0, half, False, 0.0), 155.0)
    assert close(pace_after(140.0, 5.0, half, False, 0.0), 145.0)
    assert close(pace_after(150.0, 30.0, blitz, True, 60.0), 150.0)
    assert close(pace_after(150.0, 70.0, blitz, True, 60.0), 140.0)

    # Over AEI: a slow game at a fast pace, its reserve kept for each side.
    a = Aei("uniform", "cpu", visits=0, setup_visits=8)
    for line in ("newgame", "setoption name pace_move value 1", "setoption name pace_reserve value 2",
                 "setoption name pace_percent value 0", "setoption name tcmove value 120",
                 "setoption name tcreserve value 360"):
        a.handle(line)
    for _ in range(2):  # setups, at their own visits
        a.go()
        a.engine.make_move(bestmove(capsys)[0])
    assert a.pace_left == {"g": 2.0, "s": 2.0}, "setups bank nothing"
    planned = a.turn_seconds()
    assert close(planned, 1.0 + 0.1 - 0.3), "the pace's plan, not the game's"
    t0 = time.time()
    a.go()
    assert time.time() - t0 < planned + 0.5
    out = capsys.readouterr().out
    assert "log pace:" in out
    assert a.pace_left["g"] <= 2.0 and set(a.pace_left) == {"g", "s"}
    a.handle("setoption name pace_move value 0")
    a.handle("setoption name pace_reserve value 0")
    assert a.pace_left == {} and close(a.turn_seconds(), 102.0 + 18.0 - 0.3), "off again: the game's"


def test_dynamic_c_puct_options_are_accepted(capsys):
    import io

    def play(options):
        a = Aei("uniform", "cpu", visits=400, setup_visits=8)
        a.engine.new_game()
        a.engine.set_position("g", "[rrrrrrrrhdcemcdh                                HDCMECDHRRRRRRRR]")
        a.run(io.StringIO(options + "go\nquit\n"))
        return capsys.readouterr().out

    on = play("setoption name stdev_scale value 0.85\nsetoption name stdev_prior value 0.13\n")
    assert "Error" not in on and "bestmove" in on
    assert "Error" in play("setoption name stdev_prior value 0\n"), "out of range"
