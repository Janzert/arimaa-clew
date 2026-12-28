"""Clew as an AEI engine.

    python -m clew.aei --net NET.pt [--visits 1600] [--device cuda]

Options over AEI (``setoption name X value Y``): ``visits`` (playouts a
turn, or a decision with ``whole_turn`` 0; 0 searches by time alone),
``max_visits`` (the cap on those playouts when searching by time, which
bounds the tree's memory: about 0.5 KB a playout, so the default 8M is ~4
GB), ``setup_visits`` (a placement's, or the setup's with ``whole_setup``),
``batch``
(positions per network call, with virtual loss; 32 by default),
``turns_slope`` (the turns-left utility: what the search adds to a won
position's value for each turn sooner the game should end, so a won game is
finished and not sat on; 0.01 by default, 0 for off), ``setup_temp`` (sample
each setup decision from the search's visits at this temperature, from a
random seed, so play tests at fixed visits don't repeat one game; 0.3 by
default, 0 plays the most visited), ``move_temp`` (the same for each step
of a move, from the priors when the step's search visited nothing; 0, the
default, plays the most visited), ``whole_turn`` (1, the default,
searches a move's whole turn from one root and plays the most visited
path; 0 searches a decision at a time, each with ``visits``),
``whole_setup`` (1, the default, does the same for a setup,
``setup_visits`` in all, 65536 by default, and each placement sampled at
``setup_temp``; 0 searches each placement with ``setup_visits``), and the
standard time-control options, which set each turn's time: with visits a
cap, with visits 0 the budget. A setup's move time is at least AEI's
``tcsetup`` (60 on arimaa.com, whose setups get at least a minute), or
``setup_minimum`` (seconds, 0 by default) if that's more, for controllers
that don't send ``tcsetup``. A setup stops at its time too, or at
``setup_visits``. ``early_stop`` (0, the default, is off) stops a timed
move's search once its turn couldn't change in that share of the
playouts its time allows (1 only when it can't change at all), and
``time_factor`` (1 by default) multiplies a move's planned time, to spend
what that saves; the turn's limits still hold. ``reserve_share`` (0.05
by default) is the share of the reserve a move plans to spend (before
``time_factor``). ``reserve_floor`` (seconds, 0 by default) is reserve a
move plans to keep, for lag the engine can't see (a server's slow sends);
with no move time it does nothing. ``decided_share`` (off by default, -1)
is the share a move plans instead once the game looks decided: when the
engine's last search for this side ended at a value of at least
``decided_value`` (0.9 by default) either way. Setups keep all of these at
their defaults.
``c_puct`` (1.1) is the exploration constant, which KataGo's dynamic cPUCT
varies: ``stdev_scale`` (0.85 by default, 0 for off) is how far to scale it
by the spread of a node's playouts against ``stdev_prior`` (0.13), mixed in
as ``stdev_prior_weight`` playouts (2); ``c_puct_log`` (0, the default, is
off) is its growth with the log of a node's playouts, on the scale of
``c_puct_base`` (500).
A pace (``pace_move``, ``pace_reserve``, ``pace_percent``, 100 by default,
``pace_max`` and ``pace_turntime``, in seconds, as ``tcmove`` and the rest,
0 for none) plays a game as if at a faster time control than its own: with
move time or reserve, each side keeps a reserve of its own under the pace,
from ``pace_reserve`` at ``newgame`` or ``setposition``, changed after each
of its turns by arimaa.com's rules from the turn's time (``moveused`` at
``go`` and the search's own), and a turn takes the shorter of its plans
under the pace and under the game's time control. The game's own
``tcmax`` is then left alone: its reserve may grow past the cap. Setups
keep ``tcsetup`` and ``setup_minimum``, as at that time control.
With visits 0 and no time control, a turn gets ``FALLBACK_VISITS``. Searches stop at their own deadline;
``stop`` is accepted and ignored.

``go ponder`` searches the opponent's turn, up to ``max_visits``, in the
tree the next ``go`` starts from, until any command but ``isready`` (which
is answered while pondering) arrives; it sends no ``bestmove``, and a
``stop`` that ends it is swallowed. It does nothing in a setup.

Scores, as the standalone engine (``clew-engine``) sends them: ``info
winrate`` is the mover's chance of winning, (value + 1) / 2, and ``info
score`` the same chance in centi-rabbits, 300 ln(p / (1 - p)) (Howdah's eval
bar's scale, where a rabbit up is about 58%), with p kept within 0.1% and
99.9%.

Run as a program it answers ``aei`` at once and only then imports PyTorch and
loads the net (several seconds on a cold start), on the next command:
controllers allow only a few seconds for ``aeiok`` but more for ``readyok``.
"""

import argparse
import collections
import hashlib
import math
import os
import sys
import threading
import time

from . import Engine
from . import devflops

TIME_OPTIONS = {
    "tcmove", "tcreserve", "tcpercent", "tcmax", "tctotal", "tcturns", "tcturntime", "tcsetup",
    "greserve", "sreserve", "gused", "sused", "lastmoveused", "moveused",
}


# Clew's version, the start of ``id version``.
VERSION = "0.1.0"
# A decision's playouts when searching by time, at most (memory, not time).
MAX_VISITS = 8_000_000
FALLBACK_VISITS = 3200
# The share of the reserve a move plans to spend, unless ``reserve_share``
# says otherwise (as in clew-engine).
RESERVE_SHARE = 0.05
# How far from even the last search's value must be for ``decided_share``
# to apply, unless ``decided_value`` says otherwise (as in clew-engine).
DECIDED_VALUE = 0.9


def planned_share(share, decided, threshold, value):
    """The share of the reserve a move plans: ``decided`` (when 0 or more)
    once ``value``, this side's last search's, is at least ``threshold``
    from even either way, else ``share`` (also with no search yet). As
    ``planned_share`` in clew-engine."""
    if value is not None and decided >= 0 and abs(value) >= threshold:
        return decided
    return share


def engine_version(net_path):
    """``id version``: Clew's version, the net file's stem in brackets and
    the first 8 hex digits of its sha256 (as in docs/NETS.md's Files
    table), so results from different nets are told apart, even nets whose
    files share a name: ``0.1.0 [net-000894-3.001e+17] 8026739b``. A net
    that isn't a file (``uniform``) gives no digits. As ``engine_version``
    in clew-engine, which names an ONNX net by its ``clew_label``."""
    label = " ".join(os.path.splitext(os.path.basename(net_path))[0].split()).replace("[", "").replace("]", "")
    if not os.path.isfile(net_path):
        return f"{VERSION} [{label}]"
    h = hashlib.sha256()
    with open(net_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{VERSION} [{label}] {h.hexdigest()[:8]}"


def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def win_rate(value):
    """The mover's chance of winning for a value in [-1, 1]."""
    return min(max((value + 1) / 2, 0.0), 1.0)


def centi_rabbits(p):
    """A chance of winning in centi-rabbits, on Howdah's eval bar's scale: a
    logistic, 300 a factor of e in the odds, the chance kept within 0.1% and
    99.9% (about +-2072)."""
    p = min(max(p, 0.001), 0.999)
    return int(round(300 * math.log(p / (1 - p))))


def say_value(value):
    """A value as ``info score`` and ``info winrate``."""
    p = win_rate(value)
    say(f"info score {centi_rabbits(p)}")
    say(f"info winrate {p:.3f}")


def turn_seconds(tc, side, setup, factor, share, floor):
    """A turn's time from the time-control options ``tc``, for ``side``
    (``g`` or ``s``), with ``setup`` the least move time this turn gets (0
    unless it's a setup), or 0 with no time control.

    The plan is 85% of the move time and ``share`` of the reserve
    (``reserve_share``, 5% by default), times ``factor`` (``time_factor``),
    both at their defaults in a setup (setups don't stop early). Less of the
    move time is held back as ``tcpercent`` falls, since only that share
    of what's left is banked: at 0 the plan is all of it. A time control
    with no time a move (reserve only, such as 0s/40s) still gets its
    share of the reserve. A setup's move time is at least ``tcsetup``
    (or ``setup_minimum``, if more), which a turn time limit doesn't cut
    short. Out of a setup, with ``reserve_floor`` above 0 and move time,
    a move plans to leave at least that much reserve (once the reserve is
    under it, no more than its move time). Out of a setup, when what's
    left would overflow ``tcmax``, the turn uses at least enough that it
    doesn't. The turn never goes
    past the most it can take (move time and reserve, and the turn
    limit), less a margin for lag. As ``turn_seconds`` in clew-engine."""
    move_time = tc.get("tcmove", 0.0)
    reserve = tc.get("greserve" if side == "g" else "sreserve", tc.get("tcreserve", 0.0))
    if move_time <= 0 and reserve <= 0:
        return 0.0
    banked = min(max(tc.get("tcpercent", 100.0) / 100.0, 0.0), 1.0)
    move = max(move_time, setup)
    used = tc.get("moveused", 0.0)
    budget = (move * (1.0 - 0.15 * banked) + reserve * share) * factor - used
    turntime = tc.get("tcturntime", 0.0)
    if turntime > 0:
        budget = min(budget, max(turntime, setup) * 0.85)
    budget -= 0.3
    # Out of a setup, with move time, keep ``floor`` seconds of the
    # reserve back for lag the engine can't see: plan no more of the
    # reserve than what's above it.
    if setup <= 0 and move_time > 0 and floor > 0:
        budget = min(budget, move_time + max(reserve - floor, 0.0) - used)
    # Unused setup time is never banked, so only a move can overflow.
    reserve_max = tc.get("tcmax", 0.0)
    if setup <= 0 and reserve_max > 0 and banked > 0:
        budget = max(budget, move_time - (reserve_max - reserve) / banked - used)
    limit = move + reserve
    if turntime > 0:
        limit = min(limit, max(turntime, setup))
    lag = 0.3 + min(0.1 * move, 2.7)
    return max(min(budget, limit - used - lag), 0.1)


EXPLORATION_OPTIONS = ("c_puct", "c_puct_log", "c_puct_base", "stdev_scale", "stdev_prior", "stdev_prior_weight")
PACE_OPTIONS = {"pace_move": "move", "pace_reserve": "reserve", "pace_percent": "percent",
                "pace_max": "max", "pace_turntime": "turntime"}


def no_pace():
    return {"move": 0.0, "reserve": 0.0, "percent": 100.0, "max": 0.0, "turntime": 0.0}


def pace_on(pace):
    """A pace is on when it has move time or reserve."""
    return pace["move"] > 0 or pace["reserve"] > 0


def paced_tc(tc, pace, side, left):
    """The time-control options for a turn under ``pace``: ``tc``'s setup
    minimum and time used this turn, with the pace's time control and
    ``left`` as ``side``'s reserve. As ``paced_tc`` in clew-engine."""
    out = {k: tc[k] for k in ("tcsetup", "moveused") if k in tc}
    out.update(tcmove=pace["move"], tcpercent=pace["percent"], tcmax=pace["max"], tcturntime=pace["turntime"])
    out["greserve" if side == "g" else "sreserve"] = left
    return out


def paced_seconds(tc, pace, left, side, setup, factor, share, floor):
    """A turn's time under ``pace``, with ``left`` as ``side``'s reserve
    under it: the shorter of its plans under the pace and under the game's
    time control ``tc`` (the pace's alone with none). The game's ``tcmax``
    doesn't push a paced turn to spend. As ``paced_seconds`` in
    clew-engine."""
    game = {k: v for k, v in tc.items() if k != "tcmax"}
    real = turn_seconds(game, side, setup, factor, share, floor)
    paced = turn_seconds(paced_tc(tc, pace, side, left), side, setup, factor, share, floor)
    return min(real, paced) if real > 0 else paced


def pace_after(left, used, pace, in_setup, setup):
    """A side's reserve under ``pace`` after a turn of ``used`` seconds,
    from ``left``, by arimaa.com's rules: ``pace_percent`` of the move time
    left over is banked, up to ``pace_max``, and time past it comes out of
    the reserve (never below 0: the pace has no loss on time). A setup's
    move time is at least ``setup``, and what it leaves isn't banked. As
    ``pace_after`` in clew-engine."""
    move = max(pace["move"], setup)
    if used > move:
        reserve = left - (used - move)
    elif in_setup:
        reserve = left
    else:
        reserve = left + (move - used) * min(max(pace["percent"] / 100.0, 0.0), 1.0)
    reserve = max(reserve, 0.0)
    if pace["max"] > 0:
        reserve = min(reserve, max(pace["max"], left))
    return reserve


class Aei:
    def __init__(self, net, device, visits, setup_visits, lazy=False):
        """With ``lazy``, the net is loaded at the first command after ``aei``."""
        self.net_path = net
        self.device = device
        self.net = None
        self.engine = Engine(seed=int.from_bytes(os.urandom(8), "little"))
        self.flops_per_eval = 0
        if not lazy:
            self.load()
        self.visits = visits
        self.setup_visits = setup_visits
        self.max_visits = MAX_VISITS
        self.batch = 32
        self.setup_minimum = 0.0
        self.time_factor = 1.0
        self.reserve_share = RESERVE_SHARE
        self.reserve_floor = 0.0
        self.decided_share = -1.0
        self.decided_value = DECIDED_VALUE
        # The value each side's last search by ``go`` ended at, for that
        # side (none since ``newgame`` or ``setposition``).
        self.last_value = {}
        self.tc = {}
        # The pace (``pace_*``) and each side's reserve under it (the
        # pace's own until a turn changes it).
        self.pace = no_pace()
        self.pace_left = {}
        self.evals = 0
        # Lines read but not yet handled (None at the end of input), so a
        # ponder can see the next command arrive; filled by ``run``'s reader.
        self.pending = collections.deque()
        self.arrived = threading.Condition()

    def load(self):
        import torch

        from .match import load, mode
        from .model import Net, count_flops, play_outputs

        self.play_outputs = play_outputs

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = load(self.net_path, self.device)
        single, features = mode(self.net)
        self.engine.set_single(single)
        self.engine.set_features(features)
        self.flops_per_eval = count_flops(self.net, aux=False) if isinstance(self.net, Net) else 0

    def evaluate(self, x):
        import torch  # already loaded; a lookup

        self.evals += len(x)
        with torch.inference_mode():
            out = self.play_outputs(self.net, torch.from_numpy(x).to(self.device))
            return tuple(o.float().cpu().numpy() for o in out)

    def turn_seconds(self):
        """Time for this turn from the time control, or 0 for none: the
        module's ``turn_seconds`` with this engine's options, or with a pace
        ``paced_seconds``."""
        in_setup = self.engine.in_setup()
        setup = max(self.tc.get("tcsetup", 0.0), self.setup_minimum) if in_setup else 0.0
        side = self.engine.side_to_move()
        if in_setup:
            factor, share, floor = 1.0, RESERVE_SHARE, 0.0
        else:
            share = planned_share(self.reserve_share, self.decided_share, self.decided_value, self.last_value.get(side))
            factor, floor = self.time_factor, self.reserve_floor
        if not pace_on(self.pace):
            return turn_seconds(self.tc, side, setup, factor, share, floor)
        left = self.pace_left.get(side, self.pace["reserve"])
        return paced_seconds(self.tc, self.pace, left, side, setup, factor, share, floor)

    def pace_turn(self, side, in_setup, secs):
        """After a turn of ``secs`` seconds' search: the side's reserve
        under the pace, with the time the turn had used before ``go``."""
        if not pace_on(self.pace):
            return
        left = self.pace_left.get(side, self.pace["reserve"])
        used = self.tc.get("moveused", 0.0) + secs
        setup = max(self.tc.get("tcsetup", 0.0), self.setup_minimum) if in_setup else 0.0
        after = pace_after(left, used, self.pace, in_setup, setup)
        self.pace_left[side] = after
        say(f"log pace: {used:.1f} s used, reserve {after:.1f} s")

    def go(self):
        seconds = self.turn_seconds()
        visits = self.visits
        if visits <= 0:
            visits = self.max_visits if seconds > 0 else FALLBACK_VISITS
        side = self.engine.side_to_move()
        in_setup = self.engine.in_setup()
        t0 = time.monotonic()
        move, q, playouts = self.engine.search_turn(
            self.evaluate, visits, seconds, self.setup_visits, self.batch
        )
        self.pace_turn(side, in_setup, time.monotonic() - t0)
        self.last_value[side] = q
        say_value(q)
        say(f"log playouts {playouts}, value {q:+.3f}")
        say(f"bestmove {move}")

    def ponder(self):
        def stop():
            with self.arrived:
                while self.pending and self.pending[0] is not None and self.pending[0].split()[:1] == ["isready"]:
                    self.pending.popleft()
                    say("readyok")
                if self.pending and self.pending[0] is not None and self.pending[0].split()[:1] == ["stop"]:
                    self.pending.popleft()
                return bool(self.pending)

        playouts, _ = self.engine.ponder(self.evaluate, stop, self.max_visits, self.batch)
        if playouts:
            say(f"log pondered {playouts} playouts")

    def read_input(self, stream):
        for line in stream:
            with self.arrived:
                self.pending.append(line)
                self.arrived.notify()
        with self.arrived:
            self.pending.append(None)
            self.arrived.notify()

    def run(self, stream=None):
        stream = stream or sys.stdin
        # Read here until the net is loaded, and only then from a thread:
        # on Windows, while a thread is blocked reading a pipe, loading
        # PyTorch waits on the same handle until the next line arrives, so
        # isready would go unanswered.
        while self.net is None:
            line = stream.readline()
            if not line or not self.handle(line):
                return
        threading.Thread(target=self.read_input, args=(stream,), daemon=True).start()
        while True:
            with self.arrived:
                while not self.pending:
                    self.arrived.wait()
                line = self.pending.popleft()
            if line is None or not self.handle(line):
                return

    def handle(self, line):
        """Carries out one AEI command; returns False after ``quit``."""
        parts = line.strip().split()
        if parts:
            cmd, args = parts[0], parts[1:]
            if cmd not in ("aei", "quit") and self.net is None:
                self.load()  # a failure here ends the engine, as it would have at startup
            try:
                if cmd == "aei":
                    say("protocol-version 1")
                    say("id name Clew")
                    say("id author Brian Haskin Jr.")
                    say(f"id version {engine_version(self.net_path)}")
                    say("aeiok")
                elif cmd == "isready":
                    say("readyok")
                elif cmd == "newgame":
                    self.engine.new_game()
                    self.last_value = {}
                    self.pace_left = {}
                elif cmd == "setposition":
                    # The board's empty squares are spaces: keep them as sent.
                    _, side, board = line.strip().split(None, 2)
                    self.engine.set_position(side, board)
                    self.last_value = {}
                    self.pace_left = {}
                elif cmd == "setoption":
                    name = args[1] if len(args) > 1 else ""
                    value = args[3] if len(args) > 3 else ""
                    if name == "visits":
                        self.visits = int(value)
                    elif name == "max_visits":
                        self.max_visits = int(value)
                    elif name == "setup_visits":
                        self.setup_visits = int(value)
                    elif name == "batch":
                        self.batch = int(value)
                    elif name == "setup_minimum":
                        self.setup_minimum = float(value)
                    elif name == "setup_temp":
                        self.engine.set_setup_temp(float(value))
                    elif name == "move_temp":
                        self.engine.set_move_temp(float(value))
                    elif name == "whole_turn":
                        self.engine.set_whole_turn(value.lower() in ("1", "true", "yes", "on"))
                    elif name == "whole_setup":
                        self.engine.set_whole_setup(value.lower() in ("1", "true", "yes", "on"))
                    elif name == "turns_slope":
                        self.engine.set_turns_slope(float(value))
                    elif name in EXPLORATION_OPTIONS:
                        self.engine.set_exploration(name, float(value))
                    elif name == "early_stop":
                        self.engine.set_early_stop(float(value))
                    elif name == "time_factor":
                        self.time_factor = float(value)
                    elif name == "reserve_share":
                        self.reserve_share = float(value)
                    elif name == "reserve_floor":
                        self.reserve_floor = float(value)
                    elif name == "decided_share":
                        self.decided_share = float(value)
                    elif name == "decided_value":
                        self.decided_value = float(value)
                    elif name in PACE_OPTIONS:
                        self.pace[PACE_OPTIONS[name]] = float(value or 0)
                        self.pace_left = {}
                    elif name in TIME_OPTIONS:
                        self.tc[name] = float(value or 0)
                elif cmd == "makemove":
                    self.engine.make_move(" ".join(args))
                elif cmd == "go":
                    if args and args[0] == "ponder":
                        self.ponder()
                    else:
                        self.go()
                elif cmd == "stop":
                    pass
                elif cmd == "quit":
                    devflops.log("aei", self.evals * self.flops_per_eval)
                    return False
                else:
                    say(f"log Warning: unknown command {cmd}")
            except Exception as e:  # report and keep going; the controller decides
                say(f"log Error: {cmd}: {e}")
        return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--visits", type=int, default=1600, help="playouts a turn; 0 searches by time")
    ap.add_argument("--setup-visits", type=int, default=65536, help="playouts for the whole setup")
    ap.add_argument("--max-visits", type=int, default=MAX_VISITS, help="cap on a turn's playouts by time")
    ap.add_argument("--device", help="cuda when there is one, else cpu")
    args = ap.parse_args(argv)
    a = Aei(args.net, args.device, args.visits, args.setup_visits, lazy=True)
    a.max_visits = args.max_visits
    a.run()


if __name__ == "__main__":
    main()
