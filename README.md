# Clew

An [Arimaa](https://arimaa.com) engine in the AlphaZero style: a neural
network and a tree search, trained by self-play from zero. It learns
from the rules alone, with no human games, no hand-written evaluation
and no opening book.

The aim is the engine that reaches strong play (around 3000 on the
arimaa.com scale) for the least training compute, counted in network
FLOPs from random weights to the final net.

A clew is a ball of thread, like the one Ariadne gave Theseus to find
his way back out of the labyrinth.

## Status

The training loop, the search and a standalone engine all work, and three
nets are public ([docs/NETS.md](docs/NETS.md)). The strongest, run r009's
net at 1.05e18 training FLOPs, rates about 830 Elo above full bot_Sharp
in a round robin at 2 s a move with Clew at 3,200 playouts; r001's at
1e17 was about even with Sharp at 2 s a move with Clew on a GPU. Runs and
experiments toward stronger nets for less compute go on.

- [docs/DESIGN.md](docs/DESIGN.md): the design, the compute accounting
  and the experiments.
- [docs/EVALUATION.md](docs/EVALUATION.md): how nets are tested and a
  run's final net is chosen.
- [docs/NETS.md](docs/NETS.md): the public nets, their runs and results.
- [docs/INTERPRETABILITY.md](docs/INTERPRETABILITY.md): which rules
  concepts the nets found on their own, and where in the trunk.
- [docs/transcripts/](docs/transcripts/): the Claude Code session that
  planned Clew and started it.

## Using Clew

Clew is an [AEI](https://github.com/Janzert/AEI) engine, so it plays in
any controller that speaks AEI. Each release has an archive for Linux
x86_64, Windows x86_64 and macOS aarch64 with every public net, and an
engine manifest. To add it to [Howdah](https://github.com/Janzert/howdah),
give its Engines dialog the manifest's URL,

    https://github.com/Janzert/arimaa-clew/releases/latest/download/engine.json

and Howdah downloads the archive for your platform, checks its digest
and installs it. The engine's `net` option picks the net. Elsewhere,
unpack the archive and run

    clew/clew --net nets/net-003207-1.050e+18.onnx

(a relative `--net` that isn't in the working directory is looked for
beside the executable). It runs on the CPU (ONNX Runtime) and needs no
GPU or Python. The Linux build needs glibc 2.38 or later (Ubuntu 24.04,
Debian 13, Fedora 39), the Windows one Windows 10 version 1903 or later.
[CHANGELOG.md](CHANGELOG.md) says what each release changed.

## Layout

- **`crates/clew-core`**: the rules, over a bitboard seen from the side
  to move. A turn is a sequence of *atomic actions* (a step, a whole
  push, a whole pull, or pass), so every search node is a state a turn
  can pause in. The end-of-turn rules (no null turn, third repetition,
  goal, elimination, immobilization) live in the turn state. Setup is
  16 placement decisions. The tests check everything against
  [`howdah-arimaa`](https://github.com/Janzert/howdah): random games move
  by move, and the unique moves of positions from them.
- **`crates/clew-search`**: Monte-Carlo *graph* search (KataGo's
  formulation: the many step orders of a turn share nodes), with FPU
  reduction, root noise and temperature, forced playouts and policy
  target pruning, and proven wins and losses (MCTS-solver). Self-play runs many
  games at once with their leaves batched for one network call, playout
  cap randomization, and a turn cap. Its records carry auxiliary targets
  read off each game: short-term values, turns left, the opponent's next
  action, the board some turns ahead and at the end, pieces lost and
  how the game ended.
- **`crates/clew-py`** and **`py/clew`**: Python bindings and the
  PyTorch side: the network (a ResNet with global pooling and a head per
  target), training with a growing replay window, the run loop that
  alternates self-play and training and logs nominal network FLOPs,
  matches between nets, an [AEI](https://github.com/Janzert/AEI)
  engine, and the tools for testing nets and reading what they learned.
- **`crates/clew-engine`**: Clew as a standalone AEI engine, `clew`, with
  no Python: the same search, with the net exported to ONNX and run by
  ONNX Runtime (or, built with `--features tract`, by tract, in pure
  Rust; `--backend` picks one when a build has both). Without `--net` it
  loads `clew.onnx` next to the executable.

Both AEI engines name their net in `id version`: Clew's version (the
date, in a release such as 2026.12.22; `0.1.0` built from source), the
net's label in brackets and the first 8 hex digits of its sha256 (as in
[docs/NETS.md](docs/NETS.md)'s Files table), such as
`0.1.0 [r025 9.1e17] 1f2e3d4c`, so a controller that files results or
analysis by engine name and version keeps each net's apart. The label
is what `python -m clew.export --label` stored in the ONNX file
(`clew_label`), else the checkpoint it was exported from, else the
file's stem (always the stem for Python's engine, which loads `.pt`).
The standalone engine's `net` option changes the net, by its label (of
those beside the net it started with) or a path, even between a game's
moves. It then sends `id version` again before the next `readyok`, as
AEI has an engine do when an option changes which engine it is.

## Network input (strict zero)

Only the board and what the rules make part of the state: the pieces,
the board at the start of this turn and of the two before, steps left,
setup progress, and whether the position has occurred before. No
features computed from the rules (frozen pieces, trap safety, threats).

## Building

Rust (stable) and Python 3.10 or later with PyTorch:

    cargo test --release
    cd py && pip install maturin && maturin develop --release

Then:

    python -m clew.run RUN_DIR --config CONFIG.json     # self-play and training
    python -m clew.distill OUT --shards RUN/shards --config CONFIG.json
                                                        # a net trained on a run's records
    python -m clew.run RUN_DIR --config CONFIG.json --init OUT/state.pt \
        --shards RUN/shards --init-flops F              # a run grown from that net
    python -m clew.run RUN_DIR --remote                 # a run that takes workers' self-play
    python -m clew.worker WORK_DIR --run HOST:RUN_DIR   # self-play for it on another machine
    python -m clew.match NET_A NET_B --games 200        # nets against each other
    python -m clew.ladder RUN_DIR                       # a run's Elo against compute
    python -m clew.compare RUN_A RUN_B                  # two runs at equal compute
    python -m clew.report RUN_DIR                       # a run's ledger in brief
    python -m clew.tourney_spec NET.pt --launcher PATH --opponent PROGRAM
                                                        # a howdah-tourney test spec
    python -m clew.probe NET.pt --shards DIR            # linear probes of the trunk
    python -m clew.aei --net NET.pt                     # an AEI engine

The standalone engine:

    python -m clew.export NET.pt NET.onnx --check 64    # the net as ONNX
    cargo build --release -p clew-engine
    target/release/clew --net NET.onnx [--threads N]    # an AEI engine
    target/release/clew bench --net NET.onnx            # the net's speed alone
    target/release/clew eval --net NET.onnx N           # raw outputs, for check_engine
    python -m clew.check_engine NET.pt NET.onnx         # the same as Python's?

Its `visits` option is 0 by default: with a time control it searches by
time, and with none (analysis in a GUI) `go` searches until `stop`,
reporting the score, playouts and principal variation as it goes (and,
with the `runner_up` option on, the turn closest to replacing the best
one and how many playouts the best leads it by; with `keep_tree` on,
analysing a position again continues its last search, and `max_memory`
caps the tree's size by pruning its least-visited nodes). A
nonzero `visits` caps a turn's playouts; the time control can still stop
it sooner. Setups search `setup_visits` (16,384) at most, also stopping
at the move's time, which is at least AEI's `tcsetup` (arimaa.com's
minute; controllers send it) or the `setup_minimum` option, if that's
more, for controllers that don't. Time management has a few more
options (`reserve_share`, `reserve_floor`, `early_stop`, `time_factor`,
`decided_share`); `engine.json` lists every option with a description,
and the release manifest carries them. A pace (`pace_move`,
`pace_reserve`, `pace_percent`, `pace_max`, `pace_turntime`, in
seconds) plays a game as if at a faster time control than its own: each
side keeps a reserve of its own under the pace, from the time its turns
take, and a turn takes the shorter of its plans at the pace and at the
game's time control. pyrimaa's gameroom sets one for a single game with
`-o pace_move=15 -o pace_reserve=150 …`.

`go ponder` searches through the opponent's turn until its `makemove`
(or any other command), so the next turn's search starts with what it
found. It sends no `bestmove`, as Sharp's doesn't. `python -m clew.aei`
ponders the same way. pyrimaa's gameroom sends `go ponder` with
`ponder = true` in the bot's section of its config (it's off without
one), and howdah-tourney does for an engine with `ponder = true`.

## Releases

Pushing a tag like `v2026.11.20` runs `.github/workflows/release.yml`:
it builds the engine for Linux x86_64 (glibc 2.38 or later: Ubuntu 24.04,
Debian 13, Fedora 39), Windows x86_64 and macOS aarch64,
packages each with the nets `release/nets.json` lists, smoke tests every
archive with each net as a controller would start it, and publishes the
archives with an engine manifest (`engine.json`; AEI's
`ENGINE_MANIFEST.md`) whose `net` option lists the nets. The nets come from the `nets-v1` release, and only those
in [docs/NETS.md](docs/NETS.md) are accepted. `release/release.py` does
the steps, and runs locally too (its docstring has the commands). Run by
hand, the workflow does everything but publish.

## License

MIT; see [LICENSE](LICENSE).
