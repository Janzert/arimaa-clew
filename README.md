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

Early: the pieces of the training loop work end to end, and the first
runs are under way. Nothing is tuned yet.

See [docs/DESIGN.md](docs/DESIGN.md) for the design, the compute accounting
and the experiments, and [docs/EVALUATION.md](docs/EVALUATION.md) for how
nets are tested and a run's final net is chosen. [docs/transcripts/](docs/transcripts/) has the
transcript of the Claude Code session that planned Clew and started it.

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
  matches between nets, and an [AEI](https://github.com/Janzert/AEI)
  engine.
- **`crates/clew-engine`**: Clew as a standalone AEI engine, `clew`, with
  no Python: the same search, with the net exported to ONNX and run by
  ONNX Runtime (or, built with `--features tract`, by tract, in pure
  Rust). Without `--net` it loads `clew.onnx` next to the executable.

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
    python -m clew.match NET_A NET_B --games 200        # nets against each other
    python -m clew.ladder RUN_DIR                       # a run's Elo against compute
    python -m clew.aei --net NET.pt                     # an AEI engine

The standalone engine:

    python -m clew.export NET.pt NET.onnx --check 64    # the net as ONNX
    cargo build --release -p clew-engine
    target/release/clew --net NET.onnx [--threads N]    # an AEI engine
    target/release/clew bench --net NET.onnx            # the net's speed alone
    python -m clew.check_engine NET.pt NET.onnx         # the same as Python's?

Its `visits` option is 0 by default: with a time control it searches by
time, and with none (analysis in a GUI) `go` searches until `stop`,
reporting the score, playouts and principal variation as it goes. A
nonzero `visits` caps a turn's playouts; the time control can still stop
it sooner. Setups search `setup_visits` (16,384) at most, also stopping
at the move's time, which is at least AEI's `tcsetup` (arimaa.com's
minute; controllers send it) or the `setup_minimum` option, if that's
more, for controllers that don't. `engine.json` lists the options with
descriptions.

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
archive as a controller would start it, and publishes the archives with
an engine manifest a net (`clew-r009-3e17.json` and so on; AEI's
`ENGINE_MANIFEST.md`), so each net is its own engine in a controller
such as Howdah. The nets come from the `nets-v1` release, and only those
in [docs/NETS.md](docs/NETS.md) are accepted. `release/release.py` does
the steps, and runs locally too (its docstring has the commands). Run by
hand, the workflow does everything but publish.

## License

MIT; see [LICENSE](LICENSE).
