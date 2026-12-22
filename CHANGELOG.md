# Changelog

Notable changes to Clew's engine and its public nets, newest first.
Releases are tagged with their date (`v2026.12.22`). The nets, their
runs and their results are in [docs/NETS.md](docs/NETS.md).

## Unreleased

The first release: the standalone AEI engine for Linux x86_64, Windows
x86_64 and macOS aarch64, running on the CPU, with two nets, each with
its own engine manifest so it installs as its own engine in a controller
such as [Howdah](https://github.com/Janzert/howdah).

- **Nets:** Clew r009 3e17, the stronger, beat full bot_Sharp 99–1 at
  2 s a move on one CPU thread; Clew r001 1e17 was about even with it at
  2 s a move on a GPU.
- **Play:** by the time control or a set number of playouts (`visits`),
  searching the whole turn, and the whole setup, from one root. Setups
  are sampled so games differ (`setup_temp`), and won games are finished
  sooner (`turns_slope`). It ponders on `go ponder`.
- **Analysis:** `go` with no time control searches until `stop`,
  reporting a score, a win rate, proven wins and losses and the principal
  variation as it goes. Options report the turn closest to the best one
  (`runner_up`), keep the search between positions (`keep_tree`) and cap
  its memory (`max_memory`).
- **Time:** options for how the reserve is spent, for stopping early once
  a turn is settled (`early_stop`), and for playing as if at a faster
  time control (`pace_move` and the other `pace_` options).
