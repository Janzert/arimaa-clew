# Changelog

Notable changes to Clew's engine and its public nets, newest first.
Releases are tagged with their date (`v2026.12.22`). The nets, their
runs and their results are in [docs/NETS.md](docs/NETS.md).

## Unreleased

- **Stronger search:** play explores more where a position's playouts
  disagree and less where they agree (KataGo's dynamic cPUCT, scaled by
  the spread of the values). It is on by default (`stdev_scale` 0.85,
  `stdev_prior` 0.13); `stdev_scale` 0 gives the fixed constant back. New
  options too: `c_puct`, `stdev_prior_weight`, `c_puct_log` and
  `c_puct_base`.

## 2026.12.22 (2026-12-22)

The first release: the standalone AEI engine for Linux x86_64, Windows
x86_64 and macOS aarch64, running on the CPU, with three nets and an
engine manifest to install it from in a controller such as
[Howdah](https://github.com/Janzert/howdah).

- **Nets:** the `net` option picks one: r009 1.05e18, the default and
  by far the strongest, r009 1e17 or r001 1e17. The engine then sends its
  `id version`, which names the net, again, so a controller can keep each
  net's results and analysis apart.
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
