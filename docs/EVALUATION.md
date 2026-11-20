# Evaluating Clew nets

How every match that compares nets, or rates one against an outside
engine, is set up. Most of what went wrong in Clew's evaluation so far
came from a test that didn't follow one of these points, so a spec that
departs from them says why in a comment.

## The protocol

- **Setups differ from game to game.** Clew searches its setup a
  placement at a time (`whole_setup` 0, `--setup-visits` 64) and samples
  each placement at `setup_temp` 0.5. Without the temperature, Clew
  plays the same setup every game, and two Clew nets play the same game
  over and over (one pairing of 50 games had 2 distinct). The default
  whole-setup search (65,536 playouts at 0.3) still repeats too often
  for testing: gold played one of 3 setups in 5 games even at 0.5.
- **Visits count the whole turn.** With whole-turn search (the default,
  `whole_turn` 1) `--visits` is the playouts for the turn's four steps
  together, not for each step. A test written for a decision's visits
  needs about 4× as many a turn: 800 a decision is ~3,200 a turn.
  Specs say "visits a turn".
- **Check for repeats after the first games.** Once each pairing has a
  few games, compare the games' move hashes within each pairing and
  color, and stop the test if any game repeats.
- **Concurrency.** Timed games (Clew searching by time, `--visits 0`)
  run 3 at once on one GPU of the RTX 4060's class: at 4–5 the
  contention cost strength. Fixed-visit games can run more at once when
  Clew's share of the GPU is small, as it is against an opponent with a
  long time control.
- **Check the engine tree before a test.** The engine a spec runs is
  whatever checkout its launcher points at. Before a test starts, check
  that the checkout is the commit meant (and its built module matches
  it): an older tree ignores options it doesn't know without saying so.
- **Compare across runs with matches.** A run's ladder (`clew.ladder`)
  plays each saved net against the one before it, so its Elo only
  compares nets within that run. Compare runs with `clew.compare`
  (matched training compute) or in a pool.

`python -m clew.tourney_spec` writes a howdah-tourney spec that follows
the protocol: whole-turn visits (1,024 by default), the setup settings
above, and 3 games at once.

## Yardsticks

- **V50**: the visits a turn Clew needs to score 50% against full Sharp
  at 30 s a move (`30s/2m/100/0/150t`). Sharp sets the pace, so the
  test is cheap on the GPU, and it's anchored outside Clew's own
  lineage. Fewer visits means a stronger net; halving V50 is worth as
  much as doubling the search. Bracket it with a few visit counts
  (doubling each time), then settle on the two around 50%. When V50
  falls below ~64, give Sharp 2 minutes a move instead and start over.
- **A pool** (howdah-tourney's pool mode) with OpFor as the anchor at 0,
  Sharp at several depths, and Clew's nets at 3,200 visits a turn, at
  2 s a move. It places nets from different runs on one scale.
- **Head to head**, for choosing between two nets: 50 pairs at 800+
  visits a turn.

Sharp at 2 s a move no longer separates Clew's nets: they score
90% or more against it from ~3e17 FLOPs of training.

## Choosing a run's net

Never take the latest net just because it's the latest. Late in a run,
neighbouring nets can differ a lot: at a constant learning rate each
saved net is one draw from a noisy trajectory, and r009's net at 1e18
FLOPs lost to the one at 9.1e17 by 191 Elo.

Since E13, runs train with an exponential moving average of the
weights by default (`ema` 0.9998 a training step), which plays
self-play and is what gets saved. Early in a run the decay warms up
(`ema_warmup`), so the EMA averages over about the last ninth of the
training so far and reaches 0.9998 only after ~70 generations at
b6c64; E13 tested the EMA only late in a run, where the warm-up is
long over. Extending r009 from 1e18 to 1.05e18,
the EMA's nets differed from each other only by match noise, and they
were the strongest: +117 against the 9.1e17 net over ten nets, against
+17 at the constant rate without it and +83 with the rate dropped to
0.003. With the EMA, the latest net is a fair choice, but the steps
below still apply to runs without it.

`clew.run` saves a net into `nets/dense/` every 5% of compute from
1e16 FLOPs on (`dense_factor` and `dense_from` in the config's `train`
section), beside the log-spaced ones in `nets/` that ladders and
`clew.compare` use. To choose:

1. Screen the last few dense nets with `clew.match` at 64 visits a
   decision, the ladder's setting, which ranked r009's last nets
   correctly. (`clew.match` searches each decision separately, as
   self-play does.)
2. Play the best two or three head to head in howdah-tourney at 800+
   visits a turn.
3. Confirm the choice with V50 against Sharp.
