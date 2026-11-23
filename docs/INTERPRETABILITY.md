# What the nets know

Clew is trained by strict zero: its input is the board and the turn's
progress, never a concept from the rules such as frozen pieces, trap
safety or threats. This page asks which of those concepts the net found
on its own, where in the trunk it computes them, and how that changes
with training.

## Linear probes (2026-11-23)

`python -m clew.probe NET.pt ... --shards DIR --untrained` fits a
linear probe on each layer's activations (the stem, each residual
block's output, and the trunk after its batch norm) and scores it on
held-out positions. The concepts are computed from the rules
(`clew.probe_targets` and the E10 feature planes), from the side to
move's view:

- per square, from the 64 channels at that square: our and their frozen
  pieces, our and their guards on each trap (a count), their pieces one
  of our actions captures (`capturable`), and ours one of theirs would
  capture at the start of their turn (`at_risk`);
- per position, from the mean and max of each channel over the board:
  whether we can reach the goal this turn (`goal_us`), whether they
  could at the start of their turn (`goal_them`), and how many actions
  (steps, pushes and pulls) each side has (`mob_us`, `mob_them`).

The positions are 181,864 movement-phase records from ten of r009's
self-play shards, spread from 1e17 to 1e18 FLOPs, with the last fifth
of each shard held out. Yes-or-no concepts are scored by AUC and counts
by R². Each net's best layer is in brackets:

| concept | input | untrained | 1e16 | 1e17 | 3e17 | 9e17 | 9e17 trunk |
|---|---|---|---|---|---|---|---|
| frozen_us | 0.667 | 0.883 | 1.000 (b2) | 1.000 (b2) | 1.000 (b2) | 1.000 (b2) | 1.000 |
| frozen_them | 0.661 | 0.903 | 0.997 (b2) | 1.000 (b2) | 1.000 (b2) | 1.000 (b2) | 0.976 |
| guards_us (R²) | 0.056 | 0.629 | 0.953 (b1) | 0.969 (stem) | 0.968 (b1) | 0.973 (b1) | 0.854 |
| guards_them (R²) | 0.047 | 0.672 | 0.975 (stem) | 0.984 (stem) | 0.986 (stem) | 0.981 (stem) | 0.841 |
| capturable | 0.848 | 0.932 | 0.992 (b5) | 0.998 (b4) | 0.998 (b3) | 0.999 (b3) | 0.996 |
| at_risk | 0.780 | 0.905 | 0.978 (b5) | 0.990 (b5) | 0.992 (b4) | 0.994 (b3) | 0.978 |
| goal_us | 0.903 | 0.908 | 0.989 (trunk) | 0.999 (b4) | 0.999 (b4) | 0.999 (b4) | 0.998 |
| goal_them | 0.820 | 0.845 | 0.976 (b6) | 0.984 (b5) | 0.990 (b4) | 0.990 (b3) | 0.977 |
| mob_us (R²) | 0.320 | 0.434 | 0.869 (b3) | 0.894 (b3) | 0.887 (b4) | 0.875 (b4) | 0.847 |
| mob_them (R²) | 0.248 | 0.374 | 0.725 (b2) | 0.742 (b2) | 0.758 (b1) | 0.769 (b2) | 0.609 |

The nets are r009's at 1e16, 1e17, 3e17 and 9e17 FLOPs (nets 25, 287,
894 and 2786). The baselines are a probe on the input planes at the
square (or pooled), and the same probes on a net at random weights.

What it shows:

- **The net finds every one of these concepts.** Captures and goal
  threats need a search of up to four steps, so they're not in the
  input. Yet from the middle of the trunk a linear probe reads them with
  AUC 0.99 or more. For captures, that is 30 to 70 times fewer ranking errors
  than the random-weight net, whose features are still local
  combinations of the input (0.932). Mobility is partly linear
  (R² 0.87 for ours, 0.77 for theirs).
- **Local concepts come first, threats in the middle.** Frozen pieces
  and trap guards are 3×3 patterns: the stem and the first two blocks
  have them. Captures and goal threats peak in blocks 3 to 5.
- **After that, concepts fade out of the residual stream.** Trap guards
  fall from R² 0.97 to 0.85, and the opponent's mobility from 0.77 to
  0.61, by the trunk's output. Captures and our goal threats stay. The
  last blocks seem to recode the board for the heads and keep the
  threats the value and policy need.
- **With training, threats move earlier in the trunk.** Captures peak
  at block 5 at 1e16, block 4 at 1e17 and block 3 from 3e17. The
  opponent's goal threats go from block 6 to 4 to 3, and our pieces at
  risk from 5 to 3. Peak scores hardly change after 1e17, so later
  training seems to compute the same things in fewer layers.
- **Our side is clearer than theirs.** Our mobility is far more
  readable than theirs (0.89 against 0.77). Our goal threat is in
  sharper focus than theirs (0.999 against 0.990), even though theirs
  is four times as common in these positions (5.0% against 1.2%).

Caveats: a linear probe can miss a concept the net holds nonlinearly,
and a high score can come from correlates. In these positions, a rabbit
on rank 6 or 7 almost always has a goal threat, which is why the input
alone scores 0.90 on `goal_us`. The baselines bound how much of each
score that explains.
