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

## Strategic concepts (2026-11-23)

`python -m clew.probe ... --strategic` probes the concepts of
`clew.concept_labels`, which follows how Arimaa players use the terms
(definitions in `crates/clew-py/src/concepts.rs`):
- hostages, at a standard tier (a non-rabbit held beside a trap,
  capturable there in one turn if its trap's guards were gone, frozen
  or blocked by enemies, not capturable now) and a strict one (its side
  also can't rescue it in one turn), with their holders and tied
  defenders;
- frames, with the pinned piece and framers;
- blockades of camels and elephants, full (exact) or near, with the
  blockaders;
- strong-piece mobility: actions now, estimated reach in four steps,
  escape cost, confined to eight squares or fewer;
- tied pieces, and per position whether our strongest free piece is the
  elephant and whether it is stronger than theirs.

The positions are 356,465: the 181,864 self-play positions of the first
probes, and 174,601 turn starts from human and engine games, a fifth of
those games held out. The second set is there because blockades and
frames are rare in self-play. Per position, camel and elephant
blockades (full or near) come up 0.014 times in self-play against 0.096
in the human and engine games, and frames 0.049 against 0.102.

| concept | input | untrained | 1e16 | 1e17 | 3e17 | 9e17 | 9e17 trunk |
|---|---|---|---|---|---|---|---|
| hostage (theirs) | 0.663 | 0.904 | 0.987 (b2) | 0.989 (b3) | 0.988 (b2) | 0.988 (b4) | 0.974 |
| hostage, strict | 0.768 | 0.945 | 0.985 (b2) | 0.988 (b2) | 0.988 (b4) | 0.989 (b3) | 0.981 |
| hostage (ours) | 0.684 | 0.869 | 0.989 (b6) | 0.987 (b5) | 0.990 (b4) | 0.991 (b3) | 0.986 |
| holder (ours) | 0.929 | 0.949 | 0.984 (b1) | 0.984 (b2) | 0.985 (b2) | 0.987 (b1) | 0.975 |
| tied defender (theirs) | 0.770 | 0.869 | 0.928 (b5) | 0.956 (b4) | 0.958 (b3) | 0.956 (b3) | 0.922 |
| framed | 0.695 | 0.819 | 0.974 (b5) | 0.981 (b5) | 0.984 (b5) | 0.983 (b5) | 0.971 |
| pinned | 0.902 | 0.904 | 0.971 (b2) | 0.976 (b2) | 0.977 (b3) | 0.979 (b3) | 0.965 |
| framer | 0.748 | 0.884 | 0.954 (b4) | 0.972 (b2) | 0.976 (b3) | 0.982 (b2) | 0.976 |
| blockade (ours) | 0.708 | 0.948 | 0.989 (b3) | 0.990 (b2) | 0.992 (b1) | 0.992 (b2) | 0.986 |
| blockade (theirs) | 0.696 | 0.939 | 0.987 (b2) | 0.992 (b2) | 0.991 (b2) | 0.991 (b2) | 0.987 |
| blockader | 0.725 | 0.838 | 0.934 (b5) | 0.946 (b2) | 0.948 (b1) | 0.948 (b1) | 0.938 |
| confined | 0.704 | 0.920 | 0.978 (b3) | 0.985 (b2) | 0.984 (b2) | 0.984 (b2) | 0.977 |
| actions now (R²) | 0.261 | 0.295 | 0.599 (b2) | 0.656 (b2) | 0.693 (b2) | 0.708 (b2) | 0.513 |
| reach (R²) | 0.093 | 0.347 | 0.614 (b3) | 0.683 (b2) | 0.676 (b1) | 0.695 (b1) | 0.640 |
| escape cost (R²) | 0.117 | 0.298 | 0.383 (b2) | 0.439 (b2) | 0.446 (b2) | 0.468 (b2) | 0.417 |
| tied (ours) | 0.799 | 0.854 | 0.909 (b5) | 0.917 (out) | 0.919 (b6) | 0.925 (b4) | 0.917 |
| tied (theirs) | 0.798 | 0.858 | 0.910 (b3) | 0.918 (b3) | 0.924 (b3) | 0.923 (b1) | 0.911 |
| strongest free is our elephant | 0.620 | 0.668 | 0.758 (b4) | 0.814 (b4) | 0.822 (b4) | 0.833 (b5) | 0.783 |
| our strongest free is stronger | 0.620 | 0.647 | 0.735 (b4) | 0.767 (b1) | 0.777 (b3) | 0.781 (b3) | 0.738 |
| any hostage (theirs) | 0.614 | 0.669 | 0.829 (b5) | 0.850 (b4) | 0.845 (b2) | 0.851 (b1) | 0.822 |
| any frame | 0.660 | 0.807 | 0.906 (b4) | 0.925 (b4) | 0.942 (b3) | 0.946 (b3) | 0.904 |
| any blockade | 0.749 | 0.823 | 0.890 (b4) | 0.915 (b1) | 0.923 (b1) | 0.927 (b2) | 0.886 |

What it shows:

- **The net marks hostages, frames and blockades on their squares,**
  at AUC 0.98 to 0.99, with 6 to 10 times fewer ranking errors than the
  untrained net. The untrained net's scores are high because these are
  partly local patterns. The pieces' roles are less clear: tied
  defenders 0.96, blockaders 0.95, and tied pieces in general 0.92.
- **Blockades come early, frames late.** A blockade is read best at
  blocks 1 to 2, a hostage at blocks 2 to 4, and a framed piece at block
  5 in every net.
- **Most of it is already there at 1e16.** The slow learners are the
  mobility measures. Actions now rise from R² 0.60 to 0.71 between 1e16
  and 9e17, reach from 0.61 to 0.70, and escape cost from 0.38 to 0.47.
  Multi-turn mobility (escape cost) stays the least readable.
- **Whole-board judgements are much weaker.** "Our strongest free piece
  is the elephant" reaches 0.83 and "ours is stronger than theirs"
  0.78, read linearly from a layer's mean and max. Players use the
  strongest free piece to say who a hostage or frame favours. The net
  marks the pieces involved, but this probe finds no linear summary of
  who comes out ahead.
- **Blockades are represented but undervalued.** Blockaded elephants
  are where the value head disagrees most with a search engine on human
  games. Yet the trunk marks them as well as anything here, so the gap
  is in what the value makes of a blockade, not in seeing it. Blockades
  are about 7 times rarer in self-play than in human games, which would
  leave the value few examples to learn their worth from.
