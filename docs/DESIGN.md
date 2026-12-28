# Clew's design

Clew learns Arimaa by self-play from zero, and the measure of a design
choice is the training compute it takes to reach a given strength. This
note describes what's built and why; the experiments that decide between
alternatives are listed at the end.

## Strict zero

Allowed: the rules (legal actions, turn-end results, repetition, the
no-null-turn rule), raw board planes with the history the rules make part
of the state, our own self-play games, game-independent search and
training methods, auxiliary targets read off our own games, the east-west
mirror symmetry, and exact lookahead from the rules (a win available at
once is proven, not guessed). Not allowed: input features computed from
the rules (frozen pieces, trap safety, threats), outside games, handcrafted
evaluation, opening or setup books.

## Compute

Compute is counted in nominal network FLOPs: two per multiply-add of each
convolution and linear layer as written (whatever algorithm the library
uses), for every self-play evaluation plus three forward passes per
training sample. A run's `ledger.jsonl` records it per generation; the
headline number is the compute of the run that produced the final net,
from random weights. `clew.devflops` adds up everything else as well
(abandoned runs, matches, AEI games).

## Actions

A turn is up to four steps; pushes and pulls of enemy pieces take two.
Clew's search works on **atomic actions**: a simple step, a whole push,
a whole pull, or pass. Every node is then a state a turn can stop in.
The policy head is 34 planes of 64 squares plus pass:

| planes | action | square |
|---|---|---|
| 0–3 | a step in direction n, e, s, w | the piece |
| 4–15 | push: the enemy moves in d1, our piece comes from neighbour d2 ≠ d1 | the enemy |
| 16–27 | pull: our piece moves in d1, the enemy follows from neighbour d2 ≠ d1 | our piece |
| 28–33 | setup: place a piece of kind k | the square |
| 2176 | pass | |

Setup is 16 placement decisions in a fixed square order (rank 1 a to h,
then rank 2, in the side's own frame).

Everything is seen from the side to move: its pieces are color 0 and
move north. At the end of a turn the board is turned around (ranks
mirrored, colors swapped), so one network plays both sides.

**Single-step mode** (`single`), the alternative most earlier Arimaa
zero bots used, makes every step its own action, the enemy's steps of
pushes and pulls included. An enemy step either finishes a pull or starts
a push that our next step must finish; the state keeps the pending push
or pull, and the input has two more planes for their squares.

Both modes are checked against
[howdah-arimaa](https://github.com/Janzert/howdah): random games are
played into its `Game` move by move, and the set of boards a turn can
end on, from positions in those games, must equal the set its
step-by-step `TurnBuilder` finds.

## Search

Monte-Carlo **graph** search, as KataGo formulates it: the many orders
of a turn's steps reach shared nodes, each edge keeps its own visit
count, and a node's value is recomputed from its children,
Q(n) = (U(n) + Σ N(n,a)·Q(child)) / N(n). Values are from the side to
move's view, and only turn-ending edges flip the sign. A node's key is
its board, steps left and the turn's starting board (plus the pending
push or pull in single-step mode); repetition is decided by the game's
history.

- PUCT with c = 1.1 and FPU reduction 0.2 (0 at the root). In play only,
  c is scaled at each node by the spread of its playouts' values, as in
  KataGo's dynamic cPUCT: by 1 + 0.85 · (σ / 0.13 − 1), with 0.13 about
  the spread the r026 nets' searches have.
- Full searches: Dirichlet noise (total α 10 over the legal actions, 25%),
  root policy temperature 1.1, forced playouts (k = 2) and policy target
  pruning.
- Proven results (MCTS-solver): an action that ends the turn in a win
  makes its node a proven win, and a parent with a proven-won child
  becomes one. A node whose every action leads to a proven loss for it
  becomes a proven loss, as many turns off as the longest; the search
  sends no more playouts down a proven-lost edge while another is open,
  and play and the PV take the longest-lasting action at a proven loss.
  A proven-lost root's policy target is its visits as usual. This is
  search over legal actions only: no goal detection or other
  Arimaa-specific proof code, which would go beyond strict zero.
- Turns left, in play only (the engine, not self-play): once a game is
  decided every action's value is near ±1, so nothing told the search to
  finish, and Clew would step once and pass for a hundred turns against
  a weak opponent. The net's turns-left head (an auxiliary target, so
  still from self-play alone) settles it, as Lc0's moves-left head does:
  each node keeps the mean turns left over its playouts (where a playout
  ended, plus the turns it took to get there), and among edges valued at
  0.95 or more from even, PUCT adds 0.01 for each turn an edge is sooner
  than its node, up to 0.03, for the winning side, and takes it away for
  the losing side. Positions still in doubt are searched as before.
  AEI's `turns_slope` sets the size (0 for off). Tried and dropped: a
  0.9 threshold together with impatience, which multiplied the slope and
  cap by 1 + 0.25 for each turn a won game's turns left hadn't fallen by
  one, up to 8 times. Against the same net without the bonus (100 games
  at 5 s a move) it scored 43–57 (−49 Elo, 95% interval −113 to +12): it
  finished games it led at 0.9 in 12 plies against 63, but lost two that
  it led at 0.82–0.94, where impatience had grown large. Against an equal
  opponent that isn't won.
- **Gumbel search** (`gumbel`) instead of PUCT: Gumbel-top-16 and
  sequential halving at the root, the deterministic rule below it,
  completed Q-values with the mixed value, and the policy target
  softmax(logits + σ(q̂)) (c_visit 50, c_scale 0.1).
- Batched evaluation for the engine: several playouts per network call,
  with leaves waiting for their evaluation counted as losses (virtual
  loss).

## Self-play

Many games run at once, each with its own tree; their leaves go to the
network in one batch, and two groups of games alternate so the CPU and
GPU overlap. Playout cap randomization: 25% of decisions get a full
search (recorded for training), the rest a fast one. Moves are chosen by
visits with a temperature that decays over the game, applied to a
turn's first decision only; later decisions in a turn are nearly greedy.
Games are capped at 300 turns: no result by default, or arimaa.com's
score rule.

## Targets

Every recorded decision carries:

- the pruned visit distribution (policy) and, as an auxiliary, the same
  softened to the power ¼;
- the result z, mixed half and half with the root's value for the value
  target;
- short-term values: exponential averages of the search's later values
  over about 3, 8 and 25 turns;
- turns left; the opponent's next action;
- the board 8 turns on and at the end (13 classes per square);
- pieces lost within those 8 turns; how the game ended.

Records are sampled with KataGo's surprise weighting (half uniform, half
by how far the search moved from the prior), mirrored east to west half
the time, from a replay window that grows with the data (KataGo's
formula).

## Network

A preactivation ResNet (6 blocks of 64 channels to start) with a global
pooling bias in every third block, then a head per target. Self-play
uses only the policy and value heads. Inputs: 56 planes (58 in
single-step mode):

| planes | content |
|---|---|
| 0–11 | the board: our pieces by kind, then theirs |
| 12–23 | the board at the start of this turn |
| 24–47 | the boards at the start of the two turns before |
| 48–51 | steps left |
| 52–53 | setup in progress, and the next setup square |
| 54 | the turn's starting position has occurred before |
| 55 | constant 1 |

## Experiments

Each compares two recipes at equal training compute, from scratch, by
playing their nets against each other at matched compute (`clew.compare`)
and by each run's Elo ladder (`clew.ladder`):

- **E0**: plain AlphaZero (fixed visits, Dirichlet noise, no playout caps,
  no auxiliary targets, value from z alone) against the default.
- **E1**: game-length control: the turn cap, and capped games scored 0 or
  by the score rule.
- **E2**: PUCT with playout caps against Gumbel search at a fraction of
  the simulations.
- **E3**: atomic actions against single steps.
- **E4–E11**: value targets, auxiliary target tiers, net shape and growth,
  graph search, data use, exploration, the price of strictness, history
  depth.

## An early observation

Early nets learn to pass after a single step: in the first runs, pass is
the top policy target one step into a turn in 30–45% of positions. Spreading
the move temperature over every step of a turn made it worse, and that's
fixed, but the preference is in the search's targets themselves. It isn't
a value offset between turn starts and mid-turn positions either. It's
strongest in the opening (about 60% in the first 20 turns, 25% after
turn 80). Whether it fades as the value net improves is open.

With Gumbel search at ~16 simulations a decision, it can run away: with
the Gumbel noise scaled down after a turn's first decision, pass went
from 5% to 89% of top targets in 18 generations. The improved policy
target then mostly follows the prior, and only the noise keeps other
actions in play. Full noise at every decision slows the drift but
doesn't stop it: a second run reached 90% by 1e16 FLOPs. Its games grew
to over 100 turns, and its nets lost 97.5% of games to the PUCT run's at
equal compute. The run loop warns when the share stays above 70%.
