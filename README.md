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

Nothing is built yet. The plan:

- **Rules** from [`howdah-arimaa`](https://github.com/Janzert/howdah),
  with a fast bitboard move generator checked against it.
- **Search**: Monte-Carlo graph search over steps, pushes and pulls,
  merging the many orders a turn's steps can come in.
- **Training**: self-play with the methods KataGo and Leela Chess Zero
  added after AlphaZero, each kept only if it measurably cuts the
  compute to a given strength.
- **Play** over [AEI](https://github.com/Janzert/AEI), so it runs in
  Howdah and other Arimaa interfaces.

## License

MIT; see [LICENSE](LICENSE).
