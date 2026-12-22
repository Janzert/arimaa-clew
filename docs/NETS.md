# Public nets

The nets Clew publishes, and the only ones its releases may ship. They
are release assets, never committed: the engine archives carry the
nets they run, and the `nets-v1` release has each one as `.onnx` (for
the Rust engine, from `python -m clew.export`) and `.pt` (the PyTorch
checkpoint, for `clew.aei` and analysis).

The release workflow checks every net it packages against the
**Files** table below and refuses any whose sha256 isn't listed, so
a net that isn't public can't be shipped by mistake.

## Nets

| name | run | training FLOPs | games of self-play | net |
|---|---|---|---|---|
| Clew r001 1e17 | r001 | 1.002e17 | 80,933 | b6c64 |
| Clew r009 1e17 | r009 | 1.001e17 | 83,235 | b6c64 |
| Clew r009 1.05e18 | r009 | 1.050e18 | 808,703 | b6c64 |

All are 6 residual blocks of 64 channels (516,935 parameters, 63.8
MFLOPs an evaluation), trained by strict-zero self-play from random
weights: no human games, no handcrafted evaluation. The runs differ in
sample reuse: each training sample is used about 4 times in r001 and 8
times in r009. Compute is counted as in
[DESIGN.md](DESIGN.md): nominal network FLOPs of self-play inference
plus training.

- **r001** is the first recipe, run to 1e17 FLOPs (2026-11-07 to 08).
  Its config is `configs/default-b6c64.json` as of then (reuse 4). The
  run's commit wasn't recorded: the first 1e16 FLOPs ran clew from
  about e8c5176, the rest from about a5fd6c3. Its `.pt` is a copy of
  the run's state at the end, so it also holds the optimizer's state.
- **r009** is the same recipe with reuse 8 (E8), run to 1e18 FLOPs
  (2026-11-08 to 17). Its config is `configs/default-b6c64.json` as of
  343c8af (reuse 8). Training to 1e17 ran clew 5929fe3.
- **r009's net at 1.05e18** comes from continuing the run from its state
  at 1e18 to 1.05e18 (2026-11-19 to 20), with self-play and the saved
  nets from an exponential moving average of the weights (`train.ema`
  0.9998; clew 4f3218d). That made it much stronger than the run's own
  net at 1e18: see "Choosing a run's net" in [EVALUATION.md](EVALUATION.md).

## Results

Elo against Sharp (bot_Sharp, full strength) at 2 s a move, with Clew at
3,200 visits a turn on a GPU: a round robin of nets, Sharp and OpFor
(2026-12-21).

| net | against Sharp | games |
|---|---|---|
| Clew r009 1e17 | −45 | 2,316 |
| Clew r009 1.05e18 | +831 | 1,098 |

r001's 1e17 net isn't in that round robin. By time at 2 s a move on a GPU
it scored 51–49 against Sharp (+7 [−67, +82], 95%), and it beat full OpFor
36–4. r009's 1e17 net beat it 77–23, +210 [+135, +308], at 64 visits a turn.

Against Sharp at 8 s a move, r009's 1.05e18 net breaks even at about 300
visits a turn. How the tests are run is in [EVALUATION.md](EVALUATION.md).

## Files

| file | sha256 |
|---|---|
| `net-000296-1.002e+17.onnx` | `0d0058ae5e924b0efab8b71fed68e7dc269c19455cbffa5499a71484a3288dfe` |
| `net-000296-1.002e+17.pt` | `06d19529c0a870bd91d9a6238ccc7ae0245cb362c4f604583fed8ba03b92c77b` |
| `net-000287-1.001e+17.onnx` | `b5f87a07383fc78520c68a3bd354bbd221ec9808cc9ebf3a08500c4191d0c640` |
| `net-000287-1.001e+17.pt` | `e6162e467198cfea3837190d130a5d6030aa22bf936e9dd866bad237574ad1df` |
| `net-003207-1.050e+18.onnx` | `f6867f67c478110305349308bfe149805c6fb42489c82e39ed0838f988fe3f31` |
| `net-003207-1.050e+18.pt` | `f6473d11987b4bf30692d68b7c02d3411d790fcd946a6d08dba60413d5f59bf8` |

The `.onnx` files were exported with `python -m clew.export --label`,
the label being the net's name above without "Clew", with PyTorch 2.14.1
and ONNX opset 18. Each downloads from
`https://github.com/Janzert/arimaa-clew/releases/download/nets-v1/<file>`.

## Publishing nets

A nets release such as `nets-v1` is published by hand, and
never marked latest (the engine releases are, so controllers find their
manifests through `releases/latest`):

    python release/release.py check-nets DIR     # every file in DIR is listed above
    gh release create nets-v1 --latest=false --title "Clew nets v1" DIR/*

A new public net gets a row in both tables here first, then goes in a
new nets release (`nets-v2`, with every public net), and in
`release/nets.json` to ship in the engine archives; the workflow's
`NETS_TAG` names the nets release it downloads from.
