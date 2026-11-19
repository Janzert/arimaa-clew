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
| Clew r009 3e17 | r009 | 3.001e17 | 237,527 | b6c64 |

Both are 6 residual blocks of 64 channels (516,935 parameters, 63.8
MFLOPs an evaluation), trained by strict-zero self-play from random
weights: no human games, no handcrafted evaluation. The runs differ
only in sample reuse: each training sample is used about 4 times in
r001 and 8 times in r009. Compute is counted as in
[DESIGN.md](DESIGN.md): nominal network FLOPs of self-play inference
plus training.

- **r001** is the first recipe, run to 1e17 FLOPs (2026-11-07 to 08).
  Its config is `configs/default-b6c64.json` as of then (reuse 4). The
  run's commit wasn't recorded: the first 1e16 FLOPs ran clew from
  about e8c5176, the rest from about a5fd6c3. Its `.pt` is a copy of
  the run's state at the end, so it also holds the optimizer's state.
- **r009** is the same recipe with reuse 8 (E8), run to 1e18 FLOPs
  (2026-11-08 to 17); this is its net at 3e17. Its config is
  `configs/default-b6c64.json` as of 343c8af (reuse 8). Training ran clew
  5929fe3 (later commits up to 3e17 changed only the play side).

## Results

Against Sharp (bot_Sharp, full strength) and OpFor (bot_OpFor), with
Clew on a GPU. Elo with 95% intervals.

| net | vs Sharp, Clew by time at 2 s a move | at 15 s a move | pool, vs OpFor (Sharp +683) |
|---|---|---|---|
| Clew r001 1e17 | 51–49, +7 [−67, +82] | | +502 ±68 |
| Clew r009 3e17 | 56–4, +458 [+333, +926] | 96–4, +552 [+430, ~+1000] | +957 ±92 |

The pool is a round robin at 2 s a move with Clew at 3,200 visits a
turn, anchored at OpFor = 0 (2026-11-19). r001's 1e17 net also beat
full OpFor 36–4 head to head.

**Without a GPU.** The Rust engine with r009 3e17's `.onnx` on one CPU
thread of a Ryzen 7 9800X3D (about 4,400 evaluations a second, a little
under the 5,500 that 4 cores of a Ryzen AI 7 350 laptop give) beat
full Sharp 99–1 at 2 s a move, +798 [+608, +∞] (100 games, 2026-11-19). How the tests are run is in
[EVALUATION.md](EVALUATION.md).

## Files

| file | sha256 |
|---|---|
| `net-000296-1.002e+17.onnx` | `16859632656c57fe7c06f97b7ed5d8d093787f07e86c3598c15d365938e788e0` |
| `net-000296-1.002e+17.pt` | `06d19529c0a870bd91d9a6238ccc7ae0245cb362c4f604583fed8ba03b92c77b` |
| `net-000894-3.001e+17.onnx` | `43b6159c9d28b3d0f74c6761977034a132b8ba33c36f21d8571b2327a80b7951` |
| `net-000894-3.001e+17.pt` | `8026739b96b76c23cd5d4c9eb2964eae72751d54ac4cfab345c9196a486034e2` |

The `.onnx` files were exported with clew's `clew.export` from the
commit that added this file, with PyTorch 2.14.1 and ONNX opset 18;
exporting again gives the same bytes. Downloads will be at
`https://github.com/Janzert/arimaa-clew/releases/download/nets-v1/<file>`
once the release is out.

## Publishing nets

`nets-v1` is published by hand, before the first engine release, and
never marked latest (the engine releases are, so controllers find their
manifests through `releases/latest`):

    python release/release.py check-nets DIR     # every file in DIR is listed above
    gh release create nets-v1 --latest=false --title "Clew nets v1" DIR/*

A new public net gets a row in both tables here first, then goes in a
new nets release (`nets-v2`, with every public net), and in
`release/nets.json` to ship in the engine archives; the workflow's
`NETS_TAG` names the nets release it downloads from.
