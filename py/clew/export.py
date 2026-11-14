"""A net as ONNX, for the standalone engine (``clew-engine``).

    python -m clew.export NET.pt OUT.onnx [--check N]

The graph takes ``input`` float32 (batch, planes, 8, 8), with any batch size,
and returns ``logits`` (batch, NUM_ACTIONS), ``value`` (batch,) in [-1, 1]
(the value head's tanh is part of it) and ``turns_left`` (batch,), the turns
left in the game: only what the search uses. The number
of input planes tells the engine the net's mode (single steps, features).
Metadata: ``clew_net`` (the checkpoint's file name) and ``clew_flops``
(nominal FLOPs a position).

``--check N`` compares ONNX Runtime's outputs with PyTorch's on N random
inputs, when onnxruntime is installed.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from .match import load
from .model import Net, count_flops, play_outputs

OPSET = 18


class Inference(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return play_outputs(self.net, x)


def export(net_path, out_path):
    net = load(net_path, "cpu")
    if not isinstance(net, Net):
        raise SystemExit(f"{net_path}: not a trained net")
    model = Inference(net).eval()
    x = torch.zeros(2, net.cfg.in_planes, 8, 8)
    torch.onnx.export(
        model,
        (x,),
        out_path,
        input_names=["input"],
        output_names=["logits", "value", "turns_left"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=4096)}},
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
    )
    import onnx

    m = onnx.load(out_path)
    for key, value in (
        ("clew_net", os.path.basename(net_path)),
        ("clew_flops", str(count_flops(net, aux=False))),
    ):
        p = m.metadata_props.add()
        p.key, p.value = key, value
    onnx.save(m, out_path)
    return model, net.cfg.in_planes


def check(model, in_planes, out_path, n):
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    x = (rng.random((n, in_planes, 8, 8)) < 0.1).astype(np.float32)
    with torch.inference_mode():
        p, v, t = model(torch.from_numpy(x))
    op, ov, ot = sess.run(None, {"input": x})
    dp, dv = np.abs(op - p.numpy()).max(), np.abs(ov - v.numpy()).max()
    dt = np.abs(ot - t.numpy()).max()
    print(f"onnxruntime vs torch on {n}: logits max diff {dp:.2e}, value max diff {dv:.2e}, "
          f"turns left max diff {dt:.2e}")
    if dp > 1e-3 or dv > 1e-4 or dt > 1e-2:
        raise SystemExit("outputs differ")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("out")
    ap.add_argument("--check", type=int, default=0, metavar="N")
    args = ap.parse_args(argv)
    model, in_planes = export(args.net, args.out)
    print(f"wrote {args.out}")
    if args.check:
        check(model, in_planes, args.out, args.check)


if __name__ == "__main__":
    main()
