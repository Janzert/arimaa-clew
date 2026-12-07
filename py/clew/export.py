"""A net as ONNX, for the standalone engine (``clew-engine``).

    python -m clew.export NET.pt OUT.onnx [--label LABEL] [--check N]

The graph takes ``input`` float32 (batch, planes, 8, 8), with any batch size,
and returns ``logits`` (batch, NUM_ACTIONS), ``value`` (batch,) in [-1, 1]
(the value head's tanh is part of it) and ``turns_left`` (batch,), the turns
left in the game: only what the search uses. The number
of input planes tells the engine the net's mode (single steps, features).
Metadata: ``clew_net`` (the checkpoint's file name), ``clew_flops``
(nominal FLOPs a position) and, with ``--label``, ``clew_label``: what
the engine's ``id version`` calls the net, such as ``r025 9.1e17``. The
exporter's own debugging metadata (stack traces with the exporting
machine's paths, module names) is dropped, so a published net carries
nothing but the graph, its weights and those.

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


def export(net_path, out_path, label=None):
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
    strip_debug(m)
    meta = [("clew_net", os.path.basename(net_path)), ("clew_flops", str(count_flops(net, aux=False)))]
    if label is not None:
        meta.append(("clew_label", " ".join(label.split())))
    for key, value in meta:
        p = m.metadata_props.add()
        p.key, p.value = key, value
    onnx.save(m, out_path)
    return model, net.cfg.in_planes


def strip_debug(m):
    """Drops the exporter's metadata from the graph, its nodes, values and
    functions (the model's own metadata_props are kept)."""
    def graph(g):
        del g.metadata_props[:]
        g.doc_string = ""
        for v in list(g.input) + list(g.output) + list(g.value_info) + list(g.initializer):
            del v.metadata_props[:]
            v.doc_string = ""
        nodes(g.node)

    def nodes(ns):
        for n in ns:
            del n.metadata_props[:]
            n.doc_string = ""
            for a in n.attribute:
                if a.HasField("g"):
                    graph(a.g)
                for sub in a.graphs:
                    graph(sub)

    graph(m.graph)
    for f in m.functions:
        del f.metadata_props[:]
        f.doc_string = ""
        nodes(f.node)
    m.doc_string = ""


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
    ap.add_argument("--label", help="what the engine's id version calls the net, such as 'r025 9.1e17'")
    ap.add_argument("--check", type=int, default=0, metavar="N")
    args = ap.parse_args(argv)
    model, in_planes = export(args.net, args.out, args.label)
    print(f"wrote {args.out}")
    if args.check:
        check(model, in_planes, args.out, args.check)


if __name__ == "__main__":
    main()
