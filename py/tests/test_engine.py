"""The standalone engine (``clew-engine``) runs an exported net as PyTorch
does: the same outputs on the positions a game sends it, and legal moves
over AEI. Skipped when the binary isn't built (``cargo build --release -p
clew-engine``) or onnx isn't installed."""

import os

import pytest
import torch

from clew import check_engine
from clew.model import Net, NetConfig

pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
ENGINE = os.environ.get("CLEW_ENGINE", check_engine.DEFAULT_ENGINE)
pytestmark = pytest.mark.skipif(not os.path.exists(ENGINE), reason=f"no engine at {ENGINE}")


@pytest.fixture
def nets(tmp_path):
    torch.manual_seed(5)
    cfg = NetConfig(blocks=3, channels=16, head_channels=8, value_hidden=16)
    net = Net(cfg)
    # Batch norm statistics away from the defaults, so the export carries them.
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    pt = tmp_path / "net.pt"
    torch.save({"model": net.state_dict(), "cfg": {"net": cfg.to_dict()}}, pt)
    onnx = tmp_path / "net.onnx"
    from clew.export import export

    export(str(pt), str(onnx))
    return str(pt), str(onnx)


def test_outputs_match_pytorch(nets):
    pt, onnx = nets
    moves, rec = check_engine.python_game(pt, turns=4, visits=16)
    n, dp, dv = check_engine.compare_eval(ENGINE, onnx, "ort", rec)
    assert n > 30
    assert dp < 1e-4 and dv < 1e-5


def test_aei_plays_legal_moves(nets):
    pt, onnx = nets
    moves, _ = check_engine.python_game(pt, turns=4, visits=16)
    # Each of the engine's moves is played in the Python engine's game.
    theirs = check_engine.rust_moves(ENGINE, onnx, "ort", moves, 16)
    import clew

    assert len(theirs) == len(moves)
    for i, other in enumerate(theirs):
        probe = clew.Engine()
        probe.new_game()
        for m in moves[:i]:
            probe.make_move(m)
        probe.make_move(other)  # raises if illegal
