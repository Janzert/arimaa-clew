"""The network: a preactivation ResNet with global pooling, a policy head over
Clew's action planes, a value head, and the auxiliary heads.

Inference (self-play) runs only the policy and value heads
(``forward(x, aux=False)``); training runs them all.
"""

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import NUM_PLANES, POLICY_PLANES

# Classes per square for the future-board heads: empty, then our six kinds,
# then theirs.
BOARD_CLASSES = 13


@dataclass
class NetConfig:
    blocks: int = 6
    channels: int = 64
    # Every `gpool_every`-th block adds a global-pooling bias (KataGo).
    gpool_every: int = 3
    gpool_channels: int = 16
    head_channels: int = 32
    value_hidden: int = 64
    # "res" (two 3x3 convolutions) or "nbt" (KataGo's nested bottleneck: a
    # 1x1 down to half the channels, two inner residual pairs of 3x3, a 1x1
    # back up), for experiment E6.
    block: str = "res"
    # Input planes: 56, or 58 for single-step mode (experiment E3), plus 6
    # with the rules-derived features (experiment E10).
    in_planes: int = NUM_PLANES

    def to_dict(self):
        return asdict(self)


def input_mode(in_planes):
    """(single steps, features) for a net's number of input planes."""
    from . import FEATURE_PLANES, NUM_PLANES_SINGLE

    modes = {
        NUM_PLANES: (False, False),
        NUM_PLANES_SINGLE: (True, False),
        NUM_PLANES + FEATURE_PLANES: (False, True),
        NUM_PLANES_SINGLE + FEATURE_PLANES: (True, True),
    }
    return modes[in_planes]


class GlobalPool(nn.Module):
    """Mean and max over the board for each channel: (B, C) -> (B, 2C)."""

    def forward(self, x):
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


class Block(nn.Module):
    def __init__(self, c, gpool_c=0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.gpool_c = gpool_c
        if gpool_c:
            self.gconv = nn.Conv2d(c, gpool_c, 3, padding=1, bias=False)
            self.gbn = nn.BatchNorm2d(gpool_c)
            self.pool = GlobalPool()
            self.gfc = nn.Linear(2 * gpool_c, c)

    def forward(self, x):
        h = F.relu(self.bn1(x))
        y = self.conv1(h)
        if self.gpool_c:
            g = F.relu(self.gbn(self.gconv(h)))
            y = y + self.gfc(self.pool(g))[:, :, None, None]
        y = self.conv2(F.relu(self.bn2(y)))
        return x + y


class NestedBottleneck(nn.Module):
    """KataGo's nested bottleneck block: preactivation 1x1 down, two
    residual pairs of 3x3 convolutions at the narrower width, 1x1 up."""

    def __init__(self, c, gpool_c=0):
        super().__init__()
        b = c // 2
        self.bn_in = nn.BatchNorm2d(c)
        self.down = nn.Conv2d(c, b, 1, bias=False)
        self.inner = nn.ModuleList([Block(b, gpool_c if i == 0 else 0) for i in range(2)])
        self.bn_out = nn.BatchNorm2d(b)
        self.up = nn.Conv2d(b, c, 1, bias=False)

    def forward(self, x):
        h = self.down(F.relu(self.bn_in(x)))
        for blk in self.inner:
            h = blk(h)
        return x + self.up(F.relu(self.bn_out(h)))


class Net(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        c, hc = cfg.channels, cfg.head_channels
        self.stem = nn.Conv2d(cfg.in_planes, c, 3, padding=1, bias=False)
        block = NestedBottleneck if cfg.block == "nbt" else Block
        self.blocks = nn.Sequential(
            *[
                block(c, cfg.gpool_channels if (i + 1) % cfg.gpool_every == 0 else 0)
                for i in range(cfg.blocks)
            ]
        )
        self.trunk_bn = nn.BatchNorm2d(c)
        self.pool = GlobalPool()
        # Policy: per-square logits for each action plane, pass from pooling.
        self.p_conv = nn.Conv2d(c, hc, 1)
        self.p_out = nn.Conv2d(hc, POLICY_PLANES, 1)
        self.p_pass = nn.Linear(2 * hc, 1)
        # Value: win logit (as tanh for [-1, 1]).
        self.v_conv = nn.Conv2d(c, hc, 1)
        self.v_fc = nn.Linear(2 * hc, cfg.value_hidden)
        self.v_out = nn.Linear(cfg.value_hidden, 1)
        # Auxiliary heads (training only).
        self.soft_out = nn.Conv2d(hc, POLICY_PLANES, 1)
        self.soft_pass = nn.Linear(2 * hc, 1)
        self.opp_out = nn.Conv2d(hc, POLICY_PLANES, 1)
        self.opp_pass = nn.Linear(2 * hc, 1)
        # stv (3), turns left (1), reason (4), losses (12).
        self.aux_fc = nn.Linear(cfg.value_hidden, 3 + 1 + 4 + 12)
        self.board_conv = nn.Conv2d(c, hc, 1)
        self.board_out = nn.Conv2d(hc, 2 * BOARD_CLASSES, 1)

    def trunk(self, x):
        return F.relu(self.trunk_bn(self.blocks(self.stem(x))))

    @staticmethod
    def _policy(h, pooled, out, pass_fc):
        p = out(h).flatten(1)
        return torch.cat([p, pass_fc(pooled)], dim=1)

    def forward(self, x, aux=False):
        t = self.trunk(x)
        ph = F.relu(self.p_conv(t))
        ppool = self.pool(ph)
        policy = self._policy(ph, ppool, self.p_out, self.p_pass)
        vh = F.relu(self.v_conv(t))
        vhid = F.relu(self.v_fc(self.pool(vh)))
        value = self.v_out(vhid).squeeze(1)
        if not aux:
            return policy, value
        out = {"policy": policy, "value": value}
        out["soft_policy"] = self._policy(ph, ppool, self.soft_out, self.soft_pass)
        out["opp_policy"] = self._policy(ph, ppool, self.opp_out, self.opp_pass)
        a = self.aux_fc(vhid)
        out["stv"] = torch.tanh(a[:, 0:3])
        out["turns_left"] = a[:, 3]
        out["reason"] = a[:, 4:8]
        out["losses"] = a[:, 8:20]
        b = self.board_out(F.relu(self.board_conv(t)))
        out["future"] = b[:, :BOARD_CLASSES]
        out["final"] = b[:, BOARD_CLASSES:]
        return out


# The turns-left head's output is in units of this many turns.
TURNS_LEFT_SCALE = 20.0


def play_outputs(net, x):
    """What the engine's search takes from a net: (logits, value in [-1, 1],
    turns left in the game). A net without the turns-left head (``uniform``)
    gives the first two only."""
    if not isinstance(net, Net):
        p, v = net(x)
        return p, torch.tanh(v)
    t = net.trunk(x)
    ph = F.relu(net.p_conv(t))
    policy = net._policy(ph, net.pool(ph), net.p_out, net.p_pass)
    vhid = F.relu(net.v_fc(net.pool(F.relu(net.v_conv(t)))))
    value = torch.tanh(net.v_out(vhid).squeeze(1))
    turns = F.relu(net.aux_fc(vhid)[:, 3]) * TURNS_LEFT_SCALE
    return policy, value, turns


def count_flops(model: Net, aux: bool) -> int:
    """Nominal FLOPs of one forward pass for one position: two per
    multiply-add of each convolution (counted directly, whatever algorithm
    the library uses) and linear layer."""
    macs = 0

    def conv_hook(m, inp, out):
        nonlocal macs
        k = m.kernel_size[0] * m.kernel_size[1]
        macs += out.shape[2] * out.shape[3] * m.out_channels * (m.in_channels // m.groups) * k

    def lin_hook(m, inp, out):
        nonlocal macs
        macs += m.in_features * m.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(1, model.cfg.in_planes, 8, 8, device=dev), aux=aux)
    model.train(was_training)
    for h in hooks:
        h.remove()
    return 2 * macs


class GraphedInference:
    """The policy and value heads at a fixed batch size, captured as a CUDA
    graph: one replay instead of a Python call per layer. The graph reads
    the model's parameters in place, so training the model updates it.

    ``launch(x)`` copies a batch (up to ``batch`` positions) in and starts
    the replay; ``fetch()`` waits and returns (logits, values) as NumPy for
    the positions given."""

    def __init__(self, model, batch, device):
        self.model, self.batch, self.device = model, batch, device
        self.x = torch.zeros(batch, model.cfg.in_planes, 8, 8, device=device)
        self.capture()

    def capture(self):
        self.model.eval()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                self.model(self.x)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            p, v = self.model(self.x)
            self.p, self.v = p, torch.tanh(v)
        self.n = 0

    def launch(self, x_np):
        n = len(x_np)
        assert n <= self.batch
        self.x[:n].copy_(torch.from_numpy(x_np))
        if n < self.batch:
            self.x[n:].zero_()
        self.graph.replay()
        self.n = n

    def fetch(self):
        n = self.n
        return self.p[:n].cpu().numpy(), self.v[:n].cpu().numpy()
