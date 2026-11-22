"""The network: a preactivation ResNet with global pooling (or, for
experiment E6, a transformer over the 64 squares), a policy head over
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
    # back up), for experiment E6, or "tf": a transformer trunk instead of
    # convolutions, `blocks` encoder layers of width `channels`.
    block: str = "res"
    # Transformer only: attention heads, the feed-forward layer's width as a
    # multiple of `channels`, and smolgen (Lc0's attention biases generated
    # from the whole position) with this hidden size, 0 for none.
    heads: int = 4
    ffn_mult: int = 2
    smolgen: int = 0
    # Transformer only: a convolutional stem of this many residual blocks
    # (3x3, `channels` wide) before the encoder layers; 0 embeds the input
    # planes directly.
    stem_blocks: int = 0
    # Start the value head's output layer at zero, so a fresh net values
    # every position at 0. A fresh transformer otherwise gave about -0.1
    # to the side to move, which made passing look good to the search
    # (80% of first-generation targets, against ~35% for the conv nets).
    zero_value_init: bool = False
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


class Smolgen(nn.Module):
    """Lc0's smolgen: per-head (64, 64) attention biases generated from the
    whole position. Each square is compressed to a few values, the board's
    worth is mapped to a hidden vector per head, and `shared` (one linear
    layer used by every encoder layer) expands each to the 64x64 biases."""

    COMPRESS = 16

    def __init__(self, d, heads, hidden, shared):
        super().__init__()
        self.heads, self.hidden = heads, hidden
        self.compress = nn.Linear(d, self.COMPRESS, bias=False)
        self.fc1 = nn.Linear(64 * self.COMPRESS, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, heads * hidden)
        self.ln2 = nn.LayerNorm(heads * hidden)
        # A list keeps the shared layer out of this module's parameters, so
        # it's counted (and saved) once, by the net.
        self.shared = [shared]

    def forward(self, x):
        b = x.shape[0]
        h = self.compress(x).flatten(1)
        h = self.ln1(F.silu(self.fc1(h)))
        h = self.ln2(F.silu(self.fc2(h))).view(b, self.heads, self.hidden)
        return self.shared[0](h).view(b, self.heads, 64, 64)


class Attention(nn.Module):
    def __init__(self, d, heads, smolgen=None):
        super().__init__()
        assert d % heads == 0
        self.d, self.heads = d, heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.smolgen = smolgen

    def forward(self, x):
        b, t, d = x.shape
        h = self.heads
        q, k, v = self.qkv(x).view(b, t, 3, h, d // h).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2)) * (d // h) ** -0.5
        if self.smolgen is not None:
            s = s + self.smolgen(x)
        a = s.softmax(dim=-1) @ v
        return self.out(a.transpose(1, 2).reshape(b, t, d))

    def extra_macs(self):
        # Scores and the weighted sum: 64 x 64 x d each.
        return 2 * 64 * 64 * self.d


class EncoderLayer(nn.Module):
    """Pre-norm: x + attention(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d, heads, ffn_mult, smolgen=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, smolgen)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ffn_mult * d)
        self.ff2 = nn.Linear(ffn_mult * d, d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff2(F.relu(self.ff1(self.ln2(x))))


class Transformer(nn.Module):
    """The squares as 64 tokens: (B, planes, 8, 8) -> (B, d, 8, 8), so the
    convolutional heads work on it unchanged."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.channels
        self.embed = nn.Linear(d if cfg.stem_blocks else cfg.in_planes, d)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.smolgen_shared = nn.Linear(cfg.smolgen, 64 * 64) if cfg.smolgen else None

        def sg():
            return Smolgen(d, cfg.heads, cfg.smolgen, self.smolgen_shared) if cfg.smolgen else None

        self.layers = nn.ModuleList([EncoderLayer(d, cfg.heads, cfg.ffn_mult, sg()) for _ in range(cfg.blocks)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        b, d = x.shape[0], self.pos.shape[1]
        h = self.embed(x.flatten(2).transpose(1, 2)) + self.pos
        for layer in self.layers:
            h = layer(h)
        return self.ln(h).transpose(1, 2).reshape(b, d, 8, 8)


class Net(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        c, hc = cfg.channels, cfg.head_channels
        if cfg.block == "tf":
            if cfg.stem_blocks:
                self.stem = nn.Sequential(
                    nn.Conv2d(cfg.in_planes, c, 3, padding=1, bias=False),
                    *[Block(c) for _ in range(cfg.stem_blocks)],
                )
            else:
                self.stem = nn.Identity()
            self.blocks = Transformer(cfg)
        else:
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
        if cfg.zero_value_init:
            nn.init.zeros_(self.v_out.weight)
            nn.init.zeros_(self.v_out.bias)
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
    the library uses) and linear layer, and of attention's products."""
    macs = 0

    def conv_hook(m, inp, out):
        nonlocal macs
        k = m.kernel_size[0] * m.kernel_size[1]
        macs += out.shape[2] * out.shape[3] * m.out_channels * (m.in_channels // m.groups) * k

    def lin_hook(m, inp, out):
        nonlocal macs
        # Once per vector it's applied to (64 squares in a transformer).
        macs += m.in_features * (out.numel() // out.shape[0])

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
    macs += sum(m.extra_macs() for m in model.modules() if hasattr(m, "extra_macs"))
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
