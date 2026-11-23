"""Losses and the optimizer step."""

from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from .model import TURNS_LEFT_SCALE


@dataclass
class LossWeights:
    policy: float = 1.0
    soft_policy: float = 8.0
    opp_policy: float = 0.15
    value: float = 1.5
    stv: float = 0.5
    turns_left: float = 0.02
    reason: float = 0.1
    losses: float = 0.1
    future: float = 0.5
    final: float = 0.25

    def to_dict(self):
        return asdict(self)


def policy_ce(logits, target):
    return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def losses(out, batch, w: LossWeights):
    """Each term's loss (unweighted) and the weighted total."""
    terms = {}
    terms["policy"] = policy_ce(out["policy"], batch["policy"])
    terms["soft_policy"] = policy_ce(out["soft_policy"], batch["soft_policy"])
    opp = batch["opp_action"]
    has = opp >= 0
    if has.any():
        terms["opp_policy"] = F.cross_entropy(out["opp_policy"][has], opp[has])
    else:
        terms["opp_policy"] = out["policy"].sum() * 0
    terms["value"] = F.mse_loss(torch.tanh(out["value"]), batch["value"])
    terms["stv"] = F.mse_loss(out["stv"], batch["stv"])
    terms["turns_left"] = F.huber_loss(out["turns_left"], batch["turns_left"] / TURNS_LEFT_SCALE)
    known = batch["reason"] >= 0
    terms["reason"] = (F.cross_entropy(out["reason"][known], batch["reason"][known]) if known.any()
                       else out["reason"].sum() * 0.0)
    terms["losses"] = F.mse_loss(out["losses"], batch["losses"])
    terms["future"] = F.cross_entropy(out["future"].flatten(2), batch["future"])
    terms["final"] = F.cross_entropy(out["final"].flatten(2), batch["final"])
    total = sum(getattr(w, k) * v for k, v in terms.items())
    return total, terms


def make_optimizer(model, lr, kind="sgd", weight_decay=None, momentum=0.9):
    """SGD with Nesterov momentum (the default), or AdamW ("adamw"). Biases
    and norm parameters get no weight decay. AdamW's decay is decoupled
    (scaled by the learning rate), so its default is larger."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    if kind == "adamw":
        wd = 1e-4 if weight_decay is None else weight_decay
        groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr)
    if kind != "sgd":
        raise ValueError(f"unknown optimizer {kind!r}")
    wd = 3e-5 if weight_decay is None else weight_decay
    return torch.optim.SGD(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        momentum=momentum,
        nesterov=True,
    )


def ema_decay(decay, step, warmup):
    """The EMA's decay at training step ``step`` (0-based, counted over
    the whole run): ``min(decay, (1 + step) / (warmup + step))``. Early
    in a run this averages over roughly the last 1/(warmup - 1) of the
    steps so far instead of a fixed span, so the EMA doesn't lag a net
    that is still changing fast. ``warmup`` 0 gives ``decay`` always."""
    if warmup <= 0:
        return decay
    return min(decay, (1.0 + step) / (warmup + step))


@torch.no_grad()
def ema_update(ema, model, decay):
    """Move ``ema``'s weights and batch-norm statistics toward ``model``'s:
    ema = decay * ema + (1 - decay) * model. Integer buffers (batch
    counts) are copied. In place, so a CUDA graph of ``ema`` sees it."""
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1.0 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        if e.dtype.is_floating_point:
            e.lerp_(b, 1.0 - decay)
        else:
            e.copy_(b)


def train_step(model, opt, batch, w: LossWeights, clip=5.0):
    model.train()
    out = model(batch["x"], aux=True)
    total, terms = losses(out, batch, w)
    opt.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return float(total.detach()), {k: float(v.detach()) for k, v in terms.items()}
