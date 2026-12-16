"""Training-only direction supervision, and matched inference interventions."""

import torch
import torch.nn.functional as F
from conflict_map import _luminance, edge_weight
from polarity import difference, edges, midpoint, smooth, transpose
from torch import distributed as dist
from torch import nn

EXTRAS = ("none", "VecMax", "AxisMax", "matched", "scrambled", "switch", "shared", "opposed")
METRICS = (
    "contrast",
    "valid_edge_fraction",
    "weight_sum",
    "active_hinge_fraction",
    "ir_selection",
    "output_grad_norm_ratio",
    "measurements",
)


def hinge(i, v, f, mode, bright=None):
    floor = torch.minimum(i.abs(), v.abs())
    use_ir = torch.full_like(i, mode == "IR", dtype=torch.bool)
    if mode == "switch":
        use_ir = ((bright < 32) | (bright > 223)) & (i.abs() > v.abs())
    actual = f.abs() if mode == "Lconf" else torch.where(use_ir, i, v).sign() * f
    return F.relu(floor - actual), use_ir


def signed(x):
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    return F.conv2d(_luminance(x), torch.stack((k, -k.T))[:, None])


def objective(a, b, fused, loss, extra="none", distributed=False):
    f = fused.float()
    zero = f.sum() * 0
    if extra in ("VecMax", "AxisMax"):
        i, v = signed(a.detach()), signed(b.detach())
        norm = lambda x: x.square().sum(1, keepdim=True) if extra == "VecMax" else x.abs()
        target = torch.where(norm(i) > norm(v), i, v)
        return F.l1_loss(signed(f), target), f.new_zeros(4)
    if loss == "L0":
        return zero, f.new_zeros(4)
    y = smooth(a.detach(), b.detach(), f)
    num = zero
    counts = f.new_zeros(5)
    for axis, r in edges(y):
        i, v, df = difference(y, axis, r).chunk(3, 1)
        i, v = i.detach(), v.detach()
        w = edge_weight(i * 255, v * 255)
        bright = midpoint(y[:, 1:2].detach(), axis, r) * 255 if extra == "switch" else None
        term, ir = hinge(i, v, df, "switch" if bright is not None else loss, bright)
        num = num + (term * w).sum()
        counts[0] += w.sum()
        counts[1] += (w > 0).sum()
        counts[2] += w.numel()
        counts[3] += ((term.detach() > 0) & (w > 0)).sum()
        counts[4] += (w * ir).sum()
    if distributed:
        dist.all_reduce(counts)
    den, positive, total, active, ir = counts
    stats = torch.stack(
        [positive / total.clamp_min(1), den, active / positive.clamp_min(1), ir / (den + 1e-8)]
    )
    return num * (dist.get_world_size() if distributed else 1) / (den + 1e-8), stats


def target(i, v, mode):
    direction, mag = mode.split("-")
    a, b = i.abs(), v.abs()
    amp = {"min": torch.minimum(a, b), "max": torch.maximum(a, b), "mean": (a + b) / 2}[mag]
    return (i if direction == "I" else v).sign() * amp


def interventions(a, b, f):
    f = f.float()
    y = smooth(a, b, f)
    delta = {s + "-" + m: torch.zeros_like(f[:, :1]) for s in ("V", "I") for m in ("min", "mean", "max")}
    for axis, r in edges(y):
        i, v, df = difference(y, axis, r).chunk(3, 1)
        w = edge_weight(i * 255, v * 255)
        for key, d in delta.items():
            d.add_(transpose(w * (target(i, v, key) - df), axis, r))
    return {key: f + d / 24 for key, d in delta.items()}


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 384))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, z):
        return z + self.layers(z)


def configure(model, mode, extra, adapter=None):
    model.r3_token_mode = mode
    if extra in ("shared", "opposed"):
        model.gate.value_conflict = nn.Conv2d(3, 8, 1, bias=False)
        nn.init.zeros_(model.gate.value_conflict.weight)
        model.gate.r3_gain = extra
    if extra in ("matched", "scrambled"):
        model.ir_adapter = Adapter().requires_grad_(False).eval()
        if adapter:
            model.ir_adapter.load_state_dict(
                torch.load(adapter, map_location="cpu", weights_only=True), strict=True
            )
