"""Symmetric source-contrast correction and FP32 objectives for round two."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from conflict_map import _luminance, edge_weight
from polarity_plan import RADII


class Prediction(NamedTuple):
    fused: torch.Tensor
    base: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor | None
    logits: torch.Tensor | None


def smooth(*images):
    return F.avg_pool2d(torch.cat([_luminance(x) for x in images], 1), 5, 1, 2, count_include_pad=False)


def edges(y):
    """Each actual, undirected edge once. Orientation is far minus near."""
    for r in RADII:
        for axis in (-1, -2):
            if y.size(axis) > r:
                yield axis, r


def endpoints(x, axis, r):
    n = x.size(axis) - r
    return x.narrow(axis, 0, n), x.narrow(axis, r, n)


def difference(x, axis, r):
    a, b = endpoints(x, axis, r)
    return b - a


def midpoint(x, axis, r):
    a, b = endpoints(x, axis, r)
    return (a + b) * 0.5


def choose(logits):
    # Exactly binary including in float32. A tie goes to visible.
    p = logits.sigmoid()
    return (logits > 0).float() + (p - p.detach())


def target(di, dv, g, method, ir):
    if method == "Mix":
        return g * di + (1 - g) * dv
    if method == "Stronger":
        return torch.where(di.abs() > dv.abs(), di, dv)

    # Interpolate the two *complete* choices. Differentiating sign() or
    # indexing with a hard Boolean would cut off the selector's gradient.
    def oriented(ref, other, share):
        if method == "Pick":
            return ref
        u = (1 + share) * 0.5
        if method == "Pos":
            return u * ref + (1 - u) * other
        if method == "Sign":
            return ref.sign() * (u * ref.abs() + (1 - u) * other.abs())
        raise ValueError(method)

    vis = oriented(dv, di, 1 - g)
    if ir is None:
        return vis
    return ir * oriented(di, dv, g) + (1 - ir) * vis


def transpose(edge, axis, r):
    pad = (r, 0, 0, 0) if axis == -1 else (0, 0, r, 0)
    return F.pad(edge, pad) - F.pad(edge, (pad[1], pad[0], pad[3], pad[2]))


def correct(a, b, base, gate, logits, *, method, scale=1.0, control="normal"):
    base = base.float()
    delta = torch.zeros_like(base[:, :1])
    if control == "off" or method == "Base":
        return Prediction(base, base, delta, gate, logits)
    if method == "Sharpen":
        delta = _luminance(base) - smooth(base)
    else:
        if control == "no_flip":
            method = "Pos"
        elif control in ("fixed_ir", "fixed_vis"):
            logits = torch.full_like(gate, 1.0 if control == "fixed_ir" else -1.0)
        elif control not in ("normal", "roll"):
            raise ValueError(control)
        y = smooth(a, b, base)
        for axis, r in edges(y):
            di, dv, df = difference(y, axis, r).chunk(3, dim=1)
            di, dv = di.detach(), dv.detach()
            weight = edge_weight(di * 255.0, dv * 255.0)
            if control == "roll":
                weight = weight.roll((weight.size(-2) // 2, weight.size(-1) // 2), (-2, -1))
            ir = choose(midpoint(logits, axis, r)) if logits is not None else None
            g = midpoint(gate, axis, r) if gate is not None else None
            t = target(di, dv, g, method, ir)
            delta = delta + transpose(weight * (t - df), axis, r)
        delta = delta * (scale / 24.0)
    return Prediction(base + delta, base, delta, gate, logits)


def contrast_loss(a, b, prediction, loss, *, distributed=False):
    """Normalize across the entire global batch, including empty local masks."""
    fused = prediction.fused.float()
    if loss == "L0":
        return fused.new_zeros(()), fused.new_zeros(())
    if loss not in ("Lall", "Lconf", "Ldir"):
        raise ValueError(loss)
    y = smooth(a, b, fused)
    num = fused.sum() * 0
    counts = fused.new_zeros(3)
    for axis, r in edges(y):
        di, dv, df = difference(y, axis, r).chunk(3, dim=1)
        # The shared smoothing operation also receives F. Keep source weights
        # completely outside autograd, including their global DDP denominator.
        di, dv = di.detach(), dv.detach()
        floor = torch.minimum(di.abs(), dv.abs())
        weight = edge_weight(di * 255.0, dv * 255.0, magnitude_only=loss == "Lall")
        achieved = df.abs()
        if loss == "Ldir":
            logits = prediction.logits
            ref = dv if logits is None else torch.where(midpoint(logits.detach(), axis, r) > 0, di, dv)
            achieved = ref.detach().sign() * df
        num = num + (weight * F.relu(floor - achieved)).sum()
        counts[0] += weight.sum()
        counts[1] += (weight > 0).sum()
        counts[2] += weight.numel()
    world = 1
    if distributed:
        torch.distributed.all_reduce(counts)
        world = torch.distributed.get_world_size()
    # DDP averages gradients, and the training logger averages the local numerators.
    return num * world / (counts[0] + 1e-8), counts[1] / counts[2].clamp_min(1)


def gradient_ratio(extra, original, fused):
    norms = torch.stack(
        [torch.autograd.grad(t, fused, retain_graph=True)[0].square().sum() for t in (extra, original)]
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(norms)
    return (norms[0] / norms[1].clamp_min(1e-30)).sqrt()
