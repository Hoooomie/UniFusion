"""R6 training terms. No labels or model-dependent targets."""

import torch
from torch import distributed as dist
import torch.nn.functional as F
from polarity import difference, smooth
from conflict_map import _luminance, edge_weight
from r3_loss import objective


def reduce(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def both(x, axis, r):
    pad = (r, 0, 0, 0) if axis == -1 else (0, 0, r, 0)
    return F.pad(x, pad) + F.pad(x, (pad[1], pad[0], pad[3], pad[2]))


def same_edges(i, v):
    # Match counts without replacement within axis, distance, VIS sign and contrast bins.
    m = torch.minimum(i.abs(), v.abs()) * 255
    index = (m.div(5).long().clamp(max=20) + 21 * (v > 0)).flatten()
    pos = (i * v < 0).flatten()
    candidates = ((i * v > 0) & (m > 5 / 255 * 255)).flatten()
    counts = torch.bincount(index[pos], minlength=42)
    idx = torch.where(candidates)[0]
    idx = idx[index[idx].argsort(stable=True)]
    start = torch.bincount(index[idx], minlength=42).cumsum(0)
    ranks = (
        torch.arange(idx.numel(), device=i.device)
        - F.pad(start[:-1], (1, 0))[index[idx]]
    )
    mask = torch.zeros_like(pos)
    mask[idx] = ranks < counts[index[idx]]
    return mask.reshape_as(i)


def summarize(num, stats):
    vals = reduce(torch.stack(stats).detach())
    den = vals[0]
    return num * world() / (den + 1e-8), vals


def dense(a, b, f, kind="B1", band=None, detail=False):
    fine = kind == "fine"
    y = (
        smooth(a, b, f, torch.maximum(a, b))
        if not fine
        else F.avg_pool2d(
            torch.cat([_luminance(z) for z in (a, b, f, torch.maximum(a, b))], 1),
            3,
            1,
            1,
            count_include_pad=False,
        )
    )
    num = f.sum() * 0
    vals = f.new_zeros(7)
    conflict = kind in ("C1", "C2", "C3", "CX", "J1")
    if conflict:
        accum = torch.zeros_like(y[:, :2])
    groups = {}
    for r in (2, 4) if fine else (8, 16, 32):
        for axis in (-1, -2):
            i, v, df, t = difference(y, axis, r).chunk(4, 1)
            i, v, t = i.detach(), v.detach(), t.detach()
            w = edge_weight(255 * i, 255 * v)
            if kind == "D5":
                w = edge_weight(255 * i, 255 * v, magnitude_only=True) * same_edges(
                    i, v
                )
            if band is not None:
                w = w * band.narrow(axis, r // 2, band.shape[axis] - r)
            m = (
                (i.abs() + v.abs()) / 2
                if kind == "D4"
                else torch.minimum(i.abs(), v.abs())
            )
            h = F.relu(m - (df.abs() if kind == "D6" else v.sign() * df))
            gap = F.relu(m - v.sign() * t)
            term = (w * h).sum()
            num = num + term
            valid = w > 0
            if conflict:
                accum += both(
                    torch.cat((w * (255 * gap / 20).clamp(max=1), w), 1), axis, r
                )
            row = torch.stack(
                [
                    w.sum(),
                    valid.sum(),
                    w.new_tensor(w.numel()),
                    ((h.detach() > 0) & valid).sum(),
                    (w * gap).sum(),
                    term.detach(),
                    (w * (gap > 1e-7)).sum(),
                ]
            )
            vals += row
            if detail:
                groups[f"{axis}/{r}"] = (term, row)
    c = None
    if conflict:
        # Adjoint of the cropped 5x5 mean, accounting for the truncated support at borders.
        n = F.avg_pool2d(torch.ones_like(accum[:, :1]), 5, 1, 2, divisor_override=1)
        u, z = F.avg_pool2d(accum / n, 5, 1, 2, divisor_override=1).chunk(2, 1)
        c = (u / (z + 1e-8)).detach()
    value, stats = summarize(num, list(vals))
    return value, stats, c, groups


def weight_map(c, arm):
    if arm == "C1":
        return c.mean((-2, -1), keepdim=True).expand_as(c)
    h, w = c.shape[-2:]
    if arm == "C2":
        return c.roll((h // 2, w // 2), (-2, -1))
    if arm == "CX":
        z = F.pixel_unshuffle(c, 32)
        return F.pixel_shuffle(
            z.flatten(2)[
                :, :, [5, 11, 12, 6, 9, 15, 0, 10, 13, 3, 4, 14, 1, 7, 8, 2]
            ].reshape_as(z),
            32,
        )
    return c


class Gather(torch.autograd.Function):
    """Stable transpose even when several relations share a pixel."""

    @staticmethod
    def forward(ctx, x, index):
        ctx.save_for_backward(index)
        ctx.n = x.numel()
        return x[index]

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        order = torch.argsort(idx, stable=True)
        keys, lengths = torch.unique_consecutive(idx[order], return_counts=True)
        result = grad.new_zeros(ctx.n)
        if keys.numel():
            result[keys] = torch.segment_reduce(grad[order], "sum", lengths=lengths)
        return result, None


def sparse(a, b, f, pack, arm):
    pos, ipos, coeff, lens, q = pack
    if lens.numel():
        # Each relation is a contiguous signed list of its two frozen supports.
        def value(x, idx):
            return torch.segment_reduce(
                Gather.apply(_luminance(x).flatten(), idx) * coeff, "sum", lengths=lens
            )

        i, v, df, t = (
            value(a, ipos),
            value(b, pos),
            value(f, pos),
            value(torch.maximum(a, b), pos),
        )
    else:
        i = v = t = q
        df = f.flatten()[:0]
    ir = arm == "IR"
    w = (
        q * ((i.abs() * 255 - 5) / 15).clamp(0, 1)
        if ir
        else q * edge_weight(i * 255, v * 255)
    )
    m = 0.5 * i.abs() if ir else torch.minimum(i.abs(), v.abs())
    h = F.relu(m - (df.abs() if ir or arm == "P7" else v.sign() * df))
    gap = F.relu(m - (t.abs() if ir or arm == "P7" else v.sign() * t))
    num = (w * h).sum()
    return summarize(
        num,
        [
            w.sum(),
            (w > 0).sum(),
            w.new_tensor(w.numel()),
            ((w > 0) & (h > 0)).sum(),
            (w * gap).sum(),
            num.detach(),
            (w * (gap > 1e-7)).sum(),
        ],
    )


def loss(fn, a, b, f, arm, aux, scale=1.0, detail=False):
    f = f.float()
    base, grad, intensity, ssim = fn.fusion_terms(a, b, f)
    t = torch.maximum(a, b)
    extras = {}
    groups = {}
    if arm.startswith("P") and arm != "P1" or arm in ("C4", "C5", "J1", "J2"):
        h, stats = sparse(a, b, f, aux["rel"], arm)
        extra = h * scale
        if arm == "P8":
            extra = 0.5 * (
                extra + objective(a, b, f, "VIS", distributed=dist.is_initialized())[0]
            )
        if arm == "P9":
            ir, counts = sparse(a, b, f, aux["ir"], "IR")
            extra = 0.8 * extra + 0.2 * ir
            extras["ir"] = counts
        if arm == "C5":
            extra = f.sum() * 0
    else:
        h, stats, c, groups = dense(a, b, f, arm, aux.get("band"), detail)
        extra = h * {"D1": 0.5, "D2": 2.0, "P1": scale}.get(arm, 1.0)
        if arm == "D3":
            fine, counts, _, _ = dense(a, b, f, "fine")
            extra = 0.75 * h + 0.25 * fine
            extras["fine"] = counts
    if arm in ("C1", "C2", "C3", "CX", "J1"):
        if arm == "J1":
            c = dense(a, b, f, "J1")[2]
        wm = weight_map(c, arm)
        intensity = 20 * ((1 - 0.5 * wm) * (f - t).abs()).mean()
        centered = c - c.mean((-1, -2), keepdim=True)
        rolled = weight_map(centered, "C2")
        extras["map"] = torch.stack(
            [
                c.mean(),
                wm.mean(),
                centered.square().mean().sqrt(),
                (centered * rolled).mean() / (centered.square().mean() + 1e-12),
            ]
        )
    if arm.startswith("A") or arm == "J2":
        q = aux["q"]
        delta = b - t
        if arm == "A5":
            delta = delta - _luminance(delta)
        intensity = 20 * F.l1_loss(f, (t + 0.5 * q * delta).clamp(0, 1))
        extras["retained"] = torch.stack(
            [q.mean() * 0.5, (q * delta).abs().mean() * 0.5]
        )
    if arm in ("C4", "C5"):
        intensity = 20 * F.l1_loss(f, aux["target"])
    return (intensity, grad, ssim, extra), stats, extras, groups


def project(grads):
    u, v = grads[0], grads[3]
    dot = torch.dot(u, v).clamp(max=0)
    return (
        u
        - v * (dot / v.square().sum().clamp_min(1e-20))
        + v
        - u * (dot / u.square().sum().clamp_min(1e-20))
        + grads[1]
        + grads[2]
    )
