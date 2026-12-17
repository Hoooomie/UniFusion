"""Four objectives in R6 order. Only the source map and scalar weights vary."""

import torch
from r6_loss import dense, weight_map

MAPS = {"local": "C3", "mean": "C1", "shift": "C2"}


def terms(fn, a, b, f, x, detail=False):
    f = f.float()
    _, grad, intensity, ssim = fn.fusion_terms(a, b, f)
    h, stats, c, _ = dense(a, b, f, "C3" if detail or x.map != "none" else "B1")
    wm = None if x.map == "none" else weight_map(c, MAPS[x.map])
    factor = None if wm is None else 1 - x.beta * wm
    if factor is not None or x.intensity != 20:
        error = (f - torch.maximum(a, b)).abs()
        intensity = x.intensity * (error if factor is None else error * factor).mean()
    values = (intensity, grad, ssim, h * x.lambda_vis)
    return values, stats, c, factor, h
