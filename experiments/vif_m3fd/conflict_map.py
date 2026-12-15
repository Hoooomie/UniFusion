"""Source-only contrast conflict features for the UniFusion IVIF experiments."""

import torch
import torch.nn.functional as F


def _luminance(x):
    if x.ndim != 4 or x.size(1) not in (1, 3) or not x.is_floating_point():
        raise ValueError("Expected floating-point BCHW grayscale or RGB in [0, 1].")
    x = x.float()
    if x.size(1) == 1:
        return x
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def edge_weight(di, dv, low=5., high=20., magnitude_only=False):
    """Shared per-edge prior. Both differences are in 8-bit luminance units."""
    strength = torch.minimum(di.abs(), dv.abs())
    weight = ((strength - low) / (high - low)).clamp_(0, 1)
    if not magnitude_only:
        weight.mul_(di * dv < 0)
    return weight


@torch.no_grad()
def conflict_map(ir, vis, radii=(8, 16, 32), *, directional=False, stride=8,
                 low=5., high=20., magnitude_only=False):
    """Compute the fixed prior before encoder normalization or reflect padding.

    Inputs are aligned Bx{1,3}xHxW floats in [0,1]. Thresholds use 8-bit units.
    Output is FP32 BxCxceil(H/stride)xceil(W/stride). Use stride=1 for full size.
    Each radius gives one valid-direction mean or four separate channels in
    left, right, up, down order. Missing directions are zero in the latter.
    magnitude_only=True drops the sign check for an equal-width control.
    """
    if not radii or any(not isinstance(r, int) or r < 1 for r in radii):
        raise ValueError("radii must contain positive integer offsets.")
    if not isinstance(stride, int) or stride < 1 or not 0 <= low < high:
        raise ValueError("Require stride >= 1 and 0 <= low < high.")
    i, v = _luminance(ir), _luminance(vis)
    if i.shape != v.shape or i.device != v.device:
        raise ValueError("IR and VIS must share batch, spatial size and device.")
    # Keep only real samples in border windows. Never wrap through an edge.
    y = F.avg_pool2d(torch.cat((i, v), dim=1) * 255., 5, 1, 2, count_include_pad=False)
    batch, _, height, width = y.shape
    features = []
    for r in radii:
        scores = y.new_zeros((batch, 4, height, width))
        valid = y.new_zeros((1, 1, height, width))
        # Reversing a pair negates both differences, so its score can be reused.
        for axis, size, backward in ((3, width, 0), (2, height, 2)):
            if size <= r:
                continue
            length = size - r
            di, dv = (y.narrow(axis, r, length) - y.narrow(axis, 0, length)).chunk(2, 1)
            weight = edge_weight(di, dv, low, high, magnitude_only)
            for start, channel in ((r, backward), (0, backward + 1)):
                scores[:, channel:channel + 1].narrow(axis, start, length).copy_(weight)
                valid.narrow(axis, start, length).add_(1)
        if not directional:
            scores = scores.sum(dim=1, keepdim=True) / valid.clamp_min_(1)
        if stride > 1:
            scores = F.avg_pool2d(scores, stride, stride, ceil_mode=True, count_include_pad=False)
        features.append(scores)
    return torch.cat(features, dim=1)
