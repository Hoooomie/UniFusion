"""Check the actual local statistics, including the formerly hidden constant-image failure."""

import compare  # noqa: F401  Install the repository metric import path.
import numpy as np
import pytest
import torch
from Metric_torch import Qy_function, _qy_moments, _qy_window
from r3_eval import quality
from scipy.signal import convolve2d


def test_qy_window_and_unit_image():
    window = _qy_window("cpu")
    assert window.shape == (1, 1, 7, 7)
    assert window.sum().item() == pytest.approx(1, abs=1e-14)
    assert torch.equal(window, window.transpose(-1, -2))
    assert window[0, 0, 3, 3] > window[0, 0, 0, 3] > window[0, 0, 0, 0]
    ones = torch.ones(1, 1, 17, 19, dtype=torch.double)
    for legacy, expected in [(False, (1, 0)), (True, (7, -42))]:
        moments = _qy_moments(ones, _qy_window("cpu", legacy=legacy), legacy=legacy)
        for field, value in zip(moments, expected):
            torch.testing.assert_close(
                field[..., 3:-3, 3:-3], torch.full_like(ones[..., 3:-3, 3:-3], value), atol=1e-12, rtol=0
            )


def test_qy_constant_identity():
    for v in (0.0, 1.0, 100.0, 255.0):
        image = torch.full((19, 23), v)
        assert Qy_function(image, image, image) == pytest.approx(1.0, abs=1e-12)


def reference(images, legacy):
    x, y = np.mgrid[-3:4, -3:4]
    window = np.exp(-(x * x + y * y) / 4.5)
    window /= window.sum()
    if legacy:
        window = np.tile(window.sum(0), (7, 1))

    def local(x):
        return convolve2d(x, window, mode="same", boundary="fill", fillvalue=0)

    means = [local(x) for x in images]
    variances = [local(x * x) - m * m for x, m in zip(images, means)]

    def ssim(i, j):
        a, b = means[i], means[j]
        covariance = local(images[i] * images[j]) - a * b
        return (
            (2 * a * b + 1e-4)
            / (a * a + b * b + 1e-4)
            * (2 * covariance + 9e-4)
            / (variances[i] + variances[j] + 9e-4)
        )

    ir, vi = ssim(0, 2), ssim(1, 2)
    w = variances[0] / (variances[0] + variances[1] + 1e-10)
    return np.where(ssim(0, 1) >= 0.75, w * ir + (1 - w) * vi, np.maximum(ir, vi)).mean()


@pytest.mark.parametrize("correlated", [False, True])
def test_qy_independent_2d_reference(correlated):
    a, b, fused = np.random.default_rng(42).integers(0, 256, size=(3, 129, 141)).astype(np.float64)
    if correlated:
        b = np.rint(0.9 * a + 0.1 * b)
    images = [a, b, fused]
    tensors = list(map(torch.from_numpy, images))
    corrected = Qy_function(*tensors)
    assert corrected == pytest.approx(reference(images, False), abs=1e-12)
    assert corrected == pytest.approx(Qy_function(*(x.T for x in tensors)), abs=1e-12)
    both = quality(*[x.astype(np.uint8) for x in images], "cpu", qy="both")
    assert both["Qy"] == pytest.approx(corrected, abs=1e-12)
    assert both["Qy_legacy"] == pytest.approx(reference(images, True), abs=1e-12)
    assert abs(corrected - both["Qy_legacy"]) > 1e-3
