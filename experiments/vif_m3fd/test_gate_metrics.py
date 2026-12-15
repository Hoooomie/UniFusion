"""Small CPU checks for source sampling, AP, and one-to-one matching."""

import numpy as np
from gate_detection import ap_samples, match
from gate_stats import flank_statistics
from gate_windows import contrast


def test_blocked_background():
    image = np.array([[200, 200, 50, 50], [200, 200, 200, 200]])
    mask = np.zeros_like(image, dtype=bool)
    mask[1] = True
    assert contrast(image, [0, 0, 2, 2], [2, 0, 4, 2], mask) == 150


def test_image_weighting():
    rows = [
        {"id": i, "sign": "opp", "strength": 20, "deficit": d, "ir": 20, "vis": -20, "fusion": 20 - d}
        for i, d in (("a", 15), ("a", 5), ("b", 0))
    ]
    w = np.array([[1, 1, 1], [1, 0, 2], [0, 0, 3]])
    m = flank_statistics(["a", "b", "c"], w, rows)
    np.testing.assert_allclose(m["opp_D"], [5, 10, np.nan])
    np.testing.assert_allclose(m["opp_gt0"], [2 / 3, 1, np.nan])
    assert np.isnan(m["same_D"]).all()


def test_recluster_ap():
    pred = {
        "labels": [1, 1, 1, 3],
        "scores": [0.7, 0.9, 0.6, 0.95],
        "boxes": [[0, 0, 10, 10], [0, 0, 6, 10], [0, 0, 10, 10], [0, 0, 10, 10]],
    }
    scores, hit, person = match(pred, [("People", [0, 0, 10, 10])], "People")
    np.testing.assert_allclose(scores, [0.9, 0.7, 0.6])
    np.testing.assert_array_equal(hit[:, 0], [True, False, False])
    np.testing.assert_array_equal(hit[:, -1], [False, True, False])
    np.testing.assert_allclose(person, [0.9])
    # Resampling either image twice also doubles its predictions and ground truth.
    weights = np.array([[1, 1], [2, 0], [0, 2]], dtype=np.float32)
    s = ap_samples(np.array([0, 1, 0]), np.array([False, True, True]), np.array([1, 1]), weights)
    np.testing.assert_allclose(s, [2 / 3, 0.5, 1])


def test_repeated_image_bootstrap():
    rng = np.random.default_rng(3)
    index = rng.integers(0, 12, size=200)
    hits = rng.random(200) < 0.15
    counts = np.bincount(index[hits], minlength=12) + 1
    weights = rng.multinomial(12, [1 / 12] * 12, size=100).astype(np.float32)
    predicted = ap_samples(index, hits, counts, weights)
    for n, w in enumerate(weights):
        binary = np.repeat(hits, w[index].astype(int))
        tp = binary.cumsum()
        prec = tp / np.arange(1, len(tp) + 1)
        expected = np.mean([prec[tp * 100 >= q * (w @ counts)].max(initial=0) for q in range(101)])
        np.testing.assert_allclose(predicted[n], expected)
