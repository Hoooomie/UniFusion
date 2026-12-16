"""Re-score immutable, pre-correction PNGs without modifying the archived R4 results."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from r3_common import ROOT, check, read, save, sha, utc
from r4_data import QUALITY, SIZES, indexed, pairs
from r5_data import cells, checkpoint, old, original, raw, work
from r5_train import R4


def replay_ids():
    for d in SIZES:
        ids = list(pairs(d))
        for i in (0, len(ids) // 2, -1):
            yield d, ids[i]
        if d == "RoadScene":
            yield d, "Road221_FLIR_06974"


def check_replay(run, c):
    sample = read(run / "regression" / (c + ".json"))
    records = sample["records"]
    check(old(c) and sample["sha256"] == checkpoint(run, c), c)
    check([(r["dataset"], r["id"]) for r in records] == list(replay_ids()), c)
    errors = [float(r["error"]) for r in records]
    check(all(0 <= error < 1e-8 for error in errors), c)
    return errors


def quality_path(run, c, d):
    # Never write corrected metrics to the archived R4 tree.
    return work(run, c, d) / "quality.csv"


def base(run, c, d):
    if old(c):
        return indexed(work(R4, old(c), d) / "quality.csv", pairs(d), QUALITY)
    return original(run, c, d)


def independent_qy(paths):
    """Separable SciPy reference for checking real images from either torch backend."""
    from scipy.ndimage import gaussian_filter

    def smooth(x):
        return gaussian_filter(x, sigma=1.5, radius=3, mode="constant", cval=0)

    imgs = []
    for path in paths:
        with Image.open(path) as image:
            imgs.append(np.asarray(image.convert("L"), dtype=np.float64))
    mu = [smooth(img) for img in imgs]
    var = [np.maximum(smooth(x * x) - m * m, 0) for x, m in zip(imgs, mu)]

    def ssim(i, j):
        cov = smooth(imgs[i] * imgs[j]) - mu[i] * mu[j]
        cov[(var[i] == 0) | (var[j] == 0)] = 0
        luminance = (2 * mu[i] * mu[j] + 1e-4) / (mu[i] ** 2 + mu[j] ** 2 + 1e-4)
        return luminance * (2 * cov + 9e-4) / (var[i] + var[j] + 9e-4)

    a, b = ssim(0, 2), ssim(1, 2)
    w = var[0] / (var[0] + var[1] + 1e-10)
    return float(np.where(ssim(0, 1) >= 0.75, w * a + (1 - w) * b, np.maximum(a, b)).mean())


def missing_qy(run, c, d):
    return "Qy_legacy" not in next(iter(base(run, c, d).values()))


def rescore(args):
    import torch
    from Metric_torch import Qy_function
    from r4_eval import gray

    k, a, b, fused = args
    with torch.inference_mode():
        v = Qy_function(*(torch.from_numpy(gray(p)) for p in (a, b, fused)))
    return {"id": k, "sha256": sha(fused), "Qy": v}


def backfill(run, stage, workers=12):
    pending = []
    version = sha(ROOT / "Metric/Metric_torch.py")
    for c in cells(stage):
        for d in SIZES:
            if not missing_qy(run, c, d):
                continue
            file = work(run, c, d) / "qy_corrected.csv"
            if file.is_file():
                data = indexed(file, pairs(d), ("Qy",))
                check(all(r["implementation"] == version for r in data.values()), file)
                continue
            pending.append((file, raw(run, c, d) / "fused", d))
    if not pending:
        return

    import compare  # noqa: F401  Set up the project metric import path before forking.
    import torch

    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for file, folder, d in pending:
            todo = [(k, a, b, folder / (k + ".png")) for k, (a, b) in pairs(d).items()]
            save(file, [dict(row, implementation=version) for row in pool.map(rescore, todo)])
            indexed(file, pairs(d), ("Qy",))
            print(utc(), file, flush=True)


def corrected(run, c, d, q):
    """Use new dual-score rows or match corrected scores to old PNG digests."""
    if "Qy_legacy" not in next(iter(q.values())):
        extra = indexed(work(run, c, d) / "qy_corrected.csv", pairs(d), ("Qy",))
        version = sha(ROOT / "Metric/Metric_torch.py")
        for k, r in q.items():
            check(extra[k]["sha256"] == r["sha256"] and extra[k]["implementation"] == version, k)
            r["Qy_legacy"], r["Qy"] = r["Qy"], extra[k]["Qy"]
    return q


if __name__ == "__main__":
    import sys

    backfill(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
