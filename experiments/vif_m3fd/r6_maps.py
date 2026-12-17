"""Source-only reliability. Shift on the full image before any training crop."""

import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from r6_common import ROOT, SPLIT, read, save, sha, check, utc


def qmap(vis, exposure=False):
    y = vis.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    mean = lambda z: cv2.blur(z, (15, 15))
    mu = mean(y)
    q = np.clip((mu - 0.05) / 0.25, 0, 1)
    if not exposure:
        sat = mean(((y < 0.02) | (y > 0.98)).astype("f"))
        std = np.sqrt(np.maximum(mean(y * y) - mu**2, 0))
        high = y - cv2.GaussianBlur(y, (5, 5), 1)
        noise = 1.4826 * mean(cv2.medianBlur(abs(high - cv2.medianBlur(high, 5)), 5))
        q = q * (1 - sat) * std / (std + 2 * noise + 1e-8)
    return np.clip(cv2.GaussianBlur(q, (9, 9), 2), 0, 1)


def atomic(f, arr):
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_suffix(".partial")
    with t.open("wb") as out:
        np.save(out, arr, allow_pickle=False)
    t.replace(f)


def compute(item):
    base, k = item
    src = ROOT / "data/M3FD/train/vi" / (k + ".png")
    f = base / (k + ".npy")
    if not f.exists():
        cv2.setNumThreads(1)
        atomic(f, qmap(cv2.imread(str(src))[:, :, ::-1]))
    a = np.load(f, mmap_mode="r")
    check(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, f)
    return dict(id=k, mean=float(a.mean(dtype="d")), source=sha(src), digest=sha(f))


def build(run):
    start = time.monotonic()
    base = run / "cache/q"
    ids = read(SPLIT)["train"]
    with ProcessPoolExecutor(12) as pool:
        records = list(pool.map(compute, [(base, k) for k in ids], chunksize=4))
    save(base / "images.csv", records)
    save(
        base / "ready.json",
        dict(
            n=len(ids),
            average=np.mean([r["mean"] for r in records]),
            index=sha(base / "images.csv"),
            seconds=time.monotonic() - start,
        ),
    )
    print(utc(), read(base / "ready.json"))


def mix(f, v, q, kind):
    # BT.601 YCbCr in full-range float, written using RGB residuals.
    diff = v - f
    dy = (diff @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    x = f + q * {"R": diff, "Y": dy, "C": diff - dy}[kind]
    out = np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)
    delta = out.astype("f") / 255 - f
    return out, dict(
        clip=float(((x < 0) | (x > 1)).mean()),
        mae=float(abs(delta).mean()),
        drift=float(abs(delta @ np.array([0.299, 0.587, 0.114], np.float32)).mean()),
        retention=float(np.mean(q)),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
