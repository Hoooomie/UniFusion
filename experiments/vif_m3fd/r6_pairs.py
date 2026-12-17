"""Collate complete, transformed supports. P4R/P4S use exactly the P3/P5 subset."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from utils.utils_image import augment_img


@lru_cache(8)
def lookup(mode):
    return np.argsort(augment_img(np.arange(128**2).reshape(128, 128), mode).ravel())


def load_rel(run, k, group="train"):
    with np.load(run / "cache/rel" / group / (k + ".npz"), allow_pickle=False) as f:
        return dict(f)


def derange(reg, feat, n, area, points, radius):
    # Fixed points are explicit rejections; the remaining assignments form closed cycles.
    dist = np.linalg.norm(points[:, None] - points[None], axis=-1)
    log_area = np.log2(area[:, 1])
    strength = np.abs(feat[:, :2])

    def delta(v):
        return np.abs(v[:, None] - v[None])

    cost = (
        dist / 24
        + delta(log_area) / 2
        + delta(feat[:, 2:]).mean(-1) / 30
        + delta(strength).mean(-1) / 20
    )
    cost += (
        2 * (1 - abs(n @ n.T))
        + delta(np.log2(radius))
        + (reg[:, 0, None] != reg[None, :, 0])
    )
    # Orientations follow the same first/second convention on each segment.
    valid = (
        (dist >= 7)
        & (dist <= 90)
        & (reg[:, 1, None] != reg[None, :, 1])
        & (reg[:, 0, None] != reg[None, :, 1])
    )
    valid &= (np.sign(feat[:, None, :2]) == np.sign(feat[None, :, :2])).all(-1)
    cost[~valid] = 1e6
    np.fill_diagonal(cost, 200.0)
    a, b = linear_sum_assignment(cost)
    return dict(zip(a[a != b], b[a != b]))


def packs(rows, m):
    flat = lambda idx: lookup(m)[idx[:, 0] * 128 + idx[:, 1]]
    if not rows:
        return tuple(
            np.empty(0, dtype=d) for d in ("int64", "int64", "f", "int64", "f")
        )
    coords, ir, weights, q = zip(*rows)
    return (
        flat(np.concatenate(coords)),
        flat(np.concatenate(ir)),
        np.concatenate(weights).astype("f"),
        np.array(list(map(len, weights)), dtype="int64"),
        np.array(q, "f"),
    )


def subsets(z, h, w):
    start = np.array([h, w])
    local = z["p"] - start
    idx = np.where(((local >= 0) & (local < 128)).all(1))[0]
    ids = []
    for i in idx:
        pix = z["pix"][slice(*z["ptr"][i : i + 2])] - start
        if (
            pix.min() >= 0
            and pix.max() < 128
            and (pix + z["d"][i]).min() >= 0
            and (pix + z["d"][i]).max() < 128
        ):
            ids.append(i)
    return np.array(ids, dtype=int)


def adapt(z, h, w, m, arm, ids=None):
    if ids is None:
        ids = subsets(z, h, w)
    start = np.array([h, w])
    kind = z["kind"][ids]
    ids = ids[
        (kind == 2) if arm == "IR" else (kind != 2) if arm == "P6" else (kind == 0)
    ]
    pts = z["p"][ids] - start
    band = np.zeros((128, 128), "uint8")
    band[tuple(pts.T)] = 1
    if arm == "P1":
        kernel = (np.sum(np.mgrid[-3:4, -3:4] ** 2, 0) <= 9).astype("uint8")
        return dict(band=augment_img(cv2.dilate(band, kernel), m).copy()[None])
    feat = z["features"][ids]
    valid = (feat[:, 0] * feat[:, 1] < 0) & (abs(feat[:, :2]).min(1) > 5)
    if arm in ("P5", "P4S"):
        use = ids[valid]
        match = derange(
            *(z[k][use] for k in ("reg", "features", "n", "area", "p", "radius"))
        )
        donor = {use[i]: use[j] for i, j in match.items()}
    if arm in ("P3", "P4R"):
        rings = dict(zip(z["rkey"], range(len(z["rkey"]))))

    def support(i):
        sl = slice(*z["ptr"][i : i + 2])
        p = z["pix"][sl] - start
        return p, p + z["d"][i], z["coef"][sl]

    def inside(p):
        return len(p) > 0 and p.min() >= 0 and p.max() < 128

    batches = []
    kept = 0
    for i, pt, vld in zip(ids, pts, valid):
        reg = tuple(sorted(z["reg"][i]))
        offset = z["d"][i]
        p, ir, coef = support(i)
        if arm == "P6":
            ir = p
        if arm == "P2":
            r = int(z["radius"][i])
            offsets = disk(r)
            side = offsets @ z["n"][i]
            pos, neg = side < -1e-5, side > 1e-5
            p = pt + offsets[pos | neg]
            ir = p + offset
            if not inside(p) or not inside(ir):
                continue
            coef = (pos / pos.sum() - neg / neg.sum())[pos | neg]
        if arm in ("P3", "P4R"):
            if any(k not in rings for k in reg):
                continue
            both = []
            for side, k in enumerate(z["reg"][i]):
                j = rings[k]
                rim = z["ring"][slice(*z["rptr"][j : j + 2])] - start
                if not inside(rim) or not inside(rim + offset):
                    break
                keep = coef > 0 if not side else coef < 0
                both.append(
                    (
                        np.vstack((p[keep], rim)),
                        np.vstack((ir[keep], rim + offset)),
                        np.r_[abs(coef[keep]), np.full(len(rim), -1 / len(rim))],
                    )
                )
            if len(both) < 2:
                continue
            if arm == "P3":
                batches.append((reg, both))
                kept += int(vld)
                continue
        if arm in ("P5", "P4S"):
            if i not in donor:
                continue
            if arm == "P5":
                p2, ir2, c2 = support(donor[i])
                plus, minus = coef > 0, c2 < 0
                p = np.vstack((p[plus], p2[minus]))
                ir = np.vstack((ir[plus], ir2[minus]))
                coef = np.r_[coef[plus], c2[minus]]
        batches.append((reg, [(p, ir, coef)]))
        kept += int(vld)
    counts = Counter(k for k, v in batches)
    rows = [
        (*record, 1 / (len(items) * counts[k]))
        for k, items in batches
        for record in items
    ]
    return dict(
        rel=packs(rows, m),
        coverage=np.array([len(ids), sum(valid), len(batches), kept], dtype="int64"),
    )


@lru_cache(3)
def disk(r):
    offsets = np.stack(np.mgrid[-r : r + 1, -r : r + 1], axis=-1).reshape(-1, 2)
    return offsets[(offsets**2).sum(1) <= r * r]


def crop(run, k, h, w, m, arm):
    z = load_rel(run, k)
    ids = subsets(z, h, w)
    data = adapt(z, h, w, m, arm, ids)
    if arm == "P9":
        data["ir"] = adapt(z, h, w, m, "IR", ids)["rel"]
    return data
