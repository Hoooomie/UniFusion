"""Paired, reusable image and cluster draws. Recompute AP envelopes and pixel ratios."""

import sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from PIL import Image
from r3_common import MSRS
from r3_stats import subsets
from r4_stats import detection, segmentation
from r4_audit import direct_ap, assert_close
from gate_stats import bootstrap, ratio
from gate_detection import matched_by_class, ap_samples
from r6_common import (
    R3,
    R5,
    REF,
    SIZES,
    QUALITY,
    pairs,
    work,
    pred,
    parts,
    images,
    history,
    baseline,
    read,
    rows,
    save,
    sha,
    indexed,
    check,
    utc,
)


def clustered(ids):
    groups = [int(k.rstrip("DN")) // 20 for k in ids]
    labels, idx = np.unique(groups, return_inverse=True)
    return bootstrap(labels)[:, idx]


def recall(index, tp, hits, src, ids, w):
    # At fixed precision, keep the largest TP count meeting the cut. Group tied scores.
    counts = np.array([len(x) for x in hits])
    total = w @ counts
    scores = np.concatenate(hits)
    image = np.repeat(np.arange(len(ids)), counts)
    small = np.array(
        [
            (b[2] - b[0]) * (b[3] - b[1]) < 32**2
            for k in ids
            for label, b in src["boxes"][k]
            if label == "People"
        ]
    )
    out = {}
    for name, group in [
        ("all", np.ones(len(scores), bool)),
        ("small", small),
        ("other", ~small),
    ]:
        n = np.bincount(image[group], minlength=len(ids))
        for thr in (0.1, 0.3, 0.5):
            h = np.bincount(image[group & (scores >= thr)], minlength=len(ids))
            out[f"recall_{name}_{thr}"] = ratio(w, h, n)
    rank = np.flatnonzero(tp[:, 0])
    cum = np.zeros((len(rank), len(ids)), np.float32)
    for i, (lo, hi) in enumerate(zip(np.r_[0, rank[:-1] + 1], rank + 1)):
        cum[i] = np.bincount(index[lo:hi], minlength=len(ids))
    cum = np.cumsum(cum, 0)
    for cut in (0.5, 0.8):
        vals = []
        for start in range(0, len(w), 256):
            b = w[start : start + 256]
            nt = b[:, index[rank]].cumsum(1)
            nd = b @ cum.T
            good = (nt >= cut * nd) & (b[:, index[rank]] > 0)
            vals.extend(np.where(good, nt, 0).max(1, initial=0))
        out[f"recall_at_precision_{cut}"] = np.array(vals) / np.maximum(1, total)
    return out


def boundary_counts(mask, gt):
    values = {}
    valid = gt != 255
    for name, label, predicted in [("person", 2, 15), ("car", 1, 7)]:
        truth = gt == label
        found = (mask == predicted) & valid
        distance = lambda a: cv2.distanceTransform(a.astype("uint8"), cv2.DIST_L2, 5)
        # 2% of a 640x480 diagonal, 16 pixels. Ignore 255 throughout.
        inner = lambda a: a & (distance(a) <= 16)
        a, b = inner(truth), inner(found)
        values[name + "_inter"] = int((a & b).sum())
        values[name + "_union"] = int((a | b).sum())
        far = (distance(~truth) > 16) & valid
        values[name + "_far_fp"] = int((found & far).sum())
        values[name + "_far_bg"] = int(far.sum())
        values[name + "_actual"] = int(truth.sum())
        values[name + "_tp"] = int((truth & found).sum())
        values[name + "_full_union"] = int((truth | found).sum())
    return values


def rgb(p):
    with Image.open(p) as img:
        return np.array(img.convert("RGB"))


def peaks(line):
    g = abs(np.diff(line, axis=1))
    peaks = (g[:, 1:-1] > g[:, :-2]) & (g[:, 1:-1] >= g[:, 2:]) & (g[:, 1:-1] >= 5)
    return peaks.sum(1)


def image_diagnostics(item):
    run, c, d, k, ir, v = item
    cv2.setNumThreads(1)
    src = images(run, c, d)
    path = src / "fused" / (k + ".png")
    f = rgb(path)
    vis = rgb(v)
    delta = f.astype("f") - vis
    dy = delta @ np.array([0.299, 0.587, 0.114], "f")
    chroma = float(
        (abs((delta[:, :, 0] - dy) * 0.713) + abs((delta[:, :, 2] - dy) * 0.564)).mean()
        / 2
    )
    with np.load(run / "cache/rel" / d / (k + ".npz")) as z:
        sel = z["kind"] == 0
        p, n, shift = (z[name][sel] for name in ("p", "n", "d"))
    coords = np.rint(p[:, None] + np.arange(-6, 7)[None, :, None] * n[:, None]).astype(
        int
    )

    def profile(image, idx):
        return peaks(
            image[tuple(idx.transpose(2, 0, 1))] @ np.array([0.299, 0.587, 0.114])
        )

    one = (profile(vis, coords) == 1) & (profile(rgb(ir), coords + shift[:, None]) == 1)
    double = profile(f, coords) >= 2
    row = dict(
        id=k,
        sha256=sha(path),
        chroma=chroma,
        ghost=int((one & double).sum()),
        single=int(one.sum()),
    )
    if d == "MSRS":
        with (
            Image.open(src / "masks" / (k + ".png")) as mask,
            Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")) as gt,
        ):
            row.update(boundary_counts(np.array(mask), np.array(gt)))
    return row


def collect(run, c):
    root = work(run, c)
    root.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    mix = parts(c)[1].startswith("M")
    values = {}

    def put(ds, probe, items):
        for name, v in items.items():
            check(np.isfinite(v[0]), (c, ds, probe, name))
            values["|".join((ds, probe, name))] = v

    groups = subsets(R3)
    with ProcessPoolExecutor(4) as pool:
        for d in ("M3FD", "MSRS") if mix else SIZES:
            path = work(run, c, d)
            path.mkdir(exist_ok=True, parents=True)
            ids = pairs(d)
            w = bootstrap(ids)
            if baseline(c):
                data = indexed(work(R5, history(c), d) / "quality.csv", ids, QUALITY)
            else:
                data = indexed(path / "metrics-rank0.csv", ids)
                for f in ("classical", "iqa"):
                    for k, row in indexed(path / (f + ".csv"), ids).items():
                        check(data[k].get("sha256", row["sha256"]) == row["sha256"], k)
                        data[k].update(row)
                save(path / "quality.csv", list(data.values()))
            q = np.array([[float(data[k][m]) for m in QUALITY] for k in ids])
            check(np.isfinite(q).all(), path)
            put(d, "image", dict(zip(QUALITY, (w @ q / len(ids)).T)))
            if d not in ("M3FD", "MSRS"):
                for k in ids:
                    check(
                        sha(images(run, c, d) / "fused" / (k + ".png"))
                        == data[k]["sha256"],
                        k,
                    )
                continue
            diag = list(
                pool.map(
                    image_diagnostics,
                    [(run, c, d, k, *paths) for k, paths in ids.items()],
                    chunksize=6,
                )
            )
            check(all(data[r["id"]]["sha256"] == r["sha256"] for r in diag), c)
            save(path / "artifacts.csv", diag)
            put(
                d,
                "artifacts",
                dict(
                    chroma_MAE=w @ np.array([r["chroma"] for r in diag]) / len(ids),
                    double_edge=ratio(
                        w, [r["ghost"] for r in diag], [r["single"] for r in diag]
                    ),
                ),
            )
            if mix:
                mx = indexed(path / "mix.csv", ids)
                put(
                    d,
                    "mix",
                    {
                        k: w @ np.array([float(x[k]) for x in mx.values()]) / len(ids)
                        for k in ("clip", "mae", "drift", "retention")
                    },
                )
    seg = indexed(pred(run, c, "LRASPP"), pairs("MSRS"))
    counts = indexed(root / "MSRS/artifacts.csv", pairs("MSRS"))
    for k, row in seg.items():
        for name in ("car", "person"):
            for a, b in [("tp", "tp"), ("union", "full_union"), ("actual", "actual")]:
                check(
                    int(row[name + "_" + a]) == int(counts[k][name + "_" + b]),
                    (c, k, name, a),
                )
    for ds in ("MSRS", "MSRS159", "day", "night", "MSRS_cluster"):
        ids = groups.get(ds, groups["MSRS361"])
        w = clustered(ids) if ds.endswith("_cluster") else bootstrap(ids)
        items = segmentation([seg[k] for k in ids], w)
        for name in ("person", "car"):

            def col(key):
                return [int(counts[k][name + "_" + key]) for k in ids]

            items[name + "_BoundaryIoU"] = ratio(w, col("inter"), col("union"))
            items[name + "_far_FPR"] = ratio(w, col("far_fp"), col("far_bg"))
        put(ds, "LRASPP", items)
    src = read(R3 / "inputs/sources.json")
    for det in ("FRCNN", "FCOS"):
        predictions = read(pred(run, c, det))
        for ds in ("M3FD", "M3FD267"):
            ids = groups.get(ds, groups["M3FD300"])
            w = bootstrap(ids)
            subset = {k: predictions[k] for k in ids}
            scores = detection(subset, src, ids, w)
            assert_close(
                {k: v[0] for k, v in scores.items()}, direct_ap(subset, src, ids)
            )
            i, tp, hits = matched_by_class(subset, src, ids)["People"]
            scores.update(recall(i, tp, hits, src, ids, w))
            put(ds, det, scores)
            if ds == "M3FD":
                put(
                    ds + "_cluster",
                    det,
                    dict(
                        People_AP50=ap_samples(
                            i, tp[:, 0], np.array(list(map(len, hits))), clustered(ids)
                        )
                    ),
                )
    if baseline(c):
        refs = rows(REF / "by_seed.csv")
        arch, _, s = parts(c)
        for row in refs:
            key = "|".join([row["dataset"], row["probe"], row["metric"]])
            if row["model"] == history(c)[3:] and key in values:
                check(abs(float(row[f"seed_{s}"]) - values[key][0]) < 1e-8, (c, key))
    f = root / "stats.npz"
    tmp = root / "tmp.npz"
    np.savez(tmp, **values)
    tmp.replace(f)
    save(
        root / "summary.json",
        dict(
            sha256=sha(f),
            cell=c,
            metrics={k: float(v[0]) for k, v in values.items()},
            seconds=time.monotonic() - t,
        ),
    )
    print(utc(), c, "metrics", len(values), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
