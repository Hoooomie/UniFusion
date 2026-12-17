"""Use R6 image order, probes and draws for both historical and new endpoints."""

import time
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
from r6_stats import clustered, recall, boundary_counts, rgb, peaks
from r6_common import (
    R3,
    R5,
    SIZES,
    QUALITY,
    pairs,
    work,
    history,
    baseline,
    read,
    save,
    sha,
    indexed,
    check,
    utc,
)
from r6_common import pred as historical_pred
from r7_common import OLD


def pred(run, c, k):
    if c.startswith("R6-"):
        return historical_pred(OLD, c, k)
    return (
        work(run, c)
        / {
            "FCOS": "M3FD/predictions-fcos.json",
            "FRCNN": "M3FD/predictions.json",
            "LRASPP": "MSRS/segmentation.csv",
        }[k]
    )


def image_diagnostics(item):
    run, c, d, k, ir, v = item
    cv2.setNumThreads(1)
    src = work(run, c, d)
    path = src / "fused" / (k + ".png")
    f = rgb(path)
    vis = rgb(v)
    delta = f.astype("f") - vis
    dy = delta @ np.array([0.299, 0.587, 0.114], "f")
    chroma = float(
        (abs((delta[:, :, 0] - dy) * 0.713) + abs((delta[:, :, 2] - dy) * 0.564)).mean()
        / 2
    )
    with np.load(OLD / "cache/rel" / d / (k + ".npz")) as z:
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
    historic = c.startswith("R6-")
    missing = {} if historic else read(run / "missing.json")
    t = time.monotonic()

    values = {}

    def put(ds, probe, items):
        for name, v in items.items():
            check(np.isfinite(v[0]), (c, ds, probe, name))
            values["|".join((ds, probe, name))] = v

    groups = subsets(R3)
    with ProcessPoolExecutor(4) as pool:
        for d in SIZES:
            path = work(run, c, d)

            ids = pairs(d)
            w = bootstrap(ids)
            if historic:
                source = work(R5, history(c), d) if baseline(c) else path
                data = indexed(source / "quality.csv", ids, QUALITY)
            else:
                data = indexed(path / "metrics-rank0.csv", ids)
                for f in ("classical", "iqa"):
                    if f in missing:
                        continue
                    for k, row in indexed(path / (f + ".csv"), ids).items():
                        check(data[k].get("sha256", row["sha256"]) == row["sha256"], k)
                        data[k].update(row)
                save(path / "quality.csv", list(data.values()))
            metrics = [m for m in QUALITY if m in data[next(iter(ids))]]
            q = np.array([[float(data[k][m]) for m in metrics] for k in ids])
            check(np.isfinite(q).all(), path)
            put(d, "image", dict(zip(metrics, (w @ q / len(ids)).T)))
            if d not in ("M3FD", "MSRS"):
                if historic:
                    continue
                for k in ids:
                    check(
                        sha(work(run, c, d) / "fused" / (k + ".png"))
                        == data[k]["sha256"],
                        k,
                    )
                continue
            if historic:
                diag = list(indexed(path / "artifacts.csv", ids).values())
            else:
                diag = list(
                    pool.map(
                        image_diagnostics,
                        [(run, c, d, k, *paths) for k, paths in ids.items()],
                        chunksize=6,
                    )
                )
            check(all(data[r["id"]]["sha256"] == r["sha256"] for r in diag), c)
            if not historic:
                save(path / "artifacts.csv", diag)
            put(
                d,
                "artifacts",
                dict(
                    chroma_MAE=w
                    @ np.array([float(r["chroma"]) for r in diag])
                    / len(ids),
                    double_edge=ratio(
                        w,
                        [float(r["ghost"]) for r in diag],
                        [float(r["single"]) for r in diag],
                    ),
                ),
            )
    if "segment" not in missing:
        seg = indexed(pred(run, c, "LRASPP"), pairs("MSRS"))
        counts = indexed(root / "MSRS/artifacts.csv", pairs("MSRS"))
        for k, row in seg.items():
            for name in ("car", "person"):
                for a, b in [
                    ("tp", "tp"),
                    ("union", "full_union"),
                    ("actual", "actual"),
                ]:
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
        if det in missing:
            continue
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
    if historic:
        with np.load(root / "stats.npz", allow_pickle=False) as z:
            check(set(z.files) == set(values), c)
            for k, v in values.items():
                np.testing.assert_allclose(
                    z[k], v, rtol=0, atol=1e-12, equal_nan=True, err_msg=c + " " + k
                )
        return c, sha(root / "stats.npz")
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


def replay(run):
    from r7_common import matrix, transfer_refs

    cells = [
        x.source_cell
        for x in list(matrix().values()) + transfer_refs()
        if x.source_cell
    ]
    with ProcessPoolExecutor(6) as pool:
        results = dict(pool.map(collect, [OLD] * len(cells), cells))
    save(run / "replay.json", results)
