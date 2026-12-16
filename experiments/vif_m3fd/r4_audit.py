"""Full-set regressions and cross-checks against raw images and predictions."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from gate_detection import matched_by_class
from gate_windows import read_boxes
from PIL import Image
from r3_common import MSRS, ROOT, check, read, rows, save, sha
from r4_data import (
    CELLS,
    EXTERNAL,
    ORIGINAL,
    QUALITY,
    R3,
    SIZES,
    history,
    indexed,
    original,
    pairs,
    prediction_file,
    source,
    split,
    verify_checkpoint,
    verify_inputs,
    work,
)
from r4_iqa import weights
from r4_stats import CONTRASTS, COSTS, DETECTION, DETECTORS, SEGMENTATION

COUNTS = {
    "fusion": 36,
    "detection": 18,
    "segmentation": 9,
    "costs": 9,
    "coverage": 63,
    "by_seed": 258,
    "paired": 960,
}


def report_folder(run):
    return ROOT / "reports/m3fd/r4" / run.name


def verify_images(arg):
    paths, fused, expected = arg
    with Image.open(fused) as img:
        check(img.format == "PNG" and img.mode == "RGB", fused)
        size = img.size
        img.load()
    check(
        size == (int(expected["width"]), int(expected["height"])) and sha(fused) == expected["sha256"], fused
    )
    for path in paths:
        with Image.open(path) as im:
            check(im.size == size, path)


def direct_ap(preds, src, ids):
    """Independent 101-point integration on sorted TP flags, without bootstrap weights."""
    results = {}
    for name, (_, tp, hit) in matched_by_class(preds, src, ids).items():
        n = sum(map(len, hit))
        check(n > 0, name)
        count = tp.cumsum(axis=0)
        precision = count / np.arange(1, len(tp) + 1)[:, None]
        values = np.mean(
            [np.where(100 * count >= n * i, precision, 0.0).max(axis=0, initial=0) for i in range(101)],
            axis=0,
        )
        results[name] = values
    all_classes = np.array(list(results.values()))
    return {
        **{c + "_AP50": v[0] for c, v in results.items()},
        "mAP50": all_classes[:, 0].mean(),
        "mAP50_95": all_classes.mean(),
    }


def direct_seg(seg, truth):
    result = {}
    for label in ("person", "car"):
        check(all(int(seg[k][label + "_actual"]) == truth[k][label] for k in truth), "MSRS actual pixels")
        tp, union, gt = [
            sum(int(r[label + "_" + m]) for r in seg.values()) for m in ("tp", "union", "actual")
        ]
        fp, fn = union - gt, gt - tp
        for name, d in [("IoU", tp + fp + fn), ("precision", tp + fp), ("recall", tp + fn)]:
            result[label + "_" + name] = tp / d
    return result


def assert_close(row, ref):
    for k, v in ref.items():
        check(math.isclose(float(row[k]), float(v), rel_tol=0, abs_tol=1e-8), (k, row[k], v))


def check_tables(t):
    for k, n in COUNTS.items():
        check(len(t[k]) == n, k)
    points = {}
    for name, fields in [
        ("fusion", QUALITY),
        ("detection", DETECTION),
        ("segmentation", SEGMENTATION),
        ("costs", COSTS),
    ]:
        for r in t[name]:
            for k in fields:
                value = float(r[k])
                key = (r.get("dataset", "1024x768"), r.get("probe", "cost"), k, r["model"], int(r["seed"]))
                check(math.isfinite(value) and key not in points, key)
                points[key] = value
    sums = {}
    for r in t["by_seed"]:
        key = (r["dataset"], r["probe"], r["metric"], r["model"])
        arr = np.array([points[(*key, s)] for s in range(3)])
        assert_close(
            r, dict(mean=arr.mean(), std=arr.std(ddof=1), **{f"seed_{s}": v for s, v in enumerate(arr)})
        )
        check(key not in sums, key)
        sums[key] = arr
    seen = set()
    for r in t["paired"]:
        key = (r["dataset"], r["probe"], r["metric"])
        check((r["left"], r["right"]) in CONTRASTS and int(r["n_images"]) == SIZES[key[0]], key)
        check(r["unit"] == ("raw" if key[1] == "image" else "pp"), key)
        diff = sums[(*key, r["left"])] - sums[(*key, r["right"])]
        delta = diff.mean() if str(r["seed"]) == "mean" else diff[int(r["seed"])]
        assert_close(r, {"delta": delta * (100 if r["unit"] == "pp" else 1)})
        check(
            int(r["valid_draws"]) == int(r["draws"]) == 5000
            and -math.inf < float(r["ci_low"]) <= float(r["ci_high"]) < math.inf,
            r,
        )
        seen.add((*key, r["left"], r["right"], str(r["seed"])))
    check(len(seen) == len(t["paired"]), "paired duplicates")


def verify_jobs(run):
    from run_r4 import check_job, tasks

    for k, j in tasks().items():
        marker = read(run / "done" / (k + ".json"))
        check(marker["status"] == "done" and marker["sha256"] == check_job(run, j), k)


def evidence(run):
    """Bind per-image measurements and frozen downstream outputs to this report."""
    paths = [R3 / "inputs/msrs.csv", EXTERNAL / "protocol.json"]
    for c in CELLS:
        paths.extend(prediction_file(run, c, d) for d in DETECTORS)
        paths.append(source(run, c, "MSRS") / "segmentation.csv")
        paths.extend(work(run, c, ds) / "quality.csv" for ds in SIZES)
        replay = run / "replay" / (c + ".json")
        if replay.exists():
            paths.append(replay)
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def verify_replay(run, c, checkpoint):
    file = run / "replay" / (c + ".json")
    if not file.exists():
        return []
    state = read(file)
    check(state["checkpoint"] == checkpoint, file)
    expected = {
        (ds, k): r["sha256"]
        for ds in SIZES
        if history(c, ds)
        for k, r in indexed(work(run, c, ds) / "quality.csv", pairs(ds)).items()
    }
    errors = []
    for r in state["images"]:
        check(r["sha256"] == expected.pop((r["dataset"], r["id"])), r)
        check(0 <= r["max_abs_error"] < 1e-8, r)
        errors.append(r["max_abs_error"])
    check(not expected, file)
    return errors


def audit(run):
    rep = report_folder(run)
    verify_jobs(run)
    weights()
    protocol = read(rep / "protocol.json")
    check(protocol["assets"] == verify_inputs(), "inputs changed")
    check(protocol["evidence"] == evidence(run), "raw measurements changed")
    for file, expected in protocol["files"].items():
        check(sha(rep / file) == expected, file)
    t = {k: rows(rep / (k + ".csv")) for k in COUNTS}
    check_tables(t)
    boxes = read(R3 / "inputs/sources.json")
    for k, paths in pairs("M3FD").items():
        with Image.open(paths[0]) as f:
            check([list(r) for r in read_boxes(k, f.size[::-1])] == boxes["boxes"][k], k)
    truth = {}
    for k in pairs("MSRS"):
        with Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")) as f:
            gt = np.asarray(f)
        truth[k] = {"person": (gt == 2).sum(), "car": (gt == 1).sum()}
    operators = {}
    total = 0
    replay_errors = []

    def row(name, model, seed, probe=None, ds=None):
        (item,) = [
            r
            for r in t[name]
            if (r["model"], int(r["seed"]), r.get("probe"), r.get("dataset")) == (model, seed, probe, ds)
        ]
        return item

    with ThreadPoolExecutor(max_workers=12) as pool:
        for c in CELLS:
            s, m = split(c)
            check(verify_checkpoint(run, c) == protocol["checkpoints"][c], c)
            replay_errors.extend(verify_replay(run, c, protocol["checkpoints"][c]["sha256"]))
            cost = read(run / "cells" / c / "costs.json")
            op = cost["operators"]
            arch = "E0" if m == "E0ft" else "Aref"
            check(operators.setdefault(arch, op) == op and sum(op.values()) == cost["flops"], c)
            check(
                "aten.bmm" in op
                and any("conv" in k for k in op)
                and (arch != "E0" or any("attention" in k for k in op)),
                op,
            )
            check(
                cost["parameters"] == (27224609 if arch == "E0" else 868481)
                and cost["trainable"] == 501451
                and 0 < cost["median_ms"] <= cost["p95_ms"]
                and cost["peak_mib"] > 0
                and cost["samples"] == 100
                and cost["warmup"] == 20
                and cost["precision"] == "bf16"
                and cost["shape"] == [1, 3, 768, 1024],
                c,
            )
            assert_close(
                row("costs", m, s), {k: cost["flops"] / 1e9 if k == "GFLOPs" else cost[k] for k in COSTS}
            )
            for ds in SIZES:
                ids = pairs(ds)
                folder = work(run, c, ds)
                records = indexed(folder / "quality.csv", ids, QUALITY)
                base = original(run, c, ds)
                fused = source(run, c, ds) / "fused"
                list(pool.map(verify_images, ((p, fused / (k + ".png"), records[k]) for k, p in ids.items())))
                for k in ids:
                    assert_close(records[k], {x: base[k][x] for x in ORIGINAL})
                assert_close(
                    row("fusion", m, s, "image", ds),
                    {k: np.mean([float(r[k]) for r in records.values()]) for k in QUALITY},
                )
                total += len(records)
            for det in DETECTORS:
                pred = read(prediction_file(run, c, det))
                assert_close(row("detection", m, s, det, "M3FD"), direct_ap(pred, boxes, list(pairs("M3FD"))))
            seg = indexed(source(run, c, "MSRS") / "segmentation.csv", pairs("MSRS"))
            assert_close(row("segmentation", m, s, "LRASPP", "MSRS"), direct_seg(seg, truth))
    check(total == 8271, total)
    result = {
        "status": "passed",
        "images": total,
        "quality_values": total * len(QUALITY),
        "replayed_images_pixel_exact": len(replay_errors),
        "replayed_primary_max_abs_error": max(replay_errors, default=None),
        "recomputed_detection_tables": len(t["detection"]),
        "recomputed_segmentation_tables": len(t["segmentation"]),
        "tables": COUNTS,
        "matched_historical_values": sum(int(r["checked_against_history"]) for r in t["coverage"]),
        "max_abs_error": max(float(r["max_abs_error"] or 0) for r in t["coverage"]),
        "bootstrap_draws": 5000,
        "operators": operators,
    }
    save(rep / "audit.json", result)
    print(result, flush=True)
