"""Paired image bootstrap. AP uses a new precision envelope for each resample."""

import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from gate_detection import CLASSES, average_precisions, matched_by_class
from gate_stats import REPLICATES, bootstrap, ratio
from r3_common import HERE, ROOT, check, read, rows, save, sha
from r4_data import (
    CELLS,
    CLASSICAL,
    MODELS,
    PERCEPTUAL,
    QUALITY,
    R3,
    SEEDS,
    SIZES,
    history,
    indexed,
    original,
    pairs,
    prediction_file,
    source,
    split,
    work,
)

DETECTORS = ("FRCNN", "FCOS")
DETECTION = tuple(c + "_AP50" for c in CLASSES) + ("mAP50", "mAP50_95")
SEGMENTATION = tuple(c + "_" + m for c in ("person", "car") for m in ("IoU", "precision", "recall"))
COSTS = ("parameters", "trainable", "GFLOPs", "median_ms", "p95_ms", "peak_mib")
CONTRASTS = (("Aref-L0", "E0ft"), ("Aref-VIS", "Aref-L0"), ("Aref-VIS", "E0ft"))
LOWER = {"Nabf", "NIQE", "BRISQUE"}


@lru_cache(None)
def draws(ds):
    return bootstrap(list(pairs(ds)))


def detection(predictions, src, ids, w):
    check(set(predictions) == set(ids), "Prediction IDs")
    for k in ids:
        p = predictions[k]
        check(
            len(p["scores"]) == len(p["boxes"]) == len(p["labels"])
            and np.isfinite(p["scores"]).all()
            and np.isfinite(p["boxes"]).all(),
            k,
        )
    matched = matched_by_class(predictions, src, ids)
    aps = average_precisions(matched, w)
    results = {c + "_AP50": a[0] for c, a in aps.items()}
    results["mAP50"] = np.nanmean([a[0] for a in aps.values()], axis=0)
    results["mAP50_95"] = np.nanmean(list(aps.values()), axis=(0, 1))
    return results


def detect_bootstrap(args):
    run, c, det = args
    f = prediction_file(run, c, det)
    src = R3 / "inputs/sources.json"
    signature = "-".join(
        sha(p) for p in (f, src, HERE / "gate_detection.py", HERE / "gate_stats.py", HERE / "r4_stats.py")
    )
    path = work(run, c, "M3FD") / f"{det}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["signature"]) == signature:
                return (c, det), {k: cache[k] for k in DETECTION}
    out = detection(read(f), read(src), list(pairs("M3FD")), draws("M3FD"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, signature=signature, **out)
    temp.replace(path)
    return (c, det), out


def detection_all(run, cells=CELLS):
    with ProcessPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(detect_bootstrap, [(run, c, d) for c in cells for d in DETECTORS]))


def segmentation(data, w):
    out = {}
    for label in ("person", "car"):
        tp, u, gt = np.array(
            [[int(row[label + "_" + key]) for row in data] for key in ("tp", "union", "actual")]
        )
        check(((0 <= tp) & (tp <= gt) & (gt <= u) & (u <= 480 * 640)).all(), label)
        for key, den in [("IoU", u), ("precision", u - gt + tp), ("recall", gt)]:
            out[label + "_" + key] = ratio(w, tp, den)
    return out


def image_scores(run, c, ds):
    ids = pairs(ds)
    out = work(run, c, ds)
    base = original(run, c, ds)
    classical = indexed(out / "classical.csv", ids, CLASSICAL)
    iqa = indexed(out / "iqa.csv", ids, PERCEPTUAL)
    data = []
    for k in ids:
        check(iqa[k]["sha256"] == classical[k]["sha256"], (c, ds, k))
        merged = {**base[k], **classical[k], **iqa[k]}
        data.append(
            dict(
                id=k,
                sha256=merged["sha256"],
                height=int(merged["height"]),
                width=int(merged["width"]),
                **{m: float(merged[m]) for m in QUALITY},
            )
        )
    save(out / "quality.csv", data)
    values = draws(ds) @ np.array([[r[k] for k in QUALITY] for r in data]) / len(ids)
    return dict(zip(QUALITY, values.T))


def prior(run, c, ds, probe):
    """Match stored aggregates, including E0ft mAP50 omitted by the old summary."""
    _s, model = split(c)
    h = history(c, ds)
    if not h or ds == "TNO" or (model == "E0ft" and probe == "FCOS"):
        return {}
    subset = {"M3FD": "M3FD300", "MSRS": "MSRS361", "RoadScene": "Road221"}[ds]
    if model == "E0ft" or ds == "RoadScene":
        path = ROOT / "reports/m3fd/polarity-s0/summary.csv"
        name = "E0ft" if model == "E0ft" else "Aref"
        old = {
            r["metric"]: float(r["value"]) for r in rows(path) if r["name"] == name and r["subset"] == subset
        }
        if ds == "M3FD":
            old.update(read(h / "stats.json")["300"]["metrics"])
    else:
        old = {
            r["metric"]: float(r["value"]) for r in rows(h.parent / "summary.csv") if r["subset"] == subset
        }
    prefix = "fcos_" if probe == "FCOS" else ""
    return {
        ("People_AP50" if key == "person_AP50" else key): old[prefix + key]
        for key in {
            "image": ("MI", "VIF", "Qabf", "Qy"),
            "LRASPP": ("person_IoU", "person_recall", "car_IoU", "car_recall"),
        }.get(probe, ("person_AP50", "mAP50", "mAP50_95"))
    }


def intervals(stack, scale):
    for seed, v in [*zip(SEEDS, stack), ("mean", stack.mean(0))]:
        v = v * scale
        valid = v[1:][np.isfinite(v[1:])]
        check(len(valid) > 0 and math.isfinite(v[0]), "invalid point or resamples")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        yield {
            "seed": seed,
            "delta": v[0],
            "ci_low": lo,
            "ci_high": hi,
            "valid_draws": len(valid),
            "draws": REPLICATES,
        }


def summarize(samples, cost):
    by_seed = []
    paired = []
    for ds, probe, metric in sorted(samples):
        table = samples[ds, probe, metric]
        unit = "pp" if probe in (*DETECTORS, "LRASPP") else "raw"
        key = {"dataset": ds, "probe": probe, "metric": metric}
        for name in MODELS:
            arr = table[name][:, 0]
            by_seed.append(
                dict(
                    **key,
                    model=name,
                    **{f"seed_{s}": v for s, v in enumerate(arr)},
                    mean=arr.mean(),
                    std=arr.std(ddof=1),
                )
            )
        for a, b in CONTRASTS:
            diff = table[a] - table[b]
            for result in intervals(diff, 100 if unit == "pp" else 1):
                paired.append(dict(**key, left=a, right=b, unit=unit, n_images=SIZES[ds], **result))
    for name in MODELS:
        for m in COSTS:
            arr = np.array([v[m] for v in sorted(cost, key=lambda x: x["seed"]) if v["model"] == name], float)
            by_seed.append(
                dict(
                    dataset="1024x768",
                    probe="cost",
                    metric=m,
                    model=name,
                    **{f"seed_{s}": v for s, v in enumerate(arr)},
                    mean=arr.mean(),
                    std=arr.std(ddof=1),
                )
            )
    return by_seed, paired


def collect(run):
    scores = {}
    tables = {k: [] for k in ("fusion", "segmentation", "detection", "costs", "coverage")}

    def add(c, ds, probe, values):
        s, model = split(c)
        fields = {"image": QUALITY, "LRASPP": SEGMENTATION}.get(probe, DETECTION)
        check(set(values) == set(fields), probe)
        previous = prior(run, c, ds, probe)
        errors = [abs(values[k][0] - v) for k, v in previous.items()]
        check(max(errors, default=0) < 1e-8, (c, ds, probe, errors))
        for metric, arr in values.items():
            check(np.isfinite(arr[0]) and len(arr) == REPLICATES + 1, (c, ds, metric))
            table = scores.setdefault((ds, probe, metric), {})
            table.setdefault(model, {})[s] = arr
        title = {"image": "fusion", "LRASPP": "segmentation"}.get(probe, "detection")
        key = {"dataset": ds, "model": model, "seed": s, "probe": probe, "n_images": SIZES[ds]}
        tables[title].append(dict(**key, **{k: values[k][0] for k in fields}))
        tables["coverage"].append(
            dict(
                **key,
                metrics=len(fields),
                checked_against_history=len(previous),
                max_abs_error=max(errors, default=""),
                fusion_source="history" if history(c, ds) else "r4",
                downstream_source=("historical" if previous else "r4") if probe != "image" else "",
            )
        )

    detections = detection_all(run)
    for c in CELLS:
        for ds in SIZES:
            add(c, ds, "image", image_scores(run, c, ds))
        for d in DETECTORS:
            add(c, "M3FD", d, detections[c, d])
        seg = indexed(source(run, c, "MSRS") / "segmentation.csv", pairs("MSRS"))
        add(c, "MSRS", "LRASPP", segmentation(list(seg.values()), draws("MSRS")))
        cost = read(run / "cells" / c / "costs.json")
        tables["costs"].append(
            {
                "model": cost["model"],
                "seed": cost["seed"],
                "parameters": cost["parameters"],
                "trainable": cost["trainable"],
                "GFLOPs": cost["flops"] / 1e9,
                "median_ms": cost["median_ms"],
                "p95_ms": cost["p95_ms"],
                "peak_mib": cost["peak_mib"],
                "device": cost["device"],
                "sha256": cost["sha256"],
            }
        )
    arrays = {k: {m: np.stack([t[m][s] for s in SEEDS]) for m in MODELS} for k, t in scores.items()}
    tables["by_seed"], tables["paired"] = summarize(arrays, tables["costs"])
    return tables
