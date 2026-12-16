"""Shared draw IDs for every endpoint, seed, model and difference of differences."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from r3_common import HERE, check, read, rows, save, sha
from r4_data import CLASSICAL, PERCEPTUAL, QUALITY, R3, SIZES, indexed, pairs
from r4_stats import (
    DETECTION,
    DETECTORS,
    SEGMENTATION,
    detection,
    draws,
    intervals,
    segmentation,
)
from r5_archive import backfill, base, corrected, quality_path
from r5_data import (
    architectures,
    cells,
    old,
    predictions,
    split,
    work,
)
from r5_train import LOSSES, R4, REPORT, SHALLOW

COSTS = ("parameters", "fusion", "active", "GFLOPs", "median_ms", "p95_ms", "peak_mib")
FIELDS = {"fusion": QUALITY, "detection": DETECTION, "segmentation": SEGMENTATION, "costs": COSTS}


def contrasts(stage):
    # Coefficients apply to the same seed and image draw, before averaging.
    for a in architectures(stage):
        yield "loss", a, "VIS-L0", {a + "-VIS": 1, a + "-L0": -1}
    combos = [] if stage == "control" else list(combinations(SHALLOW, 2))
    if stage != "fusion":
        combos.append(("DINO", "F4"))
    for a, b in combos:
        if a == "F4":
            a, b = b, a
        if b != "F4" and a != "DINO":
            a, b = b, a
        for loss in LOSSES:
            yield "architecture", f"{a}-{b}", loss, {a + "-" + loss: 1, b + "-" + loss: -1}
    for a in architectures(stage):
        if a != "F4":
            yield "interaction", f"{a}-F4", "VIS-L0", {a + "-VIS": 1, a + "-L0": -1, "F4-VIS": -1, "F4-L0": 1}


def detect_samples(args):
    run, c, d = args
    f = predictions(run, c, d)
    src = R3 / "inputs/sources.json"
    sig = "-".join(
        sha(p) for p in (f, src, HERE / "gate_detection.py", HERE / "gate_stats.py", HERE / "r4_stats.py")
    )
    out = work(run, c, "M3FD") / (d + ".npz")
    cache = work(R4, old(c), "M3FD") / (d + ".npz") if old(c) else out
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["signature"]) == sig:
                return (c, d), {k: z[k] for k in DETECTION}
    scores = detection(read(f), read(src), list(pairs("M3FD")), draws("M3FD"))
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".partial.npz")
    np.savez(tmp, signature=sig, **scores)
    tmp.replace(out)
    return (c, d), scores


def images(run, c, d):
    ids = pairs(d)
    q = base(run, c, d)
    if not old(c):
        for part, fields in [("classical", CLASSICAL), ("iqa", PERCEPTUAL)]:
            values = indexed(work(run, c, d) / (part + ".csv"), ids, fields)
            for k, r in values.items():
                if part == "iqa":
                    check(r["sha256"] == q[k]["sha256"], k)
                q[k].update(r)
    save(quality_path(run, c, d), list(corrected(run, c, d, q).values()))
    records = indexed(quality_path(run, c, d), ids, (*QUALITY, "Qy_legacy"))
    scores = draws(d) @ np.array([[float(row[k]) for k in QUALITY] for row in records.values()]) / len(ids)
    delta = np.array([float(r["Qy"]) - float(r["Qy_legacy"]) for r in records.values()])
    return dict(zip(QUALITY, scores.T)), {
        "Qy_legacy": np.mean([float(r["Qy_legacy"]) for r in records.values()]),
        "delta": delta.mean(),
        "mean_abs_delta": np.abs(delta).mean(),
    }


def summary(v):
    return {
        **{f"seed_{i}": x for i, x in enumerate(v)},
        "mean": v.mean(),
        "std": v.std(ddof=1),
        "min": v.min(),
        "max": v.max(),
    }


def summarize(t, arrays, stage):
    for (d, probe, k), table in arrays.items():
        key = {"dataset": d, "probe": probe, "metric": k}
        data = {m: np.stack([v[s] for s in range(3)]) for m, v in table.items()}
        for model, v in data.items():
            t["by_seed"].append(dict(**key, model=model, **summary(v[:, 0])))
        scale = 1 if probe == "image" else 100
        for kind, contrast, condition, coefs in contrasts(stage):
            changes = sum(a * data[m] for m, a in coefs.items())
            if probe == "cost":
                t["cost_deltas"].append(
                    dict(**key, kind=kind, contrast=contrast, condition=condition, **summary(changes[:, 0]))
                )
                continue
            point = changes[:, 0] * scale
            for row in intervals(changes, scale):
                t["paired"].append(
                    dict(
                        **key,
                        kind=kind,
                        contrast=contrast,
                        condition=condition,
                        unit="raw" if scale == 1 else "pp",
                        n_images=SIZES[d],
                        **row,
                        seed_std=point.std(ddof=1),
                        seed_min=point.min(),
                        seed_max=point.max(),
                    )
                )


def collect(run, stage):
    arrays = {}
    t = {k: [] for k in (*FIELDS, "by_seed", "paired", "cost_deltas", "coverage", "qy_correction")}
    refs = {(r["dataset"], r["probe"], r["metric"], r["model"]): r for r in rows(REPORT / "by_seed.csv")}

    def add(c, d, probe, title, values, qy=None):
        s, a, l = split(c)
        m = a + "-" + l
        row = {"dataset": d, "probe": probe, "model": m, "seed": s, "architecture": a, "loss": l}
        errors = []
        check(set(values) == set(FIELDS[title]), (c, d, probe))
        for k, v in values.items():
            check(np.isfinite(v).all(), (c, d, probe, k))
            arrays.setdefault((d, probe, k), {}).setdefault(m, {})[s] = v
            row[k] = v[0]
            if old(c) and probe != "cost":
                ref = float(refs[d, probe, k, old(c)[3:]][f"seed_{s}"])
                errors.append(abs(ref - (qy["Qy_legacy"] if k == "Qy" else v[0])))
        if qy is not None:
            t["qy_correction"].append(dict(cell=c, dataset=d, n_images=SIZES[d], Qy=row["Qy"], **qy))
        check(max(errors, default=0) < 1e-8, (c, d, probe, errors))
        t["coverage"].append(
            {
                "cell": c,
                "dataset": d,
                "probe": probe,
                "n_images": SIZES.get(d, 10),
                "source": ("R4 + corrected Qy" if qy else "R4") if errors else "R5",
                "matched": len(errors),
                "max_abs_error": max(errors, default=""),
            }
        )
        t[title].append(row)

    backfill(run, stage)
    with ProcessPoolExecutor(max_workers=8) as pool:
        ap = dict(pool.map(detect_samples, [(run, c, d) for c in cells(stage) for d in DETECTORS]))
    for c in cells(stage):
        for ds in SIZES:
            add(c, ds, "image", "fusion", *images(run, c, ds))
        for d in DETECTORS:
            add(c, "M3FD", d, "detection", ap[c, d])
        seg = indexed(predictions(run, c, "LRASPP"), pairs("MSRS"))
        add(c, "MSRS", "LRASPP", "segmentation", segmentation(list(seg.values()), draws("MSRS")))
        cost = read(work(run, c) / "costs.json")
        add(
            c,
            "1024x768",
            "cost",
            "costs",
            {k: np.array([cost["flops"] / 1e9 if k == "GFLOPs" else cost[k]]) for k in COSTS},
        )
    summarize(t, arrays, stage)
    return t
