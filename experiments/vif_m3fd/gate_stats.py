"""Paired image bootstrap for seed-0 gate experiments, using saved PNG evaluations."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from time import perf_counter

import numpy as np
from gate_detection import detection_metrics
from gate_routes import ROUTES, VALUE_RUNS, route_signature
from gate_windows import (
    FILTERED,
    IDS,
    OUT,
    group,
    paired_windows,
    per_image,
    read_csv,
    write_csv,
)
from run_gate import CONFLICT_RUNS, ORDER, checkpoint

NAMES = ("E0-old", "E0", "E2", "E3", "Aref", "A00", "A01", "A0R")
PAIRS = [
    ("E0", "E3"),
    ("E0", "E2"),
    ("A00", "Aref"),
    ("A01", "Aref"),
    ("A01", "A00"),
    ("A01", "A0R"),
    ("A01", "E0"),
    ("E0", "E0-old"),
]
CONFLICT_PAIRS = [
    ("A10", "A00"),
    ("A11", "A01"),
    ("A11", "A10"),
    ("A11", "Aref"),
    ("A11", "A1R"),
    ("A1R", "A0R"),
]
SUBSETS = {"300": IDS, "267": [s for s in IDS if s not in FILTERED]}
REPLICATES = 5000


def bootstrap(ids):
    # Share exactly the same draws across metrics and models within each subset.
    n = len(ids)
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=REPLICATES)
    return np.vstack([np.ones(n), draws]).astype(np.float32)


def ratio(weights, num, den):
    total = weights @ np.asarray(den, dtype=np.float64)
    return (weights @ np.asarray(num, dtype=np.float64)) / np.where(total > 0, total, np.nan)


def image_mean(ids, weights, data):
    return ratio(weights, [data.get(i, 0.0) for i in ids], [i in data for i in ids])


def flank_statistics(ids, weights, rows):
    values = {}
    for sign in ("opp", "same"):
        by_image = group([r for r in rows if r["sign"] == sign])
        for threshold in (0, 10, 20):
            key = sign + "_D" + (f"_min{threshold}" if threshold else "")
            values[key] = image_mean(ids, weights, per_image(rows, sign, threshold))
        for label, measure in (
            ("gt0", lambda r: float(r["deficit"]) > 0),
            ("ge5", lambda r: float(r["deficit"]) >= 5),
            ("cF", lambda r: abs(float(r["fusion"]))),
            ("positive", lambda r: float(r["fusion"]) > 0),
            ("ir", lambda r: abs(float(r["ir"]))),
            ("vis", lambda r: abs(float(r["vis"]))),
        ):
            values[f"{sign}_{label}"] = ratio(
                weights, [sum(map(measure, by_image[i])) for i in ids], [len(by_image[i]) for i in ids]
            )
    return values


def diagnostics(rows, folder, subset):
    out = {}
    for title, pairs in zip(("matched", "within"), paired_windows(rows)):
        detail = []
        for a, b in pairs:
            detail.append(
                {
                    "opp_id": a["id"],
                    "opp_person": a["person"],
                    "opp_side": a["flank"],
                    "same_id": b["id"],
                    "same_person": b["person"],
                    "same_side": b["flank"],
                    "dD": float(a["deficit"]) - float(b["deficit"]),
                    "dcF": abs(float(a["fusion"])) - abs(float(b["fusion"])),
                }
            )
        write_csv(folder / f"{title}-{subset}.csv", detail)
        out[title] = {
            "n": len(detail),
            "dD": float(np.mean([d["dD"] for d in detail])),
            "lower_cF": sum(d["dcF"] < 0 for d in detail),
        }
    return out


def aggregate(name, root=OUT):
    folder = root / name
    start = perf_counter()
    all_flanks = read_csv(folder / "flanks.csv")
    images = read_csv(folder / "metrics-rank0.csv")
    edges = read_csv(folder / "edges.csv")
    predictions = json.loads((folder / "predictions.json").read_text())
    sources = json.loads((OUT / "sources.json").read_text())
    if [r["id"] for r in images] != IDS or [r["id"] for r in edges] != IDS or sorted(predictions) != IDS:
        raise ValueError(f"Missing samples for {name}")
    for row, edge in zip(images, edges):
        row.update(edge)
    results = {}
    all_groups = group(all_flanks)
    for label, ids in SUBSETS.items():
        weights = bootstrap(ids)
        rows = [r for i in ids for r in all_groups[i]]
        samples = flank_statistics(ids, weights, rows)
        for key in ("MI", "Qy", "Qabf", "VIF", "edge_mae"):
            samples[key] = image_mean(ids, weights, {r["id"]: float(r[key]) for r in images})
        det, people = detection_metrics(predictions, sources, ids, weights)
        samples.update(det)
        if label == "300":
            write_csv(folder / "people.csv", people)
        case_counts = {
            sign: {
                "images": len(per_image(rows, sign)),
                "windows": sum(r["sign"] == sign for r in rows),
                "loss_count": sum(r["sign"] == sign and float(r["deficit"]) > 0 for r in rows),
            }
            for sign in ("opp", "same", "zero")
        }
        case_counts["people"] = len(people)
        case_counts["both_opp"] = sum(p["group"] == "both_opp" for p in people)
        result = {k: float(v[0]) for k, v in samples.items()}
        if not np.isfinite(list(result.values())).all():
            raise ValueError(f"Nonfinite statistics for {name}: {result}")
        results[label] = {"metrics": result, "n": case_counts, "diagnostic": diagnostics(rows, folder, label)}
        np.savez_compressed(folder / f"bootstrap-{label}.npz", **samples)
        print(
            name,
            label,
            round(perf_counter() - start, 1),
            "s",
            {k: round(result[k], 5) for k in ("opp_D", "same_D", "VIF", "Qabf", "person_AP50", "mAP50_95")},
            flush=True,
        )
    temp = folder / "stats.tmp"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temp.replace(folder / "stats.json")


def verify_training(conflict=False, value_grid=False):
    conflict = conflict or value_grid
    order = ORDER + CONFLICT_RUNS if conflict else ORDER
    if value_grid:
        order += VALUE_RUNS
    protocols = {n: json.loads((OUT / n / "protocol.json").read_text()) for n in order}
    tuning = [n for n in order if n.startswith(("A", "B"))]
    if value_grid:
        for name in VALUE_RUNS:
            sem, prior = ROUTES[name]
            p = protocols[name]
            vit = protocols["A01"]["vit_sha256"] if sem != "off" else None
            conflict_opts = protocols["A10"]["conflict_map"] if prior != "off" else None
            if p.get("experiment") != name or p.get("routes") != route_signature(name):
                raise ValueError(f"Incorrect route protocol for {name}")
            if p["vit_sha256"] != vit or p.get("conflict_map") != conflict_opts:
                raise ValueError(f"Incorrect value inputs for {name}")
    for group_names in (("E0", "E2", "E3"), tuning):
        for k in ("shared_sha256", "seed", "workers", "batch", "world", "split_manifest_sha256"):
            if len({protocols[n][k] for n in group_names}) != 1:
                raise ValueError(f"Inconsistent {k} in {group_names}")
    backbones = [("E3", "A0R"), ("E0", "A01")]
    if conflict:
        backbones.extend([("E3", "A1R"), ("E0", "A11")])
        for key in ("frozen_sha256", "loss", "outer_lr", "steps", "patch_size", "amp", "lr_final_multiplier"):
            if len({protocols[n][key] for n in tuning}) != 1:
                raise ValueError(f"Unmatched A-series {key}")
        if any(protocols[n]["gate_lr"] != protocols["A00"]["gate_lr"] for n in tuning if n != "Aref"):
            raise ValueError("Unmatched A/B gate learning rate")
        maps = [protocols[n]["conflict_map"] for n in CONFLICT_RUNS]
        if not maps[0] or any(m != maps[0] for m in maps) or protocols["A10"]["vit_sha256"] is not None:
            raise ValueError("Unexpected conflict-map or A10 backbone configuration")
    for a, b in backbones:
        if not protocols[a]["vit_sha256"] or protocols[a]["vit_sha256"] != protocols[b]["vit_sha256"]:
            raise ValueError(f"ViT mismatch: {a} and {b}")
    parent = hashlib.sha256(checkpoint("E2").read_bytes()).hexdigest()
    if any(protocols[n]["init_checkpoint_sha256"] != parent for n in tuning):
        raise ValueError("Gate runs did not start from the same E2")
    samples = defaultdict(set)
    for name in order:
        lines = (OUT / name / "train.log").read_text()
        batch = re.findall(r"BATCH (\d+) (\d+) ([0-9a-f]{64})", lines)
        for rank, step, digest in batch:
            samples[(rank, step)].add(digest)
        if not all(any(b[:2] == (str(i), str(s)) for b in batch) for i in (0, 1) for s in (1, 20, 200)):
            raise ValueError(f"Missing batch fingerprints for {name}")
    if any(len(v) != 1 for v in samples.values()):
        raise ValueError("The image crops differ across runs")


def interactions(paired, label):
    """2×2 interaction on matched draws, oriented so that positive means synergy."""
    rows = []
    for key in ("opp_D", "same_D", "VIF", "Qabf", "person_AP50", "mAP50_95"):
        sign = -1 if key.endswith("_D") else 1
        a00, a10, a01, a11 = (paired[name][key] for name in ("A00", "A10", "A01", "A11"))
        d = sign * ((a11 - a10) - (a01 - a00))
        low, high = np.nanpercentile(d[1:], [2.5, 97.5])
        rows.append(
            {
                "subset": label,
                "metric": key,
                "interaction": d[0],
                "low": low,
                "high": high,
                "draws": int(np.isfinite(d[1:]).sum()),
            }
        )
    return rows


def screening(deltas):
    """Apply the plan's point-estimate thresholds to A11 vs Aref. AP uses [0, 1]."""
    limits = {
        "opp_D": ("<=", -2.0),
        "same_D": ("<=", 1.0),
        "Qabf": (">=", -0.01),
        "person_AP50": (">=", -0.01),
    }
    rows = []
    for row in deltas:
        if (row["run"], row["reference"]) != ("A11", "Aref") or row["metric"] not in limits:
            continue
        op, threshold = limits[row["metric"]]
        value = row["delta"]
        passed = value <= threshold if op == "<=" else value >= threshold
        rows.append(dict(row, operator=op, threshold=threshold, meets_threshold=bool(passed)))
    return rows


def summary(names, conflict=False, *, value_grid=False):
    if value_grid:
        if conflict or len(names) != len(ROUTES) or set(names) != set(ROUTES):
            raise ValueError("Expected exactly the 16 registered value-grid cells")
        verify_training(value_grid=True)
        pairs = [(a, b) for i, a in enumerate(names) for b in names[:i]]
        prefix = "value-"
    else:
        expected = NAMES + CONFLICT_RUNS if conflict else NAMES
        if set(names) == set(expected):
            verify_training(conflict)
        pairs = CONFLICT_PAIRS if conflict else PAIRS
        prefix = "conflict-" if conflict else ""
    rows, deltas, effects = [], [], []
    for label in SUBSETS:
        paired = {}
        for name in names:
            folder = OUT / name
            perf = json.loads((folder / "analysis.json").read_text())
            info = json.loads((folder / "stats.json").read_text())[label]
            rows.append(
                dict(
                    name=name,
                    subset=label,
                    **info["metrics"],
                    **{k: perf[k] for k in ("median_ms", "p95_ms", "peak_mib", "parameters", "trainable")},
                )
            )
            with np.load(folder / f"bootstrap-{label}.npz") as f:
                paired[name] = dict(f)
            if value_grid:
                rows[-1].update(semantic=ROUTES[name][0], conflict=ROUTES[name][1])
                for key, draws in paired[name].items():
                    if draws.shape != (REPLICATES + 1,) or not np.isclose(draws[0], rows[-1][key]):
                        raise ValueError(f"Inconsistent bootstrap for {name} {label} {key}")
        if conflict and {"A00", "A10", "A01", "A11"} <= paired.keys():
            effects.extend(interactions(paired, label))
        for a, b in pairs:
            if a not in paired or b not in paired:
                continue
            for key in paired[a]:
                d = paired[a][key] - paired[b][key]
                low, high = np.nanpercentile(d[1:], [2.5, 97.5])
                deltas.append(
                    {
                        "subset": label,
                        "run": a,
                        "reference": b,
                        "metric": key,
                        "delta": d[0],
                        "low": low,
                        "high": high,
                        "draws": int(np.isfinite(d[1:]).sum()),
                    }
                )
    write_csv(OUT / f"{prefix}summary.csv", rows)
    if deltas:
        write_csv(OUT / f"{prefix}paired.csv", deltas)
    if conflict:
        checks = screening(deltas)
        if checks:
            write_csv(OUT / "conflict-screening.csv", checks)
    if effects:
        write_csv(OUT / "conflict-interaction.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--conflict", action="store_true", help="Include A10, A11 and A1R in a separate report"
    )
    args = parser.parse_args()
    expected = NAMES + CONFLICT_RUNS if args.conflict else NAMES
    names = [n for n in expected if not args.available or (OUT / n / "analysis.json").is_file()]
    for name in names:
        if args.refresh or not (OUT / name / "stats.json").exists():
            aggregate(name)
    if names:
        summary(names, args.conflict)
