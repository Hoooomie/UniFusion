"""Matched resampling across the round-two grid. No scalar model ranking."""

import json
from collections import defaultdict
from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
from gate_stats import SUBSETS, bootstrap, image_mean, ratio
from gate_windows import IDS, gray, group, read_csv, write_csv
from PIL import Image
from polarity_plan import FIXED, MATRIX, REUSE
from report_external_grid import PAPER
from report_msrs_grid import regions
from run_external_grid import METRICS, REFERENCE, atomic_json
from run_gate import ROOT
from run_msrs_grid import RUN as MSRS

LIMITS = {"opp_D": (-1, -2.0), "same_D": (-1, 1.0), "Qabf": (1, -0.01), "person_AP50": (1, -0.01)}
MAIN = (
    "opp_D",
    "same_D",
    "person_AP50",
    "mAP50_95",
    "edge_mae",
    *METRICS,
    "opp_gt0",
    "same_gt0",
    "recall_both_opp_0.3",
    "recall_small_0.3",
)


def indexed(path, ids):
    rows = read_csv(path)
    if [r["id"] for r in rows] != ids:
        raise ValueError(f"Missing, extra or misordered samples: {path}")
    return {r["id"]: r for r in rows}


def m3fd(folder):
    diagnostics = indexed(folder / "diagnostics.csv", IDS)
    flanks = group(read_csv(folder / "flanks.csv"))
    groups = {}
    for subset, ids in SUBSETS.items():
        with np.load(folder / f"bootstrap-{subset}.npz") as archive:
            result = {m: archive[m] for m in MAIN}
        weights = bootstrap(ids)
        rows = [diagnostics[k] for k in ids]

        def pooled(num, den, weights=weights, rows=rows):
            return ratio(weights, [float(r[num]) for r in rows], [float(r[den]) for r in rows])

        for k in ("residual_mae", "residual_max"):
            result[k] = image_mean(ids, weights, {r["id"]: float(r[k]) for r in rows})
        for k in ("saturated", "outside_gamut"):
            result[k] = pooled(k, "pixels")
        result["false_texture"] = pooled("false_texture", "flat_pixels")
        if "ir" in rows[0]:
            for k in ("ir", "vis", "entropy", "agree"):
                result["reference_" + k] = pooled(k, "opp_edges")
            result["continuity"] = pooled("continuous", "adjacent")
        for s in ("opp", "same"):
            for key in ("retained", "flipped", "near_zero", "follow_ir", "follow_vis"):
                result[s + "_" + key] = pooled(s + "_" + key, s + "_edges")
            windows = [[f for f in flanks[k] if f["sign"] == s] for k in ids]
            for band in ("ir", "vis"):
                counts = [sum(float(f[band]) * float(f["fusion"]) > 0 for f in w) for w in windows]
                result[f"{s}_window_{band}"] = ratio(weights, counts, list(map(len, windows)))
        groups["M3FD" + subset] = result
    return groups


def external_groups():
    rows = read_csv(REFERENCE / "value-grid-s0/inputs.csv")
    tr = [r for r in rows if r["subset"] in ("TNO37", "Road42")]
    groups = {}
    for key, subset in (
        ("TR79", tr),
        ("TR76", [r for r in tr if r["id"] == r["first_id"]]),
        ("Road221", [r for r in rows if r["subset"] == "Road221"]),
    ):
        groups[key] = {r["id"]: r["first_id"] for r in subset}
    if [len(v) for v in groups.values()] != [79, 76, 221] or len(set(groups["TR79"].values())) != 76:
        raise ValueError("External split or deduplication changed")
    return [r["id"] for r in rows], groups


def msrs_groups():
    rows = json.loads((MSRS / "protocol.json").read_text())["inputs"]
    ids = list(rows)
    groups = {
        "MSRS361": ids,
        "MSRS159": [k for k, v in rows.items() if v["gap"] > 5],
        "day": [k for k in ids if k.endswith("D")],
        "night": [k for k in ids if k.endswith("N")],
    }
    if len(ids) != 361 or len(groups["MSRS159"]) != 159 or len(groups["day"]) + len(groups["night"]) != 361:
        raise ValueError("MSRS split changed")
    return ids, groups


def msrs_contrast(folder, ids):
    """The labelled background is primary. Save the label-0 sensitivity analysis too."""
    records = []
    data = defaultdict(lambda: defaultdict(list))
    for k in ids:
        with Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")) as img:
            windows = list(regions(np.asarray(img)))
        if not windows:
            continue
        images = [gray(d / (k + ".png")) for d in (MSRS / "inputs/ir", MSRS / "inputs/vi", folder / "fused")]
        for idx, mask, box, inside, bg in windows:
            di, dv, df = [float(np.median(y[box][inside]) - np.median(y[box][bg])) for y in images]
            sign = "opp" if di * dv < 0 else "same" if di * dv > 0 else "zero"
            d = max(0.0, min(abs(di), abs(dv)) - abs(df))
            records.append(
                {
                    "id": k,
                    "region": idx,
                    "mask": mask,
                    "sign": sign,
                    "ir": di,
                    "vis": dv,
                    "fused": df,
                    "deficit": d,
                }
            )
            if sign != "zero":
                key = sign + "_D" + ("_include_0" if mask == "include_0" else "")
                data[key][k].append(d)
    write_csv(folder / "regions.csv", records)
    return {key: {k: np.mean(values) for k, values in table.items()} for key, table in data.items()}


def other_sets(folder):
    ids, groups = external_groups()
    external = indexed(folder / "external/metrics-rank0.csv", ids)
    result = {}
    for label, mapping in groups.items():
        # One multiplicity per decoded pair. Keep the published duplicates in TR79's point estimate.
        unique, inv = np.unique(list(mapping.values()), return_inverse=True)
        w = bootstrap(unique)[:, inv]
        result[label] = {
            m: image_mean(list(mapping), w, {k: float(external[k][m]) for k in mapping}) for m in METRICS
        }
    ids, groups = msrs_groups()
    ms = folder / "MSRS"
    images = indexed(ms / "metrics-rank0.csv", ids)
    probe = indexed(ms / "segmentation.csv", ids)
    contrast = msrs_contrast(ms, ids)
    for label, keys in groups.items():
        w = bootstrap(keys)
        values = {m: image_mean(keys, w, {k: float(images[k][m]) for k in keys}) for m in METRICS}
        for m, by_id in contrast.items():
            if by_id.keys() & set(keys):
                values[m] = image_mean(keys, w, by_id)
        for cl in ("person", "car"):
            tp, union, gt = [
                [int(probe[k][cl + "_" + suffix]) for k in keys] for suffix in ("tp", "union", "actual")
            ]
            values[cl + "_IoU"] = ratio(w, tp, union)
            values[cl + "_recall"] = ratio(w, tp, gt)
        result[label] = values
    return result


def comparisons(plan):
    """Matched factor changes, reference comparisons and inference interventions."""
    pairs = set()
    for name, task in plan.items():
        if task["control"] != "normal":
            pairs.add((name, task["variant"]))
            continue
        cell = MATRIX.get(name)
        refs = ["Aref", "E0ft", "A11", "B12", *FIXED]
        if cell and cell.architecture in REUSE:
            for attr, choices in (
                ("loss", ("L0", "Lconf", "Lall")),
                ("reference", ("VIS",)),
                ("mechanism", ("Pos", "Pick")),
                ("architecture", ("A11",)),
            ):
                for value in choices:
                    target = replace(cell, **{attr: value})
                    if attr == "loss" and cell.mechanism == "Base":
                        target = replace(target, reference="VIS" if value == "Ldir" else "None")
                    if target.name in MATRIX and MATRIX[target.name] == target:
                        refs.append(target.name)
            refs.extend(
                n
                for n, c in MATRIX.items()
                if c.architecture == cell.architecture and c.mechanism == "Base" and c.loss == cell.loss
            )
        pairs.update((name, other) for other in refs if other in plan and other != name)
    return sorted(pairs)


def interactions(names):
    for arch in REUSE:
        for ref in ("VIS", "Auto"):
            for a, b in combinations(("L0", "Lall", "Lconf", "Ldir"), 2):
                cells = tuple(f"{arch}-{m}-{loss}" for loss in (b, a) for m in ("Sign-" + ref, "Pos-" + ref))
                if set(cells) <= set(names):
                    yield cells


def interval(d):
    valid = d[1:][np.isfinite(d[1:])]
    if not np.isfinite(d[0]) or not len(valid) or d.shape != (5001,):
        raise ValueError("Invalid bootstrap draws")
    lo, hi = np.percentile(valid, (2.5, 97.5))
    return {"delta": float(d[0]), "low": float(lo), "high": float(hi), "draws": len(valid)}


def contrasts(data, plan):
    paired, effects = [], []
    for subset, samples in data.items():
        for a, b in comparisons(plan):
            if a not in samples or b not in samples:
                continue
            for m in sorted(samples[a].keys() & samples[b].keys()):
                paired.append(
                    dict(subset=subset, left=a, right=b, metric=m, **interval(samples[a][m] - samples[b][m]))
                )
        for a, b, c, d in interactions(samples):
            for m in sorted(set.intersection(*(set(samples[n]) for n in (a, b, c, d)))):
                v = (samples[a][m] - samples[b][m]) - (samples[c][m] - samples[d][m])
                effects.append(
                    dict(subset=subset, left=a, right=b, base_left=c, base_right=d, metric=m, **interval(v))
                )
    return paired, effects


def screen(paired):
    rows, passed = [], set()
    for r in paired:
        if (
            r["subset"] not in ("M3FD300", "M3FD267")
            or r["right"] != "Aref"
            or r["left"] not in MATRIX
            or r["metric"] not in LIMITS
        ):
            continue
        sign, threshold = LIMITS[r["metric"]]
        ok = sign * (r["delta"] - threshold) >= 0
        rows.append(dict(**r, threshold=threshold, passed=bool(ok)))
    for key, values in group([r for r in rows if r["subset"] == "M3FD300"], key="left").items():
        if {r["metric"] for r in values if r["passed"]} == LIMITS.keys():
            passed.add(key)
    return rows, sorted(passed)


def report(root, seed):
    cv2.setNumThreads(1)
    plan = json.loads((root / "plan.json").read_text())
    dest = ROOT / "reports/m3fd" / f"polarity-s{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    data, summary, profile, paper = defaultdict(dict), [], [], []
    for name, task in plan.items():
        folder = root / name
        info = json.loads((folder / "complete.json").read_text())
        if task["control"] == "normal":
            profile.append(
                dict(name=name, **{k: info[k] for k in ("median_ms", "p95_ms", "peak_mib", "parameters")})
            )
        subsets = m3fd(folder / "M3FD")
        if "MSRS" in task["sets"]:
            subsets.update(other_sets(folder))
        for subset, draws in subsets.items():
            data[subset][name] = draws
            for m, values in draws.items():
                if not np.isfinite(values[0]):
                    raise ValueError(f"Undefined {subset} {name} {m}")
                summary.append({"subset": subset, "name": name, "metric": m, "value": float(values[0])})
                if subset in ("TR79", "TR76"):
                    paper.append(
                        {
                            "subset": subset,
                            "name": name,
                            "metric": m,
                            "value": values[0],
                            "paper_TR": PAPER[METRICS.index(m)],
                            "delta": values[0] - PAPER[METRICS.index(m)],
                        }
                    )
    paired, effects = contrasts(data, plan)
    checks, passed = screen(paired)
    for file, rows in (
        ("summary", summary),
        ("paired", paired),
        ("interaction", effects),
        ("screening", checks),
        ("cost", profile),
        ("paper-proxy", paper),
    ):
        if rows:
            write_csv(dest / (file + ".csv"), rows)
    atomic_json(dest / "qualifiers.json", {"seed": seed, "M3FD300": passed})
    from polarity_dashboard import render

    render(dest, root, seed, plan, summary, paired, effects, checks, profile)
    return passed
