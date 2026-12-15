"""MSRS mask-based contrast and frozen RGB segmentation. No model selection."""

import json
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from report_transfer_grid import intervals, weights, write
from run_external_grid import METRICS, MODELS, read
from run_gate import ROOT
from run_msrs_grid import CONTROLS, RUN, check, picture

REPORT = ROOT / "reports/msrs/value-grid-s0"
METHODS = (*MODELS, *CONTROLS)


def regions(mask):
    """One connected person region at a time. Euclidean pixel radii, clipped to the field of view."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats((mask == 2).astype(np.uint8), connectivity=8)
    h, w = mask.shape
    for idx in range(1, n):
        x, y, dx, dy, size = stats[idx].tolist()
        if size < 32:
            continue
        box = np.s_[max(0, y - 16) : min(h, y + dy + 16), max(0, x - 16) : min(w, x + dx + 16)]
        member = (cc[box] == idx).astype(np.uint8)
        dist = cv2.distanceTransform(np.pad(member, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        inside = dist > 2
        if inside.sum() < 32:
            continue
        outer = cv2.distanceTransform(1 - member, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ring = (outer >= 5) & (outer <= 15) & (mask[box] != 2) & (mask[box] != 255)
        for setting, bg in (("labelled", ring & (mask[box] != 0)), ("include_0", ring)):
            if bg.sum() >= 32:
                yield idx, setting, box, inside, bg


def extract(identifiers, names):
    records = []
    counts = []
    for key in identifiers:
        with Image.open(RUN / "inputs/Segmentation_labels" / (key + ".png")) as mask:
            label = np.asarray(mask)
        windows = list(regions(label))
        counts.append(
            {
                "id": key,
                "person_pixels": int((label == 2).sum()),
                "labelled": sum(t[1] == "labelled" for t in windows),
                "include_0": sum(t[1] == "include_0" for t in windows),
            }
        )
        if not windows:
            continue
        imgs = {n: np.asarray(picture(n, key).convert("L")) for n in names}
        for idx, setting, box, inside, bg in windows:
            d = {n: float(np.median(im[box][inside]) - np.median(im[box][bg])) for n, im in imgs.items()}
            a, b = d["IR"], d["VIS"]
            kind = "opposite" if a * b < 0 else "same" if a * b > 0 else "zero"
            records.append(
                {
                    "id": key,
                    "region": idx,
                    "mask": setting,
                    "inside": int(inside.sum()),
                    "background": int(bg.sum()),
                    "direction": kind,
                    **d,
                }
            )
    return records, counts


def contrast(records, groups):
    stats, paired = [], []
    for group, ids in groups.items():
        keep = set(ids)
        for setting in ("labelled", "include_0"):
            for direction in ("opposite", "same", "zero"):
                relevant = [
                    r
                    for r in records
                    if r["id"] in keep and r["mask"] == setting and r["direction"] == direction
                ]
                if not relevant:
                    continue
                levels = np.array([[r[n] for n in METHODS] for r in relevant])
                target = np.array([min(abs(r["IR"]), abs(r["VIS"])) for r in relevant])
                deficits = np.maximum(target[:, None] - np.abs(levels), 0)
                by_image = defaultdict(list)
                for i, r in enumerate(relevant):
                    by_image[r["id"]].append(i)
                means = np.stack([deficits[ix].mean(axis=0) for ix in by_image.values()])
                for j, n in enumerate(METHODS):
                    stats.append(
                        {
                            "subset": group,
                            "mask": setting,
                            "direction": direction,
                            "name": n,
                            "images": len(by_image),
                            "regions": len(relevant),
                            "mean_D": means[:, j].mean(),
                            "pooled_D_gt0": (deficits[:, j] > 0).mean(),
                            "pooled_D_ge5": (deficits[:, j] >= 5).mean(),
                            "pooled_abs_contrast": np.abs(levels[:, j]).mean(),
                            "pooled_positive": (levels[:, j] > 0).mean(),
                        }
                    )
                if direction == "opposite" and len(by_image) > 1:
                    ranged = {n: means[:, j : j + 1] for j, n in enumerate(MODELS)}
                    paired.extend(intervals(ranged, group + "_" + setting, ("opposite_D",)))
    return stats, paired


def segmentation(ids, groups):
    records = []
    numbers = {}
    for n in METHODS:
        scores = read(RUN / n / "segmentation.csv")
        if [r["id"] for r in scores] != ids:
            raise ValueError("Segmentation IDs differ")
        records.extend([{"name": n, **r} for r in scores])
        numbers[n] = {r["id"]: r for r in scores}
    write(REPORT / "segmentation-per-image.csv", records)
    summary, paired = [], []
    for group, keys in groups.items():
        w = weights(len(keys))
        values = {}
        for n in METHODS:
            score = {"subset": group, "name": n, "images": len(keys)}
            resampled = []
            for cl in ("person", "car"):
                x = np.array(
                    [[int(numbers[n][k][cl + "_" + s]) for s in ("tp", "union", "actual")] for k in keys]
                )
                tp, union, gt = x.sum(0)
                score[cl + "_IoU"] = tp / union
                score[cl + "_recall"] = tp / gt
                score[cl + "_precision"] = tp / (tp + union - gt)
                draws = w @ x
                resampled.append(draws[:, 0] / draws[:, 1])
            values[n] = (score, np.stack(resampled, axis=1))
            summary.append(score)
        for base in ("E0-old", "A11", "B10", "VIS"):
            for n in MODELS:
                if n == base:
                    continue
                low, high = np.quantile(values[n][1] - values[base][1], [0.025, 0.975], axis=0)
                for j, m in enumerate(("person_IoU", "car_IoU")):
                    paired.append(
                        {
                            "subset": group,
                            "left": n,
                            "right": base,
                            "metric": m,
                            "images": len(keys),
                            "delta": values[n][0][m] - values[base][0][m],
                            "ci_low": low[j],
                            "ci_high": high[j],
                        }
                    )
    write(REPORT / "segmentation.csv", summary)
    write(REPORT / "segmentation-paired.csv", paired)


def main():
    cv2.setNumThreads(1)
    REPORT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((RUN / "protocol.json").read_text())
    rows = protocol.pop("inputs")
    ids = list(rows)
    groups = {
        "test361": ids,
        "gap_gt5": [k for k, r in rows.items() if r["gap"] > 5],
        "day": [k for k in ids if k.endswith("D")],
        "night": [k for k in ids if k.endswith("N")],
    }
    data = {}
    per_image = []
    for n in MODELS:
        results = check(n, rows)
        per_image.extend({"name": n, **r} for r in results)
        data[n] = {r["id"]: [float(r[k]) for k in METRICS] for r in results}
    summary, paired = [], []
    for group, keys in groups.items():
        vals = {n: np.array([data[n][k] for k in keys]) for n in MODELS}
        for n, v in vals.items():
            summary.append(
                {
                    "subset": group,
                    "name": n,
                    "images": len(keys),
                    **dict(zip(METRICS, v.mean(0), strict=True)),
                }
            )
        paired.extend(intervals(vals, group, METRICS))
    (REPORT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    write(REPORT / "inputs.csv", list(rows.values()))
    write(REPORT / "per-image.csv", per_image)
    write(REPORT / "summary.csv", summary)
    write(REPORT / "paired.csv", paired)
    segmentation(ids, groups)
    records, counts = extract(ids, METHODS)
    write(REPORT / "regions.csv", records)
    write(REPORT / "coverage.csv", counts)
    stats, bounds = contrast(records, groups)
    write(REPORT / "contrast.csv", stats)
    write(REPORT / "contrast-paired.csv", bounds)
    print("MSRS", len(rows), "images", len(per_image), "outputs", len(records), "mask records")


if __name__ == "__main__":
    main()
