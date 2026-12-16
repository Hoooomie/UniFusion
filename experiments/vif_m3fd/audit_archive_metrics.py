"""Recompute public-author archive metrics on exact filename intersections."""

import csv
import json
from pathlib import Path

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets

import numpy as np
from PIL import Image


def paths(folder):
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".bmp", ".jpeg")}


def gray(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def mi(a, b):
    joint = np.bincount((a.astype(np.int32) * 256 + b).ravel(), minlength=65536).reshape(256, 256) / a.size
    mask = joint > 0
    separate = joint.sum(1)[:, None] * joint.sum(0)[None, :]
    return (joint[mask] * np.log2(joint[mask] / separate[mask])).sum()


def pearson(a, b):
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt((x*x).sum() * (y*y).sum())
    return float((x*y).sum() / denom) if denom else float("nan")


def main():
    output = Path("runs/p0-two-day")
    archive = output / "audit-data"
    for task, a, b, metric in (
        ("M3FD", assets.M3FD / "test/ir", assets.M3FD / "test/vi", mi),
        ("MEFB", archive / "trainsets/MEFB/under", archive / "trainsets/MEFB/over", pearson),
    ):
        left, right, fused = map(paths, (a, b, archive / "test results" / task))
        source_ids = left.keys() & right.keys()
        common = sorted(source_ids & fused.keys())
        rows, mismatched = [], []
        for key in common:
            x, y, z = gray(left[key]), gray(right[key]), gray(fused[key])
            if not x.shape == y.shape == z.shape:
                mismatched.append(key)
                continue
            value = metric(x, z) + metric(y, z)
            if task == "MEFB":
                value /= 2
            controls = ()
            if task == "MEFB":
                mean = (x.astype(np.float64) + y) / 2
                maximum = np.maximum(x, y)
                controls = tuple((pearson(x, image) + pearson(y, image)) / 2
                                 for image in (mean, maximum, x, y))
            rows.append((key, float(value), *controls))
        if not rows or not np.isfinite([r[1:] for r in rows]).all():
            raise ValueError(f"No valid metric for {task}: {len(rows)}")
        with (output / f"{task}-author-metrics.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("id", "MI") if task == "M3FD" else
                            ("id", "CC", "CC_mean_input", "CC_max_input", "CC_source_A", "CC_source_B"))
            writer.writerows(rows)
        print(json.dumps(dict(task=task, mean=float(np.mean([r[1] for r in rows])), evaluated=len(rows),
                              source_pairs=len(source_ids), archive_outputs=len(fused),
                              missing=sorted(source_ids-fused.keys()), mismatched=mismatched,
                              controls=np.mean([r[2:] for r in rows], axis=0).tolist()), ensure_ascii=False))


if __name__ == "__main__":
    main()
