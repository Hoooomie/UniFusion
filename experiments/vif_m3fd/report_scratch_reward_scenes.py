"""Compare the original and reward-trained 10k M3FD scene outputs."""

import argparse
import csv
import json
import math
from statistics import fmean

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets

import numpy as np
from PIL import Image


ROOT = assets.ROOT
BASE = ROOT / "runs/vif_m3fd/original-inner-lr-10000-seed0/inner-8e-4"
REWARD = ROOT / "runs/vif_m3fd/reward-0p01-scratch-10000/eval-10000"
OUT = REWARD / "scene-comparison"
SOURCE = assets.M3FD / "test"
CHECKPOINT = ROOT / "runs/reward-gradient/weights/model_best.pt"
METRICS = ("MI", "VIF", "Qabf", "Qy")
IDS = json.loads((ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json").read_text())["test"]


def paths(stem):
    return [folder / f"{stem}.png" for folder in (SOURCE / "ir", SOURCE / "vi", BASE / "fused", REWARD / "fused")]


def pixels(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def write_csv(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_rows(files):
    rows = {}
    for path in files:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                stem = row["id"]
                if stem in rows:
                    raise ValueError(f"Duplicate ID {stem} in {path}")
                rows[stem] = row
    if set(rows) != set(IDS) or len(rows) != 300:
        raise ValueError(f"Expected the 300 manifest IDs, found {len(rows)}")
    return rows


def score(rank, world):
    import torch
    from reward_adapter import reward_model

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    scorer, api, size, _ = reward_model(CHECKPOINT)
    scorer.to(device)
    rows = []
    with torch.inference_mode():
        for index, stem in enumerate(IDS[rank::world], 1):
            tensors = [torch.from_numpy(pixels(p)).permute(2, 0, 1)[None].to(device).float() / 255
                       for p in paths(stem)]
            ir, vis, base, reward = [
                api.prepare_reward_input(t, size=size, mode="processor") for t in tensors
            ]
            result = scorer(torch.cat((base, reward)), ir.expand(2, -1, -1, -1), vis.expand(2, -1, -1, -1))
            baseline, rewarded = api.reward_value(result).tolist()
            if not all(math.isfinite(x) for x in (baseline, rewarded)):
                raise ValueError(f"Nonfinite reward for {stem}")
            rows.append({"id": stem, "baseline_reward": baseline, "rewarded_reward": rewarded,
                         "delta_reward": rewarded - baseline})
            if index == 1 or index % 10 == 0:
                print(f"Shard {rank}: {index} pairs", flush=True)
    write_csv(OUT / f"score-rank{rank}.csv", rows)


def draw(rows, title, filename):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(rows), 4, figsize=(15, 3.0 * len(rows)))
    figure.subplots_adjust(left=.035, right=.985, top=.958, bottom=.012, wspace=.05, hspace=.31)
    figure.suptitle(title, fontsize=18, y=.988)
    for column, name in enumerate(("Infrared", "Visible", "Original 4:1", "Reward λ=0.01")):
        axes[0, column].set_title(name, fontsize=13, pad=10)
    for row, cells in zip(rows, axes, strict=True):
        for axis, path in zip(cells, paths(row["id"]), strict=True):
            axis.imshow(pixels(path))
            axis.set_axis_off()
        cells[0].text(0, -.07, f"ID {row['id']}    ΔMI {row['delta_MI']:+.4f}",
                      transform=cells[0].transAxes, va="top", fontsize=10)
        cells[2].text(0, -.07, f"Reward {row['baseline_reward']:.3f}",
                      transform=cells[2].transAxes, va="top", fontsize=10)
        cells[3].text(0, -.07, f"Reward {row['rewarded_reward']:.3f}  ({row['delta_reward']:+.3f})",
                      transform=cells[3].transAxes, va="top", fontsize=10)
    figure.savefig(OUT / filename, dpi=130, facecolor="white")
    plt.close(figure)


def report():
    left = read_rows(sorted(BASE.glob("metrics-rank*.csv")))
    right = read_rows(sorted(REWARD.glob("metrics-rank*.csv")))
    scores = read_rows(sorted(OUT.glob("score-rank*.csv")))
    rows = []
    for stem in IDS:
        row = {"id": stem}
        for key in METRICS:
            a, b = float(left[stem][key]), float(right[stem][key])
            row.update({f"baseline_{key}": a, f"rewarded_{key}": b, f"delta_{key}": b - a})
        row.update({key: float(value) for key, value in scores[stem].items() if key != "id"})
        rows.append(row)
    rows.sort(key=lambda row: (row["delta_MI"], row["id"]))
    worst, typical = rows[:10], rows[145:155]
    worst_ids = {row["id"] for row in worst}
    typical_ids = {row["id"] for row in typical}
    for rank, row in enumerate(rows, 1):
        row["delta_MI_rank"] = rank
        row["selection"] = "worst_10" if row["id"] in worst_ids else "median_10" if row["id"] in typical_ids else ""
    write_csv(OUT / "all-300.csv", rows)
    write_csv(OUT / "selected-20.csv", worst + typical)
    draw(worst, "M3FD — 10 largest MI drops", "largest-mi-drops.png")
    draw(typical, "M3FD — 10 scenes near the median MI change", "median-mi-scenes.png")
    groups = {"all_300": rows, "worst_10": worst, "median_10": typical}
    for name, group in groups.items():
        print(name, json.dumps({
            "delta_mi": fmean(row["delta_MI"] for row in group),
            "mi_delta_range": [group[0]["delta_MI"], group[-1]["delta_MI"]],
            "baseline_reward": fmean(row["baseline_reward"] for row in group),
            "rewarded_reward": fmean(row["rewarded_reward"] for row in group),
            "delta_reward": fmean(row["delta_reward"] for row in group),
            "reward_higher_pairs": sum(row["delta_reward"] > 0 for row in group),
        }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.rank is None:
        report()
    elif 0 <= args.rank < args.world <= len(IDS):
        score(args.rank, args.world)
    else:
        parser.error("Expected 0 <= rank < world <= number of test pairs")
