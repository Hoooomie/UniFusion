"""Verify shard coverage, select by validation Qabf, and summarize paired results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_shards(folder, split, expected, variants, shards):
    groups = {name: {} for name in variants}
    for shard in range(shards):
        with (folder / f"{split}-{shard}.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                group = groups[row["variant"]]
                key = row["id"]
                if key in group:
                    raise ValueError(f"Duplicate result for {key}, {row['variant']}.")
                group[key] = row
    for variant, records in groups.items():
        if set(records) != set(expected):
            raise ValueError(f"Incorrect coverage for {split}, {variant}.")
    with (folder / f"{split}-per-pair.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=next(iter(groups["baseline"].values())).keys())
        writer.writeheader()
        for name in variants:
            writer.writerows(groups[name][key] for key in expected)
    return groups


def summarize(groups, expected):
    base = groups["baseline"]
    columns = list(next(iter(base.values())))[4:]
    rng = np.random.default_rng(0)
    summaries = {}
    for variant, group in groups.items():
        metrics = {}
        for column in columns:
            keys = [key for key in expected if group[key][column] != ""]
            if not keys:
                continue
            if len(keys) != sum(row[column] != "" for row in base.values()):
                raise ValueError(f"Wrong metric coverage for {variant}, {column}.")
            b = np.array([float(base[key][column]) for key in keys])
            a = np.array([float(group[key][column]) for key in keys])
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"Non-finite scores for {variant}, {column}.")
            delta = a - b
            draw = rng.integers(0, len(delta), size=(5000, len(delta)))
            metrics[column] = {
                "pairs": len(keys),
                "mean": float(a.mean()),
                "delta": float(delta.mean()),
                "delta_ci95": np.percentile(delta[draw].mean(1), [2.5, 97.5]).tolist(),
            }
        summaries[variant] = metrics
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=("validation", "test"))
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    selection = args.folder / "selection.json"
    if args.split == "validation":
        names = ["baseline", "ir_l9_down", "ir_l9_up", "visible_l9_down", "visible_l9_up"]
        expected = [Path(n).stem for n in json.loads((args.folder / "msrs-validation.json").read_text())]
    else:
        names = ["baseline", json.loads(selection.read_text())["selected"]]
        expected = json.loads(args.split_manifest.read_text())["test"]

    results = summarize(read_shards(args.folder, args.split, expected, names, args.shards), expected)
    (args.folder / f"{args.split}-summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.split == "validation":
        chosen = max(names[1:], key=lambda variant: results[variant]["Qabf"]["mean"])
        selection.write_text(json.dumps({
            "criterion": "highest mean validation Qabf among changed settings",
            "selected": chosen,
            "baseline_qabf": results["baseline"]["Qabf"]["mean"],
            "selected_qabf": results[chosen]["Qabf"]["mean"],
        }, indent=2) + "\n")
        print(f"Selected {chosen} on validation Qabf.")
    print(f"Verified {len(expected)} pairs × {len(names)} settings for {args.split}.")
    for name in names:
        print(name, {metric: round(results[name][metric]["mean"], 6) for metric in ("MI", "VIF", "Qabf", "Qy")})


if __name__ == "__main__":
    main()
