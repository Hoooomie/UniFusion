"""Join the supplemental patch-160 scores to their patch-128 controls."""

import csv
import json
from pathlib import Path

import numpy as np
from patch_inputs import ids, output

archive = output.parents[1] / "m3fd-t1-four-dimension"


def records(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def with_ids(rows, field):
    rows = list(rows)
    result = {row["id"]: float(row[field]) for row in rows}
    if len(rows) != len(ids) or set(result) != set(ids) or not np.isfinite(list(result.values())).all():
        raise ValueError(f"Expected complete, finite coverage for {field}.")
    return result


def jsonl(paths):
    for path in paths:
        yield from map(json.loads, path.read_text().splitlines())


def main():
    columns = {}
    for filename in ("classical", "noref"):
        rows = records(output / f"{filename}.csv")
        for metric in rows[0].keys() - {"id", "crop"}:
            columns[metric] = tuple(
                with_ids((row for row in rows if row["crop"] == crop), metric)
                for crop in ("patch128", "patch160")
            )

    for folder, metrics in (("lpips", ["LPIPS_IR", "LPIPS_VIS"]), ("musiq", ["MUSIQ"]), ("maniqa", ["MANIQA"])):
        source = folder + ("-fp16-300" if folder == "maniqa" else "-300")
        baseline = records(archive / source / "original_4to1.csv")
        if folder == "maniqa":
            candidate = [dict(id=key, MANIQA=scores["patch160"][0])
                         for key, scores in jsonl(sorted((output / folder).glob("rank-*.jsonl")))]
        else:
            candidate = records(output / folder / "patch160.csv")
        for metric in metrics:
            columns[metric] = (with_ids(baseline, metric), with_ids(candidate, metric))

    eva_base = records(archive / "evafusion-gpu-300/scores.csv")
    eva_new = list(jsonl(sorted((output / "evafusion").glob("rank-*.jsonl"))))
    columns["EVAFusion"] = (with_ids(eva_base, "original_4to1"), with_ids(eva_new, "patch160"))

    metrics = {}
    samples = np.random.default_rng(2026).integers(0, len(ids), size=(10000, len(ids)))
    for metric, groups in sorted(columns.items()):
        base, new = (np.array([scores[key] for key in ids]) for scores in groups)
        delta = new - base
        metrics[metric] = dict(patch128=float(base.mean()), patch160=float(new.mean()),
                               delta=float(delta.mean()),
                               delta_ci95=np.percentile(delta[samples].mean(axis=1), [2.5, 97.5]).tolist())

    def detection(folder, crop):
        result = json.loads((folder / "summary.json").read_text())["means"][crop]
        auc = json.loads((folder / "presence-auc.json").read_text())["methods"][crop]["macro_AUC"]
        return {**result, "ROC_AUC_present": auc}

    base = detection(archive / "map-coco5-300", "original_4to1")
    new = detection(output / "detection", "patch160")
    summary = {"pairs": len(ids), "image_metrics": metrics,
               "detection": {k: dict(patch128=v, patch160=new[k], delta=new[k] - v) for k, v in base.items()}}
    with (output / "paired-metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *(f"{name}_{crop}" for name in metrics for crop in (128, 160))])
        for key in ids:
            writer.writerow([key, *(group[key] for name in metrics for group in columns[name])])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
