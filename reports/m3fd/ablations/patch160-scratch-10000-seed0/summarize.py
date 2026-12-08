"""Verify the matched M3FD runs and summarize paired test metrics."""

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/vif_m3fd"))
from report import METRICS, paired_metrics, read_run


def main():
    baseline, candidate, manifest = map(Path, sys.argv[1:])
    split = json.loads(manifest.read_text())
    ids = split["test"]
    excluded = set(split["flagged_test_ids"])
    baseline_protocol = json.loads((baseline / "protocol.json").read_text())
    candidate_protocol = json.loads((candidate / "protocol.json").read_text())
    if candidate_protocol != {**baseline_protocol, "patch_size": 160}:
        raise ValueError("Expected crop size to be the only protocol difference.")
    if candidate_protocol["split_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Split hash does not match the training protocol.")
    base, base_trace, _ = read_run(baseline, ids)
    new, new_trace, _ = read_run(candidate, ids)
    if base_trace[-1]["step"] != new_trace[-1]["step"] or new_trace[-1]["step"] != 10000:
        raise ValueError("Expected both runs to finish 10000 steps.")
    if base_trace[-1]["shared_init_sha256"] != new_trace[-1]["shared_init_sha256"]:
        raise ValueError("Shared initialization changed between runs.")
    rows = {}
    for name, test_ids in (("full", ids), ("filtered", [key for key in ids if key not in excluded])):
        metrics, _ = paired_metrics(base, new, test_ids)
        for entry in metrics.values():
            entry["patch128_mean"] = entry.pop("original_mean")
            entry["patch160_mean"] = entry.pop("joint_mean")
        rows[name] = {"pairs": len(test_ids), "metrics": metrics}
    summary = {
        "protocol": candidate_protocol,
        "patch128_training": base_trace[-1],
        "patch160_training": new_trace[-1],
        "test": rows,
    }
    with (candidate / "paired-metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *(f"{metric}_{crop}" for metric in METRICS for crop in (128, 160))])
        for key in ids:
            writer.writerow([key, *(row[key][metric] for metric in METRICS for row in (base, new))])
    temporary = candidate / "summary.partial"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(candidate / "summary.json")


if __name__ == "__main__":
    main()
