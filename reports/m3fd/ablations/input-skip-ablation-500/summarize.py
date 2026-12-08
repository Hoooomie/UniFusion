"""Compare matched M3FD evaluations with and without the adapter input skip."""
import csv
import json
from pathlib import Path

import numpy as np


run = Path(__file__).resolve().parent
root = run.parents[2]
control = run.parent / "reward-0p001-paired-500/control"
base = run.parent / "original-inner-lr-10000-seed0/inner-8e-4"
manifest = root / "experiments/vif_m3fd/splits/m3fd-3690-300.json"
ids = json.loads(manifest.read_text())["test"]
metrics = ("MI", "VIF", "Qabf", "Qy")
removed_protocol = json.loads((run / "removed/protocol.json").read_text())
control_protocol = json.loads((control / "protocol.json").read_text())
if removed_protocol.pop("no_input_skip") is not True or removed_protocol != control_protocol:
    raise ValueError("Training protocols do not match apart from the input skip.")


def load(folder):
    rows = {}
    for path in sorted(folder.glob("metrics-rank*.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                image_id = row["id"]
                if image_id in rows:
                    raise ValueError(f"Duplicate evaluation ID {image_id} in {folder}")
                rows[image_id] = [float(row[name]) for name in metrics]
    if set(rows) != set(ids) or {p.stem for p in (folder / "fused").glob("*.png")} != set(ids):
        raise ValueError(f"Incomplete evaluation in {folder}")
    values = np.array([rows[image_id] for image_id in ids])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite metrics in {folder}")
    return values


rng = np.random.default_rng(0)
samples = rng.integers(len(ids), size=(5000, len(ids)))
summary = {"pairs": len(ids), "comparisons": {}}
for step, with_skip, without_skip in (
    (0, base, run / "eval-direct"),
    (250, control / "eval-250", run / "eval-250"),
    (500, control / "eval-500", run / "eval-500"),
):
    kept, removed = load(with_skip), load(without_skip)
    differences = removed - kept
    intervals = np.percentile(differences[samples].mean(axis=1), [2.5, 97.5], axis=0)
    summary["comparisons"][str(step)] = {
        metric: {
            "with_skip": float(kept[:, i].mean()),
            "without_skip": float(removed[:, i].mean()),
            "delta": float(differences[:, i].mean()),
            "ci95": intervals[:, i].tolist(),
        }
        for i, metric in enumerate(metrics)
    }
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
