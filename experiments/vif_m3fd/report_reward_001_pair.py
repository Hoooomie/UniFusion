"""Verify paired checkpoint evaluations and write the reward comparison."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/vif_m3fd/reward-0p001-paired-500"
manifest = json.loads((ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json").read_text())
ids = manifest["test"]
metrics = ("MI", "VIF", "Qabf", "Qy")
results = {}
rows_by_checkpoint = {}
arms = ["control", "reward"]
if (RUN / "reward-0p01").is_dir():
    arms.append("reward-0p01")
control_protocol = json.loads((RUN / "control/protocol.json").read_text())
reward_weights = {"control": 0.0, "reward": 0.001, "reward-0p01": 0.01}
for arm in arms:
    protocol = json.loads((RUN / arm / "protocol.json").read_text())
    if protocol.get("reward_weight", 0.0) != reward_weights[arm]:
        raise ValueError(f"Unexpected reward weight for {arm}")
    if {key: value for key, value in protocol.items() if not key.startswith("reward_")} != control_protocol:
        raise ValueError(f"Training protocol differs from the control for {arm}")
    for step in (250, 500):
        folder = RUN / arm / f"eval-{step}"
        rows = {}
        for file in sorted(folder.glob("metrics-rank*.csv")):
            with file.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["id"] in rows:
                        raise ValueError(f"Duplicate ID at {folder}")
                    rows[row["id"]] = row
        if set(rows) != set(ids):
            raise ValueError(f"Incomplete evaluation at {folder}, {len(rows)} pairs")
        if {p.stem for p in (folder / "fused").glob("*.png")} != set(ids):
            raise ValueError(f"Incomplete fused outputs at {folder}")
        values = np.array([[float(rows[key][metric]) for metric in metrics] for key in ids])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite metrics")
        rows_by_checkpoint[arm, step] = values
        results[f"{arm}_{step}"] = dict(zip(metrics, values.mean(0).tolist()))

rng = np.random.default_rng(0)
samples = rng.integers(0, len(ids), size=(5000, len(ids)))
def paired_comparison(arm, reference):
    comparisons = {}
    for step in (250, 500):
        differences = rows_by_checkpoint[arm, step] - rows_by_checkpoint[reference, step]
        comparisons[str(step)] = {
            key: {"delta": float(differences[:, index].mean()),
                  "ci95": np.percentile(differences[samples, index].mean(1), [2.5, 97.5]).tolist()}
            for index, key in enumerate(metrics)
        }
    return comparisons


summary = {"means": results, "reward_minus_control": paired_comparison("reward", "control")}
if "reward-0p01" in arms:
    for reference in ("control", "reward"):
        summary[f"reward_0p01_minus_{reference}"] = paired_comparison("reward-0p01", reference)
(RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
lines = ["# 奖励系数配对微调", "",
         "各组从同一个 ViT-S/16 原版 4:1 G 开始，各用 4 卡微调 500 步。"
         "数据顺序、种子 2026、全局 batch 16、内外层恒定学习率 8e-5／2e-5 相同。"
         "测试为 M3FD 固定的 300 对。", "",
         "| 组别 | MI ↑ | VIF ↑ | Qabf ↑ | Qy ↑ |",
         "|---|---:|---:|---:|---:|"]
for key, values in results.items():
    arm, step = key.rsplit("_", 1)
    label = f"λ={reward_weights[arm]:g} · {step} 步"
    lines.append("| " + label + " | " + " | ".join(f"{values[m]:.6f}" for m in metrics) + " |")
lines.extend(["", "同一步数下奖励组减去无奖励组的差值及逐图配对区间保存在 summary.json。"])
(RUN / "report.md").write_text("\n".join(lines) + "\n")
print(json.dumps(summary, indent=2), flush=True)
