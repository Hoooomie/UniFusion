"""Summarize the completed PET–MRI baseline and render its loss curves."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


ROOT = Path(__file__).resolve().parents[2]
METRICS = ("MI", "VIF", "Qabf", "Qy", "CC", "EN", "SCD")
SPLIT = ROOT / "experiments/pet_mri/splits/harvard-pet-mri-249-20-seed0.json"


def read_training(log):
    steps = {}
    for line in log.read_text().splitlines():
        if line.startswith("TRAIN "):
            row = json.loads(line[6:])
            row["outer_fusion"] = row["gradient"] + row["intensity"] + row["ssim"]
            row["inner_reconstruction_l1"] = row["reconstruction"] / 20
            steps[row["step"]] = row
    return dict(sorted(steps.items()))


def draw_loss(out, rows):
    steps = [row["step"] for row in rows]
    series = (
        ("loss", "Logged total"),
        ("outer_fusion", "Outer fusion loss"),
        ("inner_reconstruction_l1", "Inner reconstruction L1"),
    )
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(8.8, 8), layout="constrained")
    colors = ("#2166ac", "#b35806", "#1b7837")
    for axis, (field, label), color in zip(axes, series, colors, strict=True):
        axis.plot(steps, [row[field] for row in rows], color=color, linewidth=1.6)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.set_xlim(0, steps[-1])
    axes[0].set_title("PET–MRI UniFusion baseline · Cross-Attention · 4:1")
    axes[-1].set_xlabel("Training step")
    figure.savefig(out / "loss-vs-step.png", dpi=150)
    plt.close(figure)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    relative = Path("..") / out.relative_to(ROOT)
    expected = json.loads(SPLIT.read_text())["test"]
    progress = read_training(out / "train.log")
    final = torch.load(out / "final.pt", map_location="cpu", weights_only=True)
    protocol = final["protocol"]
    assert final["step"] == protocol["steps"] == max(progress) == 10000
    assert protocol["task"] == "pet-mri" and protocol["variant"] == "original"
    assert protocol["world"] == 8 and protocol["batch"] == 16 and protocol["rec_depth"] == 4
    assert protocol["inner_lr"] == 8e-4 and protocol["optimization"] == "bilevel"
    assert protocol["split_manifest_sha256"] == hashlib.sha256(SPLIT.read_bytes()).hexdigest()
    for stage, lr in (("inner", 8e-5), ("outer", 2e-5)):
        state = final["optimizer"][stage]
        assert {int(row["step"]) for row in state["state"].values()} == {10000}
        assert abs(state["param_groups"][0]["lr"] - lr) < 1e-12
    del final

    scores = []
    for path in sorted(out.glob("metrics-rank*.csv")):
        with path.open(newline="") as stream:
            scores.extend(csv.DictReader(stream))
    scores.sort(key=lambda row: row["id"])
    assert [row["id"] for row in scores] == expected and len(scores) == 20
    assert sorted(p.stem for p in (out/"fused").glob("*.png")) == expected
    metrics = {}
    for key in (key for key in METRICS if key in scores[0]):
        values = [float(row[key]) for row in scores]
        metrics[key] = {"mean": mean(values), "stdev": stdev(values)}
    eval_records = [json.loads(path.read_text()) for path in out.glob("eval-rank*.json")]
    assert len(eval_records) == 8 and sum(record["images"] for record in eval_records) == len(scores)
    assert (out / "10000_G.pth").is_file()
    draw_loss(out, list(progress.values()))
    write_csv(out / "training-loss.csv", list(progress.values()))
    write_csv(out / "metrics.csv", scores)
    summary = dict(test_pairs=len(scores), metrics=metrics, protocol=protocol, training=progress[10000],
                   evaluation_wall_seconds=max(record["seconds"] for record in eval_records))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    heading = "## 原版 PET–MRI 4:1 基线"
    lines = [
        heading, "",
        "原版 Cross-Attention、冻结 DINOv3、每路四块重建和双层 Adam。8 张 A100 从头训练 10,000 步。全局批量 16，裁块 128×128，种子 0，内外层初值为 8e-4 和 2e-4，按步衰减至初值的十分之一。",
        "固定 249 对训练、20 对测试。划分按图对 ID，病例级独立性尚未核实。这组分数衡量本地 Harvard PET–MRI 划分上的表现。",
        "MRI 与 PET 的 Y 通道用于训练。外层医学融合损失的强度、梯度和 SSIM 权重分别为 20、100、50，内层用两路平均 L1。日志总损失按外层加 20 倍内层记录，两层分别更新。曲线的内层面板展示实际优化的未加权 L1。",
        "最终 G 权重在 20 对测试图上做原尺寸评测，指标以融合亮度和两张源图亮度计算。保存的 RGB 图使用原 PET 色度复色。",
        "", "| 指标 ↑ | 20 对均值 | 逐图标准差 |", "|---|---:|---:|",
    ]
    lines.extend(f"| {key} | {values['mean']:.5f} | {values['stdev']:.5f} |"
                 for key, values in metrics.items())
    lines += ["",
              f"训练耗时 {progress[10000]['seconds'] / 60:.2f} 分钟。曲线为训练日志中每 100 步记录的窗口均值，含首步。",
              "", f"![训练步数与损失]({relative}/loss-vs-step.png)", "",
              f"[逐图指标]({relative}/metrics.csv) · [训练损失 CSV]({relative}/training-loss.csv) · [汇总]({relative}/summary.json) · [G 权重]({relative}/10000_G.pth) · [训练命令]({relative}/run.sh)"]
    report = ROOT / "docs/Experiment.md"
    text = report.read_text() if report.exists() else "# UniFusion 实验记录\n"
    if heading not in text:
        report.write_text(text.rstrip() + "\n\n" + "\n".join(lines) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
