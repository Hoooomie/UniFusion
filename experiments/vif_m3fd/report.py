"""Generate the paired M3FD results section and figures after both runs succeed."""

import csv
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = assets.ROOT
METRICS = ("MI", "VIF", "Qabf", "Qy")
VARIANTS = ("original", "joint")
BEGIN = "<!-- generated-results-start -->"
END = "<!-- generated-results-end -->"


def read_run(folder, test_ids):
    rows = {}
    for filename in sorted(folder.glob("metrics-rank*.csv")):
        with filename.open() as stream:
            for row in csv.DictReader(stream):
                key = row["id"]
                if key in rows:
                    raise ValueError(f"Duplicate metric row for {key} in {folder}.")
                rows[key] = row
    if sorted(rows) != test_ids:
        raise ValueError(f"{folder} did not evaluate precisely the declared test set.")
    for key in test_ids:
        with Image.open(folder / "fused" / (key + ".png")) as image:
            if image.size != (int(rows[key]["width"]), int(rows[key]["height"])):
                raise ValueError(f"The output PNG dimensions disagree with the metrics for {key}.")
    trace = [
        json.loads(line.removeprefix("TRAIN "))
        for line in (folder / "train.log").read_text().splitlines() if line.startswith("TRAIN ")
    ]
    evaluation = [json.loads(p.read_text()) for p in folder.glob("eval-rank*.json")]
    if len(evaluation) != 4 or sum(r["images"] for r in evaluation) != len(test_ids):
        raise ValueError(f"{folder} does not contain all four evaluation shards.")
    return rows, trace, evaluation


def make_figures(output, ids, traces):
    figure, axis = plt.subplots(figsize=(8.2, 4))
    for variant, label in zip(VARIANTS, ("Original", "Windowed MoT"), strict=True):
        axis.plot([r["step"] for r in traces[variant]], [r["loss"] for r in traces[variant]], label=label)
    axis.set(xlabel="Optimizer step", ylabel="VIF training loss")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(output / "training-loss.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(4, 4, figsize=(12, 9))
    for j, index in enumerate(range(0, len(ids), len(ids) // 4)[:4]):
        stem = ids[index]
        filename = stem + ".png"
        data = assets.M3FD / "test"
        images = (data / "ir" / filename, data / "vi" / filename,
                  output / "original/fused" / filename, output / "joint/fused" / filename)
        for i, (path, label) in enumerate(zip(images, ("Infrared", "Visible", "Original", "Windowed MoT"), strict=True)):
            with Image.open(path) as image:
                axes[j, i].imshow(image.convert("RGB"))
            axes[j, i].set_title(f"{stem} · {label}", fontsize=9)
            axes[j, i].axis("off")
    figure.tight_layout(pad=0.6)
    figure.savefig(output / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def paired_metrics(base_rows, joint_rows, ids):
    rng = np.random.default_rng(2026)
    samples = rng.integers(0, len(ids), (10000, len(ids)))
    table = [
        "| 指标 ↑ | 原版均值 ± 标准差 | 窗口化 MoT 均值 ± 标准差 | 配对均值差 | 95% 配对 Bootstrap 区间 | MoT 胜 / 平 / 负 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summaries = {}
    for metric in METRICS:
        base = np.array([float(base_rows[key][metric]) for key in ids])
        joint = np.array([float(joint_rows[key][metric]) for key in ids])
        delta = joint - base
        ci = np.percentile(delta[samples].mean(1), [2.5, 97.5])
        ties = np.isclose(delta, 0, atol=1e-8, rtol=0)
        wins, losses = int(((delta > 0) & ~ties).sum()), int(((delta < 0) & ~ties).sum())
        table.append(
            f"| {metric} | {base.mean():.5f} ± {base.std(ddof=1):.5f} | {joint.mean():.5f} ± {joint.std(ddof=1):.5f} | "
            f"{delta.mean():+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | {wins} / {int(ties.sum())} / {losses} |"
        )
        summaries[metric] = dict(
            original_mean=float(base.mean()), joint_mean=float(joint.mean()), delta=float(delta.mean()),
            delta_ci95=ci.tolist(), wins=wins, ties=int(ties.sum()), losses=losses,
        )
    return summaries, table


def main():
    output = Path(sys.argv[1]).resolve()
    relative = (Path("..") / output.relative_to(ROOT)).as_posix()
    filtered = output / "split.json"
    manifest = json.loads((filtered if filtered.is_file() else assets.M3FD / "split.json").read_text())
    ids = manifest["test"]
    results = {variant: read_run(output / variant, ids) for variant in VARIANTS}
    base_rows, base_trace, _ = results["original"]
    joint_rows, joint_trace, _ = results["joint"]
    if base_trace[-1]["step"] != joint_trace[-1]["step"]:
        raise ValueError("Final step counts differ.")
    if base_trace[-1]["shared_init_sha256"] != joint_trace[-1]["shared_init_sha256"]:
        raise ValueError("The original and joint networks did not share identical common initialization.")
    begin, end, section_title = BEGIN, END, "## 结果"
    protocol_note = []
    filtered_test = None
    if filtered.is_file():
        protocols = [json.loads((output / key / "protocol.json").read_text()) for key in VARIANTS]
        for key, protocol in zip(VARIANTS, protocols, strict=True):
            if protocol.pop("variant") != key:
                raise ValueError("Unexpected model variant in protocol.")
        split_hash = hashlib.sha256(filtered.read_bytes()).hexdigest()
        if protocols[0] != protocols[1] or protocols[0].get("split_manifest_sha256") != split_hash:
            raise ValueError("The filtered comparison used inconsistent protocols.")
        begin = "<!-- generated-bilevel-four-results-start -->"
        end = "<!-- generated-bilevel-four-results-end -->"
        section_title = "## 双层优化与四块重建的正式对照结果"
        protocol_note = [
            f"共有 {len(manifest['train']):,} 对训练图。"
            f"从上一版训练集排除了 {len(manifest['excluded_train_candidate_ids'])} 个高相似候选 ID。"
            "两组均用双层优化、每路四块重建、全局批量 16 和 128×128 裁块。",
            "本轮同时更改了训练划分、优化和重建深度，横向的历史分数变化无法归因于单一改动。",
            f"[划分与筛查清单]({relative}/split.json) · [训练协议]({relative}/original/protocol.json)", "",
        ]
        flagged = set(manifest["flagged_test_ids"])
        assert flagged and flagged < set(ids)
        filtered_test = [key for key in ids if key not in flagged]
    make_figures(output, ids, {k: v[1] for k, v in results.items()})
    summaries, table = paired_metrics(base_rows, joint_rows, ids)
    sensitivity = []
    secondary = {}
    if filtered_test:
        metrics, rows = paired_metrics(base_rows, joint_rows, filtered_test)
        secondary = {"sensitivity": {"images": len(filtered_test), "metrics": metrics}}
        sensitivity = [
            f"### 排除筛查标记后的 {len(filtered_test)} 对图", "",
            "这里过滤的是此前筛查标记的测试 ID，用于检验结论对这部分图像的敏感性。"
            "两组已从训练集移除筛查命中的候选帧，剩余场景级独立性尚未证明。", "",
            *rows, "",
        ]
    timing = [
        "| 项目 | 原版 | 窗口化 MoT |",
        "| --- | ---: | ---: |",
    ]
    original, joint = base_trace[-1], joint_trace[-1]
    for title, key, fmt in (
        ("训练步数", "step", "d"), ("总参数", "parameters", ",d"),
        ("可训练参数", "trainable_parameters", ",d"), ("训练时长 / s", "seconds", ".1f"),
        ("训练峰值分配 / MiB（4 卡中最大）", "peak_mib", ".1f"),
        ("最终 100 步平均训练损失", "loss", ".5f"),
    ):
        timing.append(f"| {title} | {original[key]:{fmt}} | {joint[key]:{fmt}} |")
    for title, function in (
        ("原尺寸评测耗时 / s（最慢分片）", lambda rows, shards: max(s["seconds"] for s in shards)),
        ("推理峰值分配 / MiB（4 卡中最大）", lambda rows, shards: max(s["peak_mib"] for s in shards)),
        ("单图模型前向耗时中位数 / s", lambda rows, shards: np.median([float(r["inference_seconds"]) for r in rows.values()])),
    ):
        values = [function(results[key][0], results[key][2]) for key in VARIANTS]
        timing.append(f"| {title} | {values[0]:.3f} | {values[1]:.3f} |")

    with (output / "paired-metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *(f"{metric}_{field}" for metric in METRICS for field in ("original", "joint", "delta"))])
        for key in ids:
            writer.writerow([key, *(x for metric in METRICS for x in (
                float(base_rows[key][metric]), float(joint_rows[key][metric]),
                float(joint_rows[key][metric]) - float(base_rows[key][metric]),
            ))])
    (output / "summary.json").write_text(json.dumps({
        "images": len(ids), "metrics": summaries,
        "training": {"original": original, "joint": joint},
        "evaluation": {k: v[2] for k, v in results.items()},
        **secondary,
    }, indent=2) + "\n")
    better = "、".join(k for k, d in summaries.items() if d["delta_ci95"][0] > 0)
    worse = "、".join(k for k, d in summaries.items() if d["delta_ci95"][1] < 0)
    section = "\n".join([
        begin, section_title, "",
        f"两组均完成 {original['step']:,} 步训练，在同一批 {len(ids)} 对图像上评测最终 G 权重。",
        f"共有模块初始状态的 SHA-256 均为 `{original['shared_init_sha256']}`。", "",
        *protocol_note,
        *(["### 官方 300 对测试图", ""] if filtered_test else []),
        *table, "",
        f"配对区间完全高于零的指标为 {better or '无'}，完全低于零的指标为 {worse or '无'}。"
        "区间按测试图像重采样 10,000 次，反映这次训练的图像间差异。本次只用了一个训练随机种子。", "",
        *sensitivity,
        *timing, "",
        "训练耗时包含数据加载和中间 checkpoint 保存。推理耗时只计模型前向，逐图同步 CUDA，包含首次运行开销。", "",
        f"![训练损失]({relative}/training-loss.png)", "",
        f"![按测试集索引四等分选出的样例]({relative}/comparison.png)", "",
        f"[逐图配对指标]({relative}/paired-metrics.csv) · [机器可读汇总]({relative}/summary.json) · "
        f"[原版产物]({relative}/original) · [MoT 产物]({relative}/joint)", "", end,
    ])
    report = ROOT / "docs/Experiment.md"
    text = report.read_text() if report.exists() else "# UniFusion 实验记录\n"
    if begin in text:
        prefix, _, rest = text.partition(begin)
        _, _, suffix = rest.partition(end)
        text = prefix + section + suffix
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    temporary = report.with_suffix(".md.partial")
    temporary.write_text(text)
    temporary.replace(report)


if __name__ == "__main__":
    main()
