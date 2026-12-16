"""Publish the paired comparison and the full machine-readable tables."""

from importlib import metadata

from r3_common import HERE, ROOT, read, save, sha
from r4_audit import check_tables, evidence, report_folder, verify_jobs
from r4_data import CELLS, MODELS, QUALITY, SIZES, verify_checkpoint
from r4_figures import display_digits, plot
from r4_iqa import IQA_PATH
from r4_stats import CONTRASTS, DETECTION, LOWER, SEGMENTATION, collect

NAMES = {"E0ft": "E0ft", "Aref-L0": "Aref + L0", "Aref-VIS": "Aref + VIS"}
LABELS = {"FRCNN": "Faster R-CNN", "FCOS": "FCOS", "LRASPP": "LR-ASPP"}
AP_NAMES = ["行人 AP50", "汽车 AP50", "公交车 AP50", "摩托车 AP50", "卡车 AP50", "mAP50", "mAP50–95"]
SEG_NAMES = ["行人 IoU", "行人 Precision", "行人 Recall", "汽车 IoU", "汽车 Precision", "汽车 Recall"]


def markdown(run, t):
    means = {(r["dataset"], r["probe"], r["metric"], r["model"]): r for r in t["by_seed"]}
    diffs = {
        (r["dataset"], r["probe"], r["metric"], r["left"], r["right"]): r
        for r in t["paired"]
        if r["seed"] == "mean"
    }
    base, l0, vis = MODELS

    def diff(key, a=vis, b=base):
        return diffs[(*key, a, b)]

    def ci(r, n=2):
        return f"{r['delta']:+.{n}f} [{r['ci_low']:+.{n}f}, {r['ci_high']:+.{n}f}]"

    def mean(ds, p, k, m):
        return means[ds, p, k, m]["mean"]

    def saving(k):
        return 100 * (1 - mean("1024x768", "cost", k, vis) / mean("1024x768", "cost", k, base))

    def comparison(ds, p, fields, labels, scale=1, digits=5):
        lines = ["| 指标 | E0ft | Aref + L0 | Aref + VIS |", "|---|---:|---:|---:|"]
        for k, label in zip(fields, labels, strict=True):
            nums = [means[ds, p, k, m] for m in MODELS]
            best = (min if k in LOWER or p == "cost" else max)(a["mean"] for a in nums)
            decimals = display_digits([scale * a["mean"] for a in nums], digits)
            values = []
            for a in nums:
                value = f"{scale * a['mean']:,.{decimals}f} ± {scale * a['std']:,.{decimals}f}"
                values.append(f"**{value}**" if a["mean"] == best else value)
            lines.append("| " + " | ".join([label, *values]) + " |")
        return "\n".join(lines)

    endpoints = [
        ("M3FD", "FRCNN", "People_AP50"),
        ("M3FD", "FCOS", "People_AP50"),
        ("MSRS", "LRASPP", "person_IoU"),
    ]
    p, r, i = [
        diff(("MSRS", "LRASPP", "person_" + metric), vis, l0)["delta"]
        for metric in ("precision", "recall", "IoU")
    ]
    person_std = [100 * means[(*endpoints[2], m)]["std"] for m in MODELS]
    msrs_mi = means["MSRS", "image", "MI", base]
    text = [
        "# UniFusion 四库补测 · E0ft、Aref + L0、Aref + VIS",
        f"运行编号 `{run.name}`。三种模型各用种子 0、1、2 训练，均评测第 2,000 步微调权重。每份权重评测 919 对图，共 8,271 张融合图。",
        "## 主要结果",
        (
            f"Aref + VIS 与等训练步数的 E0ft 相比，M3FD 行人 AP50 在 Faster R-CNN 和 FCOS 上分别变化 **{diff(endpoints[0])['delta']:+.2f}** 和 **{diff(endpoints[1])['delta']:+.2f}** 个百分点，MSRS 行人 IoU 变化 **{diff(endpoints[2])['delta']:+.2f}** 个百分点。"
            f"参数量减少 {saving('parameters'):.2f}%，融合前向 FLOPs 减少 {saving('GFLOPs'):.2f}%，中位延迟降低 {saving('median_ms'):.2f}%。"
        ),
        (
            f"固定 Aref 架构后，VIS 相对 L0 的 MSRS 行人 Recall 变化 {r:+.2f} 个百分点，Precision 变化 {p:+.2f} 个百分点，IoU 变化 {i:+.2f} 个百分点。"
            f"同一比较下，Faster R-CNN 汽车 AP50 变化 {diff(('M3FD', 'FRCNN', 'Car_AP50'), vis, l0)['delta']:+.2f} 个百分点，"
            f"MSRS 汽车 IoU 变化 {diff(('MSRS', 'LRASPP', 'car_IoU'), vis, l0)['delta']:+.2f} 个百分点。"
        ),
        "### 三组配对差异",
        "下表为左侧模型减右侧模型的百分点差，方括号内为按图配对的 95% 区间。",
        "| 配对 | Faster R-CNN 行人 AP50 | FCOS 行人 AP50 | 行人 IoU |\n|---|---:|---:|---:|\n"
        + "\n".join(
            "| "
            + NAMES[a]
            + " − "
            + NAMES[b]
            + " | "
            + " | ".join(ci(diff(k, a, b)) for k in endpoints)
            + " |"
            for a, b in CONTRASTS
        ),
        "| 配对 | Faster R-CNN mAP50 | Faster R-CNN mAP50–95 | FCOS mAP50 | FCOS mAP50–95 |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {NAMES[a]} − {NAMES[b]} | "
            + " | ".join(
                ci(diff(("M3FD", detector, k), a, b))
                for detector in ("FRCNN", "FCOS")
                for k in ("mAP50", "mAP50_95")
            )
            + " |"
            for a, b in CONTRASTS
        ),
        (
            "E0ft 从含 DINOv3 的 E0 开始，Aref 从只保留浅层输入路径的 E2 开始。L0 使用原融合损失。VIS 在训练中增加可见光方向监督，推理时与 Aref + L0 共用网络结构。"
            "两种 Aref 的比较可单独检查监督变化。Aref 与 E0ft 的比较还包含父模型训练和表征路径的差异。"
        ),
        "两个检测器的行人 AP50 均随 VIS 提高。将五类等权平均后，VIS 相对 E0ft 的 mAP50 提高，但两种检测器的 mAP50–95 差值区间都包含 0。",
        "## 检测与分割",
        "各表为三个种子的均值 ± 样本标准差。粗体标出该行最优点估计，统计不确定性见[配对区间](paired.csv)。检测与分割以百分数表示，CSV 保留 0 到 1 的原始值。",
        "M3FD 的 300 张图共含 1,090 个行人、1,171 辆汽车、42 辆公交车、41 辆摩托车和 79 辆卡车。两套冻结的 COCO 检测器都按五个共有类别评测。Lamp 的 160 个框未参与统计。稀有类别的区间通常较宽。",
    ]
    for d in ("FRCNN", "FCOS"):
        text.extend([f"### {LABELS[d]} · M3FD", comparison("M3FD", d, DETECTION, AP_NAMES, 100, 2)])
    text.extend(
        [
            "![两种检测器的类别 AP50 与 mAP](figures/detection.png)",
            "### LR-ASPP · MSRS",
            comparison("MSRS", "LRASPP", SEGMENTATION, SEG_NAMES, 100, 2),
            (
                f"VIS 相对 L0 的行人 Recall 差值为 {ci(diff(('MSRS', 'LRASPP', 'person_recall'), vis, l0))} 个百分点，"
                f"Precision 差值为 {ci(diff(('MSRS', 'LRASPP', 'person_precision'), vis, l0))} 个百分点。"
                "分割器找回了更多行人像素，同时预测为行人的像素中，误检占比上升。"
            ),
            (
                "MSRS 行人 IoU 在 E0ft、Aref + L0、Aref + VIS 三组中的种子间标准差分别为 "
                f"{person_std[0]:.2f}、{person_std[1]:.2f}、{person_std[2]:.2f} 个百分点。"
                "配对区间固定这三个训练种子，不能据此推断换用其他种子时的变化范围。"
            ),
            "## 计算成本",
            comparison("1024x768", "cost", ["parameters", "trainable"], ["总参数量", "微调参数量"], 1, 0),
            comparison(
                "1024x768",
                "cost",
                ["GFLOPs", "median_ms", "p95_ms", "peak_mib"],
                ["GFLOPs", "延迟中位数 (ms)", "P95 (ms)", "峰值显存 (MiB)"],
                1,
                2,
            ),
            "![行人任务与融合延迟](figures/costs.png)",
            (
                f"Aref + VIS 相对 E0ft 的前向 FLOPs 减少 {saving('GFLOPs'):.2f}%，"
                f"峰值显存减少 {saving('peak_mib'):.2f}%。两种 Aref 的网络结构和前向计算量相同，"
                "细小的计时差异包含测量波动。"
            ),
            (
                "单卡独占 H100，BF16，batch 1。轮换前 10 对 1024×768 RGB 输入，预热 20 次后同步计时 100 次。显存为预热后重置峰值计数的 CUDA allocated，含模型和预置输入。"
                "参数量包含冻结模块和重建头。耗时与 FLOPs 只覆盖实际融合推理，排除重建、图像读写和下游任务。按 1 MAC = 2 FLOPs 单独运行 FlopCounterMode。"
                "计入卷积、矩阵乘法及注意力中的两次矩阵乘法。归一化、激活、偏置加法、插值等未单独计数。[算子明细](audit.json)"
            ),
            "## 跨数据集图像质量",
            (
                "各库独立按图等权平均，TNO 使用 TarDAL 整理的 37 对，RoadScene 使用原始 221 对。T&R 代理集里的 Road42 不追加计数。"
                "M3FD 是训练同域测试集，MSRS、RoadScene、TNO 是跨库评测。感知分数依赖自然图像质量模型，需结合下游结果解读。"
            ),
            "### Aref + VIS 相对 E0ft 的原始四项指标变化",
            (
                f"以 MI 为例，VIS 相对 E0ft 在 RoadScene 上变化 {diff(('RoadScene', 'image', 'MI'))['delta']:+.4f}，"
                f"在 TNO 上变化 {diff(('TNO', 'image', 'MI'))['delta']:+.4f}，两个外部库方向相反。"
                f"同一库内也可见种子波动。E0ft 在 MSRS 的 MI 依次为 {msrs_mi['seed_0']:.4f}、"
                f"{msrs_mi['seed_1']:.4f}、{msrs_mi['seed_2']:.4f}。"
            ),
            "差值保留原始单位。方括号内为按图配对的 95% 区间。正值表示 Aref + VIS 的均值更高。",
            "| 数据集 | MI | VIF | Qabf | Qy |\n|---|---:|---:|---:|---:|\n"
            + "\n".join(
                "| " + ds + " | " + " | ".join(ci(diff((ds, "image", k)), 4) for k in QUALITY[:4]) + " |"
                for ds in SIZES
            ),
            (
                "按三个种子的均值，Aref + VIS 在 M3FD 和 MSRS 的 MI、VIF 最高，Aref + L0 在 RoadScene 和 TNO 的 MI 最高。"
                "E0ft 在四库的 SSIM 均最高。感知指标的排序也有差别，E0ft 在 M3FD、MSRS、RoadScene 的 NIQE 最低，"
                "这三个库的 MUSIQ 则均由 Aref + L0 取得最高均值。"
            ),
            "![四库质量指标均值与排名](figures/quality.png)",
        ]
    )
    for ds, n in SIZES.items():
        text.extend(
            [
                f"### {ds} · {n} 对",
                comparison(ds, "image", QUALITY, [k + (" ↓" if k in LOWER else " ↑") for k in QUALITY]),
            ]
        )
    text.extend(
        [
            "## 协议与复现",
            (
                "- 使用 M3FD 固定的 3,690 对训练图，双卡 DDP、全局批量 16、裁块 128、BF16。父模型双层优化 10,000 步，内外层学习率分别为 8e-4 和 2e-4，指数衰减至初值的十分之一。冻结表征后用 2e-5 微调 2,000 步。核对同种子第 1、20、200、2,000 步的双卡批次指纹。\n"
                "- 保留 7 份历史权重，新增种子 1、2 的 E0 和 E0ft。旧 Aref 与第三轮 Aref + L0 种子 0 权重的 SHA-256 一致。复用 5,143 张融合图，新生成 3,128 张。\n"
                "- 所有评分均读取量化的原尺寸 8 位 RGB PNG。传统指标使用 Pillow 灰度，VIF 采用 IEEE FP32 卷积。NIQE 和 BRISQUE 分别使用 PyIQA 0.1.17、PIQ 0.8.0 的灰度 [0,1] 输入。沿用裁块消融口径，与早期 EVAFusion 实现略有差异。MUSIQ 和 MANIQA 使用 KonIQ 权重和 RGB 输入，MANIQA 为 FP16、20 个均匀裁块，小图使用 PyIQA 默认缩放。\n"
                "- 使用冻结的 Faster R-CNN MobileNetV3 Large 320 FPN、FCOS ResNet50 FPN，分数阈值 0.001，101 点插值 AP，IoU 从 0.50 到 0.95，步长 0.05。LR-ASPP MobileNetV3 Large 按全库累计像素，忽略标签 255，预测阳性数为并集减真值数再加 TP。\n"
                "- 每库按图配对重采样 5,000 次，各种子和模型共享抽样索引。每次重新汇总 AP、像素比值和图像均值，先计算同种子差值，再平均三个种子，取 2.5% 和 97.5% 分位数。区间反映图像抽样误差，种子间波动由标准差描述。多项比较均为探索性结果，未校正多重比较。两个检测器共享 COCO 训练域，测试集也已用于此前分析。"
            ),
            "[图像质量](fusion.csv) · [逐类检测](detection.csv) · [分割](segmentation.csv) · [成本](costs.csv) · [逐种子与均值](by_seed.csv) · [配对差异](paired.csv) · [覆盖度](coverage.csv) · [协议与校验值](protocol.json) · [复现命令](../../../../experiments/vif_m3fd/R4.md)",
            f"原始预测和训练日志保存在本地。第四轮目录为 `runs/vif_m3fd/r4/{run.name}`。",
        ]
    )
    return "\n\n".join(text) + "\n"


def report(run):
    verify_jobs(run)
    tables = collect(run)
    check_tables(tables)
    rep = report_folder(run)
    for k, v in tables.items():
        save(rep / (k + ".csv"), v)
    plot(tables, rep / "figures")
    save(rep / "README.md", markdown(run, tables))
    manifest = read(run / "manifest.json")
    files = [rep / (k + ".csv") for k in tables] + list((rep / "figures").glob("*.png")) + [rep / "README.md"]
    versions = {
        k: metadata.version(k)
        for k in ("torch", "torchvision", "numpy", "Pillow", "scipy", "timm", "opencv-python-headless")
    }
    versions.update({d.name: d.version for d in metadata.distributions(path=[str(IQA_PATH)])})
    scripts = [
        *HERE.glob("r4_*.py"),
        HERE / "run_r4.py",
        HERE / "gate_detection.py",
        HERE / "gate_eval.py",
        HERE / "gate_stats.py",
        HERE / "run_polarity.py",
        HERE / "requirements-r4.txt",
        HERE / "compare.py",
        HERE / "r3_eval.py",
        ROOT / "Metric/Metric_torch.py",
    ]
    save(
        rep / "protocol.json",
        {
            "run": run.name,
            "counts": SIZES,
            "models": MODELS,
            "seeds": [0, 1, 2],
            "checkpoints": {c: verify_checkpoint(run, c) for c in CELLS},
            "assets": manifest["assets"],
            "evidence": evidence(run),
            "iqa": manifest["iqa"],
            "bootstrap": {"draws": 5000, "seed": 0, "unit": "image", "quantiles": [0.025, 0.975]},
            "versions": versions,
            "scripts": {str(p.relative_to(ROOT)): sha(p) for p in sorted(scripts)},
            "files": {str(f.relative_to(rep)): sha(f) for f in sorted(files)},
        },
    )
