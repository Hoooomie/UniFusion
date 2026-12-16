"""Publish the control separately so that it can be read while the ablation runs."""

import os

from r3_common import HERE, ROOT, read, save, sha
from r4_data import QUALITY, SIZES
from r4_stats import DETECTION, LOWER, SEGMENTATION
from r5_audit import audit, evidence, tables_check, verify_jobs
from r5_data import architectures, cells, checkpoint, folder, work
from r5_figures import KEYS, plots
from r5_stats import COSTS, collect
from r5_train import LOSSES, REPORT, SHALLOW


def destination(run, stage):
    root = ROOT / "reports/m3fd/r5" / run.name
    return root if stage == "all" else root / stage


def markdown(run, stage, t):
    lookup = {(r["dataset"], r["probe"], r["metric"], r["model"]): r for r in t["by_seed"]}
    changes = {
        (r["kind"], r["contrast"], r["condition"], r["dataset"], r["probe"], r["metric"]): r
        for r in t["paired"]
        if r["seed"] == "mean"
    }
    groups = architectures(stage)
    order = [a for a in ("DINO", *SHALLOW) if a in groups]
    models = [a + "-" + l for a in order for l in LOSSES]

    def model(m):
        a, l = m.split("-")
        return ("E0ft" if a == "DINO" else a) + " / " + ("L0" if l == "L0" else "L0 + VIS")

    def table(headers, body):
        def line(values):
            return "| " + " | ".join(values) + " |"

        return "\n".join(
            [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *[line(r) for r in body]]
        )

    def value(m, key):
        d, p, k = key
        row = lookup[d, p, k, m]
        if p == "cost":
            if k in ("parameters", "fusion", "active"):
                return f"{int(row['mean']):,}"
            if k == "GFLOPs":
                return f"{row['mean']:.2f}"
        n = 6 if k == "Nabf" else 5 if p == "image" else 2
        scale = 1 if p in ("image", "cost") else 100
        return f"{row['mean'] * scale:.{n}f} ± {row['std'] * scale:.{n}f}"

    def full(headers, keys):
        return table(["模型 / 监督", *headers], [[model(m), *[value(m, k) for k in keys]] for m in models])

    def delta(kind, contrast, condition, k):
        r = changes.get((kind, contrast, condition, *k))
        if r is None and kind == "architecture":
            a, b = contrast.split("-")
            r = changes[kind, b + "-" + a, condition, *k]
            point, lo, hi = -r["delta"], -r["ci_high"], -r["ci_low"]
        else:
            point, lo, hi = r["delta"], r["ci_low"], r["ci_high"]

        def signed(x):
            digits = 4 if k[1] == "image" else 2
            return f"{x:+.{digits}f}" if abs(x) >= 0.5 * 10**-digits or x == 0 else f"{x:+.2g}"

        return f"{signed(point)} [{signed(lo)}, {signed(hi)}]"

    def effects(items):
        return table(
            ["差值", "Faster R-CNN 行人 AP50", "FCOS 行人 AP50", "MSRS 行人 IoU"],
            [[label, *[delta(kind, c, l, k) for k in KEYS]] for label, kind, c, l in items],
        )

    def broader(items):
        keys = [("M3FD", d, "mAP50") for d in ("FRCNN", "FCOS")] + [("MSRS", "LRASPP", "car_IoU")]
        return table(
            ["差值", "Faster R-CNN mAP50", "FCOS mAP50", "MSRS 汽车 IoU"],
            [[label, *[delta(kind, c, l, k) for k in keys]] for label, kind, c, l in items],
        )

    def versus_f4(groups):
        return [
            (f"{'E0ft' if a == 'DINO' else a} − F4，{loss}", "architecture", a + "-F4", l)
            for l, loss in zip(LOSSES, ("L0", "L0 + VIS"))
            for a in groups
            if a != "F4"
        ]

    def quality_effects(groups):
        return table(
            ["差值", *QUALITY[:4]],
            [
                [f"{label} · {d}", *[delta(kind, c, l, (d, "image", k)) for k in QUALITY[:4]]]
                for label, kind, c, l in versus_f4(groups)
                for d in SIZES
            ],
        )

    title = {
        "control": "完整 DINOv3 与浅层模型的 VIS 对照",
        "all": "VIS 方向监督与融合器消融",
        "fusion": "浅层模型的融合器消融",
    }[stage]
    n = len(cells(stage))
    txt = [
        f"# UniFusion 第五轮 · {title}",
        f"运行编号 `{run.name}`。{len(models)} 个配置，种子 0、1、2，共 {n} 份终点权重、{n * 919:,} 张融合图。各表为三个种子的均值 ± 样本标准差。检测及分割表使用百分数，配对差值使用百分点。",
        "F4 指现有 Aref，保留浅层 CNN 和四轮双向交叉注意力。E0ft 保留完整 DINOv3。VIS 表示在 L0 上增加可见光方向监督，推理时没有方向修正或门控。",
        "配对表将前项减去后项，方括号内为 95% 按图配对区间。交互项为前一架构的 VIS 增益减去后一架构的 VIS 增益。所有区间固定三个训练种子，种子波动另见[逐种子表](by_seed.csv)。",
    ]
    doc = os.path.relpath(HERE / "R5.md", destination(run, stage))
    links = [f"[复现方法与结构定义]({doc})", "[全部配对差值](paired.csv)", "[成本差值](cost_deltas.csv)"]
    if stage == "all" and destination(run, "control").exists():
        links.insert(0, "[独立架构对照](control/README.md)")
    txt.insert(1, " · ".join(links))
    txt.insert(
        3,
        "本表的 **Qy 已统一修正**。7×7 高斯核由归一化一维核的外积生成，权重和从 7 恢复到 1。第四轮沿用旧窗口，跨轮请使用[新旧 Qy 对照](qy_correction.csv)。其余 14 项图像指标口径保持不变。",
    )
    if stage != "fusion":
        txt.extend(
            [
                "## A · 完整架构能从 VIS 获益多少",
                effects(
                    [
                        ("E0ft 内 VIS 增益", "loss", "DINO", "VIS-L0"),
                        ("F4 内 VIS 增益", "loss", "F4", "VIS-L0"),
                        *versus_f4(["DINO"]),
                        ("交互，E0ft − F4", "interaction", "DINO-F4", "VIS-L0"),
                    ]
                ),
                broader(versus_f4(["DINO"])),
                "### 完整架构相对 F4 的四库差值",
                quality_effects(["DINO"]),
                "![架构与监督](figures/interaction.png)",
                "同架构两条微调分支从同一种子的同一份父权重启动。跨架构差值同时包含父模型训练和表征路径的影响，不能单独归因于预训练语义。",
            ]
        )
    if stage != "control":
        txt.extend(
            [
                "## B · 浅层 CNN 的融合器",
                "FZ 保留原输出头、去掉全部交叉注意力。F2、F3、F4 分别保留一、二、四轮双向更新。F0 为三层卷积，F1 加一个残差块，F5 使用五个残差块及一层额外卷积。F0、F1、F5 的推理路径均为纯 CNN。F5 比 F4 少 2,120 个融合参数，差距约 0.42%。",
                "### 相同监督下与 F4 比较",
                effects(versus_f4(SHALLOW)),
                broader(versus_f4(SHALLOW)),
                "### 逐步改变交叉注意力轮数、输出头和卷积深度",
                effects(
                    [
                        (f"{a} − {b}，{label}", "architecture", a + "-" + b, loss)
                        for loss, label in zip(LOSSES, ("L0", "L0 + VIS"))
                        for a, b in (
                            ("F2", "FZ"),
                            ("F3", "F2"),
                            ("F4", "F3"),
                            ("FZ", "F0"),
                            ("F1", "F0"),
                            ("F5", "F1"),
                        )
                    ]
                ),
                "![保留原输出头的深度消融](figures/depth.png)",
                "![纯卷积对照](figures/cnn.png)",
                "### 各结构的 VIS 增益及交互",
                effects(
                    [(a + " 内 VIS 增益", "loss", a, "VIS-L0") for a in SHALLOW]
                    + [(a + " − F4，交互", "interaction", a + "-F4", "VIS-L0") for a in SHALLOW if a != "F4"]
                ),
                "完整的同损失两两差值、逐种子区间和各项交互见[配对表](paired.csv)。FZ 与 F0 的差异同时涉及输出头和激活函数。深度变化也会改变参数量。",
                "<details>\n<summary>展开浅层融合器相对 F4 的四库差值与 95% 配对区间</summary>\n\n"
                + quality_effects(SHALLOW)
                + "\n\n</details>",
            ]
        )
    txt.extend(
        ["## M3FD 检测", "300 张图，五类 COCO 共有标签。Lamp 的 160 个框未参与统计。以下五个类别列为 AP50。"]
    )
    for d, label in [("FRCNN", "Faster R-CNN MobileNetV3 Large 320 FPN"), ("FCOS", "FCOS ResNet50 FPN")]:
        txt.extend(
            [
                "### " + label,
                full(
                    ["行人", "汽车", "公交车", "摩托车", "卡车", "mAP50", "mAP50–95"],
                    [("M3FD", d, k) for k in DETECTION],
                ),
            ]
        )
    txt.extend(
        [
            "## MSRS 分割",
            "LR-ASPP MobileNetV3 Large 按全库累计像素计算，忽略标签 255。",
            full(
                ["行人 IoU", "行人 Precision", "行人 Recall", "汽车 IoU", "汽车 Precision", "汽车 Recall"],
                [("MSRS", "LRASPP", k) for k in SEGMENTATION],
            ),
            "## 推理成本",
            full(
                ["总参数", "融合参数", "推理活跃参数", "GFLOPs", "中位 ms", "P95 ms", "峰值 MiB"],
                [("1024x768", "cost", k) for k in COSTS],
            ),
            "![推理成本与质量](figures/cost.png)",
            "[成本差值](cost_deltas.csv)列出同种子差值、均值、样本标准差和最小至最大值。各次计时使用相同的十对图像，未对计时做图像重采样。",
            "独占 H100 80GB，1024×768、BF16、batch 1，预热 20 次后同步计时 100 次。峰值为 CUDA allocated，含模型和预置输入。总参数含重建头，推理活跃参数剔除重建头和未起作用的 DINO 掩码 token，按共享权重去重。FLOPs 单独测量一次实际融合前向，1 MAC 计 2 FLOPs，计卷积和矩阵乘法，含注意力矩阵乘法。归一化、插值、激活与图像读写未计入。",
            "## 四库质量",
            "各库按图等权。RoadScene 使用完整 221 对，TNO 使用 TarDAL 汇集的 37 对。感知质量沿用裁块消融的 PyIQA 0.1.17 和 PIQ 0.8.0，与早期 EVAFusion 口径有差异。",
        ]
    )
    for d, n in SIZES.items():
        txt.append(f"### {d} · {n} 对")
        for fields in [QUALITY[:4], QUALITY[4:11], QUALITY[11:]]:
            txt.append(
                full([k + (" ↓" if k in LOWER else " ↑") for k in fields], [(d, "image", k) for k in fields])
            )
    txt.extend(
        [
            "## 协议和数据",
            "M3FD 固定 3,690 对训练划分，双卡 DDP、全局批量 16、裁块 128、BF16。父模型双层训练 10,000 步，内外学习率 8e-4、2e-4，指数衰减至十分之一。冻结表征和重建分支后各自以 2e-5 微调 2,000 步。第 500 步只作诊断。",
            "5,000 次按图配对重采样，各模型和种子共享抽样权重。每次重算 AP、汇总像素比值和图像均值，同种子相减后取三种子均值，取 2.5% 和 97.5% 分位数。所有比较为探索性分析，未经多重比较校正，区间包含 0 不能据此判定等效。",
            "CSV 中检测和分割点估计为 0 到 1 比例。配对表 pp 为百分点。DINO 对应 E0ft，VIS 对应 L0 + VIS。各项显示值独立四舍五入。",
        ]
    )
    txt.append(" · ".join(f"[{k}]({k}.csv)" for k in t) + " · [协议](protocol.json) · [审计](audit.json)")
    return "\n\n".join(txt) + "\n"


def publish(run, stage, audit_only=False):
    rep = destination(run, stage)
    if not audit_only:
        verify_jobs(run, stage)
        t = collect(run, stage)
        tables_check(t, stage)
        for k, v in t.items():
            save(rep / (k + ".csv"), v)
        plots(t, stage, rep / "figures")
        save(rep / "README.md", markdown(run, stage, t))
        scripts = [
            *HERE.glob("r5_*.py"),
            HERE / "run_r5.py",
            HERE / "compare.py",
            HERE / "gate_experiment.py",
            HERE / "run_r4.py",
            HERE / "r3_eval.py",
            ROOT / "Metric/Metric_torch.py",
            *HERE.glob("r4_*.py"),
            ROOT / "models/network_dinov3.py",
        ]
        files = [rep / (k + ".csv") for k in t] + [
            rep / "README.md",
            *sorted((rep / "figures").glob("*.png")),
        ]
        save(
            rep / "protocol.json",
            {
                "run": run.name,
                "stage": stage,
                "seeds": [0, 1, 2],
                "datasets": SIZES,
                "Qy": {
                    "window": "normalized Gaussian outer product",
                    "size": 7,
                    "sigma": 1.5,
                    "padding": "zero",
                    "legacy_field": "Qy_legacy",
                },
                "bootstrap": {"draws": 5000, "seed": 0, "quantiles": [0.025, 0.975]},
                "versions": read(REPORT / "protocol.json")["versions"],
                "checkpoints": {
                    c: {
                        "sha256": checkpoint(run, c),
                        "parent": read(folder(run, c) / "protocol.json")["init_checkpoint_sha256"],
                        "path": str((folder(run, c) / "2000_G.pth").relative_to(ROOT)),
                        "device": read(work(run, c) / "costs.json")["device"],
                    }
                    for c in cells(stage)
                },
                "evidence": evidence(run, stage),
                "scripts": {str(f.relative_to(ROOT)): sha(f) for f in sorted(scripts)},
                "files": {str(f.relative_to(rep)): sha(f) for f in files},
            },
        )
    audit(run, stage, rep)
