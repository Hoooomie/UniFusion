"""Deterministic figures, matched visual cases and Chinese stage report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from r6_common import read, save, rows, pairs, R3, images
from r7_common import OLD
from r7_stats import pred
from r7_report import LAM, BETA
from r7_select import B1, D2, C3, X, KEYS, PREC, arm, location
from gate_detection import matched_by_class

NAMES = [
    "FCOS · person AP50",
    "MSRS · person IoU",
    "FCOS · mAP50–95",
    "Faster R-CNN · mAP50–95",
]
CH = ["FCOS 行人 AP50", "MSRS 行人 IoU", "FCOS 五类", "Faster 五类"]
NAVY = "#16324a"
TEAL = "#007b79"
RUST = "#b95330"
ALIASES = {
    B1: "B1",
    D2: "D2",
    C3: "C3",
    X: "X",
    arm(0): "B0",
    arm(0.5): "D1",
    arm(1, 0.5, "mean"): "C1",
    arm(1, 0.5, "shift"): "C2",
}


def label(x):
    short = ALIASES.get(x.arm, "")
    return f"{short} {x.map} λ{x.lambda_vis:g} β{x.beta:g} α{x.intensity:g}".strip()


def finish(fig, rep, file):
    fig.savefig(rep / file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(rep, v, paired, status):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#9daeb7",
            "text.color": NAVY,
        }
    )
    (rep / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    failed = {r["id"].split("-")[2] for r in status if r["result"] == "failed"}
    for j, ax in enumerate(axes.flat):
        z = np.array([[v.get(arm(l, b), [np.nan] * 4)[j] for b in BETA] for l in LAM])
        ax.set_facecolor("#eef1f4")
        im = ax.imshow(z, cmap="viridis", aspect="auto")
        for i, l in enumerate(LAM):
            for k, b in enumerate(BETA):
                a = arm(l, b)
                tag = "×" if a in failed else "·"
                col = RUST if a in failed else "#80909f"
                if np.isfinite(z[i, k]):
                    tag = f"{z[i, k]:.2f}" + ("*" if a in ALIASES and a != X else "")
                    col = "white" if im.norm(z[i, k]) < 0.58 else "#0d2537"
                ax.text(k, i, tag, color=col, ha="center", va="center", fontsize=9)
        ax.set(
            xticks=range(len(BETA)),
            xticklabels=BETA,
            yticks=range(len(LAM)),
            yticklabels=LAM,
            xlabel="β",
            ylabel="λ",
            title=NAMES[j] + " (%)",
        )
    fig.suptitle(
        "F2   /   α = 20     ·     * R6     ·     unmarked values R7     ·     blank cells unmeasured     ·     × failed",
        fontsize=12,
    )
    finish(fig, rep, "figures/grid.png")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for j, ax in enumerate(axes.flat):
        for b, color in [(0, NAVY), (0.5, TEAL)]:
            seq = [v.get(arm(l, b), [np.nan] * 4)[j] for l in LAM]
            ax.plot(LAM, seq, "o-", label=f"β = {b:g}", color=color)
        ax.set(xticks=LAM, title=NAMES[j], xlabel="λ", ylabel="%")
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend()
    finish(fig, rep, "figures/lambda.png")
    tracks = [
        ("X − D2", X + " - " + D2),
        ("X − C3", X + " - " + C3),
        ("X − B1", X + " - " + B1),
        ("Interaction", "interaction"),
    ]
    for l in (0, 1, 2, 4):
        for m in ("mean", "shift"):
            tracks.append((f"λ{l} local − {m}", arm(l, 0.5) + " - " + arm(l, 0.5, m)))
    fig, axes = plt.subplots(1, 4, figsize=(14, 5), sharey=True, layout="constrained")
    for j, ax in enumerate(axes):
        ax.axvline(0, color="#a6b9bb", lw=1)
        for i, (_, name) in enumerate(tracks):
            t = paired.get(("F2", name, KEYS[j]))
            if t:
                col = RUST if i == 3 else TEAL if i >= 4 else NAVY
                ax.plot([t["lo"], t["hi"]], [i, i], color=col)
                ax.scatter(t["delta"], i, color=col, s=22)
        ax.set(
            yticks=range(len(tracks)),
            yticklabels=[t[0] for t in tracks],
            xlabel="pp",
            title=NAMES[j],
        )
        ax.grid(axis="y", alpha=0.17)
    axes[0].invert_yaxis()
    finish(fig, rep, "figures/contrasts.png")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for a, t in v.items():
        ax.scatter(
            t[0], t[1], s=24, color=TEAL if a.startswith("local") else RUST, alpha=0.7
        )
        if a in (B1, D2, C3, X):
            ax.annotate(
                ALIASES[a], (t[0], t[1]), xytext=(4, 4), textcoords="offset points"
            )
    ax.set(
        xlabel="FCOS person AP50 (%)",
        ylabel="MSRS person IoU (%)",
        title="F2   /   local (teal) and controls (orange)",
    )
    finish(fig, rep, "figures/tradeoffs.png")


def examples(run, rep, configs):
    if not all(a in configs for a in (B1, D2, C3, X)):
        return False
    (rep / "examples").mkdir(exist_ok=True)
    src = read(R3 / "inputs/sources.json")
    sample = read(run / "environment.json")["examples"]
    arms = [B1, D2, C3, X]
    det = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    metrics = {}
    for a in arms:
        x = configs[a]
        c = x.source_cell or x.id
        det[a] = read(pred(run, c, "FCOS"))
        ids = list(pairs("M3FD"))
        _, tp, hits = matched_by_class(det[a], src, ids)["People"]
        ntp = np.cumsum(tp[:, 0])
        precision = ntp / np.arange(1, len(ntp) + 1)
        recall = ntp / sum(map(len, hits))
        ax.plot(
            recall,
            np.maximum.accumulate(precision[::-1])[::-1],
            label=ALIASES[a],
            lw=1.6,
        )
        metrics[a] = {
            "m3fd": {k: np.mean(h >= 0.3) for k, h in zip(ids, hits) if len(h)},
            "msrs": {
                r["id"]: int(r["person_tp"]) / int(r["person_union"])
                for r in rows(pred(run, c, "LRASPP"))
                if int(r["person_actual"])
            },
        }
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="FCOS person, IoU 0.50   /   seed 0",
        xlabel="Recall",
        ylabel="Interpolated precision",
    )
    ax.legend()
    finish(fig, rep, "figures/pr.png")
    for tag in ("m3fd", "msrs"):
        ranks = sorted((metrics[X][tag][i] - v, i) for i, v in metrics[D2][tag].items())
        sample[tag + "_low"] = ranks[0][1]
        sample[tag + "_high"] = ranks[-1][1]
    save(
        rep / "examples/selection.json",
        dict(
            ids=sample,
            method="R3 fixed IDs + seed 0 X minus D2 per-image FCOS recall at 0.30 and MSRS person IoU extrema",
        ),
    )
    for ds in ("M3FD", "MSRS"):
        sel = [(key, k) for key, k in sample.items() if k in pairs(ds)]
        fig, axes = plt.subplots(
            len(sel),
            6,
            figsize=(14, len(sel) * 2.25),
            squeeze=False,
            layout="constrained",
        )
        for row, (key, k) in zip(axes, sel):
            paths = list(pairs(ds)[k])
            roots = []
            for a in arms:
                x = configs[a]
                root = (
                    images(OLD, x.source_cell, ds)
                    if x.source_cell
                    else location(run, x) / ds
                )
                roots.append(root)
                paths.append(root / "fused" / (k + ".png"))
            if ds == "M3FD":
                boxes = [b for name, b in src["boxes"][k] if name == "People"]
                idx = next(
                    (
                        r["person"] - 1
                        for r in src["windows"]
                        if r["id"] == k and r["sign"] == key
                    ),
                    0,
                )
                x0, y0, x1, y1 = boxes[idx]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            else:
                from r3_common import MSRS

                with Image.open(
                    MSRS / "inputs/Segmentation_labels" / (k + ".png")
                ) as im:
                    yy, xx = np.where(np.asarray(im) == 2)
                cx, cy = (np.median(xx), np.median(yy)) if len(xx) else (320, 240)
            for j, (p, axis) in enumerate(zip(paths, row)):
                with Image.open(p) as im:
                    axis.imshow(np.array(im.convert("RGB")))
                    w, h = im.size
                if j >= 2 and ds == "M3FD":
                    d = det[arms[j - 2]][k]
                    for b, cl, score in zip(d["boxes"], d["labels"], d["scores"]):
                        if cl == 1 and score >= 0.3:
                            axis.add_patch(
                                Rectangle(
                                    b[:2],
                                    b[2] - b[0],
                                    b[3] - b[1],
                                    ec="#00fadc",
                                    fill=False,
                                    lw=0.9,
                                )
                            )
                elif j >= 2:
                    with Image.open(roots[j - 2] / "masks" / (k + ".png")) as im:
                        mask = np.asarray(im) == 15
                    if mask.any():
                        axis.contour(
                            mask, levels=[0.5], colors=["#00fadc"], linewidths=0.6
                        )
                size = 144
                u = np.clip(cx, size, w - size)
                t = np.clip(cy, size, h - size)
                axis.set(
                    xlim=(u - size, u + size),
                    ylim=(t + size, t - size),
                    xticks=[],
                    yticks=[],
                )
            row[0].set_ylabel(key + "\n" + k, rotation=0, labelpad=40, va="center")
        for axis, name in zip(axes[0], ["IR", "VIS", "B1", "D2", "C3", "X"]):
            axis.set_title(name)
        finish(fig, rep, "examples/" + ds + ".png")
    return True


def fmt(t):
    if t is None:
        return "—"
    return f"{t['delta']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"


def table(lines, header, values):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in values)
    lines.append("")


def present(run, rep, phase, data, points, paired, grads, status):
    def full(arch):
        return {
            a: g[0]
            for a, g in data[arch].items()
            if len(g) == 3 and all(k in points[x] for x in g.values() for k in KEYS)
        }

    def mean(arch, a, k):
        arr = [points[x][k] for x in data[arch][a].values() if k in points[x]]
        return np.mean(arr) if len(arr) == 3 else np.nan

    def values(arch):
        return {a: np.array([mean(arch, a, k) * 100 for k in KEYS]) for a in full(arch)}

    v = values("F2")
    configs = full("F2")
    figures(rep, v, paired, status)
    visual = examples(run, rep, configs)
    selection = read(rep / "selection.json")
    selected = selection.get("locked", selection.get("provisional", []))
    n = sum(not x.source_cell for x in points)
    lines = [
        "# UniFusion R7 · VIS 方向监督与强度降权",
        "",
        f"运行 {run.name}，阶段 {phase}。新增 {n} 个已评测终点，共 {2000 * n:,} 步。复用 {len(points) - n} 个历史终点，含 F4 自身的 9 个对照。",
        "",
        "[逐种子结果](by_seed.csv) · [配对区间](paired.csv) · [梯度](gradients.csv) · [矩阵](matrix.csv) · [选型](selection.json) · [审计](audit.json)",
        "",
        "主表为三种子均值，单位为 %。下游差值和交互以百分点计，方括号为 95% 配对区间。画质按原量纲。",
        "",
    ]

    from r7_analysis import interpret

    lines.extend(interpret(rep, data, points, paired, selection, label, table))

    def rows4(arch, arms):
        vals = values(arch)
        return [
            [label(full(arch)[a])] + [f"{z:.3f}" for z in vals[a]]
            for a in arms
            if a in vals
        ]

    def contrasts(arch, items):
        table(
            lines,
            ["配对差值", *CH],
            [
                [name, *[fmt(paired.get((arch, c, k))) for k in KEYS]]
                for name, c in items
                if (arch, c, KEYS[0]) in paired
            ],
        )

    def xcomp(arch):
        contrasts(
            arch,
            [("X − " + ALIASES[b], X + " - " + b) for b in (D2, C3, B1)]
            + [("X − " + m, X + " - " + arm(2, 0.5, m)) for m in ("mean", "shift")]
            + [("四角交互", "interaction")],
        )

    if {B1, D2, C3, X} <= v.keys():
        lines.append("## 联合方案 X 的收益与交互")
        add = v[D2] + v[C3] - v[B1]
        table(
            lines,
            ["方案", *CH],
            rows4("F2", [B1, D2, C3, X, arm(2, 0.5, "mean"), arm(2, 0.5, "shift")])
            + [["加性参照 D2 + C3 − B1", *[f"{t:.3f}" for t in add]]],
        )
        xcomp("F2")
        for j, name in enumerate(CH):
            t = paired["F2", "interaction", KEYS[j]]
            desc = (
                "区间完全在零以下"
                if t["hi"] < 0
                else "区间完全在零以上"
                if t["lo"] > 0
                else "区间含零，交互方向尚不确定"
            )
            lines.append(
                f"- {name} 相对 D2 为 {v[X][j] - v[D2][j]:+.3f}，相对 C3 为 {v[X][j] - v[C3][j]:+.3f}。交互 {t['delta']:+.3f}，{desc}。"
            )
        lines += [
            "",
            "交互按 X − D2 − C3 + B1 计算。负值与共同作用路径、收益饱和或副作用均相容，无法单凭它区分机制。",
            "",
        ]
    lines += [
        "## 权重扫描与位置对照",
        "",
        "![四项指标热图](figures/grid.png)",
        "",
        "星号表示复用，普通数值表示新测，点号表示未完成，叉号表示失败。只在已测范围归纳峰值。",
        "",
        "![方向系数曲线](figures/lambda.png)",
    ]
    table(lines, ["β=0，α=20", *CH], rows4("F2", [arm(l) for l in LAM]))
    for j, name in enumerate(CH):
        if v:
            best = max(v, key=lambda a: v[a][j])
            lines.append(
                f"- {name} 当前最高为 {v[best][j]:.3f}%，对应 {label(configs[best])}。"
            )
    lines += ["", "![位置与交互](figures/contrasts.png)"]
    contrasts(
        "F2",
        [
            (
                f"λ{x.lambda_vis:g} β{x.beta:g} 局部 − {m}",
                a + " - " + arm(x.lambda_vis, x.beta, m),
            )
            for a, x in configs.items()
            if x.map == "local"
            for m in ("mean", "shift")
        ]
        + [
            (f"λ2 对 λ0 的位置差变化 · {m}", "position_change_" + m)
            for m in ("mean", "shift")
        ],
    )
    if any(x.intensity != 20 for x in configs.values()):
        lines.append("### 全图固定降权")
        table(
            lines,
            ["固定强度", *CH],
            rows4("F2", [a for a, x in configs.items() if x.intensity != 20]),
        )
        contrasts(
            "F2",
            [
                (f"α10 λ{l} − α20 λ{2 * l}", arm(l, 0, i=10) + " - " + arm(2 * l))
                for l in (1, 2, 3, 4)
            ],
        )
        lines.append(
            "上述配对保持 λ/α 相同，梯度和 SSIM 权重不变。mean 依裁块调整，固定 α 只近似平均减权量。"
        )
    lines += [
        "",
        "## 精确率、召回与敏感性",
        "",
        "以下差值均相对 F2 同种子 D2。固定精确率召回沿用 R6 的 50% 和 80% 阈值。",
    ]
    focus = list(dict.fromkeys(a for a in [X, *selected] if a in v))
    metrics = [
        ("分割行人精确率", PREC),
        ("分割行人召回", "MSRS|LRASPP|person_recall"),
        ("行人边界 IoU", "MSRS|LRASPP|person_BoundaryIoU"),
        ("行人远处误报率", "MSRS|LRASPP|person_far_FPR"),
        ("汽车 IoU", "MSRS|LRASPP|car_IoU"),
        ("Faster 行人 AP50", "M3FD|FRCNN|People_AP50"),
        ("FCOS 小行人召回@0.3", "M3FD|FCOS|recall_small_0.3"),
        ("FCOS 召回 P50", "M3FD|FCOS|recall_at_precision_0.5"),
        ("FCOS 召回 P80", "M3FD|FCOS|recall_at_precision_0.8"),
        ("M3FD 267 AP50", "M3FD267|FCOS|People_AP50"),
        ("MSRS 159 IoU", "MSRS159|LRASPP|person_IoU"),
        ("分簇 AP50", "M3FD_cluster|FCOS|People_AP50"),
        ("分簇 IoU", "MSRS_cluster|LRASPP|person_IoU"),
        ("昼间 IoU", "day|LRASPP|person_IoU"),
        ("夜间 IoU", "night|LRASPP|person_IoU"),
    ]

    def compare_metrics(items):
        table(
            lines,
            ["指标", *[label(configs[a]) for a in focus]],
            [
                [title, *[fmt(paired.get(("F2", a + " - " + D2, k))) for a in focus]]
                for title, k in items
            ],
        )

    if focus:
        compare_metrics(metrics)
        compare_metrics(
            [
                (det + " " + cl + " AP50", f"M3FD|{det}|{cl}_AP50")
                for det in ("FCOS", "FRCNN")
                for cl in ("People", "Car", "Bus", "Motorcycle", "Truck")
            ]
        )
        lines += [
            "## 四库画质与伪影",
            "",
            "表中为相对 D2 的原始差值。色偏和双边缘比例以更低为佳。四库 15 项逐种子数值见 by_seed.csv，Qy 使用修正版。",
        ]
        compare_metrics(
            [
                (d + " " + k, f"{d}|image|{k}")
                for d in ("M3FD", "MSRS", "RoadScene", "TNO")
                for k in ("VIF", "MUSIQ", "Qabf", "Qy")
            ]
            + [
                (d + " " + k, f"{d}|artifacts|{k}")
                for d in ("M3FD", "MSRS")
                for k in ("chroma_MAE", "double_edge")
            ]
        )
    lines += [
        "## 梯度与候选取舍",
        "",
        "按三个种子、六个检查点等权平均。余弦为强度项与 VIS 项的参数梯度夹角余弦。原始 VIS 变化为独立副本联合 Adam 更新后减更新前。",
    ]
    gtable = []
    for a in dict.fromkeys(
        [D2, C3, X, arm(2, 0.5, "mean"), arm(2, 0.5, "shift"), *focus]
    ):
        if a not in configs:
            continue
        g = [
            r
            for r in grads
            if r["id"].startswith("R7-F2-" + a + "-") and r["term"] == "intensity"
        ]
        vis = [
            r
            for r in grads
            if r["id"].startswith("R7-F2-" + a + "-")
            and r["term"] == "vis"
            and "raw_after" in r
        ]

        def avg(nums):
            nums = [v for v in nums if v is not None]
            return f"{np.mean(nums):.6f}" if nums else "—"

        gtable.append(
            [
                label(configs[a]),
                *[
                    avg(r.get(k) for r in g)
                    for k in (
                        "effective_alpha",
                        "violated",
                        "active",
                        "parameters_cos_vis",
                    )
                ],
                avg(r["raw_after"] - r["raw_before"] for r in vis),
            ]
        )
    table(
        lines, ["方案", "平均 α", "违反比例", "激活比例", "余弦", "一步 ΔVIS"], gtable
    )
    lines += [
        "未记录的历史诊断及零梯度的余弦留空。目标违反量由源图决定。相同输出下，增大正 λ 仅缩放 VIS 梯度。不同训练步的变化还受模型状态影响。",
        "",
        "![行人指标取舍](figures/tradeoffs.png)",
    ]
    if selected:
        lines.append(
            "锁定复核方案"
            if "locked" in selection
            else "当前的探索性候选，后续阶段仍可变动"
        )
        table(lines, ["方案", *CH], rows4("F2", selected))
        contrasts(
            "F2",
            [
                (label(configs[a]) + " − " + ALIASES[b], a + " - " + b)
                for a in selected
                for b in (D2, C3)
            ],
        )
    else:
        lines.append("本阶段未选出新的复核方案。")
    lines += [
        "",
        "行人路线相对 D2，综合路线相对 C3，兼顾路线分别约束两组指标。匹配简单对照追平的预算容差为行人各 0.3、五类各 0.2 个百分点。区间用于另行判断不确定性。",
    ]
    if any(a in full("F4") for a in selected):
        lines += [
            "",
            "## F4 迁移复核",
            "",
            "仅与 F4 自身对照比较，迁移不单独证明位置机制。",
        ]
        table(lines, ["F4 方案", *CH], rows4("F4", [B1, D2, C3, *selected]))
        contrasts(
            "F4",
            [
                (label(full("F4")[a]) + " − " + ALIASES[b], a + " - " + b)
                for a in selected
                if a in full("F4")
                for b in (B1, D2, C3)
            ]
            + [("四角交互", "interaction")],
        )
    if visual:
        lines += [
            "",
            "## 固定样例与双向变化",
            "",
            "青色标注为种子 0 的预测。固定样例沿用 R3 清单。日间样本 00307D 没有行人真值，展示中心区域检查误检。另按 X 相对 D2 的逐图行人召回差值或 IoU 差值取最低与最高样本。展示样例不用于推断总体效果。",
            "",
            "![PR 曲线](figures/pr.png)",
            "",
            "![检测](examples/M3FD.png)",
            "",
            "![分割](examples/MSRS.png)",
        ]
    lines += [
        "",
        "## 已测配置",
        "",
        "逐种子与昼夜结果、成本、分组敏感性及每项梯度见附件。",
    ]
    table(
        lines,
        ["F2 配置", *CH],
        rows4(
            "F2",
            sorted(
                v,
                key=lambda a: (
                    configs[a].lambda_vis,
                    configs[a].intensity,
                    configs[a].beta,
                    configs[a].map,
                ),
            ),
        ),
    )
    lines += [
        "## 统计与复现",
        "",
        "统一使用 3,690 对 M3FD 训练图、同种子 10,000 步父权重、双卡批量 16、128×128、BF16 前向与 FP32 损失、Adam 学习率 2e−5。只更新融合器，评测 2,000 步 G。检测评测 300 对，五类排除 Lamp。分割评测 361 对。",
        "",
        "每次按同一批图像权重重建 AP 和总交并比。在同种子内求差或交互，三种子平均后取 5,000 次配对重采样的 2.5% 和 97.5% 分位。区间以这三个训练种子为条件。另按数字帧号每 20 帧分簇。测试集已多轮使用，网格筛选属探索性，逐点区间没有校正多重比较。未发现独立留出清单。",
        "",
        "[实际命令](commands.log) · [协议](protocol.json) · [恢复检查](recovery.json) · [任务](jobs.csv) · [成本](costs.csv) · [失败记录](failures.json)",
        "",
    ]
    save(rep / "README.md", "\n".join(lines))
