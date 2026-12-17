"""Evidence-driven decisions for the unattended Chinese report."""

import numpy as np
from r6_common import rows, read
from r7_select import arm, KEYS, X, B1, D2, C3, PREC, caught, routes


def interpret(rep, data, points, paired, selection, label, table):
    from r7_report import LAM, BETA

    names = ["FCOS 行人 AP50", "MSRS 行人 IoU", "FCOS 五类", "Faster 五类"]

    def group(arch):
        return {
            a: np.array(
                [[100 * points[g[s]][k] for k in (*KEYS, PREC)] for s in range(3)]
            )
            for a, g in data[arch].items()
            if len(g) == 3
            and all(k in points[x] for x in g.values() for k in (*KEYS, PREC))
        }

    v = group("F2")
    if not {B1, D2, C3, X} <= v.keys():
        return ["首要四角对照尚未凑齐三种子，暂缓判断。", ""]

    def name(a):
        return label(data["F2"][a][0])

    def values(d):
        return "、".join(f"{q:+.3f}" for q in d.mean(0)[:4])

    delta = v[X] - v[D2]
    vs_c = v[X] - v[C3]
    interaction = delta - (v[C3] - v[B1])
    decision = routes(delta, vs_c)
    lines = ["## 核心判断", ""]
    text = "达到兼顾门槛" if decision["balanced"] else "未达到兼顾门槛"
    lines.append(
        f"**X {text}。** 两项行人指标相对 D2 分别为 {delta[:, 0].mean():+.3f}、{delta[:, 1].mean():+.3f} 个百分点，两套五类 mAP 相对 C3 分别为 {vs_c[:, 2].mean():+.3f}、{vs_c[:, 3].mean():+.3f} 个百分点。"
    )
    lines.append("")
    lines.append(
        "下表按同一训练种子的四个终点计算交互，单位为百分点。正向种子数仅计严格大于零。"
    )
    table(
        lines,
        ["指标", "交互 s0", "交互 s1", "交互 s2", "X 胜 D2", "X 胜 C3"],
        [
            [
                m,
                *[f"{z:+.3f}" for z in interaction[:, j]],
                f"{sum(delta[:, j] > 0)}/3",
                f"{sum(vs_c[:, j] > 0)}/3",
            ]
            for j, m in enumerate(names)
        ],
    )
    lines.append("### 位置与减权总量")
    for l in (0, 1, 2, 4):
        a = arm(l, 0.5)
        if not all(arm(l, 0.5, m) in v for m in ("local", "mean", "shift")):
            continue
        controls = [m for m in ("mean", "shift") if caught(v[arm(l, 0.5, m)], v[a])]
        supported = [
            n
            for k, n in zip(KEYS, names)
            if all(
                paired["F2", a + " - " + arm(l, 0.5, m), k]["lo"] > 0
                for m in ("mean", "shift")
            )
        ]
        result = (
            "、".join(controls) + " 达到追平容差"
            if controls
            else "两个对照均未达到四项追平容差"
        )
        intervals = (
            "、".join(supported) + " 的两组配对区间下界均为正"
            if supported
            else "没有指标同时对两个位置对照呈现全正区间"
        )
        lines.append(f"- λ={l} 时，{result}。{intervals}。")
    if arm(0, 0.5) in v:
        lines.append(
            f"- 关闭 VIS 后，局部降权相对 B0 的四项变化依次为 {values(v[arm(0, 0.5)] - v[arm(0)])} 个百分点。可据此区分独立降权收益和位置交互。"
        )
    lines.extend(
        ["", "预算容差用于选择后续实验。区间跨零时，位置效应的方向仍有不确定性。", ""]
    )
    if all(arm(l) in v for l in LAM):
        lines += ["### 纯 VIS 曲线与收益代价", ""]
        peaks = [max(LAM, key=lambda l: v[arm(l)][:, j].mean()) for j in range(4)]
        lines.append(
            "按行人 AP50、行人 IoU、FCOS 五类、Faster 五类的顺序，纯 VIS 扫描的最优 λ 依次为 "
            + "、".join(map(str, peaks))
            + "。"
        )
        table(
            lines,
            [
                "λ",
                "ΔAP50",
                "ΔIoU",
                "Δ分割精确率",
                "Δ分割召回",
                "ΔFCOS 五类",
                "ΔFaster 五类",
            ],
            [
                [
                    l,
                    *[
                        f"{paired['F2', arm(l) + ' - ' + D2, k]['delta']:+.3f}"
                        for k in (
                            KEYS[0],
                            KEYS[1],
                            PREC,
                            "MSRS|LRASPP|person_recall",
                            KEYS[2],
                            KEYS[3],
                        )
                    ],
                ]
                for l in (3, 4, 6, 8)
            ],
        )
    curves = [l for l in LAM if all(arm(l, b) in v for b in BETA)]
    if curves:
        lines.append(
            "完整 β 曲线中各指标的最优 β 如下。边界点只代表实测区间，不能据此推断更大的系数。"
        )
        table(
            lines,
            ["λ", *names],
            [
                [
                    l,
                    *[
                        max(BETA, key=lambda b: v[arm(l, b)][:, j].mean())
                        for j in range(4)
                    ],
                ]
                for l in curves
            ],
        )
    if all(arm(l, i=10) in v for l in range(1, 5)):
        tests = [
            paired["F2", arm(l, i=10) + " - " + arm(2 * l), k]
            for l in range(1, 5)
            for k in KEYS
        ]
        n = sum(t["lo"] > 0 or t["hi"] < 0 for t in tests)
        lines.append(
            f"固定 λ/α 的四组比较共 16 个指标差值，其中 {n} 个逐点区间不含零。最大绝对点差为 {max(abs(t['delta']) for t in tests):.3f} 个百分点。"
            + (
                "仅凭比值预测各指标有局限。"
                if n
                else "现有精度下不能区分比值相同的配置。"
            )
        )
    locked = selection.get("locked")
    picks = selection.get("provisional", []) if locked is None else locked
    lines += ["", "### 候选与迁移建议", ""]
    if not picks:
        lines.append("当前没有新的合格候选。保留 D2 作为行人参照，C3 作为综合参照。")
    else:
        lines.append(
            "表内前两项相对同架构 D2，后两项相对同架构 C3，单位为百分点。行人路线还检查相对 D2 的分割精确率及两套五类 mAP，降幅超过 0.5 时标记代价。"
        )

        def describe(t, a):
            dp = t[a] - t[D2]
            dc = t[a] - t[C3]
            flags = routes(dp, dc)
            tags = [
                n
                for k, n in [
                    ("person", "行人"),
                    ("general", "综合"),
                    ("balanced", "兼顾"),
                ]
                if flags[k]
            ]
            return [
                *[f"{z:+.3f}" for z in [*dp.mean(0)[:2], *dc.mean(0)[2:4]]],
                "、".join(tags) or "未达标",
                "有" if flags["person_cost"] else "无",
            ]

        results = []
        f4 = group("F4")
        for a in picks:
            if a not in v:
                continue
            results.append(["F2", name(a), *describe(v, a)])
            if {a, B1, D2, C3} <= f4.keys():
                results.append(["F4", name(a), *describe(f4, a)])
        table(
            lines,
            [
                "架构",
                "配置",
                "ΔAP50",
                "ΔIoU",
                "ΔFCOS 五类",
                "ΔFaster 五类",
                "达标路线",
                "行人代价",
            ],
            results,
        )
        if locked is None:
            lines.append("以上为本阶段暂选结果，待扩展和匹配对照完成后锁定。")
        else:
            for before, after in selection["decisions"].items():
                if before != after and after in v:
                    lines.append(
                        f"{name(after)} 追平局部配置 {name(before)} 并通过对应路线筛选，优先采用该对照复核。"
                    )
            for a in picks:
                if {a, B1, D2, C3} <= f4.keys() and a in v:
                    d2 = describe(v, a)[4].split("、")
                    d4 = describe(f4, a)[4].split("、")
                    overlap = [t for t in d2 if t in d4 and t != "未达标"]
                    lines.append(
                        name(a)
                        + " 在 F4 上"
                        + (
                            "仍达到"
                            + "、".join(overlap)
                            + "路线的投入门槛，可优先作该用途的后续独立验证。"
                            if overlap
                            else "未重现同一达标路线，建议将该结论限于 F2。"
                        )
                    )
    lines += ["", "### 成本与覆盖", ""]
    costs = [r for r in rows(rep / "costs.csv") if r.get("train_s")]
    if costs:
        for arch in ("F2", "F4"):
            c = [r for r in costs if r["id"].startswith("R7-" + arch)]
            if c:

                def median(k):
                    return np.median([float(r[k]) for r in c])

                lines.append(
                    f"- {arch} 共 {len(c)} 次新训练。2,000 步耗时中位数 {median('train_s'):.1f} 秒，单进程峰值分配中位数 {median('train_mib'):.0f} MiB，推理时延中位数 {median('median_ms'):.2f} ms。"
                )
    missing = read(rep / "failures.json")
    if missing:
        lines.append(
            f"记录到 {len(missing)} 个缺失或失败项，请结合 failures.json 判断适用范围。"
        )
    lines.append("")
    return lines
