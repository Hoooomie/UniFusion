"""Build interim or final R3 evidence tables from verified tasks only."""

import collections
import datetime
from pathlib import Path

import numpy as np
from r3_audit import independent, iou
from r3_common import ROOT, check, read, rows, save, sha, utc
from r3_design import BASES, EXTRA


def name(s, m, l, t="native"):
    return f"s{s}__{m}__{l}__{t}"


def contrasts(names):
    result = collections.defaultdict(dict)
    for s in range(3):
        for arch in ("A11", "Aref", "A00"):
            for a, b in [("VIS", "Lconf"), ("VIS", "L0"), ("VIS", "IR"), ("IR", "Lconf")]:
                result[f"{arch} {a}-{b}"][s] = [name(s, arch, a), name(s, arch, b)]
        for a, b in [("A11", "Aref"), ("A11", "A00"), ("A00", "Aref")]:
            for l in ("VIS", "IR", "L0", "Lconf"):
                result[f"{a}-{b} {l}"][s] = [name(s, a, l), name(s, b, l)]
        result["Interaction"][s] = [
            name(s, "A11", "VIS"),
            name(s, "A11", "Lconf"),
            name(s, "Aref", "VIS"),
            name(s, "Aref", "Lconf"),
        ]

    def pair(a, b):
        result[a + " minus " + b][int(a[1]) if a.startswith(("s0__", "s1__", "s2__")) else 0] = [a, b]

    for a, b in [("A11", "A1R"), ("A11", "A01"), ("A11", "A10"), ("A10", "A00"), ("A01", "A00")]:
        pair(name(0, a, "VIS"), name(0, b, "VIS"))
    pair(name(0, "A11", "VIS", "imagenet"), name(0, "A11", "VIS"))
    for mag in ("min", "mean", "max"):
        pair("V-" + mag, "I-" + mag)
        for d in ("V", "I"):
            pair(d + "-" + mag, "F0")
    for d in ("V", "I"):
        pair(d + "-max", d + "-min")
    result["direction by amplitude"][0] = ["V-max", "I-max", "V-min", "I-min"]
    for k in EXTRA:
        if k in ("VecMax", "AxisMax"):
            for l in ("VIS", "IR", "L0", "Lconf"):
                pair(k, name(0, "Aref", l))
        else:
            pair(k, name(0, "A11", "VIS"))
    pair("switch", name(0, "A11", "IR"))
    pair("matched", "scrambled")
    pair("opposed", "shared")
    pair("VecMax", "AxisMax")
    for k in ("opposed", "shared"):
        pair(k, k + "__h0")
    for m in ("A01", "A11"):
        k = name(0, m, "VIS")
        for c in ("gate_mean", "identity", "gate_shuffle"):
            pair(k, k + "__" + c)
        pair(k + "__gate_mean", k + "__identity")
    for a in ("Auto", "VIS"):
        k = "A11-Sign-" + a + "-Ldir__"
        for c in ("normal", "fixed_vis", "fixed_ir"):
            pair(k + c, k + "off")
    pair("A11-Sign-Auto-Ldir__off", "A11-Sign-VIS-Ldir__off")
    for k in sorted(names - {"regression", *BASES}):
        for b in ("VIS", "IR"):
            pair(k, b)
    return result


def samples(arr):
    valid = arr[1:][np.isfinite(arr[1:])]
    q = np.percentile(valid, [2.5, 97.5, 1.25, 98.75]) if len(valid) else [np.nan] * 4
    return dict(
        estimate=arr[0],
        ci_low=q[0],
        ci_high=q[1],
        adjusted_low=q[2],
        adjusted_high=q[3],
        n_boot=5000,
        valid_draws=len(valid),
    )


def paired(paths, counts):
    cache = {}
    for key, p in paths.items():
        with np.load(p / "bootstrap.npz") as z:
            cache[key] = {
                k: z[k]
                for k in z.files
                if k.split("|")[1]
                in (
                    "person_AP50",
                    "fcos_person_AP50",
                    "person_IoU",
                    "car_IoU",
                    "person_recall",
                    "opp_D",
                    "same_D",
                    "Qabf",
                    "VIF",
                    "edge_mae",
                    "edge_png_match",
                    "edge_png_magnitude",
                    "false_texture",
                    "saturated",
                    "outside_gamut",
                    "mAP50",
                    "mAP50_95",
                    "recall_both_opp_0.3",
                    "recall_small_0.3",
                    "fcos_recall_both_opp_0.3",
                )
            }
    result = []
    for title, pairs in contrasts(set(paths)).items():
        accum = collections.defaultdict(dict)
        for s, keys in pairs.items():
            if any(k not in cache for k in keys):
                continue
            for k in sorted(set.intersection(*(set(cache[x]) for x in keys))):
                subset, metric = k.split("|")
                v = cache[keys[0]][k] - cache[keys[1]][k]
                if len(keys) == 4:
                    v = v - (cache[keys[2]][k] - cache[keys[3]][k])
                unit = (
                    "pp"
                    if any(x in metric for x in ("AP", "IoU", "recall"))
                    else "gray"
                    if metric.endswith("_D")
                    else "raw"
                )
                if unit == "pp":
                    v = v * 100
                accum[k][s] = v
                ds = "M3FD" if subset.startswith("M3FD") else "MSRS"
                det = (
                    "FCOS"
                    if metric.startswith("fcos")
                    else ("FRCNN" if ds == "M3FD" else "LRASPP")
                    if unit == "pp"
                    else "image"
                )
                info = counts[subset]
                record = dict(
                    comparison=title, dataset=ds, subset=subset, probe=det, metric=metric, unit=unit, **info
                )
                result.append(
                    dict(
                        **record,
                        left=keys[0] if len(keys) == 2 else " - ".join(keys[:2]),
                        right=keys[1] if len(keys) == 2 else " - ".join(keys[2:]),
                        seed=s,
                        **samples(v),
                    )
                )
        if len(pairs) > 1:
            records = {x["subset"] + "|" + x["metric"]: x for x in result if x["comparison"] == title}
            for k, r in accum.items():
                for group, ss in [("mean", list(r)), ("new", [s for s in r if s])]:
                    if not ss:
                        continue
                    vals = np.stack([r[s] for s in ss])
                    a = vals[:, 0]
                    entry = records[k].copy()
                    entry.update(
                        left=" / ".join(
                            " - ".join(pairs[s][:2]) if len(pairs[s]) == 4 else pairs[s][0] for s in ss
                        ),
                        right=" / ".join(
                            " - ".join(pairs[s][2:]) if len(pairs[s]) == 4 else pairs[s][1] for s in ss
                        ),
                        seed=group,
                        seed_ids=",".join(map(str, ss)),
                        n_pairs=len(ss),
                        std=np.std(a, ddof=1) if len(a) > 1 else "",
                        minimum=a.min(),
                        maximum=a.max(),
                        **samples(vals.mean(0)),
                    )
                    result.append(entry)
    return result


def evidence(run, rep):
    data = []
    spatial = []
    text = [
        "## 冻结表征探测",
        "",
        "MSRS 开发集按编号每 20 帧分组，拟合与检查场景分开。使用最后一层，单位为宏平均 F1。列名为训练域 → 测试域。",
        "",
        "| 输入 | IR → IR | VIS → IR | VIS → VIS | IR → VIS | IR 迁移差及 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("native", "random", "imagenet", "matched", "scrambled"):
        root = run / "probes" / mode
        if (root / "semantic/semantic.done.json").exists():
            items = rows(root / "semantic/summary.csv")
            data += items
            lookup = {
                (r["source"], r["target"]): r
                for r in items
                if r["subset"] == "MSRS361" and r["layer"] == "12" and r["metric"] == "macro_F1"
            }
            vals = [
                float(lookup[k]["estimate"])
                for k in [("IR", "IR"), ("VIS", "IR"), ("VIS", "VIS"), ("IR", "VIS")]
            ]
            d = lookup["IR minus VIS", "IR"]
            text.append(
                "| "
                + mode
                + " | "
                + " | ".join(f"{v:.4f}" for v in vals)
                + f" | {float(d['estimate']):.4f} [{float(d['low']):.4f}, {float(d['high']):.4f}] |"
            )
        if (root / "spatial/spatial.done.json").exists():
            spatial += rows(root / "spatial/summary.csv")
    if data:
        save(rep / "representation.csv", data)
        mask = (
            rows(run / "probes/native/semantic/coverage.csv")
            if (run / "probes/native/semantic/coverage.csv").exists()
            else []
        )
        ids = {r["id"] for r in rows(run / "inputs/msrs.csv")}
        if mask:
            frac = sum(int(r["person_dropped"]) for r in mask if r["id"] in ids) / sum(
                int(r["person_blocks"]) for r in mask if r["id"] in ids
            )
            text.extend(
                [
                    "",
                    f"含行人像素的测试块中有 {frac:.1%} 未达到行人块标准，小目标读出受此限制。完整分层、159 图敏感性和区间见 [representation.csv](representation.csv)。开发图只拟合探测头，未参与融合训练。",
                ]
            )
    if spatial:
        save(rep / "spatial.csv", spatial)
        text.extend(
            [
                "",
                "### 空间检索",
                "",
                "| 输入 | 数据 | IR→VIS Top-1 | ±1 格 | 错图 Top-1 | 右移后命中 | 原坐标命中 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, ds in sorted(set((r["mode"], r["dataset"]) for r in spatial)):
            f = {
                r["comparison"]: r
                for r in spatial
                if r["mode"] == mode and r["dataset"] == ds and r["region"] == "all" and r["layer"] == "12"
            }
            text.append(
                f"| {mode} | {ds} | "
                + " | ".join(
                    f"{float(f[k][m]):.2%}"
                    for k, m in [
                        ("IR_VIS", "top1"),
                        ("IR_VIS", "near"),
                        ("mismatch_IR_VIS", "top1"),
                        ("shift_forward", "top1"),
                        ("shift_forward", "original_top1"),
                    ]
                )
                + " |"
            )
        text.extend(
            [
                "",
                "错图控制按尺寸与编号分组，缺少异组候选的图只从该控制中排除。M3FD 的区域由框近似。检索成功只说明存在可匹配的位置线索。",
            ]
        )
    if data:
        points = {
            (r["mode"], r["source"], r["target"]): float(r["estimate"])
            for r in data
            if r["subset"] == "MSRS361" and r["layer"] == "12" and r["metric"] == "macro_F1"
        }
        if all((m, "IR minus VIS", "IR") in points for m in ("native", "imagenet")):
            native = points["native", "IR minus VIS", "IR"]
            imagenet = points["imagenet", "IR minus VIS", "IR"]
            text.extend(
                [
                    "",
                    f"在相同 IR 目标域，域内读出与 VIS 迁移读出的宏平均 F1 差距为 {native:.4f}（原生）和 {imagenet:.4f}（ImageNet）。该结果描述输入预处理与迁移的关系。是否保留 DINO 或增加适配器需结合 N0、S0 和 P2 的下游增量。",
                ]
            )
    return text


def conclusions(pairs, cost):
    data = {
        (r["comparison"], r["seed"], r["metric"]): r for r in pairs if r["subset"] in ("M3FD300", "MSRS361")
    }

    def get(title, s, m):
        return data[title, s, m]["estimate"]

    main = "A11 VIS-Lconf"
    ms = ["person_AP50", "person_IoU"]
    if not all((main, s, m) in data for m in ms for s in range(3)):
        return ["核心三种子配对尚未齐全，暂不判断方向训练收益和架构取舍。"]
    lines = [
        "| 配对 | 种子 | AP50 增量 pp | 行人 IoU 增量 pp | FCOS AP50 增量 pp |",
        "|---|---|---:|---:|---:|",
    ]

    def point(title, s, m):
        if (title, s, m) not in data:
            return "待测"
        r = data[title, s, m]
        return f"{r['estimate']:+.2f} [{r['adjusted_low']:+.2f}, {r['adjusted_high']:+.2f}]"

    for t in [
        main,
        "A11 VIS-L0",
        "A11 VIS-IR",
        "A11 IR-Lconf",
        "Aref VIS-Lconf",
        "A11-Aref VIS",
        "Interaction",
    ]:
        for s in [0, 1, 2, "mean", "new"] if t == main else ["mean"]:
            lines.append(
                "| "
                + t
                + " | "
                + str(s)
                + " | "
                + " | ".join(point(t, s, m) for m in ms + ["fcos_person_AP50"])
                + " |"
            )
    lines.extend(
        [
            "",
            "表中为百分点和 97.5% 双侧图像区间。只有 A11 VIS−Lconf 的两个主终点用于预设校正判断。其余比较为探索。",
        ]
    )
    if not all((t, s, m) in data for t in ["A11 VIS-L0", "A11-Aref VIS"] for s in range(3) for m in ms):
        return lines
    keep = all(get(main, "mean", m) > 0 and get("A11 VIS-L0", "mean", m) >= -0.5 for m in ms) and any(
        get(main, "mean", m) >= 1 and min(get(main, s, m) for s in (1, 2)) > 0 for m in ms
    )
    close = all(abs(get("A11-Aref VIS", "mean", m)) <= 0.5 for m in ms)
    lines += [
        "",
        ("VIS 监督达到继续验证的工程阈值。" if keep else "VIS 监督未达到预设工程阈值。"),
        (
            "两架构主指标点估计接近，请结合耗时和区间判断 Aref 的适用性。"
            if close
            else "两架构至少一个终点超出 ±0.5 pp 范围，需结合 A00、A10、A01 和 A1R 拆分来源。"
        ),
    ]
    speed = {r["name"]: float(r["median_ms"]) for r in cost if "median_ms" in r}
    if all(name(s, a, "VIS") in speed for s in range(3) for a in ("A11", "Aref")):
        avg = {a: np.mean([speed[name(s, a, "VIS")] for s in range(3)]) for a in ("A11", "Aref")}
        lines.append(f"A11 和 Aref 的种子平均前向中位耗时分别为 {avg['A11']:.1f} 和 {avg['Aref']:.1f} ms。")
        if close and avg["Aref"] < avg["A11"]:
            lines.append(
                "两项精度点差均在 0.5 pp 以内，Aref 更快，优先作为下一轮简单基线。区间若超出等效范围，精度差异仍未定。"
            )
    return lines


def detail(pairs):
    table = {(r["comparison"], r["subset"], r["metric"], r["seed"]): r for r in pairs}
    compact = []
    for title, seed in [("A11 VIS-Lconf", "mean"), ("A11 VIS-IR", "mean"), ("A11-Aref VIS", "mean")]:
        if (title, "M3FD300", "person_AP50", seed) not in table:
            continue
        line = [title]
        for ds, m in [
            ("M3FD267", "person_AP50"),
            ("MSRS159", "person_IoU"),
            ("day", "person_IoU"),
            ("night", "person_IoU"),
            ("M3FD300", "opp_D"),
        ]:
            entry = table.get((title, ds, m, seed))
            line.append(f"{entry['estimate']:+.2f}" if entry else "待测")
        compact.append("| " + " | ".join(line) + " |")
    text = []
    if compact:
        text += [
            "",
            "### 敏感性与反差",
            "",
            "| 配对均值 | AP50 267 图 pp | IoU 159 图 pp | 白天 IoU pp | 夜间 IoU pp | M3FD 反向 D 灰度级 |",
            "|---|---:|---:|---:|---:|---:|",
            *compact,
        ]
    rows_out = []
    candidates = [
        "V-mean minus I-mean",
        "V-max minus V-min",
        "I-max minus I-min",
        "direction by amplitude",
        name(0, "A11", "VIS") + " minus " + name(0, "A1R", "VIS"),
        name(0, "A11", "VIS") + " minus " + name(0, "A10", "VIS"),
        name(0, "A11", "VIS", "imagenet") + " minus " + name(0, "A11", "VIS"),
        "matched minus scrambled",
        "matched minus " + name(0, "A11", "VIS"),
        "opposed minus shared",
        "switch minus " + name(0, "A11", "VIS"),
        "VecMax minus AxisMax",
    ]
    for title in candidates:
        line = [title]
        if (title, "M3FD300", "person_AP50", 0) not in table:
            continue
        for ds, m in [
            ("M3FD300", "person_AP50"),
            ("M3FD300", "fcos_person_AP50"),
            ("MSRS361", "person_IoU"),
            ("M3FD300", "opp_D"),
        ]:
            v = table.get((title, ds, m, 0))
            line.append(f"{v['estimate']:+.3f}" if v else "待测")
        rows_out.append("| " + " | ".join(line) + " |")
    if rows_out:
        text += [
            "",
            "### 单种子解释性比较",
            "",
            "| 配对 | AP50 pp | FCOS pp | 行人 IoU pp | D 灰度级 |",
            "|---|---:|---:|---:|---:|",
            *rows_out,
            "",
            "仅当 matched 同时优于错配和原生映射，并有表征与下游双重改善时，再投入多种子对齐实验。",
        ]
    return text


def cpu_checks(run, rep):
    archive = run / "smoke/cpu-controls"
    results = []
    for name in BASES:
        for ds in ("m3fd", "msrs"):
            p = archive / name / ds
            if not (p / "audit.json").exists():
                continue
            record = read(p / "audit.json")
            check(
                record["summary"] == sha(p / "summary.csv") and record["images"] == sha(p / "images.csv"),
                "CPU baseline " + name + " " + ds,
            )
            results += rows(p / "summary.csv")
    if not results:
        return []
    save(rep / "cpu-controls.csv", results)
    lines = [
        "## CPU 输入基线复核",
        "",
        "两个检测器分别在 M3FD 300 图上评测，分割器在 MSRS 361 图上评测。AP50 和 IoU 用百分数，反向 D 用灰度级。该表单独核查输入基线，正式配对使用同一套 GPU 评测器。",
        "",
        "| 输入 | Faster R-CNN 行人 AP50 | FCOS 行人 AP50 | 行人 IoU | M3FD D | MSRS D |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    values = {(r["input"], r["subset"], r["metric"]): float(r["estimate"]) for r in results}
    for name in BASES:
        row = [name]
        for group, metric in [
            ("M3FD300", "FasterRCNN_AP50"),
            ("M3FD300", "FCOS_AP50"),
            ("MSRS361", "person_IoU"),
            ("M3FD300", "opp_D"),
            ("MSRS361", "opp_D"),
        ]:
            value = values.get((name, group, metric))
            row.append("待测" if value is None else f"{value * (1 if metric == 'opp_D' else 100):.2f}")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "分组点估计和重采样区间见 [CPU 输入基线](cpu-controls.csv)。", ""]
    if (rep / "cpu-controls-paired.csv").is_file():
        paired_rows = rows(rep / "cpu-controls-paired.csv")
        differences = []
        for right in ("VIS", "IR"):
            delta = {
                (x["subset"], x["metric"]): float(x["estimate"])
                for x in paired_rows
                if x["right"] == right and x["left"] == "mean"
            }
            points = [delta["M3FD300", m] for m in ("FasterRCNN_AP50", "FCOS_AP50")]
            points.append(delta["MSRS361", "person_IoU"])
            differences.append(f"相对 {right} 分别为 " + "、".join(f"{x:+.2f}" for x in points) + " 个百分点")
        lines += [
            "按表中两种检测器和分割器的顺序，简单均值的增量"
            + "，".join(differences)
            + "。详见[基线配对区间](cpu-controls-paired.csv)。",
            "",
        ]
    return lines


def report(run, rep):
    from gate_stats import bootstrap
    from r3_stats import subsets

    jobs = read(run / "jobs.json")
    groups = subsets(run)
    draw_index = rep / "bootstrap/draws.json"
    if not draw_index.exists():
        import hashlib

        output = {}
        for label, ids in groups.items():
            w = bootstrap(ids)
            check(
                w.shape == (5001, len(ids)) and np.all(w[0] == 1) and np.all(w.sum(axis=1) == len(ids)),
                "bootstrap rows",
            )
            output[label] = dict(
                ids=ids,
                draws=5000,
                seed=0,
                point_row=0,
                dtype="float32-le",
                sha256=hashlib.sha256(w.astype("<f4").tobytes()).hexdigest(),
            )
        save(draw_index, output)
    check({k: v["ids"] for k, v in read(draw_index).items()} == groups, "resampling ID order")
    completed = [j for j in jobs.values() if j["stage"] == "stats" and j["status"] == "done"]
    paths = {j["name"]: Path(j["path"]) for j in completed}
    manifest = read(run / "manifest.json")
    elapsed = (
        datetime.datetime.fromisoformat(manifest.get("queue_ended", utc()))
        - datetime.datetime.fromisoformat(manifest["start"])
    ).total_seconds() / 3600
    timing = rows(run / "timing.csv") if (run / "timing.csv").exists() else []
    allrows = []
    sub = []
    cost = []
    fail = rows(run / "smoke/incidents.csv") if (run / "smoke/incidents.csv").exists() else []
    counts = {}
    for j in jobs.values():
        if j["status"] in ("failed", "blocked") or j.get("retry"):
            fail.append(
                dict(job=j["id"], status=j["status"], reason=j.get("reason"), retries=j.get("retry", 0))
            )
    for j in completed:
        p = paths[j["name"]]
        allrows += rows(p / "summary.csv")
        sub.extend(dict(name=j["name"], **r) for r in rows(p / "counts.csv"))
        train_time = sum(float(r["gpu_hours"]) for r in timing if r["id"] == j["name"] + ".train")
        cost.append(
            dict(
                name=j["name"],
                train_gpu_hours=train_time,
                msrs_seconds=read(p / "msrs/msrs.done.json")["seconds"],
                **read(p / "m3fd/m3fd.done.json"),
            )
        )
    if allrows:
        save(rep / "cells.csv", [r for r in allrows if r["block"] in ("C0", "C12", "G0", "G12", "N0", "S0")])
        save(rep / "endpoints.csv", allrows)
        save(rep / "subsets.csv", sub)
        save(rep / "costs.csv", cost)
        save(
            rep / "interventions.csv",
            [r for r in allrows if r["block"] in ("old", "gate", "gain", "intervention")],
        )
    if fail:
        save(rep / "failures.csv", fail)
    else:
        save(rep / "failures.csv", "job,status,reason,retries\n")
    if paths:
        boxes = read(run / "inputs/sources.json")["boxes"]
        for group, ids in groups.items():
            counts[group] = dict(
                n_images=len(ids),
                n_people=sum(sum(b[0] == "People" for b in boxes[i]) for i in ids)
                if group.startswith("M3FD")
                else "",
                n_regions=sum(
                    int(r["regions"])
                    for r in sub
                    if r["name"] == next(iter(paths))
                    and r["subset"] == group
                    and r["group"] in ("same", "opp", "zero")
                ),
            )
    pairs = paired(paths, counts)
    if pairs:
        save(rep / "paired.csv", pairs)
        save(rep / "by_seed.csv", [r for r in pairs if r["seed"] in ("mean", "new")])
    ncore = sum(j["block"] in ("C0", "C12") for j in completed)
    nmain = ncore + sum(j["block"] in ("G0", "S0", "G12", "N0") for j in completed)
    nplus = sum(j["block"].startswith("P") for j in completed)
    total = (
        sum(float(r["gpu_hours"]) for r in rows(run / "timing.csv")) if (run / "timing.csv").exists() else 0
    )
    stage_totals = collections.Counter(j["stage"] for j in jobs.values() if j["status"] == "done")
    pending_gpu = sum(j["gpus"] > 0 and j["status"] == "pending" for j in jobs.values())
    active = sum(j["status"] == "running" for j in jobs.values())
    stage_note = ""
    if pending_gpu and not active:
        stage_note = f"仍有 {pending_gpu} 项 GPU 作业待执行，队列等待空闲卡或前置任务。"
    text = [
        "# UniFusion 第三轮实验报告",
        "",
        f"更新于 {utc()}。运行编号 `{run.name}`。",
        "",
        "| 项目 | 本轮验收情况 |",
        "|---|---|",
        f"| 主表 | 核心 {ncore}/24，合计 {nmain}/40，复用旧微调 0 组 |",
        f"| 父模型及扩展 | 复用种子 0 的 E2，新增父模型 {stage_totals['parent']}/2，扩展微调 {nplus}/7 |",
        f"| 探测和干预 | 语义 {stage_totals['semantic']} 组，空间 {stage_totals['spatial']} 组，同底图 {sum(j['block'] == 'intervention' for j in completed)}/7 组 |",
        f"| 资源 | 墙钟 {elapsed:.2f} 小时（含等待），峰值 {manifest.get('peak_parallel', 0)} 张卡，已结束作业 {total:.2f} GPU·h |",
        "",
        f"报告生成时有 {active} 个队列任务运行中。{stage_note}",
        "",
        "训练、M3FD、MSRS、统计四阶段均验收后计入完成数。详见 [进度](status.md) 和 [复现方法](reproduce.md)。",
        "",
        "## 主要比较",
        "",
        *conclusions(pairs, cost),
        *detail(pairs),
        "",
        *cpu_checks(run, rep),
        *evidence(run, rep),
        "",
        "## 解释边界",
        "",
        "D 反映较弱源反差的缺口。两张单源图均可得到零缺口。方向监督的效用由行人 AP50、IoU 和独立对照判断，不能从 D 与任务指标的相关性推出应主动增大 D。",
        "两个检测器仍共享 COCO 和 RGB 输入偏好。267 和 159 图属于已见数据的敏感性分析。区间来自按图配对的 5,000 次重采样，训练随机性的范围另报。",
        "",
        "## 历史核查与复现",
        "",
        "历史结果见 [historical.csv](historical.csv)。旧 Sign-VIS 的正常路径即固定 VIS，两行对应同一预测。仓库的原始数据、模型、逐图结果和运行日志保留在本机。",
        f"\n运行目录为 `{run.relative_to(ROOT) if run.is_relative_to(ROOT) else run.name}`。",
    ]
    if all(name(0, "A11", l) in paths for l in ("VIS", "Lconf")):
        src = read(run / "inputs/sources.json")
        audit = {}
        for l in ("VIS", "Lconf"):
            p = paths[name(0, "A11", l)]
            audit[l] = [independent(p / "m3fd", src), iou(p / "msrs")]
        for ix, m in enumerate(("person_AP50", "person_IoU")):
            r = next(
                r
                for r in pairs
                if r["comparison"] == "A11 VIS-Lconf"
                and r["metric"] == m
                and r["seed"] == 0
                and r["subset"] in ("MSRS361", "M3FD300")
            )
            check(
                abs(r["estimate"] - 100 * (audit["VIS"][ix] - audit["Lconf"][ix])) < 1e-6,
                "independent comparison",
            )
        save(rep / "audit.json", audit)
    if (rep / "historical-paired.csv").exists():
        text += [
            "",
            "### 历史种子 0 的 A11 对照",
            "",
            "下表从原始预测按图重采样，差值均为 VIS 减 Lconf，单位为百分点。旧数据只用于核查，不能确定跨种子稳定性。",
            "",
            "| 子集 | 行人指标 | 增量 | 95% 配对区间 |",
            "|---|---|---:|---:|",
        ]
        for item in rows(rep / "historical-paired.csv"):
            if item["left"] == "A11-Base-VIS-Ldir" and item["unit"] == "pp":
                text.append(
                    f"| {item['subset']} | {item['metric']} | {float(item['estimate']):+.2f} | "
                    f"[{float(item['ci_low']):+.2f}, {float(item['ci_high']):+.2f}] |"
                )
        text += ["", "其他 Sign 控制和反差变化见 [历史配对表](historical-paired.csv)。"]
    if (rep / "historical-fcos-cpu.csv").exists():
        r = next(
            x
            for x in rows(rep / "historical-fcos-cpu.csv")
            if x["model"] == "VIS minus Lconf" and x["subset"] == "300"
        )
        text.extend(
            [
                "",
                f"旧 A11 的 CPU FCOS 复核，VIS 相对 Lconf 的行人 AP50 为 {float(r['estimate']):+.2f} pp，95% 配对区间 [{float(r['ci_low']):+.2f}, {float(r['ci_high']):+.2f}] pp。该项不计入本轮重训。",
            ]
        )
    if (rep / "cpu-verification.json").exists():
        verify = read(rep / "cpu-verification.json")
        text += [
            "",
            "### 代码与输入核验",
            "",
            f"已校验 {verify['baseline_images']:,} 张基线 PNG，按图重算 {verify['paired_rows']} 行差值。"
            f"冻结脚本重放的 {verify['replayed_tables']} 份语义探测表逐字节一致。"
            f"双进程 Gloo 梯度检查通过 {verify['gloo']['passed']} 项。",
            "",
            "| CPU FP32 训练 | 批次指纹对数 | 第 20 步学习率 | 断点与连续训练参数最大绝对差 |",
            "|---|---:|---:|---:|",
        ]
        for item in verify["training"]:
            text.append(
                f"| {item['model']} / {item['loss']} | {item['fingerprints']} | {item['lr']:.2g} | "
                f"{item['maximum_absolute_difference']:.6g} |"
            )
        text += [
            "",
            "以上只检验 CPU 路径。GPU 训练另设 NCCL 和 BF16 准入检查。"
            "详见 [CPU 核验记录](cpu-verification.json) 和 [失败与恢复](failures.csv)。",
        ]
    if (rep / "representation.csv").exists():
        from r3_figures import probes

        probes(rep)
        text += ["", "![各层线性探测与空间检索](figures/representation.png)"]
    if pairs:
        text += [
            "",
            "[配对差值](paired.csv) · [跨种子统计](by_seed.csv) · [分组样本量](subsets.csv) · [质量与耗时](costs.csv)",
            "",
            "![主比较](figures/effects.png)",
            "",
            "![任务分数与反差](figures/contrast.png)",
        ]
    text += [
        "",
        "## 资源与缺项",
        "",
        "P5 未发现同时具有可核验权重、输入规范、许可证及数据说明的热红外或多光谱候选，未下载替代骨干。程序日志和异常见 [failures.csv](failures.csv)。",
    ]
    probe = run / "smoke/eval-throughput/throughput.done.json"
    if probe.exists():
        result = read(probe)
        save(rep / "eval-throughput.json", result)
        text += [
            "",
            "### 单卡评测吞吐量",
            "",
            "用种子 0 的 A11 VIS 与 Lconf 各跑 M3FD 前 40 图。串行和双进程均在同一张卡上测试一次。"
            "单独测量各模型延迟后，再运行图像生成、PNG 读写、诊断和画质计算。下表不含下游检测和分割。",
            "",
            "| 模式 | 生成与画质耗时（秒） | 图/秒 | 含进程启动和独占计时（秒） |",
            "|---|---:|---:|---:|",
        ]
        for key, label in [("serial", "串行"), ("parallel", "同卡双进程")]:
            t = result[key]
            text.append(
                f"| {label} | {t['render_seconds']:.1f} | {t['images_per_second']:.2f} | {t['elapsed']:.1f} |"
            )
        text += [
            "",
            f"生成与画质阶段吞吐量为串行的 {result['speedup']:.2f} 倍，"
            f"PNG 逐字节一致 {result['png_equal']}/80，诊断与画质表"
            + ("一致。" if result["metrics_equal"] else "存在差异。")
            + ("队列可并行评测。" if result["enabled"] else "队列沿用单卡单评测。")
            + "训练仍独占双卡。详细计时见 [吞吐量核查](eval-throughput.json)。",
        ]
    if all(k in paths for k in ("F0", "I-min", "V-min", "I-max", "V-max", "I-mean", "V-mean")):
        text += ["", "![等幅换向与调幅](figures/interventions.png)"]
    if all(name(0, "A11", l) in paths for l in ("L0", "VIS", "IR", "Lconf")) and all(
        k in paths for k in ("IR", "VIS")
    ):
        text += [
            "",
            "## 图例",
            "",
            "首组按编号哈希固定。高低变化案例依照种子 0 的 A11 VIS−Lconf 逐图行人召回或 IoU 排序，不用于估计总体成功率。",
        ]
        for tag in (
            "day",
            "night",
            "opp",
            "same",
            "m3fd_highest",
            "m3fd_lowest",
            "msrs_highest",
            "msrs_lowest",
        ):
            text += ["", f"![{tag}](examples/{tag}.png)"]
    save(rep / "README.md", "\n".join(text) + "\n")
    if pairs:
        from r3_figures import figures

        figures(run, rep, paths, pairs, allrows)
    save(
        rep / "checksums.sha256",
        "".join(
            f"{sha(p)}  {p.relative_to(rep)}\n"
            for p in sorted(rep.rglob("*"))
            if p.is_file() and p.name not in ("checksums.sha256", "status.md")
        ),
    )
