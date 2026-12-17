"""Paired inference and stage reports for R6."""

from collections import defaultdict
from functools import lru_cache
import shutil
import numpy as np
from r6_common import (
    ROOT,
    HERE,
    R5,
    REF,
    CORE,
    MATRIX,
    MIX,
    DIAG,
    parts,
    history,
    baseline,
    read,
    rows,
    save,
    sha,
    check,
    work,
    train,
    utc,
)
from r6_stages import PRIMARY, SECONDARY, cached, BASES
from r6_queue import validate


def effects(models):
    refs = {r["arm"]: r["compare"].split(",") for r in rows(MATRIX)}
    for a, m in sorted(models):
        if m == "B0":
            continue
        others = ["B0"] if m == "B1" else ["B1", *refs.get(m, [])]
        if m == "P4S":
            others += ["P5"]
        if m == "P4R":
            others += ["P3"]
        if m in MIX and m[1] == "r":
            others.extend("M" + k + m[2:] for k in "gisx")
        for other in dict.fromkeys(others):
            if (a, other) in models and other != m:
                yield a, m + "-" + other, {m: 1, other: -1}
        if m in ("J1", "J2"):
            other = "C3" if m == "J1" else "A4"
            if all((a, l) in models for l in ("P4", other, "B1")):
                yield a, m + " interaction", {m: 1, "P4": -1, other: -1, "B1": 1}


def score(v):
    valid = v[1:][np.isfinite(v[1:])]
    check(
        len(v) == 5001 and len(valid) > 0 and np.isfinite(v[0]),
        "invalid paired interval",
    )
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return dict(delta=v[0], lo=lo, hi=hi, draws=len(valid))


def costs(run, c):
    item = read((work(R5, history(c)) if baseline(c) else work(run, c)) / "costs.json")
    return dict(
        GFLOPs=item["flops"] / 1e9,
        **{
            k: item[k]
            for k in [
                "parameters",
                "fusion",
                "active",
                "median_ms",
                "p95_ms",
                "peak_mib",
            ]
        },
    )


def report_tables(run, cells, rep):
    tables = defaultdict(list)
    models = defaultdict(dict)
    points = {c: read(work(run, c) / "summary.json")["metrics"] for c in cells}
    for c in cells:
        a, l, s = parts(c)
        models[a, l][s] = c
        if l not in MIX:
            tables["costs"].append(dict(id=c, **costs(run, c)))
        if not baseline(c) and l not in MIX:
            f = train(run, c)
            for step in DIAG:
                row = read(f / f"grad-{step}.json")
                for j, term in enumerate(
                    ("intensity", "gradient", "ssim", "auxiliary")
                ):
                    tables["gradients"].append(
                        dict(
                            id=c,
                            step=step,
                            term=term,
                            before=row["before"][j],
                            after=row["after"][j],
                            **{
                                kind + "_" + tag: row[kind][tag][j][3]
                                if tag != "norm"
                                else row[kind][tag][j]
                                for kind in ["output", "parameters"]
                                for tag in ["norm", "cos", "dot"]
                            },
                            **row["relation"],
                        )
                    )
                for k, d in row["groups"].items():
                    tables["groups"].append(dict(id=c, step=step, group=k, **d))
                for k, d in row["extra"].items():
                    tables["auxiliary"].append(dict(id=c, step=step, name=k, values=d))
            t = read(f / "step-2000.json")
            tables["training"].append(
                dict(
                    id=c,
                    scale=read(f / "protocol.json")["scale"],
                    seconds=t["seconds"],
                    peak_mib=t["peak_mib"],
                    loss=t["loss"],
                )
            )
    for (a, l), ids in models.items():
        for k in points[next(iter(ids.values()))]:
            ds, probe, metric = k.split("|")
            values = {f"seed_{s}": points[c][k] for s, c in ids.items()}
            v = list(values.values())
            tables["by_seed"].append(
                dict(
                    architecture=a,
                    arm=l,
                    dataset=ds,
                    probe=probe,
                    metric=metric,
                    **values,
                    n=len(v),
                    mean=np.mean(v),
                    std=np.std(v, ddof=1) if len(v) > 1 else "",
                    minimum=min(v),
                    maximum=max(v),
                )
            )

    @lru_cache(40)
    def resamples(c):
        with np.load(work(run, c) / "stats.npz") as data:
            arrays = dict(data)
        check(
            arrays.keys() == points[c].keys()
            and all(abs(v[0] - points[c][k]) < 1e-9 for k, v in arrays.items()),
            c,
        )
        return arrays

    for arch, name, w in effects(models):
        seeds = sorted(set.intersection(*(set(models[arch, l]) for l in w)))
        if not seeds:
            continue
        keysets = [set(resamples(models[arch, l][s])) for l in w for s in seeds]
        for key in sorted(set.intersection(*keysets)):
            ds, probe, metric = key.split("|")
            scale = 1 if probe in ("image", "artifacts", "mix") else 100
            diffs = (
                np.stack(
                    [
                        sum(
                            coef * resamples(models[arch, l][s])[key]
                            for l, coef in w.items()
                        )
                        for s in seeds
                    ]
                )
                * scale
            )
            for seed, v in [*zip(seeds, diffs), ("mean", diffs.mean(0))]:
                tables["paired"].append(
                    dict(
                        architecture=arch,
                        contrast=name,
                        dataset=ds,
                        probe=probe,
                        metric=metric,
                        seed=seed,
                        n=len(seeds),
                        unit="pp" if scale == 100 else "raw",
                        **score(v),
                    )
                )
        if not any(l in MIX for l in w):
            for s in seeds:
                grouped = {l: costs(run, models[arch, l][s]) for l in w}
                tables["cost_deltas"].append(
                    dict(
                        architecture=arch,
                        contrast=name,
                        seed=s,
                        **{
                            k: sum(grouped[l][k] * coef for l, coef in w.items())
                            for k in next(iter(grouped.values()))
                        },
                    )
                )
    for k, table in tables.items():
        save(rep / (k + ".csv"), table)
    return points, {k: len(t) for k, t in tables.items()}


def audit(run, rep):
    info = read(rep / "protocol.json")
    for f, h in info["files"].items():
        check(sha(rep / f) == h, f)
    for f, h in info["evidence"].items():
        check(sha(run / f) == h, f)
    for c in info["cells"]:
        check(cached(run, c), c)
        if baseline(c):
            continue
        for k in ("stats",) if parts(c)[1] in MIX else ("train", "costs", "stats"):
            key = c + "." + k
            j = read(run / "done" / (key + ".json"))
            check(j["sha256"] == validate(run, j), key)
    for k, n in info["tables"].items():
        check(len(rows(rep / (k + ".csv"))) == n, k)
    result = dict(
        status="passed" if not info["failed"] else "partial",
        cells=len(info["cells"]),
        stage=info["stage"],
        tables=info["tables"],
        failed=info["failed"],
        checked=utc(),
    )
    save(rep / "audit.json", result)
    print(result, flush=True)


def publish(run, audit_only=False, stage="all"):
    rep = ROOT / "reports/m3fd/r6" / run.name
    if stage != "all":
        rep = rep / stage
    if audit_only:
        return audit(run, rep)
    rep.mkdir(exist_ok=True, parents=True)
    marks = {x.stem: read(x) for x in (run / "done").glob("*.json")}
    cells = [c for c in BASES if cached(run, c)]
    for key, j in marks.items():
        if j["kind"] != "stats":
            continue
        c = j["cell"]
        arm = parts(c)[1]
        if stage == "core" and arm not in (*CORE, "P4R", "P4S"):
            continue
        if stage == "formal" and arm in MIX:
            continue
        if arm not in MIX and c + ".costs" not in marks:
            continue
        cells.append(c)
    cells = sorted(set(cells))
    points, tables = report_tables(run, cells, rep)
    states = {k: j for f in (run / "phases").glob("*.json") for k, j in read(f).items()}
    failed = {
        k: v.get("error", v.get("status"))
        for k, v in states.items()
        if v.get("status") in ("failed", "blocked")
    }
    failed.update(read(run / "missing.json"))
    save(rep / "failures.json", failed)
    status = []
    for item in rows(MATRIX):
        c = item["id"]
        s = (
            "scored"
            if c in cells
            else "trained"
            if c + ".train" in marks
            else "failed"
            if c + ".train" in failed
            else "not_run"
        )
        status.append(dict(**item, result=s))
    save(rep / "matrix.csv", status)
    save(
        rep / "jobs.csv",
        [
            dict(
                job=k,
                status=j.get("status"),
                seconds=j.get("seconds"),
                reason=j.get("error", ""),
            )
            for k, j in sorted(states.items())
        ],
    )
    for f in (
        "selection.json",
        "environment.json",
        "manifest.json",
        "commands.log",
        "calibration/F2/results.json",
        "calibration/F2/batches.csv",
        "calibration/F4/results.json",
        "inspect/comparisons.csv",
        "review/summary.csv",
        "review/ready.json",
        "cache/proj/ready.json",
        "cache/rel/ready.json",
        "cache/q/ready.json",
        "cache/mix/ready.json",
        "trials/dense/result.json",
        "trials/sparse/result.json",
        "trials/projection/result.json",
    ):
        if (run / f).is_file():
            shutil.copyfile(run / f, rep / f.replace("/", "_"))
    lines = [
        "# UniFusion R6 · 区域反差配对、目标矛盾与可见光保留",
        "",
        f"运行 {run.name}，阶段 {stage}。已核验 {len(cells)} 份终点或输出干预，其中 {sum(parts(c)[1] in MIX for c in cells)} 份为免训练混合。",
        "",
        "[逐种子结果](by_seed.csv) · [配对差值](paired.csv) · [成本](costs.csv) · [矩阵](matrix.csv) · [失败项](failures.json)",
        "",
        "## 训练对照",
        "",
        "| 架构 | 配置 | 种子数 | FCOS 行人 AP50 | MSRS 行人 IoU | 汽车 IoU | FCOS 五类 mAP50–95 | Faster 五类 mAP50–95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, l in sorted(set(parts(c)[:2] for c in cells if parts(c)[1] not in MIX)):
        group = [v for c, v in points.items() if parts(c)[:2] == (a, l)]
        vals = [
            f"{100 * np.mean([v[k] for v in group]):.3f}" for k in PRIMARY + SECONDARY
        ]
        lines.append("| " + " | ".join([a, l, str(len(group)), *vals]) + " |")
    lines += [
        "",
        "## 机制对照的配对差值",
        "",
        "| F2 对照 | FCOS 行人 AP50 | MSRS 行人 IoU |",
        "|---|---:|---:|",
    ]
    pairs = {}
    for row in rows(rep / "paired.csv"):
        k = "|".join(row[x] for x in ("dataset", "probe", "metric"))
        if row["architecture"] == "F2" and row["seed"] == "mean" and k in PRIMARY:
            pairs[row["contrast"], k] = row
    for contrast in [
        "P4-B1",
        "P4-P1",
        "P4-P2",
        "P4R-P3",
        "P4S-P5",
        "C3-C1",
        "C3-C2",
        "A4-A2",
        "A4-A3",
        "J1 interaction",
        "J2 interaction",
    ]:
        if not all((contrast, k) in pairs for k in PRIMARY):
            continue

        def fmt(r):
            return f"{float(r['delta']):+.2f} [{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]"

        lines.append(
            "| "
            + contrast
            + " | "
            + " | ".join(fmt(pairs[contrast, k]) for k in PRIMARY)
            + " |"
        )
    lines += [
        "",
        "P4R 和 P4S 分别与 P3 和 P5 使用相同的可用关系。判定参照身份还要检查类别边界正确率、逆向覆盖、有效梯度及置换后的距离变化。类别掩码不能区分相邻同类实例。未完成双人盲审，结果限于几何和类别边界。",
        "",
        "指标均值按百分数展示。差值按前项减后项，区间为固定训练种子下 5,000 次同图配对重采样的 95% 区间。带 cluster 后缀的统计按数字帧编号每 20 个分组，作为相关帧敏感性检查。M3FD 只计五个可对应类别，Lamp 未参与。重复使用的测试集和追加筛选均属探索性。",
        "",
        "图像质量统一使用 R5 修正版 Qy、PyIQA 和 PIQ。A 组训练只替换目标，M 前缀的免训练实验另列在逐种子表。固定精确率取 50% 和 80%。色偏为相对 VIS 的 CbCr 平均绝对差，重影代理为双源均单峰的法向剖面中融合图出现多峰的比例。",
        "",
        "启动和恢复命令见 [commands.log](commands.log)。",
        "",
    ]
    save(rep / "README.md", "\n".join(lines))
    files = {
        f.name: sha(f)
        for f in rep.iterdir()
        if f.is_file() and f.name not in ("protocol.json", "audit.json")
    }
    artifacts = [work(run, c) / f for c in cells for f in ("summary.json", "stats.npz")]
    artifacts.extend(run / "done" / (k + ".json") for k in marks)
    save(
        rep / "protocol.json",
        dict(
            stage=stage,
            cells=cells,
            tables=tables,
            failed=failed,
            files=files,
            evidence={str(f.relative_to(run)): sha(f) for f in artifacts},
            scripts={
                f.name: sha(f) for f in [*HERE.glob("r6*.py"), HERE / "run_r6.py"]
            },
            reference=sha(REF / "protocol.json"),
        ),
    )
    audit(run, rep)
