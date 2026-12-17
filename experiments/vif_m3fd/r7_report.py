"""Stage snapshots and paired inference on the identical seed × image draws."""

from collections import defaultdict
from functools import lru_cache
import shutil, csv
import numpy as np
from r6_common import ROOT, HERE, DIAG, read, rows, save, sha, train, work, utc, check
from r7_common import REPORT, OLD, REF, matrix, transfer_refs
from r7_select import B1, D2, C3, X, arm, available, location, rank, scores

LAM = (0, 0.5, 1, 2, 3, 4, 6, 8)
BETA = (0, 0.25, 0.5, 0.75, 1)
TERMS = ("intensity", "gradient", "ssim", "vis")


def effects(configs):
    pairs = set()

    def diff(a, b):
        if a != b and a in configs and b in configs:
            pairs.add((a, b))

    for a, x in configs.items():
        for b in (B1, D2, C3, arm(x.lambda_vis), arm(0)):
            diff(a, b)
        if x.map == "local":
            for m in ("mean", "shift"):
                diff(a, arm(x.lambda_vis, x.beta, m))
        if x.intensity == 10:
            diff(a, arm(x.lambda_vis * 2))
    for a, b in sorted(pairs):
        yield a + " - " + b, {a: 1, b: -1}
    if {X, B1, D2, C3} <= configs.keys():
        yield "interaction", {X: 1, D2: -1, C3: -1, B1: 1}
    for mode in ("mean", "shift"):
        w = {X: 1, arm(2, 0.5, mode): -1, arm(0, 0.5): -1, arm(0, 0.5, mode): 1}
        if w.keys() <= configs.keys():
            yield "position_change_" + mode, w


def intervals(v):
    check(v.shape[1] == 5001 and np.isfinite(v[:, 0]).all(), "bad resamples")
    draws = v[:, 1:]
    n = np.isfinite(draws).sum(1)
    lo, hi = (np.percentile if (n == 5000).all() else np.nanpercentile)(
        draws, [2.5, 97.5], axis=1
    )
    return zip(v[:, 0], lo, hi, n)


def paired(run, data, points, rep):
    @lru_cache(30)
    def arrays(x):
        with np.load(location(run, x) / "stats.npz", allow_pickle=False) as z:
            out = dict(z)
        check(
            out.keys() == points[x].keys()
            and all(
                v.shape == (5001,) and v[0] == points[x][k] for k, v in out.items()
            ),
            x.id,
        )
        return out

    summary = {}
    out = []
    for arch, models in data.items():
        configs = {a: g[0] for a, g in models.items() if len(g) == 3}
        for name, w in effects(configs):
            keys = sorted(
                set.intersection(
                    *(set(points[x]) for a in w for x in models[a].values())
                )
            )
            units = np.array(
                [1 if k.split("|")[1] in ("image", "artifacts") else 100 for k in keys]
            )
            values = []
            for s in range(3):
                v = np.zeros((len(keys), 5001))
                for a, coef in w.items():
                    arr = arrays(models[a][s])
                    v += coef * np.stack([arr[k] for k in keys])
                values.append(v * units[:, None])
            avg = np.mean(values, axis=0)
            for seed, v in enumerate([*values, avg]):
                for k, u, (val, lo, hi, n) in zip(keys, units, intervals(v)):
                    ds, p, m = k.split("|")
                    row = dict(
                        architecture=arch,
                        contrast=name,
                        dataset=ds,
                        probe=p,
                        metric=m,
                        seed="mean" if seed == 3 else seed,
                        n=3,
                        unit="pp" if u == 100 else "raw",
                        delta=val,
                        lo=lo,
                        hi=hi,
                        draws=n,
                    )
                    out.append(row)
                    if seed == 3:
                        summary[arch, name, k] = row
    save(rep / "paired.csv", out)
    return summary, len(out)


def gradients(run, x):
    if x.source_cell and x.source_cell.split("-")[2] in ("B0", "B1"):
        return
    path = train(OLD, x.source_cell) if x.source_cell else train(run, x.id)
    for step in DIAG:
        r = read(path / f"grad-{step}.json")
        for j, term in enumerate(TERMS):
            row = dict(
                id=x.id,
                source=x.source_cell,
                step=step,
                term=term,
                before=r["before"][j],
                after=r["after"][j],
                **r["relation"],
            )
            for k in ("raw_before", "raw_after"):
                if k in r:
                    row[k] = r[k][j]
            for k in (
                "c_mean",
                "c05",
                "c25",
                "c50",
                "c75",
                "c95",
                "c_saturated",
                "effective_alpha",
                "zero_weight",
            ):
                if k in r:
                    row[k] = r[k]
            if x.source_cell and "map" in r.get("extra", {}):
                row.update(
                    c_mean=r["extra"]["map"][0],
                    effective_alpha=20 * (1 - 0.5 * r["extra"]["map"][1]),
                )
            for space in ("output", "parameters"):
                row[space + "_norm"] = r[space]["norm"][j]
                for i, t in enumerate(TERMS):
                    for stat in ("dot", "cos"):
                        row[space + "_" + stat + "_" + t] = r[space][stat][j][i]
            yield row


def tables(run, rep, points):
    data = defaultdict(lambda: defaultdict(dict))
    grads = []
    costs = []
    oldcost = {r["id"]: r for r in rows(REF / "costs.csv")}
    for x in points:
        data[x.arch][x.arm][x.seed] = x
        grads.extend(gradients(run, x))
        if x.source_cell:
            costs.append(dict(oldcost[x.source_cell], id=x.id, source=x.source_cell))
        elif (work(run, x.id) / "costs.json").exists():
            item = read(work(run, x.id) / "costs.json")
            st = read(train(run, x.id) / "step-2000.json")
            costs.append(
                dict(
                    id=x.id,
                    source="",
                    GFLOPs=item["flops"] / 1e9,
                    train_s=st["seconds"],
                    train_mib=st["peak_mib"],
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
            )
    seed = []
    for arch, models in data.items():
        for a, group in sorted(models.items()):
            for k in sorted(set.union(*(set(points[x]) for x in group.values()))):
                ds, probe, m = k.split("|")
                values = {
                    f"seed_{s}": points[x][k]
                    for s, x in group.items()
                    if k in points[x]
                }
                v = list(values.values())
                seed.append(
                    dict(
                        architecture=arch,
                        arm=a,
                        dataset=ds,
                        probe=probe,
                        metric=m,
                        **values,
                        n=len(v),
                        mean=np.mean(v),
                        std=np.std(v, ddof=1) if len(v) > 1 else "",
                        minimum=min(v),
                        maximum=max(v),
                    )
                )
    summary, n = paired(run, data, points, rep)
    sizes = {"paired": n}
    for name, table in [("by_seed", seed), ("gradients", grads), ("costs", costs)]:
        save(rep / (name + ".csv"), table)
        sizes[name] = len(table)
    return data, summary, sizes, grads


def folder(run, phase):
    root = REPORT / run.name
    return root if phase == "all" else root / phase


def audit(run, phase):
    rep = folder(run, phase)
    p = read(rep / "protocol.json")
    for name, h in p["files"].items():
        check(sha(rep / name) == h, name)
    for name, h in p["evidence"].items():
        check(sha(ROOT / name) == h, name)
    for name, n in p["tables"].items():
        with (rep / (name + ".csv")).open() as f:
            check(sum(1 for _ in csv.DictReader(f)) == n, name)
    bad = [
        r["id"]
        for r in rows(rep / "matrix.csv")
        if r["result"] not in ("scored", "reused")
        and (phase == "all" or r["phase"] == phase)
    ]
    result = dict(
        status="partial" if p["failed"] or bad else "passed",
        stage=phase,
        cells=len(p["cells"]),
        tables=p["tables"],
        missing=bad,
        checked=utc(),
    )
    save(rep / "audit.json", result)
    print("AUDIT", result, flush=True)
    return result


def report(run, phase):
    from r7_figures import present

    rep = folder(run, phase)
    rep.mkdir(exist_ok=True, parents=True)
    states = {k: j for f in (run / "phases").glob("*.json") for k, j in read(f).items()}
    if (run / "jobs.json").exists():
        states.update(read(run / "jobs.json"))
    issues = read(run / "missing.json")
    issues.update(
        {
            k: j.get("error", j["status"])
            for k, j in states.items()
            if j.get("status") in ("failed", "blocked")
        }
    )
    jobs = [
        dict(
            job=k,
            status=j["status"],
            seconds=j.get("seconds"),
            reason=j.get("error", ""),
            retry=j.get("retry", 0),
        )
        for k, j in sorted(states.items())
    ]
    save(rep / "jobs.csv", jobs)
    save(rep / "failures.json", issues)
    points = dict(available(run))
    if phase == "x":
        points = {x: m for x, m in points.items() if x.source_cell or x.arm == X}
        check(sum(x.arm == X for x in points) == 3, "incomplete X")
    status = []
    allrows = [*matrix(run).values(), *transfer_refs()]
    for x in allrows:
        result = (
            ("reused" if x.source_cell else "scored")
            if x in points
            else "failed"
            if any(k.startswith(x.id + ".") for k in issues)
            else "trained"
            if (run / "done" / (x.id + ".train.json")).is_file()
            else "not_run"
        )
        status.append(dict(**x.row(), result=result))
    save(rep / "matrix.csv", status)
    for name in (
        "commands.log",
        "manifest.json",
        "environment.json",
        "extension_order.json",
        "shortlist.json",
        "selection.json",
        "matched.csv",
        "f4.csv",
        "regression-0.csv",
        "regression-1.csv",
        "replay.json",
        "pilot_costs.json",
        "tests.log",
        "trials/dense/result.json",
    ):
        if (run / name).is_file():
            shutil.copyfile(run / name, rep / name.replace("/", "_"))
    if not (run / "selection.json").exists():
        candidates, details = rank(scores(run))
        save(rep / "selection.json", dict(provisional=candidates, details=details))
    smoke = {p.parent.name: read(p) for p in (run / "smoke").glob("R7*/verified.json")}
    save(rep / "recovery.json", smoke)
    data, summary, sizes, grads = tables(run, rep, points)
    present(run, rep, phase, data, points, summary, grads, status)
    evidence = {}
    for x in points:
        p = location(run, x)
        files = [p / "summary.json", p / "stats.npz"]
        if not x.source_cell:
            t = train(run, x.id)
            files.extend(
                [
                    t / "2000_G.pth",
                    t / "protocol.json",
                    t / "final.pt",
                    *[t / f"grad-{i}.json" for i in DIAG],
                ]
            )
        for f in files:
            evidence[str(f.relative_to(ROOT))] = sha(f)
    for f in (run / "done").glob("*.json"):
        evidence[str(f.relative_to(ROOT))] = sha(f)
    files = {
        str(f.relative_to(rep)): sha(f)
        for root in [rep, rep / "figures", rep / "examples"]
        for f in root.glob("*")
        if f.is_file() and f.name not in ("protocol.json", "audit.json")
    }
    save(
        rep / "protocol.json",
        dict(
            stage=phase,
            cells=[x.id for x in points],
            failed=issues,
            files=files,
            evidence=evidence,
            tables=sizes,
            reference=sha(REF / "protocol.json"),
            scripts={
                f.name: sha(f) for f in [*HERE.glob("r7*.py"), HERE / "run_r7.py"]
            },
        ),
    )
    audit(run, phase)
