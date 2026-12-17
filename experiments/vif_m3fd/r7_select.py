"""Prespecified funding rules. All thresholds here are in percentage points."""

from dataclasses import replace
from collections import defaultdict
import numpy as np
from r6_common import read, save, sha, work, check
from r7_common import matrix, OLD, transfer_refs, Config

KEYS = (
    "M3FD|FCOS|People_AP50",
    "MSRS|LRASPP|person_IoU",
    "M3FD|FCOS|mAP50_95",
    "M3FD|FRCNN|mAP50_95",
)
PREC = "MSRS|LRASPP|person_precision"


def arm(l, b=0, m=None, i=20):
    return Config("F2", 0, l, b, m or ("local" if b else "none"), i, "").arm


B1, D2, C3, X = arm(1), arm(2), arm(1, 0.5), arm(2, 0.5)


def location(run, x):
    return work(OLD, x.source_cell) if x.source_cell else work(run, x.id)


def available(run):
    replay = read(run / "replay.json")
    for x in [*matrix(run).values(), *transfer_refs()]:
        root = location(run, x)
        if x.source_cell:
            marker = replay.get(x.source_cell)
        else:
            f = run / "done" / (x.id + ".stats.json")
            marker = read(f)["sha256"] if f.exists() else None
        if not marker:
            continue
        info = read(root / "summary.json")
        check(
            info["cell"] == (x.source_cell or x.id)
            and info["sha256"] == marker == sha(root / "stats.npz"),
            x.id,
        )
        yield x, info["metrics"]


def scores(run):
    data = defaultdict(dict)
    for x, m in available(run):
        if x.arch == "F2" and all(k in m for k in (*KEYS, PREC)):
            data[x.arm][x.seed] = [m[k] * 100 for k in (*KEYS, PREC)]
    return {
        a: np.array([v[i] for i in range(3)]) for a, v in data.items() if len(v) == 3
    }


def caught(simple, local):
    return bool(
        np.all(
            (simple - local).mean(0)[:4] >= np.array([-0.3, -0.3, -0.2, -0.2]) - 1e-10
        )
    )


def order(run):
    f = run / "extension_order.json"
    if not f.exists():
        v = scores(run)
        matches = [
            (l, m)
            for l in (0, 1, 2, 4)
            for m in ("mean", "shift")
            if arm(l, 0.5, m) in v
            and arm(l, 0.5) in v
            and caught(v[arm(l, 0.5, m)], v[arm(l, 0.5)])
        ]
        seq = ["complete", "constant"]
        save(f, dict(matches=matches, order=seq[::-1] if matches else seq))
    return read(f)["order"]


def routes(d, c):
    u = d.mean(0).round(10)
    v = c.mean(0).round(10)
    costs = bool(min(u[2:]) < -0.5)

    def gain(delta, m, idx, amt):
        return any(m[i] >= amt and sum(delta[:, i] > 0) >= 2 for i in idx)

    return dict(
        person=bool(min(u[:2]) >= -0.3 and gain(d, u, [0, 1], 0.5) and not costs),
        general=bool(
            min(v[:2]) >= -0.3 and min(v[2:4]) >= -0.2 and gain(c, v, [2, 3], 0.3)
        ),
        balanced=bool(min(u[:2]) >= -0.3 and min(v[2:4]) >= -0.2),
        person_cost=costs,
        vs_D2=d.tolist(),
        vs_C3=c.tolist(),
    )


def rank(v):
    if not {D2, C3} <= v.keys():
        return [], {}
    details = {a: routes(t - v[D2], t - v[C3]) for a, t in v.items()}
    averages = {a: t.mean(0)[:4] for a, t in v.items()}

    def dominates(x, y):
        return np.all(x >= y) and np.any(x > y)

    def key(a, route):
        t = averages[a]
        if route == "balanced":
            margins = (
                t - np.r_[averages[D2][:2], averages[C3][2:]] + [0.3, 0.3, 0.2, 0.2]
            )
            return -min(margins), -sum(margins), a
        k = 0 if route == "person" else 2
        return -t[k], -t[k + 1], a

    for a in v:
        details[a]["dominated_by"] = [
            b for b in v if dominates(averages[b], averages[a])
        ]
    selected = []
    for route in ["person", "general", "balanced", "person", "general"]:
        choices = [
            a
            for a, r in details.items()
            if r[route]
            and not r["dominated_by"]
            and a not in (B1, D2, C3)
            and a not in selected
        ]
        if choices:
            a = min(choices, key=lambda a: key(a, route))
            details[a]["route"] = route
            selected.append(a)
        if len(selected) == 2:
            break
    return selected, details


def extra(run, phase):
    path = run / (phase + ".csv")
    if path.exists():
        return [x for x in matrix(run).values() if x.phase == phase]
    configs = {x.arm: x for x in matrix(run).values() if x.arch == "F2" and not x.seed}
    v = scores(run)
    selected, details = rank(v)
    tasks = []
    if phase == "matched":
        for a in selected:
            x = configs[a]
            if x.map == "local":
                for m in ["mean", "shift"]:
                    y = replace(x, map=m, phase=phase, source_cell="")
                    if y.arm not in configs:
                        tasks.append(y)
        save(run / "shortlist.json", dict(selected=selected, details=details))
    else:
        locked = []
        decisions = {}
        for a in read(run / "shortlist.json")["selected"]:
            x = configs[a]
            route = read(run / "shortlist.json")["details"][a]["route"]
            choice = a
            if x.map == "local":
                controls = [replace(x, map=m).arm for m in ("mean", "shift")]
                if not all(b in v for b in controls):
                    decisions[a] = "incomplete controls"
                    continue
                for b in controls:
                    if (
                        caught(v[b], v[a])
                        and details[b][route]
                        and not details[b]["dominated_by"]
                    ):
                        choice = b
                        break
            decisions[a] = choice
            if choice not in locked:
                locked.append(choice)
        tasks = [
            replace(configs[a], arch="F4", phase=phase, source_cell="") for a in locked
        ]
        save(
            run / "selection.json",
            dict(locked=locked, decisions=decisions, details=details),
        )
    entries = [replace(t, seed=s) for t in tasks for s in range(3)]
    check(len(entries) <= (12 if phase == "matched" else 6), phase)
    save(path, [x.row() for x in entries])
    return entries
