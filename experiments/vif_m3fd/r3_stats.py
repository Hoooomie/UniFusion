"""Image-clustered point estimates and shared resamples for one cell."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from gate_detection import detection_metrics
from gate_stats import bootstrap, image_mean, ratio
from gate_windows import FILTERED, IDS
from r3_common import POL, ROOT, check, read, rows, save, sha


def subsets(run):
    ms = rows(run / "inputs/msrs.csv")
    return dict(
        M3FD300=IDS,
        M3FD267=sorted(set(IDS) - FILTERED),
        MSRS361=[r["id"] for r in ms],
        MSRS159=[r["id"] for r in ms if int(r["gap"]) > 5],
        day=[r["id"] for r in ms if r["id"].endswith("D")],
        night=[r["id"] for r in ms if r["id"].endswith("N")],
    )


def index(path, ids):
    r = rows(path)
    check([x["id"] for x in r] == ids, str(path))
    return {x["id"]: x for x in r}


def by_image(ids, w, records, fn):
    vals = defaultdict(list)
    for r in records:
        vals[r["id"]].append(fn(r))
    return image_mean(ids, w, {k: np.mean(v) for k, v in vals.items()})


def window_stats(ids, w, records, values, counts, subset):
    for r in records:
        for k in ("ir", "vis", "fusion", "strength", "deficit"):
            r[k] = float(r[k])
    selected = [r for r in records if r.get("mask") != "include_0"]
    for sign in ("opp", "same", "zero"):
        group = [r for r in selected if r["sign"] == sign]
        parts = {sign: group}
        if sign != "zero":
            parts.update(
                {
                    sign + "_" + name: [r for r in group if fn(r)]
                    for name, fn in (
                        ("min10", lambda x: x["strength"] >= 10),
                        ("min20", lambda x: x["strength"] >= 20),
                        ("ir_stronger", lambda x: abs(x["ir"]) > abs(x["vis"])),
                        ("tie", lambda x: abs(x["ir"]) == abs(x["vis"])),
                        ("vis_stronger", lambda x: abs(x["ir"]) < abs(x["vis"])),
                        ("ir_bright", lambda x: x["ir"] > 0),
                        ("ir_dark", lambda x: x["ir"] < 0),
                    )
                }
            )
            if not subset.startswith("M3FD"):
                parts[sign + "_include0"] = [
                    r for r in records if r["sign"] == sign and r.get("mask") == "include_0"
                ]
        for label, part in parts.items():
            counts.append(
                dict(
                    subset=subset,
                    group=label,
                    images=len({r["id"] for r in part}),
                    regions=len(part),
                    people=len({(r["id"], r.get("person", r.get("region"))) for r in part}),
                )
            )
            if not part:
                continue
            for metric, fn in [
                ("D", lambda x: x["deficit"]),
                ("gt0", lambda x: x["deficit"] > 0),
                ("ge5", lambda x: x["deficit"] >= 5),
                ("magnitude", lambda x: abs(x["fusion"])),
                ("near_zero", lambda x: abs(x["fusion"]) < 1),
                ("follow_ir", lambda x: x["ir"] * x["fusion"] > 0),
                ("follow_vis", lambda x: x["vis"] * x["fusion"] > 0),
            ]:
                values[label + "_" + metric] = by_image(ids, w, part, fn)


def intervention_rows(path, ds, name, windows):
    raw = rows(path / ds / "raw-windows.csv")
    base = path.parent / "F0" / ds
    bf = rows(base / ("flanks.csv" if ds == "m3fd" else "regions.csv"))
    br = rows(base / "raw-windows.csv")

    def key(r):
        return (
            r["id"],
            str(r["person"]) + r["flank"] if "person" in r else r["region"],
            r.get("mask", "flank"),
        )

    baseq = {key(r): float(r["fusion"]) for r in bf}
    baser = {key(r): float(r["raw"]) for r in br}
    vals = {key(r): float(r["raw"]) for r in raw}
    for r in windows:
        k = key(r)
        i, v = float(r["ir"]), float(r["vis"])
        mag = {"min": min(abs(i), abs(v)), "mean": (abs(i) + abs(v)) / 2, "max": max(abs(i), abs(v))}[
            name.split("-")[-1] if name != "F0" else "mean"
        ]
        target = np.sign(i if name.startswith("I") else v) * mag
        for label, f, b in [("png", float(r["fusion"]), baseq[k]), ("raw", vals[k], baser[k])]:
            r.update(
                {
                    label + "_match": float(f * target > 0),
                    label + "_flip": float(f * b < 0),
                    label + "_error": abs(f - target),
                    label + "_magnitude": abs(f),
                }
            )
    save(path / ds / "window-targets.csv", windows)


def summarize(run, j):
    path = Path(j["path"])
    src = read(run / "inputs/sources.json")
    groups = subsets(run)
    counts = []
    summary = []
    cache = {}
    for ds, full in [("m3fd", IDS), ("msrs", groups["MSRS361"])]:
        folder = path / ds
        metrics = index(folder / "metrics-rank0.csv", full)
        diag = index(folder / "diagnostics.csv", full)
        windows = rows(folder / ("flanks.csv" if ds == "m3fd" else "regions.csv"))
        if j.get("injected"):
            intervention_rows(path, ds, j["name"], windows)
        if ds == "m3fd":
            det = {"FRCNN": read(folder / "predictions.json")}
            if (folder / "predictions-fcos.json").exists():
                det["FCOS"] = read(folder / "predictions-fcos.json")
            for pred in det.values():
                check(sorted(pred) == IDS, "missing predictions")
            es = index(folder / "edges.csv", full)
            check(len(windows) == 311, "flank count")
        else:
            seg = index(folder / "segmentation.csv", full)
        for subset, ids in groups.items():
            if subset.startswith("M3FD") != (ds == "m3fd"):
                continue
            keep = set(ids)
            w = bootstrap(ids)
            out = {
                k: image_mean(ids, w, {i: float(metrics[i][k]) for i in ids})
                for k in ("MI", "VIF", "Qabf", "Qy")
            }
            if ds == "m3fd":
                out["edge_mae"] = image_mean(ids, w, {i: float(es[i]["edge_mae"]) for i in ids})
                for probe, pred in det.items():
                    values, people = detection_metrics(pred, src, ids, w)
                    out.update({("fcos_" if probe == "FCOS" else "") + k: v for k, v in values.items()})
                    if subset == "M3FD300":
                        save(folder / ("people-fcos.csv" if probe == "FCOS" else "people.csv"), people)
                        check(
                            len(people) == 1090 and sum(p["group"] == "both_opp" for p in people) == 68,
                            "people",
                        )
            else:
                for cl in ("person", "car"):
                    for label, den in [("IoU", "union"), ("recall", "actual")]:
                        out[cl + "_" + label] = ratio(
                            w,
                            [int(seg[i][cl + "_tp"]) for i in ids],
                            [int(seg[i][cl + "_" + den]) for i in ids],
                        )
            rec = [r for r in windows if r["id"] in keep]
            window_stats(ids, w, rec, out, counts, subset)

            def pooled(n, d):
                return ratio(w, [float(diag[i][n]) for i in ids], [float(diag[i][d]) for i in ids])

            for n, d in [
                ("false_texture", "flat_pixels"),
                ("outside_gamut", "pixels"),
                ("saturated", "pixels"),
                ("ir_weight", "weight"),
                ("strong_ir_pick", "strong_ir"),
                ("other_pick", "other"),
            ]:
                if n in diag[ids[0]]:
                    out[n] = pooled(n, d)
            for sign in ("opp", "same"):
                for n in ("near_zero", "retained", "flipped", "follow_ir", "follow_vis"):
                    out[f"edge_{sign}_{n}"] = pooled(sign + "_" + n, sign + "_edges")
            for key in ("residual_mae", "h_mean", "h_std"):
                if key in diag[ids[0]]:
                    out[key] = image_mean(ids, w, {i: float(diag[i][key]) for i in ids})
            if j.get("injected"):
                opp = [r for r in rec if r["sign"] == "opp" and r.get("mask") != "include_0"]
                for a in ("raw", "png"):
                    for b in ("magnitude", "match", "error", "flip"):
                        key = a + "_" + b
                        out["edge_" + key] = pooled(key, "weight")
                        out["window_" + key] = by_image(ids, w, opp, lambda r: r[key])
            if j["name"] in ("IR", "VIS") and "opp_D" in out:
                check(out["opp_D"][0] == 0, "single source D")
            primary = "person_AP50" if ds == "m3fd" else "person_IoU"
            check(np.isfinite(out[primary][0]), "invalid primary")
            for k, v in out.items():
                cache[subset + "|" + k] = v
                summary.append(
                    dict(
                        name=j["name"],
                        block=j["block"],
                        seed=j.get("seed", ""),
                        subset=subset,
                        metric=k,
                        value=v[0],
                        n_images=len(ids),
                        valid_draws=np.isfinite(v[1:]).sum(),
                    )
                )
    save(path / "summary.csv", summary)
    save(path / "counts.csv", counts)
    np.savez_compressed(path / "bootstrap.npz", **cache)
    if j["name"] == "regression":
        old = POL / "eval/A11"
        previous = {
            (r["subset"], r["metric"]): float(r["value"])
            for r in rows(ROOT / "reports/m3fd/polarity-s0/summary.csv")
            if r["name"] == "A11"
        }
        delta = {
            k: float(cache[s + "|" + k][0] - previous[s, k])
            for s, k in [
                ("M3FD300", "opp_D"),
                ("M3FD300", "Qabf"),
                ("M3FD300", "person_AP50"),
                ("MSRS361", "person_IoU"),
            ]
        }
        change = [
            str(p)
            for ds in ("m3fd", "msrs")
            for p in (path / ds / "fused").glob("*.png")
            if sha(p) != sha(old / ds.upper() / "fused" / p.name)
        ]
        save(path / "regression.json", dict(delta=delta, changed_png=change))
        check(
            not change
            and all(
                abs(delta[k]) <= eps
                for k, eps in [
                    ("opp_D", 0.05),
                    ("Qabf", 0.0005),
                    ("person_AP50", 0.001),
                    ("person_IoU", 0.001),
                ]
            ),
            "old regression failed",
        )
    return dict(summary=sha(path / "summary.csv"), bootstrap=sha(path / "bootstrap.npz"))
