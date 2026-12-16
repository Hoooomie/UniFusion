"""Independently audit archived per-image predictions, without writing to the archive."""

import sys
from pathlib import Path

import numpy as np
from gate_detection import match
from gate_windows import IDS, per_image
from r3_common import POL, ROOT, check, read, rows, save, sha


def independent(path, src):
    pred = read(path / "predictions.json")
    scores = []
    count = 0
    for k in IDS:
        s, tp, hit = match(pred[k], src["boxes"][k], "People")
        scores.extend(zip(s, tp[:, 0]))
        count += len(hit)
    check(count == 1090, "GT")
    bits = np.array([int(b) for score, b in sorted(scores, key=lambda x: -x[0])])
    recall = bits.cumsum() / count
    precision = bits.cumsum() / np.arange(1, len(bits) + 1)
    return np.mean([np.max(precision[recall >= i / 100], initial=0) for i in range(101)])


def iou(path):
    seg = rows(path / "segmentation.csv")
    check(len({r["id"] for r in seg}) == len(seg) == 361, "MSRS")
    return sum(int(r["person_tp"]) for r in seg) / sum(int(r["person_union"]) for r in seg)


def archived_pairs(run, rep, src, results):
    """Paired bootstrap of the archived predictions. Never mark a new cell complete."""
    from gate_detection import ap_samples, matched_by_class
    from gate_stats import bootstrap, image_mean, ratio
    from r3_report import samples
    from r3_stats import subsets

    groups = subsets(run)
    weights = {k: bootstrap(ids) for k, ids in groups.items()}
    values = {}
    for rec in results:
        label = rec["source"]
        if label in values:
            continue
        base = POL / "eval" / label
        pred = read(base / "M3FD/predictions.json")
        deficit = per_image(rows(base / "M3FD/flanks.csv"))
        seg = {r["id"]: r for r in rows(base / "MSRS/segmentation.csv")} if rec["IoU"] is not None else {}
        vals = values[label] = {}
        for group, ids in groups.items():
            w = weights[group]
            if group.startswith("M3FD"):
                ix, mat, hit = matched_by_class(pred, src, ids)["People"]
                vals[group, "person_AP50"] = ap_samples(ix, mat[:, 0], np.array(list(map(len, hit))), w)
                vals[group, "opp_D"] = image_mean(ids, w, deficit)
            elif seg:
                vals[group, "person_IoU"] = ratio(
                    w, [int(seg[i]["person_tp"]) for i in ids], [int(seg[i]["person_union"]) for i in ids]
                )
        for group, metric, key in [
            ("M3FD300", "person_AP50", "AP50"),
            ("M3FD300", "opp_D", "D"),
            ("MSRS361", "person_IoU", "IoU"),
        ]:
            if rec[key] is not None:
                check(abs(vals[group, metric][0] - rec[key]) < 1e-8, (label, key))
    pairs = [("A11-Base-VIS-Ldir", "A11-Base-Lconf")]
    for rec in results:
        if rec["control"] != "normal":
            pairs.append((rec["source"], rec["variant"]))
    out = []
    for left, right in pairs:
        for (group, metric), a in values[left].items():
            if (group, metric) not in values[right]:
                continue
            delta = a - values[right][group, metric]
            raw = metric == "opp_D"
            out.append(
                dict(
                    left=left,
                    right=right,
                    seed=0,
                    subset=group,
                    n_images=len(groups[group]),
                    metric=metric,
                    unit="gray" if raw else "pp",
                    **samples(delta if raw else 100 * delta),
                )
            )
    save(rep / "historical-paired.csv", out)


def audit(run, rep):
    src = read(run / "inputs/sources.json")
    results = []
    previous = {
        (r["subset"], r["name"], r["metric"]): float(r["value"])
        for r in rows(ROOT / "reports/m3fd/polarity-s0/summary.csv")
    }
    for name in ("A11", "A11-Base-VIS-Ldir", "A11-Base-Lconf", "A11-Sign-Auto-Ldir", "A11-Sign-VIS-Ldir"):
        base = POL / "eval" / name
        for ctl in ("normal", "off", "fixed_vis", "fixed_ir") if "Sign" in name else ("normal",):
            label = (
                name if ctl == "normal" or (ctl == "fixed_vis" and "Sign-VIS" in name) else name + "__" + ctl
            )
            src_dir = base.parent / label
            p = src_dir / "M3FD"
            meta = read(src_dir / "complete.json")
            check(sha(meta["checkpoint"]) == meta["sha256"], label)
            ap = independent(p, src)
            d = np.mean(list(per_image(rows(p / "flanks.csv")).values()))
            value = iou(src_dir / "MSRS") if (src_dir / "MSRS/segmentation.csv").exists() else None
            for subset, k, x in [
                ("M3FD300", "person_AP50", ap),
                ("M3FD300", "opp_D", d),
                ("MSRS361", "person_IoU", value),
            ]:
                if x is not None:
                    check(
                        abs(previous[subset, label, k] - x) < 1e-8, (label, k, x, previous[subset, label, k])
                    )
            diag = rows(p / "diagnostics.csv")
            fraction = (
                sum(float(x["ir"]) for x in diag) / sum(float(x["opp_edges"]) for x in diag)
                if "ir" in diag[0]
                else None
            )
            results.append(
                dict(
                    variant=name,
                    control=ctl,
                    source=label,
                    AP50=ap,
                    D=d,
                    IoU=value,
                    IR_fraction=fraction,
                    checkpoint_sha256=meta["sha256"],
                    predictions_sha256=sha(p / "predictions.json"),
                )
            )
    save(rep / "historical.csv", results)
    archived_pairs(run, rep, src, results)
    print("Reproduced archived predictions", len(results))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
