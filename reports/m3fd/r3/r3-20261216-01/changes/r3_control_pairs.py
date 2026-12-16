"""Paired uncertainty for the CPU controls, recomputed from the stored raw predictions."""

from pathlib import Path
import sys
import numpy as np
from gate_detection import ap_samples, matched_by_class
from gate_stats import bootstrap, image_mean, ratio
from gate_windows import per_image
from r3_common import check, read, rows, save, sha
from r3_design import BASES
from r3_report import samples
from r3_stats import subsets


def control_pairs(run, rep):
    src = read(run / "inputs/sources.json")
    groups = subsets(run)
    matrices = {group: bootstrap(keys) for group, keys in groups.items()}
    draws = {}
    files = {}
    for name in BASES:
        root = run / "smoke/cpu-controls" / name
        measures = {}
        for ds in ("m3fd", "msrs"):
            p = root / ds
            check(read(p / "audit.json")["summary"] == sha(p / "summary.csv"), name)
            measures.update(
                {(r["subset"], r["metric"]): float(r["estimate"]) for r in rows(p / "summary.csv")}
            )
            for path in sorted([*p.glob("predictions*.json"), *p.glob("*.csv")]):
                files[str(path.relative_to(run))] = sha(path)
        seg = {r["id"]: r for r in rows(root / "msrs/segmentation.csv")}
        windows = {
            "M3FD": per_image(rows(root / "m3fd/flanks.csv")),
            "MSRS": per_image([x for x in rows(root / "msrs/regions.csv") if x["mask"] != "include_0"]),
        }
        for group, ids in groups.items():
            w = matrices[group]
            m3fd = group.startswith("M3FD")
            vals = {"opp_D": image_mean(ids, w, windows["M3FD" if m3fd else "MSRS"])}
            if m3fd:
                for tag, filename in (
                    ("FasterRCNN_AP50", "predictions.json"),
                    ("FCOS_AP50", "predictions-fcos.json"),
                ):
                    ix, mat, people = matched_by_class(read(root / "m3fd" / filename), src, ids)["People"]
                    vals[tag] = ap_samples(ix, mat[:, 0], np.array([len(x) for x in people]), w)
            else:
                for key in ("person", "car"):
                    vals[key + "_IoU"] = ratio(
                        w, [int(seg[i][key + "_tp"]) for i in ids], [int(seg[i][key + "_union"]) for i in ids]
                    )
            for k, x in vals.items():
                check(abs(x[0] - measures[group, k]) < 1e-9, (name, group, k))
                draws[name, group, k] = x
    result = []
    for (left, group, metric), x in draws.items():
        if left not in ("mean", "max"):
            continue
        gray = metric == "opp_D"
        for right in ("VIS", "IR"):
            delta = (x - draws[right, group, metric]) * (1 if gray else 100)
            result.append(
                dict(
                    left=left,
                    right=right,
                    subset=group,
                    metric=metric,
                    n_images=len(groups[group]),
                    unit="gray" if gray else "pp",
                    **samples(delta),
                )
            )
    save(rep / "cpu-controls-paired.csv", result)
    save(rep / "bootstrap/cpu-inputs.json", files)


if __name__ == "__main__":
    control_pairs(Path(sys.argv[1]), Path(sys.argv[2]))
