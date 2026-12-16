"""Independent CPU checks on the four deterministic inputs, separate from the GPU protocol."""

import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch

import gate_windows as gw
from gate_detection import matched_by_class, ap_samples
from gate_stats import image_mean, ratio, bootstrap
from r3_common import check, read, save, rows, sha, utc
from r3_design import BASES
from r3_eval import setup_inputs, detect, segment, msrs_regions, picture, read_pair
from r3_report import samples
from r3_stats import subsets


@torch.inference_mode()
def check_input(run, name, ds):
    check(name in BASES and ds in ("msrs", "m3fd"), (name, ds))
    started = time.time()
    path = run / "smoke/cpu-controls" / name / ds
    out = path / "fused"
    out.mkdir(exist_ok=True, parents=True)
    root, ids, src = setup_inputs(run, ds)
    print(utc(), name, ds, flush=True)
    images = []
    for k in ids:
        a, b = read_pair(root, k, "cpu")
        z = {
            "IR": a,
            "VIS": b,
            "mean": ((a * 255).round() + (b * 255).round()) / 510,
            "max": torch.maximum(a, b),
        }[name]
        p = out / (k + ".png")
        img = picture(z)
        img.save(p)
        images.append(dict(id=k, width=img.width, height=img.height, sha256=sha(p)))
    check(sorted(p.stem for p in out.glob("*.png")) == ids, "image IDs")
    save(path / "images.csv", images)
    predictions = {}
    print(utc(), name, ds, "rendered", len(ids), flush=True)
    if ds == "m3fd":
        flanks = gw.evaluate_images(path, sources=src, include_edges=False)
        check(len(flanks) == 311, "flanks")
        for second in (False, True):
            detect(run, path, second, device="cpu")
            pred = read(path / ("predictions-fcos.json" if second else "predictions.json"))
            check(sorted(pred) == ids, "prediction IDs")
            predictions["FCOS" if second else "FasterRCNN"] = pred
            print(utc(), name, "detector", second, flush=True)
    else:
        msrs_regions(path, ids)
        flanks = [x for x in rows(path / "regions.csv") if x["mask"] != "include_0"]
        segment(path, ids, device="cpu")
        seg = {r["id"]: r for r in rows(path / "segmentation.csv")}
        check(sorted(seg) == ids, "segmentation IDs")
    result = []
    for group, keys in subsets(run).items():
        if group.startswith("M3FD") != (ds == "m3fd"):
            continue
        w = bootstrap(keys)
        vals = {"opp_D": image_mean(keys, w, gw.per_image(flanks))}
        if name in ("IR", "VIS"):
            check(vals["opp_D"][0] == 0, (name, group))
        if ds == "m3fd":
            for tag, pred in predictions.items():
                ix, mat, hit = matched_by_class(pred, src, keys)["People"]
                vals[tag + "_AP50"] = ap_samples(ix, mat[:, 0], np.array(list(map(len, hit))), w)
        else:
            for target in ("person", "car"):
                vals[target + "_IoU"] = ratio(
                    w,
                    [int(seg[i][target + "_tp"]) for i in keys],
                    [int(seg[i][target + "_union"]) for i in keys],
                )
        for metric, x in vals.items():
            check(np.isfinite(x[0]), (group, metric))
            result.append(
                dict(
                    input=name,
                    subset=group,
                    metric=metric,
                    n_images=len(keys),
                    unit="gray" if metric == "opp_D" else "fraction",
                    **samples(x),
                )
            )
    save(path / "summary.csv", result)
    save(
        path / "audit.json",
        dict(
            device="cpu",
            source=sha(__file__),
            images=sha(path / "images.csv"),
            summary=sha(path / "summary.csv"),
            finished=utc(),
            seconds=time.time() - started,
        ),
    )
    print(utc(), name, ds, "OK", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    check_input(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])
