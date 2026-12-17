"""Independent class-boundary diagnostics. Human labels stay blank for blind review."""

from pathlib import Path
import csv, sys, hashlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import cv2
from r6_common import DEV, read, save, cell, utc, check
from r6_pairs import load_rel
from r6_geometry import luminance


def boundary(gt):
    result = np.zeros_like(gt, bool)
    for axis in (0, 1):
        r = np.roll(gt, 1, axis)
        sel = (r != gt) & (r != 255) & (gt != 255)
        sel[(slice(None), 0) if axis else (0, slice(None))] = False
        result |= sel | np.roll(sel, -1, axis)
    return result


def describe(z, gt, fused):
    y = gt.shape
    edge = boundary(gt)
    marked = np.zeros_like(edge)
    rec = []
    for i in np.flatnonzero(z["kind"] == 0):
        r, c = z["p"][i]
        sl = slice(*z["ptr"][i : i + 2])
        pix = z["pix"][sl]
        weights = z["coef"][sl]
        values = gt[tuple(pix.T)]
        ii, v = z["features"][i, :2]
        m = min(abs(ii), abs(v))
        w = float(np.clip((m - 5) / 15, 0, 1)) if ii * v < 0 else 0.0
        f = fused[tuple(pix.T)] @ weights
        sides = []
        for sign in (1, -1):
            counts = np.bincount(values, weights=np.maximum(sign * weights, 0))
            sides.append(
                int(counts.argmax())
                if counts.max() >= 0.8 and counts.argmax() != 255
                else -1
            )
        resolved = min(sides) >= 0
        ok = (
            resolved
            and sides[0] != sides[1]
            and bool(edge[r - 2 : r + 3, c - 2 : c + 3].any())
        )
        if ok:
            marked[r, c] = True
        rec.append(
            dict(
                index=int(i),
                r=int(r),
                c=int(c),
                side1=sides[0],
                side2=sides[1],
                resolved=resolved,
                correct=ok,
                weight=w,
                hinge=float(w * max(0, m - np.sign(v) * f)),
                length_weight=1,
            )
        )
    dist = distance_transform_edt(~marked) if marked.any() else np.full(y, np.inf)
    stats = {}
    for label, id_ in [("all", None), ("person", 2), ("car", 1)]:
        mask = edge if id_ is None else edge & (gt == id_)
        stats[label] = int(mask.sum())
        stats[label + "_hit"] = int((mask & (dist <= 4)).sum())
    return rec, stats


def review(run):
    import torch
    from r6_train import make_model
    import compare

    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    out = run / "review"
    out.mkdir(exist_ok=True, parents=True)
    m = make_model(cell("P4")).eval()
    groups = read(DEV.parent / "development.json")
    records = []
    by_image = []
    for split in ("check", "fit"):
        for k in groups[split]:
            paths = [DEV / b / (k + ".png") for b in ("ir", "vi")]
            z = load_rel(run, k, "dev")
            with torch.no_grad():
                inputs = compare.load_external_pair(paths)
                f = (
                    m.predict(inputs["A"][None], inputs["B"][None])[0]
                    .permute(1, 2, 0)
                    .numpy()
                )
            gt = np.array(Image.open(DEV / "Segmentation_labels" / (k + ".png")))
            rec, stats = describe(
                z, gt, (f @ np.array([0.299, 0.587, 0.114], "f")) * 255
            )
            records.extend(dict(id=k, split=split, **r) for r in rec)
            by_image.append(dict(id=k, split=split, **stats))
        print(utc(), split, len(records), flush=True)
    save(out / "segments.csv", records)
    save(out / "coverage.csv", by_image)
    export_samples(run, records, by_image)


def export_samples(run, records, by_image):
    out = run / "review"
    previous = {}
    if (out / "blind.csv").exists():
        with (out / "blind.csv").open() as f:
            previous = {r["code"]: r for r in csv.DictReader(f)}
    blind = []
    key = []
    summary = []
    rng = np.random.default_rng(600)
    for split in ("check", "fit"):
        sample = [r for r in records if r["split"] == split]
        for method in ["random", "weight", "hinge"]:
            weights = np.array(
                [1 if method == "random" else x[method] for x in sample], dtype=float
            )
            if weights.sum() == 0:
                continue
            summary.append(
                dict(
                    split=split,
                    method=method,
                    segments=len(sample),
                    resolved=float(
                        np.average([r["resolved"] for r in sample], weights=weights)
                    ),
                    correct=float(
                        np.average([r["correct"] for r in sample], weights=weights)
                    ),
                )
            )
            if split == "fit":
                continue
            for label, num in [("any", None), ("person", 2), ("car", 1)]:
                w = weights * np.array(
                    [num is None or num in (x["side1"], x["side2"]) for x in sample]
                )
                # Keep the check set and its statistics independent. Top up
                # sparse review strata only, with a separate deterministic RNG.
                chosen = []
                if w.sum():
                    chosen = [
                        sample[idx]
                        for idx in rng.choice(
                            len(w),
                            min(50, np.count_nonzero(w)),
                            replace=False,
                            p=w / w.sum(),
                        )
                    ]
                if len(chosen) < 50:
                    pool = [
                        r
                        for r in records
                        if r["split"] == "fit"
                        and (num is None or num in (r["side1"], r["side2"]))
                    ]
                    v = np.array(
                        [1 if method == "random" else x[method] for x in pool], float
                    )
                    if v.sum():
                        top = np.random.default_rng(601).choice(
                            len(v),
                            min(50 - len(chosen), np.count_nonzero(v)),
                            replace=False,
                            p=v / v.sum(),
                        )
                        chosen.extend(pool[idx] for idx in top)
                for r in chosen:
                    k = r["id"]
                    tag = hashlib.sha256(
                        f"{method}/{label}/{k}/{r['index']}".encode()
                    ).hexdigest()[:14]
                    z = load_rel(run, k, "dev")
                    j = r["index"]
                    sl = slice(*z["ptr"][j : j + 2])
                    img = Image.new("RGB", (192, 96))
                    for i, band in enumerate(("ir", "vi")):
                        dy, dx = z["d"][j] if i == 0 else (0, 0)
                        x0, y0 = r["c"] + dx - 48, r["r"] + dy - 48
                        with Image.open(DEV / band / (k + ".png")) as src:
                            crop = src.convert("RGB").crop((x0, y0, x0 + 96, y0 + 96))
                        draw = ImageDraw.Draw(crop)
                        for (a, b), q in zip(z["pix"][sl], z["coef"][sl]):
                            draw.point(
                                (b + dx - x0, a + dy - y0),
                                fill="cyan" if q > 0 else "orange",
                            )
                        img.paste(crop, (96 * i, 0))
                    img.resize((576, 288), Image.Resampling.NEAREST).save(
                        out / (tag + ".png")
                    )
                    blind.append(
                        previous.get(
                            tag, dict(code=tag, reviewer1="", reviewer2="", notes="")
                        )
                    )
                    key.append(dict(code=tag, method=method, group=label, **r))
    check(not (previous.keys() - {r["code"] for r in blind}), "unexpected blind rows")
    save(out / "blind.csv", sorted(blind, key=lambda x: x["code"]))
    save(out / "key.csv", key)
    save(out / "summary.csv", summary)
    save(
        out / "ready.json",
        dict(
            segments=len(records),
            samples=len(blind),
            supplemental_fit=sum(r["split"] == "fit" for r in key),
            coverage={
                k: sum(row[k] for row in by_image if row["split"] == "check")
                for k in by_image[0]
                if k not in ("id", "split")
            },
        ),
    )


if __name__ == "__main__":
    review(Path(sys.argv[1]))
