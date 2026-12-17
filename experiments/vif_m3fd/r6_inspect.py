"""Quantify class-boundary alignment on independent MSRS labels, without training access."""

from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from PIL import Image
import cv2
from r6_common import DEV, read, save, P
from r6_pairs import load_rel, adapt, subsets
from r6_geometry import luminance
from r6_review import boundary
from scipy.ndimage import distance_transform_edt


def labels(v, gt):
    y, x = np.rint(v).astype(int).T
    return gt[y.clip(0, 127), x.clip(0, 127)]


def audit_pairs(run):
    out = run / "inspect"
    summary = []
    points = []
    for key in read(DEV.parent / "development.json")["check"]:
        gt = np.array(Image.open(DEV / "Segmentation_labels" / (key + ".png")))
        mask = boundary(gt)
        z = load_rel(run, key, "dev")
        ir, vis = [luminance(DEV / b / (key + ".png")) for b in ("ir", "vi")]
        for arm in [*P, "P4R", "P4S"]:
            marked = np.zeros_like(mask)
            metrics = []
            for r in (0, 128, 256, 352):
                for c in range(0, 640, 128):
                    a = adapt(z, r, c, 0, arm)
                    g = gt[r : r + 128, c : c + 128]
                    i, v = [x[r : r + 128, c : c + 128] for x in (ir, vis)]
                    if arm == "P1":
                        for radius in (8, 16, 32):
                            rr, cc = np.where(a["band"][0] > 0)
                            mid = np.c_[rr, cc]
                            for offset in ([0, radius // 2], [radius // 2, 0]):
                                inside = (
                                    (mid - offset >= 2) & (mid + offset < 126)
                                ).all(1)
                                x, y = mid[inside] - offset, mid[inside] + offset
                                diff = lambda im: (
                                    cv2.blur(im, (5, 5))[tuple(x.T)]
                                    - cv2.blur(im, (5, 5))[tuple(y.T)]
                                )
                                ii, vv = diff(i), diff(v)
                                good = (ii * vv < 0) & (
                                    np.minimum(abs(ii), abs(vv)) > 5
                                )
                                if not good.any():
                                    continue
                                x, y = x[good], y[good]
                                w = np.clip(
                                    (np.minimum(abs(ii[good]), abs(vv[good])) - 5) / 15,
                                    0,
                                    1,
                                )
                                def stable(pt):
                                    off=np.moveaxis(np.mgrid[-2:3,-2:3],0,-1).reshape(-1,2)
                                    patch=g[tuple((pt[:,None]+off).transpose(2,0,1))]
                                    return ((patch==patch[:,12,None]).mean(1)>=.8)&(patch[:,12]!=255)
                                metrics.append((x, y, w, stable(x)&stable(y), (r, c)))
                        continue
                    pos, ipos, coef, lens, q = a["rel"]
                    loc = np.stack(np.unravel_index(pos, (128, 128)), 1)
                    j = 0
                    for n, weight in zip(lens, q):
                        sl = slice(j, j + n)
                        j += n
                        coeff = coef[sl]
                        ii = i.ravel()[ipos[sl]] @ coeff
                        vv = v.ravel()[pos[sl]] @ coeff
                        if ii * vv >= 0 or min(abs(ii), abs(vv)) <= 5:
                            continue
                        x, y = [
                            np.maximum(coeff * sign, 0) @ loc[sl] for sign in (1, -1)
                        ]
                        purity = []
                        for sign in (1, -1):
                            hist = np.bincount(
                                g.ravel()[pos[sl]], weights=np.maximum(coeff * sign, 0)
                            )
                            purity.append(hist.max() >= 0.8 and hist.argmax() != 255)
                        metrics.append(
                            (
                                x[None],
                                y[None],
                                [
                                    weight
                                    * np.clip((min(abs(ii), abs(vv)) - 5) / 15, 0, 1)
                                ],
                                [all(purity)],
                                (r, c),
                            )
                        )
            count = 0
            total = 0.0
            corr = 0.0
            distance = 0.0
            ok_n = 0
            for record in metrics:
                x, y, w, pure, (r, c) = record
                g = gt[r : r + 128, c : c + 128]
                line = (
                    np.rint(
                        x[:, None]
                        + (y - x)[:, None] * np.linspace(0, 1, 65)[None, :, None]
                    )
                    .astype(int)
                    .clip(0, 127)
                )
                seq = g[line[:, :, 0], line[:, :, 1]]
                ok = (
                    ((np.diff(seq, axis=1) != 0).sum(1) == 1)
                    & (seq != 255).all(1)
                    & np.asarray(pure, dtype=bool)
                )
                total += sum(w)
                corr += np.sum(ok * w)
                count += len(x)
                ok_n += sum(ok)
                distance += np.sum(np.linalg.norm(x - y, axis=1) * w)
                change = (np.diff(seq, axis=1) != 0).argmax(1)
                yy, xx = line[np.arange(len(seq)), change][ok].T
                marked[r + yy, c + xx] = True
            near = (
                (distance_transform_edt(~marked) <= 4) & mask
                if marked.any()
                else np.zeros_like(mask)
            )
            points.append(
                dict(
                    arm=arm,
                    id=key,
                    valid=count,
                    correct=int(ok_n),
                    weight=total,
                    weighted_correct=corr,
                    weighted_distance=distance,
                    boundary=int(mask.sum()),
                    covered=int(near.sum()),
                )
            )
    for arm in [*P, "P4R", "P4S"]:

        def total(k):
            return sum(row[k] for row in points if row["arm"] == arm)

        summary.append(
            dict(
                arm=arm,
                segments=total("valid"),
                class_pair=total("correct") / max(total("valid"), 1),
                weighted_pair=total("weighted_correct") / max(total("weight"), 1e-9),
                distance=total("weighted_distance") / max(total("weight"), 1e-9),
                coverage=total("covered") / max(1, total("boundary")),
            )
        )
    save(out / "by_image.csv", points)
    save(out / "comparisons.csv", summary)
    save(
        out / "ready.json",
        dict(
            dev=21,
            method="one class transition along the segment between support centroids, 4px reverse coverage",
        ),
    )


if __name__ == "__main__":
    audit_pairs(Path(sys.argv[1]))
