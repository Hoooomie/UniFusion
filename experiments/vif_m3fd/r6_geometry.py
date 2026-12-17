"""Offline dual-source watershed, unsigned contour matching and frozen local supports."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, time
import numpy as np
import cv2
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from skimage.segmentation import watershed
from r6_common import ROOT, DEV, SPLIT, read, save, sha, check, utc
from r4_data import pairs

COS = np.cos(np.deg2rad(25))


def luminance(path):
    return cv2.imread(str(path)).astype("f") @ np.array([0.114, 0.587, 0.299], "f")


def contours(y):
    h, w = y.shape
    best = np.zeros_like(y)
    nx = np.zeros_like(y)
    ny = np.zeros_like(y)
    for s in [1, 2, 4]:
        blur = cv2.GaussianBlur(y, (0, 0), s)
        a, b = [cv2.Sobel(blur, -1, i, 1 - i, scale=s / 8) for i in (1, 0)]
        mag = cv2.magnitude(a, b)
        sel = mag > best
        nx = np.where(sel, a, nx)
        ny = np.where(sel, b, ny)
        best = np.maximum(mag, best)
    avg = lambda x: cv2.GaussianBlur(x, (9, 9), 2)
    xx, xy, yy = avg(nx * nx), avg(nx * ny), avg(ny * ny)
    coh = cv2.magnitude(xx - yy, 2 * xy) / (xx + yy + 1e-6)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    nx, ny = np.cos(angle), np.sin(angle)
    gy, gx = np.indices(y.shape, dtype="f")

    def shift(r):
        return cv2.remap(best, gx + r * nx, gy + r * ny, cv2.INTER_LINEAR)

    noise = cv2.blur(abs(y - cv2.GaussianBlur(y, (5, 5), 1)), (15, 15))
    floor = np.maximum(max(2.0, np.percentile(best, 72)), 1.5 * noise)
    use = (best >= floor) & (best > shift(1)) & (best >= shift(-1)) & (coh > 0.42)
    use[:14] = use[-14:] = False
    use[:, :14] = use[:, -14:] = False
    r, c = np.where(use)
    # Compact low-gradient markers, one seed per 16 px tile, plus isolated minima.
    th, tw = h // 16, w // 16
    windows = (
        best[: th * 16, : tw * 16]
        .reshape(th, 16, tw, 16)
        .transpose(0, 2, 1, 3)
        .reshape(th, tw, -1)
    )
    iy, ix = np.indices((th, tw))
    m = windows.argmin(2)
    seeds = np.zeros_like(y, dtype="i")
    seeds[iy * 16 + m // 16, ix * 16 + m % 16] = np.arange(1, th * tw + 1).reshape(
        th, tw
    )
    regions = watershed(best, seeds, connectivity=1)
    return np.stack((r, c), 1), np.stack((ny[r, c], nx[r, c]), 1), regions, best, floor


def adjacent(x, n, labels):
    a, b = [np.rint(x + v * n).astype(int) for v in (-2, 2)]
    return np.stack([labels[tuple(p.T)] for p in (a, b)], 1)


def match(x, n, y, m):
    if min(len(x), len(y)) == 0:
        return np.zeros(len(x), bool), np.zeros_like(x)

    def nearest(x, n, y, m):
        d, j = cKDTree(y).query(x, k=10, distance_upper_bound=3.5)
        j = j.clip(max=len(y) - 1)
        across = ((y[j] - x[:, None]) * n[:, None]).sum(2)
        along = abs(((y[j] - x[:, None]) * n[:, None, ::-1] * [1, -1]).sum(2))
        parallel = abs((m[j] * n[:, None]).sum(2))
        cost = np.where(
            (parallel >= COS) & (along <= 1.25) & (abs(across) <= 3.01) & (d < 3.5),
            d + 2 * (1 - parallel),
            100.0,
        )
        k = cost.argmin(1)
        a = np.arange(len(x))
        # Distinguish neighboring samples of a line from two competing lines.
        alt = np.where(abs(across - across[a, k, None]) > 1.75, cost, 100.0).min(1)
        return j[a, k], (cost[a, k] < 90) & (alt - cost[a, k] > 0.4)

    j, ok = nearest(x, n, y, m)
    rev, back = nearest(y, m, x, n)
    return ok & back[j] & (rev[j] == np.arange(len(x))), y[j] - x


def represent(x, n, reg, strength):
    # Restart on region, normal bin or tangent interval change. Split disconnected arcs.
    if not len(x):
        return np.empty(0, int)
    normal = np.rint(np.arctan2(n[:, 0], n[:, 1]) / (np.pi / 6)).astype(int) % 6
    tangent = np.stack([np.cos(normal * np.pi / 6), -np.sin(normal * np.pi / 6)], 1)
    t = (x * tangent).sum(1)
    bins = (t // 8).astype(int)
    a, b = np.sort(reg, axis=1).T
    order = np.lexsort((t, bins, normal, b, a))
    boundary = (
        (np.diff(a[order]) != 0)
        | (np.diff(b[order]) != 0)
        | (np.diff(bins[order]) != 0)
        | (np.diff(normal[order]) != 0)
        | (np.sum(np.diff(x[order], axis=0) ** 2, 1) > 10)
    )
    group = np.r_[0, boundary.cumsum()]
    sort = np.lexsort((-strength[order], group))
    return order[sort[np.r_[True, np.diff(group[sort]) != 0]]]


def build(ir, vis):
    h, w = ir.shape
    x, n, lab, gv, fv = contours(vis)
    y, m, ilab, gi, fi = contours(ir)
    counts = Counter(vis_nms=len(x), ir_nms=len(y))
    ok, delta = match(x, n, y, m)
    counts["ambiguous_or_unmatched"] = int((~ok).sum())
    all_rows = []
    for origin, veclist, shift, active, labels, other, mag, kind in [
        (x, n, delta, ok, lab, ilab, gv, 0),
        (y, m, np.zeros_like(y), np.ones(len(y), bool), ilab, lab, gi, 2),
    ]:
        if not len(origin):
            continue
        if kind == 2:
            # No visible edge nearby, including a wider misalignment exclusion zone.
            no_edge = cv2.dilate(gv, np.ones((13, 13), np.uint8))[tuple(origin.T)] < 2.5
            active &= no_edge
        reg = adjacent(origin, veclist, labels)
        good = reg[:, 0] != reg[:, 1]
        if kind == 2:
            good &= active
        candidates = np.flatnonzero(good)
        ids = candidates[
            represent(
                origin[candidates],
                veclist[candidates],
                reg[candidates],
                mag[tuple(origin[candidates].T)],
            )
        ]
        counts["segments"] += len(ids)
        p = origin[ids]
        v = veclist[ids]
        d = shift[ids].copy()
        aligned = active[ids]
        d[~aligned] = 0
        reg = reg[ids]
        rIR = adjacent(p + d, v, other)

        # Compressed A->B sequence, reject crossings and branching in the core.
        def valid_path(coords, direction, regions, r):
            line = np.rint(
                coords[:, None] + direction[:, None] * np.arange(-3, 4)[None, :, None]
            ).astype(int)
            vals = regions[line[:, :, 0], line[:, :, 1]]
            cont = (np.diff(vals, axis=1) != 0).sum(1) == 1
            for t in [-2, 2]:
                pt = coords + t * direction[:, ::-1] * [1, -1]
                cont &= (adjacent(pt, direction, regions) == r).all(1)
            return cont

        primary = valid_path(p, v, labels, reg)
        aligned &= (
            valid_path(p + d, v, other, rIR) & (rIR[:, 0] != rIR[:, 1])
            if not kind
            else True
        )
        counts["junction_or_multiple"] += int((~primary).sum())
        areas = np.bincount(labels.ravel())
        for ix in np.flatnonzero(primary):
            tp = kind if aligned[ix] else 1
            center = p[ix]
            offset = d[ix] if tp == 0 else np.zeros(2, int)
            row = support(
                center, v[ix], offset, labels, other, reg[ix], rIR[ix], gv, gi, tp
            )
            if row is None:
                counts["too_thin"] += 1
                continue
            radius, pix, weights = row
            coords = pix + offset
            a, b = ir[tuple(coords.T)], vis[tuple(pix.T)]
            counts[["matched", "geometry_only", "ir_only"][tp]] += 1
            all_rows.append(
                (
                    center,
                    v[ix],
                    offset,
                    tp,
                    reg[ix],
                    areas[reg[ix]],
                    radius,
                    pix,
                    weights,
                    [a @ weights, b @ weights, np.mean(a), np.mean(b)],
                )
            )
    return serialize(all_rows, lab, counts)


GRID = np.stack(np.mgrid[-12:13, -12:13], axis=-1).reshape(-1, 2)
DIST = (GRID**2).sum(1)


def support(pt, n, d, labels, other, r, ir, gv, gi, kind):
    # Tangential strip inside the first contiguous patch on either side.
    along = GRID @ n
    across = GRID @ (n[::-1] * [1, -1])
    use = (abs(across) <= 4) & (abs(along) >= 1.5) & (DIST <= 144)
    points = pt + GRID[use]
    side = (along[use] > 0).astype(int)
    valid = labels[tuple(points.T)] == r[side]
    if kind == 0:
        valid &= other[tuple((points + d).T)] == ir[side]
    for radius in (3, 6, 12):
        mask = valid & (DIST[use] <= radius**2)
        if not all((mask & (side == s)).sum() >= 4 for s in (0, 1)):
            continue
        loc = points[mask]
        # Restrict each pool to the connected component closest to the boundary.
        keep = []
        for s in (0, 1):
            a = loc[side[mask] == s]
            bitmap = np.zeros((25, 25), "uint8")
            bitmap[tuple((a - pt + 12).T)] = 1
            _, cc = cv2.connectedComponents(bitmap, connectivity=8)
            codes = cc[tuple((a - pt + 12).T)]
            keep.append(a[codes == codes[((a - pt) ** 2).sum(1).argmin()]])
        if min(map(len, keep)) < 4:
            continue
        pts = np.concatenate(keep)
        strength = gv[tuple(pts.T)] + gi[tuple((pts + d).T)]
        z = 1 / ((1 + strength / 10) * (1 + ((pts - pt) ** 2).sum(1) / 36))
        a, b = np.split(z, [len(keep[0])])
        return radius, pts, np.r_[a / a.sum(), -b / b.sum()].astype("f")
    return None


def serialize(rows, lab, counts):
    h, w = lab.shape
    arrays = dict(shape=np.array([h, w]))
    for i, (k, size, dtype) in enumerate(
        [
            ("p", 2, "i"),
            ("n", 2, "f"),
            ("d", 2, "i"),
            ("kind", 1, "i"),
            ("reg", 2, "i"),
            ("area", 2, "i"),
            ("radius", 1, "i"),
            ("features", 4, "f"),
        ]
    ):
        arrays[k] = np.array([r[i if i < 7 else 9] for r in rows], dtype=dtype).reshape(
            -1, size
        )
    for k in ("kind", "radius"):
        arrays[k] = arrays[k].ravel()
    pix = [r[7] for r in rows]
    arrays["pix"] = np.vstack(pix).astype("i") if rows else np.zeros((0, 2), "i")
    arrays["coef"] = np.concatenate([r[8] for r in rows]) if rows else np.empty(0, "f")
    arrays["ptr"] = np.r_[0, np.cumsum(list(map(len, pix)), dtype="i")]
    ids = np.unique(arrays["reg"][arrays["kind"] == 0])
    boxes = find_objects(lab)
    rings = []
    valid = []
    for k in ids:
        (sy, sx) = boxes[k - 1]
        if (
            sy.start < 2
            or sx.start < 2
            or sy.stop > h - 2
            or sx.stop > w - 2
            or max(sy.stop - sy.start, sx.stop - sx.start) > 124
        ):
            continue
        oy, ox = sy.start - 2, sx.start - 2
        mask = (lab[oy : sy.stop + 2, ox : sx.stop + 2] == k).astype("uint8")
        rim = cv2.dilate(mask, np.ones((5, 5), "uint8")) - mask
        rings.append(np.argwhere(rim) + [oy, ox])
        valid.append(k)
    arrays["ring"] = np.vstack(rings).astype("i") if rings else np.zeros((0, 2), "i")
    arrays["rkey"] = np.array(valid, "i")
    arrays["rptr"] = np.r_[0, np.cumsum(list(map(len, rings)), dtype="i")]
    return arrays, counts


def inputs(group):
    if group == "train":
        return {
            k: tuple(ROOT / "data/M3FD/train" / b / (k + ".png") for b in ("ir", "vi"))
            for k in read(SPLIT)["train"]
        }
    if group == "dev":
        return {
            k: tuple(DEV / b / (k + ".png") for b in ("ir", "vi"))
            for k in sorted(p.stem for p in (DEV / "ir").glob("*.png"))
        }
    return pairs(group)


def cache_one(item):
    group, k, paths, root, signature = item
    cv2.setNumThreads(1)
    f = root / group / (k + ".npz")
    meta = f.with_suffix(".json")
    if meta.is_file() and f.is_file():
        row = read(meta)
        check(row["version"] == signature and sha(f) == row["sha256"], f)
        return row
    start = time.monotonic()
    arrays, counts = build(*map(luminance, paths))
    tmp = f.with_suffix(".partial")
    with tmp.open("wb") as fp:
        np.savez(fp, **arrays)
    tmp.replace(f)
    row = dict(
        group=group,
        id=k,
        seconds=time.monotonic() - start,
        version=signature,
        sha256=sha(f),
        ir=sha(paths[0]),
        vis=sha(paths[1]),
        **counts,
    )
    save(meta, row)
    return row


def cache(run, workers):
    start = time.monotonic()
    root = run / "cache/rel"
    ver = sha(Path(__file__))
    tasks = []
    for group in ["dev", "train", "M3FD", "MSRS"]:
        (root / group).mkdir(exist_ok=True, parents=True)
        tasks.extend((group, k, paths, root, ver) for k, paths in inputs(group).items())
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(cache_one, tasks):
            records.append(row)
            if len(records) % 100 == 0:
                print(utc(), len(records), row, flush=True)
    save(root / "index.csv", records)
    save(
        root / "ready.json",
        dict(
            n=len(records),
            seconds=time.monotonic() - start,
            version=ver,
            index=sha(root / "index.csv"),
        ),
    )


if __name__ == "__main__":
    cache(Path(sys.argv[1]), int(sys.argv[2]))
