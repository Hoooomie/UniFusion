"""Read-only source audit. Uses Python 3, NumPy and Pillow. No trained model needed."""
import ast
import csv
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO / "reports" / "m3fd"
OUTPUT = REPO / "runs" / "vif_m3fd" / "r6" / "probe"
PAIRS = ROOT / "value-grid-s0"


def rows(src):
    with src.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, records):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def windows():
    def key(r):
        return r["id"], r["person"], r["flank"]
    table = rows(ROOT / "pedestrian-background-blending/all-pedestrian-flanks.csv")
    sign = {key(r): r for r in rows(ROOT / "contrast-conflict/all-scores.csv")}
    assert len(table) == len(sign) == 311
    for r in table:
        q = sign.pop(key(r))
        t, b = [ast.literal_eval(r[k]) for k in ("torso", "background")]
        p, s = sorted([t, b])
        assert p[1::2] == s[1::2] and p[2] <= s[0]
        assert abs((s[0]+s[2]-p[0]-p[2]) / 2 - float(q["distance"])) < 1e-8
        yield dict(id=r["id"], person=r["person"], side=r["flank"], torso=t, background=b,
                   ir=float(q["ir"]), vis=float(q["vis"]), distance=float(q["distance"]),
                   lo=s[0]-p[2]+1, hi=s[2]-p[0]-1)
    assert not sign


def source(scene, tags=("IR", "VIS")):
    # Intensities are in 8-bit units. No resizing or image export.
    data = []
    for tag in tags:
        with Image.open(PAIRS / "images" / f"{scene}-{tag}.png") as im:
            assert im.mode == "RGB"
            data.append(np.asarray(im, dtype=float) @ np.array([0.299, 0.587, 0.114]))
    return np.stack(data)


def strip(src, x0, y0, x1, y1, k):
    m = k // 2
    assert x0 >= m and y0 >= m and y1+m <= src.shape[1] and x1+m <= src.shape[2]
    section = src[:, y0-m:y1+m, x0-m:x1+m]
    return np.lib.stride_tricks.sliding_window_view(section, (k, k), axis=(-2, -1)).mean((-2, -1))


def weights(di, dv):
    return np.clip((np.minimum(np.abs(di), np.abs(dv))-5)/15, 0, 1) * (di*dv < 0)


def audit(src, f, r, k):
    # Each flank has its own strip spanning both annotated rectangles and the gap.
    a, b = sorted([f["torso"], f["background"]])
    x0, y0, _, y1 = a
    x1 = b[2]
    s = strip(src, x0, y0, x1, y1, k)
    di, dv = s[:, :, r:] - s[:, :, :-r]
    w = weights(di, dv)
    yy, xx = np.mgrid[y0:y1, x0:x1-r]
    direct = (xx < a[2]) & (xx+r >= b[0])
    m = k//2
    def inside(rect):
        x, y, u, v = rect
        return (xx >= x+m) & (xx+r < u-m) & (yy >= y+m) & (yy < v-m)
    torso, bg = inside(f["torso"]), inside(f["background"])
    assert not ((torso | bg) & direct).any()
    assert direct.any() == (f["lo"] <= r <= f["hi"])
    # For each modality, divide net change by total variation along the entire path.
    steps = np.lib.stride_tricks.sliding_window_view(np.diff(s, axis=-1), r, axis=-1)
    tv = np.abs(steps).sum(-1)
    reversal = (np.abs(np.stack([di, dv])) < 0.5 * tv).any(0)
    # How much normalized absolute gradient mass is at the same location?
    hist = np.abs(steps) / np.maximum(tv[..., None], 1e-10)
    overlap = np.minimum(hist[0], hist[1]).sum(-1)
    return dict(id=f["id"], person=f["person"], side=f["side"], radius=r, smooth=k,
                candidate_count=w.size, positive_count=int((w > 1e-8).sum()), weight=w.sum(),
                direct=w[direct].sum(), same_torso=w[torso].sum(), same_background=w[bg].sum(),
                tv_reversal=w[reversal].sum(), overlap_lt_25=w[overlap < .25].sum())


def main():
    all_rows = list(windows())
    opp = [f for f in all_rows if f["ir"]*f["vis"] < 0]
    assert len(opp) == 199
    print(f"{len(all_rows)} windows, {len(opp)} opposite")
    reach = []
    for group, fs in [("all", all_rows), ("opposite", opp)]:
        for r in (2, 4, 8, 16, 32):
            reach.append(dict(group=group, windows=len(fs), radius=r,
                              reachable=sum(f["lo"] <= r <= f["hi"] for f in fs),
                              center_distance_gt_radius=sum(f["distance"] > r for f in fs)))
    write("reach.csv", reach)
    specs = [(2, 3), (4, 3), (8, 5), (16, 5), (32, 5)]
    details, samples = [], []
    for scene in rows(PAIRS / "examples.csv"):
        idx = scene["id"]
        src = source(idx)
        assert src.shape[1:] == (int(scene["height"]), int(scene["width"]))
        for f in opp:
            if f["id"] == idx:
                for r, k in specs:
                    details.append(audit(src, f, r, k))
        if idx == "01301":
            archived = source(idx, ("IR", "VIS", "A11"))
            for x in (275, 277, 301):
                s = strip(archived, x, 165, x+17, 166, 5)[:, 0]
                a, b = s[:, 0], s[:, -1]
                di, dv, df = b-a
                samples.append(dict(scene=idx, x_from=x, x_to=x+16, y=165, ir_from=a[0],
                                    ir_to=b[0], vis_from=a[1], vis_to=b[1], di=di, dv=dv,
                                    weight=weights(di, dv), A11_difference=df,
                                    A11_hinge_gray=max(0, min(abs(di),abs(dv))-np.sign(dv)*df)))
    aggregate = []
    for rset in ([2], [4], [8], [16], [32], [8, 16, 32]):
        subset = [row for row in details if row["radius"] in rset]
        total = sum(row["weight"] for row in subset)
        out = dict(radii="+".join(map(str, rset)), scenes=len({row["id"] for row in subset}),
                   windows=len({(row["id"],row["person"],row["side"]) for row in subset}),
                   total_weight=round(total, 3))
        for metric in ("direct", "same_torso", "same_background", "tv_reversal", "overlap_lt_25"):
            out[metric+"_pct"] = round(100 * sum(row[metric] for row in subset) / total, 3)
        aggregate.append(out)
    write("per_flank.csv", details)
    write("summary.csv", aggregate)
    write("examples.csv", samples)
    for row in aggregate + samples:
        print(row)


if __name__ == "__main__":
    main()
