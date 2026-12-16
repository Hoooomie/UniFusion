"""Audit deterministic targets, not model gradients. No training or image writes."""
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from contrast_paths import OUTPUT, PAIRS, rows, weights, windows, write


def local_mean(image, k=5):
    """Average over real pixels only, as in polarity.smooth."""
    h, w = image.shape
    d = k // 2
    ii = np.pad(image.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    y, x = np.arange(h)[:, None], np.arange(w)[None, :]
    a, b = np.maximum(0, y - d), np.minimum(h, y + d + 1)
    c, e = np.maximum(0, x - d), np.minimum(w, x + d + 1)
    return (ii[b, e] - ii[b, c] - ii[a, e] + ii[a, c]) / ((b - a) * (e - c))


def audit(scene):
    def rgb(tag):
        with Image.open(PAIRS / "images" / f"{scene}-{tag}.png") as im:
            return np.asarray(im.convert("RGB"), dtype=np.float64)

    ir, vis = rgb("IR"), rgb("VIS")
    raw = [ir, vis, np.maximum(ir, vis)]
    smoothed = [local_mean(z @ [0.299, 0.587, 0.114]) for z in raw]
    if scene == "01301":
        f = local_mean(rgb("A11") @ [0.299, 0.587, 0.114])
        profiles = [[round(float(x), 6) for x in line[165]] for line in [*smoothed, f]]
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "trace.js").write_bytes(("const profiles = " + json.dumps(profiles) + ";\n").encode("utf8"))
    for radius in [8, 16, 32]:
        for axis in [0, 1]:
            i, v, d = [z[radius:] - z[:-radius] for z in
                       (a if axis == 0 else a.T for a in smoothed)]
            w = weights(i, v)
            aligned = np.sign(v) * d
            floor = np.minimum(abs(i), abs(v))
            h = np.maximum(0, floor - aligned)
            # Source files are 8 bit. Keep numerical ties, threshold for roundoff only.
            assert np.all(np.maximum(0, floor - np.sign(v)*v) * w < 1e-7)
            yield dict(scene=scene, radius=radius, axis="y" if axis == 0 else "x",
                       weight=w.sum(), reverse=w[aligned < -1e-7].sum(),
                       fail=w[h > 1e-7].sum(), shortfall=(w*h).sum())


def side_test():
    def sign(i, v):
        return "opposite" if i*v < 0 else ("same" if i*v > 0 else "tie")
    groups = defaultdict(dict)
    for item in windows():
        groups[item["id"], item["person"]][item["side"]] = (item["ir"], item["vis"])
    both = []
    for (scene, person), g in groups.items():
        if len(g) != 2:
            continue
        (il, vl), (ir, vr) = g["left"], g["right"]
        mi, mv = (il + ir) / 2, (vl + vr) / 2
        both.append(dict(scene=scene, person=person, ir_l=il, vis_l=vl, ir_r=ir, vis_r=vr,
                         left=sign(il, vl), right=sign(ir, vr), mean_ir=mi, mean_vis=mv,
                         pooled=sign(mi, mv), min_strength=min(map(abs, (il, vl, ir, vr)))))
    write("two_sides.csv", both)
    for cut in [0, 5, 10]:
        keep = [r for r in both if r["min_strength"] > cut]
        diff = [r for r in keep if r["left"] != r["right"]]
        print("both sides stronger than", cut, len(diff), "/", len(keep),
              "mixed cases after pooling", Counter(r["pooled"] for r in diff))


def main():
    a = np.arange(72).reshape(9, 8)
    assert np.isclose(local_mean(a)[0, 0], a[:3, :3].mean())
    assert np.isclose(local_mean(a)[4, 4], a[2:7, 2:7].mean())
    side_test()
    data = [row for scene in rows(PAIRS / "examples.csv") for row in audit(scene["id"])]
    write("target_by_axis.csv", data)
    parts = []
    for key, choices in [("scene", sorted({r["scene"] for r in data})),
                         ("radius", [8, 16, 32]), ("all", ["all"])]:
        for value in choices:
            sub = [r for r in data if key == "all" or r[key] == value]
            def total(col):
                return sum(r[col] for r in sub)
            z = total("weight")
            assert 0 <= total("reverse") <= total("fail") <= z
            row = dict(group=key, value=value, weight=z,
                       reverse_pct=total("reverse") / z * 100,
                       short_of_margin_pct=total("fail") / z * 100,
                       mean_hinge_8bit=total("shortfall") / z)
            parts.append(row)
            print(row)
    write("target_summary.csv", parts)


if __name__ == "__main__":
    main()
