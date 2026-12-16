"""Build a single source-only M3FD flank table and score arbitrary RGB predictions."""

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

from project import paths as assets

import cv2
import numpy as np
from PIL import Image
from run_gate import OUT, ROOT, SPLIT

DATA = assets.M3FD
REF = ROOT / "reports/m3fd"
IDS = json.loads(SPLIT.read_text())["test"]
FILTERED = {
    c["test"]
    for c in json.loads((REF / "ablations/bilevel-ablation-2000/near-duplicate-screen.json").read_text())[
        "candidates"
    ]
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(rows, key="id"):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def gray(path):
    with Image.open(path) as f:
        return np.asarray(f.convert("L"), dtype=np.float32)


def rect(x0, y0, x1, y1, w, h):
    return [round(v) for v in (max(0, x0), max(0, y0), min(w, x1), min(h, y1))]


def region(x, box):
    a, b, c, d = box
    return x[b:d, a:c]


def excluded(shape, objects):
    out = np.zeros(shape, dtype=bool)
    for _, box in objects:
        region(out, rect(*box, *shape[::-1]))[:] = True
    return out


def read_boxes(scene, shape):
    xml = ET.parse(DATA / "labels" / (scene + ".xml"))
    if tuple(int(xml.findtext("size/" + k)) for k in ("height", "width")) != shape:
        raise ValueError(f"Label dimension mismatch: {scene}")
    return [
        (
            obj.findtext("name").strip(),
            [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")],
        )
        for obj in xml.findall("object")
    ]


def contrast(image, torso, background, mask):
    valid = ~region(mask, background)
    return float(np.median(region(image, torso)) - np.median(region(image, background)[valid]))


def source_table():
    reference = read_csv(REF / "contrast-conflict/all-scores.csv")
    expected = {(r["id"], int(r["person"]), r["flank"]): (float(r["ir"]), float(r["vis"])) for r in reference}
    rows, boxes, counts = [], {}, Counter()
    for scene in IDS:
        ir, vi = [gray(DATA / "test" / channel / (scene + ".png")) for channel in ("ir", "vi")]
        if ir.shape != vi.shape:
            raise ValueError(scene)
        h, w = ir.shape
        objects = boxes[scene] = read_boxes(scene, ir.shape)
        counts.update(k for k, _ in objects)
        mask = excluded(ir.shape, objects)
        for idx, (x0, y0, x1, y1) in enumerate([b for k, b in objects if k == "People"], 1):
            bw, bh = x1 - x0, y1 - y0
            if bw < 32 or bh < 64:
                continue
            ya, yb = y0 + 0.23 * bh, y0 + 0.56 * bh
            torso = rect(x0 + 0.24 * bw, ya, x1 - 0.24 * bw, yb, w, h)
            for side, start, end in (
                ("left", x0 - 0.65 * bw, x0 - 0.12 * bw),
                ("right", x1 + 0.12 * bw, x1 + 0.65 * bw),
            ):
                bg = rect(start, ya, end, yb, w, h)
                if bg[2] - bg[0] < 0.32 * bw or (~region(mask, bg)).mean() < 0.8:
                    continue
                i, v = (contrast(im, torso, bg, mask) for im in (ir, vi))
                if expected.pop((scene, idx, side)) != (i, v):
                    raise ValueError(f"Source mismatch: {scene} {idx} {side}")
                sign = "opp" if i * v < 0 else ("same" if i * v > 0 else "zero")
                rows.append(
                    {
                        "id": scene,
                        "person": idx,
                        "flank": side,
                        "torso": torso,
                        "background": bg,
                        "ir": i,
                        "vis": v,
                        "sign": sign,
                        "strength": min(abs(i), abs(v)),
                    }
                )
    totals = Counter(r["sign"] for r in rows)
    if expected or totals != {"opp": 199, "same": 99, "zero": 13} or counts["People"] != 1090:
        raise ValueError((totals, counts))
    assert len(IDS) == 300 and len(set(IDS) - FILTERED) == 267
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "windows.csv", rows)
    (OUT / "sources.json").write_text(json.dumps({"boxes": boxes, "windows": rows}))
    print(totals, counts)


def sobel(x):
    return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))


def evaluate_images(folder, include_edges=True, *, sources=None):
    if sources is None:
        sources = json.loads((OUT / "sources.json").read_text())
    windows = group(sources["windows"])
    rows, edges = [], []
    for scene in IDS:
        pred = gray(folder / "fused" / (scene + ".png"))
        mask = excluded(pred.shape, sources["boxes"][scene])
        if include_edges:
            vis = sobel(gray(DATA / "test/vi" / (scene + ".png")))
            if pred.shape != vis.shape:
                raise ValueError(f"Resolution mismatch: {scene}")
            # Select the same top decile for all methods, including images with tied gradients.
            count = vis.size // 10
            ix = np.argpartition(vis.ravel(), -count)[-count:]
            err = np.abs(sobel(pred) - vis).ravel()[ix]
            edges.append({"id": scene, "edge_mae": float(err.mean())})
        for r in windows[scene]:
            d = contrast(pred, r["torso"], r["background"], mask)
            rows.append(dict(**r, fusion=d, deficit=max(0.0, r["strength"] - abs(d))))
    if include_edges:
        write_csv(folder / "edges.csv", edges)
    write_csv(folder / "flanks.csv", rows)
    return rows


def per_image(rows, sign="opp", threshold=0):
    selected = [r for r in rows if r["sign"] == sign and float(r["strength"]) >= threshold]
    return {s: float(np.mean([float(r["deficit"]) for r in rs])) for s, rs in group(selected).items()}


def paired_windows(rows):
    # Greedy nearest neighbour without replacement, fixed using only the source images.
    opp, same = ([r for r in rows if r["sign"] == sign] for sign in ("opp", "same"))
    pairs = []
    for i, a in enumerate(opp):
        for j, b in enumerate(same):
            diff = [abs(abs(float(a[k])) - abs(float(b[k]))) for k in ("ir", "vis")]
            if max(diff) <= 10:
                pairs.append((sum(d * d for d in diff), i, j))
    used_i, used_j, matched = set(), set(), []
    for cost, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matched.append((opp[i], same[j]))
    lookup = {(r["id"], r["person"]): r for r in same}
    within = [(r, lookup[r["id"], r["person"]]) for r in opp if (r["id"], r["person"]) in lookup]
    return matched, within


if __name__ == "__main__":
    source_table()
