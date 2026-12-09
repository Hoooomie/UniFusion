"""Rank M3FD pedestrian/flank pairs using aligned local luminance and background structure."""
from collections import Counter
from pathlib import Path
import csv
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

RUN = Path("runs/vif_m3fd")
OUTPUT = RUN / "pedestrian-background-blending"
ANNOTATIONS = RUN / "m3fd-t1-four-dimension/detection-labels"
SOURCES = {
    "ir": Path("data/M3FD/test/ir"),
    "vis": Path("data/M3FD/test/vi"),
    "fusion": RUN / "original-inner-lr-10000-seed0/inner-8e-4/fused",
}
IDS = sorted(p.stem for p in SOURCES["ir"].glob("*.png"))


def rect(x0, y0, x1, y1, width, height):
    return tuple(round(v) for v in (max(0, x0), max(0, y0), min(width, x1), min(height, y1)))


def region(image, coords):
    x0, y0, x1, y1 = coords
    return image[y0:y1, x0:x1]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / max(1e-8, a.std() * b.std()))


def screen():
    assert len(IDS) == 300
    assert all({p.stem for p in folder.glob("*.png")} == set(IDS) for folder in SOURCES.values())
    rows = []
    totals = Counter()
    for scene in IDS:
        annotation = ET.parse(ANNOTATIONS / f"{scene}.xml")
        objects = [(obj.findtext("name").strip(), tuple(int(obj.findtext(f"bndbox/{field}"))
                    for field in ("xmin", "ymin", "xmax", "ymax"))) for obj in annotation.findall("object")]
        people = [box for name, box in objects if name == "People"]
        totals["scenes_with_people"] += bool(people)
        totals["annotated_people"] += len(people)
        if not people:
            continue
        luminance = {}
        for mode, folder in SOURCES.items():
            with Image.open(folder / f"{scene}.png") as im:
                luminance[mode] = np.asarray(im.convert("L"), dtype=np.float32)
        shape = luminance["ir"].shape
        assert all(pix.shape == shape for pix in luminance.values())
        h, w = shape
        forbidden = np.zeros(shape, dtype=bool)
        for _, box in objects:
            region(forbidden, rect(*box, w, h))[:] = True
        totals["parsed_scenes"] += 1
        for idx, (x0, y0, x1, y1) in enumerate(people, 1):
            bw, bh = x1 - x0, y1 - y0
            if bw < 32 or bh < 64:
                continue
            totals["people_size_pass"] += 1
            ya, yb = y0 + .23 * bh, y0 + .56 * bh
            torso = rect(x0 + .24 * bw, ya, x1 - .24 * bw, yb, w, h)
            foreground = {mode: float(np.median(region(im, torso))) for mode, im in luminance.items()}
            for flank, start, end in (("left", x0 - .65 * bw, x0 - .12 * bw),
                                       ("right", x1 + .12 * bw, x1 + .65 * bw)):
                background = rect(start, ya, end, yb, w, h)
                if background[2] - background[0] < .32 * bw:
                    continue
                valid = ~region(forbidden, background)
                if valid.mean() < .8:
                    continue
                patches = {mode: region(im, background) for mode, im in luminance.items()}
                medians = {mode: float(np.median(pix[valid])) for mode, pix in patches.items()}
                signed = {mode: foreground[mode] - medians[mode] for mode in luminance}
                detail = {mode: (pix - gaussian_filter(pix, 3))[valid] for mode, pix in patches.items()}
                ir_corr = corr(detail["fusion"], detail["ir"])
                vis_corr = corr(detail["fusion"], detail["vis"])
                gap = medians["ir"] - medians["vis"]
                lift = medians["fusion"] - medians["vis"]
                rows.append(dict(id=scene,person=idx,flank=flank,box=(x0,y0,x1,y1),torso=torso,background=background,
                                 **{f"{mode}_bg":medians[mode] for mode in luminance},
                                 **{f"{mode}_contrast":abs(signed[mode]) for mode in luminance},
                                 source_gap=gap,bg_lift=lift,ir_pull=lift/gap if abs(gap)>1e-6 else math.nan,
                                 bg_ir_detail_corr=ir_corr,bg_vis_detail_corr=vis_corr,
                                 bg_detail_ir_margin=ir_corr-vis_corr,
                                 ir_detail_rms=float(detail["ir"].std()),
                                 fusion_detail_rms=float(detail["fusion"].std())))
    assert rows
    with (OUTPUT/"all-pedestrian-flanks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(dict(totals), "person-flanks",len(rows))
    for item in rows:
        if item["id"]=="04026":
            print(item)

if __name__ == "__main__":
    screen()
