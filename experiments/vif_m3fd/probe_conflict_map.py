"""CPU sanity check on the existing M3FD flank table. Run from the UniFusion root."""

import argparse
import ast
import csv
from itertools import groupby
from pathlib import Path

from project import paths as assets

import numpy as np
from PIL import Image
import torch

from conflict_map import conflict_map


WINDOWS = Path("reports/m3fd/pedestrian-background-blending/all-pedestrian-flanks.csv")
SOURCES = assets.M3FD / "test"
RADII = (8, 16, 32, 48)
STRIDE = 8


def sanity_check():
    a = torch.zeros(1, 1, 17, 25)
    a[..., 12:] = 1
    b = 1 - a
    assert conflict_map(a, a).count_nonzero() == 0
    assert conflict_map(a, torch.ones_like(a)).count_nonzero() == 0
    assert conflict_map(a, 0.01 * b).count_nonzero() == 0
    c = conflict_map(a, b, (8,), directional=True, stride=1)
    assert c[0, :, 8, 8].tolist() == [0., 1., 0., 0.]
    assert c[0, :, 8, 16].tolist() == [1., 0., 0., 0.]
    assert not c[:, 0, :, :8].any() and not c[:, 1, :, -8:].any()
    assert not c[:, 2:].any()
    reduced = conflict_map(a, b, (8,), stride=1)
    torch.testing.assert_close(reduced[0, 0, 8, 8], torch.tensor(0.25))
    torch.testing.assert_close(reduced[0, 0, 8, 6], torch.tensor(1. / 3))
    assert conflict_map(a, b, (32,), stride=1).count_nonzero() == 0
    torch.testing.assert_close(conflict_map(a, b), conflict_map(b, a.expand(-1, 3, -1, -1)))
    assert conflict_map(a, b).shape == (1, 3, 3, 4)
    assert conflict_map(a, b, directional=True).shape == (1, 12, 3, 4)


def sources(scene):
    inputs, grays = [], []
    for folder in ("ir", "vi"):
        with Image.open(SOURCES / folder / f"{scene}.png") as src:
            grays.append(np.array(src.convert("L")))
            rgb = torch.from_numpy(np.array(src.convert("RGB")))
            inputs.append(rgb.permute(2, 0, 1).unsqueeze(0).float() / 255.)
    return inputs, grays


def probe():
    with WINDOWS.open(newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["id"])
    for scene, windows in groupby(rows, key=lambda row: row["id"]):
        inputs, grays = sources(scene)
        # No boxes or fusion outputs enter conflict_map. Compute once per image.
        avg = conflict_map(*inputs, RADII, stride=STRIDE)[0].numpy()
        maps = [conflict_map(*inputs, RADII, directional=True, stride=STRIDE,
                             magnitude_only=control)[0].unflatten(0, (-1, 4)).numpy()
                for control in (False, True)]
        # Collapse all directions before reading any window. No side information.
        peak = maps[0][:3].mean(axis=0).max(axis=0)
        for row in windows:
            x0, y0, x1, y1 = ast.literal_eval(row["torso"])
            diffs = []
            for gray, tag in zip(grays, ("ir", "vis")):
                d = float(np.median(gray[y0:y1, x0:x1])) - float(row[f"{tag}_bg"])
                if abs(d) != float(row[f"{tag}_contrast"]):
                    raise ValueError(f"Source contrast mismatch for {scene} {tag}")
                diffs.append(d)
            di, dv = diffs
            deficit = max(0., min(abs(di), abs(dv)) - float(row["fusion_contrast"]))
            # Same half-torso readout for all maps. Project pixel centers to
            # their pooling cells. The flank index is known only at evaluation.
            side = {"left": 0, "right": 1}[row["flank"]]
            mid = (x0 + x1) // 2
            xs = np.arange(x0, mid) if side == 0 else np.arange(mid, x1)
            ix = xs // STRIDE
            iy = np.arange(y0, y1)[:, None] // STRIDE
            mean = avg[:, iy, ix].mean((1, 2))
            direction, mag = [m[:, side][:, iy, ix].mean((1, 2)) for m in maps]
            bx0, _, bx1, _ = ast.literal_eval(row["background"])
            distance = abs((bx0 + bx1 - x0 - x1) / 2)
            yield dict(id=scene, person=row["person"], flank=row["flank"], ir=di, vis=dv,
                       distance=distance, peak12=peak[iy, ix].mean(),
                       deficit=deficit, avg3=mean[:3].mean(), avg4=mean.mean(),
                       dir12=direction[:3].mean(), dir16=direction.mean(),
                       mag12=mag[:3].mean(), mag16=mag.mean())


def auc_with_resampling(y, scores, image_weights):
    # Ties contribute half. Each image's sampled multiplicity applies to all its windows.
    order = scores.argsort()
    first = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    positives = y[order]
    w = image_weights[:, order]
    pos = np.add.reduceat(w * positives, first, axis=1)
    neg = np.add.reduceat(w * ~positives, first, axis=1)
    denom = pos.sum(1) * neg.sum(1)
    wins = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(1)
    return np.divide(wins, denom, out=np.full_like(wins, np.nan), where=denom > 0)


def summarize(rows):
    ids, groups = np.unique([r["id"] for r in rows], return_inverse=True)
    signs = np.sign([r["ir"] * r["vis"] for r in rows])
    loss = np.array([r["deficit"] > 0 for r in rows])
    print(f"{len(ids)} images, {len(rows)} windows")
    print("Median horizontal distance in pixels:", np.median([r["distance"] for r in rows]))
    for s in (-1, 1, 0):
        print(f"sign {s:+}: {loss[signs == s].sum()}/{(signs == s).sum()} with deficit")
    features = ("avg3", "avg4", "peak12", "dir12", "dir16", "mag12", "mag16")
    people = {}
    for row, sign in zip(rows, signs):
        people.setdefault((row["id"], row["person"]), {})[sign] = row
    pairs = [p for p in people.values() if -1 in p and 1 in p]
    print(f"Mixed-sign people ({len(pairs)}), opposite side higher / equal / lower")
    for key in features:
        diff = np.array([p[-1][key] - p[1][key] for p in pairs])
        print(key, (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum())
    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=5000)
    weights = np.vstack((np.ones(len(ids)), counts))[:, groups]
    for title, valid, target in (("Opposite sign", signs != 0, signs < 0),
                                 ("E0 deficit among opposite", signs < 0, loss)):
        print(title, "AUROC [95% image bootstrap interval]")
        results = {}
        for name in features:
            scores = np.array([r[name] for r in rows])
            results[name] = auc_with_resampling(target[valid], scores[valid], weights[:, valid])
        for a, b in (("dir12", "avg3"), ("dir16", "dir12"), ("dir12", "mag12"),
                     ("peak12", "avg3")):
            results[f"{a} - {b}"] = results[a] - results[b]
        for name, values in results.items():
            lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
            print(f"{name:16} {values[0]:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional new per-window output file")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sanity_check()
    print("Synthetic checks passed.")
    if not args.test_only:
        results = list(probe())
        summarize(results)
        if args.csv:
            with args.csv.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0])
                writer.writeheader()
                writer.writerows(results)
