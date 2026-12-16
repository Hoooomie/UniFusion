"""Reproducible comparisons and labelled examples. Never select training examples."""

import collections

import matplotlib
import numpy as np

matplotlib.use("Agg")
import hashlib

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from r3_common import MSRS, read, rows, save
from r3_design import INJECT
from r3_report import name


def pick(run):
    src = read(run / "inputs/sources.json")
    grouped = collections.defaultdict(list)
    for r in src["windows"]:
        grouped[r["id"], r["person"]].append(r["sign"])
    keys = [r["id"] for r in rows(run / "inputs/msrs.csv")]
    order = lambda k: hashlib.sha256(("r3|" + k).encode()).digest()
    out = {s: min([i for i in keys if i.endswith(m)], key=order) for s, m in [("day", "D"), ("night", "N")]}
    for kind in ("opp", "same"):
        out[kind] = min([k for (k, p), v in grouped.items() if v == [kind, kind]], key=order)
    return out


def finish(fig, p):
    p.parent.mkdir(exist_ok=True, parents=True)
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)


def probes(rep):
    if not (rep / "representation.csv").exists():
        return
    data = rows(rep / "representation.csv")
    spatial = rows(rep / "spatial.csv") if (rep / "spatial.csv").exists() else []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for mode in sorted({r["mode"] for r in data}):
        for ax, (s, t) in zip(axes[:2], [("IR", "IR"), ("VIS", "IR")]):
            points = [
                r
                for r in data
                if r["mode"] == mode
                and r["metric"] == "macro_F1"
                and r["subset"] == "MSRS361"
                and r["source"] == s
                and r["target"] == t
            ]
            ax.plot(
                [int(r["layer"]) for r in points],
                [float(r["estimate"]) for r in points],
                label=mode,
                marker="o",
            )
            ax.set(title=s + " → " + t + "   ·   macro F1", ylim=(0, 1))
        points = [
            r
            for r in spatial
            if r["dataset"] == "MSRS"
            and r["mode"] == mode
            and r["region"] == "all"
            and r["comparison"] == "IR_VIS"
        ]
        if points:
            axes[2].plot(
                [int(r["layer"]) for r in points], [float(r["top1"]) for r in points], label=mode, marker="o"
            )
    axes[2].set(title="IR → VIS   ·   Top-1" if spatial else "Spatial probe pending", ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xticks([3, 6, 9, 12])
        ax.set_xlabel("DINO block   ·   MSRS 361")
    axes[0].legend(fontsize=8)
    finish(fig, rep / "figures/representation.png")


def figures(run, rep, paths, pairs, allrows):
    data = {(r["name"], r["subset"], r["metric"]): float(r["value"]) for r in allrows}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (ds, m) in zip(axes, [("M3FD300", "person_AP50"), ("MSRS361", "person_IoU")]):
        for arch, mark in zip(["A11", "Aref", "A00"], ["o", "s", "^"]):
            for loss, c in zip(["VIS", "Lconf", "L0", "IR"], ["#14789a", "#e07740", "#575259", "#09916d"]):
                pts = [name(s, arch, loss) for s in range(3) if name(s, arch, loss) in paths]
                if pts:
                    ax.scatter(
                        [data[p, ds, "opp_D"] for p in pts],
                        [100 * data[p, ds, m] for p in pts],
                        marker=mark,
                        color=c,
                        label=arch + " " + loss,
                    )
        ax.grid(alpha=0.2)
        ax.set(xlabel="Opposite D (gray levels)", ylabel=m + " (%)", title=ds + "   ·   seed 0 / 1 / 2")
    if axes[1].collections:
        axes[1].legend(bbox_to_anchor=(1, 1), fontsize=7)
    finish(fig, rep / "figures/contrast.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, m in zip(axes, ["person_AP50", "person_IoU"]):
        for r in pairs:
            if (
                r["comparison"] == "A11 VIS-Lconf"
                and r["metric"] == m
                and r["subset"] in ("M3FD300", "MSRS361")
            ):
                y = str(r["seed"])
                ax.plot([r["adjusted_low"], r["adjusted_high"]], [y, y], c="#34859c")
                ax.scatter(r["estimate"], y, color="#0e4351")
        ax.axvline(0, color="gray", lw=0.8)
        ax.set(xlabel=m + " change (pp), 97.5% CI", ylabel="seed", title="VIS − Lconf, A11")
    finish(fig, rep / "figures/effects.png")
    if set(INJECT) <= paths.keys():
        fig, axes = plt.subplots(2, 5, figsize=(16, 6))
        for line, ds, m in zip(axes, ["M3FD300", "MSRS361"], ["person_AP50", "person_IoU"]):
            for ax, metric in zip(
                line, ["edge_png_magnitude", "edge_png_match", "opp_D", m, "false_texture"]
            ):
                for s in ("V", "I"):
                    ax.plot(
                        ["min", "mean", "max"],
                        [data[s + "-" + k, ds, metric] for k in ("min", "mean", "max")],
                        marker="o",
                        label=s,
                    )
                ax.set_title(ds + " " + metric, fontsize=9)
                ax.legend()
        finish(fig, rep / "figures/interventions.png")
    keys = [name(0, "A11", l) for l in ("L0", "Lconf", "VIS", "IR")]
    if not set(keys + ["IR", "VIS"]) <= paths.keys():
        return
    fixed = pick(run)
    sample = dict(fixed)
    for ds in ("msrs", "m3fd"):

        def scores(k):
            if ds == "msrs":
                return {
                    r["id"]: int(r["person_tp"]) / int(r["person_union"])
                    for r in rows(paths[k] / ds / "segmentation.csv")
                    if int(r["person_actual"]) > 0
                }
            vals = collections.defaultdict(list)
            for r in rows(paths[k] / ds / "people.csv"):
                vals[r["id"]].append(int(r["hit"]))
            return {i: np.mean(v) for i, v in vals.items()}

        a, b = map(scores, keys[1:3])
        rank = sorted(a.keys() & b.keys(), key=lambda k: (b[k] - a[k], k))
        sample[ds + "_lowest"] = rank[0]
        sample[ds + "_highest"] = rank[-1]
    save(
        rep / "examples/selection.json",
        dict(
            method="r3|ID hash or seed0 A11 VIS minus Lconf, per-image IoU or people recall at 0.30",
            ids=sample,
        ),
    )
    src = read(run / "inputs/sources.json")
    for group, k in sample.items():
        ds = "msrs" if k.endswith(("D", "N")) else "m3fd"
        fig, axes = plt.subplots(2, 6, figsize=(17, 5))
        if ds == "msrs":
            mask = np.array(Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png"))) == 2
            ys, xs = np.where(mask)
            cx, cy = (xs.mean(), ys.mean()) if len(xs) else (320, 240)
        else:
            boxes = [b for cls, b in src["boxes"][k] if cls == "People"]
            possible = [
                i
                for i in range(1, len(boxes) + 1)
                if sum(r["id"] == k and r["sign"] == group and r["person"] == i for r in src["windows"]) == 2
            ]
            x, y, u, v = boxes[possible[0] - 1 if possible else 0]
            cx, cy = (x + u) / 2, (y + v) / 2
        for col, key in enumerate(["IR", "VIS"] + keys):
            folder = paths[key] / ds
            im = np.asarray(Image.open(folder / "fused" / (k + ".png")))
            for ax in axes[:, col]:
                ax.imshow(im)
                ax.axis("off")
                if ds == "m3fd":
                    pred = read(folder / "predictions.json")[k]
                    for box, cl, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
                        if cl == 1 and score >= 0.3:
                            x, y, u, v = box
                            ax.add_patch(Rectangle((x, y), u - x, v - y, ec="#42ddc4", fc="none"))
                else:
                    m = np.asarray(Image.open(folder / "masks" / (k + ".png"))) == 15
                    if m.any():
                        ax.contour(m, levels=[0.5], colors=["#42ddc4"], linewidths=0.8)
            axes[0, col].set_title(key if col < 2 else "A11 / " + key.split("__")[2])
            axes[1, col].set_xlim(cx - 95, cx + 95)
            axes[1, col].set_ylim(cy + 95, cy - 95)
        fig.suptitle(f"{ds} {k} · {group} · seed 0 · cyan = person prediction")
        finish(fig, rep / "examples" / (group + ".png"))
