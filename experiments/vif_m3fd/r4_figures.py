"""Rebuild the report charts from unrounded seed summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from r4_data import MODELS, QUALITY, SIZES
from r4_stats import DETECTION, DETECTORS, LOWER

COLORS = ("#364b78", "#af541a", "#007d71")
NAMES = ("E0ft", "Aref + L0", "Aref + VIS")
INK = "#162a42"


def display_digits(values, minimum):
    """Don't show a tie in a row where different means have different ranks."""
    distinct = set(values)
    digits = minimum
    while digits < 8 and len({f"{v:.{digits}f}" for v in distinct}) < len(distinct):
        digits += 1
    return digits


def legend(fig):
    fig.legend(
        [Line2D([], [], marker="o", linewidth=0, color=c, markersize=9) for c in COLORS],
        NAMES,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.012),
    )


def plot(t, folder):
    folder.mkdir(exist_ok=True, parents=True)
    lookup = {(r["dataset"], r["probe"], r["metric"], r["model"]): r for r in t["by_seed"]}

    def metric(d, p, k, name):
        a = lookup[d, p, k, name]
        return a["mean"], a["std"]

    def finish(fig, title, subtitle, name, legend_on=True):
        fig.text(0.055, 0.95, title, fontsize=19, weight="bold", color=INK, va="top")
        fig.text(0.055, 0.90, subtitle, fontsize=11, color="#4b6078", va="top")
        if legend_on:
            legend(fig)
        fig.savefig(folder / (name + ".png"), dpi=155, facecolor="white")
        plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(16, 9), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.065, top=0.785, wspace=0.06)
    for ax, (ds, n) in zip(axs, SIZES.items()):
        x = np.array([[metric(ds, "image", k, m)[0] for m in MODELS] for k in QUALITY])
        y = x * np.array([-1 if k in LOWER else 1 for k in QUALITY])[:, None]
        rank = (y[:, :, None] > y[:, None, :]).sum(axis=-1)
        ax.imshow(rank, cmap=ListedColormap(["#f3f5f8", "#dce8ed", "#99d6c7"]), vmin=0, vmax=2, aspect="auto")
        ax.set_title(f"{ds}  ·  {n}", color=INK, weight="bold", pad=12)
        ax.set_xticks(range(3), ["E0ft", "Aref + L0", "Aref + VIS"], fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(QUALITY)), [k + (" ↓" if k in LOWER else " ↑") for k in QUALITY])
        ax.tick_params(length=0, pad=7, colors=INK)
        for i, k in enumerate(QUALITY):
            ax.axhline(i - 0.5, lw=2 if i in (4, 11) else 0.7, color="white")
            digits = display_digits(x[i], 3 if x[i].min() >= 10 else 5)
            for j in range(3):
                v = x[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.{digits}f}",
                    ha="center",
                    va="center",
                    color=INK,
                    fontsize=9.5,
                    weight="bold" if rank[i, j] == 2 else "normal",
                )
        ax.spines[:].set_visible(False)
    finish(
        fig,
        "Fusion and perceptual quality across four datasets",
        "Three-seed means. Green highlights the best mean within each dataset and row. Shading shows rank only.",
        "quality",
        False,
    )

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.3), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.975, bottom=0.195, top=0.76, wspace=0.09)
    labels = ["People", "Car", "Bus", "Motorcycle", "Truck", "mAP50", "mAP50–95"]
    for ax, probe, title in zip(axs, DETECTORS, ["Faster R-CNN", "FCOS"]):
        for i, k in enumerate(DETECTION):
            for j, m in enumerate(MODELS):
                mean, std = metric("M3FD", probe, k, m)
                ax.errorbar(
                    mean * 100,
                    i + (j - 1) * 0.22,
                    xerr=std * 100,
                    fmt="o",
                    color=COLORS[j],
                    ms=6,
                    capsize=2.5,
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(6.6, -0.6)
        ax.set_xlim(left=0)
        ax.axhline(4.5, color="#c1cdd5", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=8)
        ax.set_title(title, color=INK, weight="bold", pad=12)
        ax.set_xlabel("Average precision (%)", color=INK, labelpad=9)
    finish(
        fig,
        "Detection on M3FD  ·  300 images",
        "AP50 for five classes and two macro averages. Points show means and whiskers show ±1 SD across three seeds.",
        "detection",
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 6.1))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.24, top=0.73, wspace=0.31)
    views = [
        ("M3FD", "FRCNN", "People_AP50", "Faster R-CNN  ·  AP50"),
        ("M3FD", "FCOS", "People_AP50", "FCOS  ·  AP50"),
        ("MSRS", "LRASPP", "person_IoU", "LR-ASPP  ·  IoU"),
    ]
    for ax, (ds, probe, k, title) in zip(axes, views):
        for m, color in zip(MODELS, COLORS):
            x, dx = metric("1024x768", "cost", "median_ms", m)
            y, dy = metric(ds, probe, k, m)
            ax.errorbar(
                x, y * 100, xerr=dx, yerr=dy * 100, fmt="o", ms=8, color=color, capsize=4, elinewidth=1.6
            )
        ax.margins(x=0.18, y=0.21)
        ax.set_title(title, color=INK, weight="bold", pad=12)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e7ed")
        ax.tick_params(colors=INK, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Median fusion latency (ms)", labelpad=8, color=INK)
        ax.set_ylabel(f"{ds}  (%)", color=INK)
    finish(
        fig,
        "Pedestrian accuracy and inference cost",
        "Latency on H100 with 1024 × 768 inputs, BF16 and batch size 1. Whiskers show ±1 SD across three seeds.",
        "costs",
    )
