"""Interaction, ablation and cost plots from unrounded R5 tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r5_data import architectures
from r5_train import LOSSES

KEYS = (("M3FD", "FRCNN", "People_AP50"), ("M3FD", "FCOS", "People_AP50"), ("MSRS", "LRASPP", "person_IoU"))
TITLES = ("Faster R-CNN · AP50", "FCOS · AP50", "LR-ASPP · IoU")
COLORS = ("#395783", "#007969")


def plots(t, stage, dest):
    dest.mkdir(exist_ok=True, parents=True)
    lookup = {(r["dataset"], r["probe"], r["metric"], r["model"]): r for r in t["by_seed"]}

    def v(k, a, l):
        return lookup[(*k, a + "-" + l)]

    def panel(name, title, groups, labels, series):
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
        for ax, k, subtitle in zip(axes, KEYS, TITLES):
            for i, (legend, items) in enumerate(series):
                scores = [v(k, a, l) for a, l in items]
                offset = 0.055 if name == "interaction" else 0.12
                x = [g + (i - 0.5) * offset for g in groups]
                ax.errorbar(
                    x,
                    [r["mean"] * 100 for r in scores],
                    yerr=[r["std"] * 100 for r in scores],
                    color=COLORS[i],
                    fmt="o-" if name != "cnn" else "o",
                    ms=6,
                    capsize=4,
                    label=legend,
                )
            if name == "depth":
                ax.set_xticks(
                    groups, [f"{a}\n{g} round{'s' if g != 1 else ''}" for a, g in zip(labels, groups)]
                )
            else:
                ax.set_xticks(groups, labels)
            ax.set_title(subtitle, pad=12, weight="bold")
            ax.set_ylabel(k[0] + " · people (%)")
            ax.margins(x=0.23, y=0.15)
            ax.grid(axis="y", color="#dde6ed")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5)
        fig.suptitle(title, fontsize=16, fontweight="bold", y=0.97)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.04),
        )
        fig.text(0.5, 0.02, "Three-seed means and sample standard deviations", ha="center", color="#50617a")
        fig.subplots_adjust(left=0.064, right=0.98, top=0.76, bottom=0.25, wspace=0.32)
        fig.savefig(dest / (name + ".png"), dpi=150)
        plt.close(fig)

    if stage != "fusion":
        panel(
            "interaction",
            "Supervision and encoder architecture",
            [0, 1],
            ["L0", "L0 + VIS"],
            [(label, [(a, l) for l in LOSSES]) for a, label in [("DINO", "DINOv3"), ("F4", "Shallow CNN")]],
        )
    if stage != "control":
        for name, title, groups, labels in [
            (
                "depth",
                "Bidirectional cross-attention rounds with the original output head",
                [0, 1, 2, 4],
                ["FZ", "F2", "F3", "F4"],
            ),
            (
                "cnn",
                "Convolutional fusion and the original four-round architecture",
                [0, 1, 2, 3],
                ["F0", "F1", "F5", "F4"],
            ),
        ]:
            panel(
                name,
                title,
                groups,
                labels,
                [(tag, [(a, l) for a in labels]) for l, tag in zip(LOSSES, ["L0", "L0 + VIS"])],
            )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    archs = architectures(stage)
    for ax, k, label in zip(
        axes, [("M3FD", "image", "MI"), KEYS[-1]], ["M3FD · MI", "MSRS · person IoU (%)"]
    ):
        for a, color in zip(archs, plt.get_cmap("tab10").colors):
            for l, symbol in zip(LOSSES, ["o", "^"]):
                x = v(("1024x768", "cost", "median_ms"), a, l)["mean"]
                y = v(k, a, l)["mean"] * (1 if k[-1] == "MI" else 100)
                ax.scatter(x, y, c=[color], marker=symbol, label=a if l == "L0" else None, s=65)
        ax.set_xlabel("Median latency (ms)")
        ax.set_ylabel(label)
        ax.set_axisbelow(True)
        ax.grid(color="#e2e8ef")
        ax.spines[:].set_visible(False)
    fig.suptitle(
        "Image quality and pedestrian segmentation vs. inference latency", fontsize=15, weight="bold", y=0.96
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.83, wspace=0.26)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        ncol=len(archs),
        bbox_to_anchor=(0.5, 0.041),
    )
    fig.text(
        0.5,
        0.02,
        "Circles = L0     Triangles = L0 + VIS     |     H100, BF16, 1024 × 768, batch 1",
        ha="center",
    )
    fig.savefig(dest / "cost.png", dpi=150)
    plt.close(fig)
