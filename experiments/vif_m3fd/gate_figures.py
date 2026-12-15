"""Generate paired panels and evaluation plots from the completed local suite."""

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gate_stats import NAMES, ORDER, summary
from gate_windows import DATA, IDS, OUT, REF, group, per_image, read_csv, write_csv
from matplotlib.patches import Rectangle
from PIL import Image

REPORT = REF / "semantic-gate-s0"
BLUE, RED, GREEN, GRAY = "#16649f", "#d94a2e", "#008364", "#536377"
COLORS = dict(zip(ORDER, [GRAY, RED, BLUE, "#76728e", "#a35b1d", GREEN, "#843c7d"]))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3cdd6",
        "text.color": "#172537",
        "axes.labelcolor": "#344760",
        "xtick.color": "#344760",
        "ytick.color": "#344760",
    }
)


def save(fig, name):
    fig.savefig(REPORT / name, dpi=160, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def training():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), layout="constrained")
    rows = []
    for name in ORDER:
        lines = (OUT / name / "train.log").read_text().splitlines()
        stats = [json.loads(x[6:]) for x in lines if x.startswith("TRAIN ")]
        stats = sorted(
            {s["step"]: s for s in stats if s["step"] % 100 == 0}.values(), key=lambda s: s["step"]
        )
        rows.extend(
            dict(
                name=name,
                **{k: r[k] for k in ("step", "loss", "reconstruction", "lr", "seconds", "peak_mib")},
            )
            for r in stats
        )
        for ax, key in (
            [(axes[2], "fusion")]
            if name.startswith("A")
            else [(axes[0], "fusion"), (axes[1], "reconstruction")]
        ):
            y = [s["loss"] - s["reconstruction"] if key == "fusion" else s["reconstruction"] for s in stats]
            ax.plot([r["step"] for r in stats], y, lw=1.25, color=COLORS[name], label=name)
    for ax, title in zip(
        axes, ["E   /   Fusion loss", "E   /   Reconstruction loss (×5)", "A   /   Fusion loss"]
    ):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("Update")
    write_csv(REPORT / "training.csv", rows)
    save(fig, "training.png")


def effect_plot():
    raw = read_csv(OUT / "paired.csv")
    baselines = ["Aref", "A00", "A0R"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.2), layout="constrained")
    fields = [
        ("opp_D", "Contrast deficit  /  gray levels", 1),
        ("Qabf", "Qabf", 1),
        ("person_AP50", "Person AP50  /  percentage points", 100),
    ]
    for ax, (metric, title, scale) in zip(axes, fields):
        ax.axvline(0, ls="--", color=GRAY, lw=1)
        for subset, shift, color in [("300", 0.11, BLUE), ("267", -0.11, RED)]:
            rows = [
                next(
                    r
                    for r in raw
                    if r["subset"] == subset
                    and r["run"] == "A01"
                    and r["reference"] == base
                    and r["metric"] == metric
                )
                for base in baselines
            ]
            y = np.array([2, 1, 0]) + shift
            d, lo, hi = (np.array([float(r[k]) for r in rows]) * scale for k in ("delta", "low", "high"))
            ax.hlines(y, lo, hi, color=color, lw=1.6)
            ax.scatter(d, y, label=f"{subset} images", color=color, s=22)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_ylim(-0.55, 2.55)
        ax.set_yticks([2, 1, 0], [f"A01 − {b}" for b in baselines])
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Lower is better" if metric == "opp_D" else "Higher is better")
    axes[-1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.59), ncol=2, frameon=False)
    save(fig, "effects.png")


def panel(scene, person, selection, values):
    sources = json.loads((OUT / "sources.json").read_text())
    box = [b for c, b in sources["boxes"][scene] if c == "People"][person - 1]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    d = int(max((y1 - y0) * 0.83, (x1 - x0) * 1.7, 92))
    src = DATA / "test"
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.7), layout="constrained")
    for ax, name in zip(axes.flat, ["IR", "VIS", "E0", "E2", "Aref", "A00", "A01", "A01 gate"]):
        if name in {"IR", "VIS"}:
            path = src / ("ir" if name == "IR" else "vi")
        elif name == "A01 gate":
            path = OUT / "A01/maps"
        else:
            path = OUT / name / "fused"
        with Image.open(path / f"{scene}.png") as f:
            w, h = f.size
            if name == "A01 gate":
                im = ax.imshow(np.asarray(f, dtype=np.float32) / 65535.0, vmin=0, vmax=1, cmap="RdBu_r")
                color = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[0, 0.5, 1])
                color.ax.set_yticklabels(["VIS", "0.5", "IR"])
            else:
                ax.imshow(f.convert("RGB"))
        if name in {"IR", "VIS"}:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#fff194", lw=1))
        width = min(2 * d, w, h)
        a, b = min(max(cx - d, 0), w - width), min(max(cy - d, 0), h - width)
        ax.set(xlim=(a, a + width), ylim=(b + width, b))
        ax.set_axis_off()
        title = name
        if name in values:
            title += f"    D = {values[name][scene]:.2f}"
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    fig.suptitle(
        f"M3FD  {scene}   /   Person {person}   /   {selection}     ·     D is averaged over the image",
        fontsize=13,
        weight="bold",
    )
    save(fig, f"scene-{scene}.png")


def examples():
    values = {
        name: per_image(read_csv(OUT / name / "flanks.csv")) for name in ("E0", "E2", "Aref", "A00", "A01")
    }
    ranked = sorted(values["A01"], key=lambda i: (values["A01"][i] - values["Aref"][i], i))
    ref = group(read_csv(OUT / "Aref/flanks.csv"))
    new = group(read_csv(OUT / "A01/flanks.csv"))
    chosen = {"01301": (2, "Fixed example"), "00787": (2, "Fixed example")}
    for level, title in [
        (0, "Lowest change in D"),
        (len(ranked) // 2, "Median change in D"),
        (-1, "Highest change in D"),
    ]:
        scene = ranked[level]
        differences = [
            (abs(float(r["deficit"]) - float(s["deficit"])), int(r["person"]))
            for r, s in zip(ref[scene], new[scene])
            if r["sign"] == "opp"
        ]
        chosen.setdefault(scene, (max(differences)[1], title))
    rows = []
    for scene, (person, title) in chosen.items():
        panel(scene, person, title, values)
        rows.append(
            dict(id=scene, person=person, selection=title, **{n: d[scene] for n, d in values.items()})
        )
    write_csv(REPORT / "examples.csv", rows)


def scene_tables():
    """Keep the published-weight check and all scene-level deficits, including failures."""
    reference = read_csv(REF / "benchmark/conventional-300/original_4to1.csv")
    replay = read_csv(OUT / "E0-old/metrics-rank0.csv")
    old = {r["id"]: r for r in reference}
    if len(reference) != len(IDS) or sorted(old) != IDS or [r["id"] for r in replay] != IDS:
        raise ValueError("Mismatched 300-image baseline IDs")
    differences = []
    for r in replay:
        scene = r["id"]
        delta = {k: float(r[k]) - float(old[scene][k]) for k in ("MI", "VIF", "Qabf", "Qy")}
        differences.append({"id": scene, **delta})
    write_csv(REPORT / "baseline-deltas.csv", differences)
    values = {name: per_image(read_csv(OUT / name / "flanks.csv")) for name in NAMES}
    if any(set(data) != set(values["Aref"]) for data in values.values()):
        raise ValueError("Inconsistent IDs with opposite-polarity flanks")
    rows = []
    for scene in sorted(values["Aref"]):
        row = {n: d[scene] for n, d in values.items()}
        rows.append({"id": scene, **row, "A01_minus_Aref": row["A01"] - row["Aref"]})
    write_csv(REPORT / "opposite-by-image.csv", rows)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    summary(NAMES)
    for f in ("summary.csv", "paired.csv"):
        shutil.copyfile(OUT / f, REPORT / f)
    scene_tables()
    training()
    effect_plot()
    examples()


if __name__ == "__main__":
    main()
