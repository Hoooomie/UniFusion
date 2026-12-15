"""Build per-image tables, distribution plots and paired statistics for the other fusion tasks."""

import csv
import json
from itertools import combinations

import numpy as np
from gate_routes import ROUTES
from run_external_grid import MODELS, digest
from run_gate import ROOT
from run_transfer_grid import ALL, METRICS, PET, RUN, check, inputs

REPORT = ROOT / "reports/transfer/value-grid-s0"
PAPER = {
    "MEFB100": {"MI": 6.861, "VIF": 1.484, "CC": 0.906, "PSNR": 59.219},
    "MFIF63": {"MI": 6.253, "VIF": 1.159, "CC": 0.973, "Qabf": 0.685},
}


def write(path, records):
    if not records:
        raise ValueError(f"No data for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def groups(rows):
    groups = {}
    for k, r in rows.items():
        groups.setdefault(r["subset"], []).append(k)
    return {
        "MEFB100": groups["MEFB"],
        "MFIF63": groups["lytro"] + groups["mffw"] + groups["MFI-WHU"],
        "Lytro20": groups["lytro"],
        "MFFW13": groups["mffw"],
        "MFI-WHU30": groups["MFI-WHU"],
        "Harvard810": groups["PET"] + groups["CT"] + groups["SPECT"],
        "PET269": groups["PET"],
        "CT184": groups["CT"],
        "SPECT357": groups["SPECT"],
        "PET20": [k for k in groups["PET"] if rows[k]["pet_split"] == "test"],
    }


def psnr_bounds(rows):
    result = {}
    for k, r in rows.items():
        if r["subset"] != "MEFB":
            continue
        _, gray, _ = inputs(r)
        a, b = (np.asarray(p, dtype=np.float64) for p in gray)
        # (MSE(F,A)+MSE(F,B))/2 = MSE(F,(A+B)/2) + MSE(A,B)/4
        result[k] = 10 * np.log10(4 * 255**2 / np.mean((a - b) ** 2))
    return result


def weights(n):
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=5000)
    return draws / n


def intervals(x, group, metrics):
    w = weights(len(next(iter(x.values()))))
    boot = {name: w @ values for name, values in x.items()}
    results = []
    for b, a in combinations(x, 2):
        if a == PET:
            a, b = b, a
        lo, hi = np.quantile(boot[a] - boot[b], [0.025, 0.975], axis=0)
        diff = x[a] - x[b]
        for j, m in enumerate(metrics):
            d = diff[:, j]
            gain = -d if m == "opposite_D" else d
            results.append(
                {
                    "subset": group,
                    "left": a,
                    "right": b,
                    "metric": m,
                    "pairs": len(d),
                    "delta": d.mean(),
                    "ci_low": lo[j],
                    "ci_high": hi[j],
                    "wins": int((gain > 0).sum()),
                    "ties": int((d == 0).sum()),
                    "losses": int((gain < 0).sum()),
                }
            )
    return results


def plot(data, sets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    names = ("E0-old", "A11", "B10", "B12")
    for row, group in enumerate(("Harvard810", "MFIF63")):
        for j, metric in enumerate(("MI", "VIF", "SCD", "CC", "Qabf")):
            ax = axes[row, j]
            vals = [[data[n][k][METRICS.index(metric)] for k in sets[group]] for n in names]
            boxes = ax.boxplot(
                vals,
                showmeans=True,
                patch_artist=True,
                meanprops={
                    "marker": "o",
                    "markersize": 4,
                    "markerfacecolor": "white",
                    "markeredgecolor": "#132331",
                },
                medianprops={"color": "#182837", "linewidth": 1.5},
                flierprops={"markersize": 2, "alpha": 0.38},
            )
            for box, color in zip(boxes["boxes"], ("#d3dce2", "#a1c4e2", "#84cbb5", "#efb277"), strict=True):
                box.set_facecolor(color)
            ax.set_xticks(range(1, 5), names, fontsize=9)
            ax.set_title(metric, loc="left", weight="bold", color="#233c54")
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            if j == 0:
                ax.set_ylabel(group, weight="bold")
    fig.suptitle("Zero-shot transfer   /   Median (line), mean (circle) and interquartile range", fontsize=14)
    fig.savefig(REPORT / "distributions.png", dpi=150)
    plt.close(fig)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((RUN / "protocol.json").read_text())
    rows = protocol.pop("inputs")
    sets = groups(rows)
    for k, r in rows.items():
        for b in ("a", "b"):
            if digest(RUN / r[b]) != r[b + "_sha256"]:
                raise ValueError(f"Changed source for {k}")
    bound = psnr_bounds(rows)
    data = {}
    per_image = []
    for name in ALL:
        scores = check(name, rows)
        data[name] = {r["id"]: np.array([float(r[m]) for m in METRICS]) for r in scores}
        for r in scores:
            key = r["id"]
            if key in bound and float(r["PSNR"]) > bound[key] + 1e-4:
                raise ValueError(f"PSNR exceeds theoretical ceiling for {key}")
            per_image.append({"name": name, "subset": rows[key]["subset"], **r})
    write(REPORT / "inputs.csv", list(rows.values()))
    write(REPORT / "per-image.csv", per_image)
    write(REPORT / "psnr-ceiling.csv", [{"id": k, "max_db": v} for k, v in bound.items()])
    (REPORT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("MEFB PSNR upper bound", np.mean(list(bound.values())))
    summary, paired, deltas = [], [], []
    for group, ids in sets.items():
        models = ALL if group == "PET20" else MODELS
        x = {n: np.stack([data[n][k] for k in ids]) for n in models}
        for n, v in x.items():
            means = dict(zip(METRICS, v.mean(0), strict=True))
            medians = {"median_" + m: z for m, z in zip(METRICS, np.median(v, axis=0), strict=True)}
            s, c = ROUTES.get(n, ("", ""))
            summary.append(
                {
                    "subset": group,
                    "name": n,
                    "pairs": len(ids),
                    "semantic": s,
                    "conflict": c,
                    **means,
                    **medians,
                }
            )
            if group in PAPER:
                for m, ref in PAPER[group].items():
                    deltas.append(
                        {
                            "subset": group,
                            "name": n,
                            "metric": m,
                            "value": means[m],
                            "paper": ref,
                            "delta": means[m] - ref if m != "PSNR" else "",
                            "status": "descriptive" if m != "PSNR" else "incompatible_scale",
                        }
                    )
        paired.extend(intervals(x, group, METRICS))
        print(group, len(ids), "B12", x["B12"].mean(0).round(5))
    write(REPORT / "summary.csv", summary)
    write(REPORT / "paired.csv", paired)
    write(REPORT / "vs-paper.csv", deltas)
    plot(data, sets)


if __name__ == "__main__":
    main()
