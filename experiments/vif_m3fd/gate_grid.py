"""Build the 4x4 value-route report from finalized evaluations. No model selection."""

import json
import shutil
from pathlib import Path

import numpy as np
from gate_routes import GRID, ROUTES, VALUE_RUNS, interventions
from gate_stats import SUBSETS, aggregate, bootstrap, image_mean, summary
from gate_windows import DATA, IDS, OUT, REF, group, per_image, read_csv, write_csv
from PIL import Image

REPORT = REF / "value-grid-s0"
# Label, scale for display, decimal places. CSV values always retain native units.
METRICS = {
    "opp_D": ("反向缺口 D ↓", 1, 3),
    "same_D": ("同向缺口 D ↓", 1, 3),
    "opp_gt0": ("反向缺口率 % ↓", 100, 2),
    "opp_ge5": ("反向缺口至少 5 的比例 % ↓", 100, 2),
    "Qabf": ("Qabf ↑", 1, 5),
    "VIF": ("VIF ↑", 1, 5),
    "MI": ("MI ↑", 1, 4),
    "Qy": ("Qy ↑", 1, 5),
    "edge_mae": ("VIS 强边缘误差 ↓", 1, 3),
    "person_AP50": ("行人 AP50 % ↑", 100, 3),
    "mAP50_95": ("五类 mAP50–95 % ↑", 100, 3),
    "recall_both_opp_0.3": ("双反向行人召回 % ↑", 100, 2),
    "median_ms": ("推理中位数 ms ↓", 1, 2),
    "p95_ms": ("推理 P95 ms ↓", 1, 2),
    "peak_mib": ("峰值显存 MiB ↓", 1, 1),
    "parameters": ("全部参数量", 1, 0),
    "trainable": ("可训练参数量", 1, 0),
}


def diagnostic_rows():
    """Pair each individual intervention with the same trained checkpoint."""
    rows = []
    for name in ROUTES:
        folder = OUT / name
        gate = read_csv(folder / "gate.csv")
        if [r["id"] for r in gate] != IDS:
            raise ValueError(f"Missing gate maps for {name}")
        controls = [k[:-4] for k in gate[0] if k.endswith("_mae")]
        if name in VALUE_RUNS and set(controls) != set(interventions(name)):
            raise ValueError(f"Missing diagnostics for {name}")
        if not controls:
            continue
        base = per_image(read_csv(folder / "flanks.csv"))
        for control in controls:
            changed = per_image(read_csv(folder / control / "flanks.csv"))
            if changed.keys() != base.keys():
                raise ValueError(f"Unmatched control scenes for {name} {control}")
            by_image = {scene: changed[scene] - d for scene, d in base.items()}
            mae = {r["id"]: float(r[control + "_mae"]) for r in gate}
            for label, ids in SUBSETS.items():
                draws = image_mean(ids, bootstrap(ids), by_image)
                low, high = np.nanpercentile(draws[1:], [2.5, 97.5])
                rows.append(
                    {
                        "name": name,
                        "subset": label,
                        "control": control,
                        "mae_8bit": float(np.mean([mae[i] for i in ids])),
                        "delta_opp_D": float(draws[0]),
                        "low": float(low),
                        "high": float(high),
                        "images_with_opp": len(set(ids) & base.keys()),
                    }
                )
    return rows


def examples(report):
    """Fixed examples and the extrema/median of B12 minus A11, without picking a winner."""
    sources = json.loads((OUT / "sources.json").read_text())
    records = {n: read_csv(OUT / n / "flanks.csv") for n in ROUTES}
    scores = {n: per_image(rows) for n, rows in records.items()}
    ordered = sorted(scores["A11"], key=lambda i: (scores["B12"][i] - scores["A11"][i], i))
    if any(set(scores[n]) != set(ordered) for n in ROUTES):
        raise ValueError("Inconsistent scenes with opposite-polarity flanks")
    write_csv(
        report / "opposite-by-image.csv", [{"id": i, **{n: scores[n][i] for n in ROUTES}} for i in ordered]
    )
    old, new = (group(records[n]) for n in ("A11", "B12"))
    selected = [("01301", 2, "固定样例"), ("00787", 2, "固定样例")]
    for pos, title in ((0, "缺口变化最小"), (len(ordered) // 2, "变化中位"), (-1, "缺口变化最大")):
        scene = ordered[pos]
        diffs = [
            (abs(float(a["deficit"]) - float(b["deficit"])), int(a["person"]))
            for a, b in zip(old[scene], new[scene], strict=True)
            if a["sign"] == "opp"
        ]
        selected.append((scene, max(diffs)[1], title))
    media = report / "images"
    media.mkdir(exist_ok=True)
    result = []
    for scene, person, title in selected:
        boxes = [box for cls, box in sources["boxes"][scene] if cls == "People"]
        x0, y0, x1, y1 = boxes[person - 1]
        with Image.open(DATA / f"test/ir/{scene}.png") as im:
            width, height = im.size
        size = min(width, height, max(184, round((y1 - y0) * 1.66), round((x1 - x0) * 3.4)))
        left = max(0, min((x0 + x1 - size) // 2, width - size))
        top = max(0, min((y0 + y1 - size) // 2, height - size))
        paths = {n: OUT / n / "fused" for n in ROUTES}
        paths.update(IR=DATA / "test/ir", VIS=DATA / "test/vi")
        for name, path in paths.items():
            shutil.copyfile(path / f"{scene}.png", media / f"{scene}-{name}.png")
        result.append(
            {
                "id": scene,
                "person": person,
                "selection": title,
                "left": left,
                "top": top,
                "size": size,
                "width": width,
                "height": height,
                **{n: scores[n][scene] for n in ROUTES},
            }
        )
    write_csv(report / "examples.csv", result)
    return result


def render(report):
    report.mkdir(exist_ok=True, parents=True)
    for kind in ("summary", "paired"):
        shutil.copyfile(OUT / f"value-{kind}.csv", report / f"{kind}.csv")
    rows = read_csv(report / "summary.csv")
    values = {label: {} for label in SUBSETS}
    for row in rows:
        values[row["subset"]][row["name"]] = {k: float(row[k]) for k in METRICS}
    if any(set(v) != set(ROUTES) for v in values.values()):
        raise ValueError("Heatmap needs all sixteen cells")
    pairs = {}
    for r in read_csv(report / "paired.csv"):
        if r["metric"] in METRICS:
            key = "/".join(r[k] for k in ("subset", "metric", "run", "reference"))
            pairs[key] = [float(r[k]) for k in ("delta", "low", "high")]
    controls = diagnostic_rows()
    write_csv(report / "interventions.csv", controls)
    payload = {
        "grid": GRID,
        "metrics": METRICS,
        "values": values,
        "pairs": pairs,
        "scenes": examples(report),
        "controls": controls,
    }
    template = Path(__file__).with_name("gate_grid.html").read_text()
    page = template.replace("__GRID_DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False))
    temp = report / "index.tmp"
    temp.write_text(page)
    temp.replace(report / "index.html")


def main():
    for name in ROUTES:
        folder = OUT / name
        if not (folder / "analysis.json").exists():
            raise ValueError(f"Missing final analysis for {name}")
        if not (folder / "stats.json").is_file():
            aggregate(name)
    summary(tuple(ROUTES), value_grid=True)
    render(REPORT)
    print(REPORT / "index.html", flush=True)


if __name__ == "__main__":
    main()
