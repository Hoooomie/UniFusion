"""Rebuild external IVIF score tables and paired intervals from validated inference runs."""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from gate_routes import GRID, ROUTES
from PIL import Image
from run_external_grid import METRICS, MODELS, REFERENCE, RUN, digest, read, validate

REPORT = REFERENCE / "value-grid-s0"
PAPER = np.array([3.599, 0.805, 0.565, 0.980])  # UniFusion Table 1, T&R only
HISTORY = ("author_g", "original_4to1")


def save(filename, records):
    with (REPORT / filename).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def pixels(row, band):
    with Image.open(RUN / row[band]) as image:
        return np.asarray(image.convert("L"), dtype=np.float64).ravel()


def match(row, candidates):
    # The TarDAL PNGs and original JPEGs have different encodings.
    source = {b: pixels(row, b) for b in ("ir", "vi")}
    matches = []
    for other in candidates:
        if (row["width"], row["height"]) != (other["width"], other["height"]):
            continue
        record = {"id": row["id"], "matched_id": other["id"]}
        for band, a in source.items():
            b = pixels(other, band)
            record[band + "_mae"] = np.abs(a - b).mean()
            record[band + "_corr"] = np.corrcoef(a, b)[0, 1]
        if all(record[b + "_corr"] >= 0.999 and record[b + "_mae"] < 0.05 for b in source):
            matches.append(record)
    if len(matches) != 1:
        raise ValueError(f"Expected unique RoadScene match for {row['id']}")
    return matches[0]


def subsets(rows):
    first, canonical = {}, {}
    for key, r in rows.items():
        h = hashlib.sha256(f"{r['width']}x{r['height']}".encode())
        for band in ("ir", "vi"):
            if digest(RUN / r[band]) != r[band + "_sha256"]:
                raise ValueError(f"Changed input {r[band]}")
            with Image.open(RUN / r[band]) as img:
                h.update(img.convert("RGB").tobytes())
        canonical[key] = first.setdefault(h.hexdigest(), key)
    tno, small, full = (
        [k for k, r in rows.items() if r["subset"] == s] for s in ("TNO37", "Road42", "Road221")
    )
    overlap = [match(rows[k], [rows[i] for i in full]) for k in small]
    matched = {item["matched_id"] for item in overlap}
    unique = [k for k in small if canonical[k] == k]
    if len(set(canonical.values())) != 297 or len(matched) != 39 or len(unique) != 39:
        raise ValueError("Unexpected duplicates or overlap")
    save("overlap.csv", [dict(m, first_id=canonical[m["id"]]) for m in overlap])
    save("inputs.csv", [dict(r, first_id=canonical[k]) for k, r in rows.items()])
    return {
        "TR79": tno + small,
        "TR76": tno + unique,
        "Road221": full,
        "Road182": [k for k in full if k not in matched],
        "TNO37": tno,
        "Road42": small,
        "Road39": unique,
    }, canonical


def scores(records):
    return {r["id"]: np.array([float(r[m]) for m in METRICS]) for r in records}


def load_scores(rows, full):
    data = {}
    per_image = []
    for name in MODELS:
        result = validate(RUN / name, rows)
        data[name] = scores(result)
        for key, values in data[name].items():
            per_image.append(dict(name=name, id=key, **dict(zip(METRICS, values, strict=True))))
    save("per-image.csv", per_image)
    for name in HISTORY:
        records = read(REFERENCE / "per-image" / (name + ".csv"))
        previous = scores(records)
        if len(previous) != len(records) or set(previous) != {rows[k]["source_id"] for k in full}:
            raise ValueError(f"Historical IDs differ for {name}")
        data[name] = {k: previous[rows[k]["source_id"]] for k in full}
    return data


def summarize(data, groups, canonical):
    means, summary, paired, vs_ref = {}, [], [], []
    for group, ids in groups.items():
        x = {n: np.stack([d[k] for k in ids]) for n, d in data.items() if set(ids) <= d.keys()}
        means[group] = {n: v.mean(axis=0) for n, v in x.items()}
        for n, mu in means[group].items():
            s, c = ROUTES.get(n, ("", ""))
            summary.append(
                dict(
                    subset=group,
                    pairs=len(ids),
                    name=n,
                    semantic=s,
                    conflict=c,
                    **dict(zip(METRICS, mu, strict=True)),
                )
            )
        if group in ("TR79", "TR76", "Road221", "Road182"):
            historical = group.startswith("Road")
            target = means[group]["author_g"] if historical else PAPER
            for n in ROUTES:
                diff = means[group][n] - target
                vs_ref.append(
                    dict(
                        subset=group,
                        name=n,
                        reference="author_g_history" if historical else "paper_TR",
                        above=int((diff > 0).sum()),
                        **dict(zip(METRICS, diff, strict=True)),
                    )
                )
        # Sample decoded pairs as clusters so repeated inputs get the same bootstrap count.
        keys, inv = np.unique([canonical[k] for k in ids], return_inverse=True)
        count = len(keys)
        weights = np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), size=5000)[:, inv]
        weights = weights / weights.sum(axis=1, keepdims=True)
        boot = {n: weights @ v for n, v in x.items()}
        comparisons = [(n, "E0-old") for n in ROUTES]
        comparisons.extend((b, a) for a, b in combinations(ROUTES, 2))
        if "author_g" in x:
            comparisons.extend((n, "author_g") for n in MODELS)
            comparisons.append(("E0-old", "original_4to1"))
        for left, right in comparisons:
            lower, upper = np.quantile(boot[left] - boot[right], [0.025, 0.975], axis=0)
            delta = x[left] - x[right]
            for j, metric in enumerate(METRICS):
                d = delta[:, j]
                paired.append(
                    {
                        "subset": group,
                        "left": left,
                        "right": right,
                        "metric": metric,
                        "pairs": len(ids),
                        "clusters": count,
                        "delta": d.mean(),
                        "ci_low": lower[j],
                        "ci_high": upper[j],
                        "mean_abs_delta": np.abs(d).mean(),
                        "wins": int((d > 0).sum()),
                        "ties": int((d == 0).sum()),
                        "losses": int((d < 0).sum()),
                    }
                )
    save("summary.csv", summary)
    save("vs-reference.csv", vs_ref)
    save("paired.csv", paired)
    return means


def heatmap(means, j):
    modes = ("关", "G", "X", "两处")
    values = [means[name][j] for name in ROUTES]
    low, high = min(values), max(values)
    lines = [f"<table><caption>{METRICS[j]} ↑</caption><tr><th>语义 / 冲突</th>"]
    lines.extend(f"<th>{mode}</th>" for mode in modes)
    lines.append("</tr>")
    for label, row in zip(modes, GRID, strict=True):
        lines.append(f"<tr><th>{label}</th>")
        for n in row:
            v = means[n][j]
            rank = (v - low) / (high - low) if high > low else 0
            light = 96 - 69 * rank
            text_color = "white" if light < 44 else "#102b2b"
            style = f"background:hsl(172,52%,{light:.1f}%);color:{text_color}"
            lines.append(f'<td style="{style}"><small>{n}</small>{v:.6f}</td>')
        lines.append("</tr>")
    return "".join(lines) + "</table>"


def render(means):
    titles = {
        "TR79": (
            "T&amp;R 代理集 · 79 对",
            "TNO 37 对加 RoadScene 42 对。与论文逐图清单及汇总权重的一致性尚未确认。",
        ),
        "Road221": ("RoadScene · 221 对", "完整发布集。文件名和尺寸与历史清单一致，未验证原始字节一致性。"),
        "TR76": ("T&amp;R 代理集去重 · 76 对", "保留每个图像对的首个副本。论文值仅供参照。"),
        "Road182": (
            "RoadScene 排除重叠 · 182 对",
            "移除与代理集匹配的 39 个场景。作者 G 也仅统计剩余的 182 对。",
        ),
        "TNO37": ("TNO · 37 对", "代理集中的 TNO 部分。"),
        "Road42": ("RoadScene · 42 对", "代理集中的 RoadScene 部分，保留三对重复。"),
        "Road39": ("RoadScene 去重 · 39 对", "代理集中的 RoadScene 部分，按解码内容去重。"),
    }
    comparisons = {(r["subset"], r["left"], r["right"], r["metric"]): r for r in read(REPORT / "paired.csv")}
    sections = []
    for group, (title, note) in titles.items():
        mu = means[group]
        state = " open" if group in ("TR79", "Road221") else ""
        parts = [f'<details{state}><summary>{title}</summary><p class="note">{note}</p>']
        head = "<tr><th>配置</th>" + "".join(f"<th>{m} ↑</th>" for m in METRICS) + "</tr>"
        parts.append('<div class="scroll"><table>' + head)
        refs = {}
        if group in ("TR79", "TR76"):
            refs["论文 T&amp;R"] = PAPER
        if "author_g" in mu:
            refs["作者 G 历史值"] = mu["author_g"]
        for n in ("E0-old", "A11", "B10", "B12"):
            refs[n] = mu[n]
        for n, values in refs.items():
            parts.append(f"<tr><th>{n}</th>" + "".join(f"<td>{v:.6f}</td>" for v in values) + "</tr>")
        parts.append("</table></div><h2>两条信号路径的配对差值和 95% 区间</h2>")
        parts.append('<div class="scroll"><table>' + head)
        for left, right in (("B10", "A11"), ("B12", "B10"), ("B12", "A11")):
            parts.append(f"<tr><th>{left} − {right}</th>")
            for m in METRICS:
                r = comparisons[group, left, right, m]
                lo, hi = float(r["ci_low"]), float(r["ci_high"])
                parts.append(f"""<td>{float(r["delta"]):+.6f}<small>[{lo:+.6f}, {hi:+.6f}]</small></td>""")
            parts.append("</tr>")
        parts.append(
            '</table></div><p class="note">A11 只有双门控。B10 增加语义 V 注入，B12 再增加冲突 V 调制。</p><div class="grid">'
        )
        parts.extend(heatmap(mu, j) for j in range(len(METRICS)))
        sections.append("".join(parts) + "</div></details>")
    template = Path(__file__).with_name("external_grid.html").read_text()
    (REPORT / "index.html").write_text(template.replace("{{SECTIONS}}", "\n".join(sections)))


def report():
    REPORT.mkdir(exist_ok=True, parents=True)
    protocol = json.loads((RUN / "protocol.json").read_text())
    rows = protocol.pop("inputs")
    groups, canonical = subsets(rows)
    data = load_scores(rows, groups["Road221"])
    (REPORT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    means = summarize(data, groups, canonical)
    for g, scores_by_name in means.items():
        values = np.stack([scores_by_name[n] for n in ROUTES])
        print(g, values.min(0).round(6), values.max(0).round(6), np.array(list(ROUTES))[values.argmax(0)])
    render(means)


if __name__ == "__main__":
    report()
