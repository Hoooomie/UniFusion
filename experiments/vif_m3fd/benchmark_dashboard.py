"""Assemble the local seed-0 results without re-evaluating or selecting models."""

import json

from gate_routes import GRID, ROUTES
from report_msrs_grid import REPORT as MSRS
from report_transfer_grid import PAPER, REPORT
from run_external_grid import METRICS, REFERENCE, read
from run_gate import HERE, ROOT

M3FD = ROOT / "reports/m3fd/value-grid-s0"
ROAD = REFERENCE / "value-grid-s0"
TRANSFER_METRICS = ("MI", "VIF", "SCD", "CC", "Qabf", "PSNR", "Qy", "EN")


def pack(folder, subset, columns, note, bench=None, reference=None):
    rows = read(folder / "summary.csv")
    results = {}
    for r in rows:
        if r["subset"] == subset and r["name"] in (*ROUTES, "E0-old", "PET-4to1", "author_g"):
            results[r["name"]] = {m: float(r[m]) for m in columns}
    if not ROUTES.keys() <= results.keys():
        raise ValueError(f"Incomplete {subset}")
    paired = {}
    for r in read(folder / "paired.csv"):
        if r["subset"] != subset or r["metric"] not in columns:
            continue
        a = r.get("run", r.get("left"))
        b = r.get("reference", r.get("right"))
        if a not in results or b not in results:
            continue
        paired.setdefault(a + "/" + b, {})[r["metric"]] = [
            round(float(r.get(k, r.get(alt))), 9) for k, alt in (("low", "ci_low"), ("high", "ci_high"))
        ]
    return {"rows": results, "intervals": paired, "note": note, "paper": bench, "reference": reference}


def dashboard():
    data = {}
    for name, group, note in (
        (
            "多曝光 · MEFB 100",
            "MEFB100",
            "PSNR 按双源误差计算，理论均值上限 11.034 dB，无法与论文的 59.219 dB 同尺度比较。",
        ),
        (
            "多焦点 · MFIF 63",
            "MFIF63",
            "20 对 Lytro、13 对 MFFW、30 对 MFI-WHU。论文多焦点推理的起始权重未公开。",
        ),
        (
            "医学 · Harvard 810",
            "Harvard810",
            "三种模态按切片对等权合并。该公开版与论文测试样本的对应关系未知。",
        ),
        (
            "医学 · PET–MRI 留出 20",
            "PET20",
            "PET-4to1 只在这 20 对上评测。未确认同一病例的不同切片是否跨划分。",
        ),
        ("医学 · PET–MRI 269", "PET269", "全量切片只评测 M3FD 权重，含留出集 20 对。"),
        ("医学 · CT–MRI 184", "CT184", "第一路输入 MRI，第二路输入 CT。"),
        ("医学 · SPECT–MRI 357", "SPECT357", "第一路输入 MRI，第二路输入 SPECT 亮度。"),
        ("多焦点 · Lytro 20", "Lytro20", "MFIF 的 Lytro 子集。"),
        ("多焦点 · MFFW 13", "MFFW13", "MFIF 的 MFFW 子集。"),
        ("多焦点 · MFI-WHU 30", "MFI-WHU30", "MFIF 的 MFI-WHU 子集。"),
    ):
        paper = dict(PAPER.get(group, {}))
        paper.pop("PSNR", None)
        data[name] = pack(
            REPORT, group, TRANSFER_METRICS, note, paper, "表 1" if group == "MEFB100" else "表 2"
        )
    data["红外 · M3FD 300"] = pack(
        M3FD,
        "300",
        METRICS,
        "已用作开发集，仅用于回顾同一批权重的原任务表现。",
        dict(zip(METRICS, (4.268, 0.899, 0.637, 0.982), strict=True)),
        "表 1",
    )
    data["红外 · T&R 代理 79"] = pack(
        ROAD,
        "TR79",
        METRICS,
        "逐图名单和合并权重未获确认，论文仅供参照。",
        dict(zip(METRICS, (3.599, 0.805, 0.565, 0.980), strict=True)),
        "表 1",
    )
    data["红外 · RoadScene 221"] = pack(
        ROAD, "Road221", METRICS, "author_g 来自历史记录，跨环境 VIF 存在偏差。"
    )
    if (MSRS / "summary.csv").exists():
        for name, subset in (("红外 · MSRS 361", "test361"), ("红外 · MSRS 剔除相邻编号", "gap_gt5")):
            sheet = pack(
                MSRS,
                subset,
                METRICS,
                "D 为有标注背景的反向区域缺口，越低越好。IoU 是冻结分割器在全图上的类别交并比。",
            )
            for row in read(MSRS / "segmentation.csv"):
                if row["subset"] == subset and row["name"] in sheet["rows"]:
                    sheet["rows"][row["name"]].update({k: float(row[k]) for k in ("person_IoU", "car_IoU")})
            for row in read(MSRS / "contrast.csv"):
                if (
                    row["subset"] == subset
                    and row["mask"] == "labelled"
                    and row["direction"] == "opposite"
                    and row["name"] in sheet["rows"]
                ):
                    sheet["rows"][row["name"]]["D"] = float(row["mean_D"])
            for path in ("contrast-paired.csv", "segmentation-paired.csv"):
                for r in read(MSRS / path):
                    if r["subset"] not in (subset, subset + "_labelled") or r["right"] not in sheet["rows"]:
                        continue
                    m = "D" if r["metric"] == "opposite_D" else r["metric"]
                    sheet["intervals"].setdefault(r["left"] + "/" + r["right"], {})[m] = [
                        float(r["ci_low"]),
                        float(r["ci_high"]),
                    ]
            data[name] = sheet
    template = (HERE / "benchmark_dashboard.html").read_text()
    payload = json.dumps(
        {"grid": GRID, "sets": data}, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    (REPORT / "index.html").write_text(template.replace("{{DATA}}", payload))


if __name__ == "__main__":
    dashboard()
