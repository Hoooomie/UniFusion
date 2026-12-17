"""Build or check the R7 planning table. Standard library only, no training or downloads."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = HERE / "r7_matrix.csv"
R6 = ROOT / "reports/m3fd/r6/r6-20261217-01"
R6_SHA = "5739871fe1d9b6224af623b59fd119e28809a707c5aba52852ba550c002bf639"
LAMBDAS = (0, 0.5, 1, 2, 3, 4, 6, 8)
BETAS = (0, 0.25, 0.5, 0.75, 1)
# Each key represents (lambda_vis, beta, map, intensity coefficient).
REUSE = {
    (0, 0, "none", 20): "B0",
    (0.5, 0, "none", 20): "D1",
    (1, 0, "none", 20): "B1",
    (2, 0, "none", 20): "D2",
    (1, 0.5, "mean", 20): "C1",
    (1, 0.5, "shift", 20): "C2",
    (1, 0.5, "local", 20): "C3",
}


def configs():
    for key in REUSE:
        yield "reuse", key
    for mode in ("local", "mean", "shift"):
        yield "first", (2, 0.5, mode, 20)
    for lam in (3, 4, 6, 8):
        yield "first", (lam, 0, "none", 20)
    for mode in ("local", "mean", "shift"):
        yield "first", (0, 0.5, mode, 20)
    for mode in ("local", "mean", "shift"):
        yield "main", (4, 0.5, mode, 20)
    for lam in (1, 2, 4):
        for beta in (0.25, 0.75, 1):
            yield "main", (lam, beta, "local", 20)
    for lam in (3, 6, 8):
        yield "main", (lam, 0.5, "local", 20)
    for lam in (0, 0.5, 3, 6, 8):
        for beta in (0.25, 0.75, 1):
            yield "complete", (lam, beta, "local", 20)
    yield "complete", (0.5, 0.5, "local", 20)
    for intensity in (10, 15, 17.5):
        for lam in (1, 2, 3, 4):
            yield "constant", (lam, 0, "none", intensity)


def matrix():
    expected = {(l, b, "local" if b else "none", 20) for l in LAMBDAS for b in BETAS}
    expected |= {(l, 0.5, m, 20) for l in (0, 1, 2, 4) for m in ("mean", "shift")}
    expected |= {(l, 0, "none", i) for l in (1, 2, 3, 4) for i in (10, 15, 17.5)}
    out = []
    for phase, key in configs():
        expected.remove(key)
        lam, beta, mode, intensity = key
        arm = f"{mode}_L{lam}_B{int(100 * beta):03d}_I{intensity}".replace(".", "p")
        for seed in range(3):
            source = f"R6-F2-{REUSE[key]}-s{seed}" if phase == "reuse" else ""
            out.append(dict(
                id=f"R7-F2-{arm}-s{seed}", phase=phase, arch="F2", seed=str(seed),
                lambda_vis=str(lam), beta=str(beta), map=mode, intensity=str(intensity),
                new_steps="0" if source else "2000", source_cell=source,
            ))
    if expected or len({r["id"] for r in out}) != 180:
        raise ValueError(f"incomplete grid or non-unique IDs: {expected}")
    return out


def verify(path, digest, text=False):
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def check_inputs(rows, archive):
    verify(R6 / "protocol.json", R6_SHA, text=True)
    p = json.loads((R6 / "protocol.json").read_bytes())
    verify(R6 / "by_seed.csv", p["files"]["by_seed.csv"])
    verify(R6 / "manifest.json", p["files"]["manifest.json"], text=True)
    m = json.loads((R6 / "manifest.json").read_bytes())
    verify(ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json", m["split"], text=True)
    verify(ROOT / "reports/m3fd/r5/r5-20261216-01/protocol.json", m["r5"], text=True)
    for r in rows:
        cell = r["source_cell"]
        if not cell:
            continue
        if cell not in p["cells"]:
            raise ValueError(f"missing R6 cell: {cell}")
        for file in ("stats.npz", "summary.json"):
            key = f"cells/{cell}/{file}"
            digest = p["evidence"][key]
            if archive:
                verify(archive / key, digest)
    if archive:
        print("Verified 21 R6 pairs of stats.npz and summary.json.")
    else:
        print("Static checks only. Server archives, weights and images were not accessed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="also hash R6 outputs under this run directory")
    parser.add_argument("--write", action="store_true", help="regenerate r7_matrix.csv")
    args = parser.parse_args()
    rows = matrix()
    check_inputs(rows, args.archive)
    if args.write:
        with TABLE.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        if list(csv.DictReader(stream)) != rows:
            raise ValueError("CSV and plan differ. Review before scheduling.")
    print("F2 rows:", dict(Counter(r["phase"] for r in rows)))
    print("New steps if all fixed phases run:", sum(int(r["new_steps"]) for r in rows))


if __name__ == "__main__":
    main()
