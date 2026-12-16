"""Validate the R6 queue and R5 provenance offline. Never load a model or write files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R5 = "r5-20261216-01"
SPLIT = ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json"
PROTOCOL = ROOT / "reports/m3fd/r5" / R5 / "protocol.json"


def checked_json(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path}")
    return json.loads(raw)


def check_matrix():
    remaining = {}
    for prefix, core, total in [("D", 3, 6), ("C", 3, 6), ("P", 5, 9), ("A", 4, 5), ("J", 0, 2)]:
        for n in range(1, total + 1):
            for seed in range(3):
                arm = f"{prefix}{n}"
                remaining[f"R6-F2-{arm}-s{seed}"] = (
                    arm, str(seed), f"R5-s{seed}-F2-parent", "core" if n <= core else "extra"
                )
    with (HERE / "r6_matrix.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            actual = row["arm"], row["seed"], row["parent"], row["phase"]
            if remaining.pop(key, None) != actual or (row["arch"], row["steps"], row["status"]) != (
                "F2", "2000", "planned"
            ):
                raise ValueError(f"duplicate, unknown or inconsistent row: {key}")
    if remaining:
        raise ValueError(f"missing rows: {', '.join(remaining)}")
    print("OK: 28 F2 arms x 3 seeds, 45 core + 39 conditional runs, 2000 steps each")


def check_weights(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}, expected {expected}")
    print(f"OK: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", action="store_true", help="hash the three local F2 parents")
    parser.add_argument("--baselines", action="store_true", help="hash the six local F2 L0/VIS endpoints")
    parser.add_argument("--r5-run", type=Path, default=ROOT / "runs/vif_m3fd/r5" / R5,
                        help="local R5 directory containing train/ (for weight checks)")
    args = parser.parse_args()
    check_matrix()
    checked_json(SPLIT, "7033997e00cac63a4656376ef63afeaf4c596fc0b6ec821f5b16e09539b1b0dd")
    p = checked_json(PROTOCOL, "ac53a728f008d5067ee983cda453209779b8c17296a08d4461618ab6f522b5b5")
    print("OK: M3FD 3690/300 split and R5 protocol SHA-256 (LF)")
    files = {}
    for seed in range(3):
        folder = args.r5_run / "train" / f"s{seed}" / "F2"
        cells = {loss: p["checkpoints"][f"s{seed}-F2-{loss}"] for loss in ("L0", "VIS")}
        parent = cells["L0"]["parent"]
        if parent != cells["VIS"]["parent"]:
            raise ValueError(f"inconsistent R5 F2 parent, seed {seed}")
        print(f"R5 F2 s{seed} expected parent SHA-256: {parent}")
        if args.parents:
            files[folder / "parent/10000_G.pth"] = parent
        if args.baselines:
            for loss, cell in cells.items():
                files[folder / loss / "2000_G.pth"] = cell["sha256"]
    if not files:
        print("Static checks only. Local weights, datasets and evaluation caches were not checked.")
    errors = []
    for path, digest in files.items():
        try:
            check_weights(path, digest)
        except (OSError, ValueError) as error:
            errors.append(str(error))
    if errors:
        raise ValueError("\n".join(errors))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Preflight failed: {error}") from error
