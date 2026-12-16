"""Matched E0 and E0ft training. Reuse the seed-aware round-two command."""

import argparse
import subprocess
from pathlib import Path

from r3_common import OUT, ROOT, SPLIT, VIT, check, env, read, save, sha, utc
from run_polarity import train_command

R3 = OUT.parent / "r3/r3-20261216-01"


def ref(seed, loss):
    return R3 / "cells" / f"s{seed}__Aref__{loss}__native"


def fingerprints(folder, seed, steps):
    for step in steps:
        for rank in (0, 1):
            k = f"batch-{rank}-{step}.sha256"
            v = (folder / k).read_text().strip()
            for loss in ("L0", "VIS"):
                check(
                    v == (ref(seed, loss) / "train" / k).read_text().strip(), f"Batch mismatch {folder}/{k}"
                )


def train(run, seed):
    checks = {Path(k).name: v for k, v in read(R3 / "inputs/verified.json").items()}
    for file in (SPLIT, VIT):
        check(sha(file) == checks[file.name], file)
    parent = None
    for name, steps in (("E0", 10000), ("E0ft", 2000)):
        for smoke in (True, False):
            folder = run / ("smoke" if smoke else "train") / f"s{seed}" / name
            folder.mkdir(parents=True, exist_ok=True)
            end = 20 if smoke else steps
            marker = folder / "verified.json"
            g = folder / f"{end}_G.pth"
            if marker.exists():
                check(read(marker)["sha256"] == sha(g), g)
            else:
                for _ in range(2 if smoke else 1):
                    if (folder / "final.pt").exists():
                        break
                    cmd = train_command(name, folder, smoke, parent, seed)
                    print(utc(), cmd, flush=True)
                    with (folder / "train.log").open("a") as fp:
                        subprocess.run(
                            cmd, cwd=ROOT, env=env(), stdout=fp, stderr=subprocess.STDOUT, check=True
                        )
            p, s = read(folder / "protocol.json"), read(folder / f"step-{end}.json")
            check(
                p["experiment"] == name
                and p["seed"] == seed
                and p["steps"] == end
                and p["split_manifest_sha256"] == sha(SPLIT)
                and p["world"] == 2
                and p["batch"] == 16
                and p["rec_depth"] == 4
                and p["patch_size"] == 128
                and p["amp"]
                and s["frozen_verified"]
                and s["step"] == end,
                str(folder),
            )
            if parent:
                check(
                    p["init_checkpoint_sha256"] == sha(parent)
                    and p["outer_lr"] == 2e-5
                    and p["polarity"]["loss"] == "L0"
                    and p["lr_final_multiplier"] == 1,
                    p,
                )
            else:
                check(p["inner_lr"] == 8e-4 and p["outer_lr"] == 2e-4 and p["lr_final_multiplier"] == 0.1, p)
            if smoke:
                check(s["reload_verified"] and s["resumed_from"] == 10, s)
            fingerprints(folder, seed, [1, 20] if smoke else ([1, 20, 200, 2000] if parent else [1, 20, 200]))
            if not marker.exists():
                save(marker, {"sha256": sha(g), "finished": utc(), "seconds": s["seconds"]})
            if not smoke:
                parent = g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("seed", type=int, choices=(1, 2))
    args = ap.parse_args()
    train(args.run.resolve(), args.seed)
