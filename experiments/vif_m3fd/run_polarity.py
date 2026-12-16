"""Independent round-two queue. Validate smoke resumes before starting formal training."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time

from project import paths as assets

from polarity_plan import MATRIX, REUSE, STEPS, TRAIN
from run_external_grid import atomic_json, digest
from run_gate import ARGS, HERE, OUT, ROOT, SPLIT, checkpoint, idle

RUN = OUT.parent / "polarity-s0"
FIRST = ("A11-Sign-Auto-Ldir", "B12-Pos-Auto-Lconf", "E0ft")
ORDER = (*FIRST, *(n for n in TRAIN if n not in FIRST))


def read_json(path):
    return json.loads(path.read_text())


def immutable(path, data):
    if path.exists() and read_json(path) != data:
        raise ValueError(f"Protocol changed since first launch: {path}")
    atomic_json(path, data)


def manifest():
    hashes = {}
    for name in ("E2", "E0", "Aref", *REUSE):
        folder = OUT / name
        p = read_json(folder / "protocol.json")
        hashes[name] = digest(checkpoint(name))
        if (
            p["seed"] != 0
            or p["experiment"] != name
            or p["split_manifest_sha256"] != digest(SPLIT)
            or p["steps"] != (10000 if name.startswith("E") else STEPS)
            or hashes[name] != read_json(folder / "analysis.json")["sha256"]
            or (name.startswith(("A", "B")) and p["init_checkpoint_sha256"] != hashes["E2"])
        ):
            raise ValueError(f"Unexpected seed-0 weights or protocol for {name}")
    fingerprints = {
        f"{rank}-{step}": value
        for rank, step, value in re.findall(
            r"BATCH (\d+) (\d+) ([0-9a-f]{64})", (OUT / "A11/train.log").read_text()
        )
    }
    if set(fingerprints) != {f"{i}-{j}" for i in (0, 1) for j in (1, 20, 200, STEPS)}:
        raise ValueError("Incomplete A11 reference fingerprints")
    return {
        "seed": 0,
        "steps": STEPS,
        "new_runs": len(TRAIN),
        "updates": STEPS * len(TRAIN),
        "batch": 16,
        "world": 2,
        "patch_size": 128,
        "outer_lr": 2e-5,
        "gate_lr": 2e-4,
        "split_manifest_sha256": digest(SPLIT),
        "checkpoints": hashes,
        "batches": fingerprints,
        "cells": {
            n: dict(**c.protocol(), reuse=n in REUSE, parent_sha256=hashes[c.parent])
            for n, c in MATRIX.items()
        },
    }


def train_command(name, folder, smoke, parent, seed=0):
    args = ARGS.copy()
    args[args.index("--seed") + 1] = str(seed)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(HERE / "compare.py"),
        "train",
        *args,
        "--experiment",
        name,
        "--output",
        str(folder),
        "--steps",
        str(20 if smoke else STEPS if parent else 10000),
    ]
    if seed:
        cmd.append("--verify-resume")
    if parent:
        cmd += ["--init-checkpoint", str(parent)]
    if smoke and not (folder / "latest.pt").is_file():
        cmd += ["--stop-after", "10"]
    return cmd


def validate(name, folder, smoke, config):
    end = 20 if smoke else STEPS
    p = read_json(folder / "protocol.json")
    cell = TRAIN[name]
    stats = read_json(folder / f"step-{end}.json")
    expected = {
        "experiment": name,
        "steps": end,
        "polarity": cell.protocol(),
        "loss": "fusion_terms_v1+" + cell.loss,
        "init_checkpoint_sha256": config["checkpoints"][cell.parent],
        "gate_lr": config["gate_lr"] if cell.parent == "E2" else None,
    }
    for k in ("seed", "batch", "world", "patch_size", "outer_lr", "split_manifest_sha256"):
        expected[k] = config[k]
    original = read_json(OUT / cell.architecture / "protocol.json")
    for k in ("workers", "amp", "vit_sha256", "routes", "conflict_map"):
        expected[k] = original.get(k)
    if cell.parent == "E2":
        for k in ("frozen_sha256", "shared_sha256"):
            expected[k] = original[k]
    for k, value in expected.items():
        if p.get(k) != value:
            raise ValueError(f"{name} mismatch: {k}")
    if not stats["frozen_verified"] or stats["step"] != end:
        raise ValueError(f"{name} incomplete final verification")
    if smoke:
        if (
            not stats["reload_verified"]
            or stats["resumed_from"] != 10
            or read_json(folder / "step-10.json")["step"] != 10
        ):
            raise ValueError(f"{name} failed smoke resume or reload")
    elif not (folder / "500_G.pth").is_file():
        raise ValueError(f"Missing 500-step snapshot for {name}")
    if cell.loss != "L0" and not (
        0 < stats["valid_edge_fraction"] <= 1 and stats["output_grad_norm_ratio"] > 0
    ):
        raise ValueError(f"{name} inactive contrast loss")
    for key, value in config["batches"].items():
        if int(key.split("-")[1]) <= end and (folder / f"batch-{key}.sha256").read_text().strip() != value:
            raise ValueError(f"{name} mismatched crop {key}")
    if not (folder / "final.pt").is_file():
        raise ValueError(f"Missing state for {name}")
    return digest(folder / f"{end}_G.pth")


def environment():
    env = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TORCH_HOME=str(assets.TORCH_HOME),
        XDG_CACHE_HOME=str(assets.CACHE / "cache-run"),
    )
    env.pop("LD_LIBRARY_PATH", None)
    return env


def schedule(root, names, lock, maximum, command, verify, *, smoke=False):
    """Reserve two idle cards per process group through both parts of the resume test."""
    root.mkdir(parents=True, exist_ok=True)
    pending, active, failed, done, since = [], {}, [], {}, {}
    for name in names:
        folder = root / name
        if (folder / "final.pt").exists():
            done[name] = verify(name, folder)
        else:
            pending.append(name)

    def launch(name, cards, uuids):
        folder = root / name
        folder.mkdir(exist_ok=True)
        cmd = command(name, folder)
        stage = "10" if "--stop-after" in cmd else "20" if smoke else "train"
        print(time.ctime(), root.name, name, stage, cards, flush=True)
        with (folder / "train.log").open("a") as log:
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
                env=dict(environment(), CUDA_VISIBLE_DEVICES=",".join(uuids)),
            )
        active[name] = (proc, cards, uuids, stage)

    while True:
        for name, (proc, cards, uuids, stage) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[name]
            folder = root / name
            try:
                if proc.returncode:
                    raise RuntimeError(f"exit {proc.returncode}, see {folder}/train.log")
                if stage == "10":
                    if not (folder / "latest.pt").is_file():
                        raise RuntimeError("Missing step-10 resume state")
                    launch(name, cards, uuids)
                    continue
                done[name] = verify(name, folder)
                print(time.ctime(), root.name, name, "verified", flush=True)
            except (KeyError, ValueError, OSError, RuntimeError) as exc:
                failed.append(name)
                print(time.ctime(), name, repr(exc), flush=True)
        busy = {i for _, cards, _, _ in active.values() for i in cards}
        free = idle() if pending and len(busy) + 2 <= maximum else {}
        now = time.monotonic()
        since = {i: since.get(i, now) for i in free if i not in busy}
        pool = [i for i, t in since.items() if now - t >= 5][: maximum - len(busy)]
        while pending and len(pool) >= 2:
            cards, pool = pool[:2], pool[2:]
            launch(pending.pop(0), cards, [free[i] for i in cards])
        running = {n: {"pid": p.pid, "cards": c, "stage": k} for n, (p, c, _, k) in active.items()}
        atomic_json(
            root / "jobs.json", {"active": running, "pending": pending, "failed": failed, "done": done}
        )
        if not active and not pending:
            break
        time.sleep(2)
    if failed:
        raise SystemExit(f"Inspect logs before resuming: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gpus", type=int, choices=(2, 4, 6), default=6)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(environment())
    os.environ.pop("LD_LIBRARY_PATH", None)
    RUN.mkdir(parents=True, exist_ok=True)
    with (OUT / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = manifest()
        immutable(RUN / "manifest.json", config)
        for smoke in (True, False):
            schedule(
                RUN / "smoke" if smoke else RUN,
                ORDER,
                lock,
                args.max_gpus,
                lambda n, d, smoke=smoke: train_command(n, d, smoke, checkpoint(TRAIN[n].parent)),
                lambda n, d, smoke=smoke: validate(n, d, smoke, config),
                smoke=smoke,
            )
            if args.smoke_only:
                return
        if not args.train_only:
            from polarity_suite import evaluate_suite

            evaluate_suite(RUN, lock, args.max_gpus)


if __name__ == "__main__":
    main()
