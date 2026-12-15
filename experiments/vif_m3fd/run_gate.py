"""Resumable seed-0 gate suite. Only acquire idle GPUs; never exceed six devices."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from gate_routes import BASELINES, VALUE_RUNS

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "runs/vif_m3fd/gate-s0"
REFERENCE = ROOT / "checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth"
SPLIT = HERE / "splits/m3fd-3690-300.json"
CONFLICT_RUNS = ("A10", "A11", "A1R")
ORDER = ("E2", "A01", "A00", "Aref", "A0R", "E0", "E3")
ARGS = [
    "--variant",
    "original",
    "--optimization",
    "bilevel",
    "--rec-depth",
    "4",
    "--batch",
    "16",
    "--inner-lr",
    "8e-4",
    "--seed",
    "0",
    "--workers",
    "3",
    "--patch-size",
    "128",
    "--split-manifest",
    str(SPLIT),
]


def query(*fields, mode="gpu"):
    lines = subprocess.check_output(
        ["nvidia-smi", f"--query-{mode}=" + ",".join(fields), "--format=csv,noheader,nounits"], text=True
    )
    return [[x.strip() for x in line.split(",")] for line in lines.splitlines() if line.strip()]


def idle():
    busy = {row[0] for row in query("gpu_uuid", mode="compute-apps")}
    available = {}
    allow = os.environ.get("CUDA_VISIBLE_DEVICES")
    for index, uuid, mib, util in query("index", "uuid", "memory.used", "utilization.gpu"):
        if allow is not None and not {index, uuid}.intersection(allow.split(",")):
            continue
        if uuid not in busy and int(mib) < 1024 and int(util) == 0:
            available[index] = uuid
    return available


def steps(name):
    return 2000 if name.startswith(("A", "B")) else 10000


def checkpoint(name):
    return REFERENCE if name == "E0-old" else OUT / name / f"{steps(name)}_G.pth"


def trained(name, smoke=False):
    folder = (OUT / "smoke" if smoke else OUT) / name
    n = 20 if smoke else steps(name)
    return (folder / "final.pt").is_file() and (folder / f"{n}_G.pth").is_file()


def command(kind, name):
    folder = (OUT / "smoke" if kind == "smoke" else OUT) / name
    folder.mkdir(exist_ok=True, parents=True)
    if kind == "analyze":
        return [sys.executable, str(HERE / "gate_eval.py"), name], folder / "analysis.log"
    mode, world = ("test", 1) if kind == "test" else ("train", 2)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world}",
        str(HERE / "compare.py"),
        mode,
        *ARGS,
        "--experiment",
        name.split("-")[0],
        "--output",
        str(folder),
        "--steps",
        str(20 if kind == "smoke" else steps(name)),
    ]
    if kind == "smoke" and name in ("A01", "A11", *VALUE_RUNS) and not (folder / "latest.pt").exists():
        cmd.extend(["--stop-after", "10"])
    if mode == "test":
        cmd.extend(["--checkpoint", str(checkpoint(name))])
    elif name.startswith(("A", "B")):
        cmd.extend(["--init-checkpoint", str(checkpoint("E2"))])
    return cmd, folder / f"{mode}.log"


def tasks(skip_eval=False, conflict=False, value_grid=False):
    order = VALUE_RUNS if value_grid else CONFLICT_RUNS if conflict else ORDER
    for name in order:
        if trained(name) or (name.startswith(("A", "B")) and not trained("E2")):
            continue
        yield ("train" if trained(name, smoke=True) else "smoke"), name, 2
    if skip_eval:
        return
    for name in order if conflict or value_grid else ("E0-old", *order):
        if name != "E0-old" and not trained(name):
            continue
        folder = OUT / name
        if not (folder / "eval-rank0.json").exists():
            yield "test", name, 1
        elif not (folder / "analysis.json").exists():
            yield "analyze", name, 1


def run(running=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--smoke-only", action="store_true", help="Check fresh runs and resume tests only")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--conflict",
        action="store_true",
        help="Only run A10, A11 and A1R using the existing seed-0 E2 checkpoint",
    )
    suite.add_argument("--value-grid", action="store_true", help="Run B01–B12 with a shared E2 parent")
    parser.add_argument("--max-gpus", type=int, choices=range(2, 7), default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.conflict or args.value_grid:
        if not trained("E2"):
            parser.error("This suite needs the completed E2 run including 10000_G.pth")
        p = json.loads((OUT / "E2/protocol.json").read_text())
        if p.get("experiment") != "E2" or p.get("seed") != 0 or p.get("steps") != 10000:
            parser.error("Expected the original seed-0 E2 parent")
        if args.value_grid and not args.train_only:
            for name in BASELINES:
                if not (OUT / name / "stats.json").is_file():
                    parser.error(f"Missing baseline results for {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    mutex = (OUT / "suite.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prefix = "value-" if args.value_grid else "conflict-" if args.conflict else ""
    status = OUT / f"{prefix}jobs.json"
    running, failed = dict(running or {}), set()
    since = {}
    env = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TORCH_HOME=str(ROOT / ".experiment-tmp/torch"),
        XDG_CACHE_HOME=str(ROOT / ".experiment-tmp/cache-run"),
    )
    env.pop("LD_LIBRARY_PATH", None)
    while True:
        for name, (job, cards, kind) in list(running.items()):
            if job.poll() is not None:
                print(time.ctime(), kind, name, "exit", job.returncode, flush=True)
                if job.returncode:
                    failed.add(name)
                del running[name]
        pending = [
            (kind, n, size)
            for kind, n, size in tasks(args.train_only or args.smoke_only, args.conflict, args.value_grid)
            if n not in running and n not in failed
            if not args.smoke_only or kind == "smoke"
        ]
        if not pending and not running:
            break
        reserved = {i for _, cards, _ in running.values() for i in cards}
        free = idle()
        since = {i: since.get(i, time.monotonic()) for i in free if i not in reserved}
        pool = [i for i, t in since.items() if time.monotonic() - t >= 10][: args.max_gpus - len(reserved)]
        for kind, name, size in pending:
            if name in running or size > len(pool):
                continue
            cards, pool = pool[:size], pool[size:]
            cmd, log = command(kind, name)
            print(time.ctime(), kind, name, cards, flush=True)
            with log.open("a") as stream:
                child = subprocess.Popen(
                    cmd,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=dict(env, CUDA_VISIBLE_DEVICES=",".join(free[i] for i in cards)),
                    pass_fds=(mutex.fileno(),),
                )
            running[name] = (child, cards, kind)
        state = {n: {"pid": p.pid, "cards": c, "stage": k} for n, (p, c, k) in running.items()}
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps({"active": state, "failed": sorted(failed), "idle": free}, indent=2))
        tmp.replace(status)
        time.sleep(5)
    status.write_text(json.dumps({"active": {}, "failed": sorted(failed)}))
    if failed:
        raise SystemExit(f"Check logs and rerun to resume: {sorted(failed)}")
    if args.value_grid and not (args.train_only or args.smoke_only):
        print(time.ctime(), "aggregating the 16 value-grid cells", flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "gate_grid.py")], env=env, check=True)
        print(time.ctime(), "value-grid report ready", flush=True)


if __name__ == "__main__":
    run()
