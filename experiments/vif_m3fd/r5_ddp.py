"""Measure two independent fine-tunes on the same two GPUs without touching formal outputs."""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from r3_common import ROOT, check, read, save, sha, utc
from r4_train import fingerprints
from r5_train import LOSSES, command, parent

STEPS = 500


def timed_train(run, seed, arch, loss, folder):
    folder.mkdir(parents=True, exist_ok=False)
    args = command(run, seed, arch, loss, folder) + ["--stop-after", str(STEPS)]
    save(folder / "command.json", args)
    start = time.monotonic()
    print(utc(), "begin", folder, flush=True)
    with (
        (folder / "train.log").open("w") as log,
        subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT) as job,
    ):
        try:
            code = job.wait(timeout=240)
        except subprocess.TimeoutExpired:
            # torchrun handles SIGTERM and shuts down its own process group.
            job.terminate()
            job.wait(timeout=60)
            raise
        check(code == 0, (folder, code))
    wall = time.monotonic() - start
    stats = read(folder / f"step-{STEPS}.json")
    records = [
        json.loads(s[6:]) for s in (folder / "train.log").read_text().splitlines() if s.startswith("TRAIN ")
    ]
    check(stats["step"] == STEPS and stats["resumed_from"] == 0, folder)
    warm = next(x for x in records if x["step"] == 100)
    summary = {
        "wall_s": wall,
        "training_s": stats["seconds"],
        "steady_s": stats["seconds"] - warm["seconds"],
        "peak_mib": stats["peak_mib"],
        "loss": stats["loss"],
        "checkpoint_sha256": sha(folder / "latest.pt"),
    }
    save(folder / "timing.json", summary)
    print(utc(), "end", folder, summary, flush=True)
    return summary


def verify_pair(folder, seed, loss, digest):
    import torch

    roots = [folder / mode / loss for mode in ("serial", "parallel")]
    for root in roots:
        fingerprints(root, seed, [1, 20, 200])
    a, b = [torch.load(p / "latest.pt", map_location="cpu", weights_only=True) for p in roots]
    check(a["step"] == b["step"] == STEPS and a["protocol"] == b["protocol"], roots)
    protocol = a["protocol"]
    check(protocol["init_checkpoint_sha256"] == digest and protocol["r3"]["loss"] == loss, roots)
    check(protocol["world"] == 2 and protocol["batch"] == 16 and protocol["steps"] == 2000, roots)
    for key in ("model", "optimizer", "ema", "scheduler"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0, equal_nan=False)
    check(a["stats"]["loss"] == b["stats"]["loss"], roots)


def compare_timings(results):
    serial, parallel = (results[k] for k in ("serial", "parallel"))
    wall = serial["wall_s"] / parallel["wall_s"]

    def ratio(metric):
        return sum(x[metric] for x in serial["jobs"].values()) / max(
            x[metric] for x in parallel["jobs"].values()
        )

    steady = ratio("steady_s")
    return {
        "wall_speedup": wall,
        "training_speedup": ratio("training_s"),
        "steady_speedup": steady,
        "faster": wall > 1 and steady > 1,
    }


def trial(run, seed, arch, output):
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    check(len(set(cards)) == len(cards) == 2, cards)
    g = parent(run, seed, arch)
    digest = sha(g)
    check(read(g.parent / "verified.json")["sha256"] == digest, g)
    data = {
        "seed": seed,
        "architecture": arch,
        "cards": cards,
        "steps": STEPS,
        "parent_sha256": digest,
        "started": utc(),
    }
    save(output / "input.json", data)
    for mode, n in (("serial", 1), ("parallel", 2)):
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=n) as pool:
            futures = {
                loss: pool.submit(timed_train, run, seed, arch, loss, output / mode / loss) for loss in LOSSES
            }
            jobs = {loss: future.result() for loss, future in futures.items()}
        data[mode] = {"jobs": jobs, "wall_s": time.monotonic() - start}
        save(output / (mode + ".json"), data[mode])
    for loss in LOSSES:
        verify_pair(output, seed, loss, digest)
    data.update(compare_timings(data), exact=True, finished=utc())
    save(output / "result.json", data)
    print(utc(), "pilot passed", compare_timings(data), flush=True)


def requested_trial(run, seed, arch, loss, mode):
    if mode != "straight" or loss != "L0":
        return
    root = run / "paired-ddp"
    request = root / "request.json"
    if not request.is_file() or read(request) != {"seed": seed, "architecture": arch}:
        return
    output = root / f"s{seed}-{arch}"
    if output.exists():
        return
    output.mkdir(parents=True)
    try:
        trial(run, seed, arch, output)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, AssertionError, KeyError) as error:
        # A failed optional probe must not mark an otherwise valid formal job as failed.
        save(output / "failed.json", {"error": repr(error), "time": utc()})
        print(utc(), "pilot failed, keeping independent fine-tunes", repr(error), flush=True)


if __name__ == "__main__":
    import sys

    trial(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]).resolve())
