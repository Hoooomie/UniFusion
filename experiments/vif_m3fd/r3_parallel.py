"""Place independent evaluations on a freshly acquired device as one pair."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time


def card_groups(pending, slots, width):
    """Keep priority order. Share only when it can admit another job."""
    work = [j for j in pending if j["gpus"]]

    def eligible(j):
        return j["stage"] in ("m3fd", "msrs") and j["gpus"] == 1 and not j.get("retry")

    while work and slots:
        first = work.pop(0)
        n = first["gpus"]
        if n > slots:
            continue
        group = [first]
        if width == 2 and eligible(first) and n + sum(j["gpus"] for j in work) > slots:
            other = [j for j in work if eligible(j)]
            if other:
                second = next((j for j in other if j["stage"] == first["stage"]), other[0])
                group.append(second)
                work.remove(second)
        slots -= n
        yield group


def gpu_shares(active):
    """Split each card-second equally among the workers that used that card."""
    counts = Counter(c for _, cards, _, _ in active.values() for c in cards)
    return {k: sum(1 / counts[c] for c in cards) for k, (_, cards, _, _) in active.items()}


@contextmanager
def solo_profile():
    """Serialize CUDA setup and timing. Neither peer renders before both finish timing."""
    value = os.environ.get("R3_PROFILE_GROUP")
    if not value:
        yield
        return
    folder = Path(value)
    slot = int(os.environ["R3_PROFILE_SLOT"])
    with (folder / "exclusive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
        (folder / f"{slot}.ready").touch()
    deadline = time.monotonic() + 180
    while not (folder / f"{1 - slot}.ready").exists():
        if (folder / "failed").exists() or time.monotonic() >= deadline:
            raise RuntimeError("Evaluation peer unavailable for exclusive profiling")
        time.sleep(0.05)


def benchmark(run, path):
    """Compare the same 80 renderings on one GPU, without touching experiment outputs."""
    import tempfile
    import subprocess
    import sys
    from r3_common import read, sha

    trial = Path(tempfile.mkdtemp(prefix="trial-", dir=path))
    results = {}
    for test in ("serial", "parallel"):
        group = trial / test
        group.mkdir()
        t = time.monotonic()
        ps = []
        for slot, loss in enumerate(("VIS", "Lconf")):
            env = dict(os.environ)
            if test == "parallel":
                env.update(R3_PROFILE_GROUP=str(group), R3_PROFILE_SLOT=str(slot))
            p = subprocess.Popen([sys.executable, "-Bu", __file__, run, group / loss, loss], env=env)
            ps.append(p)
            if test == "serial":
                p.wait()
        status = [p.wait() for p in ps]
        if any(status):
            raise RuntimeError(f"{test} rendering failed: {status}")
        elapsed = time.monotonic() - t
        records = [read(group / loss / "render.json") for loss in ("VIS", "Lconf")]
        wall = (
            sum(r["render_seconds"] for r in records)
            if test == "serial"
            else (max(r["render_end"] for r in records) - min(r["render_start"] for r in records))
        )
        results[test] = dict(render_seconds=wall, elapsed=elapsed, images_per_second=80 / wall)
        print(test, results[test], flush=True)
    original = trial / "serial"
    files = sorted(original.glob("*/fused/*.png"))
    matched = sum(sha(p) == sha(trial / "parallel" / p.relative_to(original)) for p in files)
    metrics_equal = all(
        sha(original / loss / f) == sha(trial / "parallel" / loss / f)
        for loss in ("VIS", "Lconf")
        for f in ("metrics-rank0.csv", "diagnostics.csv")
    )
    speed = results["serial"]["render_seconds"] / results["parallel"]["render_seconds"]
    return dict(
        **results,
        speedup=speed,
        elapsed_speedup=results["serial"]["elapsed"] / results["parallel"]["elapsed"],
        png_equal=matched,
        metrics_equal=metrics_equal,
        trial=trial.name,
        enabled=matched == len(files) == 80
        and metrics_equal
        and speed > 1
        and results["serial"]["elapsed"] > results["parallel"]["elapsed"],
    )


if __name__ == "__main__":
    import sys
    import cv2
    from r3_common import read, save
    from r3_eval import evaluate

    cv2.setNumThreads(1)
    run = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.mkdir()
    key = f"s0__A11__{sys.argv[3]}__native.m3fd"
    job = read(run / "matrix.json")[key]
    job["path"] = str(dest)
    save(dest / "render.json", evaluate(run, job, render_sample=40))
