"""Resumable four-dataset benchmark. Run from the repository root."""

import argparse
import fcntl
import subprocess
import time
from collections import Counter
from pathlib import Path

from r3_common import HERE, OUT, PY, ROOT, check, env, read, save, sha, utc
from r4_data import (
    CELLS,
    CLASSICAL,
    PERCEPTUAL,
    SIZES,
    history,
    indexed,
    original,
    pairs,
    split,
    verify_checkpoint,
    verify_inputs,
    work,
)
from r4_iqa import HASHES, IQA_PATH, weights
from run_gate import idle

SHARED = {"render", "FRCNN", "FCOS", "segment", "iqa"}


def tasks(cells=CELLS):
    result = {}

    def add(kind, cell, ds="", deps=()):
        key = ".".join(filter(None, (cell, ds, kind)))
        result[key] = {
            "kind": kind,
            "cell": cell,
            "ds": ds,
            "deps": list(deps),
            "gpus": {"train": 2, "classical": 0}.get(kind, 1),
        }
        return key

    for cell in cells:
        fresh = cell in ("s1-E0ft", "s2-E0ft")
        parent = [add("train", cell)] if fresh else []
        add("costs", cell, deps=parent)
        for ds in SIZES:
            deps = [] if history(cell, ds) else [add("render", cell, ds, parent)]
            if ds == "M3FD":
                if fresh:
                    add("FRCNN", cell, ds, deps)
                if split(cell)[1] == "E0ft":
                    add("FCOS", cell, ds, deps)
            if ds == "MSRS" and fresh:
                add("segment", cell, ds, deps)
            for kind in ("classical", "iqa"):
                add(kind, cell, ds, deps)
    return result


def check_job(run, job):
    k, c, d = job["kind"], job["cell"], job["ds"]
    folder = work(run, c, d)
    if k == "train":
        return verify_checkpoint(run, c)["sha256"]
    if k == "costs":
        f = folder / "costs.json"
        check(read(f)["sha256"] == verify_checkpoint(run, c)["sha256"], f)
    elif k == "render":
        f = folder / "metrics-rank0.csv"
        check(read(folder / "render.json")["sha256"] == verify_checkpoint(run, c)["sha256"], f)
        check(set(original(run, c, d)) == {p.stem for p in (folder / "fused").glob("*.png")}, f)
    elif k in ("FRCNN", "FCOS"):
        f = folder / ("predictions.json" if k == "FRCNN" else "predictions-fcos.json")
        check(set(read(f)) == set(pairs(d)), f)
    else:
        f = folder / (("segmentation" if k == "segment" else k) + ".csv")
        indexed(f, pairs(d), {"classical": CLASSICAL, "iqa": PERCEPTUAL, "segment": ()}[k])
    return sha(f)


def worker_command(run, job):
    base = [PY, "-Bu"]
    if job["kind"] == "train":
        return base + [str(HERE / "r4_train.py"), str(run), str(split(job["cell"])[0])]
    return base + [str(HERE / "r4_eval.py"), str(run), job["kind"], job["cell"], job["ds"]]


def groups(ready, slots, width):
    """Pack only independent inference jobs. Profile and DDP never share a GPU."""
    pool = list(ready)

    def share(j):
        return j["kind"] in SHARED and not j.get("retry")

    while pool and slots:
        first = pool.pop(0)
        if first["gpus"] > slots:
            continue
        group = [first]
        if width == 2 and share(first) and len(pool) >= slots:
            candidates = [j for j in pool if share(j)]
            if candidates:
                companion = next(
                    (j for j in candidates if (first["kind"] == "iqa") != (j["kind"] == "iqa")), candidates[0]
                )
                group.append(companion)
                pool.remove(companion)
        yield group
        slots -= first["gpus"]


def schedule(run, jobs, limit, width, locks):
    for folder in ("logs", "done"):
        (run / folder).mkdir(exist_ok=True)
    for key, j in jobs.items():
        j.update(key=key, status="pending")
        marker = run / "done" / (key + ".json")
        if marker.exists():
            saved = read(marker)
            check(saved["sha256"] == check_job(run, j), f"Changed output {key}")
            j.update(saved)
    active = {}

    def launch(j, cards):
        key = j["key"]
        cfg = env()
        cfg["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
        cfg.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if j["kind"] == "iqa":
            cfg["PYTHONPATH"] = str(IQA_PATH)
        cmd = worker_command(run, j)
        print(utc(), "start", key, cards, flush=True)
        log = run / "logs" / (key + ".log")
        with log.open("a") as out:
            print(utc(), cmd, file=out, flush=True)
            p = subprocess.Popen(cmd, cwd=ROOT, env=cfg, stdout=out, stderr=out, pass_fds=locks)
        j.update(status="running", started=utc(), cards=cards, pid=p.pid)
        active[key] = (p, time.monotonic())

    last = None
    while True:
        for key, (p, start) in list(active.items()):
            if p.poll() is None:
                continue
            del active[key]
            j = jobs[key]
            try:
                check(p.returncode == 0, f"Exit {p.returncode}, see logs/{key}.log")
                digest = check_job(run, j)
                j.update(status="done", finished=utc(), seconds=time.monotonic() - start, sha256=digest)
                save(run / "done" / (key + ".json"), j)
            except (ValueError, KeyError, OSError) as error:
                n = j.get("retry", 0) + 1
                j.update(status="pending" if n < 2 else "failed", retry=n, error=str(error))
            print(utc(), key, j["status"], j.get("error", ""), flush=True)
        ready = []
        for j in jobs.values():
            if j["status"] != "pending":
                continue
            states = [jobs[key]["status"] for key in j["deps"]]
            if any(s in ("failed", "blocked") for s in states):
                j.update(status="blocked")
            elif all(s == "done" for s in states):
                ready.append(j)
        cpu = sum(jobs[key]["gpus"] == 0 for key in active)
        for j in [x for x in ready if not x["gpus"]][: max(0, 2 - cpu)]:
            launch(j, [])
        busy = {card for k in active for card in jobs[k]["cards"]}
        gpu = [j for j in ready if j["gpus"]]
        if gpu and len(busy) < limit:
            gpu.sort(key=lambda j: (j["kind"] != "train", j["kind"] != "render", j["kind"] == "costs"))
            free = [u for u in idle().values() if u not in busy][: limit - len(busy)]
            if free:
                still_idle = set(idle().values())
                free = [u for u in free if u in still_idle]
            for group in groups(gpu, len(free), width):
                count = group[0]["gpus"]
                for j in group:
                    launch(j, free[:count])
                free = free[count:]
        counts = Counter(j["status"] for j in jobs.values())
        if counts != last:
            print(utc(), dict(counts), flush=True)
        save(run / "jobs.json", jobs)
        last = counts
        if not active and not ready:
            break
        time.sleep(3)
    check(counts["done"] == len(jobs), dict(counts))


def init(run, fetch):
    run.mkdir(exist_ok=True, parents=True)
    weights(fetch)
    inputs = verify_inputs()
    models = {c: verify_checkpoint(run, c) for c in CELLS if c not in ("s1-E0ft", "s2-E0ft")}
    spec = {"assets": inputs, "checkpoints": models, "counts": SIZES, "iqa": HASHES, "tasks": tasks()}
    file = run / "manifest.json"
    if file.exists():
        check(read(file) == spec, "Input manifest changed")
    else:
        save(file, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("init", "plan", "run", "resume", "report", "audit"))
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--max-gpus", type=int, choices=range(2, 9), default=8)
    ap.add_argument("--per-gpu", type=int, choices=(1, 2), default=2)
    ap.add_argument("--fetch-iqa", action="store_true")
    args = ap.parse_args()
    run = args.run.resolve()
    jobs = tasks()
    if args.action == "plan":
        print(dict(Counter(j["kind"] for j in jobs.values())))
        print("Images", sum(SIZES[j["ds"]] for j in jobs.values() if j["kind"] == "render"))
        return
    if args.action in ("init", "run", "resume"):
        init(run, args.fetch_iqa)
    if args.action == "init":
        return
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action in ("run", "resume"):
            with (OUT / "suite.lock").open("a") as suite:
                fcntl.flock(suite, fcntl.LOCK_EX)
                schedule(run, jobs, args.max_gpus, args.per_gpu, (lock.fileno(), suite.fileno()))
        from r4_audit import audit
        from r4_report import report

        if args.action != "audit":
            report(run)
        audit(run)


if __name__ == "__main__":
    main()
