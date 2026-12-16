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
from run_gate import idle, query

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


def groups(ready, slots, width, pair_key=None):
    """Pair light inference or explicitly eligible sibling fine-tunes on idle cards."""
    pool = list(ready)

    def share(j):
        return j["kind"] in SHARED and not j.get("retry")

    while pool and slots:
        first = pool.pop(0)
        if first["gpus"] > slots:
            continue
        group = [first]
        if first["gpus"] == 2 and width > 1 and pair_key and not first.get("retry"):
            key = pair_key(first)
            # Prefer separate pairs if there is no work competing for those cards.
            if key is not None and 2 + sum(j["gpus"] for j in pool) > slots:
                partner = next(
                    (j for j in pool if j["gpus"] == 2 and not j.get("retry") and pair_key(j) == key),
                    None,
                )
                if partner is not None:
                    group.append(partner)
                    pool.remove(partner)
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


def backfill(ready, running, width, headroom):
    """Fill vacancies on cards already reserved for this queue's light jobs."""
    cards = {}
    for j in running:
        for card in j["cards"]:
            cards.setdefault(card, []).append(j)

    def shared(j):
        return j["gpus"] == 1 and j["kind"] in SHARED and not j.get("retry")

    pool = [j for j in ready if j["status"] == "pending" and shared(j)]
    for card in sorted(cards, key=lambda u: len(cards[u])):
        current = cards[card]
        if card not in headroom or len(current) >= width or not all(map(shared, current)):
            continue
        counts = Counter(j["kind"] for j in current)
        # Bound image processing pools and large perceptual models, then mix in
        # downstream probes. Add at most one process per card per polling cycle.
        choices = [
            j for j in pool
            if counts[j["kind"]] < (2 if j["kind"] in ("render", "iqa") else width)
        ]
        if choices:
            extra = min(choices, key=lambda j: counts[j["kind"]])
            pool.remove(extra)
            yield extra, [card]


def light_cards():
    # Only affects additional slots. Initial admission still requires idle().
    return {
        uuid for uuid, free, util in query("uuid", "memory.free", "utilization.gpu")
        if free.isdigit() and util.isdigit() and int(free) >= 16384 and int(util) < 75
    }


def schedule(run, jobs, limit, width, locks, *, validate=None, command=None, priority=None, reserve=0, attached=None, pair_key=None):
    validate = validate or check_job
    command = command or worker_command
    for folder in ("logs", "done"):
        (run / folder).mkdir(exist_ok=True)
    for key, j in jobs.items():
        j.update(key=key, status="pending")
        marker = run / "done" / (key + ".json")
        if marker.exists():
            saved = read(marker)
            check(saved["sha256"] == validate(run, j), f"Changed output {key}")
            j.update(saved)
    active = {}
    # A scheduler handoff can preserve in-flight workers. Keep their GPU reservations
    # and run the same output checks as for newly launched processes on completion.
    for key, (state, process, started) in (attached or {}).items():
        j = jobs[key]
        check(j["status"] == "pending" and state["status"] == "running", key)
        check(all(j[field] == state[field] for field in ("kind", "cell", "ds", "deps", "gpus", "key")), key)
        check(len(state["cards"]) == j["gpus"] and state["pid"] == process.pid, key)
        j.update(state)
        active[key] = process, started

    def launch(j, cards):
        key = j["key"]
        cfg = env()
        cfg["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
        cfg.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if j["kind"] == "iqa":
            cfg["PYTHONPATH"] = str(IQA_PATH)
        cmd = command(run, j)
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
                digest = validate(run, j)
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
        if pair_key and width > 1 and gpu:
            # Let the sibling's final CPU validation finish before allocating GPUs.
            verifying = {
                pair_key(j) for j in jobs.values()
                if j["status"] == "pending" and j["gpus"] == 2 and pair_key(j) is not None
                and any(k in active and jobs[k]["kind"] == "verify" for k in j["deps"])
                and all(jobs[k]["status"] == "done" or k in active for k in j["deps"])
            }
            gpu = [j for j in gpu if pair_key(j) not in verifying]
        if gpu and len(busy) < limit:
            gpu.sort(key=priority or (lambda j: (j["kind"] != "train", j["kind"] != "render", j["kind"] == "costs")))
            if reserve and limit > reserve and any(j["gpus"] == 1 for j in gpu):
                # Interleave completed models' evaluations with long two-card training jobs.
                training = len({tuple(jobs[k]["cards"]) for k in active if jobs[k]["gpus"] == 2})
                keep = max(0, (limit - reserve) // 2 - training)
                pairs = [j for j in gpu if j["gpus"] == 2]
                gpu = pairs[:keep] + [j for j in gpu if j["gpus"] == 1] + pairs[keep:]
            free = [u for u in idle().values() if u not in busy][: limit - len(busy)]
            if free:
                still_idle = set(idle().values())
                free = [u for u in free if u in still_idle]
            for group in groups(gpu, len(free), min(width, 2), pair_key):
                count = group[0]["gpus"]
                if count == 2 and len(group) == 2:
                    print(utc(), "paired fine-tunes", [j["key"] for j in group], free[:count], flush=True)
                for j in group:
                    launch(j, free[:count])
                free = free[count:]
        if width > 2 and any(j["kind"] in SHARED and j["status"] == "pending" for j in gpu):
            running = [jobs[k] for k in active]
            if any(j["kind"] in SHARED for j in running):
                for j, cards in backfill(gpu, running, width, light_cards()):
                    launch(j, cards)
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
