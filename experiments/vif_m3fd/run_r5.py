"""Round five. Run the DINO control first, then the shallow fusion ablations."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

from r3_common import HERE, OUT, PY, check, read, save, sha, utc
from r4_data import CLASSICAL, PERCEPTUAL, SIZES, indexed, pairs
from r5_archive import check_replay
from r5_data import (
    cells,
    checkpoint,
    folder,
    old,
    original,
    predictions,
    split,
    work,
)
from r5_train import LOSSES, NEW, preflight
from run_r4 import schedule

SMOKE = ("straight", "resume", "verify")


def tasks(stage):
    jobs = {}

    def add(kind, c, ds="", deps=()):
        key = ".".join(filter(None, (c, ds, kind)))
        jobs[key] = {
            "kind": kind,
            "cell": c,
            "ds": ds,
            "deps": list(deps),
            "gpus": 0
            if kind in ("verify", "classical")
            else 2
            if kind in ("straight", "resume", "train")
            else 1,
        }
        return key

    def trains(a, l, after):
        c = f"s0-{a}-{l}"
        tests = [add(m, c, deps=after[:1]) for m in SMOKE[:2]]
        verified = add("verify", c, deps=tests)
        return [add("train", f"s{s}-{a}-{l}", deps=[verified, *after[s : s + 1]]) for s in range(3)]

    if stage != "fusion":
        trains("DINO", "VIS", [])
    if stage != "control":
        for a in NEW:
            parents = trains(a, "parent", [])
            for l in LOSSES:
                trains(a, l, parents)
    for c in cells(stage):
        deps = [] if old(c) else [c + ".train"]
        add("costs", c, deps=deps)
        if not old(c):
            for d in SIZES:
                render = add("render", c, d, deps)
                for k in ("classical", "iqa", *{"M3FD": ("FRCNN", "FCOS"), "MSRS": ("segment",)}.get(d, ())):
                    add(k, c, d, [render])
    return jobs


def smoke_file(run, j):
    _, a, l = split(j["cell"])
    f = run / "smoke" / a / l
    return (f if j["kind"] == "verify" else f / j["kind"]) / "verified.json"


def validate(run, j):
    k, c, d = j["kind"], j["cell"], j["ds"]
    if k == "replay":
        check_replay(run, c)
        return sha(run / "regression" / (c + ".json"))
    if k == "train":
        return checkpoint(run, c)
    if k in SMOKE:
        f = smoke_file(run, j)
        state = read(f)
        if k == "verify":
            check(state["maximum_absolute_difference"] <= 1e-5 and state["fingerprints"] == 40, f)
        else:
            check(sha(f.parent / "20_G.pth") == state["sha256"], f)
        return sha(f)
    path = work(run, c, d)
    if k == "costs":
        f = path / "costs.json"
        check(read(f)["sha256"] == checkpoint(run, c), f)
    elif k == "render":
        f = path / "metrics-rank0.csv"
        check(read(path / "render.json") == {"sha256": checkpoint(run, c), "dataset": d}, f)
        check(set(original(run, c, d)) == {p.stem for p in (path / "fused").glob("*.png")}, f)
    elif k in ("FRCNN", "FCOS"):
        f = predictions(run, c, k)
        check(set(read(f)) == set(pairs(d)), f)
    else:
        f = path / (("segmentation" if k == "segment" else k) + ".csv")
        indexed(f, pairs(d), {"classical": CLASSICAL, "iqa": PERCEPTUAL, "segment": ()}[k])
    return sha(f)


def command(run, j):
    c, k = j["cell"], j["kind"]
    if k in (*SMOKE, "train"):
        return list(map(str, [PY, "-Bu", HERE / "r5_train.py", run, *split(c), k]))
    return [PY, "-Bu", str(HERE / "r5_eval.py"), str(run), k, c, j["ds"]]


def adopt(run, jobs):
    for key, j in jobs.items():
        marker = run / "done" / (key + ".json")
        if marker.exists() or j["kind"] not in (*SMOKE, "train"):
            continue
        f = folder(run, j["cell"]) / "verified.json" if j["kind"] == "train" else smoke_file(run, j)
        if f.is_file():
            save(
                marker,
                dict(
                    **j,
                    key=key,
                    sha256=validate(run, j),
                    status="done",
                    recovered=utc(),
                    seconds=read(f).get("seconds"),
                ),
            )


def priority(j):
    k = j["kind"]
    _, a, l = split(j["cell"])
    if a == "DINO":
        return (0, k != "train", k != "render")
    if k in ("train", "straight", "resume"):
        return (1, l == "parent", NEW.index(a), k == "train")
    return (2, k != "render", k == "costs")


def paired_tuning(run):
    """Opt in only with an exact-match pilot on an existing parent."""
    root = run / "paired-ddp"
    config = root / "enabled.json"
    if not config.is_file():
        return None
    from r5_ddp import compare_timings
    from r5_train import parent

    policy = read(config)
    probe = read(root / "request.json")
    arch, seed = probe["architecture"], probe["seed"]
    check(arch in NEW and seed in range(3) and set(policy["architectures"]) <= set(NEW), config)
    f = root / f"s{seed}-{arch}" / "result.json"
    # A fresh queue starts before its optional pilot has reported.
    enabled = None

    def key(job):
        nonlocal enabled
        s, a, loss = split(job["cell"])
        if job["kind"] != "train" or loss not in LOSSES or a not in policy["architectures"]:
            return None
        if enabled is None:
            if not f.is_file():
                return None
            data = read(f)
            enabled = (
                data["exact"]
                and data["architecture"] == arch
                and data["seed"] == seed
                and compare_timings(data)["faster"]
                and data["parent_sha256"] == sha(parent(run, seed, arch))
            )
        return (s, a) if enabled else None

    return key


def queue(run, jobs, args, lock):
    with (OUT / "suite.lock").open("a") as suite:
        fcntl.flock(suite, fcntl.LOCK_EX)
        locks = (lock.fileno(), suite.fileno())
        missing = {}
        for j in jobs.values():
            c = j["cell"]
            if j["kind"] != "costs" or not old(c):
                continue
            if (run / "regression" / (c + ".json")).exists():
                check_replay(run, c)
            else:
                missing[c + ".replay"] = {"kind": "replay", "cell": c, "ds": "", "deps": [], "gpus": 1}
        if missing:
            schedule(run, missing, args.max_gpus, 1, locks, validate=validate, command=command)
        adopt(run, jobs)
        schedule(
            run,
            jobs,
            args.max_gpus,
            args.per_gpu,
            locks,
            validate=validate,
            command=command,
            priority=priority,
            reserve=2,
            pair_key=paired_tuning(run),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "init", "run", "resume", "report", "audit"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--phase", choices=("control", "fusion", "all"), default="all")
    ap.add_argument("--max-gpus", type=int, choices=range(2, 9), default=8)
    ap.add_argument("--per-gpu", type=int, choices=(1, 2, 3, 4), default=4)
    args = ap.parse_args()
    run = args.run.resolve()
    jobs = tasks(args.phase)
    print(len(jobs), dict(Counter(j["kind"] for j in jobs.values())), flush=True)
    if args.action == "plan":
        return
    check(run.parent == OUT.parent / "r5", run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(run)
        if args.action in ("init", "run", "resume"):
            file = run / "manifest.json"
            spec = {"tasks": tasks("all"), "counts": SIZES, "inputs": read(run / "preflight.json")}
            if file.exists():
                check(read(file) == spec, file)
            else:
                save(file, spec)
            if args.action == "init":
                return
            if args.phase == "all":
                from r5_report import destination, publish

                done = destination(run, "control") / "audit.json"
                if not done.exists() or read(done)["status"] != "passed":
                    queue(run, tasks("control"), args, lock)
                    publish(run, "control")
            queue(run, jobs, args, lock)
        from r5_report import publish

        publish(run, args.phase, audit_only=args.action == "audit")


if __name__ == "__main__":
    main()
