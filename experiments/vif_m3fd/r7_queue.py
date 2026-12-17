"""Resource-aware R7 dependencies, persistent command trail and restart checks."""

import fcntl, shlex
from r6_common import (
    HERE,
    PY,
    OUT,
    DIAG,
    read,
    rows,
    save,
    sha,
    check,
    train,
    utc,
    SIZES,
)
from r6_queue import task
from run_r4 import schedule
from r7_common import matrix, protocol

TESTS = [
    "local_L2_B050_I20",
    "mean_L2_B050_I20",
    "shift_L2_B050_I20",
    "none_L8_B000_I20",
    "none_L1_B000_I17p5",
]
TRAIN = {"train", "straight", "resume", "verify", "pilot", "regression"}


def command(run, j):
    k, c, d = j["kind"], j["cell"], j["ds"]
    if k in TRAIN:
        cmd = [PY, "-Bu", str(HERE / "r7_worker.py"), str(run), c, k]
    else:
        cmd = [PY, "-Bu", str(HERE / "r7_eval.py"), str(run), c, k, d]
    with (run / "commands.log").open("a") as f:
        print(utc(), shlex.join(cmd), file=f)
    return cmd


def validate(run, j):
    k, c, d = j["kind"], j["cell"], j["ds"]
    if k == "regression":
        for n in [0, 1]:
            f = run / f"regression-{n}.csv"
            check(len(rows(f)) == 196, f)
        return sha(run / "regression-0.csv") + sha(run / "regression-1.csv")
    if k == "pilot":
        return sha(run / "trials/dense/result.json")
    if k == "verify":
        f = train(run, c, "straight").parent / "verified.json"
        check(read(f)["fingerprints"] == 40 and read(f)["ema"], f)
        return sha(f)
    if k in TRAIN:
        p = train(run, c, k)
        x = matrix(run)[c]
        end = 2000 if k == "train" else 20
        pro = protocol(run, x, end)
        g = p / f"{end}_G.pth"
        digest = sha(g)
        check(
            read(p / "protocol.json") == pro
            and read(g.with_suffix(".json"))
            == dict(step=end, sha256=digest, protocol=pro)
            and read(p / "verified.json")["sha256"] == digest
            and (p / "final.pt").is_file()
            and read(p / f"step-{end}.json")["reload_verified"],
            c,
        )
        check(all((p / f"grad-{n}.json").is_file() for n in DIAG if n <= end), c)
        return digest
    from r7_eval import validate_output

    return validate_output(run, c, k, d)


def queue(run, jobs, label, limit=8, width=4):
    if not jobs:
        return
    paired = run / "trials/dense/result.json"
    ok = paired.exists() and read(paired)["exact"] and read(paired)["faster"]

    def key(j):
        if ok and j["kind"] == "train" and j["cell"].startswith("R7-F2-"):
            return "dense"

    def priority(j):
        return {
            "pilot": 0,
            "train": 1,
            "render": 2,
            "FCOS": 3,
            "FRCNN": 3,
            "segment": 3,
            "iqa": 4,
        }.get(j["kind"], 5)

    path = run / "phases" / (label + ".json")
    with (OUT / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save(run / "current.json", dict(phase=label, when=utc()))
        try:
            schedule(
                run,
                jobs,
                limit,
                width,
                (lock.fileno(),),
                validate=validate,
                command=command,
                priority=priority,
                reserve=2,
                pair_key=key,
            )
        except ValueError:
            if not any(j.get("status") == "failed" for j in jobs.values()):
                raise
            if label == "checks":
                raise
        finally:
            save(path, jobs)


def checks(run, limit=8, width=4):
    jobs = {}
    reg = task(jobs, "regression", "regression", cards=2)
    task(jobs, "dense", "pilot", after=[reg])
    for arm in TESTS:
        c = f"R7-F2-{arm}-s0"
        tests = [task(jobs, c, m, after=[reg]) for m in ("straight", "resume")]
        task(jobs, c, "verify", after=tests)
    queue(run, jobs, "checks", limit, width)


def stage(run, entries, label, limit, width):
    jobs = {}
    missing = read(run / "missing.json")
    for x in entries:
        if "parent-" + x.reference in missing or x.source_cell:
            continue
        task(jobs, x.id, "train")
    for x in entries:
        c = x.id
        if c + ".train" not in jobs:
            continue
        deps = [c + ".train"]
        end = []
        for d in SIZES:
            render = task(jobs, c, "render", d, deps)
            for k in (
                "classical",
                "iqa",
                *{"M3FD": ("FCOS", "FRCNN"), "MSRS": ("segment",)}.get(d, ()),
            ):
                if k not in missing:
                    end.append(task(jobs, c, k, d, [render]))
        task(jobs, c, "costs", after=deps)
        task(jobs, c, "stats", after=end)
    queue(run, jobs, label, limit, width)
