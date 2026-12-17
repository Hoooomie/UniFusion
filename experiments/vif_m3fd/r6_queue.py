"""DAG construction. Matrix comparisons are never scheduling dependencies."""

import fcntl
from r6_common import (
    HERE,
    OUT,
    PY,
    SIZES,
    DIAG,
    FIRST,
    parts,
    read,
    check,
    sha,
    train,
    cell,
    save,
    init_g,
    utc,
)
from run_r4 import schedule


def task(jobs, c, k, d="", after=(), cards=None):
    key = ".".join(filter(None, (c, d, k)))
    if cards is None:
        cards = (
            2
            if k in ("straight", "resume", "train", "calibrate", "pilot")
            else 0
            if k in ("verify", "classical", "stats")
            else 1
        )
    jobs[key] = dict(kind=k, cell=c, ds=d, deps=list(after), gpus=cards)
    return key


def add_train(jobs, arms, seeds=range(3), arch="F2", after=()):
    for arm in arms:
        c = cell(arm, 0, arch)
        tests = [task(jobs, c, m, after=after) for m in ("straight", "resume")]
        verify = task(jobs, c, "verify", after=tests)
        for s in seeds:
            task(jobs, cell(arm, s, arch), "train", after=[verify])


def first():
    jobs = {}
    c = cell("B1")
    tests = [task(jobs, c, m) for m in ("straight", "resume")]
    verify = task(jobs, c, "verify", after=tests)
    task(jobs, "dense", "pilot", after=[verify])
    add_train(jobs, FIRST, after=[verify])
    return jobs


def command(run, j):
    kind, c, d = j["kind"], j["cell"], j["ds"]
    base = [PY, "-Bu"]
    if kind in ("straight", "resume", "verify", "train", "pilot", "calibrate"):
        return base + [str(HERE / "r6_worker.py"), str(run), c, kind]
    return base + [str(HERE / "r6_eval.py"), str(run), c, kind, d]


def validate(run, j):
    k, c, d = j["kind"], j["cell"], j["ds"]
    if k == "pilot":
        return sha(run / "trials" / c / "result.json")
    if k == "calibrate":
        return sha(run / "calibration" / parts(c)[0] / "results.json")
    if k == "verify":
        file = train(run, c, "straight").parent / "verified.json"
        check(read(file)["fingerprints"] == 40 and read(file)["ema"], file)
        return sha(file)
    if k in ("train", "straight", "resume"):
        path = train(run, c, k)
        end = 2000 if k == "train" else 20
        f = path / f"{end}_G.pth"
        p = read(path / "protocol.json")
        digest = sha(f)
        check(
            p["cell"] == c
            and p["parent"] == sha(init_g(c))
            and p["steps"] == end
            and read(f.with_suffix(".json"))
            == dict(step=end, sha256=digest, protocol=p)
            and read(path / "verified.json")["sha256"] == digest
            and (path / "final.pt").is_file(),
            path,
        )
        check(all((path / f"grad-{n}.json").is_file() for n in DIAG if n <= end), path)
        return digest
    from r6_validate import output

    return output(run, c, k, d)


def group(arm):
    return (
        "projection"
        if arm in ("C4", "C5")
        else "sparse"
        if arm.startswith("P") or arm.startswith("J")
        else "dense"
    )


def queue(run, jobs, limit=8, width=4, label="first"):
    if not jobs:
        return

    def key(j):
        if j["kind"] != "train":
            return None
        a, l, s = parts(j["cell"])
        g = group(l)
        f = run / "trials" / g / "result.json"
        if (
            a == "F2"
            and l != "C6"
            and f.exists()
            and read(f)["faster"]
            and read(f)["exact"]
        ):
            return g

    def priority(j):
        return {
            "pilot": 0,
            "calibrate": 0,
            "straight": 1,
            "resume": 1,
            "train": 2,
            "render": 3,
            "FCOS": 4,
            "segment": 4,
            "FRCNN": 4,
            "iqa": 5,
            "costs": 6,
        }.get(j["kind"], 7)

    save(run / "phases" / (label + ".json"), jobs)
    with (OUT / "suite.lock").open("a") as suite:
        fcntl.flock(suite, fcntl.LOCK_EX)
        save(run / "current.json", dict(phase=label, when=utc()))
        try:
            schedule(
                run,
                jobs,
                limit,
                width,
                (suite.fileno(),),
                validate=validate,
                command=command,
                priority=priority,
                reserve=2,
                pair_key=key,
            )
        except ValueError:
            if not any(j.get("status") == "failed" for j in jobs.values()):
                raise
        finally:
            save(run / "phases" / (label + ".json"), jobs)
