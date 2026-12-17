"""R6 stages, paired funding decisions and standalone jobs. No test metric affects a training loss."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, sys
from r6_common import (
    P,
    A,
    CORE,
    EXTRA,
    MIX,
    FIRST,
    DIAG,
    HERE,
    ROOT,
    PY,
    R5,
    REF,
    cell,
    parts,
    train,
    work,
    read,
    save,
    sha,
    utc,
    check,
    SIZES,
)
from r6_queue import task, add_train, queue
from r3_common import env
from r4_iqa import IQA_PATH

PRIMARY = ("M3FD|FCOS|People_AP50", "MSRS|LRASPP|person_IoU")
SECONDARY = ("MSRS|LRASPP|car_IoU", "M3FD|FCOS|mAP50_95", "M3FD|FRCNN|mAP50_95")
PSET = (*P, "P4R", "P4S")
BASES = [cell(b, s, a) for a in ("F2", "F4") for b in ("B0", "B1") for s in range(3)]


def cached(run, c):
    f = work(run, c) / "summary.json"
    g = f.parent / "stats.npz"
    return f.exists() and g.exists() and read(f)["sha256"] == sha(g)


def baselines(run):
    def measure(c):
        if not cached(run, c):
            with (run / "logs" / (c + ".baseline.log")).open("a") as fp:
                subprocess.run(
                    [PY, "-Bu", str(HERE / "r6_stats.py"), str(run), c],
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        return (c, sha(work(run, c) / "stats.npz"))

    with ThreadPoolExecutor(4) as pool:
        results = dict(pool.map(measure, BASES))
    save(run / "cache/baselines.json", results)


def prepare(run, stage):
    import time
    # A standalone CPU preparer may have been launched alongside the first GPU wave.
    pid=run/(stage+'.pid')
    if pid.is_file():
        marker=Path('/proc')/str(int(pid.read_text()))/'cmdline'
        while marker.exists():
            try:
                if str(run).encode() not in marker.read_bytes():break
            except FileNotFoundError:break
            time.sleep(3)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    if stage == "baselines":
        return baselines(run)
    name, extra = {
        "q": ("maps", []),
        "rel": ("geometry", ["32"]),
        "mix": ("mix", ["14"]),
        "proj": ("project", []),
        "review": ("review", []),
        "inspect": ("inspect", []),
    }[stage]
    out = run / stage if stage in ("review", "inspect") else run / "cache" / stage
    if (out / "ready.json").is_file():
        return
    cfg = env()
    cfg.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(IQA_PATH),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = [PY, "-Bu", str(HERE / f"r6_{name}.py"), str(run), *extra]
    with (run / "logs" / (stage + ".prepare.log")).open("a") as fp:
        print(utc(), cmd, file=fp, flush=True)
        subprocess.run(
            cmd, env=cfg, cwd=ROOT, check=True, stdout=fp, stderr=subprocess.STDOUT
        )


def start_preparation(run, pool):
    def chain(*steps):
        for stage in steps:
            prepare(run, stage)

    def rel():
        prepare(run, "rel")
        with ThreadPoolExecutor(4) as workers:
            list(
                workers.map(
                    lambda k: prepare(run, k),
                    ["review", "inspect", "proj", "baselines"],
                )
            )

    return pool.submit(rel), pool.submit(chain, "q", "mix")


def evaluate(jobs, run, c, missing=None):
    missing = missing or {}
    mix = parts(c)[1].startswith("M")
    deps = []
    if not mix:
        if c + ".train" in jobs:
            deps = [c + ".train"]
        elif not (train(run, c) / "verified.json").is_file():
            return
    end = []
    for ds in ("M3FD", "MSRS") if mix else SIZES:
        render = task(jobs, c, "render", ds, deps)
        for k in (
            "classical",
            "iqa",
            *{"M3FD": ("FCOS", "FRCNN"), "MSRS": ("segment",)}.get(ds, ()),
        ):
            if k not in missing:
                end.append(task(jobs, c, k, ds, [render]))
    if not mix:
        task(jobs, c, "costs", after=deps)
    if not missing:
        task(jobs, c, "stats", after=end)


def qualify(deltas):
    # Input is in percentage points and always relative to the seed-matched B1.
    outcome = []
    for j, key in enumerate(PRIMARY + SECONDARY):
        v = [r[key] for r in deltas]
        means = {k: sum(r[k] for r in deltas) / len(deltas) for k in PRIMARY}
        gain = sum(v) / len(v)
        if (
            gain >= 0.5
            and min(means.values()) >= -0.3
            and sum(x > 0 for x in v) >= len(v) // 2 + 1
        ):
            outcome.append((int(j < 2), gain, key))
    return max(outcome, default=None)


def decision(run, arm, seeds):
    deltas = []
    for s in seeds:
        cs = [cell(l, s) for l in (arm, "B1")]
        if not all(cached(run, c) for c in cs):
            return dict(eligible=None, reason="missing results")
        a, b = [read(work(run, c) / "summary.json")["metrics"] for c in cs]
        deltas.append({k: 100 * (a[k] - b[k]) for k in PRIMARY + SECONDARY})
    return dict(eligible=qualify(deltas), deltas=deltas)


def remaining(run, args):
    missing = read(run / "missing.json")
    issues = {}

    def run_jobs(label, jobs):
        queue(run, jobs, args.max_gpus, args.per_gpu, label)
        for k, j in jobs.items():
            if j["status"] != "done":
                issues[k] = j.get("error", j["status"])
        save(run / "issues.json", issues)

    def stage(label, arms, seeds=range(3), arch="F2", include=(), pilots=()):
        jobs = {}
        add_train(jobs, arms, seeds, arch)
        for trial in pilots:
            a, b = {"sparse": ("P4", "P2"), "projection": ("C4", "C5")}[trial]
            if a in arms and b in arms:
                task(jobs, trial, "pilot", after=[cell(x) + ".verify" for x in [a, b]])
        for c in [*include, *[cell(l, s, arch) for l in arms for s in seeds]]:
            evaluate(jobs, run, c, missing)
        run_jobs(label, jobs)

    def calibrate(a):
        c = cell("P4", 0, a)
        jobs = {}
        task(jobs, c, "calibrate")
        run_jobs("calibration-" + a, jobs)
        path = run / "calibration" / a / "results.json"
        return read(path) if path.exists() else dict(skip=list(PSET))

    def mixes():
        if not (run / "cache/mix/ready.json").exists():
            return
        for s in range(3):
            for a in ("F2", "F4"):
                jobs = {}
                for arm in MIX:
                    evaluate(jobs, run, cell(arm, s, a), missing)
                run_jobs(f"mix-{a}-{s}", jobs)

    if args.phase == "mix":
        mixes()
        return
    if not (run / "cache/rel/ready.json").exists():
        prepare(run, "rel")
    if not (run / "cache/q/ready.json").exists():
        prepare(run, "q")
    cal = calibrate("F2")
    for step in ("review", "inspect"):
        prepare(run, step)
    p = [a for a in PSET if a not in cal["skip"]]
    if any(x in cal["skip"] for x in ("P3", "P5")):
        save(
            run / "coverage-review.json",
            dict(
                review=cal,
                action="diagnostic only after checking crop and connection counts",
            ),
        )
    first_cells = [cell(l, s) for l in FIRST for s in range(3)]
    stage("core", p + list(A), include=first_cells, pilots=["sparse"])
    if not (run / "cache/baselines.json").exists():
        baselines(run)
    from r6_report import publish

    publish(run, False, "core")
    if args.phase == "core":
        return

    def decide(arms, seeds):
        return {arm: decision(run, arm, seeds) for arm in arms}

    gates = decide(CORE, range(3))
    extras = [
        x for x in EXTRA if x[0] != "J" and not (x[0] == "P" or x in ("C4", "C5"))
    ]
    if "P4" in p:
        extras.extend(x for x in EXTRA if x.startswith("P"))
        if (run / "cache/proj/ready.json").exists():
            extras += ["C4", "C5"]
        for l, other in [("J1", "C3"), ("J2", "A4")]:
            if gates["P4"]["eligible"] and gates[other]["eligible"]:
                extras.append(l)
    smoke = train(run, cell("B1"), "straight")
    if not any(
        (read(f)["parameters"]["cos"][0][3] or 0) < 0 for f in smoke.glob("grad-*.json")
    ):
        extras.remove("C6")
    c3 = [
        read(f)["extra"]["map"] for f in (run / "train").glob("R6-F2-C3-*/grad-*.json")
    ]
    if c3 and (
        sum(x[2] for x in c3) / len(c3) < 0.01 or sum(x[3] for x in c3) / len(c3) > 0.8
    ):
        extras.append("CX")
    save(run / "selection.json", dict(core=gates, seed0=extras))
    stage("extra-s0", extras, [0], pilots=["projection"])
    screening = decide(extras, [0])
    more = [x for x in extras if screening[x]["eligible"]]
    if set(more) & {"C4", "C5"}:
        more = sorted(set(more) | {"C4", "C5"})
    if more:
        stage("extra-s12", more, [1, 2])
    gates.update(decide(more, range(3)))
    best = sorted(
        [l for l in gates if gates[l]["eligible"]],
        key=lambda l: (-gates[l]["eligible"][0], -gates[l]["eligible"][1], l),
    )[:2]
    save(
        run / "selection.json", dict(three=gates, seed0=screening, extend=more, F4=best)
    )
    if best:
        if any(l.startswith(("P", "J")) or l in ("C4", "C5") for l in best):
            f4 = calibrate("F4")
            best = [l for l in best if l not in f4["skip"]]
        stage("transfer", best, arch="F4")
    publish(run, False, "formal")
    mixes()
    publish(run)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
