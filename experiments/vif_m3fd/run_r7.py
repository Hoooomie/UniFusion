"""Offline R7 sweep. Run from repository root using the local venv."""

import argparse, fcntl, shlex, sys, shutil
from pathlib import Path
from collections import Counter
from r6_common import read, save, check, sha, utc, PY, work, train
from r7_common import BASE, REPORT, matrix, OLD
from r7_checks import preflight
from r7_queue import checks, stage


def status(run):
    jobs = {k: j for f in (run / "phases").glob("*.json") for k, j in read(f).items()}
    if (run / "jobs.json").exists():
        jobs.update(read(run / "jobs.json"))
    print(
        read(run / "current.json") if (run / "current.json").exists() else {},
        flush=True,
    )
    for kind in ["all", "train", "stats"]:
        print(
            kind,
            Counter(
                j.get("status")
                for j in jobs.values()
                if kind == "all" or j["kind"] == kind
            ),
        )
    print(
        "issues",
        [k for k, j in jobs.items() if j.get("status") in ("failed", "blocked")],
    )
    return jobs


def estimate(run, entries):
    rows = []
    for x in entries:
        if not (run / "done" / (x.id + ".stats.json")).exists():
            continue
        state = read(train(run, x.id) / "step-2000.json")
        fs = {
            f.stat().st_ino: f.stat().st_size
            for p in (work(run, x.id), train(run, x.id))
            for f in p.rglob("*")
            if f.is_file()
        }
        rows.append(
            dict(
                id=x.id,
                train_s=state["seconds"],
                peak_mib=state["peak_mib"],
                eval_worker_s=sum(
                    read(f)["seconds"]
                    for f in (run / "done").glob(x.id + ".*.json")
                    if not f.name.endswith(".train.json")
                ),
                bytes=sum(fs.values()),
            )
        )
    save(run / "pilot_costs.json", rows)
    return max([r["bytes"] for r in rows] + [512 * 1024**2])


def execute(run, args):
    from r7_stats import replay
    from r7_queue import TESTS

    if not (run / "replay.json").exists():
        replay(run)
    for c, digest in read(run / "replay.json").items():
        check(sha(work(OLD, c) / "stats.npz") == digest, c)
    checks(run, args.max_gpus, args.per_gpu)
    for arm in TESTS:
        check((run / "done" / f"R7-F2-{arm}-s0.verify.json").exists(), arm)
    if args.phase == "checks":
        return
    fixed = list(matrix().values())

    def batch(phase, entries):
        stage(run, entries, phase, args.max_gpus, args.per_gpu)
        status(run)

    def publish(phase):
        from r7_report import report

        if (
            phase != "all"
            and (REPORT / run.name / phase / "audit.json").is_file()
            and read(REPORT / run.name / phase / "audit.json")["status"] == "passed"
        ):
            return
        report(run, phase)

    first = [x for x in fixed if x.phase == "first"]
    batch("first-pilot", first[:10])
    size = estimate(run, [first[0], first[9]])
    publish("first-pilot")
    if args.phase == "first-pilot":
        return
    for phase in ("first", "main"):
        batch(
            phase,
            first[10:] if phase == "first" else [x for x in fixed if x.phase == phase],
        )
        publish(phase)
        if args.phase == phase:
            return
    from r7_select import order, extra

    for phase in order(run):
        items = [x for x in fixed if x.phase == phase]
        if shutil.disk_usage(run).free < 30 * 2**30 + size * len(items):
            save(run / (phase + "-skipped.json"), dict(reason="disk reserve"))
            continue
        batch(phase, items)
        publish(phase)
        if args.phase == phase:
            return
    for phase in ("matched", "f4"):
        batch(phase, extra(run, phase))
        publish(phase)
        if args.phase == phase:
            return
    publish("all")
    save(run / "current.json", dict(phase="finished", when=utc()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices="preflight run resume status report audit".split())
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--phase",
        default="all",
        choices="checks x first-pilot first main complete constant matched f4 all".split(),
    )
    p.add_argument("--max-gpus", type=int, default=8, choices=range(2, 9))
    p.add_argument("--per-gpu", type=int, default=4, choices=range(1, 5))
    a = p.parse_args()
    run = a.run.resolve()
    check(run.parent == BASE and not (REPORT / run.name).is_symlink(), run)
    if a.action == "status":
        return status(run)
    if a.action == "preflight":
        return preflight(None)
    if a.phase == "x":
        check(a.action in ("audit", "report"), "x is a report snapshot only")
    if a.action == "run":
        run.mkdir(parents=True, exist_ok=False)
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (run / "commands.log").open("a") as log:
            print(utc(), shlex.join([PY, "-Bu", *sys.argv]), file=log)
        if a.action in ("report", "audit"):
            from r7_report import report, audit

            return (report if a.action == "report" else audit)(run, a.phase)
        preflight(run)
        execute(run, a)


if __name__ == "__main__":
    main()
