"""Offline-only R6 scheduler."""

import argparse, fcntl, sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from r6_common import DOC, BASE, PY, CORE, EXTRA, MIX, preflight, check, read, save, utc
from r6_queue import first, queue


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices="plan preflight init run resume status report audit".split()
    )
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--phase", default="all", choices=["first", "all", "core", "mix"])
    p.add_argument("--max-gpus", type=int, default=8, choices=range(2, 9))
    p.add_argument("--per-gpu", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    r = args.run.resolve()
    check(r.parent == BASE, r)
    if args.action == "plan":
        print("F2", CORE, EXTRA, "post-mix", len(MIX) * 6, "primary", len(CORE) * 3)
        return
    if args.action == "status":
        jobs = {k: j for f in (r / "phases").glob("*.json") for k, j in read(f).items()}
        if (r / "jobs.json").exists():
            jobs.update(read(r / "jobs.json"))
        print(Counter(j.get("status", "pending") for j in jobs.values()))
        print(
            "training",
            Counter(
                j.get("status", "pending")
                for j in jobs.values()
                if j["kind"] == "train"
            ),
        )
        print([k for k, j in jobs.items() if j.get("status") in ("running", "failed")])
        return
    if args.action == "preflight":
        preflight(None)
        return
    r.mkdir(exist_ok=True, parents=True)
    with (r / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (r / "commands.log").open("a") as out:
            print(utc(), PY, *sys.argv, file=out)
        if args.action in ("report", "audit"):
            from r6_report import publish

            return publish(r, args.action == "audit")
        missing = preflight(r)
        if args.action == "init":
            return
        from r6_stages import remaining, start_preparation

        with ThreadPoolExecutor(2) as pool:
            fut = start_preparation(r, pool) if args.phase != "first" else ()
            if args.phase != "mix":
                jobs = first()
                for k, j in list(jobs.items()):
                    if (
                        j["kind"] == "train"
                        and "parent-R6-F2-B1-" + j["cell"].split("-")[-1] in missing
                    ):
                        del jobs[k]
                queue(r, jobs, args.max_gpus, args.per_gpu)
            if args.phase == "first":
                return
            fut[0].result()
            if args.phase == "mix":
                fut[1].result()
            remaining(r, args)
            fut[1].result()


if __name__ == "__main__":
    main()
