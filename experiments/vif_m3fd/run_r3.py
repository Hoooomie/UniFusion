"""Reproducible R3 queue. Run from the checkout. All workers use a pinned snapshot."""

import argparse
import datetime
import fcntl
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from r3_common import (
    HERE,
    OUT,
    PY,
    REPORTS,
    ROOT,
    SPLIT,
    check,
    env,
    parent,
    read,
    rows,
    save,
    sha,
    utc,
)
from run_gate import idle
from r3_parallel import card_groups, gpu_shares


PLAN = ROOT / "docs/第三轮实验计划_6xH100_10h.md"


def gpu_limit(run, requested):
    if requested is not None:
        return requested
    manifest = run / "manifest.json"
    limit = read(manifest).get("max_gpus", 6) if manifest.is_file() else 6
    check(type(limit) is int and 1 <= limit <= 8, "invalid saved GPU limit")
    return limit


def design():
    md = PLAN.read_text(encoding="utf-8")
    return json.loads(re.search(r"~~~json\n(.*?)\n~~~", md, re.S)[1])


def matrix(spec):
    result = {}
    for b in spec["blocks"]:
        for s, m, l, t in itertools.product(*(b[k] for k in ("seeds", "models", "losses", "token_modes"))):
            opts = dict(seed=s, model=m, loss=l, token_mode=t)
            key = spec["id"].format(**opts)
            check(key not in result, key)
            result[key] = dict(**opts, block=b["block"], extra="none")
    check(len(result) == 40 and sum(x["block"].startswith("C") for x in result.values()) == 24, "matrix size")
    return result


def snapshot(run, tag):
    file = run / "code" / (tag + ".zip")
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(file.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED) as z:
            # Include loader code only. Never traverse local datasets or archive directories.
            for p in sorted((ROOT / "data").glob("*.py")):
                z.write(p, p.relative_to(ROOT))
            for top in ("data/loaders", "utils", "models", "Metric", "experiments/vif_m3fd"):
                for p in sorted((ROOT / top).rglob("*.py")):
                    z.write(p, p.relative_to(ROOT))
            for p in (SPLIT, PLAN, ROOT / "models/backbones/dinov3/LICENSE.md"):
                z.write(p, p.relative_to(ROOT))
        file.with_suffix(".part").replace(file)
    digest = sha(file)
    tmp = Path(tempfile.mkdtemp(prefix="uf-r3-"))
    with zipfile.ZipFile(file) as z:
        z.extractall(tmp)
    shared = (
        "data/M3FD", "data/MSRS", "data/archives", "weights",
        "reports", "runs", ".experiment-tmp", "checkpoints",
    )
    for k in shared:
        (tmp / k).symlink_to(ROOT / k, target_is_directory=True)
    return tmp, digest


def command(run, job, code, stop=None):
    path = Path(job["path"])
    stage = job["stage"]
    e = code / "experiments/vif_m3fd"
    if stage not in ("parent", "train", "smoke"):
        return list(map(str, [PY, "-Bu", e / "r3_worker.py", run, job["id"]]))
    s = job["seed"]
    args = [
        PY,
        "-Bu",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        e / "compare.py",
        "train",
        "--variant",
        "original",
        "--optimization",
        "bilevel",
        "--rec-depth",
        4,
        "--batch",
        16,
        "--inner-lr",
        "8e-4",
        "--experiment",
        job["model"],
        "--workers",
        3,
        "--patch-size",
        128,
        "--seed",
        s,
        "--amp",
        "--split-manifest",
        SPLIT,
        "--save-every",
        100,
        "--verify-resume",
        "--output",
        path,
    ]
    if stage == "parent":
        args += ["--steps", 10000, "--outer-lr", "2e-4"]
    else:
        args += [
            "--steps",
            20 if stage == "smoke" else 2000,
            "--init-checkpoint",
            parent(run, s),
            "--r3-loss",
            job["loss"],
            "--r3-token-mode",
            job["token_mode"],
            "--r3-extra",
            job["extra"],
            "--outer-lr",
            "2e-5",
            "--gate-lr",
            "2e-4",
            "--lr-final-multiplier",
            1,
        ]
        if job["extra"] in ("matched", "scrambled"):
            args += ["--r3-adapter", run / "extensions" / job["extra"] / "adapter.pt"]
    if stop:
        args += ["--stop-after", stop]
    return list(map(str, args))


def jobs_for(run, only_parents, pipeline_extensions=False):
    jobs = {}

    def add(key, stage, path, n, dep=(), **kw):
        jobs[key] = dict(id=key, stage=stage, path=str(path), gpus=n, deps=list(dep), status="pending", **kw)

    for s in (0, 1, 2):
        add(f"E2-s{s}", "parent", run / "parents" / f"s{s}", 2, seed=s, block="parents", model="E2")
    jobs["E2-s0"].update(status="reused", sha256=sha(parent(run, 0)), source=str(parent(run, 0)))
    if not only_parents:
        from r3_design import populate

        populate(run, add, matrix(read(run / "design.json")), pipeline_extensions=pipeline_extensions)
    return jobs


def alive(pid, stamp):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split()
        return stat[21] == stamp and stat[2] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def watchdog(run, pid, stamp):
    # Only signal groups with a matching start tick, and only after a lost controller.
    while alive(pid, stamp):
        time.sleep(20)
        if (run / "shutdown").exists():
            return
        if (run / "heartbeat").exists() and time.time() - (run / "heartbeat").stat().st_mtime > 1800:
            save(run / "stalled", utc())
    if (run / "shutdown").exists():
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for j in read(run / "jobs.json").values():
            if j["status"] == "running" and alive(j["pid"], j["stamp"]) and os.getpgid(j["pid"]) == j["pid"]:
                os.killpg(j["pid"], sig)
        time.sleep(60)


def validate(run, j):
    p = Path(j["path"])
    if j["stage"] in ("parent", "train", "smoke"):
        end = {"parent": 10000, "train": 2000, "smoke": 20}[j["stage"]]
        pro = read(p / "protocol.json")
        st = read(p / f"step-{end}.json")
        check(
            pro["seed"] == j["seed"]
            and pro["steps"] == end
            and pro["experiment"] == j["model"]
            and pro["split_manifest_sha256"] == sha(SPLIT)
            and st["step"] == end
            and st["frozen_verified"]
            and (p / "final.pt").is_file(),
            j["id"],
        )
        if j["stage"] != "parent":
            check(
                pro["init_checkpoint_sha256"] == sha(parent(run, j["seed"]))
                and pro["r3"]["loss"] == j["loss"],
                j["id"],
            )
            if end == 20:
                check(
                    st["reload_verified"] and st["resumed_from"] == (10 if j.get("resume_test") else 0),
                    j["id"],
                )
            else:
                check((p / "500_G.pth").exists(), j["id"])
        j["sha256"] = sha(p / f"{end}_G.pth")
    else:
        check((p / (j["stage"] + ".done.json")).is_file(), j["id"])


def select(jobs, selector=None, evaluate=False):
    if selector:
        target = selector if selector in jobs else selector + ".stats"
        check(target in jobs, f"Unknown task {selector}")
        needed = set()

        def visit(k):
            if k not in needed:
                needed.add(k)
                for dep in jobs[k]["deps"]:
                    visit(dep)

        visit(target)
    else:
        needed = set(jobs)
    if evaluate:
        needed = {k for k in needed if jobs[k]["stage"] in ("inject", "m3fd", "msrs", "stats")}
        for k in needed:
            jobs[k]["deps"] = [dep for dep in jobs[k]["deps"] if dep in needed]
    return {k: j for k, j in jobs.items() if k in needed}


def schedule(
    run, rep, only_parents, maximum, selector=None, evaluate=False, eval_per_gpu=1, pipeline_extensions=False
):
    code, digest = snapshot(run, "parents" if only_parents else "r3")
    jobs = select(jobs_for(run, only_parents, pipeline_extensions), selector, evaluate)
    if eval_per_gpu == 2 and not (only_parents or selector or evaluate):
        bench = dict(
            id="eval-throughput",
            stage="throughput",
            gpus=1,
            status="pending",
            path=str(run / "smoke/eval-throughput"),
            deps=["s0__A11__VIS__native.m3fd", "s0__A11__Lconf__native.m3fd"],
        )
        jobs = {bench["id"]: bench, **jobs}
    old = read(run / "jobs.json") if (run / "jobs.json").exists() else {}
    untouched = {k: v for k, v in old.items() if k not in jobs}

    def persist():
        save(run / "jobs.json", {**untouched, **jobs})

    for k, j in jobs.items():
        if j["stage"] in ("semantic", "spatial"):
            marker = Path(j["path"]) / (j["stage"] + ".done.json")
            if marker.is_file() and (marker.parent / "summary.csv").exists():
                j.update(status="done", **read(marker))
                continue
        if k in old and old[k]["status"] == "done":
            try:
                previous = old[k].get("sha256")
                validate(run, old[k])
                check(previous == old[k].get("sha256"), "digest changed")
                jobs[k] = old[k]
            except (ValueError, OSError, KeyError):
                pass
    persist()
    save(run / "matrix.json", {**untouched, **jobs})
    save(run / "source.json", dict(snapshot=digest, root=code, entry=sha(__file__)))
    manifest = read(run / "manifest.json")
    if manifest.get("max_gpus") != maximum:
        manifest.setdefault("gpu_limit_changes", []).append(
            dict(time=utc(), previous=manifest.get("max_gpus"), current=maximum)
        )
        manifest["max_gpus"] = maximum
    if "queue_ended" in manifest:
        manifest.setdefault("previous_queue_ends", []).append(manifest.pop("queue_ended"))
    save(run / "manifest.json", manifest)
    (run / "shutdown").unlink(missing_ok=True)
    (run / "stalled").unlink(missing_ok=True)
    (run / "heartbeat").touch()
    watcher = subprocess.Popen(
        [
            PY,
            "-B",
            __file__,
            "watch",
            "--run",
            run,
            "--controller",
            str(os.getpid()),
            Path("/proc/self/stat").read_text().split()[21],
        ],
        start_new_session=True,
    )
    active = {}
    since = {}
    last = 0
    history = rows(run / "timing.csv") if (run / "timing.csv").exists() else []
    lock = (OUT / "suite.lock").open("r")
    held = False
    next_report = False
    reporter = None
    devices = set()
    peak = 0
    peak_workers = 0
    accounted = time.monotonic()
    released = {}

    def accrue(now):
        nonlocal accounted
        for key, share in gpu_shares(active).items():
            jobs[key]["gpu_seconds"] += (now - accounted) * share
        accounted = now

    def report_command():
        return [PY, "-Bu", str(HERE / "run_r3.py"), "report", "--run", str(run), "--report", str(rep)]

    def refresh_manifest():
        m = read(run / "manifest.json")
        m.update(
            gpu_uuids=sorted(set(m.get("gpu_uuids", [])) | devices),
            peak_parallel=max(m.get("peak_parallel", 0), peak),
            peak_gpu_workers=max(m.get("peak_gpu_workers", 0), peak_workers),
            eval_per_gpu=eval_per_gpu,
            pipeline_extensions=pipeline_extensions,
            updated=utc(),
            code_sha256=digest,
        )
        save(run / "manifest.json", m)

    def launch(j, cards, group=None, slot=0):
        nonlocal peak, peak_workers
        devices.update(cards)
        occupied = {c for _, used, _, _ in active.values() for c in used} | set(cards)
        check(len(occupied) <= maximum, "physical GPU limit")
        peak = max(peak, len(occupied))
        k = j["id"]
        path = Path(j["path"])
        path.mkdir(exist_ok=True, parents=True)
        stop = 10 if j.get("resume_test") and not (path / "latest.pt").exists() else None
        args = command(run, j, code, stop)
        settings = dict(env(), CUDA_VISIBLE_DEVICES=",".join(cards), R3_REPORT=str(rep), R3_SOURCE=digest)
        if group:
            settings.update(R3_PROFILE_GROUP=group, R3_PROFILE_SLOT=str(slot))
        if j["stage"] in ("semantic", "spatial"):
            settings.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        if j["stage"] in ("smoke", "train"):
            j["parent_sha256"] = sha(parent(run, j["seed"]))
        with (path / (j["stage"] + ".log")).open("a") as stream:
            print(utc(), args, file=stream, flush=True)
            p = subprocess.Popen(
                args,
                cwd=ROOT,
                env=settings,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),) if cards else (),
            )
        j.update(
            status="running",
            gpu_seconds=0.0,
            profile_group=group,
            start=utc(),
            pid=p.pid,
            pgid=p.pid,
            stamp=Path(f"/proc/{p.pid}/stat").read_text().split()[21],
            cards=cards,
            argv=args,
            code=digest,
            cwd=str(ROOT),
            environment={
                k: settings[k]
                for k in (
                    "CUDA_VISIBLE_DEVICES",
                    "TORCH_HOME",
                    "TMPDIR",
                    "R3_REPORT",
                    "R3_SOURCE",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "R3_PROFILE_GROUP",
                    "R3_PROFILE_SLOT",
                )
                if k in settings
            },
        )
        accrue(time.monotonic())
        active[k] = (p, cards, accounted, stop)
        peak_workers = max(peak_workers, sum(bool(a[1]) for a in active.values()))
        with (run / "commands.jsonl").open("a") as f:
            print(json.dumps(j), file=f)
        print(utc(), k, cards, flush=True)
        persist()

    while True:
        changed = False
        now = time.monotonic()
        accrue(now)
        for k, (p, cards, start, stop) in list(active.items()):
            if p.poll() is None:
                continue
            del active[k]
            for card in cards:
                if not any(card in a[1] for a in active.values()):
                    released[card] = now
            j = jobs[k]
            if p.returncode and j.get("profile_group"):
                (Path(j["profile_group"]) / "failed").touch()
            j.update(end=utc(), exit=p.returncode, seconds=now - start)
            try:
                check(p.returncode == 0, f"exit {p.returncode}, see {j['path']}")
                if stop:
                    check((Path(j["path"]) / "latest.pt").exists(), "missing resume")
                    j.update(status="pending")
                else:
                    validate(run, j)
                    j.update(status="done")
            except Exception as exc:
                retry = j.get("retry", 0) + 1
                j.update(status="pending" if retry < 2 else "failed", reason=str(exc), retry=retry)
            if j["stage"] in ("stats", "spatial", "semantic"):
                next_report = True
            print(utc(), k, j["status"], j.get("reason", ""), flush=True)
            with (run / "commands.jsonl").open("a") as f:
                print(json.dumps(j), file=f)
            history.append(
                dict(
                    id=k,
                    stage=j["stage"],
                    status=j["status"],
                    seconds=now - start,
                    gpu_hours=j["gpu_seconds"] / 3600,
                    profile_group=j.get("profile_group") or "",
                    start=j["start"],
                    end=j["end"],
                    cards=" ".join(cards),
                )
            )
            save(run / "timing.csv", history)
            changed = True
        if next_report and (reporter is None or reporter.poll() is not None):
            persist()
            with (run / "report.log").open("a") as log:
                reporter = subprocess.Popen(
                    report_command(),
                    env=dict(env(), CUDA_VISIBLE_DEVICES=""),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            next_report = False
        pending = []
        for j in jobs.values():
            if j["status"] != "pending":
                continue
            if j["stage"] in ("semantic", "spatial"):
                folder = Path(j["path"])
                marker = folder / (j["stage"] + ".done.json")
                if marker.is_file() and (folder / "summary.csv").is_file():
                    j.update(status="done", **read(marker))
                    next_report = True
                    changed = True
                    continue
                if (folder / "external.json").exists():
                    proc = read(folder / "external.json")
                    if alive(proc["pid"], proc["stamp"]):
                        continue
            states = [jobs[k]["status"] for k in j["deps"]]
            if any(s in ("blocked", "failed") for s in states):
                j.update(status="blocked", reason="dependency failed")
                changed = True
            elif all(s in ("done", "reused") for s in states):
                pending.append(j)
        if not active and not pending:
            if any(j["status"] == "pending" for j in jobs.values()):
                if changed:
                    continue
                if any(
                    j["stage"] in ("semantic", "spatial") and j["status"] == "pending" for j in jobs.values()
                ):
                    time.sleep(10)
                    (run / "heartbeat").touch()
                    continue
                raise RuntimeError("cyclic dependencies")
            break
        if not held and any(j["gpus"] for j in pending):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
            except BlockingIOError:
                pass
        busy = {c for _, cards, _, _ in active.values() for c in cards}
        cpu = sum(not a[1] for a in active.values())
        free = idle() if held else {}
        since = {v: since.get(v, now) for v in free.values() if v not in busy}
        # Keep the long idle check for newly acquired cards. Direct reuse requires
        # two idle samples after our last worker exits, plus a launch-time recheck.
        released = {v: t for v, t in released.items() if v in since and now - t < 20}
        pool = [v for v, t in since.items() if now - t >= (2 if v in released else 45)][: maximum - len(busy)]
        if shutil.disk_usage(run).free < 30 * 1024**3 or (run / "stalled").exists():
            pool = []
            pending = []
        for j in pending:
            if not j["gpus"] and cpu < 4:
                launch(j, [])
                cpu += 1
                changed = True
        width = 1 if (run / "single-eval").exists() else eval_per_gpu
        if width == 2:
            bench_result = run / "smoke/eval-throughput/throughput.done.json"
            if not bench_result.exists() or not read(bench_result).get("enabled"):
                width = 1
        for group in card_groups(pending, len(pool), width):
            n = group[0]["gpus"]
            still_idle = set(idle().values())
            pool = [card for card in pool if card in still_idle]
            if len(pool) < n:
                continue
            sync = tempfile.mkdtemp(dir=run, prefix="profile-") if len(group) == 2 else None
            for slot, job in enumerate(group):
                launch(job, pool[:n], sync, slot)
            pool = pool[n:]
            changed = True
        if changed or now - last > 60:
            last = now
            refresh_manifest()
            (run / "heartbeat").touch()
            persist()
            progress(run, rep, jobs, len({c for a in active.values() for c in a[1]}), history)
        time.sleep(2 if active or released else 10)
    persist()
    progress(run, rep, jobs, 0, history)
    save(run / "shutdown", utc())
    lock.close()
    watcher.wait(timeout=35)
    refresh_manifest()
    if reporter is not None:
        reporter.wait()
    if not only_parents:
        m = read(run / "manifest.json")
        m.update(queue_ended=utc())
        save(run / "manifest.json", m)
        subprocess.run(report_command(), env=dict(env(), CUDA_VISIBLE_DEVICES=""), check=True)
    if any(j["status"] == "failed" for j in jobs.values()):
        raise SystemExit(1)


def progress(run, rep, jobs, busy, history):
    done = [j for j in jobs.values() if j["stage"] == "stats" and j["status"] == "done"]
    core = sum(j.get("block") in ("C0", "C12") for j in done)
    total = sum(j.get("block") in ("C0", "C12", "G0", "G12", "S0", "N0") for j in done)
    cost = sum(float(r["gpu_hours"]) for r in history)
    msg = f"# R3 实验进度\n\n{utc()} · 核心 {core}/24 · 主表 {total}/40 · 已结束任务 {cost:.2f} GPU·h\n\n"
    workers = sum(j["status"] == "running" and j["gpus"] > 0 for j in jobs.values())
    msg += f"当前使用 {busy}/{gpu_limit(run, None)} 张 GPU，运行 {workers} 个 GPU 作业。共卡时间按实际占用分摊。\n\n"
    estimates = {}
    for j in jobs.values():
        stage = j["stage"]
        past = [float(r["seconds"]) for r in history if r["stage"] == stage and r["status"] == "done"]
        import math

        predicted = (
            sorted(past)[math.ceil(0.9 * len(past)) - 1] * 1.25
            if past
            else dict(parent=2100, train=720, m3fd=1080, msrs=720, smoke=120, stats=90).get(stage, 300)
        )
        if j["status"] in ("running", "pending"):
            t = (
                0
                if j["status"] == "pending"
                else time.time() - datetime.datetime.fromisoformat(j["start"]).timestamp()
            )
            estimates[j["id"]] = round(max(0, predicted - t))
            j["remaining_seconds"] = estimates[j["id"]]
    if estimates:
        msg += f"预计余下 GPU 工作量约 {sum(t * jobs[k]['gpus'] for k, t in estimates.items()) / 3600:.1f} 卡时。空闲卡等待时间另计。\n\n"
    for state in ("done", "reused", "running", "pending", "failed", "blocked"):
        group = [j for j in jobs.values() if j["status"] == state]
        names = " ".join(j["id"] for j in group[:12]) if state != "done" else ""
        msg += f"- {state}  {len(group)} {names}".rstrip() + "\n"
    if not busy and any(j["status"] == "pending" for j in jobs.values()):
        msg += "\n等待符合条件的空闲卡或前置检查。\n"
    save(rep / "status.md", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["init", "plan", "run", "resume", "watch", "report", "eval"])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--controller", nargs=2)
    ap.add_argument("--parents-only", action="store_true")
    ap.add_argument(
        "--max-gpus",
        type=int,
        choices=range(1, 9),
        help="Physical GPU limit (saved run setting, initially 6)",
    )
    ap.add_argument("--eval-per-gpu", type=int, choices=(1, 2), default=1)
    ap.add_argument("--pipeline-extensions", action="store_true")
    ap.add_argument("--fetch-fcos", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    run = a.run.resolve()
    rep = (a.report or REPORTS / run.name).resolve()
    if a.action == "watch":
        return watchdog(run, *a.controller)
    a.max_gpus = gpu_limit(run, a.max_gpus)
    if a.action == "init":
        run.mkdir(parents=True, exist_ok=False)
        save(run / "design.json", design())
        save(
            run / "manifest.json",
            dict(
                start=utc(),
                baseline=design()["baseline"],
                max_gpus=a.max_gpus,
                deadline=None,
                checkpoint_minutes=600,
            ),
        )
        save(rep / "status.md", "# R3 资源检查\n")
        from r3_prepare import preflight

        return preflight(run, rep, a.fetch_fcos)
    if a.action == "report":
        from r3_report import report

        return report(run, rep)
    if a.action == "plan":
        for j in select(jobs_for(run, a.parents_only, a.pipeline_extensions), a.only).values():
            if j["status"] == "pending":
                print(j["id"], *command(run, j, ROOT))
        return
    check((run / "inputs/verified.json").exists(), "preflight required")
    with (run / "queue.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule(
            run,
            rep,
            a.parents_only,
            a.max_gpus,
            a.only,
            a.action == "eval",
            a.eval_per_gpu,
            a.pipeline_extensions,
        )


if __name__ == "__main__":
    main()
