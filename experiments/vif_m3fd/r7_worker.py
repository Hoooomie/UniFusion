"""Two-card smoke, continuation and independent timing trials."""

import sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from r6_common import HERE, PY, train, check, save, read, utc


def launch(run, c, mode, stop=0):
    root = train(run, c, mode)
    root.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY,
        "-Bu",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(HERE / "r7_train.py"),
        str(run),
        c,
        mode,
        str(stop),
    ]
    if mode != "regression" and (root / "verified.json").exists():
        return
    import shlex

    with (run / "commands.log").open("a") as log:
        print(utc(), shlex.join(cmd), file=log)
    print(utc(), cmd, flush=True)
    with (root / "train.log").open("a") as f:
        print(utc(), cmd, file=f, flush=True)
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def verify(run, c):
    import torch
    from r5_checks import smoke

    base = train(run, c, "straight").parent
    result = smoke(base, persist=False)
    a, b = (
        torch.load(base / m / "final.pt", map_location="cpu", weights_only=True)
        for m in ["straight", "resume"]
    )
    torch.testing.assert_close(a["ema"], b["ema"], atol=1e-5, rtol=0)
    save(base / "verified.json", dict(**result, ema=True))


def pilot(run, group):
    import torch

    pair = ["R7-F2-none_L8_B000_I20-s0", "R7-F2-local_L2_B050_I20-s0"]
    dest = run / "trials" / group
    out = {"exact": False, "faster": False}
    try:
        for mode, n in [("serial", 1), ("parallel", 2)]:

            def task(arm):
                c = arm
                name = "pilot-" + mode
                path = train(run, c, name)
                launch(run, c, name, 200)
                return read(path / "step-200.json")["seconds"]

            start = time.monotonic()
            with ThreadPoolExecutor(n) as pool:
                times = list(pool.map(task, pair))
            out[mode] = dict(wall=time.monotonic() - start, seconds=times)
        for arm in pair:
            roots = [train(run, arm, "pilot-" + m) for m in ["serial", "parallel"]]
            a, b = (
                torch.load(d / "latest.pt", map_location="cpu", weights_only=True)
                for d in roots
            )
            check(a["protocol"] == b["protocol"], arm)
            for k in ("model", "ema", "optimizer", "scheduler"):
                torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
            check(a["stats"]["loss"] == b["stats"]["loss"], arm)
        ratio = out["serial"]["wall"] / out["parallel"]["wall"]
        throughput = sum(out["serial"]["seconds"]) / max(out["parallel"]["seconds"])
        out.update(
            exact=True,
            faster=ratio > 1 and throughput > 1,
            wall_speedup=ratio,
            training_speedup=throughput,
        )
    except Exception as e:
        out["error"] = repr(e)
    save(dest / "result.json", out)


if __name__ == "__main__":
    run, c, kind = Path(sys.argv[1]), *sys.argv[2:]
    if kind == "verify":
        verify(run, c)
    elif kind == "pilot":
        pilot(run, c)
    else:
        if kind == "resume" and not (train(run, c, kind) / "latest.pt").exists():
            launch(run, c, kind, 10)
        launch(run, c, kind)
