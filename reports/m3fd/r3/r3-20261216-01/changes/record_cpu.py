"""Backfill successful CPU checks with replay arguments using the completed artifacts."""

import datetime
import json
import sys
from pathlib import Path
from r3_common import ROOT, HERE, sha, read, check

run = Path(sys.argv[1]).resolve()
receipt = run / "commands.jsonl"
existing = (
    {x["id"] for x in (json.loads(s) for s in receipt.read_text().splitlines() if s.strip())}
    if receipt.is_file()
    else set()
)


def append(name, path, args, info, summary, completion, threads):
    if name in existing:
        return
    s = float(info["seconds"])
    end = datetime.datetime.fromisoformat(completion)
    env = dict(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
        TMPDIR="/tmp",
        TORCH_HOME=str(ROOT / ".experiment-tmp/torch"),
    )
    row = dict(
        id=name,
        stage="cpu_audit" if "control" in name else name.split("-")[0],
        argv=list(map(str, args)),
        cwd=str(ROOT),
        environment=env,
        cards=[],
        gpus=0,
        status="done",
        path=str(path),
        sha256=sha(summary),
        start=(end - datetime.timedelta(seconds=s)).isoformat(),
        end=completion,
        seconds=s,
        source_sha256=info.get("script", info.get("source")),
        record="reconstructed from completion marker, argv and environment for replay",
        exit=None,
    )
    with receipt.open("a") as fp:
        fp.write(json.dumps(row) + "\n")


for mode in ("native", "random", "imagenet"):
    for kind in ("semantic", "spatial"):
        p = run / "probes" / mode / kind
        info = read(p / (kind + ".done.json"))
        args = [sys.executable, "-Bu", HERE / "r3_probe.py", run, kind, mode]
        append(kind + "-" + mode, p, args, info, p / "summary.csv", info["completed"], 8)
for name in ("IR", "VIS", "mean", "max"):
    for ds in ("m3fd", "msrs"):
        p = run / "smoke/cpu-controls" / name / ds
        if not (p / "audit.json").exists():
            continue
        info = read(p / "audit.json")
        check(info["summary"] == sha(p / "summary.csv"), str(p))
        args = [sys.executable, "-Bu", HERE / "r3_controls_cpu.py", run, name, ds]
        append("cpu-control-" + name + "-" + ds, p, args, info, p / "summary.csv", info["finished"], 4)
