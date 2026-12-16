"""One isolated, validated job. The queue owns all global state."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from r3_common import POL, PY, check, parent, read, save, sha, utc


def ddp(path, cpu=False):
    import torch
    import torch.distributed as dist
    from r3_loss import objective

    rank = int(os.environ["LOCAL_RANK"])
    device = "cpu" if cpu else f"cuda:{rank}"
    if not cpu:
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo" if cpu else "nccl")
    try:
        torch.manual_seed(7)
        for count in (0, 1, 2):
            a = torch.rand(2, 3, 64, 64, device=device)
            b = a.clone()
            b[:count] = 1 - a[:count]
            for mode in ("IR", "VIS", "Lconf"):
                f = torch.rand_like(a, requires_grad=True)
                full = objective(a, b, f, mode)[0]
                ref = torch.autograd.grad(full, f)[0]
                z = f[rank : rank + 1].detach().requires_grad_(True)
                local = objective(a[rank : rank + 1], b[rank : rank + 1], z, mode, distributed=True)[0]
                grad = torch.autograd.grad(local, z)[0] / 2
                torch.testing.assert_close(grad, ref[rank : rank + 1], rtol=1e-5, atol=1e-8)
                point = local.detach() / 2
                dist.all_reduce(point)
                torch.testing.assert_close(point, full)
        if not rank:
            save(path / "gradient.json", dict(backend=dist.get_backend(), passed=9))
    finally:
        dist.destroy_process_group()


def verify(path):
    import torch

    a, b = path / "resume", path / "straight"

    def signature(folder):
        return read(folder / "protocol.json")

    check(signature(a) == signature(b), "smoke protocol")
    for r in range(2):
        for step in range(1, 21):
            f = f"batch-{r}-{step}.sha256"
            check((a / f).read_text() == (b / f).read_text(), f)
    left, right = [torch.load(p / "final.pt", map_location="cpu", weights_only=True) for p in (a, b)]
    check(left["scheduler"] == right["scheduler"] and left["stats"]["lr"] == right["stats"]["lr"], "LR")
    diff = max(
        float((v.float() - right["model"][k].float()).abs().max())
        for k, v in left["model"].items()
        if v.numel()
    )
    check(npfinite(diff), "nonfinite weights")
    check(left["optimizer"]["param_groups"] == right["optimizer"]["param_groups"], "optimizer groups")
    check(left["optimizer"]["state"].keys() == right["optimizer"]["state"].keys(), "optimizer states")
    for k, v in left["optimizer"]["state"].items():
        check(v["step"].item() == right["optimizer"]["state"][k]["step"].item() == 20, "optimizer step")
    return dict(maximum_absolute_difference=diff, lr=left["stats"]["lr"], fingerprints=40)


def npfinite(x):
    import math

    return math.isfinite(x)


def parent_batches(folder):
    # Current E2 jobs write rank-local digests. The archived E2 only has console output.
    keys = [f"{rank}-{step}" for rank in range(2) for step in (1, 20, 200)]
    if any(folder.glob("batch-*.sha256")):
        values = {key: (folder / f"batch-{key}.sha256").read_text().strip() for key in keys}
    else:
        log = folder / "parent.log"
        if not log.is_file():
            log = folder / "train.log"
        values = {
            f"{rank}-{step}": value
            for rank, step, value in re.findall(r"BATCH (\d+) (\d+) ([0-9a-f]{64})", log.read_text())
        }
    for key in keys:
        check(re.fullmatch("[0-9a-f]{64}", values.get(key, "")), f"missing or invalid E2 batch {key}")
    return values


def verify_pair(run, j):
    path = Path(j["path"]).parent / "train"
    s = j["seed"]
    pro = read(path / "protocol.json")
    check(
        pro["r3"]["loss"] == j["loss"]
        and pro["r3"]["extra"] == j["extra"]
        and pro["r3"]["token_mode"] == j["token_mode"],
        "R3 protocol",
    )
    ref = read(POL / "manifest.json")["batches"] if s == 0 else {}
    old = parent_batches(parent(run, s).parent)
    for rank in range(2):
        for step in (1, 20, 200, 2000):
            key = f"{rank}-{step}"
            val = (path / f"batch-{key}.sha256").read_text().strip()
            if key in ref:
                check(ref[key] == val, key)
            if step != 2000:
                check(old[key] == val, key)
    check(sha(parent(run, s)) == pro["init_checkpoint_sha256"], "parent G")


def worker(run, key):
    job = read(run / "matrix.json")[key]
    start = time.time()
    path = Path(job["path"])
    stage = job["stage"]
    out = {}
    if stage == "ddp":
        subprocess.run(
            [
                PY,
                "-B",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                __file__,
                "gradient",
                str(path),
            ],
            check=True,
        )
        out = read(path / "gradient.json")
    elif stage == "verify":
        out = verify(path)
    elif stage == "throughput":
        from r3_parallel import benchmark

        out = benchmark(run, path)
    elif stage == "stats":
        from r3_stats import summarize

        out = summarize(run, job)
    elif stage in ("m3fd", "msrs", "inject"):
        import cv2
        from r3_eval import evaluate, inject

        cv2.setNumThreads(1)
        if "model" in job:
            verify_pair(run, job)
        out = (inject if stage == "inject" else evaluate)(run, job)
    elif stage in ("spatial", "semantic"):
        from r3_probe import run_probe

        run_probe(run, stage, job["mode"], "cpu")
        return
    elif stage == "adapter":
        from r3_adapter import train

        out = train(path, job["extra"])
    else:
        raise ValueError(stage)
    save(path / (stage + ".done.json"), dict(**out, seconds=time.time() - start, finished=utc()))


if __name__ == "__main__":
    if sys.argv[1] == "gradient":
        ddp(Path(sys.argv[2]), len(sys.argv) > 3)
    else:
        worker(Path(sys.argv[1]), sys.argv[2])
