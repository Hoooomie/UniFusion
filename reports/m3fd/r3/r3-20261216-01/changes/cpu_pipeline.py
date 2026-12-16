"""CPU-only exercise of the real trainer, intentionally separate from GPU acceptance."""

import os, sys, torch
from pathlib import Path
from unittest.mock import patch
import compare
from r3_common import SPLIT, OUT
from r3_worker import verify

rank = int(os.environ["LOCAL_RANK"])
out = Path(sys.argv[1])
model = sys.argv[2]
loss = sys.argv[3]
train = compare.train
init = torch.distributed.init_process_group
ddp = compare.DistributedDataParallel


def cpu_train(args, device, rank, world):
    with (
        patch.object(torch.distributed, "init_process_group", lambda *a, **kw: init("gloo")),
        patch.object(compare, "DistributedDataParallel", lambda model, device_ids, **kw: ddp(model, **kw)),
        patch.object(torch.Tensor, "cuda", lambda t, *a, **kw: t),
    ):
        train(args, torch.device("cpu"), rank, world)


args = [
    "compare.py",
    "train",
    "--experiment",
    model,
    "--r3-loss",
    loss,
    "--steps",
    "20",
    "--init-checkpoint",
    str(OUT / "E2/10000_G.pth"),
    "--variant",
    "original",
    "--optimization",
    "bilevel",
    "--inner-lr",
    "8e-4",
    "--rec-depth",
    "4",
    "--split-manifest",
    str(SPLIT),
    "--verify-resume",
    "--no-amp",
    "--workers",
    "3",
    "--batch",
    "16",
    "--save-every",
    "100",
    "--output",
]
with patch.object(compare, "train", cpu_train), patch.object(torch.cuda, "set_device", lambda x: None):
    for stage, stop in [
        dict(stop=("resume", True), resume=("resume", False), straight=("straight", False))[sys.argv[4]]
    ]:
        sys.argv = args + [str(out / stage)] + (["--stop-after", "10"] if stop else [])
        compare.main()
if not rank and stage == "straight":
    print("CPU/Gloo pipeline", model, loss, verify(out), flush=True)
