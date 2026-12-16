"""Round three shared paths and stable on-disk interfaces."""

import csv
import datetime
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from project import paths as assets

from run_gate import HERE as HERE, OUT, ROOT, SPLIT as SPLIT

RUNS = OUT.parent / "r3"
REPORTS = ROOT / "reports/m3fd/r3"
MSRS = OUT.parent / "msrs-grid-s0"
POL = OUT.parent / "polarity-s0"
VIT = assets.DINO_WEIGHTS["vits16"]
DET = assets.FASTER_RCNN
SEG = assets.LRASPP
FCOS = "fcos_resnet50_fpn_coco-99b0c9b7.pth"
FCOS_HASH = "99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7"
PY = sys.executable


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        if isinstance(data, str):
            out.write(data)
        elif path.suffix == ".csv":
            w = csv.DictWriter(out, fieldnames=dict.fromkeys(k for row in data for k in row))
            w.writeheader()
            w.writerows(data)
        else:
            json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False, default=str)
    os.replace(out.name, path)


def env():
    e = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TMPDIR="/tmp",
        TORCH_HOME=str(assets.TORCH_HOME),
        HF_HUB_OFFLINE="1",
    )
    e.pop("LD_LIBRARY_PATH", None)
    return e


def parent(run, s):
    return (OUT / "E2" if s == 0 else run / "parents" / f"s{s}") / "10000_G.pth"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)
