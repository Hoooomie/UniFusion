"""Validate local, read-only inputs. Only FCOS may be fetched, with explicit opt-in."""

import argparse
import collections
import hashlib
import io
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import gate_windows as gw
import numpy as np
import torch
import torchvision
from PIL import Image
from r3_common import (
    DET,
    FCOS,
    FCOS_HASH,
    MSRS,
    OUT,
    ROOT,
    SEG,
    SPLIT,
    VIT,
    check,
    parent,
    read,
    rows,
    save,
    sha,
    utc,
)
from run_msrs_grid import ARCHIVE_HASH, DEV, MSRS_ARCHIVE, REV, WEIGHT_HASH


def preflight(run, rep, fetch):
    inputs = run / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    probe = inputs / "check.tmp"
    probe.write_text("atomic")
    probe.replace(probe.with_suffix(".tmp2"))
    os.link(probe.with_suffix(".tmp2"), probe)
    probe.unlink()
    probe.with_suffix(".tmp2").unlink()
    check(shutil.disk_usage(run).free > 30 * 1024**3, "low disk")
    protocol = read(run / "manifest.json")
    system = dict(
        python=sys.version,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        cv2=cv2.__version__,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        os=platform.platform(),
        gpu=subprocess.getoutput(
            "nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv"
        ),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.getoutput("git -c core.quotePath=false status --short --branch"),
        disk=shutil.disk_usage(run)._asdict(),
        inodes=os.statvfs(run).f_favail,
        checked=utc(),
    )
    save(rep / "environment.json", system)
    hashes = {}
    for p, h in [
        (SPLIT, "7033997e00cac63a4656376ef63afeaf4c596fc0b6ec821f5b16e09539b1b0dd"),
        (VIT, "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"),
        (DET, "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"),
        (SEG, WEIGHT_HASH),
        (MSRS_ARCHIVE, ARCHIVE_HASH),
    ]:
        check(sha(p) == h, str(p))
        hashes[str(p)] = h
    f = inputs / FCOS
    if fetch and not f.is_file():
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--max-time",
                "300",
                "https://download.pytorch.org/models/" + FCOS,
                "-o",
                str(f.with_suffix(".part")),
            ],
            check=True,
        )
        check(sha(f.with_suffix(".part")) == FCOS_HASH, "FCOS integrity")
        f.with_suffix(".part").replace(f)
    if f.is_file():
        check(sha(f) == FCOS_HASH, "FCOS integrity")
        hashes[str(f)] = FCOS_HASH
    split = read(SPLIT)
    check(
        len(set(split["train"])) == 3690
        and len(set(split["test"])) == 300
        and not set(split["train"]) & set(split["test"]),
        "split",
    )
    for phase in ("train", "test"):
        for b in ("ir", "vi"):
            ids = sorted(p.stem for p in (gw.DATA / phase / b).glob("*.png"))
            check(ids == read(gw.DATA / "split.json")[phase] and set(split[phase]) <= set(ids), "M3FD ids")
    # source_table writes two files. Redirect both to this isolated process's run.
    gw.OUT = inputs
    gw.source_table()
    src = read(inputs / "sources.json")
    check(src == read(OUT / "sources.json"), "source mismatch")
    w = src["windows"]
    o = [r for r in w if r["sign"] == "opp"]
    reduced = [r for r in o if r["id"] not in gw.FILTERED]
    counts = [
        len({r["id"] for r in w}),
        len({(r["id"], r["person"]) for r in w}),
        len(w),
        len({r["id"] for r in o}),
        sum(n == 2 for n in collections.Counter((r["id"], r["person"]) for r in o).values()),
        len({r["id"] for r in reduced}),
        len(reduced),
    ]
    check(counts == [124, 193, 311, 100, 68, 84, 165], counts)
    check(
        sorted(read(ROOT / "reports/m3fd/benchmark/detection/label-manifest.json")["test_ids"]) == gw.IDS,
        "labels",
    )
    hashes[str(inputs / "sources.json")] = sha(inputs / "sources.json")
    m = rows(ROOT / "reports/msrs/value-grid-s0/inputs.csv")
    dev = sorted({r["id"] for r in rows(DEV)})
    ids = [r["id"] for r in m]
    check(
        len(dev) == 120
        and not set(dev) & set(ids)
        and len(set(ids)) == len(ids) == 361
        and sum(int(r["gap"]) > 5 for r in m) == 159
        and sum(i.endswith("D") for i in ids) == 179,
        "MSRS",
    )
    pairs = set()
    with zipfile.ZipFile(MSRS_ARCHIVE) as archive:
        for k in dev:
            for b in ("ir", "vi", "Segmentation_labels"):
                data = archive.read(f"MSRS-{REV}/train/{b}/{k}.png")
                dest = inputs / "dev" / b / (k + ".png")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if b != "Segmentation_labels":
                    pairs.add(hashlib.sha256(Image.open(io.BytesIO(data)).convert("RGB").tobytes()).digest())
                if not dest.exists():
                    dest.write_bytes(data)
                check(sha(dest) == hashlib.sha256(data).hexdigest(), dest)
    for r in m:
        for b in ("ir", "vi", "Segmentation_labels"):
            f = MSRS / "inputs" / b / (r["id"] + ".png")
            check(sha(f) == r[b + "_sha256"], str(f))
            with Image.open(f) as im:
                check(im.size == (640, 480), "size")
                if b != "Segmentation_labels":
                    check(hashlib.sha256(im.convert("RGB").tobytes()).digest() not in pairs, "overlap")
    save(inputs / "msrs.csv", m)
    save(inputs / "split.json", split)
    groups = sorted(
        {int(i[:-1]) // 20 for i in dev}, key=lambda i: hashlib.sha256(f"r3|{i}".encode()).digest()
    )
    fit = set(groups[: round(0.8 * len(groups))])
    save(
        inputs / "development.json",
        dict(
            fit=[i for i in dev if int(i[:-1]) // 20 in fit],
            check=[i for i in dev if int(i[:-1]) // 20 not in fit],
            group="numeric ID // 20",
        ),
    )
    g = parent(run, 0)
    state = torch.load(g.parent / "final.pt", map_location="cpu", weights_only=True)
    chk = torch.load(g, map_location="cpu", weights_only=True)
    p = read(g.parent / "protocol.json")
    check(
        p == state["protocol"]
        and p["seed"] == 0
        and p["steps"] == state["step"] == 10000
        and p["split_manifest_sha256"] == sha(SPLIT)
        and p["experiment"] == "E2"
        and sha(g) == read(g.parent / "analysis.json")["sha256"]
        and chk.keys() == state["model"].keys()
        and all(torch.equal(v, state["model"][k]) for k, v in chk.items()),
        "E2",
    )
    hashes[str(g)] = sha(g)
    save(run / "parents/s0/reused.json", dict(path=g, sha256=sha(g), protocol=p, verified=utc()))
    protocol.update(
        environment=system,
        hashes=hashes,
        windows=counts,
        fcos_source="https://download.pytorch.org/models/" + FCOS,
    )
    save(run / "manifest.json", protocol)
    save(run / "inputs/verified.json", hashes)
    print("Validated", counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--fetch-fcos", action="store_true")
    a = ap.parse_args()
    preflight(a.run.resolve(), a.report.resolve(), a.fetch_fcos)
