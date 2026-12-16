"""MSRS test split: frozen IVIF models, original resolution, frozen RGB segmentation probe."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

from project import paths as assets

import numpy as np
from PIL import Image
from run_external_grid import MODELS, atomic_json, digest, read, schedule, validate
from run_gate import HERE, OUT, ROOT, checkpoint

RUN = ROOT / "runs/vif_m3fd/msrs-grid-s0"
MSRS_ARCHIVE = assets.archive("msrs.zip")
DEV = ROOT / "reports/m3fd/ablations/patch-size-128-vs-160-500/validation-per-pair.csv"
REV = "5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5"
DATA_URL = f"https://codeload.github.com/Linfeng-Tang/MSRS/zip/{REV}"
WEIGHT_URL = "https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth"
ARCHIVE_HASH = "ad89253b98037ff3322008f751c7a2a34d7fa8efc11662b5ca968e706c5fffa7"
WEIGHT_HASH = "d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280"
CONTROLS = ("VIS", "IR", "mean", "max")


def fetch(path, url, sha):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if digest(tmp) != sha:
            raise ValueError(f"Unexpected download: {url}")
        tmp.replace(path)
    if digest(path) != sha:
        raise ValueError(f"Checksum failure: {path}")


def prepare():
    assets.prepare_inputs(RUN, assets.MSRS_TEST)
    fetch(MSRS_ARCHIVE, DATA_URL, ARCHIVE_HASH)
    fetch(assets.LRASPP, WEIGHT_URL, WEIGHT_HASH)
    dev = sorted({r["id"] for r in read(DEV)})
    rows = {}
    with zipfile.ZipFile(MSRS_ARCHIVE) as z:
        base = f"MSRS-{REV}/"
        files = {n.removeprefix(base) for n in z.namelist() if n.startswith(base) and n.endswith(".png")}
        ids = sorted(Path(n).stem for n in files if n.startswith("test/ir/"))
        if len(ids) != 361 or len(set(ids)) != 361 or len(dev) != 120 or set(dev) & set(ids):
            raise ValueError("Unexpected test IDs or development overlap")
        for band in ("ir", "vi", "Segmentation_labels"):
            if set(ids) != {Path(n).stem for n in files if n.startswith("test/" + band + "/")}:
                raise ValueError(f"Missing {band} sample")
            (RUN / "inputs" / band).mkdir(parents=True, exist_ok=True)
        previous = {
            hashlib.sha256(z.read(f"{base}train/{b}/{k}.png")).hexdigest() for k in dev for b in ("ir", "vi")
        }
        for k in ids:
            gap = min(abs(int(k[:-1]) - int(old[:-1])) for old in dev)
            row = {"id": k, "width": 640, "height": 480, "gap": gap}
            for b in ("ir", "vi", "Segmentation_labels"):
                path = RUN / "inputs" / b / (k + ".png")
                data = z.read(base + f"test/{b}/{k}.png")
                with Image.open(io.BytesIO(data)) as img:
                    if img.size != (640, 480):
                        raise ValueError(f"Unexpected size for {k}")
                    if b == "Segmentation_labels" and not set(np.unique(np.asarray(img))) <= set(range(9)) | {
                        255
                    }:
                        raise ValueError(f"Unexpected labels for {k}")
                    img.load()
                sha = hashlib.sha256(data).hexdigest()
                if sha in previous or (path.exists() and digest(path) != sha):
                    raise ValueError(f"Duplicate or unexpected input {path}")
                row[b + "_sha256"] = sha
                if not path.exists():
                    path.write_bytes(data)
            rows[k] = row
    weights = {n: digest(checkpoint(n)) for n in MODELS}
    for n, sha in weights.items():
        if sha != json.loads((OUT / n / "analysis.json").read_text())["sha256"]:
            raise ValueError(f"Checkpoint changed: {n}")
    protocol = {
        "source": DATA_URL,
        "archive_sha256": ARCHIVE_HASH,
        "segmentation": WEIGHT_URL,
        "segmentation_sha256": WEIGHT_HASH,
        "development_ids": dev,
        "weights": weights,
        "inputs": rows,
    }
    path = RUN / "protocol.json"
    if path.is_file() and json.loads(path.read_text()) != protocol:
        raise ValueError("MSRS protocol changed")
    atomic_json(path, protocol)
    return rows


def picture(name, k, root=RUN):
    if name not in CONTROLS:
        with Image.open(root / name / "fused" / (k + ".png")) as pic:
            return pic.convert("RGB")
    with Image.open(RUN / "inputs/ir" / (k + ".png")) as a, Image.open(RUN / "inputs/vi" / (k + ".png")) as b:
        ir, vis = a.convert("RGB"), b.convert("RGB")
        if name == "VIS":
            return vis
        if name == "IR":
            return ir
        if name == "mean":
            return Image.fromarray(
                np.rint((np.asarray(ir, dtype=float) + np.asarray(vis)) / 2).astype(np.uint8)
            )
        return Image.fromarray(np.maximum(np.asarray(ir), np.asarray(vis)))


def probe(names, ids, root=RUN):
    import torch
    import torch.nn.functional as F
    from torchvision.models.segmentation import (
        LRASPP_MobileNet_V3_Large_Weights as Weights,
    )
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    from torchvision.transforms.functional import pil_to_tensor

    weights = Weights.COCO_WITH_VOC_LABELS_V1
    transform = weights.transforms()
    labels = weights.meta["categories"]
    seg = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(labels))
    seg.load_state_dict(torch.load(assets.LRASPP, map_location="cpu", weights_only=True))
    seg.eval().cuda()
    with torch.inference_mode():
        for name in names:
            dest = root / name
            dest.mkdir(exist_ok=True)
            rows = []
            for start in range(0, len(ids), 12):
                batch = ids[start : start + 12]
                x = torch.stack([pil_to_tensor(picture(name, k, root)) for k in batch]).cuda()
                y = seg(transform(x))["out"]
                pred = (
                    F.interpolate(y, size=(480, 640), mode="bilinear", align_corners=False)
                    .argmax(dim=1)
                    .cpu()
                    .numpy()
                )
                for k, p in zip(batch, pred, strict=True):
                    with Image.open(RUN / "inputs/Segmentation_labels" / (k + ".png")) as mask:
                        gt = np.asarray(mask)
                    r = {"id": k}
                    for label, cl in (("person", 2), ("car", 1)):
                        truth = gt == cl
                        detected = (p == labels.index(label)) & (gt != 255)
                        r[label + "_tp"] = int((detected & truth).sum())
                        r[label + "_union"] = int((detected | truth).sum())
                        r[label + "_actual"] = int(truth.sum())
                    rows.append(r)
            with (dest / "segmentation.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print(name, "segmentation", len(rows), flush=True)


def worker(name):
    import compare
    import torch

    torch.set_num_threads(2)
    folder = RUN / name
    rows = json.loads((RUN / "protocol.json").read_text())["inputs"]
    if not (folder / "eval-rank0.json").is_file():
        args = SimpleNamespace(
            checkpoint=checkpoint(name),
            variant="original",
            seed=0,
            rec_depth=4,
            experiment=name.split("-")[0],
            test_data=RUN / "inputs",
            task="vif",
            output=folder,
            amp=True,
            cuda_memory_fraction=None,
        )
        compare.evaluate(args, torch.device("cuda:0"), 0, 1)
    probe([name, *CONTROLS] if name == "A00" else [name], list(rows))
    atomic_json(folder / "complete.json", {"images": len(rows)})


def check(name, rows):
    for n in [name, *CONTROLS] if name == "A00" else [name]:
        stats = read(RUN / n / "segmentation.csv")
        if [r["id"] for r in stats] != list(rows):
            raise ValueError(f"Missing segmentation for {n}")
        for r in stats:
            for label in ("person", "car"):
                tp, actual, union = [int(r[f"{label}_{s}"]) for s in ("tp", "actual", "union")]
                if not 0 <= tp <= actual <= union <= 480 * 640:
                    raise ValueError(f"Invalid confusion counts for {n}")
    return validate(RUN / name, rows)


def command(name, folder):
    return [sys.executable, "-B", "-u", str(HERE / "run_msrs_grid.py"), "--worker", name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-gpus", type=int, choices=range(1, 7), default=6)
    p.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
        return
    with (OUT / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = prepare()
        schedule(RUN, MODELS, args.max_gpus, lock, command, lambda n: check(n, rows), marker="complete.json")


if __name__ == "__main__":
    main()
