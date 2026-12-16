"""Zero-shot MEFB, MFIF and Harvard transfer, with a separate PET–MRI control."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

from project import paths as assets

import numpy as np
from PIL import Image
from run_external_grid import MODELS, atomic_json, digest, schedule, validate
from run_gate import HERE, OUT, ROOT, checkpoint

RUN = ROOT / "runs/vif_m3fd/transfer-grid-s0"
LEGACY = assets.LEGACY
PET = "PET-4to1"
SPECIALIST = ROOT / "checkpoints/petmri249-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth"
PET_SPLIT = ROOT / "experiments/pet_mri/splits/harvard-pet-mri-249-20-seed0.json"
ARCHIVES = assets.ARCHIVES
HARVARD = "https://raw.githubusercontent.com/HaoZhang1018/Harvard-Medical-Image-Dataset/488798f7762b91542787f150a7b116b79d9bbb6c"
MEDICAL = {
    "PET": (269, "ae1108327a6a006380cf89792bd6f19e06eec92818165f33d1859dd231fc31ec"),
    "CT": (184, "6718f531e1a698b81ec17806b9b6c50143ec4004557d562cc972405ee153385c"),
    "SPECT": (357, "d6ecb6337bca8aa0f592a1ef91890bdcba0d695c1c08feb55888a06ba6158a67"),
}
COLOUR = {
    "mef": (100, "742acea253af7ea37c454eef99425ed1adc8c8981172c7accead8bc49f91431e"),
    "mff": (63, "9d25ff327e8c6eb4e3e43d48ec80e0114c468480ac57952a44316864cc69a8b2"),
}
METRICS = ("MI", "VIF", "SCD", "CC", "Qabf", "PSNR", "Qy", "EN")
ALL = (*MODELS, PET)


def store_pair(subset, key, sources, split=""):
    name = f"{subset}_{key}"
    row = {"id": name, "subset": subset, "source_id": key, "pet_split": split}
    for side, (data, suffix, expected) in zip(("a", "b"), sources, strict=True):
        with Image.open(io.BytesIO(data)) as im:
            img = im.convert("RGB")
            value = hashlib.sha256(str(img.size).encode() + img.tobytes()).hexdigest()
            if expected and value != expected:
                raise ValueError(f"Changed pixels for {name} {side}")
            if side == "a":
                row.update(width=img.width, height=img.height)
            elif img.size != (row["width"], row["height"]):
                raise ValueError(f"Size mismatch for {name}")
        path = RUN / "inputs" / side / (name + suffix)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Input changed: {path}")
        else:
            path.write_bytes(data)
        row[side] = str(path.relative_to(RUN))
        row[side + "_sha256"] = hashlib.sha256(data).hexdigest()
        row[side + "_pixels"] = value
    return row


def prepare(legacy, archives):
    assets.prepare_inputs(RUN, assets.DATA / "benchmarks/transfer-grid-s0")
    for band in ("a", "b"):
        (RUN / "inputs" / band).mkdir(parents=True, exist_ok=True)
    records = []
    sources = {}
    for task, (count, sha) in COLOUR.items():
        p = legacy / "data/manifests" / f"{task}.json"
        if digest(p) != sha:
            raise ValueError(f"Unexpected manifest: {p}")
        pairs = json.loads(p.read_text())["pairs"]
        if len(pairs) != count:
            raise ValueError(f"Wrong count for {task}")
        sources[task] = json.loads((legacy / f"data/raw/{task}/source.json").read_text())["url"]
        for r in pairs:
            subset = "MEFB" if task == "mef" else r["id"].rsplit("_", 1)[0]
            bands = []
            for side in ("a", "b"):
                path = legacy / r[side]
                bands.append((path.read_bytes(), path.suffix, r["hash_" + side]))
            records.append(store_pair(subset, r["id"], bands))
    parts = json.loads(PET_SPLIT.read_text())
    test = set(parts["test"])
    archives.mkdir(parents=True, exist_ok=True)
    for kind, (count, sha) in MEDICAL.items():
        filename = kind.lower() + "-mri.zip"
        path = assets.archive(filename) if archives == ARCHIVES else archives / filename
        url = f"{HARVARD}/{kind}-MRI/{kind}-MRI.zip"
        sources[kind] = url
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if digest(tmp) != sha:
                raise ValueError(f"Bad download: {url}")
            tmp.replace(path)
        if digest(path) != sha:
            raise ValueError(f"Unexpected input: {path}")
        with zipfile.ZipFile(path) as z:
            keys = {Path(n).stem for n in z.namelist() if n.startswith("MRI/") and n.endswith(".png")}
            if len(keys) != count or keys != {
                Path(n).stem for n in z.namelist() if n.startswith(kind + "/") and n.endswith(".png")
            }:
                raise ValueError(f"Unmatched {kind} images")
            if kind == "PET" and (keys - test != set(parts["train"]) or len(test) != 20 or not test <= keys):
                raise ValueError("PET split mismatch")
            for key in sorted(keys):
                split = ("test" if key in test else "train") if kind == "PET" else ""
                bands = [(z.read(f"{d}/{key}.png"), ".png", None) for d in ("MRI", kind)]
                records.append(store_pair(kind, key, bands, split))
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records) or len(rows) != 973:
        raise ValueError("Missing or duplicate IDs")
    models = {}
    for n in MODELS:
        sha = digest(checkpoint(n))
        if sha != json.loads((OUT / n / "analysis.json").read_text())["sha256"]:
            raise ValueError(f"Unexpected weights for {n}")
        models[n] = sha
    models[PET] = digest(SPECIALIST)
    if models[PET] != "2049154e91d9a1d28dc6dcfd64f3b3043c74b28c717c7aa0e2df69ae940778e8":
        raise ValueError("Unexpected PET weights")
    protocol = {
        "sources": sources,
        "medical_archive_sha256": {k: v[1] for k, v in MEDICAL.items()},
        "manifest_sha256": {k: v[1] for k, v in COLOUR.items()},
        "pet_split_sha256": digest(PET_SPLIT),
        "models": models,
        "metrics": list(METRICS),
        "precision": "BF16 autocast, IEEE FP32 VIF",
        "inputs": rows,
    }
    path = RUN / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Transfer inputs or checkpoints changed")
    atomic_json(path, protocol)
    return rows


def select(rows, name):
    return {k: r for k, r in rows.items() if name != PET or r["pet_split"] == "test"}


def check(name, rows):
    chosen = select(rows, name)
    scores = validate(RUN / name, chosen, METRICS)
    for k, r in chosen.items():
        if r["subset"] in ("PET", "SPECT"):
            with Image.open(RUN / name / "luma" / (k + ".png")) as y:
                if y.mode != "L" or y.size != (r["width"], r["height"]):
                    raise ValueError(f"Invalid luminance output: {k}")
                y.verify()
    return scores


def inputs(r):
    with Image.open(RUN / r["a"]) as a, Image.open(RUN / r["b"]) as b:
        x = a.convert("L")
        if r["subset"] in ("PET", "SPECT"):
            y, cb, cr = b.convert("YCbCr").split()
            return (x.convert("RGB"), y.convert("RGB")), (x, y), (cb, cr)
        return (a.convert("RGB"), b.convert("RGB")), (x, b.convert("L")), None


def evaluate(name):
    import compare
    import Metric_torch as metrics
    import torch

    from utils.utils_image import uint2tensor3

    torch.set_num_threads(2)
    args = SimpleNamespace(
        checkpoint=SPECIALIST if name == PET else checkpoint(name),
        variant="original",
        seed=0,
        rec_depth=4,
        experiment="E0" if name in (PET, "E0-old") else name,
    )
    model = compare.load_evaluation_model(args, 0).eval().cuda()
    rows = select(json.loads((RUN / "protocol.json").read_text())["inputs"], name)
    folder = RUN / name
    for sub in ("luma", "fused"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with torch.inference_mode(), (folder / "metrics-rank0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("id", "width", "height", *METRICS), lineterminator="\n")
        writer.writeheader()
        for i, (key, r) in enumerate(rows.items(), start=1):
            images, grays, chroma = inputs(r)
            a, b = [uint2tensor3(np.array(pic))[None].cuda() for pic in images]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fused = compare.gates.predict(model, a, b)
            if not fused.isfinite().all():
                raise FloatingPointError(key)
            pic = Image.fromarray(
                fused[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            )
            gray = pic.convert("L")
            if chroma:
                gray.save(folder / "luma" / (key + ".png"))
                pic = Image.merge("YCbCr", (gray, *chroma)).convert("RGB")
            pic.save(folder / "fused" / (key + ".png"))
            pixels = [np.asarray(p) for p in (*grays, gray)]
            t = [torch.tensor(p, device="cuda", dtype=torch.float32) for p in pixels]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = {
                    "MI": float(sum(compare.mutual_information(p, pixels[-1]) for p in pixels[:2])),
                    "VIF": compare.vif_score(t, args.experiment),
                    "SCD": float(metrics.SCD_function(*t)),
                    "CC": float(metrics.CC_function(*t)),
                    "Qabf": float(metrics.Qabf_function(*(p.astype(np.float64) for p in pixels))),
                    "PSNR": float(metrics.PSNR_function(*t)),
                    "Qy": float(metrics.Qy_function(*t)),
                    "EN": float(metrics.EN_function(t[-1])),
                }
            if not all(map(math.isfinite, result.values())):
                raise FloatingPointError(f"{key}: {result}")
            writer.writerow({"id": key, "width": pic.width, "height": pic.height, **result})
            if i == 1 or i % 20 == 0 or i == len(rows):
                f.flush()
                print(f"{name} {i}/{len(rows)} {key} {time.perf_counter() - start:.1f}s", flush=True)
    atomic_json(
        folder / "eval-rank0.json",
        {
            "images": len(rows),
            "seconds": time.perf_counter() - start,
            "peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
        },
    )


def command(name, folder):
    return [sys.executable, "-B", "-u", str(HERE / "run_transfer_grid.py"), "--worker", name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=ALL, help=argparse.SUPPRESS)
    parser.add_argument("--max-gpus", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    args = parser.parse_args()
    if args.worker:
        evaluate(args.worker)
        return
    with (OUT / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = prepare(args.legacy, args.archives)
        schedule(RUN, ALL, args.max_gpus, lock, command, lambda n: check(n, rows))


if __name__ == "__main__":
    main()
