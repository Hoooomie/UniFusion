"""Evaluate all 16 seed-0 gate cells on external IVIF inputs, without training."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from project import paths as assets

from gate_routes import ROUTES
from PIL import Image
from run_gate import HERE, OUT, ROOT, checkpoint, idle

ROAD_REVISION = "ab71420f8fc96396eeb97eecf3694909b3feb656"
ROAD_URL = f"https://codeload.github.com/hanna-xu/RoadScene/zip/{ROAD_REVISION}"
ROAD_ARCHIVE = assets.archive("roadscene.zip")
LEGACY = assets.LEGACY / "data/raw"
RUN = ROOT / "runs/vif_m3fd/external-grid-s0"
REFERENCE = ROOT / "reports/roadscene"
METRICS = ("MI", "VIF", "Qabf", "Qy")
MODELS = ("E0-old", *ROUTES)
SETS = {
    "TNO37": ("tno.zip", 37, "d3a92d1e567047cfa1a0c9e48b1832ebdcbc277f6dc0ca52cc3bf0db0230c436"),
    "Road42": ("roadscene.zip", 42, "525fa313099851af43e35a0c0b2012a2b9e795e323c53c4b520c3e674db55d32"),
    "Road221": ("roadscene.zip", 221, "8327708669f6c44e7ec6591d9e7a870b8b51617d210c5f1304f2a771cc86ef65"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(legacy, road_archive):
    """Preserve original encoded bytes. Keep distinct encodings and dataset IDs separate."""
    assets.prepare_inputs(RUN, assets.DATA / "benchmarks/external-grid-s0")
    manifest = read(REFERENCE / "roadscene-pairs.csv")
    expected = {r["id"]: (int(r["width"]), int(r["height"])) for r in manifest}
    rows = {}
    for subset, (archive_name, count, sha) in SETS.items():
        full = subset == "Road221"
        archive = road_archive if full else legacy / archive_name
        if digest(archive) != sha:
            raise ValueError(f"Unexpected archive checksum: {archive}")
        folders = {"cropinfrared": "ir", "crop_LR_visible": "vi"} if full else {"ir": "ir", "vi": "vi"}
        records = {}
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                source = Path(info.filename)
                if source.parent.name not in folders or source.suffix.lower() not in (".jpg", ".png"):
                    continue
                band = folders[source.parent.name]
                key = source.stem
                name = f"{subset}_{key}"
                data = zf.read(info)
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    w, h = im.size
                if full and expected.get(key) != (w, h):
                    raise ValueError(f"Unexpected RoadScene ID or size: {key} {w} {h}")
                row = records.setdefault(
                    key, {"id": name, "subset": subset, "source_id": key, "width": w, "height": h}
                )
                if (w, h) != (row["width"], row["height"]) or band in row:
                    raise ValueError(f"Mismatched dimensions or duplicate: {name} {band}")
                dest = RUN / "inputs" / band / (name + source.suffix.lower())
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.read_bytes() != data:
                    raise ValueError(f"Existing source differs: {dest}")
                if not dest.exists():
                    dest.write_bytes(data)
                row[band] = str(dest.relative_to(RUN))
                row[band + "_sha256"] = hashlib.sha256(data).hexdigest()
        if len(records) != count or not all("ir" in r and "vi" in r for r in records.values()):
            raise ValueError(f"Incomplete {subset}")
        if full and set(records) != set(expected):
            raise ValueError("RoadScene inputs differ from original 221-pair manifest")
        rows.update({r["id"]: r for r in records.values()})
    for band in ("ir", "vi"):
        paths = [RUN / r[band] for r in rows.values()]
        if set(paths) != set((RUN / "inputs" / band).iterdir()):
            raise ValueError("Unexpected files in input directory")
    return dict(sorted(rows.items()))


def validate(folder, rows, metrics=METRICS):
    stats = json.loads((folder / "eval-rank0.json").read_text())
    scores = read(folder / "metrics-rank0.csv")
    if stats["images"] != len(rows) or [r["id"] for r in scores] != list(rows):
        raise ValueError(f"Incorrect evaluation sample IDs for {folder}")
    files = {x.stem for x in (folder / "fused").glob("*.png")}
    if files != set(rows):
        raise ValueError(f"Missing or extra images in {folder}")
    for r in scores:
        key = r["id"]
        if not all(math.isfinite(float(r[k])) for k in metrics):
            raise ValueError(f"Nonfinite metric for {key}")
        size = rows[key]["width"], rows[key]["height"]
        with Image.open(folder / "fused" / (key + ".png")) as output:
            if output.size != size or size != (int(r["width"]), int(r["height"])) or output.mode != "RGB":
                raise ValueError(f"Output dimensions or channels differ for {key}")
            output.verify()
    return scores


def external_command(name, folder):
    return [
        sys.executable,
        "-B",
        "-u",
        str(HERE / "compare.py"),
        "test",
        "--variant",
        "original",
        "--rec-depth",
        "4",
        "--experiment",
        name.split("-")[0],
        "--checkpoint",
        str(checkpoint(name)),
        "--test-data",
        str(RUN / "inputs"),
        "--output",
        str(folder),
    ]


def launch(folder, cmd, uuid, lock):
    folder.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        RANK="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("LD_LIBRARY_PATH", None)
    with (folder / "test.log").open("a") as log:
        print(time.ctime(), folder.name, uuid, flush=True)
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--road-archive", type=Path, default=ROAD_ARCHIVE)
    parser.add_argument("--max-gpus", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    RUN.mkdir(exist_ok=True, parents=True)
    lock = (OUT / "suite.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = prepare(args.legacy, args.road_archive)
    models = {}
    for n in MODELS:
        sha = digest(checkpoint(n))
        if sha != json.loads((OUT / n / "analysis.json").read_text())["sha256"]:
            raise ValueError(f"Checkpoint changed for {n}")
        models[n] = sha
    config = {
        "datasets": SETS,
        "road_url": ROAD_URL,
        "tr_source": "TarDAL proxy, not verified against UniFusion",
        "inputs": rows,
        "checkpoints": models,
        "precision": "BF16 model, IEEE FP32 VIF",
    }
    path = RUN / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Inputs or weights differ from previous run")
    atomic_json(path, config)
    schedule(RUN, MODELS, args.max_gpus, lock, external_command, lambda name: validate(RUN / name, rows))


def schedule(root, models, max_gpus, lock, command, check, marker="eval-rank0.json"):
    """Schedule one process per idle GPU and validate each finished task."""
    if not 1 <= max_gpus <= 6:
        raise ValueError("Expected one to six devices")
    pending = list(models)
    done, active, failed, since = [], {}, [], {}
    for name in models:
        if (root / name / marker).is_file():
            check(name)
            pending.remove(name)
            done.append(name)
    while pending or active:
        for name, (job, card) in list(active.items()):
            if job.poll() is None:
                continue
            del active[name]
            try:
                if job.returncode:
                    raise RuntimeError(f"exit {job.returncode}")
                check(name)
                done.append(name)
                print(time.ctime(), name, "validated", flush=True)
            except (OSError, ValueError, RuntimeError, SyntaxError, KeyError, csv.Error) as exc:
                failed.append(name)
                print(time.ctime(), name, repr(exc), flush=True)
        busy = {card for job, card in active.values()}
        available = idle() if pending else {}
        now = time.monotonic()
        since = {i: since.get(i, now) for i in available if i not in busy}
        for i, t in tuple(since.items()):
            if not pending or len(active) >= max_gpus:
                break
            if now - t >= 10:
                name = pending.pop(0)
                folder = root / name
                active[name] = (launch(folder, command(name, folder), available[i], lock), i)
                del since[i]
        atomic_json(
            root / "jobs.json",
            {
                "active": {n: {"pid": j.pid, "card": i} for n, (j, i) in active.items()},
                "pending": pending,
                "done": done,
                "failed": failed,
            },
        )
        if pending or active:
            time.sleep(3)
    if failed:
        raise SystemExit(f"Check logs and rerun to resume: {failed}")


if __name__ == "__main__":
    run()
