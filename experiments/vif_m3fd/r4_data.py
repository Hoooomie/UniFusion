"""Inputs, reuse rules and protocol checks for the three-model benchmark."""

import math
from functools import lru_cache
from pathlib import Path

from project import paths as assets
from r3_common import (
    DET,
    FCOS,
    FCOS_HASH,
    MSRS,
    OUT,
    POL,
    ROOT,
    SEG,
    SPLIT,
    VIT,
    check,
    parent,
    read,
    rows,
    sha,
)
from r4_train import R3, fingerprints, ref

MODELS = ("E0ft", "Aref-L0", "Aref-VIS")
SEEDS = (0, 1, 2)
SIZES = {"M3FD": 300, "MSRS": 361, "RoadScene": 221, "TNO": 37}
EXTERNAL = OUT.parent / "external-grid-s0"
ORIGINAL = ("MI", "VIF", "Qabf", "Qy")
CLASSICAL = ("SSIM", "SCD", "EN", "SD", "SF", "CC", "Nabf")
PERCEPTUAL = ("NIQE", "BRISQUE", "MUSIQ", "MANIQA")
QUALITY = ORIGINAL + CLASSICAL + PERCEPTUAL
CELLS = tuple(f"s{s}-{m}" for s in SEEDS for m in MODELS)


def split(cell):
    check(cell in CELLS, cell)
    return int(cell[1]), cell[3:]


def train_dir(run, cell):
    s, model = split(cell)
    if model == "E0ft":
        return POL / "E0ft" if s == 0 else run / "train" / f"s{s}" / "E0ft"
    return ref(s, model.split("-")[1]) / "train"


def history(cell, ds):
    s, model = split(cell)
    if ds in ("RoadScene", "TNO"):
        if s == 0 and model in ("E0ft", "Aref-L0"):
            return POL / "eval" / ("E0ft" if model == "E0ft" else "Aref") / "external"
    elif model != "E0ft":
        return ref(s, model.split("-")[1]) / ds.lower()
    elif s == 0:
        return POL / "eval/E0ft" / ds
    return None


def work(run, cell, ds):
    return run / "cells" / cell / ds


def source(run, cell, ds):
    return history(cell, ds) or work(run, cell, ds)


@lru_cache(None)
def pairs(ds):
    if ds == "M3FD":
        base, ids = assets.M3FD / "test", read(SPLIT)["test"]
    elif ds == "MSRS":
        base, ids = MSRS / "inputs", [r["id"] for r in rows(R3 / "inputs/msrs.csv")]
    else:
        sub = {"RoadScene": "Road221", "TNO": "TNO37"}[ds]
        items = read(EXTERNAL / "protocol.json")["inputs"]
        return {
            k: tuple(EXTERNAL / r[b] for b in ("ir", "vi"))
            for k, r in sorted(items.items())
            if r["subset"] == sub
        }
    return {k: tuple(base / b / (k + ".png") for b in ("ir", "vi")) for k in ids}


def verify_inputs():
    old = {Path(k).name: v for k, v in read(R3 / "inputs/verified.json").items()}
    files = (SPLIT, VIT, DET, SEG, R3 / "inputs" / FCOS, R3 / "inputs/sources.json")
    hashes = {f.name: sha(f) for f in files}
    check(hashes == {f.name: old[f.name] for f in files} and hashes[FCOS] == FCOS_HASH, "upstream inputs")
    split_data = read(SPLIT)
    check(
        len(set(split_data["train"])) == 3690
        and not set(split_data["train"]).intersection(split_data["test"]),
        "M3FD split",
    )
    for k in split_data["train"]:
        for b in ("ir", "vi"):
            file = assets.M3FD / "train" / b / (k + ".png")
            check(file.is_file(), file)
    ms = {r["id"]: r for r in rows(R3 / "inputs/msrs.csv")}
    ext = read(EXTERNAL / "protocol.json")["inputs"]
    for ds, n in SIZES.items():
        check(len(pairs(ds)) == n, ds)
        for key, paths in pairs(ds).items():
            for band, path in zip(("ir", "vi"), paths):
                check(path.is_file() and path.stem == key, path)
                if ds != "M3FD":
                    check(sha(path) == (ms if ds == "MSRS" else ext)[key][band + "_sha256"], path)
            if ds == "MSRS":
                gt = MSRS / "inputs/Segmentation_labels" / (key + ".png")
                check(sha(gt) == ms[key]["Segmentation_labels_sha256"], gt)
    return hashes


def verify_checkpoint(run, cell):
    s, model = split(cell)
    folder = train_dir(run, cell)
    g = folder / "2000_G.pth"
    p = read(folder / "protocol.json")
    digest = sha(g)
    check(
        p["steps"] == 2000
        and p["seed"] == s
        and p["training"] == "gate_tuning"
        and p["split_manifest_sha256"] == sha(SPLIT)
        and p["batch"] == 16
        and p["world"] == 2
        and p["patch_size"] == 128
        and p["amp"]
        and p["outer_lr"] == 2e-5,
        folder,
    )
    if model == "E0ft":
        base = (OUT / "E0" if not s else folder.parent / "E0") / "10000_G.pth"
        check(p["experiment"] == "E0ft" and p["polarity"]["loss"] == "L0", p)
        if s:
            check(digest == read(folder / "verified.json")["sha256"], g)
    else:
        base = parent(R3, s)
        side = read(g.with_suffix(".json"))
        check(
            p["experiment"] == "Aref"
            and p["r3"]["loss"] == model[5:]
            and p["r3"]["token_mode"] == "native"
            and p["r3"]["extra"] == "none"
            and p == side["protocol"]
            and digest == side["sha256"],
            g,
        )
    base_pro = read(base.parent / "protocol.json")
    check(
        p["init_checkpoint_sha256"] == sha(base)
        and base_pro["seed"] == s
        and base_pro["experiment"] == ("E0" if model == "E0ft" else "E2")
        and base_pro["steps"] == 10000,
        base,
    )
    fingerprints(folder, s, [1, 20, 200, 2000])
    for ds in SIZES:
        h = history(cell, ds)
        if h:
            meta = h / "verified.json" if POL in h.parents else h / (ds.lower() + ".done.json")
            check(read(meta)["sha256"] == digest, meta)
    return {
        "model": model,
        "seed": s,
        "sha256": digest,
        "parent_sha256": p["init_checkpoint_sha256"],
        "checkpoint": str(g.relative_to(ROOT)),
        "protocol": sha(folder / "protocol.json"),
    }


def indexed(file, ids, fields=(), mixed=False):
    data = rows(file)
    by_id = {v["id"]: v for v in data}
    check(len(data) == len(by_id) and (set(by_id) == set(ids) if not mixed else set(ids) <= set(by_id)), file)
    for k in ids:
        check(all(math.isfinite(float(by_id[k][m])) for m in fields), (file, k))
    return {k: by_id[k] for k in ids}


def original(run, cell, ds):
    folder = source(run, cell, ds)
    return indexed(folder / "metrics-rank0.csv", pairs(ds), ORIGINAL, folder.name == "external")


def prediction_file(run, cell, detector):
    key = "predictions-fcos.json" if detector == "FCOS" else "predictions.json"
    old = history(cell, "M3FD")
    if old and (old / key).is_file():
        return old / key
    return work(run, cell, "M3FD") / key
