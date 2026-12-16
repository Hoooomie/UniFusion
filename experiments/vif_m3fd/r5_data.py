"""R5 identifiers and read-only mapping to R4 artifacts."""

from r3_common import check, read, sha
from r4_data import ORIGINAL, indexed, pairs, prediction_file, source
from r4_data import train_dir as archived_dir
from r5_train import LOSSES, NEW, R4, REPORT, parent, train_dir


def architectures(stage):
    return {"control": ("DINO", "F4"), "fusion": ("F4", *NEW), "all": ("DINO", "F4", *NEW)}[stage]


def cells(stage):
    return [f"s{s}-{a}-{l}" for a in architectures(stage) for s in range(3) for l in LOSSES]


def split(cell):
    s, a, l = cell.split("-")
    check(s in ("s0", "s1", "s2") and a in architectures("all") and l in (*LOSSES, "parent"), cell)
    return int(s[1]), a, l


def old(cell):
    s, a, l = split(cell)
    if a == "DINO" and l == "L0":
        return f"s{s}-E0ft"
    if a == "F4":
        return f"s{s}-Aref-{l}"
    return None


def work(run, c, d=""):
    return run / "cells" / c / d


def raw(run, c, d):
    return source(R4, old(c), d) if old(c) else work(run, c, d)


def predictions(run, c, probe):
    if probe == "LRASPP":
        return raw(run, c, "MSRS") / "segmentation.csv"
    if old(c):
        return prediction_file(R4, old(c), probe)
    return work(run, c, "M3FD") / ("predictions.json" if probe == "FRCNN" else "predictions-fcos.json")


def original(run, c, d):
    return indexed(work(run, c, d) / "metrics-rank0.csv", pairs(d), ORIGINAL)


def folder(run, c):
    return archived_dir(R4, old(c)) if old(c) else train_dir(run, *split(c))


def checkpoint(run, c):
    s, a, l = split(c)
    if old(c):
        return read(REPORT / "protocol.json")["checkpoints"][old(c)]["sha256"]
    f = folder(run, c)
    p = read(f / "protocol.json")
    end = 10000 if l == "parent" else 2000
    g = f / f"{end}_G.pth"
    digest = sha(g)
    side = read(g.with_suffix(".json"))
    check(
        p["steps"] == end
        and p["seed"] == s
        and side == {"protocol": p, "step": end, "sha256": digest}
        and digest == read(f / "verified.json")["sha256"],
        f,
    )
    check(
        p.get("r5_fuser", "DINO") == a
        and p["experiment"] == ("E0ftVIS" if a == "DINO" else "E2" if l == "parent" else "Aref"),
        p,
    )
    if l != "parent":
        check(
            p["init_checkpoint_sha256"] == sha(parent(run, s, a))
            and p["r3"]["loss"] == l
            and p["gate_lr"] is None,
            p,
        )
    return digest
