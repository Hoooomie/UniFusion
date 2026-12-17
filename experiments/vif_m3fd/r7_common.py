"""Immutable R7 matrix and seed-specific bindings to the original R5/R6 runs."""

from dataclasses import dataclass, asdict, replace
from pathlib import Path
from r6_common import (
    ROOT,
    HERE,
    cell,
    read,
    rows,
    check,
    sha,
    SPLIT,
    init_g,
    R5,
    history,
    folder,
)

BASE = R5.parent.parent / "r7"
DOC = ROOT / "docs/R7"
MATRIX = DOC / "r7_matrix.csv"
OLD = BASE.parent / "r6/r6-20261217-01"
REF = ROOT / "reports/m3fd/r6" / OLD.name
REPORT = ROOT / "reports/m3fd/r7"


@dataclass(frozen=True)
class Config:
    arch: str
    seed: int
    lambda_vis: float
    beta: float
    map: str
    intensity: float
    phase: str
    source_cell: str = ""

    @property
    def arm(self):
        return f"{self.map}_L{self.lambda_vis:g}_B{round(100 * self.beta):03d}_I{self.intensity:g}".replace(
            ".", "p"
        )

    @property
    def id(self):
        return f"R7-{self.arch}-{self.arm}-s{self.seed}"

    @property
    def reference(self):
        return cell("B1", self.seed, self.arch)

    def row(self):
        return dict(
            id=self.id, **asdict(self), new_steps=0 if self.source_cell else 2000
        )


def parse(r):
    x = Config(
        r["arch"],
        int(r["seed"]),
        float(r["lambda_vis"]),
        float(r["beta"]),
        r["map"],
        float(r["intensity"]),
        r["phase"],
        r["source_cell"],
    )
    check(
        x.id == r["id"]
        and x.seed in range(3)
        and x.arch in ("F2", "F4")
        and x.map in ("none", "local", "mean", "shift")
        and (x.map == "none") == (x.beta == 0)
        and 0 <= x.beta <= 1
        and 0 <= x.lambda_vis <= 8
        and 0 < x.intensity <= 20
        and int(r["new_steps"]) == x.row()["new_steps"],
        r,
    )
    return x


def matrix(run=None):
    entries = [parse(r) for r in rows(MATRIX)]
    if run:
        for f in ("matched.csv", "f4.csv"):
            if (run / f).exists():
                entries.extend(parse(r) for r in rows(run / f))
    result = {x.id: x for x in entries}
    check(len(result) == len(entries), "duplicate cell")
    return result


def transfer_refs():
    return [
        replace(
            x, arch="F4", source_cell=cell(x.source_cell.split("-")[2], x.seed, "F4")
        )
        for x in matrix().values()
        if x.source_cell and x.source_cell.split("-")[2] in ("B1", "D2", "C3")
    ]


def protocol(run, x, steps):
    check(not x.source_cell, x)
    manifest = read(run / "manifest.json")
    files = [
        HERE / n
        for n in (
            "r7_common.py",
            "r7_loss.py",
            "r7_train.py",
            "r6_loss.py",
            "r6_train.py",
            "compare.py",
            "polarity.py",
            "conflict_map.py",
            "gate_experiment.py",
        )
    ]
    files.extend([ROOT / "models/loss_vif.py", run / "manifest.json", MATRIX, SPLIT])
    if x.phase in ("matched", "f4"):
        files.append(run / (x.phase + ".csv"))
    ref = read(folder(R5, history(x.reference)) / "protocol.json")
    parent = sha(init_g(x.reference))
    check(
        parent == ref["init_checkpoint_sha256"] == manifest["parents"][x.reference]
        and sha(MATRIX) == manifest["matrix"]
        and sha(SPLIT) == manifest["split"],
        x.id,
    )
    return dict(
        **asdict(x),
        cell=x.id,
        steps=steps,
        head=manifest["head"],
        parent=parent,
        batch=16,
        world=2,
        patch_size=128,
        workers=3,
        amp="bf16",
        loss_dtype="fp32",
        lr=2e-5,
        optimizer="Adam",
        frozen=ref["frozen_sha256"],
        shared=ref["shared_sha256"],
        inputs={str(p.relative_to(ROOT)): sha(p) for p in files},
    )
