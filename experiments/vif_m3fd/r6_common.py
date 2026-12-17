"""Round six identities, provenance and offline archive checks."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from r3_common import (
    HERE,
    ROOT,
    OUT,
    SPLIT,
    PY,
    check,
    parent,
    read,
    rows,
    save,
    sha,
    utc,
)
from r4_data import R3, QUALITY, SIZES, indexed, pairs, verify_checkpoint, verify_inputs
from r4_iqa import weights
from r5_data import checkpoint, folder, old, predictions, raw, work
from r5_train import R4

BASE = OUT.parent / "r6"
DOC = ROOT / "docs/R6"
MATRIX = DOC / "r6_matrix.csv"
R5 = OUT.parent / "r5/r5-20261216-01"
REF = ROOT / "reports/m3fd/r5" / R5.name
DEV = R3 / "inputs/dev"
FIRST = ("D1", "D2", "D3", "C1", "C2", "C3")
P = ("P4", "P1", "P2", "P3", "P5")
A = ("A1", "A2", "A3", "A4")
CORE = FIRST + P + A
EXTRA = tuple(dict.fromkeys(x["arm"] for x in rows(MATRIX) if x["phase"] == "extra"))
MIX = tuple(f"M{k}{a}{c}" for k in "girsx" for a in "25" for c in "RYC") + ("Mfull",)
DIAG = (1, 20, 200, 500, 1000, 2000)


def cell(arm, seed=0, arch="F2"):
    return f"R6-{arch}-{arm}-s{seed}"


def parts(c):
    tag, a, l, s = c.split("-")
    check(tag == "R6" and s in ("s0", "s1", "s2") and a in ("F2", "F4"), c)
    return a, l, int(s[1])


def history(c):
    a, l, s = parts(c)
    return f"s{s}-{a}-" + ("L0" if l == "B0" else "VIS")


def init_g(c):
    a, l, s = parts(c)
    return parent(R3, s) if a == "F4" else folder(R5, f"s{s}-F2-parent") / "10000_G.pth"


def train(run, c, mode="train"):
    return run / "train" / c if mode == "train" else run / "smoke" / c / mode


def baseline(c):
    return parts(c)[1] in ("B0", "B1")


def images(run, c, d):
    return raw(R5, history(c), d) if baseline(c) else work(run, c, d)


def pred(run, c, k):
    if baseline(c):
        return predictions(R5, history(c), k)
    d, name = {
        "FCOS": ("M3FD", "predictions-fcos.json"),
        "FRCNN": ("M3FD", "predictions.json"),
        "LRASPP": ("MSRS", "segmentation.csv"),
    }[k]
    return work(run, c, d) / name


def preflight(run):
    import sys

    sys.path.insert(0, str(DOC))
    import preflight as checks

    checks.check_matrix()
    checks.checked_json(
        SPLIT, "7033997e00cac63a4656376ef63afeaf4c596fc0b6ec821f5b16e09539b1b0dd"
    )
    p = checks.checked_json(
        REF / "protocol.json",
        "ac53a728f008d5067ee983cda453209779b8c17296a08d4461618ab6f522b5b5",
    )
    check(read(REF / "audit.json")["status"] == "passed", REF)
    targets = {}
    for arch in ("F2", "F4"):
        for s in range(3):
            for l in ("B0", "B1"):
                c = cell(l, s, arch)
                targets[c] = dict(
                    parent=p["checkpoints"][history(c)]["parent"],
                    endpoint=p["checkpoints"][history(c)]["sha256"],
                )
    missing = {}

    def verify(tag, fn):
        try:
            fn()
        except (ValueError, FileNotFoundError, KeyError, OSError) as e:
            missing[tag] = str(e)

    verify("eval_inputs", verify_inputs)
    verify("iqa", lambda: weights(fetch=False))
    for part in ["train", "test"]:
        for band in ("ir", "vi"):
            check(
                sorted(f.stem for f in (ROOT / "data/M3FD" / part / band).glob("*.png"))
                == read(ROOT / "data/M3FD/split.json")[part],
                (part, band),
            )
    todo = []

    def archive(c):
        b = history(c)
        f = folder(R5, b)
        if old(b):
            verify_checkpoint(R4, old(b))
        check(
            checkpoint(R5, b) == sha(f / "2000_G.pth") == targets[c]["endpoint"]
            and (f / "final.pt").is_file(),
            f,
        )
        for k in ("FRCNN", "FCOS", "LRASPP"):
            q = predictions(R5, b, k)
            check(sha(q) == p["evidence"][str(q.relative_to(ROOT))], q)
        for d in SIZES:
            q = work(R5, b, d) / "quality.csv"
            check(sha(q) == p["evidence"][str(q.relative_to(ROOT))], q)
            for key, row in indexed(q, pairs(d), QUALITY).items():
                todo.append(
                    (c, raw(R5, b, d) / "fused" / (key + ".png"), row["sha256"])
                )

    for c, meta in targets.items():

        def base():
            g = init_g(c)
            check(sha(g) == meta["parent"], g)
            if parts(c)[0] == "F2":
                check(
                    checkpoint(
                        R5, history(c)[: -len(history(c).split("-")[-1])] + "parent"
                    )
                    == meta["parent"],
                    g,
                )

        verify("parent-" + c, base)
        verify(c, lambda: archive(c))

    def png(info):
        c, f, h = info
        verify(c, lambda: check(sha(f) == h, f))

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(png, todo))
    meta = dict(
        r5=sha(REF / "protocol.json"),
        matrix=sha(MATRIX),
        split=sha(SPLIT),
        targets=targets,
    )
    if run:
        run.mkdir(exist_ok=True, parents=True)
        file = run / "manifest.json"
        if file.exists():
            check(read(file) == meta, "input hashes changed")
        else:
            save(file, meta)
            (run / MATRIX.name).write_bytes(MATRIX.read_bytes())
            save(
                run / "environment.json",
                dict(
                    head=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    started=utc(),
                    python=PY,
                ),
            )
        save(run / "missing.json", missing)
    print("Verified archive", len(todo), "PNG checks, issues", missing, flush=True)
    return missing
