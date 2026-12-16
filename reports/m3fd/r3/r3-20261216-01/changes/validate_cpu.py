"""Validate saved, CPU-only control checks and the two paired Gloo training trials."""

import collections
import hashlib
import re
from pathlib import Path
import sys
from gate_stats import bootstrap
from r3_common import check, read, rows, sha, save, utc, POL, OUT
from r3_worker import verify

run = Path(sys.argv[1])
rep = Path(sys.argv[2])
root = run / "smoke"
cases = []
expected = read(POL / "manifest.json")["batches"]
par = {
    f"{r}-{s}": h
    for r, s, h in re.findall(r"BATCH (\d+) (\d+) ([0-9a-f]{64})", (OUT / "E2/train.log").read_text())
}
for model in ("A11", "Aref"):
    p = root / "gloo" / model
    info = verify(p)
    for stage, resume in (("resume", 10), ("straight", 0)):
        path = p / stage
        st = read(path / "step-20.json")
        check(
            st["step"] == 20
            and st["resumed_from"] == resume
            and st["frozen_verified"]
            and st["reload_verified"],
            stage,
        )
        for r in (0, 1):
            for s in (1, 20):
                key = f"{r}-{s}"
                check((path / f"batch-{key}.sha256").read_text().strip() == expected[key] == par[key], key)
        info[stage + "_G_sha256"] = sha(path / "20_G.pth")
    cases.append(dict(model=model, loss=read(p / "resume/protocol.json")["r3"]["loss"], **info))
for label, x in read(rep / "bootstrap/draws.json").items():
    w = bootstrap(x["ids"])
    check(x["sha256"] == hashlib.sha256(w.astype("<f4").tobytes()).hexdigest(), label)
control = rows(rep / "cpu-controls-paired.csv")
check(len(control) == 72 and all(int(i["valid_draws"]) == 5000 for i in control), "paired draws")
images = 0
for group in ("IR", "VIS", "mean", "max"):
    for ds, n in (("m3fd", 300), ("msrs", 361)):
        p = root / "cpu-controls" / group / ds
        table = rows(p / "images.csv")
        check(len(table) == len(set(r["id"] for r in table)) == n, group)
        for r in table:
            check(sha(p / "fused" / (r["id"] + ".png")) == r["sha256"], r["id"])
        images += n
for mode in ("native", "random", "imagenet"):
    p = run / "probes" / mode / "semantic"
    q = root / "frozen-replay" / "probes" / mode / "semantic"
    for f in ("summary.csv", "confusion.csv", "coverage.csv"):
        check(sha(p / f) == sha(q / f), mode + f)
    table = rows(run / "probes" / mode / "spatial/per_image.csv")
    num = collections.Counter(set((r["dataset"], r["id"]) for r in table))
    check(len(num) == 661, mode)
out = dict(
    checked=utc(),
    gloo=read(root / "gloo/gradient.json"),
    training=cases,
    baseline_images=images,
    paired_rows=len(control),
    replayed_tables=9,
    spatial_pairs_per_mode=661,
    pytest=(root / "pytest-revised.log").read_text().strip().splitlines()[-1],
)
save(rep / "cpu-verification.json", out)
print(out)
