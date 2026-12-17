"""Lightweight output checks for the queue, including partial restarts."""

from r4_data import ORIGINAL, CLASSICAL, PERCEPTUAL, indexed, pairs
from r6_common import parts, train, work, check, sha, read, pred, DIAG


def source_digest(run, c, d):
    f = work(run, c, d)
    return (
        sha(f / "mix.csv")
        if parts(c)[1].startswith("M")
        else sha(train(run, c) / "2000_G.pth")
    )


def output(run, c, k, d):
    p = work(run, c, d)
    if k == "costs":
        f = p / "costs.json"
        check(read(f)["sha256"] == source_digest(run, c, d), f)
    elif k == "render":
        f = p / "metrics-rank0.csv"
        check(
            read(p / "render.json") == dict(dataset=d, sha256=source_digest(run, c, d)),
            p,
        )
        check(
            set(indexed(f, pairs(d), ORIGINAL))
            == {x.stem for x in (p / "fused").glob("*.png")},
            f,
        )
    elif k in ("FCOS", "FRCNN"):
        f = pred(run, c, k)
        check(set(read(f)) == set(pairs(d)), f)
    elif k == "stats":
        f = p / "stats.npz"
        check(read(p / "summary.json")["sha256"] == sha(f), f)
    else:
        f = p / ("segmentation.csv" if k == "segment" else k + ".csv")
        indexed(
            f, pairs(d), {"iqa": PERCEPTUAL, "classical": CLASSICAL, "segment": ()}[k]
        )
        if k == "segment":
            check({x.stem for x in (p / "masks").glob("*.png")} == set(pairs(d)), p)
    return sha(f)
