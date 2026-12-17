"""R5-compatible RGB rendering and scoring. Never fetch missing weights."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from r6_common import R3, train, read, check, sha, save, work, history, pairs, indexed
from r7_common import matrix, protocol
from r4_data import ORIGINAL, CLASSICAL, PERCEPTUAL
from r7_stats import pred


def source_digest(run, c, d):
    return sha(train(run, c) / "2000_G.pth")


def evaluate(run, c, k, d):
    if k == "stats":
        from r7_stats import collect

        return collect(run, c)
    import torch, compare
    from r4_eval import render_images, score_images
    from r4_data import ORIGINAL
    from r3_eval import detect, segment
    from r5_eval import costs
    from r6_train import make_model

    torch.set_num_threads(1)
    path = work(run, c, d)
    path.mkdir(exist_ok=True, parents=True)
    x = matrix(run)[c]

    def load():
        folder = train(run, c)
        g = folder / "2000_G.pth"
        model = make_model(x.reference, g)
        st = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        check(
            st["protocol"] == read(folder / "protocol.json") == protocol(run, x, 2000)
            and st["step"] == 2000
            and st["stats"]["frozen_verified"]
            and st["protocol"]["cell"] == c
            and sha(g) == read(folder / "verified.json")["sha256"],
            c,
        )
        torch.testing.assert_close(st["model"], model.state_dict(), atol=0, rtol=0)
        return model.eval().cuda()

    with torch.inference_mode():
        if k == "costs":
            result = costs(load(), history(x.reference), source_digest(run, c, d))
            save(path / "costs.json", dict(result, loss=x.arm))
        elif k == "render":
            workers = 2 if d == "TNO" else 4
            with ProcessPoolExecutor(workers) as pool:
                digest = pool.submit(source_digest, run, c, d)
                model = load()
                render_images(
                    path,
                    d,
                    model,
                    dict(sha256=digest.result()),
                    pool=pool,
                    depth=2 * workers,
                )
        elif k in ("classical", "iqa"):
            base = indexed(path / "metrics-rank0.csv", pairs(d), ORIGINAL)
            score_images(path, path / "fused", base, c, d, k)
        elif k == "segment":
            segment(path, list(pairs(d)))
        elif k in ("FRCNN", "FCOS"):
            detect(R3, path, second=k == "FCOS")
        else:
            raise ValueError(k)


def validate_output(run, c, k, d):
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


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), *sys.argv[2:])
