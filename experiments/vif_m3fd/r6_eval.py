"""R5-compatible RGB rendering and scoring. Never fetch missing weights."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from r6_common import (
    R3,
    train,
    read,
    parts,
    check,
    sha,
    save,
    work,
    history,
    pairs,
    indexed,
)
from r6_validate import source_digest


def evaluate(run, c, k, d):
    if k == "stats":
        from r6_stats import collect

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
    mix = parts(c)[1].startswith("M")

    def load():
        folder = train(run, c)
        g = folder / "2000_G.pth"
        model = make_model(c, g)
        st = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        check(
            st["protocol"] == read(folder / "protocol.json")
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
            result = costs(load(), history(c), source_digest(run, c, d))
            save(path / "costs.json", dict(result, loss=parts(c)[1]))
        elif k == "render":
            if mix:
                for key, r in indexed(path / "mix.csv", pairs(d)).items():
                    check(sha(path / "fused" / (key + ".png")) == r["sha256"], key)
            workers = 2 if d == "TNO" else 4
            with ProcessPoolExecutor(workers) as pool:
                digest = pool.submit(source_digest, run, c, d)
                model = None if mix else load()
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


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), *sys.argv[2:])
