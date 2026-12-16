"""Use the same quantization, metrics and downstream models as R4."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import compare
import torch
from r3_common import check, read, save
from r4_data import R3, pairs
from r4_eval import render_images, score_images
from r5_data import checkpoint, folder, old, original, split, work
from r5_fusion import PARAMS


def load(run, c):
    from r4_eval import load as legacy
    from r5_train import R4

    if old(c):
        return legacy(R4, old(c))[0]
    s, a, l = split(c)
    f = folder(run, c)
    args = SimpleNamespace(
        variant="original",
        seed=s,
        rec_depth=4,
        checkpoint=f / "2000_G.pth",
        experiment="E0ftVIS" if a == "DINO" else "Aref",
        r3_loss=l,
        r3_token_mode="native",
        r3_extra="none",
        r5_fuser=None if a == "DINO" else a,
    )
    model = compare.load_evaluation_model(args, 0).eval()
    state = torch.load(f / "final.pt", map_location="cpu", weights_only=True)
    check(
        state["step"] == 2000
        and state["stats"]["frozen_verified"]
        and state["protocol"] == read(f / "protocol.json")
        and compare.gates.digest(state["model"].items()) == compare.gates.digest(model.state_dict().items()),
        f,
    )
    return model.cuda()


@torch.inference_mode()
def costs(model, c, digest):
    from gate_eval import pair, profile
    from torch.utils.flop_counter import FlopCounterMode

    result = profile(model)
    a, b = pair(next(iter(pairs("M3FD"))))
    with torch.autocast("cuda", dtype=torch.bfloat16), FlopCounterMode(display=False) as counter:
        model.predict(a, b)
    ops = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
    s, arch, loss = split(c)
    active = sum(
        p.numel()
        for k, p in model.named_parameters()
        if not k.startswith(("recA.", "recB.")) and not k.endswith(".mask_token")
    )
    fusion = sum(p.numel() for p in model.parameters() if p.requires_grad)
    check(fusion == PARAMS["F4" if arch == "DINO" else arch], (fusion, c))
    check(any("conv" in k for k in ops) and ("aten.bmm" in ops) == (arch not in ("F0", "F1", "F5")), ops)
    result.update(
        sha256=digest,
        seed=s,
        architecture=arch,
        loss=loss,
        active=active,
        fusion=fusion,
        flops=int(counter.get_total_flops()),
        operators=ops,
    )
    print(result, flush=True)
    return result


@torch.inference_mode()
def regression(run, c):
    import numpy as np
    from PIL import Image
    from r3_eval import quality
    from r4_data import SIZES
    from r4_eval import gray, predict
    from r5_archive import base as archived
    from r5_archive import replay_ids
    from r5_data import raw

    check(old(c), c)
    model = load(run, c)
    entries = []
    for d in SIZES:
        pairs_d = pairs(d)
        base = archived(run, c, d)
        keys = [k for dataset, k in replay_ids() if dataset == d]
        for k in keys:
            paths = pairs_d[k]
            image = predict(model, paths)
            file = raw(run, c, d) / "fused" / (k + ".png")
            with Image.open(file) as im:
                check(im.size == image.size and im.tobytes() == image.tobytes(), file)
            with np.errstate(all="ignore"):
                scores = quality(
                    *(gray(p).astype(np.uint8) for p in paths),
                    np.asarray(image.convert("L")),
                    "cuda",
                    qy="legacy",
                )
            err = max(abs(v - float(base[k][m])) for m, v in scores.items())
            check(err < 1e-8, (file, err))
            entries.append({"dataset": d, "id": k, "error": err})
    save(run / "regression" / (c + ".json"), {"sha256": checkpoint(run, c), "records": entries})


def worker(run, kind, c, ds):
    torch.set_num_threads(1)
    path = work(run, c, ds)
    path.mkdir(parents=True, exist_ok=True)
    if kind == "replay":
        regression(run, c)
        return
    if kind == "costs":
        save(path / "costs.json", costs(load(run, c), c, checkpoint(run, c)))
        return
    check(not old(c), c)
    if kind == "render":
        # Start the CPU processes before initializing CUDA. They never load a GPU model.
        workers = 2 if ds == "TNO" else 4
        print(f"Parallel PNG, MI and Qabf: {workers} CPU workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            digest = pool.submit(checkpoint, run, c)
            model = load(run, c)
            render_images(path, ds, model, {"sha256": digest.result()}, qy="both", pool=pool, depth=2 * workers)
    elif kind in ("classical", "iqa"):
        score_images(path, path / "fused", original(run, c, ds), c, ds, kind)
    else:
        from r3_eval import detect, segment

        check({p.stem for p in (path / "fused").glob("*.png")} == set(pairs(ds)), path)
        with torch.inference_mode():
            if kind == "segment":
                segment(path, list(pairs(ds)))
            elif kind in ("FRCNN", "FCOS"):
                detect(R3, path, second=kind == "FCOS")
            else:
                raise ValueError(kind)


if __name__ == "__main__":
    worker(Path(sys.argv[1]).resolve(), *sys.argv[2:])
