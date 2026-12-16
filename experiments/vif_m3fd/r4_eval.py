"""Single-stage workers, each with one output directory under the new run."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import compare
import numpy as np
import torch
from PIL import Image
from r3_common import check, read, save, sha, utc
from r4_data import (
    CLASSICAL,
    ORIGINAL,
    PERCEPTUAL,
    R3,
    SIZES,
    history,
    indexed,
    original,
    pairs,
    source,
    split,
    train_dir,
    verify_checkpoint,
    work,
)


def load(run, cell):
    s, name = split(cell)
    info = verify_checkpoint(run, cell)
    folder = train_dir(run, cell)
    g = folder / "2000_G.pth"
    opts = SimpleNamespace(variant="original", seed=s, rec_depth=4, checkpoint=g, experiment="E0ft")
    if name != "E0ft":
        opts.experiment = "Aref"
        opts.r3_loss, opts.r3_token_mode, opts.r3_extra = name[5:], "native", "none"
    model = compare.load_evaluation_model(opts, 0).eval()
    state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    check(
        state["step"] == 2000
        and state["stats"]["frozen_verified"]
        and state["protocol"] == read(folder / "protocol.json")
        and compare.gates.digest(state["model"].items()) == compare.gates.digest(model.state_dict().items()),
        g,
    )
    return model.cuda(), info


def gray(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def classical(args):
    from Metric_torch import (
        CC_function,
        EN_function,
        Nabf_function,
        SCD_function,
        SD_function,
        SF_function,
        SSIM_function,
    )

    key, ir, vi, fused = args
    with Image.open(fused) as im:
        check(im.mode == "RGB" and im.format == "PNG", fused)
        im.verify()
    a, b, f = map(gray, (ir, vi, fused))
    check(a.shape == b.shape == f.shape, key)
    x, y, z = map(torch.from_numpy, (a, b, f))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = {
            "SSIM": SSIM_function(a, b, f),
            "SCD": float(SCD_function(x, y, z)),
            "EN": float(EN_function(z)),
            "SD": float(SD_function(z)),
            "SF": float(SF_function(z)),
            "CC": float(CC_function(x, y, z)),
            "Nabf": float(Nabf_function(a, b, f)),
        }
    check(np.isfinite(list(values.values())).all(), (key, values))
    return dict(id=key, sha256=sha(fused), height=f.shape[0], width=f.shape[1], **values)


def score(run, cell, ds, kind):
    path = work(run, cell, ds)
    files = source(run, cell, ds) / "fused"
    base = original(run, cell, ds)
    score_images(path, files, base, cell, ds, kind)


def score_images(path, files, base, cell, ds, kind):
    fields = CLASSICAL if kind == "classical" else PERCEPTUAL
    target = path / (kind + ".csv")
    done = {}
    if target.is_file():
        from r3_common import rows

        keys = [r["id"] for r in rows(target)]
        check(keys == list(base)[: len(keys)], target)
        done = indexed(target, keys, fields)
        for k, r in done.items():
            check(r["sha256"] == sha(files / (k + ".png")), k)
    todo = [(k, *v, files / (k + ".png")) for k, v in pairs(ds).items() if k not in done]

    def write(records):
        for row in records:
            k = row["id"]
            if kind == "classical":
                check(all(int(row[m]) == int(base[k][m]) for m in ("height", "width")), k)
            done[k] = row
            if len(done) % 20 == 0 or len(done) == len(base):
                save(target, list(done.values()))
                print(utc(), kind, cell, ds, len(done), flush=True)
        indexed(target, base, fields)

    if not todo:
        return
    if kind == "classical":
        with ProcessPoolExecutor(max_workers=12) as pool:
            write(pool.map(classical, todo, chunksize=2))
    else:
        from r4_iqa import Scorer

        scorer = Scorer()
        write(dict(id=k, sha256=sha(f), **scorer(f)) for k, _, _, f in todo)


def predict(model, paths):
    from r3_eval import picture

    sample = compare.load_external_pair(paths)
    a, b = (sample[x][None].cuda() for x in ("A", "B"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return picture(model.predict(a, b))


@torch.inference_mode()
def replay(run, cell):
    """Independently regenerate the archived images in memory. Never modify the archives."""
    from r3_eval import quality

    model, info = load(run, cell)
    result = []
    for ds in SIZES:
        folder = history(cell, ds)
        if not folder:
            continue
        stored = original(run, cell, ds)
        for k, paths in pairs(ds).items():
            image = predict(model, paths)
            file = folder / "fused" / (k + ".png")
            with Image.open(file) as old:
                check(old.size == image.size and old.tobytes() == image.tobytes(), file)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                scores = quality(
                    *(gray(p).astype(np.uint8) for p in paths), np.asarray(image.convert("L")), "cuda", qy="legacy"
                )
            error = max(abs(scores[m] - float(stored[k][m])) for m in ORIGINAL)
            check(error < 1e-8, (file, error))
            result.append({"dataset": ds, "id": k, "sha256": sha(file), "max_abs_error": error})
        print(utc(), cell, ds, len(stored), flush=True)
    check(result, f"No archived images for {cell}")
    save(run / "replay" / (cell + ".json"), {"checkpoint": info["sha256"], "images": result})


@torch.inference_mode()
def render(run, cell, ds):
    check(not history(cell, ds), "history is read-only")
    model, info = load(run, cell)
    # R4 combines new and archived PNG scores using its original metric definition.
    render_images(work(run, cell, ds), ds, model, info, qy="legacy")


def store_and_score(file, paths, image):
    """CPU-only work. Read the saved PNG for every metric, including on resume."""
    from r3_eval import cpu_quality

    if image is not None:
        tmp = file.with_suffix(".partial")
        image.save(tmp, format="PNG")
        tmp.replace(file)
    images = tuple(gray(p).astype(np.uint8) for p in (*paths, file))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return images, cpu_quality(*images)


def rendered_pairs(fused, inputs, model, pool, depth):
    """Keep the CUDA model in this process and bound outstanding CPU images."""
    check(depth > 0, depth)
    pending = deque()
    for k, paths in inputs.items():
        file = fused / (k + ".png")
        image = None if file.exists() else predict(model, paths)
        if pool is None:
            yield k, store_and_score(file, paths, image)
            continue
        pending.append((k, pool.submit(store_and_score, file, paths, image)))
        if len(pending) >= depth:
            key, future = pending.popleft()
            yield key, future.result()
    for key, future in pending:
        yield key, future.result()


@torch.inference_mode()
def render_images(path, ds, model, info, *, qy="corrected", pool=None, depth=1):
    from r3_eval import quality

    fused = path / "fused"
    check(not fused.is_symlink(), fused)
    fused.mkdir(exist_ok=True)
    identity = {"sha256": info["sha256"], "dataset": ds}
    config = path / "render.json"
    if config.exists():
        check(read(config) == identity, config)
    save(config, identity)
    result = []
    for k, (images, scores) in rendered_pairs(fused, pairs(ds), model, pool, depth):
        im = images[2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            metrics = quality(*images, "cuda", qy=qy, cpu_scores=scores)
        check(np.isfinite(list(metrics.values())).all(), k)
        result.append(dict(id=k, height=im.shape[0], width=im.shape[1], **metrics))
        if len(result) % 25 == 0:
            print(utc(), ds, len(result), flush=True)
    save(path / "metrics-rank0.csv", result)


@torch.inference_mode()
def downstream(run, cell, ds, kind):
    from r3_eval import detect, segment

    path = work(run, cell, ds)
    output = path / "fused"
    origin = source(run, cell, ds) / "fused"
    if origin != output and not output.exists():
        output.symlink_to(origin.resolve(), target_is_directory=True)
    check(
        output.resolve() == origin.resolve() and {p.stem for p in output.glob("*.png")} == set(pairs(ds)),
        cell,
    )
    if ds == "M3FD":
        detect(R3, path, second=kind == "FCOS")
    else:
        segment(path, list(pairs(ds)))


@torch.inference_mode()
def costs(run, cell):
    from gate_eval import pair, profile
    from torch.utils.flop_counter import FlopCounterMode

    model, info = load(run, cell)
    result = profile(model)
    check(result["shape"] == [1, 3, 768, 1024], result)
    a, b = pair(next(iter(pairs("M3FD"))))
    with torch.autocast("cuda", dtype=torch.bfloat16), FlopCounterMode(display=False) as counter:
        model.predict(a, b)
    ops = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
    print(ops, flush=True)
    check(any("conv" in key for key in ops) and "aten.bmm" in ops, ops)
    result.update(
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        flops=int(counter.get_total_flops()),
        operators=ops,
        **info,
    )
    save(run / "cells" / cell / "costs.json", result)


def worker(run, kind, cell, ds):
    torch.set_num_threads(1)
    if kind == "replay":
        replay(run, cell)
        return
    if kind == "costs":
        costs(run, cell)
        return
    work(run, cell, ds).mkdir(exist_ok=True, parents=True)
    if kind in ("classical", "iqa"):
        score(run, cell, ds, kind)
    elif kind == "render":
        render(run, cell, ds)
    elif kind in ("FCOS", "FRCNN", "segment"):
        downstream(run, cell, ds, kind)
    else:
        raise ValueError(kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("kind")
    parser.add_argument("cell")
    parser.add_argument("ds", nargs="?", default="")
    args = parser.parse_args()
    worker(args.run.resolve(), args.kind, args.cell, args.ds)
