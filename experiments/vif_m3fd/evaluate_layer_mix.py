"""Evaluate the fixed and learned layer-mix checkpoints on paired VIF images."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import torch
from torch import distributed as dist

from compare import build_model, check_disk, dataset
from report_layer_weights import read_shards, summarize
from sweep_layer_weights import gradient, gray_inputs, image_scores, msrs_pairs


STEPS = (250, 500, 1000, 2000)


def inputs(args, split, rank, world):
    if split == "validation":
        ids = json.loads((args.msrs / "msrs-validation.json").read_text())
        return msrs_pairs(args.msrs / "msrs/trainsets/MSRS", ids[rank::world])
    pairs = dataset("test", split_manifest=args.split_manifest)
    return ((pairs[i], None) for i in range(rank, len(pairs), world))


def checkpoint(args, group, step):
    return args.checkpoint if step == 0 else args.output / group / f"{step}_G.pth"


def load_snapshot(model, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if "layer_mix_logits" in state:
        model.enable_layer_mix()
    else:
        model.layer_mix_logits = None
    model.load_state_dict(state, strict=True)


def infer(model, a, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.fuse(*model.encode(a, b))[..., :a.shape[-2], :a.shape[-1]]


@torch.inference_mode()
def evaluate(args, model, rank, world, split, snapshots):
    check_disk()
    final = args.output / f"{split}-{rank}.csv"
    temporary = final.with_suffix(".partial")
    with temporary.open("w", newline="") as handle:
        writer = None
        for name, group, step in snapshots:
            load_snapshot(model, checkpoint(args, group, step))
            ratios = model.layer_mix_ratios()
            for index, (pair, label) in enumerate(inputs(args, split, rank, world)):
                a, b = (pair[key][None].cuda() for key in ("A", "B"))
                if a.shape != b.shape:
                    raise ValueError(f"Mismatching inputs {pair['A_path']}, {pair['B_path']}")
                fused = infer(model, a, b)
                if step == 0 and index == 0:
                    model.enable_layer_mix()
                    torch.testing.assert_close(fused, infer(model, a, b), atol=0, rtol=0)
                    model.layer_mix_logits = None
                if not torch.isfinite(fused).all():
                    raise FloatingPointError(f"Nonfinite output at {name}, {pair['A_path']}")
                ir, visible = gray_inputs(pair)
                ir_tensor, vi_tensor = (torch.tensor(image, device=a.device, dtype=torch.float32)
                                        for image in (ir, visible))
                edges = gradient(visible)
                regions = None
                if label is not None:
                    person = label == 2
                    ring = (cv2.dilate(person.astype(np.uint8), np.ones((31, 31), np.uint8)) != 0) & (label == 0)
                    if person.sum() >= 32 and ring.sum() >= 32:
                        regions = person, ring
                scores = image_scores(fused, ir, visible, ir_tensor, vi_tensor, edges,
                                      edges >= np.quantile(edges, 0.9), regions)
                row = dict(id=Path(pair["A_path"]).stem, variant=name, height=ir.shape[0],
                           width=ir.shape[1], **scores)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if rank == 0:
                print(f"{split} {name} complete on rank 0, ratios IR/VIS {ratios}", flush=True)
    temporary.replace(final)


def collect(args, split, variants, expected, world):
    groups = read_shards(args.output, split, expected, variants, world)
    results = summarize(groups, expected)
    result = args.output / f"{split}-summary.json"
    temp = result.with_suffix(".partial")
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(result)
    print(f"Verified {len(expected)} {split} pairs × {len(variants)} checkpoints.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--msrs", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    args = parser.parse_args()
    status = args.output / "training-status.txt"
    deadline = monotonic() + 900
    training_status = []
    while len(training_status) < 2:
        if monotonic() > deadline:
            raise TimeoutError("The training launcher did not finish.")
        sleep(2)
        if status.is_file():
            training_status = status.read_text().splitlines()
    if set(training_status) != {"fixed=0", "learned=0"}:
        raise RuntimeError("Both training arms must succeed before evaluation.")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    cv2.setNumThreads(1)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        model = build_model("original", 2026, initialize=False, rec_depth=4).eval().requires_grad_(False).to(device)
        validation = [("baseline", "fixed", 0), *(
            (f"{group}_{step}", group, step) for step in STEPS for group in ("fixed", "learned")
        )]
        evaluate(args, model, rank, world, "validation", validation)
        dist.barrier()
        if rank == 0:
            expected = [Path(name).stem for name in json.loads((args.msrs / "msrs-validation.json").read_text())]
            collect(args, "validation", [row[0] for row in validation], expected, world)
        selection = args.output / "selection.json"
        deadline = monotonic() + 600
        while not selection.is_file():
            if monotonic() > deadline:
                raise TimeoutError("Validation completed without a common test checkpoint selection.")
            sleep(2)
        step = json.loads(selection.read_text())["step"]
        if step not in STEPS:
            raise ValueError(f"Unknown shared checkpoint at step {step}.")
        evaluate(args, model, rank, world, "test", [("baseline", "fixed", step), ("learned", "learned", step)])
        dist.barrier()
        if rank == 0:
            expected = json.loads(args.split_manifest.read_text())["test"]
            collect(args, "test", ["baseline", "learned"], expected, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
