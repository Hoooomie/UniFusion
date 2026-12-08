"""Evaluate training crop sizes at matched steps, then test the shared selection."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import torch
from torch import distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/vif_m3fd"))

from compare import build_model
from evaluate_layer_mix import collect, evaluate, inputs
from report_layer_weights import summarize

STEPS = (250, 500)


def read_results(output, split, baseline, candidate):
    groups = {"baseline": {}, candidate: {}}
    path = output / f"{split}-per-pair.csv"
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] == baseline:
                groups["baseline"][row["id"]] = row
            elif row["variant"] == candidate:
                groups[candidate][row["id"]] = row
    return groups


def paired_report(output, split, baseline, candidate, ids=None):
    groups = read_results(output, split, baseline, candidate)
    if ids is None:
        ids = list(groups["baseline"])
    return summarize({name: {key: rows[key] for key in ids} for name, rows in groups.items()}, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("output", "checkpoint", "msrs", "split-manifest"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    cv2.setNumThreads(1)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        model = build_model("original", 2026, initialize=False, rec_depth=4)
        model.eval().requires_grad_(False).to(device)
        validation = [("baseline", "patch128", 0)] + [
            (f"patch{size}_{step}", f"patch{size}", step)
            for step in STEPS for size in (128, 160)
        ]
        evaluate(args, model, rank, world, "validation", validation)
        dist.barrier()
        selection = torch.zeros((), dtype=torch.int64, device=device)
        if rank == 0:
            names = json.loads((args.msrs / "msrs-validation.json").read_text())
            expected = [Path(name).stem for name in names]
            collect(args, "validation", [row[0] for row in validation], expected, world)
            results = json.loads((args.output / "validation-summary.json").read_text())
            step = max(STEPS, key=lambda s: sum(results[f"patch{size}_{s}"]["Qabf"]["mean"]
                                                for size in (128, 160)))
            selection.fill_(step)
            large_person = [
                Path(pair["A_path"]).stem
                for pair, label in inputs(args, "validation", 0, 1)
                if (label == 2).mean() >= 0.01
            ]
            report = {
                "selected_step": step,
                "criterion": "highest mean validation Qabf averaged across both sizes",
                "paired_by_step": {
                    s: paired_report(args.output, "validation", f"patch128_{s}", f"patch160_{s}")
                    for s in STEPS
                },
                "person_area_at_least_one_percent": {
                    "ids": large_person,
                    "paired_at_selected_step": paired_report(
                        args.output, "validation", f"patch128_{step}", f"patch160_{step}", large_person
                    ) if large_person else {},
                },
            }
            (args.output / "validation-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        dist.broadcast(selection, src=0)
        step = int(selection.item())
        evaluate(args, model, rank, world, "test", [
            ("baseline", "patch128", step), ("patch160", "patch160", step)
        ])
        dist.barrier()
        if rank == 0:
            expected = json.loads(args.split_manifest.read_text())["test"]
            collect(args, "test", ["baseline", "patch160"], expected, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
