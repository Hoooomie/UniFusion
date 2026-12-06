"""Measure patch Gram changes in the frozen 4:1 Cross-Attention model."""

import argparse
import csv
import hashlib
import json
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean, stdev
from unittest.mock import patch

import torch
import torch.nn.functional as F

from compare import check_disk, dataset, load_evaluation_model


def patch_relations(rows, cols, device):
    y, x = torch.meshgrid(
        torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij"
    )
    i, j = torch.triu_indices(rows * cols, rows * cols, offset=1, device=device)
    total = i.numel()
    if total > 65_536:
        generator = torch.Generator(device=device).manual_seed(0)
        sample = torch.randperm(total, generator=generator, device=device)[:65_536]
        i, j = i[sample], j[sample]
    overall = i.numel()
    # Add every near pair for a lower-variance estimate of local relationships.
    # These extra pairs are used only for the near-distance statistic.
    if total > overall:
        flat = torch.arange(rows * cols, device=device).reshape(rows, cols)
        lhs, rhs = [], []
        for dy, dx in ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0)):
            start = max(0, -dx)
            stop = cols - max(0, dx)
            lhs.append(flat[:rows - dy, start:stop].flatten())
            rhs.append(flat[dy:, start + dx:stop + dx].flatten())
        i, j = torch.cat((i, *lhs)), torch.cat((j, *rhs))
    distance = (y.flatten()[i] - y.flatten()[j]).abs() + (x.flatten()[i] - x.flatten()[j]).abs()
    near = slice(overall, None) if total > overall else distance <= 2
    return i, j, overall, near, distance >= 6


@torch.inference_mode()
def analyze(model, test_set, args, writer):
    device = next(model.parameters()).device
    patch_size = model.extractor.patch_size
    layer_count = len(model.extractor.blocks)
    intermediate = model.extractor.get_intermediate_layers
    last_visible = {}
    grids = {}
    count = min(len(test_set), args.samples) if args.samples else len(test_set)
    processed = []
    indices = list(range(len(test_set)))
    random.Random(0).shuffle(indices)

    for index, sample in enumerate(indices[:count]):
        pair = test_set[sample]
        a, b = (pair[key][None].to(device) for key in ("A", "B"))
        pair_id = Path(pair["A_path"]).stem
        height, width = a.shape[-2:]
        if a.shape != b.shape or min(height, width) < patch_size * 6:
            raise ValueError(f"Unexpected paired image dimensions for {pair_id}")
        rows, cols = height // patch_size, width // patch_size
        grid = (rows, cols)
        if grid not in grids:
            grids[grid] = patch_relations(rows, cols, device)
        i, j, overall, near, far = grids[grid]

        def gram(features):
            if features.ndim == 3:
                padded_cols = (width + patch_size - 1) // patch_size
                features = features.reshape(features.shape[0], -1, padded_cols, features.shape[-1])
                tokens = features[:, :rows, :cols].flatten(1, 2)
            else:
                cropped = features[..., :rows * patch_size, :cols * patch_size]
                tokens = F.avg_pool2d(cropped.float(), patch_size).flatten(2).transpose(1, 2)
            with torch.autocast(device.type, enabled=False):
                tokens = F.normalize(tokens.float(), dim=-1)
                return (tokens @ tokens.transpose(-1, -2))[:, i, j]

        source = []
        features = {}

        def all_layers(image, *, n, **kwargs):
            layers = intermediate(image, n=layer_count, **kwargs)
            source.append(torch.stack([gram(layer)[0] for layer in layers]))
            return tuple(layers[index] for index in n)

        def capture(name):
            def hook(module, inputs, output):
                features[name] = gram(output)[0]
            return hook

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
            with ExitStack() as stack:
                stack.enter_context(patch.object(model.extractor, "get_intermediate_layers", all_layers))
                stages = {"adapter_a": model.dino_proessor_A, "adapter_b": model.dino_proessor_B}
                for step in range(4):
                    stages[f"fusion_{step + 1}_a"] = getattr(model, f"crossformer_A{step}")
                    stages[f"fusion_{step + 1}_b"] = getattr(model, f"crossformer_B{step}")
                stages["merge"] = model.conv_last1
                for name, module in stages.items():
                    handle = module.register_forward_hook(capture(name))
                    stack.callback(handle.remove)
                fused, rec_a, rec_b = model(a, b)

            # Match the raw source preprocessing. Clip image outputs to the inference image range.
            images = torch.cat((0.8 * a, 0.8 * b, rec_a.clamp(0, 1), rec_b.clamp(0, 1), fused.clamp(0, 1)))
            layers = intermediate(
                (model.check_image_size(images) - model.mean) * model.img_range, n=layer_count
            )
            darker_a, darker_b, recon_a, recon_b, fused_img = torch.stack(
                [gram(layer) for layer in layers]
            ).unbind(dim=1)

        ir, visible = source
        adapter_a = features["adapter_a"]
        adapter_b = features["adapter_b"]
        comparisons = []

        def compare_layers(name, left, right):
            for layer, (lhs, rhs) in enumerate(zip(left, right), 1):
                comparisons.append((name, f"dino_{layer:02}", lhs, rhs))

        compare_layers("source_ir_vs_visible", ir, visible)
        compare_layers("brightness_ir", ir, darker_a)
        compare_layers("brightness_visible", visible, darker_b)
        compare_layers("recon_ir_vs_source", ir, recon_a)
        compare_layers("recon_visible_vs_source", visible, recon_b)
        compare_layers("fused_vs_ir", ir, fused_img)
        compare_layers("fused_vs_visible", visible, fused_img)
        compare_layers("adapter_ir_vs_source", ir, adapter_a.expand_as(ir))
        compare_layers("adapter_visible_vs_source", visible, adapter_b.expand_as(visible))

        for step in ("adapter", *(f"fusion_{i}" for i in range(1, 5))):
            lhs, rhs = features[f"{step}_a"], features[f"{step}_b"]
            comparisons.extend([
                ("cross_stream", step, lhs, rhs),
                ("stream_ir_vs_adapter", step, lhs, adapter_a),
                ("stream_visible_vs_adapter", step, rhs, adapter_b),
            ])
        comparisons.extend([
            ("stream_ir_vs_adapter", "merge", features["merge"], adapter_a),
            ("stream_visible_vs_adapter", "merge", features["merge"], adapter_b),
        ])

        prior_id, prior_visible = last_visible.get(grid, ("", None))
        if prior_visible is not None:
            compare_layers("unpaired_ir_vs_visible", ir, prior_visible["dino"])
            compare_layers("paired_control_ir_vs_visible", ir, visible)
            for step in ("adapter", *(f"fusion_{i}" for i in range(1, 5))):
                comparisons.append(("unpaired_cross_stream", step, features[f"{step}_a"], prior_visible[step]))
                comparisons.append(("paired_control_cross_stream", step, features[f"{step}_a"], features[f"{step}_b"]))
        last_visible[grid] = (pair_id, {
            "dino": visible,
            **{step: features[f"{step}_b"] for step in ("adapter", *(f"fusion_{i}" for i in range(1, 5)))},
        })

        lhs, rhs = (torch.stack(items) for items in zip(*(row[2:] for row in comparisons)))
        error = (lhs - rhs).square()
        lhs, rhs = lhs[:, :overall], rhs[:, :overall]
        centered_lhs = lhs - lhs.mean(-1, keepdim=True)
        centered_rhs = rhs - rhs.mean(-1, keepdim=True)
        correlation = F.cosine_similarity(centered_lhs, centered_rhs)
        values = torch.stack((
            error[:, :overall].mean(-1).sqrt(),
            error[:, near].mean(-1).sqrt(),
            error[:, far].mean(-1).sqrt(),
            correlation,
            lhs.std(-1, correction=0),
            rhs.std(-1, correction=0),
        ), dim=-1).tolist()
        for (comparison, stage, _, _), metrics in zip(comparisons, values):
            writer.writerow((pair_id, height, width, rows * cols, comparison, stage,
                             prior_id if comparison.startswith("unpaired") else "", *metrics))
        processed.append(pair_id)
        if index == 0 or (index + 1) % 25 == 0:
            print(f"Analyzed {index + 1}/{count} pairs", flush=True)
    return processed


METRICS = ("rmse", "near_rmse", "far_rmse", "pearson", "lhs_gram_sd", "rhs_gram_sd")


def summarize(raw, output):
    groups = {}
    with raw.open(newline="") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault((row["comparison"], row["stage"]), []).append(row)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("comparison", "stage", "pairs", *(f"{m}_{s}" for m in METRICS for s in ("mean", "sd"))))
        for (comparison, stage), rows in sorted(groups.items()):
            metrics = [[float(row[key]) for row in rows] for key in METRICS]
            writer.writerow((comparison, stage, len(rows), *(
                stat for values in metrics for stat in (fmean(values), stdev(values) if len(values) > 1 else 0)
            )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, help="Limit to N test pairs in fixed shuffled order.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-gpu-gib", type=float, help="Cap memory allocated by the PyTorch CUDA allocator.")
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive.")
    args.variant, args.rec_depth, args.seed = "original", 4, 0
    check_disk()
    args.output.mkdir(parents=True, exist_ok=True)
    test_set = dataset("test", split_manifest=args.split_manifest)
    if args.max_gpu_gib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.max_gpu_gib * 1024**3 / total
        if not 0 < fraction <= 1:
            parser.error("--max-gpu-gib must be positive and fit on the GPU.")
        torch.cuda.set_per_process_memory_fraction(fraction)
    model = load_evaluation_model(args, rank=0).eval().cuda()
    raw = args.output / "per_pair.csv"
    temporary = raw.with_suffix(".partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("id", "height", "width", "patches", "comparison", "stage", "unpaired_id", *METRICS))
        ids = analyze(model, test_set, args, writer)
    temporary.replace(raw)
    summarize(raw, args.output / "summary.csv")
    (args.output / "protocol.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "split_manifest": str(args.split_manifest),
        "split_sha256": hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        "ids": ids,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "amp_bf16": args.amp,
        "max_uniform_patch_pairs": 65_536,
        "relation_seed": 0,
        "test_order_seed": 0,
        "near_manhattan_max": 2,
        "far_manhattan_min": 6,
    }, indent=2) + "\n")
    print(f"Saved {len(ids)} analyzed pairs to {args.output}")


if __name__ == "__main__":
    main()
