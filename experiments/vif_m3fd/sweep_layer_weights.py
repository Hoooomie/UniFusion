"""Test fixed DINOv3 layer-9/12 ratios on the frozen M3FD 4:1 model."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from analyze_gram import patch_relations
from compare import check_disk, dataset, load_evaluation_model, mutual_information
from Metric_torch import Qabf_function, Qy_function, VIF_function
from utils import utils_image


RATIOS = {
    "baseline": (1.0, 1.0),
    "ir_l9_down": (0.5, 1.0),
    "ir_l9_up": (1.5, 1.0),
    "visible_l9_down": (1.0, 0.5),
    "visible_l9_up": (1.0, 1.5),
}


def msrs_pairs(root, names):
    for name in names:
        files = [root / folder / name for folder in ("ir", "vi")]
        pair = {
            key: utils_image.single2tensor3(utils_image.uint2single(utils_image.imread_uint(str(path), 3)))
            for key, path in zip(("A", "B"), files)
        }
        with Image.open(root / "Segmentation_labels" / name) as mask:
            label = np.asarray(mask)
        if label.ndim != 2 or label.max() > 8:
            raise ValueError(f"Expected MSRS label IDs 0–8 for {name}.")
        yield dict(pair, A_path=str(files[0]), B_path=str(files[1])), label


def gray_inputs(pair):
    grays = []
    for key in ("A_path", "B_path"):
        with Image.open(pair[key]) as file:
            grays.append(np.asarray(file.convert("L")))
    return grays


def gradient(image):
    image = image.astype(np.float32) / 255
    return cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=0.25),
                         cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=0.25))


def image_scores(fused, ir, visible, ir_tensor, vi_tensor, vi_edges, strong_edges, regions):
    pixels = fused[0].float().clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    out = np.asarray(Image.fromarray(pixels).convert("L"))
    out_tensor = torch.tensor(out, device=fused.device, dtype=torch.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores = {
            "MI": mutual_information(ir, out) + mutual_information(visible, out),
            "VIF": float(VIF_function(ir_tensor, vi_tensor, out_tensor)),
            "Qabf": float(Qabf_function(ir.astype(np.float64), visible.astype(np.float64), out.astype(np.float64))),
            "Qy": float(Qy_function(ir_tensor, vi_tensor, out_tensor)),
            "visible_edge_mae": float(np.abs(gradient(out)[strong_edges] - vi_edges[strong_edges]).mean()),
            "person_contrast_error": "",
        }
    if regions is not None:
        person, ring = regions
        contrast = lambda image: (image[person].mean() - image[ring].mean()) / 255
        scores["person_contrast_error"] = abs(contrast(out) - contrast(ir))
    if any(not np.isfinite(value) for value in scores.values() if value != ""):
        raise FloatingPointError(f"Non-finite scores: {scores}")
    return scores


@torch.inference_mode()
def evaluate(model, paired, variants, args, output):
    intermediate = model.extractor.get_intermediate_layers
    patch_size = model.extractor.patch_size
    relation_cache = {}
    writer = None
    count = 0

    for pair, label in paired:
        a, b = (pair[key][None].cuda() for key in ("A", "B"))
        pair_id = Path(pair["A_path"]).stem
        height, width = a.shape[-2:]
        if a.shape != b.shape:
            raise ValueError(f"Unaligned input sizes for {pair_id}.")
        rows, cols = height // patch_size, width // patch_size
        padded_cols = (width + patch_size - 1) // patch_size
        size = (rows, cols)
        if size not in relation_cache:
            relation_cache[size] = patch_relations(rows, cols, a.device)
        i, j, overall, near, far = relation_cache[size]
        raw_layers = []

        def gram(features):
            if features.ndim == 3:
                tokens = features.reshape(1, -1, padded_cols, features.shape[-1])[:, :rows, :cols].flatten(1, 2)
            else:
                crop = features[..., :rows * patch_size, :cols * patch_size]
                tokens = F.avg_pool2d(crop.float(), patch_size).flatten(2).transpose(1, 2)
            tokens = F.normalize(tokens.float(), dim=-1)
            return (tokens @ tokens.transpose(-1, -2))[0, i, j]

        ir, visible = gray_inputs(pair)
        if ir.shape != (height, width) or visible.shape != ir.shape:
            raise ValueError(f"Unaligned source sizes for {pair_id}.")
        ir_tensor, vi_tensor = (torch.tensor(pixels, device=a.device, dtype=torch.float32) for pixels in (ir, visible))
        vi_edges = gradient(visible)
        strong_edges = vi_edges >= np.quantile(vi_edges, 0.90)
        regions = None
        if label is not None:
            if label.shape != ir.shape:
                raise ValueError(f"Unaligned segmentation size for {pair_id}.")
            person = label == 2
            ring = (cv2.dilate(person.astype(np.uint8), np.ones((31, 31), np.uint8)) != 0) & (label == 0)
            if person.sum() >= 32 and ring.sum() >= 32:
                regions = person, ring

        for variant in variants:
            weights = iter(RATIOS[variant])
            call = 0

            def weighted_layers(image, *, n, **kwargs):
                nonlocal call
                if tuple(n) != (2, 5, 8, 11):
                    raise ValueError(f"Unexpected DINOv3 layers {n}.")
                if call == len(raw_layers):
                    raw_layers.append(intermediate(image, n=n, **kwargs))
                f3, f6, f9, f12 = raw_layers[call]
                call += 1
                weight9 = next(weights)
                if weight9 == 1:
                    return f3, f6, f9, f12
                return f3, f6, weight9 * f9, (2 - weight9) * f12

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if count == 0 and variant == "baseline":
                    original = model.fuse(*model.encode(a, b))[..., :height, :width]
                with patch.object(model.extractor, "get_intermediate_layers", weighted_layers):
                    encoded = model.encode(a, b)
                fused = model.fuse(*encoded)[..., :height, :width]
            if count == 0 and variant == "baseline":
                torch.testing.assert_close(fused, original, rtol=0, atol=0)
            scores = image_scores(fused, ir, visible, ir_tensor, vi_tensor, vi_edges, strong_edges, regions)

            adapter_grams = [gram(feature) for feature in encoded]
            if variant == "baseline":
                baseline_grams = adapter_grams
                source_grams = [[gram(features[index]) for index in (2, 3)] for features in raw_layers]
            for branch, current, baseline, (layer9, layer12) in zip(
                ("ir", "visible"), adapter_grams, baseline_grams, source_grams
            ):
                for ref, reference in (("base", baseline), ("l9", layer9), ("l12", layer12)):
                    error = (current - reference).square()
                    for scope, indices in (("all", slice(0, overall)), ("near", near), ("far", far)):
                        scores[f"gram_{branch}_{ref}_{scope}"] = float(error[indices].mean().sqrt())

            record = {"id": pair_id, "variant": variant, "height": height, "width": width, **scores}
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=record.keys())
                writer.writeheader()
            writer.writerow(record)
        count += 1
        if count == 1 or count % 10 == 0:
            output.flush()
            print(f"{args.split} shard {args.shard}/{args.shards}: {count} pairs", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--validation-ids", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards.")
    args.variant, args.rec_depth, args.seed = "original", 4, 0
    check_disk()
    if args.split == "validation":
        if not args.validation_root or not args.validation_ids:
            parser.error("Validation requires --validation-root and --validation-ids.")
        names = json.loads(args.validation_ids.read_text())
        variants = list(RATIOS)
        paired = msrs_pairs(args.validation_root, names[args.shard::args.shards])
    else:
        if not args.selection:
            parser.error("Test requires --selection from the completed validation run.")
        variants = ["baseline", json.loads(args.selection.read_text())["selected"]]
        if variants[-1] not in RATIOS or variants[-1] == "baseline":
            parser.error("Invalid alternate ratio selected.")
        test_set = dataset("test", split_manifest=args.split_manifest)
        paired = ((test_set[i], None) for i in range(args.shard, len(test_set), args.shards))

    cv2.setNumThreads(1)
    model = load_evaluation_model(args, rank=0).eval().requires_grad_(False).cuda()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".partial")
    with temp.open("w", newline="") as handle:
        count = evaluate(model, paired, variants, args, handle)
    if not count:
        raise ValueError("The evaluation shard is empty.")
    temp.replace(args.output)
    print(f"Saved {count} pairs to {args.output}", flush=True)


if __name__ == "__main__":
    main()
