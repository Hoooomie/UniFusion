"""Measure model-only CUDA latency for the UniFusion experiment checkpoints."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median, quantiles
from unittest.mock import patch

import torch

from compare import dataset, load_evaluation_model, gates


@torch.inference_mode()
def profile(model, pairs, warmup, repeats, amp):
    timings = defaultdict(list)
    events = []

    def timed(label, call):
        def measure(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = call(*args, **kwargs)
            end.record()
            events.append((label, start, end))
            return result
        return measure

    def fusion_only(a, b):
        return gates.predict(model, a, b)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for index in range(warmup):
            pair = pairs[index % len(pairs)]
            model(*pair)
            fusion_only(*pair)
        torch.cuda.synchronize()

        with ExitStack() as stack:
            for module, method, label in (
                (model, "encode", "Encoder + Adapter"),
                (model.extractor, "get_intermediate_layers", "DINOv3"),
                (model.representation_modules()[2], "forward", "Reconstruction A"),
                (model.representation_modules()[3], "forward", "Reconstruction B"),
                (model, "fuse", "Fusion"),
            ):
                if module is None:
                    continue
                stack.enter_context(patch.object(module, method, timed(label, getattr(module, method))))
            forward = timed("Full forward", model)
            for _ in range(repeats):
                for pair in pairs:
                    forward(*pair)
                    torch.cuda.synchronize()
                    sample = defaultdict(float)
                    for label, start, end in events:
                        sample[label] += start.elapsed_time(end)
                    events.clear()
                    sample["Adapter + input preparation"] = sample["Encoder + Adapter"] - sample["DINOv3"]
                    sample["Reconstruction A+B"] = sample["Reconstruction A"] + sample["Reconstruction B"]
                    for label, elapsed in sample.items():
                        timings[label].append(elapsed)
        forward = timed("Fusion-only forward", fusion_only)
        for _ in range(repeats):
            for pair in pairs:
                forward(*pair)
                torch.cuda.synchronize()
                label, start, end = events.pop()
                timings[label].append(start.elapsed_time(end))
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=("original", "joint"), default="original")
    parser.add_argument("--experiment", choices=gates.NAMES)
    parser.add_argument("--task", choices=("vif", "pet-mri"), default="vif")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--rec-depth", type=int, default=4)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--amp", action="store_true", help="Use BF16 autocast.")
    args = parser.parse_args()
    if min(args.samples, args.repeats, args.rec_depth) < 1 or args.warmup < 0:
        parser.error("Samples, repeats and reconstruction depth must be positive, and warmup nonnegative.")
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    args.seed = 0
    model = load_evaluation_model(args, rank=0).eval().cuda()
    test_set = dataset("test", split_manifest=args.split_manifest, task=args.task)
    pairs = []
    for index in range(min(args.samples, len(test_set))):
        item = test_set[index]
        pairs.append(tuple(item[key][None].cuda() for key in ("A", "B")))
    if not pairs:
        parser.error("The test set is empty.")
    timings = profile(model, pairs, args.warmup, args.repeats, args.amp)
    sizes = sorted({tuple(a.shape[-2:]) for a, _ in pairs})
    print(f"{torch.cuda.get_device_name()} | {'BF16 autocast' if args.amp else 'FP32'} | batch=1")
    print(f"{args.checkpoint.name} | {len(pairs)} pairs x {args.repeats} | HxW={sizes}")
    print(f"{'Stage':30} {'Median (ms)':>12} {'P95 (ms)':>12}")
    for label, samples in timings.items():
        p95 = quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else samples[0]
        print(f"{label:30} {median(samples):12.3f} {p95:12.3f}")


if __name__ == "__main__":
    main()
