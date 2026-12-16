"""Evaluate official ReFusion or TDFusion checkpoints on the fixed M3FD split."""

import argparse
import csv
import json
from pathlib import Path
import sys

from project import paths as assets

import cv2
import numpy as np
from PIL import Image
import torch

from audit_archive_metrics import mi
from paired_inputs import paired_test_paths

ROOT = assets.ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0, help="First test index, zero-based.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-gpu-gib", type=float, default=1.65)
    parser.add_argument("--test-data", type=Path, help="Directory containing paired ir/ and vi/ images.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    method = repo.name
    if method not in ("ReFusion", "TDFusion"):
        parser.error("Expected ReFusion or TDFusion checkout.")
    sys.path.insert(0, str(repo))
    if method == "ReFusion":
        from ReFusion import ReFusion
        checkpoint = "ReFusion_IVIF.pth"
    else:
        from nets.ReFusion import ReFusion
        checkpoint = "TDFusion_M3FD.pth"
    sys.path.insert(0, str(ROOT / "Metric"))
    from Metric_torch import Qabf_function, Qy_function, VIF_function
    from utils import fuse_CrCb, is_grayscale

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_gib * 1024**3 / total, device)
    net = ReFusion().eval().to(device)
    net.load_state_dict(torch.load(repo / "models" / checkpoint, weights_only=True, map_location="cpu"))
    stop = None if args.limit is None else args.start + args.limit
    if args.test_data is None:
        folder = assets.M3FD / "test"
        ids = json.loads((ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json").read_text())["test"]
        paths = {key: [folder / branch / f"{key}.png" for branch in ("ir", "vi")] for key in ids}
    else:
        paths = paired_test_paths(args.test_data)
        ids = sorted(paths)
    ids = ids[args.start:stop]
    output_name = method if args.test_data is None else f"{method}-{args.test_data.resolve().name}"
    if device.type == "cuda":
        output_name += "-cuda"
    if args.start:
        output_name += f"-from-{args.start}"
    elif args.limit:
        output_name += "-smoke"
    output = args.output or repo.parent.parent / output_name
    output.mkdir(parents=True, exist_ok=True)
    destinations = output / "fused"
    destinations.mkdir(exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(("id", "MI", "VIF", "Qabf", "Qy"))
        for count, key in enumerate(ids, 1):
            inputs = paths[key]
            rgb = [cv2.cvtColor(cv2.imread(str(p)).astype(np.float32), cv2.COLOR_BGR2RGB) for p in inputs]
            ycc = [cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb) for x in rgb]
            # The official inference scripts supply Y in 0–1 and rescale each output.
            pair = torch.from_numpy(np.stack([m[:, :, 0] / 255 for m in ycc])[None])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                data = net(pair.to(device)).squeeze().float().cpu().numpy()
            data = (data - data.min()) / (data.max() - data.min()) * 255
            chroma = [m[:, :, 1:] for m, x in zip(ycc, rgb) if not is_grayscale(x)]
            if chroma:
                color = chroma[0] if len(chroma) == 1 else fuse_CrCb(*chroma)
                data = cv2.cvtColor(np.dstack((data, color)), cv2.COLOR_YCrCb2RGB)
            picture = Image.fromarray(np.clip(data, 0, 255).round().astype(np.uint8))
            picture.save(destinations / f"{key}.png")
            a, b = (np.array(Image.open(p).convert("L")) for p in inputs)
            fused = np.asarray(picture.convert("L"))
            metrics = [torch.tensor(z, dtype=torch.float32, device=device) for z in (a, b, fused)]
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = (mi(a, fused) + mi(b, fused), float(VIF_function(*metrics)),
                          float(Qabf_function(*(z.astype(np.float64) for z in (a,b,fused)))),
                          float(Qy_function(*metrics)))
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite metrics for {key}: {scores}")
            writer.writerow((key, *scores))
            if count == 1 or count % 25 == 0:
                handle.flush()
                print(f"{method}: {count}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
