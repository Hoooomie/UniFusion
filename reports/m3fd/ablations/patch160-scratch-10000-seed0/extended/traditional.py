"""Score both crops on gray-scale fusion and no-reference quality metrics."""

import csv
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from audit_archive_metrics import gray
from Metric_torch import CC_function, EN_function, Nabf_function, SCD_function, SD_function, SF_function, SSIM_function
from patch_inputs import candidates, ids, output, sources

base = output.parents[1] / "original-inner-lr-10000-seed0/inner-8e-4/fused"
groups = {"patch128": {key: base / f"{key}.png" for key in ids}, **candidates}


def classical(key):
    ir, vi = [gray(sources[name][key]) for name in ("ir", "vi")]
    for name, files in groups.items():
        fused = gray(files[key])
        if ir.shape != vi.shape or ir.shape != fused.shape:
            raise ValueError(f"Image size mismatch for {key}.")
        arrays = [a.astype(np.float32) for a in (ir, vi, fused)]
        tensors = [torch.from_numpy(a) for a in arrays]
        yield dict(id=key, crop=name, SSIM=SSIM_function(*arrays),
                   SCD=float(SCD_function(*tensors)), CC=float(CC_function(*tensors)),
                   EN=float(EN_function(tensors[-1])), SD=float(SD_function(tensors[-1])),
                   SF=float(SF_function(tensors[-1])),
                   Nabf=float(Nabf_function(*(a.astype(np.float64) for a in arrays))))


def score(key):
    return list(classical(key))


def no_reference():
    import piq
    import pyiqa

    device = torch.device("cuda")
    niqe = pyiqa.create_metric("niqe", device=device)
    for index, key in enumerate(ids, 1):
        batch = np.stack([gray(files[key]) for files in groups.values()])
        img = torch.from_numpy(batch).to(device=device, dtype=torch.float32)[:, None] / 255
        scores = [niqe(img).flatten().tolist(), piq.brisque(img, data_range=1, reduction="none").flatten().tolist()]
        yield [dict(id=key, crop=name, NIQE=n, BRISQUE=b) for name, n, b in zip(groups, *scores, strict=True)]
        if index % 50 == 0:
            print(f"IQA {index}/{len(ids)}", flush=True)


def write(name, batches):
    path = output / f"{name}.csv"
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as handle:
        writer = None
        for batch in batches:
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=batch[0])
                writer.writeheader()
            for row in batch:
                if not all(np.isfinite(value) for key, value in row.items() if key not in {"id", "crop"}):
                    raise ValueError(f"Nonfinite score {row}")
                writer.writerow(row)
    temporary.replace(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        if os.environ.get("UF_PATCH_IQA") == "1":
            write("noref", no_reference())
        else:
            with ProcessPoolExecutor(max_workers=10) as pool:
                write("classical", pool.map(score, ids))
