"""Round-two evaluation worker, using the original G-only inference and downstream probes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import compare
import cv2
import numpy as np
import torch
from conflict_map import _luminance, edge_weight
from gate_detection import detect
from gate_eval import picture, profile
from gate_stats import aggregate
from gate_windows import DATA, IDS, evaluate_images, excluded, write_csv
from PIL import Image
from polarity import Prediction, correct, difference, edges, endpoints, midpoint, smooth
from polarity_plan import FIXED, MATRIX, TRAIN
from run_external_grid import RUN as EXTERNAL
from run_external_grid import atomic_json, digest, validate
from run_gate import OUT, SPLIT
from run_msrs_grid import RUN as MSRS
from run_msrs_grid import probe


class Inference(torch.nn.Module):
    def __init__(self, model, variant, control):
        super().__init__()
        self.model, self.variant, self.control = model, variant, control

    def predict(self, a, b):
        if self.variant in TRAIN:
            p = self.model.predict(a, b, control=self.control, return_parts=True)
        else:
            base = self.model.predict(a, b)
            method = self.variant if self.variant in FIXED else "Base"
            p = correct(a, b, base, None, None, method=method)
        self.parts = p
        return p.fused


def diagnostics(a, b, parts: Prediction, background, reference):
    """Raw numerators and denominators for image-clustered edge statistics."""
    final = parts.fused.clamp(0, 1).mul(255).round().div(255)
    base = parts.base.clamp(0, 1).mul(255).round().div(255)
    y = smooth(a, b, base, final) * 255
    high = (torch.cat([_luminance(x) for x in (a, b, base, final)], 1) * 255 - y).abs()
    flat = background & (high[:, :2].amax(1, keepdim=True) < 5)
    stats = {
        "pixels": flat.numel(),
        "flat_pixels": flat.sum(),
        "false_texture": ((high[:, 3:] >= 10) & flat).sum(),
        "saturated": ((final == 0) | (final == 1)).any(dim=1).sum(),
        "residual_mae": parts.residual.abs().mean() * 255,
        "residual_max": parts.residual.abs().max() * 255,
        "outside_gamut": ((parts.fused < 0) | (parts.fused > 1)).any(dim=1).sum(),
    }
    logits = parts.logits if reference == "Auto" else None
    selection = reference in ("VIS", "IR", "Auto")
    if reference == "Auto" and logits is None:
        raise ValueError("Missing automatic direction logits")
    directions = torch.zeros_like(a[:, :1])
    support = torch.zeros_like(directions)
    for axis, r in edges(y):
        di, dv, before, df = difference(y, axis, r).chunk(4, 1)
        floor = torch.minimum(di.abs(), dv.abs())
        opp = edge_weight(di, dv) > 0
        same = (di * dv > 0) & (floor > 5)
        for key, mask in (("opp", opp), ("same", same)):
            for metric, count in (
                ("edges", mask),
                ("retained", mask & (df.abs() >= floor)),
                ("flipped", mask & (before * df < 0)),
                ("near_zero", mask & (df.abs() < 1)),
                ("follow_ir", mask & (di * df > 0)),
                ("follow_vis", mask & (dv * df > 0)),
            ):
                k = key + "_" + metric
                stats[k] = stats.get(k, 0) + count.sum()
        if selection:
            z = midpoint(logits, axis, r) if logits is not None else None
            ir = z > 0 if z is not None else torch.full_like(opp, reference == "IR")
            p = z.sigmoid() if z is not None else ir.float()
            entropy = -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)) / np.log(2.0)
            sign = torch.where(ir, di, dv)
            for key, count in (("ir", ir), ("vis", ~ir), ("agree", sign * df > 0), ("entropy", entropy)):
                stats[key] = stats.get(key, 0) + (opp * count).sum()
            for grid, value in ((directions, opp & ir), (support, opp)):
                near, far = endpoints(grid, axis, r)
                near.add_(value)
                far.add_(value)
    if selection:
        hard = directions * 2 > support
        for axis in (-2, -1):
            x, z = endpoints(hard, axis, 1)
            i, j = endpoints(support, axis, 1)
            valid = (i > 0) & (j > 0)
            stats["adjacent"] = stats.get("adjacent", 0) + valid.sum()
            stats["continuous"] = stats.get("continuous", 0) + (valid & (x == z)).sum()
    else:
        hard = None
    values = torch.stack([torch.as_tensor(v, device=a.device, dtype=torch.float64) for v in stats.values()])
    if not values.isfinite().all():
        raise FloatingPointError("Nonfinite contrast diagnostics")
    # Grey = no conflict, blue = VIS, orange = IR. Majority of incident edges, ties to VIS.
    return dict(zip(stats, values.tolist())), (hard, support)


class Recorder:
    def __init__(self, model, folder, save_parts, boxes=None):
        self.model, self.folder, self.boxes = model, folder, boxes
        self.save_parts = save_parts
        self.rows = []
        for sub in ("base", "residual", "direction"):
            (folder / sub).mkdir(exist_ok=True)

    def __call__(self, key, a, b, image):
        parts = self.model.parts
        if self.save_parts:
            Image.fromarray(picture(parts.base)).save(self.folder / "base" / (key + ".png"))
            np.savez_compressed(
                self.folder / "residual" / (key + ".npz"), residual=parts.residual[0, 0].cpu().numpy()
            )
        if self.boxes is None:
            return
        mask = ~excluded(a.shape[-2:], self.boxes[key])
        cell = MATRIX.get(self.model.variant)
        reference = {"off": None, "fixed_vis": "VIS", "fixed_ir": "IR"}.get(
            self.model.control, cell.reference if cell else None
        )
        row, (hard, support) = diagnostics(a, b, parts, torch.from_numpy(mask).to(a.device), reference)
        self.rows.append(dict(id=key, **row))
        if hard is not None:
            label = torch.where(support > 0, 1 + hard.byte(), 0)
            im = Image.fromarray(label[0, 0].cpu().numpy())
            im.putpalette([36, 41, 52, 60, 175, 237, 252, 143, 50])
            im.save(self.folder / "direction" / (key + ".png"))


def run(root, name):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    task = json.loads((root / "plan.json").read_text())[name]
    folder = root / name
    variant = task["variant"]
    path = Path(task["checkpoint"])
    if digest(path) != task["sha256"]:
        raise ValueError("G checkpoint changed")
    args = SimpleNamespace(
        variant="original",
        seed=task["seed"],
        rec_depth=4,
        checkpoint=path,
        experiment="A11" if variant in FIXED else variant,
        amp=True,
        task="vif",
        cuda_memory_fraction=None,
    )
    model = compare.load_evaluation_model(args, 0)
    if variant in TRAIN:
        state = torch.load(path.with_name("final.pt"), map_location="cpu", weights_only=True)
        if (
            state["step"] != 2000
            or not state["stats"]["frozen_verified"]
            or state["protocol"]["experiment"] != variant
            or state["protocol"]["seed"] != args.seed
            or compare.gates.digest(model.state_dict().items())
            != compare.gates.digest(state["model"].items())
        ):
            raise ValueError("Standalone G differs from the verified training result")
        del state
    model = Inference(model, variant, task["control"]).cuda().eval()
    info = dict(task)
    if task["control"] == "normal":
        info.update(profile(model))
    sources = json.loads((OUT / "sources.json").read_text())
    for dataset in task["sets"]:
        output = folder / dataset
        output.mkdir(exist_ok=True)
        if (output / "verified.json").is_file():
            continue
        src = {"M3FD": None, "external": EXTERNAL, "MSRS": MSRS}[dataset]
        args.test_data = src / "inputs" if src else None
        args.split_manifest = None if src else SPLIT
        args.output = output
        save = task["control"] == "normal" and (
            variant in FIXED or (variant in TRAIN and TRAIN[variant].mechanism != "Base")
        )
        recorder = Recorder(model, output, save, sources["boxes"] if not src else None)
        compare.evaluate(args, torch.device("cuda:0"), 0, 1, model=model, observe=recorder)
        if not src:
            rows = {}
            for k in IDS:
                with Image.open(DATA / "test/ir" / (k + ".png")) as image:
                    rows[k] = {"width": image.width, "height": image.height}
            write_csv(output / "diagnostics.csv", recorder.rows)
            if [r["id"] for r in recorder.rows] != IDS:
                raise ValueError("Missing M3FD diagnostics")
            evaluate_images(output)
            detect(output)
            aggregate(dataset, folder)
        else:
            rows = json.loads((src / "protocol.json").read_text())["inputs"]
            if src == MSRS:
                probe([dataset], list(rows), root=folder)
        validate(output, rows)
        if save:
            for key in rows:
                for sub, suffix in (("base", ".png"), ("residual", ".npz")):
                    if not (output / sub / (key + suffix)).is_file():
                        raise ValueError(f"Missing {sub} for {key}")
        atomic_json(output / "verified.json", {"images": len(rows), "sha256": task["sha256"]})
    atomic_json(folder / "complete.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    run(args.root, args.name)
