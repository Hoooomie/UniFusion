"""Independent G loading, gate perturbations, model-only latency and detector predictions."""

import argparse
import hashlib
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from compare import gates, load_evaluation_model, load_external_pair
from gate_detection import detect
from gate_routes import VALUE_RUNS, interventions, route_signature
from gate_windows import DATA, IDS, OUT, evaluate_images, per_image, read_csv, write_csv
from PIL import Image
from run_gate import checkpoint, steps


def pair(scene):
    values = load_external_pair([DATA / "test" / band / f"{scene}.png" for band in ("ir", "vi")])
    return tuple(values[key].unsqueeze(0).cuda() for key in ("A", "B"))


@torch.inference_mode()
def profile(model):
    inputs = [pair(i) for i in IDS[:10]]
    times = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(20):
            gates.predict(model, *inputs[k % len(inputs)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for k in range(100):
            start = perf_counter()
            gates.predict(model, *inputs[k % len(inputs)])
            torch.cuda.synchronize()
            times.append(1000 * (perf_counter() - start))
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "device": torch.cuda.get_device_name(),
        "shape": list(inputs[0][0].shape),
        "precision": "bf16",
        "warmup": 20,
        "samples": 100,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def picture(x):
    y = x[0].float().clamp(0, 1).mul(255).round().to(torch.uint8)
    return y.permute(1, 2, 0).cpu().numpy()


@torch.inference_mode()
def gate_stats(model, folder, controls):
    (folder / "maps").mkdir(exist_ok=True)
    for ctrl in controls:
        (folder / ctrl / "fused").mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in IDS:
        a, b = pair(scene)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fused, gate = model.predict(a, b, return_gate=True)
            g = gate[0, 0].cpu().numpy()
            if not np.isfinite(g).all():
                raise FloatingPointError(scene)
            with Image.open(folder / "fused" / f"{scene}.png") as ref:
                original = np.asarray(ref).astype(np.float32)
            if not np.array_equal(picture(fused), original):
                raise RuntimeError(f"Independent G evaluation mismatch in {scene}")
            Image.fromarray(np.rint(g * 65535).astype(np.uint16)).save(folder / "maps" / f"{scene}.png")
            q = np.percentile(g, [5, 50, 95])
            r = {
                "id": scene,
                "mean": g.mean(),
                "std": g.std(),
                "p05": q[0],
                "median": q[1],
                "p95": q[2],
                "saturation": np.mean((g < 0.05) | (g > 0.95)),
            }
            for ctrl in controls:
                output = picture(model.predict(a, b, control=ctrl))
                r[ctrl + "_mae"] = float(np.mean(np.abs(output - original)))
                Image.fromarray(output).save(folder / ctrl / "fused" / f"{scene}.png")
            rows.append(r)
    write_csv(folder / "gate.csv", rows)
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "id"}
    for ctrl in controls:
        flanks = evaluate_images(folder / ctrl, include_edges=False)
        result[ctrl + "_D"] = float(np.mean(list(per_image(flanks).values())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    name = args.name
    folder = OUT / name
    path = checkpoint(name)
    opts = SimpleNamespace(
        variant="original", seed=0, rec_depth=4, checkpoint=path, experiment=name.split("-")[0]
    )
    model = load_evaluation_model(opts, 0).eval().cuda()
    trainable = 0
    if name != "E0-old":
        state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        assert state["step"] == steps(name) and state["stats"]["frozen_verified"]
        assert state["protocol"]["experiment"] == name
        assert gates.backbone_hash(model) == state["protocol"]["vit_sha256"]
        if name in VALUE_RUNS:
            assert state["protocol"]["routes"] == route_signature(name)
        if name.startswith(("A", "B")):
            assert gates.frozen_hash(model) == state["protocol"]["frozen_sha256"]
        assert gates.digest(model.state_dict().items()) == gates.digest(state["model"].items())
        trainable = state["stats"]["trainable_parameters"]
        del state
    result = profile(model)
    result.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), trainable=trainable)
    if hasattr(model, "gate"):
        controls = {
            "A01": ("identity", "shuffle"),
            "A10": ("identity", "roll"),
            "A11": ("identity", "roll", "shuffle"),
            "A1R": ("identity", "roll", "shuffle"),
        }
        active = interventions(name) if name in VALUE_RUNS else controls.get(name, ())
        result["gate"] = gate_stats(model, folder, active)
    del model
    torch.cuda.empty_cache()
    detect(folder)
    flanks = evaluate_images(folder)
    result["opp_D"] = float(np.mean(list(per_image(flanks).values())))
    metrics = read_csv(folder / "metrics-rank0.csv")
    if [r["id"] for r in metrics] != IDS:
        raise ValueError("Incomplete image metrics")
    for key in ("MI", "VIF", "Qabf", "Qy"):
        result[key] = float(np.mean([float(r[key]) for r in metrics]))
    print(result, flush=True)
    temp = folder / "analysis.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(folder / "analysis.json")


if __name__ == "__main__":
    main()
