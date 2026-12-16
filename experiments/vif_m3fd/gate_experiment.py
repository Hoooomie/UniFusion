"""Controlled variants of the original M3FD network."""

import hashlib
from functools import partial

import torch
from conflict_map import conflict_map
from gate_routes import ROUTES, VALUE_RUNS
from run_gate import CONFLICT_RUNS
from polarity_plan import TRAIN, WARMUP
from polarity import contrast_loss, correct, gradient_ratio

from models.backbones import load_dino_backbone

NAMES = ("E0ftVIS", "E0", "E2", "E3", "Aref", "A00", "A01", "A0R", *CONFLICT_RUNS, *VALUE_RUNS, *TRAIN)
CONFLICT_OPTIONS = {
    "radii": [8, 16, 32],
    "low": 5.0,
    "high": 20.0,
    "stride": 8,
    "directional": False,
    "magnitude_only": False,
}


def digest(named):
    h = hashlib.sha256()
    for name, t in named:
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def backbone_hash(model):
    return digest(model.extractor.state_dict().items()) if model.extractor is not None else None


def frozen_hash(model):
    return digest(
        (f"{i}.{k}", v)
        for i, m in enumerate(model.representation_modules())
        for k, v in m.state_dict().items()
    )


def random_vit(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000 + seed)
        vit = load_dino_backbone()
    if not all(t.numel() and torch.isfinite(t).all() for t in vit.state_dict().values()):
        raise ValueError("Invalid official ViT initialization")
    return vit


def configure(model, name, seed, weights, *, parent=None, training=False, fuser=None):
    """Convert a freshly initialized original. Load the E2 parent before adding a gate."""
    if name not in NAMES:
        raise ValueError(f"Unknown gate experiment: {name}")
    if name == "E0ftVIS":
        if training:
            model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True), strict=True)
        model.start_gate_tuning(None, gated=False)
        model.register_buffer("r5_E0ftVIS", torch.tensor(1, dtype=torch.uint8))
        return
    if name in TRAIN:
        cell = TRAIN[name]
        if cell.parent == "E0":
            if training:
                model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True), strict=True)
            model.start_gate_tuning(None, gated=False)
        else:
            configure(model, cell.architecture, seed, weights, parent=parent, training=training)
        if cell.reference == "Auto":
            with torch.random.fork_rng(devices=[]):
                model.gate.reference = torch.nn.Conv2d(32, 1, 1)
                torch.nn.init.zeros_(model.gate.reference.weight)
                torch.nn.init.zeros_(model.gate.reference.bias)
        model.register_buffer("polarity_v1_" + name, torch.tensor(1, dtype=torch.uint8))
        model.contrast_fn = partial(correct, method=cell.mechanism)
        return
    if name == "E3" and training:
        model.extractor.load_state_dict(random_vit(seed).state_dict(), strict=True)
    if name in ("E0", "E3"):
        return
    model.keep_input_only()
    if fuser:
        from r5_fusion import configure_fuser
        configure_fuser(model, fuser, seed)
    if name == "E2":
        return
    if training:
        model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True), strict=True)
    backbone = None
    semantic, conflict = ROUTES.get(
        name, ("gate" if name in ("A0R", "A1R") else "off", "gate" if name == "A1R" else "off")
    )
    with torch.random.fork_rng(devices=[]):
        if name in ("A0R", "A1R"):
            backbone = random_vit(seed)
        elif semantic != "off":
            backbone = load_dino_backbone(weights if training else None)
        torch.random.default_generator.manual_seed(20000 + seed)
        prior = partial(conflict_map, **CONFLICT_OPTIONS) if conflict != "off" else None
        model.start_gate_tuning(
            backbone,
            gated=name != "Aref",
            conflict_fn=prior,
            semantic_route=semantic,
            conflict_route=conflict,
        )
        if name in VALUE_RUNS:
            model.gate.register_buffer(f"route_{name}_v1", torch.tensor(1, dtype=torch.uint8))
        elif prior is not None:
            # All heads have the same width. Prevent a standalone G from silently
            # being loaded with the wrong conflict or backbone configuration.
            model.gate.register_buffer(f"conflict_{name}_v1", torch.tensor(1, dtype=torch.uint8))


def common_hash(model):
    # Compare the actual shared initialization, including the skip half of the projection.
    def tensors():
        for key, p in sorted(model.named_parameters()):
            if key.startswith(("extractor.", "gate.")) or ".upconv" in key:
                continue
            yield key, p[:, -24:] if key.endswith("final_conv.weight") else p

    return digest(tensors())


def tune_step(model, wrapped, optimizer, loss_fn, a, b, amp, check=False, *, cell=None, step=0, measure=False, r3=None):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if cell:
            pred = wrapped(a, b, stage="contrast", scale=min(1., step / WARMUP))
            fused = pred.fused
        else:
            fused = wrapped(a, b, stage="predict")
    total, *terms = loss_fn.fusion_terms(a, b, fused.float())
    stats = [total.new_zeros(())]
    if cell:
        extra, coverage = contrast_loss(a, b, pred, cell.loss, distributed=True)
        ratio = gradient_ratio(extra, total, fused) if measure and cell.loss != "L0" else total.new_zeros(())
        stats.extend([extra, coverage, ratio, total.new_tensor(float(measure)), pred.residual.abs().mean()])
        total = total + extra
    if r3:
        from r3_loss import objective
        extra, diagnostics = objective(a, b, fused, r3["loss"], r3["extra"], distributed=True)
        ratio = gradient_ratio(extra, total, fused) if measure else total.new_zeros(())
        stats.extend([extra, *diagnostics, ratio, total.new_tensor(float(measure))])
        total = total + extra
    total.backward()
    if check:
        for name, param in model.named_parameters():
            if param.requires_grad:
                if param.grad is None or not param.grad.isfinite().all():
                    raise RuntimeError(f"Invalid gradient on {name}")
            elif param.grad is not None:
                raise RuntimeError(f"Unexpected gradient on {name}")
        if hasattr(model, "gate"):
            for name, module in model.gate.named_children():
                if not any(p.grad.abs().max() > 0 for p in module.parameters()):
                    raise RuntimeError(f"Inactive gate component {name}")
    optimizer.step()
    return tuple(v.detach() for v in (total, *terms, *stats))


def predict(model, a, b):
    if hasattr(model, "predict"):
        return model.predict(a, b)
    return model.fuse(*model.encode(a, b))[..., : a.shape[-2], : a.shape[-1]]
