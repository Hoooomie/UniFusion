"""Prune a fully initialized shallow model without changing any shared initial tensor."""

import torch
from torch import nn

ROUNDS = {"F0": 0, "F1": 0, "FZ": 0, "F2": 1, "F3": 2, "F4": 4, "F5": 0}
PARAMS = {"F0": 93123, "F1": 166979, "FZ": 138379, "F2": 229147, "F3": 319915, "F4": 501451, "F5": 499331}


def conv():
    return nn.Conv2d(64, 64, 3, padding=1)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(conv(), nn.GELU(), conv())

    def forward(self, x):
        return x + self.layers(x)


def configure_fuser(model, arch, seed):
    if model.extractor is not None or hasattr(model, "gate"):
        raise ValueError("R5 fuser ablations require the shallow ungated model")
    if arch == "F4":
        return
    model.fusion_rounds = ROUNDS[arch]
    for i in range(model.fusion_rounds, 4):
        for side in ("A", "B"):
            delattr(model, f"crossformer_{side}{i}")
    if arch in ("F0", "F1", "F5"):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(50000 + seed)
            body = [nn.GELU()]
            body.extend(Residual() for _ in range({"F0": 0, "F1": 1, "F5": 5}[arch]))
            if arch == "F5":
                body.extend([conv(), nn.GELU()])
            model.former_last = nn.Sequential(*body)
            model.fusion_activation = nn.GELU()
    model.register_buffer("r5_" + arch, torch.tensor(1, dtype=torch.uint8))
    n = sum(
        p.numel()
        for k, p in model.named_parameters()
        if k.startswith(("crossformer_", "conv_last", "former_last"))
    )
    if n != PARAMS[arch]:
        raise ValueError((arch, n))
