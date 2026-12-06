"""Verify EVAFusion-to-UniFusion gradients without an optimizer update."""

import json
import math
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from compare import build_model
from reward_adapter import reward_model
from models.loss_vif import fusion_loss_vif_rec

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/reward-gradient"


def norm(tensors):
    return torch.stack([x.detach().float().square().sum() for x in tensors]).sum().sqrt().item()


def crop(path):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"), dtype=np.float32)
    height, width = pixels.shape[:2]
    y, x = (height - 128) // 2, (width - 128) // 2
    return torch.from_numpy(pixels[y:y+128, x:x+128].copy()).permute(2, 0, 1)[None] / 255


def main():
    torch.set_num_threads(8)
    model = build_model("original", seed=0, initialize=False, rec_depth=4)
    path = ROOT / "checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    inner = {id(p) for mod in model.representation_modules() for p in mod.parameters()}
    params = tuple(p for p in model.parameters() if p.requires_grad and id(p) not in inner)
    versions = [p._version for p in params]
    print("UniFusion G loaded; awaiting verified reward checkpoint.", flush=True)
    checkpoint = RUN / "weights/model_best.pt"
    deadline = monotonic() + 1800
    while not checkpoint.is_file():
        if monotonic() >= deadline:
            raise TimeoutError("Reward checkpoint was not restored.")
        sleep(3)
    reward, api, size, multi_heads = reward_model(checkpoint)
    print(f"Reward loaded, {size}px, multi_heads={multi_heads}.", flush=True)
    # The legacy VIF loss moves its fixed Sobel kernels to CUDA in __init__.
    # Keep those two kernels on CPU for this diagnostic only.
    with patch.object(torch.nn.Parameter, "cuda", lambda self: self):
        loss = fusion_loss_vif_rec()
    ids = json.loads((ROOT / "experiments/vif_m3fd/splits/m3fd-3690-300.json").read_text())["train"]
    records = []
    for index in (40, 500, 1700):
        stem = ids[index]
        a, b = (crop(ROOT / f"data/M3FD/train/{branch}/{stem}.png") for branch in ("ir", "vi"))
        with torch.no_grad():
            x, y = model.encode(a, b)
        fused = model.fuse(x, y)[..., :128, :128]
        base, *_ = loss.fusion_terms(a, b, fused)
        base_grads = torch.autograd.grad(base, params, retain_graph=True)
        fused_input, ir_input, vi_input = (api.prepare_reward_input(t, size=size, mode="processor")
                                          for t in (fused.clamp(0, 1), a, b))
        score = api.reward_value(reward(fused_input, ir_input, vi_input)).mean()
        fused_grad, *reward_grads = torch.autograd.grad(-score, (fused, *params))
        base_norm, reward_norm, fused_norm = norm(base_grads), norm(reward_grads), norm([fused_grad])
        dot = sum((lhs.detach().float() * rhs.detach().float()).sum().item()
                  for lhs, rhs in zip(base_grads, reward_grads))
        assert np.isfinite([base_norm, reward_norm, fused_norm, dot]).all()
        assert min(base_norm, reward_norm, fused_norm) > 0
        entry = dict(id=stem, base_loss=base.item(), reward=score.item(), fused_gradient_norm=fused_norm,
                     base_fusion_gradient_norm=base_norm, reward_fusion_gradient_norm=reward_norm,
                     reward_to_base=reward_norm/base_norm, gradient_cosine=dot/(base_norm*reward_norm),
                     clipped_fraction=((fused < 0) | (fused > 1)).float().mean().item())
        records.append(entry)
        print(json.dumps(entry), flush=True)
    assert [p._version for p in params] == versions
    assert all(p.grad is None for p in (*model.parameters(), *reward.parameters()))
    scale = 0.10 / max(row["reward_to_base"] for row in records)
    magnitude = 10 ** math.floor(math.log10(scale))
    suggested = math.floor(scale / magnitude) * magnitude
    result = dict(samples=records, lambda_upper_for_ten_percent=scale, suggested_lambda=suggested, image_size=size,
                  multi_heads=multi_heads, preprocess="EVAFusion processor bilinear then (x-0.5)/0.5",
                  precision="FP32 CPU", optimizer_steps=0)
    (RUN / "gradient-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Upper lambda for <=10% reward gradient on these crops: {scale:.8g}", flush=True)


if __name__ == "__main__":
    main()
