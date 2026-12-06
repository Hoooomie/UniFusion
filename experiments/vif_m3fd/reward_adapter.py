"""Load the verified EVAFusion scorer and preserve tensor gradients."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/reward-gradient"
EVA = RUN / "EVAFusion"


def reward_model(checkpoint):
    from transformers import ViTConfig, ViTModel

    # The full checkpoint contains both ViTs. Initialize architecture from the
    # matching ViT-L/16 384 config and load all parameters from the verified file.
    config = ViTConfig.from_pretrained(RUN / "vit-config", local_files_only=True)
    sys.path.append(str(EVA))
    spec = spec_from_file_location("eva_reward", EVA / "utils/reward.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    multi_heads = any(k.startswith("score_predictor.Thermal_Retention.") for k in state)
    with torch.device("meta"):
        with patch.object(ViTModel, "from_pretrained", side_effect=lambda _: ViTModel(config)):
            model = module.RAHF(vit_model="pretrained parameters in reward checkpoint",
                                multi_heads=multi_heads, image_size=config.image_size, patch_size=config.patch_size)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False), module, config.image_size, multi_heads


class FusionReward(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.scorer, self.api, self.size, _ = reward_model(checkpoint)

    def forward(self, a, b, fused):
        with torch.autocast(fused.device.type, enabled=False):
            inputs = [self.api.prepare_reward_input(x.float(), size=self.size, mode="processor")
                      for x in (fused.clamp(0, 1), a, b)]
            return self.api.reward_value(self.scorer(*inputs)).mean()
