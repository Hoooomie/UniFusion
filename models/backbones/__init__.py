"""Construct backbones locally, without importing optional Torch Hub heads."""

import sys
from pathlib import Path

import torch

DINO_REPO = Path(__file__).resolve().parent / "dinov3"


def load_dino_backbone(weights=None, *, backbone="vits16"):
    # Upstream modules import each other as dinov3.*. Keep the vendor tree intact.
    sys.path.insert(0, str(DINO_REPO))
    try:
        from dinov3.hub.backbones import dinov3_vitb16, dinov3_vits16

        constructor = {"vits16": dinov3_vits16, "vitb16": dinov3_vitb16}[backbone]
        extractor = constructor(pretrained=False)
    finally:
        sys.path.remove(str(DINO_REPO))
    if weights is not None:
        weights = Path(weights).expanduser()
        extractor.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return extractor
