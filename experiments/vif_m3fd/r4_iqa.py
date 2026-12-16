"""Pinned KonIQ and grayscale IQA used by the patch-size ablation."""

import subprocess
from importlib.metadata import version
from unittest.mock import patch

from project import paths as assets
from r3_common import ROOT, check, sha

IQA_PATH = ROOT / ".experiment-tmp/r4-iqa"
BASE = "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/"
BRISQUE = "https://github.com/photosynthesis-team/piq/releases/download/v0.4.0/"
HASHES = {
    "niqe_modelparameters.mat": "fa2aa4d12dd9595c3fb6bf8b4e1a15c79d5d1469238d0901c88dead195be578d",
    "brisque_svm_weights.pt": "e5b048ef5325bae6c57965cf077fadfa5834fcefb02e13611b4ea2d36cf3c52c",
    "musiq_koniq_ckpt-e95806b9.pth": "e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa",
    "ckpt_koniq10k.pt": "a207f8ab57322e6be38ff5c8d019301dc032b454bef21c3c9f9dbf7974eebff6",
}


def weights(fetch=False):
    for name, digest in HASHES.items():
        piq = name.startswith("brisque")
        file = assets.TORCH_HOME / "hub" / ("checkpoints" if piq else "pyiqa") / name
        if fetch and not file.exists():
            file.parent.mkdir(exist_ok=True, parents=True)
            tmp = file.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "900",
                    (BRISQUE if piq else BASE) + name,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            check(sha(tmp) == digest, name)
            tmp.replace(file)
        check(sha(file) == digest, file)


class Scorer:
    def __init__(self):
        import pyiqa
        import timm
        import torch

        check(version("pyiqa") == "0.1.17" and version("piq") == "0.8.0", "IQA versions")
        weights()
        torch.set_float32_matmul_precision("highest")
        self.niqe = pyiqa.create_metric("niqe", device="cuda")
        self.musiq = pyiqa.create_metric("musiq", device="cuda")
        # The KonIQ state dict includes the entire ViT. Skip the redundant
        # ImageNet download. PyIQA loads every layer with strict=True.
        create = timm.create_model

        def offline(name, pretrained):
            check(name == "vit_base_patch8_224" and pretrained, name)
            return create(name, pretrained=False)

        with patch.object(timm, "create_model", offline):
            self.maniqa = pyiqa.create_metric("maniqa", device="cuda").net.half()
        check(self.maniqa.test_sample == 20, "MANIQA crop count")

    def __call__(self, path):
        import numpy as np
        import piq
        import torch
        from PIL import Image
        from pyiqa.utils.img_util import imread2tensor

        with Image.open(path) as img:
            x = torch.from_numpy(np.array(img.convert("L"), dtype=np.float32))[None, None].cuda() / 255.0
        rgb = imread2tensor(str(path), rgb=True).unsqueeze(0).cuda()
        with torch.inference_mode():
            vals = {
                "NIQE": self.niqe(x).item(),
                "BRISQUE": piq.brisque(x, data_range=1, reduction="none").item(),
                "MUSIQ": self.musiq(rgb).item(),
                "MANIQA": self.maniqa(rgb.half()).item(),
            }
        check(np.isfinite(list(vals.values())).all(), (path, vals))
        return vals
