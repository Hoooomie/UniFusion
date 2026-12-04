"""Paired MRI and PET luminance images from a fixed Harvard split."""

import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from utils.utils_image import augment_img, uint2tensor3


class PETMRIDataset(Dataset):
    def __init__(self, root, split, manifest, patch_size):
        self.folder = root / split
        self.ids = json.loads(manifest.read_text())[split]
        self.patch_size = patch_size
        self.training = split == "train"
        if self.ids != sorted(set(self.ids)) or not self.ids:
            raise ValueError(f"{split} must contain unique, sorted PET–MRI IDs.")
        for modality in ("MRI", "PET"):
            stored = sorted(path.stem for path in (self.folder / modality).glob("*.png"))
            if stored != self.ids:
                raise ValueError(f"{self.folder / modality} disagrees with {manifest}.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        filename = self.ids[index] + ".png"
        a = self.folder / "MRI" / filename
        b = self.folder / "PET" / filename
        with Image.open(a) as image:
            mri = np.asarray(image.convert("L"))
        with Image.open(b) as image:
            pet = np.asarray(image.convert("YCbCr").getchannel("Y"))
        if mri.shape != pet.shape:
            raise ValueError(f"Unmatched PET and MRI image size for {filename}.")
        if self.training:
            height, width = mri.shape
            size = self.patch_size
            if min(height, width) < size:
                raise ValueError(f"{filename} is smaller than the {size}-pixel training crop.")
            top = random.randint(0, height - size)
            left = random.randint(0, width - size)
            crop = np.s_[top:top + size, left:left + size]
            mode = random.randint(0, 7)
            mri = augment_img(mri[crop], mode=mode)
            pet = augment_img(pet[crop], mode=mode)
        return {
            "A": uint2tensor3(mri.copy()).repeat(3, 1, 1),
            "B": uint2tensor3(pet.copy()).repeat(3, 1, 1),
            "A_path": str(a),
            "B_path": str(b),
        }
