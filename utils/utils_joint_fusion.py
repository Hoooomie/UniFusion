import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.select_dataset import define_Dataset
from utils import utils_image as image
from utils import utils_option as option


DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "options/train_unifusion_joint_vif.json")


def load_options(path, is_train):
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        opt = option.parse(path, is_train=is_train)
    finally:
        if visible_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
    if opt["netG"]["net_type"] != "dino_joint":
        raise ValueError("Select a Joint Attention configuration with netG.net_type set to dino_joint.")
    opt["dist"] = False
    return option.dict_to_nonedict(opt)


def make_test_loader(dataset_options, device):
    return DataLoader(
        define_Dataset(dataset_options),
        batch_size=1,
        pin_memory=device.type == "cuda",
    )


@torch.inference_mode()
def save_fused_images(network, loader, device, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    was_training = network.training
    network.eval()
    try:
        for pair in tqdm(loader, desc="Fusing images"):
            fused, _, _ = network(pair["A"].to(device), pair["B"].to(device))
            filename = Path(pair["A_path"][0]).stem + ".png"
            image.imsave(image.tensor2uint(fused[0]), str(output_dir / filename))
    finally:
        network.train(was_training)
