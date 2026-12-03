import argparse
from pathlib import Path

import torch

from models.select_network import define_G
from utils.utils_joint_fusion import DEFAULT_CONFIG, load_options, make_test_loader, save_fused_images


def main():
    parser = argparse.ArgumentParser(description="Fuse image pairs with a UniFusion Joint Attention checkpoint.")
    parser.add_argument("--opt", default=DEFAULT_CONFIG, help="Joint Attention configuration used to train the model.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Training checkpoint (*_G.pth or *_E.pth).")
    parser.add_argument("--output", type=Path, help="Directory for fused PNGs.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CUDA when available.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found at {args.checkpoint}.")

    opt = load_options(args.opt, is_train=False)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or select an available GPU.")

    network = define_G(opt)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict(weights.get("params_ema", weights.get("params", weights)), strict=True)
    network.to(device)
    loader = make_test_loader(opt["datasets"]["test"], device)
    output_dir = args.output or Path(opt["path"]["images"]) / args.checkpoint.parent.parent.name / args.checkpoint.stem
    save_fused_images(network, loader, device, output_dir)
    print(f"Saved {len(loader)} fused images to {output_dir}")


if __name__ == "__main__":
    main()
