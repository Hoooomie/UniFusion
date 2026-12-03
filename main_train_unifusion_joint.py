import argparse
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.select_dataset import define_Dataset
from models.select_model import define_Model
from utils import utils_logger
from utils import utils_option as option
from utils.utils_joint_fusion import DEFAULT_CONFIG, load_options, make_test_loader, save_fused_images


def main():
    parser = argparse.ArgumentParser(description="Train UniFusion with MM-DiT-style Joint Attention.")
    parser.add_argument("--opt", default=DEFAULT_CONFIG, help="Joint Attention training configuration.")
    parser.add_argument("--steps", type=int, help="Override the number of optimization steps.")
    args = parser.parse_args()
    opt = load_options(args.opt, is_train=True)
    if not torch.cuda.is_available():
        parser.error("Training uses the original fusion losses and requires CUDA.")

    train_opt = opt["train"]
    steps = train_opt["total_steps"] if args.steps is None else args.steps
    if steps is None or steps < 1:
        parser.error("Set a positive train.total_steps or --steps.")
    train_opt["total_steps"] = steps
    weights = Path(opt["netG"]["dino_weights"]).expanduser()
    if not weights.is_file():
        parser.error(f"DINOv3 backbone weights not found at {weights}. Set netG.dino_weights in --opt.")

    seed = train_opt.get("manual_seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")

    dataset_opt = opt["datasets"]["train"]
    train_loader = DataLoader(
        define_Dataset(dataset_opt),
        batch_size=dataset_opt["dataloader_batch_size"],
        shuffle=dataset_opt["dataloader_shuffle"],
        num_workers=dataset_opt["dataloader_num_workers"],
        drop_last=True,
        pin_memory=True,
    )
    if not len(train_loader):
        parser.error("No full training batch. Reduce datasets.train.dataloader_batch_size.")
    test_interval = train_opt["checkpoint_test"]
    test_loader = make_test_loader(opt["datasets"]["test"], device) if test_interval else None

    run_dir = Path(opt["path"]["task"]) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    opt["path"]["task"] = str(run_dir)
    for name in ("models", "images", "log", "options"):
        directory = run_dir / name
        directory.mkdir(parents=True, exist_ok=False)
        opt["path"][name] = str(directory)
    option.save(opt)
    opt["path"]["root"] = str(run_dir)
    utils_logger.logger_info("train_joint", str(run_dir / "log/train.log"))
    logger = logging.getLogger("train_joint")
    logger.info("Writing checkpoints to %s", opt["path"]["models"])

    model = define_Model(opt)
    model.init_train()
    step = 0
    try:
        while step < steps:
            for pair in train_loader:
                step += 1
                model.feed_data(pair, need_GT="GT" in pair)
                model.optimize_parameters(step)
                for scheduler in model.schedulers:
                    scheduler.step()

                if step == 1 or step % train_opt["checkpoint_print"] == 0:
                    losses = ", ".join(f"{key}={value:.4g}" for key, value in model.current_log().items())
                    lr = model.G_optimizer.param_groups[0]["lr"]
                    logger.info("Step %d/%d, lr=%.3g, %s", step, steps, lr, losses)
                if step % train_opt["checkpoint_save"] == 0 or step == steps:
                    if train_opt["E_decay"] > 0:
                        # The legacy EMA updates parameters only. Save current normalization buffers too.
                        source_buffers = dict(model.get_bare_model(model.netG).named_buffers())
                        for name, buffer in model.netE.named_buffers():
                            buffer.copy_(source_buffers[name])
                    model.save(step)
                    logger.info("Saved checkpoint at step %d", step)
                if test_loader is not None and step % test_interval == 0:
                    save_fused_images(model.netG, test_loader, device, run_dir / "images" / str(step))
                if step == steps:
                    break
    finally:
        model.writer.close()


if __name__ == "__main__":
    main()
