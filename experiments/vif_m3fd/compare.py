"""Matched distributed training and evaluation for the UniFusion variants."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter

from project import paths as assets

import cv2
import numpy as np
from PIL import Image
import torch
from paired_inputs import paired_test_paths
from polarity_plan import TRAIN as POLARITY
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset


ROOT = assets.ROOT
sys.path.insert(0, str(ROOT / "Metric"))
from data.select_dataset import define_Dataset
import gate_experiment as gates
from gate_routes import MODES, ROUTES, VALUE_RUNS, experiment_for, route_signature
from models.loss_vif import fusion_loss_vif_rec
from models.network_dinov3 import DinoFusion, Reconstruction
from models.network_dinov3_joint import DinoJointFusion
from models.backbones import load_dino_backbone
from utils.utils_option import dict_to_nonedict

DATA = assets.M3FD
BACKBONE_WEIGHTS = assets.DINO_WEIGHTS
MIN_FREE = 30 * 1024**3
METRICS = ("MI", "VIF", "Qabf", "Qy")


def check_disk():
    if shutil.disk_usage(ROOT).free < MIN_FREE:
        raise RuntimeError("Disk space below the 30 GiB reserve. Stop the run.")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(variant, seed, initialize, rec_depth=2, *, backbone="vits16"):
    seed_all(seed)
    extractor = load_dino_backbone(backbone=backbone)
    common = dict(extractor=extractor, embed_dim=64, in_chans=3, img_range=1.0, rec_depth=rec_depth)
    if not initialize:
        if variant == "original":
            return DinoFusion(**common)
        return DinoJointFusion(**common, joint_depth=4, joint_num_heads=8, joint_window_size=8)

    original = DinoFusion(**common)
    # The original constructor reinitializes nn.Linear modules throughout the extractor.
    # Restoring after construction gives both experiments the same frozen pretrained backbone.
    extractor.load_state_dict(torch.load(BACKBONE_WEIGHTS[backbone], map_location="cpu", weights_only=True))
    extractor.eval()
    shared = {
        "extract_a": original.dino_proessor_A,
        "extract_b": original.dino_proessor_B,
        "rec_a": original.recA,
        "rec_b": original.recB,
        **{name: getattr(original, name) for name in ("conv_last1", "former_last", "conv_last2", "conv_last3")},
    }
    if variant == "joint":
        model = DinoJointFusion(**common, joint_depth=4, joint_num_heads=8, joint_window_size=8)
        for name, module in shared.items():
            getattr(model, name).load_state_dict(module.state_dict())
        shared = {name: getattr(model, name) for name in shared}
    else:
        model = original

    checksum = hashlib.sha256()
    for module in shared.values():
        for value in module.state_dict().values():
            checksum.update(value.cpu().numpy().tobytes())
    model.shared_init_sha256 = checksum.hexdigest()
    return model


def dataset(split, patch_size=128, split_manifest=None, task="vif"):
    if task == "pet-mri":
        from data.loaders.dataset_pet_mri import PETMRIDataset

        return PETMRIDataset(assets.PET_MRI, split, split_manifest, patch_size)
    folder = DATA / split
    settings = dict_to_nonedict(dict(
        name=f"M3FD {split}", dataset_type="vif", phase=split,
        dataroot_A=str(folder / "ir"), dataroot_B=str(folder / "vi"), H_size=patch_size, n_channels=3,
    ))
    pairs = define_Dataset(settings)
    expected = json.loads((DATA / "split.json").read_text())[split]
    for filenames in (pairs.paths_A, pairs.paths_B):
        if [Path(filename).stem for filename in filenames] != expected:
            raise RuntimeError(f"{split} files disagree with the validated M3FD split manifest.")
    if split_manifest is None:
        return pairs
    selected = json.loads(split_manifest.read_text())[split]
    index = {stem: i for i, stem in enumerate(expected)}
    if not selected or selected != sorted(set(selected)) or not set(selected) <= index.keys():
        raise ValueError(f"{split} must list unique, sorted IDs from the validated base partition.")
    return Subset(pairs, [index[stem] for stem in selected])


def load_external_pair(paths):
    from utils.utils_image import imread_uint, uint2tensor3

    a_path, b_path = paths
    return dict(A=uint2tensor3(imread_uint(str(a_path), 3)), B=uint2tensor3(imread_uint(str(b_path), 3)),
                A_path=a_path, B_path=b_path)


@contextmanager
def keep_batchnorm_buffers(model):
    # The feature refresh uses training batch statistics, with no second running-stat update.
    batchnorms = [module for module in model.modules()
                  if isinstance(module, torch.nn.BatchNorm2d) and module.track_running_stats]
    for module in batchnorms:
        module.track_running_stats = False
    try:
        yield
    finally:
        for module in batchnorms:
            module.track_running_stats = True


@contextmanager
def freeze_representation_parameters(model):
    parameters = [p for module in model.representation_modules() for p in module.parameters() if p.requires_grad]
    for param in parameters:
        param.requires_grad_(False)
    try:
        yield
    finally:
        for param in parameters:
            param.requires_grad_(True)


def bilevel_step(model, wrapped, optimizers, loss_fn, a, b, amp, check_gradients=False,
                 reward=None, reward_weight=0):
    inner, outer = optimizers["inner"], optimizers["outer"]
    outer.zero_grad(set_to_none=True)
    inner.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        rec_a, rec_b = wrapped(a, b, stage="reconstruction")
    rec = loss_fn.L_rec(a, b, rec_a.float(), rec_b.float())
    rec.backward()
    logits = getattr(model, "layer_mix_logits", None)
    if check_gradients and logits is not None and logits.grad is not None:
        raise RuntimeError("The reconstruction loss unexpectedly updated layer-mix gradients.")
    inner.step()
    inner.zero_grad(set_to_none=True)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if logits is None:
            with torch.no_grad(), keep_batchnorm_buffers(model):
                x, y = model.encode(a, b)
            fused = wrapped(x, y, stage="fusion")
        else:
            with freeze_representation_parameters(model), keep_batchnorm_buffers(model):
                fused = wrapped(a, b, stage="layer_mix_fusion")
    fused = fused.float()[..., :a.shape[-2], :a.shape[-1]]
    fusion, *components = loss_fn.fusion_terms(a, b, fused)
    if reward is not None:
        score = reward(a, b, fused)
        term = -reward_weight * score
        if check_gradients:
            gradient, = torch.autograd.grad(term, fused, retain_graph=True)
            if not gradient.isfinite().all() or not (gradient != 0).any():
                raise RuntimeError("Expected a finite, nonzero reward gradient on the fusion output.")
        fusion = fusion + term
    fusion.backward()
    if check_gradients and logits is not None:
        if logits.grad is None or not logits.grad.isfinite().all() or not (logits.grad != 0).all():
            raise RuntimeError(f"Expected finite nonzero fusion gradients for both layer logits: {logits.grad}")
        if any(p.grad is not None for p in optimizers["inner"].param_groups[0]["params"]):
            raise RuntimeError("The fusion loss unexpectedly updated representation gradients.")
    outer.step()
    scaled_rec = rec.detach() * getattr(loss_fn, "reconstruction_weight", 5)
    values = (fusion.detach() + scaled_rec, *components, scaled_rec)
    if reward is not None:
        return (*values, score.detach(), term.detach())
    return values


def r3_setup(args, model, training):
    from r3_loss import configure
    from r3_common import sha
    configure(model, args.r3_token_mode, args.r3_extra, args.r3_adapter if training else None)
    info = dict(loss=args.r3_loss, token_mode=args.r3_token_mode, extra=args.r3_extra, version="r3.1")
    if training:
        info["adapter"] = sha(args.r3_adapter) if args.r3_adapter else None
        if hasattr(model, "gate"):
            info.update(gate=gates.digest(model.gate.state_dict().items()),
                        gate_common=gates.digest((k,v) for k,v in model.gate.state_dict().items()
                                                 if k.startswith(("head.", "local."))))
    return info


def train(args, device, rank, world):
    dist.init_process_group("nccl", device_id=device)
    torch.set_float32_matmul_precision("high")
    train_set = dataset("train", args.patch_size, args.split_manifest, args.task)
    sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, seed=args.seed, drop_last=True)
    rng = torch.Generator()
    loader = DataLoader(
        train_set, batch_size=args.batch // world, sampler=sampler, generator=rng,
        num_workers=args.workers, drop_last=True, pin_memory=True,
    )
    if not len(loader):
        raise RuntimeError("There is no full batch in the training split.")
    init_checkpoint = args.init_checkpoint
    model = build_model(args.variant, args.seed, initialize=init_checkpoint is None,
                        rec_depth=args.rec_depth, backbone=args.backbone)
    experiment = args.experiment
    cell = POLARITY.get(experiment)
    tuning = experiment is not None and (experiment.startswith(("A", "B")) or cell is not None or experiment == "E0ftVIS")
    if experiment:
        gates.configure(model, experiment, args.seed, BACKBONE_WEIGHTS["vits16"],
                        parent=init_checkpoint, training=True, fuser=getattr(args, "r5_fuser", None))
        model.shared_init_sha256 = gates.common_hash(model)
        initial_vit = gates.backbone_hash(model)
        frozen = gates.frozen_hash(model) if tuning else None
    elif init_checkpoint is not None:
        model.load_state_dict(torch.load(init_checkpoint, map_location="cpu", weights_only=True), strict=True)
        model.shared_init_sha256 = hashlib.sha256(init_checkpoint.read_bytes()).hexdigest()
    r3 = r3_setup(args, model, True) if args.r3_loss else None
    if r3 and hasattr(model, "ir_adapter"):
        adapter_hash = gates.digest(model.ir_adapter.state_dict().items())
    if args.no_input_skip:
        model.remove_input_skip()
    if args.layer_mix:
        model.enable_layer_mix()
    model.to(device)
    for module in model.modules():
        if isinstance(module, Reconstruction):
            module.checkpoint_activations = args.checkpoint_reconstruction
    model.train()
    if model.extractor is not None:
        model.extractor.eval()
    bilevel = args.optimization == "bilevel" and not tuning
    wrapped = DistributedDataParallel(model, device_ids=[device.index], gradient_as_bucket_view=True,
                                      find_unused_parameters=bilevel)
    named = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if bilevel:
        inner_ids = {id(p) for module in model.representation_modules() for p in module.parameters()}
        inner = [p for p in named.values() if id(p) in inner_ids]
        outer = {name: p for name, p in named.items() if id(p) not in inner_ids}
        outer_groups = [{"params": [p for k, p in outer.items() if k != "layer_mix_logits"]}]
        if args.layer_mix:
            outer_groups.append({"params": [model.layer_mix_logits], "lr": args.layer_mix_lr})
        optimizers = {
            "inner": torch.optim.Adam(inner, lr=args.inner_lr, fused=True),
            "outer": torch.optim.Adam(outer_groups, lr=args.outer_lr, fused=True),
        }
        ema_parameters = outer
    elif tuning:
        groups = [{"params": [p for k, p in named.items() if not k.startswith("gate.")], "lr": args.outer_lr}]
        if hasattr(model, "gate"):
            groups.append({"params": list(model.gate.parameters()), "lr": args.gate_lr})
        optimizers = {"joint": torch.optim.Adam(groups, fused=True)}
        ema_parameters = named
    else:
        optimizers = {"joint": torch.optim.Adam(named.values(), lr=2e-4, fused=True)}
        ema_parameters = named
    schedules = {k: torch.optim.lr_scheduler.LambdaLR(opt, lambda step: args.lr_final_multiplier ** (step / args.steps))
                 for k, opt in optimizers.items()}
    ema = {k: param.detach().clone() for k, param in ema_parameters.items()}
    if args.task == "pet-mri":
        from models.loss_med import fusion_loss_med_rec

        loss_fn = fusion_loss_med_rec().to(device)
    else:
        loss_fn = fusion_loss_vif_rec().to(device)
    reward = None
    if args.reward_checkpoint is not None:
        from reward_adapter import FusionReward

        reward = FusionReward(args.reward_checkpoint).to(device).eval()
    previous = 0
    elapsed = 0.0
    latest = args.output / "latest.pt"
    signature = dict(variant=args.variant, steps=args.steps, world=world, batch=args.batch,
                     workers=args.workers, seed=args.seed, amp=args.amp)
    if experiment:
        signature.update(experiment=experiment, vit_sha256=initial_vit, shared_sha256=model.shared_init_sha256,
                         frozen_sha256=frozen, gate_lr=args.gate_lr if hasattr(model, "gate") else None,
                         training="gate_tuning" if tuning else "bilevel", loss="fusion_terms_v1",
                         random_vit_seed=10000+args.seed if experiment in ("E3", "A0R", "A1R") else None,
                         outer_lr=args.outer_lr, lr_final_multiplier=args.lr_final_multiplier)
    if getattr(args, "r5_fuser", None):
        signature["r5_fuser"] = args.r5_fuser
    if r3:
        signature.update(r3=r3, loss="fusion_terms_v1+" + args.r3_loss)
    architecture = cell.architecture if cell else experiment
    if cell:
        signature.update(polarity=cell.protocol(), loss="fusion_terms_v1+" + cell.loss)
    if architecture in VALUE_RUNS:
        signature["routes"] = route_signature(architecture)
    if architecture in gates.CONFLICT_RUNS or (architecture in VALUE_RUNS and ROUTES[architecture][1] != "off"):
        signature["conflict_map"] = gates.CONFLICT_OPTIONS
    if args.task != "vif":
        signature["task"] = args.task
    if args.backbone != "vits16":
        signature["backbone"] = args.backbone
    if args.rec_depth != 2 or args.patch_size != 128 or bilevel:
        signature.update(rec_depth=args.rec_depth, patch_size=args.patch_size, optimization=args.optimization)
    if bilevel:
        signature["inner_lr"] = args.inner_lr
    if args.checkpoint_reconstruction:
        signature["checkpoint_reconstruction"] = True
    if args.no_input_skip:
        signature["no_input_skip"] = True
    if args.split_manifest is not None:
        signature["split_manifest_sha256"] = hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()
    if init_checkpoint is not None:
        signature.update(init_checkpoint_sha256=hashlib.sha256(init_checkpoint.read_bytes()).hexdigest(),
                         outer_lr=args.outer_lr,
                         lr_final_multiplier=args.lr_final_multiplier, layer_mix=args.layer_mix,
                         snapshot_steps=args.snapshot_steps)
        if args.layer_mix:
            signature["layer_mix_lr"] = args.layer_mix_lr
    if reward is not None:
        manifest = json.loads(args.reward_checkpoint.with_name("checkpoint_manifest.json").read_text())
        signature.update(reward_checkpoint_sha256=manifest["sha256"], reward_weight=args.reward_weight,
                         reward_preprocess="processor", reward_precision="fp32")
    if args.snapshot_steps:
        signature["snapshot_steps"] = args.snapshot_steps
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["protocol"] != signature:
            raise ValueError(f"Checkpoint options differ from the requested protocol: {latest}")
        model.load_state_dict(state["model"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(state["optimizer"][name] if bilevel else state["optimizer"])
            schedules[name].load_state_dict(state["scheduler"][name] if bilevel else state["scheduler"])
        for name, param in ema.items():
            param.copy_(state["ema"][name])
        previous, elapsed = state["step"], state["elapsed_seconds"]
        del state
    if rank == 0:
        print(f"PROTOCOL {signature} Shared initialization {model.shared_init_sha256}", flush=True)
        (args.output / "protocol.json").write_text(json.dumps(signature, indent=2) + "\n")
    def verify_frozen():
        if r3 and hasattr(model, "ir_adapter") and gates.digest(model.ir_adapter.state_dict().items()) != adapter_hash:
            raise RuntimeError("Adapter was modified")
        if experiment and (gates.backbone_hash(model) != initial_vit or
                           (tuning and gates.frozen_hash(model) != frozen)):
            raise RuntimeError("Frozen weights or BN buffers changed")

    verify_frozen()
    if previous >= (args.stop_after or args.steps):
        print(f"Training already complete at step {previous}.", flush=True)
        return

    def save(step, stats):
        check_disk()
        state = {
            "protocol": signature, "step": step, "elapsed_seconds": elapsed + perf_counter() - start,
            "model": model.state_dict(), "ema": ema, "stats": stats,
            "optimizer": {k: v.state_dict() for k, v in optimizers.items()} if bilevel else optimizers["joint"].state_dict(),
            "scheduler": {k: v.state_dict() for k, v in schedules.items()} if bilevel else schedules["joint"].state_dict(),
        }
        temp = latest.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(latest)
        if step == args.steps:
            final = args.output / "final.pt"
            if final.exists():
                final.unlink()
            os.link(latest, final)

    start = perf_counter()
    if r3:
        from r3_loss import METRICS as r3_metrics
    loss_window = torch.zeros(5 + len(r3_metrics) if r3 else 10 if cell else 7 if reward is not None else 5, device=device)
    updates = 0
    step = previous
    epoch, skip = divmod(previous, len(loader))
    while step < args.steps:
        sampler.set_epoch(epoch)
        rng.manual_seed(args.seed + 1000 * epoch + rank)
        if args.workers == 0:
            seed_all(args.seed + 1000 * epoch + rank)
        for index, pair in enumerate(loader):
            if index < skip:
                continue
            step += 1
            a, b = (pair[key].to(device, non_blocking=True) for key in ("A", "B"))
            if experiment and (step in (1, 20, 200, args.steps) or ((r3 or args.r5_fuser) and args.steps == 20)):
                fingerprint = gates.digest([("ir", pair["A"]), ("vis", pair["B"])])
                print(f"BATCH {rank} {step} {fingerprint}", flush=True)
                if cell or args.verify_resume:
                    (args.output / f"batch-{rank}-{step}.sha256").write_text(fingerprint + "\n")
            if tuning:
                losses = gates.tune_step(model, wrapped, optimizers["joint"], loss_fn, a, b,
                                         args.amp, check=step in (2, 20), cell=cell, step=step, r3=r3,
                                         measure=step in (1, 10, 20, args.steps) or step % 100 == 0)
            elif bilevel:
                losses = bilevel_step(model, wrapped, optimizers, loss_fn, a, b, args.amp,
                                      check_gradients=step == 1 and (args.layer_mix or reward is not None),
                                      reward=reward, reward_weight=args.reward_weight)
            else:
                optimizer = optimizers["joint"]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    predictions = wrapped(a, b)
                losses = loss_fn(a, b, tuple(t.float() for t in predictions))
                losses[0].backward()
                optimizer.step()
            for schedule in schedules.values():
                schedule.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), list(ema_parameters.values()), 0.001)
            loss_window += torch.stack([value.detach() for value in losses])
            updates += 1
            if step == previous + 1 or step % 100 == 0 or step == args.steps or step in args.snapshot_steps or step == args.stop_after:
                check_disk()
                dist.all_reduce(loss_window)
                mean = (loss_window / (world * updates)).tolist()
                peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if not all(map(math.isfinite, mean)):
                    raise FloatingPointError(f"Non-finite loss at step {step}: {mean}")
                stats = dict(
                    step=step, loss=mean[0], gradient=mean[1], intensity=mean[2],
                    ssim=mean[3], reconstruction=mean[4],
                    lr=schedules["outer" if bilevel else "joint"].get_last_lr()[0],
                    seconds=elapsed + perf_counter() - start, peak_mib=peak.item() / 1024**2,
                    samples_per_second=args.batch * (step - previous) / (perf_counter() - start),
                    parameters=sum(param.numel() for param in model.parameters()),
                    trainable_parameters=sum(param.numel() for param in named.values()),
                    shared_init_sha256=model.shared_init_sha256,
                )
                if rank == 0:
                    if r3:
                        stats.update(zip(r3_metrics, mean[5:]))
                        stats["output_grad_norm_ratio"] = stats["output_grad_norm_ratio"] / stats["measurements"] if stats["measurements"] else None
                    if args.verify_resume:
                        stats["resumed_from"] = previous
                    if cell:
                        stats.update(contrast=mean[5], valid_edge_fraction=mean[6],
                                     output_grad_norm_ratio=mean[7] / mean[8] if mean[8] else None,
                                     residual_mae=mean[9], resumed_from=previous)
                    if reward is not None:
                        stats.update(reward_score=mean[5], weighted_reward_loss=mean[6])
                    if experiment:
                        stats["eta_seconds"] = (args.steps-step)*args.batch/stats["samples_per_second"]
                        if step == args.steps:
                            verify_frozen()
                            stats["frozen_verified"] = True
                    if init_checkpoint is not None and not tuning:
                        stats["layer_mix_ratios"] = model.layer_mix_ratios()
                        stats["inner_lr"] = schedules["inner"].get_last_lr()[0]
                        if args.layer_mix:
                            stats["layer_mix_lr"] = schedules["outer"].get_last_lr()[1]
                    print("TRAIN " + json.dumps(stats), flush=True)
                    if step in args.snapshot_steps or (experiment and step == args.steps):
                        snapshot = args.output / f"{step}_G.pth"
                        temporary = snapshot.with_suffix(".partial")
                        torch.save(model.state_dict(), temporary)
                        temporary.replace(snapshot)
                        if r3 or args.r5_fuser:
                            from r3_common import sha, save as save_metadata
                            save_metadata(snapshot.with_suffix(".json"), dict(protocol=signature, step=step, sha256=sha(snapshot)))
                        if (cell or experiment in VALUE_RUNS or args.verify_resume) and step == args.steps == 20:
                            # Do not mark the smoke run complete until a standalone
                            # G reproduces the live network on an unaligned crop.
                            opts = argparse.Namespace(**{**vars(args), "checkpoint": snapshot})
                            restored = load_evaluation_model(opts, 0).eval().to(device)
                            if gates.digest(restored.state_dict().items()) != gates.digest(model.state_dict().items()):
                                raise RuntimeError("Standalone value-route weights differ from the trained model")
                            crop = (a[:1, :, :-1, :-3], b[:1, :, :-1, :-3])
                            torch.testing.assert_close(restored.predict(*crop), model.eval().predict(*crop),
                                                       rtol=0, atol=1e-5)
                            stats["reload_verified"] = True
                            print(f"RELOAD {experiment} standalone G verified", flush=True)
                            del restored
                    if step % args.save_every == 0 or step in (args.steps, args.stop_after):
                        save(step, stats)
                        if cell or args.verify_resume:
                            (args.output / f"step-{step}.json").write_text(json.dumps(stats, allow_nan=False) + "\n")
                loss_window.zero_()
                updates = 0
            if step == args.stop_after:
                dist.barrier()
                return
            if step == args.steps:
                break
        epoch += 1
        skip = 0
    dist.barrier()


def mutual_information(a, f):
    # Equivalent to Metric_torch.Hab, with vectorized 8-bit histogram accumulation.
    codes = a.astype(np.int32) * 256 + f
    joint = np.bincount(codes.ravel(), minlength=256**2).reshape(256, 256) / a.size
    independent = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    used = joint > 0
    return (joint[used] * np.log2(joint[used] / independent[used])).sum()


def load_evaluation_model(args, rank):
    if args.checkpoint is not None:
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = build_model(args.variant, args.seed, initialize=False, rec_depth=args.rec_depth,
                            backbone=getattr(args, "backbone", "vits16"))
        if getattr(args, "experiment", None):
            gates.configure(model, args.experiment, args.seed, None, fuser=getattr(args, "r5_fuser", None))
        if getattr(args, "r5_fuser", None):
            from r3_common import read, sha
            meta = read(args.checkpoint.with_suffix(".json"))
            p = meta["protocol"]
            if (p["seed"] != args.seed or p["experiment"] != args.experiment or p.get("r5_fuser") != args.r5_fuser
                    or meta["step"] != p["steps"] or meta["sha256"] != sha(args.checkpoint)):
                raise ValueError("Standalone checkpoint does not match R5 protocol")
        if getattr(args, "r3_loss", None):
            from r3_common import read, sha
            meta = read(args.checkpoint.with_suffix(".json"))
            p = meta["protocol"]
            info = r3_setup(args, model, False)
            if (p["seed"] != args.seed or p["experiment"] != args.experiment or
                    any(p["r3"][k] != v for k,v in info.items()) or meta["sha256"] != sha(args.checkpoint)
                    or meta["step"] != p["steps"]):
                raise ValueError("Standalone checkpoint does not match R3 protocol")
        if "layer_mix_logits" in weights:
            model.enable_layer_mix()
        has_skip = "dino_proessor_A.input_skip_conv.conv.weight" in weights
        if getattr(args, "no_input_skip", False) and not has_skip:
            model.remove_input_skip()
        model.load_state_dict(weights, strict=True)
        if getattr(args, "no_input_skip", False) and has_skip:
            model.remove_input_skip()
        return model
    state = torch.load(args.output / "final.pt", map_location="cpu", weights_only=True)
    if state["step"] != args.steps or state["protocol"]["variant"] != args.variant:
        raise ValueError("Evaluation requires the matching final checkpoint.")
    if state["protocol"].get("task", "vif") != args.task:
        raise ValueError("Training and evaluation must use the same task.")
    split_hash = hashlib.sha256(args.split_manifest.read_bytes()).hexdigest() if args.split_manifest else None
    if state["protocol"].get("split_manifest_sha256") != split_hash:
        raise ValueError("Training and evaluation must use the same split manifest.")
    model = build_model(args.variant, args.seed, initialize=False,
                        rec_depth=state["protocol"].get("rec_depth", 2),
                        backbone=state["protocol"].get("backbone", "vits16"))
    if state["protocol"].get("experiment") != getattr(args, "experiment", None):
        raise ValueError("Experiment differs from checkpoint")
    if getattr(args, "experiment", None):
        gates.configure(model, args.experiment, args.seed, None, fuser=getattr(args, "r5_fuser", None))
    if "layer_mix_logits" in state["model"]:
        model.enable_layer_mix()
    if state["protocol"].get("no_input_skip"):
        model.remove_input_skip()
    model.load_state_dict(state["model"])
    inference_checkpoint = args.output / f"{args.steps}_G.pth"
    if rank == 0 and not inference_checkpoint.exists():
        check_disk()
        temporary = inference_checkpoint.with_suffix(".partial")
        torch.save(state["model"], temporary)
        temporary.replace(inference_checkpoint)
    return model


def vif_score(tensors, experiment):
    from Metric_torch import VIF_function
    if not experiment:
        return float(VIF_function(*tensors))
    # Local variances are differences of large terms. H100 TF32 convolutions
    # inflate the reference VIF by ~0.08; scope IEEE mode to this metric only.
    original = torch.backends.cudnn.conv.fp32_precision
    try:
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        return float(VIF_function(*tensors))
    finally:
        torch.backends.cudnn.conv.fp32_precision = original


@torch.inference_mode()
def evaluate(args, device, rank, world, *, model=None, observe=None):
    from Metric_torch import CC_function, EN_function, Qabf_function, Qy_function, SCD_function

    if model is None:
        model = load_evaluation_model(args, rank)
    model.eval().to(device)
    if args.test_data is None:
        test_set = dataset("test", split_manifest=args.split_manifest, task=args.task)
        pairs = (test_set[i] for i in range(rank, len(test_set), world))
    else:
        paths = list(paired_test_paths(args.test_data).values())[rank::world]
        pairs = map(load_external_pair, paths)
    image_dir = args.output / "fused"
    image_dir.mkdir(exist_ok=True)
    rows = []
    start = perf_counter()
    for pair in pairs:
        check_disk()
        if args.cuda_memory_fraction is not None:
            torch.cuda.empty_cache()
        a, b = (pair[key][None].to(device) for key in ("A", "B"))
        if a.shape != b.shape:
            raise ValueError(f"Size mismatch between test pair {pair['A_path']} and {pair['B_path']}")
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            fused = gates.predict(model, a, b)
        torch.cuda.synchronize(device)
        inference_seconds = perf_counter() - tick
        if not fused.isfinite().all():
            raise FloatingPointError(f"Non-finite image produced for {pair['A_path']}")
        picture = Image.fromarray(
            fused[0].float().clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        )
        name = Path(pair["A_path"]).stem
        with Image.open(pair["A_path"]) as source_a, Image.open(pair["B_path"]) as source_b:
            a_gray = np.asarray(source_a.convert("L"))
            gray_picture = picture.convert("L")
            if args.task == "pet-mri":
                b_y, cb, cr = source_b.convert("YCbCr").split()
                b_gray = np.asarray(b_y)
                picture = Image.merge("YCbCr", (gray_picture, cb, cr)).convert("RGB")
            else:
                b_gray = np.asarray(source_b.convert("L"))
        picture.save(image_dir / (name + ".png"))
        if observe is not None:
            observe(name, a, b, picture)
        out = np.asarray(gray_picture)
        tensors = [torch.tensor(pixels, device=device, dtype=torch.float32) for pixels in (a_gray, b_gray, out)]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = dict(
                MI=float(mutual_information(a_gray, out) + mutual_information(b_gray, out)),
                VIF=vif_score(tensors, getattr(args, "experiment", None)),
                Qabf=float(Qabf_function(*(x.astype(np.float64) for x in (a_gray, b_gray, out)))),
                Qy=float(Qy_function(*tensors)),
            )
            if args.task == "pet-mri":
                scores.update(
                    CC=float(CC_function(*tensors)),
                    EN=float(EN_function(tensors[-1])),
                    SCD=float(SCD_function(*tensors)),
                )
        if not all(map(math.isfinite, scores.values())):
            raise FloatingPointError(f"Non-finite metric for {name}: {scores}")
        rows.append(dict(id=name, height=out.shape[0], width=out.shape[1], inference_seconds=inference_seconds, **scores))
        if len(rows) == 1 or len(rows) % 15 == 0:
            print(f"EVAL {args.variant} rank={rank} images={len(rows)} seconds={perf_counter() - start:.1f}", flush=True)
    with (args.output / f"metrics-rank{rank}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / f"eval-rank{rank}.json").write_text(json.dumps(dict(
        images=len(rows), seconds=perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated(device) / 1024**2,
    )) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--experiment", choices=gates.NAMES)
    parser.add_argument("--r5-fuser", choices=("FZ", "F0", "F1", "F2", "F3", "F5"))
    from r3_loss import EXTRAS
    parser.add_argument("--r3-loss", choices=("L0", "Lconf", "VIS", "IR"))
    parser.add_argument("--r3-token-mode", choices=("native", "imagenet"), default="native")
    parser.add_argument("--r3-extra", choices=EXTRAS, default="none")
    parser.add_argument("--r3-adapter", type=Path)
    parser.add_argument("--semantic-route", choices=MODES)
    parser.add_argument("--conflict-route", choices=MODES)
    parser.add_argument("--stop-after", type=int, help="Save and stop early without changing the LR schedule")
    parser.add_argument("--verify-resume", action="store_true", help="Verify standalone G and record resume evidence")
    parser.add_argument("--gate-lr", type=float, default=2e-4)
    parser.add_argument("--task", choices=("vif", "pet-mri"), default="vif")
    parser.add_argument("--variant", choices=("original", "joint"), required=True)
    parser.add_argument("--backbone", choices=tuple(BACKBONE_WEIGHTS), default="vits16")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="In test mode, evaluate a standalone G state_dict.")
    parser.add_argument("--test-data", type=Path, help="External IVIF directory containing paired ir/ and vi/ images.")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--split-manifest", type=Path, help="Fixed train and test image IDs.")
    parser.add_argument("--rec-depth", type=int, choices=(2, 4), default=2)
    parser.add_argument("--checkpoint-reconstruction", action="store_true")
    parser.add_argument("--optimization", choices=("joint", "bilevel"), default="joint")
    parser.add_argument("--inner-lr", type=float, default=4e-4)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize original bilevel fine-tuning from G weights.")
    parser.add_argument("--outer-lr", type=float, default=2e-4)
    parser.add_argument("--lr-final-multiplier", type=float, default=0.1)
    parser.add_argument("--layer-mix", action="store_true")
    parser.add_argument("--no-input-skip", action="store_true",
                        help="Remove both raw-input adapter skips in the original model.")
    parser.add_argument("--layer-mix-lr", type=float, default=2e-4)
    parser.add_argument("--reward-checkpoint", type=Path)
    parser.add_argument("--reward-weight", type=float, default=0.0)
    parser.add_argument("--snapshot-steps", type=int, nargs="*", default=[])
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=500, choices=(100, 500, 1000))
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.r5_fuser and (args.experiment not in ("E2", "Aref") or args.r3_token_mode != "native"
                          or args.r3_extra != "none" or args.semantic_route or args.conflict_route
                          or (args.experiment == "Aref" and args.r3_loss not in ("L0", "VIS"))):
        parser.error("R5 fusers require E2 or native Aref with L0/VIS")
    if args.experiment == "E0ftVIS" and (args.r3_loss, args.r3_token_mode, args.r3_extra) != ("VIS", "native", "none"):
        parser.error("E0ftVIS requires native VIS supervision without extra branches")
    if args.r3_loss:
        if args.experiment not in ("E0ftVIS","Aref","A00","A01","A10","A11","A1R") or (args.mode=="test" and not args.checkpoint):
            parser.error("R3 requires a base architecture and standalone G for testing")
        if args.mode=="train" and (args.r3_extra in ("matched","scrambled")) != bool(args.r3_adapter):
            parser.error("P2 training requires the corresponding frozen adapter")
    elif args.r3_extra!="none" or args.r3_token_mode!="native" or args.r3_adapter:
        parser.error("Pass --r3-loss with R3 options")
    if args.semantic_route or args.conflict_route:
        if not (args.semantic_route and args.conflict_route):
            parser.error("Pass --semantic-route and --conflict-route together")
        selected = experiment_for(args.semantic_route, args.conflict_route)
        if args.experiment and args.experiment != selected:
            parser.error(f"Selected routes require --experiment {selected}")
        args.experiment = selected
    if args.stop_after is not None and not (args.mode == "train" and 0 < args.stop_after < args.steps):
        parser.error("--stop-after must precede the final training step")
    if args.experiment:
        if (args.variant != "original" or args.backbone != "vits16" or args.task != "vif" or
                args.layer_mix or args.no_input_skip or args.reward_checkpoint or args.rec_depth != 4):
            parser.error("Gate experiments require unmodified original ViT-S VIF with --rec-depth 4")
        if args.mode == "train":
            tuning = args.experiment.startswith(("A", "B"))
            tuning = tuning or args.experiment in POLARITY or args.experiment == "E0ftVIS"
            if args.optimization != "bilevel" or tuning != bool(args.init_checkpoint):
                parser.error("Use --optimization bilevel and supply --init-checkpoint only for tuning runs")
            if tuning:
                if not math.isfinite(args.gate_lr) or args.gate_lr <= 0:
                    parser.error("Gate learning rate must be finite and positive")
                args.outer_lr, args.lr_final_multiplier = 2e-5, 1.
                if args.steps >= 500:
                    args.snapshot_steps = sorted(set(args.snapshot_steps + [500]))
    if args.no_input_skip and (args.variant != "original" or
                              (args.mode == "test" and args.checkpoint is None)):
        parser.error("--no-input-skip requires the original variant and, in test mode, --checkpoint.")
    if args.task == "pet-mri" and (args.split_manifest is None or not args.split_manifest.is_file()):
        parser.error("--task pet-mri requires an existing --split-manifest.")
    if args.checkpoint is not None and (args.mode != "test" or not args.checkpoint.is_file()):
        parser.error("--checkpoint must point to an existing G checkpoint and can only be used in test mode.")
    if args.test_data is not None and (args.task != "vif" or args.checkpoint is None or args.split_manifest):
        parser.error("--test-data requires standalone IVIF checkpoint evaluation.")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if args.batch < world or args.batch % world:
        parser.error("The global batch must be divisible by the number of GPUs.")
    if args.patch_size < 16 or args.patch_size % 16 or args.steps < 1:
        parser.error("Use a positive step count and a patch size divisible by 16.")
    if args.optimization == "bilevel" and not (math.isfinite(args.inner_lr) and 0 < args.outer_lr < args.inner_lr):
        parser.error("The bilevel inner learning rate must be finite and greater than the positive outer rate.")
    if args.init_checkpoint is not None and not (args.mode == "train" and args.variant == "original"
            and args.optimization == "bilevel" and args.init_checkpoint.is_file()):
        parser.error("--init-checkpoint requires original bilevel training and an existing G state_dict.")
    if (args.layer_mix or args.outer_lr != 2e-4 or args.lr_final_multiplier != 0.1) and not args.init_checkpoint:
        parser.error("Fine-tuning options require --init-checkpoint.")
    if not (math.isfinite(args.layer_mix_lr) and args.layer_mix_lr > 0 and 0 < args.lr_final_multiplier <= 1):
        parser.error("Expected a positive finite layer-mix rate and a final multiplier in (0, 1].")
    if any(step < 1 or step > args.steps for step in args.snapshot_steps):
        parser.error("Snapshot steps must be within the training run.")
    if args.reward_checkpoint is not None:
        if not (args.mode == "train" and args.variant == "original" and args.optimization == "bilevel"
                and args.task == "vif" and args.reward_checkpoint.is_file()
                and math.isfinite(args.reward_weight) and args.reward_weight > 0):
            parser.error("Reward training requires original VIF bilevel training, a checkpoint and positive weight.")
    elif args.reward_weight != 0:
        parser.error("--reward-weight requires --reward-checkpoint.")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(0)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.cuda_memory_fraction is not None:
        if not 0 < args.cuda_memory_fraction <= 1:
            parser.error("--cuda-memory-fraction must be in (0, 1].")
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
    try:
        (train if args.mode == "train" else evaluate)(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
