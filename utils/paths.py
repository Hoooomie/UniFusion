"""Shared local assets. Resolve these paths from this checkout, including frozen workers."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVES = DATA / "archives"
M3FD = DATA / "M3FD"
PET_MRI = DATA / "PET-MRI"
MSRS_TEST = DATA / "MSRS/test"
WEIGHTS = ROOT / "weights"
CHECKPOINTS = ROOT / "checkpoints"
CACHE = ROOT / ".experiment-tmp"


def existing_or_default(preferred, legacy):
    """Use an existing legacy asset when upgrading an older checkout."""
    return legacy if not preferred.exists() and legacy.exists() else preferred


def archive(name):
    if name == "M3FD_mirror.zip":
        old = CACHE / name
    elif name == "roadscene.zip":
        old = CACHE / "ivif-extern" / name
    else:
        old = CACHE / "transfer" / name
    return existing_or_default(ARCHIVES / name, old)


DINO_WEIGHTS = {
    model: existing_or_default(WEIGHTS / name, ROOT / name)
    for model, name in {
        "vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        "vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    }.items()
}
LEGACY = existing_or_default(DATA / "legacy", ROOT.parent / "UniFusion_legacy")
LRASPP = existing_or_default(WEIGHTS / "lraspp.pth", CACHE / "transfer/lraspp.pth")
TORCH_HOME = existing_or_default(WEIGHTS / "torch", CACHE / "torch")
FASTER_RCNN = TORCH_HOME / "hub/checkpoints/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"


def prepare_inputs(run, destination):
    """Keep protocol paths relative to the run while storing new input sets under data/."""
    inputs = run / "inputs"
    if inputs.is_symlink() and not inputs.exists():
        raise FileNotFoundError(f"Broken input link: {inputs} -> {inputs.readlink()}")
    if inputs.exists():
        if not inputs.is_dir():
            raise NotADirectoryError(inputs)
        return
    destination.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    inputs.symlink_to(os.path.relpath(destination, run), target_is_directory=True)


def option_path(value):
    """Anchor built-in paths to the checkout, leaving custom paths relative to the caller."""
    p = Path(value).expanduser()
    if len(p.parts) == 4 and p.parts[0] == "data" and p.parts[2] in ("train", "test"):
        _, dataset, split, band = p.parts
        old = ROOT / "Dataset" / (split + "sets") / dataset / band
        return str(existing_or_default(ROOT / p, old))
    if len(p.parts) == 4 and p.parts[:2] in (("Dataset", "trainsets"), ("Dataset", "testsets")):
        _, split, dataset, band = p.parts
        new = DATA / dataset / split.removesuffix("sets") / band
        return str(existing_or_default(ROOT / p, new))
    if p.name == DINO_WEIGHTS["vits16"].name and p.parent in (Path("."), Path("weights")):
        return str(DINO_WEIGHTS["vits16"])
    if p.parts and p.parts[0] in ("data", "weights", "checkpoints", "runs"):
        return str(ROOT / p)
    return str(p)
