"""Portable checks for the repository layout, without downloads or local datasets."""

import os
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
from project import paths
from run_r3 import PLAN, snapshot

from data.__main__ import paired_ids
from utils import utils_option


def test_options_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for config in (paths.ROOT / "options").glob("train_unifusion*.json"):
        opt = utils_option.parse(str(config))
        assert opt["path"]["task"] == str(paths.ROOT / "runs/unifusion" / opt["task"])
        for phase in ("train", "test"):
            for key in ("dataroot_A", "dataroot_B"):
                folder = Path(opt["datasets"][phase][key])
                assert folder.is_absolute()
                assert folder.parent.name in (phase, phase + "sets")
    assert paths.option_path("custom/train") == "custom/train"
    assert paths.option_path(str(tmp_path)) == str(tmp_path)


def test_legacy_data_paths_preserve_split(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "DATA", tmp_path / "data")
    old = tmp_path / "Dataset/trainsets/M3FD/ir"
    old.mkdir(parents=True)
    assert paths.option_path("data/M3FD/train/ir") == str(old)
    new = tmp_path / "data/M3FD/test/ir"
    assert paths.option_path("data/M3FD/test/ir") == str(new)
    new.mkdir(parents=True)
    assert paths.option_path("Dataset/testsets/M3FD/ir") == str(new)


def test_grid_inputs_preserve_existing_runs(tmp_path):
    run, dest = tmp_path / "runs/grid", tmp_path / "data/grid"
    paths.prepare_inputs(run, dest)
    assert (run / "inputs").samefile(dest)
    assert not Path(os.readlink(run / "inputs")).is_absolute()
    paths.prepare_inputs(run, dest)
    old = tmp_path / "runs/old"
    (old / "inputs").mkdir(parents=True)
    paths.prepare_inputs(old, dest)
    assert not (old / "inputs").is_symlink()


def test_paired_ids_detect_mismatch(tmp_path):
    for band in ("ir", "vi"):
        (tmp_path / band).mkdir()
        (tmp_path / band / "01.png").touch()
    assert paired_ids(tmp_path, ("ir", "vi")) == {"01"}
    (tmp_path / "vi/02.png").touch()
    with pytest.raises(ValueError):
        paired_ids(tmp_path, ("ir", "vi"))


def test_snapshot_contains_backbone_and_loaders_only(tmp_path):
    code, _ = snapshot(tmp_path, "layout")
    try:
        with zipfile.ZipFile(tmp_path / "code/layout.zip") as archive:
            names = archive.namelist()
        assert "models/backbones/dinov3/dinov3/hub/backbones.py" in names
        assert "data/loaders/dataset_wogt.py" in names
        assert "utils/paths.py" in names
        assert (code / PLAN.relative_to(paths.ROOT)).read_bytes() == PLAN.read_bytes()
        assert not any(
            n.startswith(("data/M3FD/", "data/MSRS/", "data/archives/", "weights/")) for n in names
        )
        assert (code / "data/M3FD").is_symlink()
    finally:
        shutil.rmtree(code)


def test_dino_loader_uses_local_source():
    from models.backbones import DINO_REPO, load_dino_backbone
    from models.network_dinov3_joint import load_dino_backbone as legacy_loader

    assert legacy_loader is load_dino_backbone
    before = list(sys.path)
    assert load_dino_backbone().embed_dim == 384
    assert sys.path == before
    assert Path(sys.modules["dinov3"].__file__).is_relative_to(DINO_REPO)
