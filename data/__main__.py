"""List available local assets and validate paired image IDs without importing PyTorch."""

import json

from utils import paths


def paired_ids(folder, bands):
    paired = None
    for band in bands:
        files = [
            p.stem
            for p in (folder / band).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"} and p.is_file()
        ]
        ids = set(files)
        if not ids or len(ids) != len(files):
            raise ValueError(f"{folder / band} 没有图像或存在重名 ID")
        if paired is not None and paired != ids:
            raise ValueError(f"{folder / band} 的图像 ID 不匹配，示例 {sorted(paired ^ ids)[:3]}")
        paired = ids
    return paired


def main():
    errors = []
    m3fd = {}
    for rel, bands in (
        ("M3FD/train", ("ir", "vi")),
        ("M3FD/test", ("ir", "vi")),
        ("MSRS/test", ("ir", "vi", "Segmentation_labels")),
        ("PET-MRI/train", ("MRI", "PET")),
        ("PET-MRI/test", ("MRI", "PET")),
        ("MEFB/train", ("under", "over")),
        ("MEFB/test", ("under", "over")),
        ("MFIF/train", ("A_Y", "B_Y")),
        ("MFIF/test", ("A_Y", "B_Y")),
        ("MIF/train", ("A", "B")),
        ("MIF/test", ("A", "B")),
        ("benchmarks/external-grid-s0", ("ir", "vi")),
        ("benchmarks/transfer-grid-s0", ("a", "b")),
    ):
        folder = paths.DATA / rel
        if not folder.exists() and not folder.is_symlink():
            continue
        try:
            ids = paired_ids(folder, bands)
            print(f"{rel:32} {len(ids):5} 对")
            if folder.parent == paths.M3FD:
                m3fd[folder.name] = ids
        except (OSError, ValueError) as exc:
            errors.append(str(exc))

    manifest = paths.M3FD / "split.json"
    if manifest.is_file():
        split = json.loads(manifest.read_text())
        for name in ("train", "test"):
            if sorted(m3fd.get(name, ())) != split[name]:
                errors.append(f"M3FD/{name} 与 split.json 不一致")
    if m3fd.get("train", set()) & m3fd.get("test", set()):
        errors.append("M3FD 训练和测试 ID 重叠")

    for directory, pattern in ((paths.ARCHIVES, "*.zip"), (paths.WEIGHTS, "**/*.pth")):
        for file in sorted(directory.glob(pattern)):
            print(file.relative_to(paths.ROOT))
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
