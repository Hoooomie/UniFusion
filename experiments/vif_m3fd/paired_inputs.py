def paired_test_paths(folder):
    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    paths = []
    for branch in ("ir", "vi"):
        images = [path for path in (folder / branch).iterdir()
                  if path.is_file() and path.suffix.lower() in extensions]
        by_stem = {path.stem: path for path in images}
        if len(images) != len(by_stem):
            raise ValueError(f"Duplicate image IDs in {folder / branch}")
        paths.append(by_stem)
    ir, vi = paths
    if not ir or ir.keys() != vi.keys():
        raise ValueError(f"Infrared and visible image IDs differ in {folder}")
    return {key: (ir[key], vi[key]) for key in sorted(ir)}
