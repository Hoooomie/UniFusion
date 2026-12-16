"""Fetch the full M3FD training partition and pair it with the official test set."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets


ROOT = assets.ROOT
MIRROR = "https://huggingface.co/datasets/junyinz/M3FD/resolve/18ba4d2f1bf00e8c8248e4e9de1c21b6ead1e72e/M3FD.zip?download=true"
MIRROR_SIZE = 6_328_099_404
TEST_SOURCE = "https://drive.usercontent.google.com/download?id=1pjdhjVTpOsj2qMBVIRpLOLA7UWIuHt0P&export=download&confirm=t"
MIN_FREE = 30 * 1024**3


def require_space(extra=0):
    if shutil.disk_usage(ROOT).free < MIN_FREE + extra:
        raise RuntimeError("UniFusion is below the disk-space reserve. Stop writing.")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha256(file)


def sha256(file):
    hasher = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024**2), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def download_mirror(path):
    if path.is_file():
        return
    require_space(2 * MIRROR_SIZE)
    part = path.with_suffix(".part")
    parts_dir = part.with_suffix(".chunks")
    parts_dir.mkdir(exist_ok=True)
    with part.open("a+b") as output:
        output.truncate(MIRROR_SIZE)

    def download(start):
        marker = parts_dir / str(start)
        if marker.exists():
            return
        require_space()
        end = min(start + 64 * 1024**2, MIRROR_SIZE) - 1
        request = Request(MIRROR, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=35) as response, part.open("r+b") as target:
                    expected = f"bytes {start}-{end}/{MIRROR_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise IOError(f"unexpected HTTP range for {start}: {response.status} {response.headers.get('Content-Range')}")
                    target.seek(start)
                    shutil.copyfileobj(response, target, 1024**2)
                    if target.tell() != end + 1:
                        raise IOError(f"incomplete download at {start}")
                marker.touch()
                return
            except OSError:
                if attempt == 3:
                    raise
                sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, start) for start in range(0, MIRROR_SIZE, 64 * 1024**2)]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 10 == 0 or index == len(futures):
                print(f"Training archive: {index}/{len(futures)} chunks", flush=True)
    part.replace(path)
    shutil.rmtree(parts_dir)


def list_images(archive, groups):
    streams = {"ir": {}, "vi": {}}
    for name in archive.namelist():
        path = Path(name)
        stream = groups.get(path.parent.name.lower())
        if stream and path.suffix.lower() == ".png":
            if path.stem in streams[stream]:
                raise ValueError(f"Duplicate {stream} image with id {path.stem}")
            streams[stream][path.stem] = name
    if streams["ir"].keys() != streams["vi"].keys():
        raise ValueError("The archive does not contain matched infrared/visible filenames.")
    return streams


def extract(archive, streams, ids, root, excluded=None):
    for stream in ("ir", "vi"):
        (root / stream).mkdir(parents=True, exist_ok=True)
    hashes = set()
    kept = []
    duplicates = []
    for index, image_id in enumerate(ids):
        if index % 100 == 0:
            require_space()
        pair = {stream: archive.read(entries[image_id]) for stream, entries in streams.items()}
        pair_hashes = {hashlib.sha256(image).hexdigest() for image in pair.values()}
        if excluded is not None and pair_hashes & excluded:
            duplicates.append(image_id)
            continue
        for stream, image in pair.items():
            (root / stream / (image_id + ".png")).write_bytes(image)
        kept.append(image_id)
        hashes.update(pair_hashes)
        if (index + 1) % 500 == 0:
            print(f"{root.name}: {index + 1}/{len(ids)} pairs checked", flush=True)
    return kept, hashes, duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-archive", type=Path, default=assets.ARCHIVES / "M3FD_Fusion.zip")
    parser.add_argument("--staging", type=Path, help="Override the data/archives mirror cache")
    args = parser.parse_args()
    output = assets.M3FD
    if (output / "split.json").is_file():
        print(f"Existing checked split: {output / 'split.json'}")
        return
    if not args.test_archive.is_file():
        parser.error(f"Missing official test archive: {args.test_archive}. Set --test-archive.")
    mirror_path = args.staging / "M3FD_mirror.zip" if args.staging else assets.archive("M3FD_mirror.zip")
    mirror_path.parent.mkdir(parents=True, exist_ok=True)
    download_mirror(mirror_path)
    with ZipFile(args.test_archive) as archive:
        streams = list_images(archive, {"ir": "ir", "vis": "vi"})
        assert len(streams["ir"]) == 300
        test_ids, test_hashes, _ = extract(archive, streams, sorted(streams["ir"]), output / "test")
    with ZipFile(mirror_path) as archive:
        streams = list_images(archive, {"traina": "vi", "testa": "vi", "trainb": "ir", "testb": "ir"})
        assert len(streams["ir"]) == 4200 and set(test_ids) <= streams["ir"].keys()
        for stream, image_id in (("ir", test_ids[0]), ("vi", test_ids[0])):
            assert archive.read(streams[stream][image_id]) == (output / "test" / stream / (image_id + ".png")).read_bytes()
        candidates = sorted(streams["ir"].keys() - set(test_ids))
        train_ids, _, excluded = extract(archive, streams, candidates, output / "train", excluded=test_hashes)
    manifest = {
        "training_archive": MIRROR,
        "training_archive_sha256": digest(mirror_path),
        "official_test_archive": TEST_SOURCE,
        "official_test_archive_sha256": digest(args.test_archive),
        "train": train_ids,
        "test": test_ids,
        "excluded_train_ids_with_identical_test_images": excluded,
    }
    tmp = output / "split.json.partial"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output / "split.json")
    print(f"Verified {len(train_ids)} training pairs and {len(test_ids)} official test pairs; {len(excluded)} exact-duplicate pairs excluded.", flush=True)


if __name__ == "__main__":
    main()
