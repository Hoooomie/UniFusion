"""Verify and extract only the official test XMLs from the M3FD ZIP (range reads)."""

import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from urllib.request import Request, urlopen

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets

ROOT = assets.ROOT
URL = "https://drive.usercontent.google.com/download?id=1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI&export=download&confirm=t"
SIZE = 6117900029
LABELS = assets.M3FD / "labels"


def fetch(out, start, end):
    request = Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    with urlopen(request, timeout=90) as response:
        if response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}":
            raise ValueError("Unexpected M3FD archive or unsupported byte range")
        blob = response.read()
        if len(blob) != end - start:
            raise OSError("Short range read")
        out.seek(start)
        out.write(blob)


def main():
    reference = json.loads((ROOT / "reports/m3fd/benchmark/detection/label-manifest.json").read_text())
    LABELS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        # This release stores the XML files first. zipfile also checks each CRC.
        fetch(tmp, SIZE - 4 * 1024**2, SIZE)
        fetch(tmp, 0, 2 * 1024**2)
        with zipfile.ZipFile(tmp) as archive:
            items = {i: archive.read(f"Annotation/{i}.xml") for i in reference["test_ids"]}
    counts = Counter(
        obj.findtext("name").strip() for x in items.values() for obj in ET.fromstring(x).findall("object")
    )
    if counts != reference["object_counts"]:
        raise ValueError(counts)
    for i, content in items.items():
        (LABELS / (i + ".xml")).write_bytes(content)
    hashes = {i: hashlib.sha256(x).hexdigest() for i, x in items.items()}
    (LABELS / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(len(items), counts)


if __name__ == "__main__":
    main()
