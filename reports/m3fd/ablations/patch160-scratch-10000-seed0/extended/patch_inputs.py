import json
from pathlib import Path

output = Path(__file__).resolve().parent
ids = json.loads(Path("experiments/vif_m3fd/splits/m3fd-3690-300.json").read_text())["test"]
sources = {name: {key: Path("data/M3FD/test") / name / f"{key}.png" for key in ids}
           for name in ("ir", "vi")}
candidates = {"patch160": {key: output.parent / "fused" / f"{key}.png" for key in ids}}
for files in (*sources.values(), *candidates.values()):
    if len(files) != 300 or any(not path.is_file() for path in files.values()):
        raise ValueError("Expected all 300 M3FD test images.")
