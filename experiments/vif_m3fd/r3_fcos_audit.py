"""Independent CPU check of the second detector on round-two PNGs only."""

import numpy as np
import torch
from gate_detection import ap_samples, matched_by_class
from gate_stats import SUBSETS, bootstrap
from r3_common import POL, Path, check, read, save, sha, sys
from r3_eval import detect
from r3_report import samples


@torch.inference_mode()
def audit(run, rep):
    values = {}
    outputs = []
    src = read(run / "inputs/sources.json")
    for name in ("A11-Base-VIS-Ldir", "A11-Base-Lconf"):
        path = run / "smoke/fcos-cpu" / name
        path.mkdir(parents=True, exist_ok=True)
        old = POL / "eval" / name
        info = read(old / "complete.json")
        check(sha(info["checkpoint"]) == info["sha256"], "historical G")
        if not (path / "fused").exists():
            (path / "fused").symlink_to(old / "M3FD/fused", target_is_directory=True)
        if not (path / "predictions-fcos.json").is_file():
            detect(run, path, True, "cpu")
        pred = read(path / "predictions-fcos.json")
        for subset, ids in SUBSETS.items():
            ix, mat, hits = matched_by_class(pred, src, ids)["People"]
            v = ap_samples(ix, mat[:, 0], np.array(list(map(len, hits))), bootstrap(ids))
            outputs.append(dict(model=name, subset=subset, n=len(ids), unit="fraction", **samples(v)))
            if subset in values:
                outputs.append(
                    dict(
                        model="VIS minus Lconf",
                        subset=subset,
                        n=len(ids),
                        unit="pp",
                        **samples(100 * (values[subset] - v)),
                    )
                )
            values[subset] = v
        print(name, outputs[-1], flush=True)
    save(rep / "historical-fcos-cpu.csv", outputs)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
