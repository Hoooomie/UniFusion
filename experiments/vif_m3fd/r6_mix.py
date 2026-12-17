"""Training-free controls, always starting from the archived quantized RGB."""

import sys, time, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from r6_common import (
    MIX,
    REF,
    R5,
    read,
    sha,
    check,
    work,
    cell,
    pairs,
    save,
    utc,
    history,
    raw,
)
from r6_maps import mix, qmap


def generate(task):
    run, d, k, src, arch, s, g = task
    cv2.setNumThreads(1)
    original = raw(R5, history(cell("B1", s, arch)), d) / "fused" / (k + ".png")
    v = cv2.imread(str(src))[:, :, ::-1]
    q = qmap(v)
    qs = dict(
        g=g,
        i=q.mean(dtype="d"),
        r=q,
        s=np.roll(q, (q.shape[0] // 2, q.shape[1] // 2), (0, 1)),
        x=qmap(v, True),
    )
    f = cv2.imread(str(original))[:, :, ::-1].astype("f") / 255
    v = v.astype("f") / 255
    records = {}
    for arm in MIX:
        file = work(run, cell(arm, s, arch), d) / "fused" / (k + ".png")
        alpha = 1.0 if arm == "Mfull" else (0.25 if arm[2] == "2" else 0.5)
        weight = 1.0 if arm == "Mfull" else qs[arm[1]]
        y, stats = mix(
            f,
            v,
            alpha * np.asarray(weight, dtype="f")[..., None],
            "C" if arm == "Mfull" else arm[-1],
        )
        tmp = file.with_suffix(".partial.png")
        check(
            cv2.imwrite(str(tmp), y[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]), file
        )
        tmp.replace(file)
        records[arm] = dict(id=k, sha256=sha(file), **stats)
    return records


def build(run, workers=12):
    g = read(run / "cache/q/ready.json")["average"]
    with ProcessPoolExecutor(workers) as pool:
        for s in range(3):
            for arch in ["F2", "F4"]:
                for d in ("M3FD", "MSRS"):
                    index = run / "cache/mix" / f"{arch}-{s}-{d}.json"
                    signature = dict(
                        reference=sha(REF / "protocol.json"),
                        q=g,
                        implementation=sha(__file__),
                        maps=sha(Path(__file__).with_name("r6_maps.py")),
                    )
                    if index.exists():
                        check(read(index)["signature"] == signature, index)
                        continue
                    start = time.monotonic()
                    for arm in MIX:
                        (work(run, cell(arm, s, arch), d) / "fused").mkdir(
                            parents=True, exist_ok=True
                        )
                    results = list(
                        pool.map(
                            generate,
                            [
                                (run, d, k, p[1], arch, s, g)
                                for k, p in pairs(d).items()
                            ],
                        )
                    )
                    for arm in MIX:
                        save(
                            work(run, cell(arm, s, arch), d) / "mix.csv",
                            [r[arm] for r in results],
                        )
                    save(
                        index,
                        dict(
                            signature=signature,
                            seconds=time.monotonic() - start,
                            images=len(results) * len(MIX),
                        ),
                    )
                    print(utc(), index, flush=True)
    save(run / "cache/mix/ready.json", dict(n=6 * len(MIX), images=6 * 661 * len(MIX)))


if __name__ == "__main__":
    build(Path(sys.argv[1]), int(sys.argv[2]))
