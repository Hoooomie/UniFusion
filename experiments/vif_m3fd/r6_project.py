"""Sparse dual for the bounded nearest RGB reference. A single signed sweep is insufficient."""

from pathlib import Path
import time, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from r6_maps import atomic
from r6_common import ROOT, SPLIT, read, save, check, sha, utc

Y = np.array([0.299, 0.587, 0.114])


def project(t, A, m):
    t = t.astype("d")

    def cost(l):
        x = np.clip(t + (A.T @ l)[:, None] * Y, 0, 1)
        slack = A @ (x @ Y) - m
        return l @ slack - 0.5 * np.sum((x - t) ** 2), slack

    solution = minimize(
        cost,
        np.zeros(len(m)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * len(m),
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=2000),
    )
    x = np.clip(t + (A.T @ solution.x)[:, None] * Y, 0, 1)
    slack = A @ (x @ Y) - m
    check(
        slack.min() > -1e-5 and abs(solution.x @ slack) < 1e-4,
        (solution.message, slack.min()),
    )
    return x


def exact():
    a = csr_matrix(
        [[1.0, -1.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0], [0.0, 0.0, -1.0, 1.0]]
    )
    t = np.array(
        [[0.02, 0.16, 0.35], [0.5, 0.6, 0.2], [1.0, 1.0, 1.0], [0.7, 0.67, 0.89]]
    )
    target = np.array([0.4, 0.24, 0.5])
    sol = minimize(
        lambda x: 0.5 * ((x - t.ravel()) ** 2).sum(),
        t.ravel(),
        jac=lambda x: x - t.ravel(),
        method="SLSQP",
        bounds=[(0, 1)] * t.size,
        constraints=dict(
            type="ineq", fun=lambda x: a @ (x.reshape(-1, 3) @ Y) - target
        ),
        options={"ftol": 1e-12},
    )
    check(sol.success, sol.message)
    err = float(np.max(abs(project(t, a, target).ravel() - sol.x)))
    check(err < 1e-6, err)
    return err


def solve(item):
    run, k = item
    cv2.setNumThreads(1)
    start = time.monotonic()
    path = run / "cache/proj" / (k + ".npy")
    rel = run / "cache/rel/train" / (k + ".npz")
    if path.with_suffix(".json").exists():
        r = read(path.with_suffix(".json"))
        check(sha(path) == r["sha256"] and r["rel"] == sha(rel), k)
        return r
    with np.load(rel) as src:
        z = dict(src)
    a, b = [
        cv2.imread(str(ROOT / "data/M3FD/train" / d / (k + ".png")))[:, :, ::-1].astype(
            "f"
        )
        / 255
        for d in ("ir", "vi")
    ]
    t = np.maximum(a, b)
    h, w = a.shape[:2]
    idx = np.where(z["kind"] == 0)[0]
    pos = []
    co = []
    cols = []
    floors = []
    for j in idx:
        ix = slice(*z["ptr"][j : j + 2])
        p, c = z["pix"][ix], z["coef"][ix].astype("d")
        i, v = (c @ (img[tuple(q.T)] @ Y) for img, q in [(a, p + z["d"][j]), (b, p)])
        if i * v >= 0 or 255 * min(abs(i), abs(v)) <= 5:
            continue
        pos.extend([len(floors)] * len(c))
        cols.extend(p[:, 0] * w + p[:, 1])
        co.extend(np.sign(v) * c)
        floors.append(min(abs(i), abs(v)))
    v = 0.0
    hue = 0.0
    target = t.copy()
    if floors:
        selected, ix = np.unique(cols, return_inverse=True)
        mat = csr_matrix((co, (pos, ix)), shape=(len(floors), len(selected)))
        x = project(t.reshape(-1, 3)[selected], mat, np.array(floors))
        target.reshape(-1, 3)[selected] = x
        v = max(0.0, float(np.max(floors - mat @ (x @ Y))))
        delta = x - t.reshape(-1, 3)[selected]
        hue = float(abs(delta - (delta @ Y)[:, None]).mean())
    atomic(path, target)
    row = dict(
        id=k,
        n=len(floors),
        violation=v,
        mae=float(abs(target - t).mean()),
        vis_mae=float(abs(target - b).mean()),
        hue=hue,
        halo=float(np.mean(np.abs(cv2.Laplacian(target - t, -1)))),
        seconds=time.monotonic() - start,
        sha256=sha(path),
        rel=sha(rel),
    )
    save(path.with_suffix(".json"), row)
    return row


def build(run):
    err = exact()
    start = time.monotonic()
    with ProcessPoolExecutor(10) as pool:
        results = list(
            pool.map(solve, [(run, k) for k in read(SPLIT)["train"]], chunksize=3)
        )
    base = run / "cache/proj"
    save(base / "index.csv", results)
    save(
        base / "ready.json",
        dict(
            small_abs_error=err,
            max_violation=max(x["violation"] for x in results),
            seconds=time.monotonic() - start,
            index=sha(base / "index.csv"),
        ),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
