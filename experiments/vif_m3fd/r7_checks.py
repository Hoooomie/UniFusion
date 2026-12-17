"""Offline provenance checks and real two-rank loss regressions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib, sys, subprocess
import numpy as np
from r6_common import (
    HERE,
    ROOT,
    PY,
    SPLIT,
    R3,
    read,
    rows,
    sha,
    check,
    save,
    init_g,
    verify_inputs,
    weights,
    pairs,
    SIZES,
    utc,
)
from r7_common import OLD, REF, DOC, MATRIX, matrix, transfer_refs


def preflight(run):
    from r6_stats import bootstrap, clustered, subsets

    sys.path.insert(0, str(DOC))
    import plan

    plan.check_inputs(plan.matrix(), None)
    check(rows(MATRIX) == plan.matrix(), "matrix drift")
    m = read(REF / "manifest.json")
    p = read(REF / "protocol.json")
    missing = {}

    def verify(name, fn):
        try:
            return fn()
        except (ValueError, KeyError, OSError, AssertionError) as e:
            missing[name] = repr(e)

    parents = {}
    for x in list(matrix().values()) + transfer_refs():
        if not x.source_cell:
            continue
        c = x.source_cell
        if x.reference not in parents:
            parents[x.reference] = verify(
                "parent-" + x.reference,
                lambda: (
                    plan.verify(
                        init_g(x.reference), m["targets"][x.reference]["parent"]
                    )
                    or sha(init_g(x.reference))
                ),
            )

        def archive():
            for f in ["summary.json", "stats.npz"]:
                k = f"cells/{c}/{f}"
                plan.verify(OLD / k, p["evidence"][k])
            folder = OLD / "cells" / c
            summary = read(folder / "summary.json")
            check(
                summary["cell"] == c and summary["sha256"] == sha(folder / "stats.npz"),
                c,
            )
            with np.load(folder / "stats.npz", allow_pickle=False) as z:
                check(
                    set(z.files) == set(summary["metrics"])
                    and all(
                        v.shape == (5001,)
                        and np.isfinite(v[0])
                        and v[0] == summary["metrics"][k]
                        for k, v in z.items()
                    ),
                    c,
                )

        verify(c, archive)
    inputs = verify("inputs", verify_inputs)
    verify("iqa", lambda: weights(fetch=False))
    rel = OLD / "cache/rel"

    def relations():
        check(
            sha(rel / "ready.json") == p["files"]["cache_rel_ready.json"]
            and sha(rel / "index.csv") == read(rel / "ready.json")["index"],
            rel,
        )

        def checkrow(r):
            d, k = r["group"], r["id"]
            if d == "dev":
                return
            if d == "train":
                paths = [
                    ROOT / "data/M3FD/train" / s / (k + ".png") for s in ["ir", "vi"]
                ]
            else:
                paths = pairs(d)[k]
                check(sha(rel / d / (k + ".npz")) == r["sha256"], k)
            check([sha(f) for f in paths] == [r["ir"], r["vis"]], (d, k))

        data = rows(rel / "index.csv")
        for d in ("M3FD", "MSRS", "train"):
            check(
                sorted(r["id"] for r in data if r["group"] == d)
                == sorted(read(SPLIT)["train"] if d == "train" else pairs(d)),
                d,
            )
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(checkrow, data))

    verify("relationships", relations)
    for name in ("r6_loss.py", "r6_train.py", "r6_stats.py", "r6_eval.py"):
        check(sha(HERE / name) == p["scripts"][name], name)
    groups = subsets(R3)
    groups.update({d: list(pairs(d)) for d in SIZES})
    check(
        groups["M3FD"] == list(groups["M3FD300"])
        and groups["MSRS"] == groups["MSRS361"],
        "order",
    )
    draws = {}
    for name, ids in groups.items():
        for kind, fn in (
            [("image", bootstrap), ("cluster", clustered)]
            if name in ("MSRS", "M3FD")
            else [("image", bootstrap)]
        ):
            draws[name + "/" + kind] = hashlib.sha256(
                (" ".join(ids)).encode() + fn(ids).tobytes()
            ).hexdigest()
    manifest = dict(
        head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        matrix=sha(MATRIX),
        split=sha(SPLIT),
        r6=sha(REF / "protocol.json"),
        parents=parents,
        draws=draws,
        inputs=inputs,
        statistics={
            f: sha(HERE / f)
            for f in [
                "gate_stats.py",
                "gate_detection.py",
                "r4_stats.py",
                "r3_stats.py",
                "r6_stats.py",
            ]
        },
    )
    if run:
        run.mkdir(parents=True, exist_ok=True)
        if (run / "manifest.json").exists():
            check(read(run / "manifest.json") == manifest, "manifest drift")
        else:
            save(run / "manifest.json", manifest)
            save(
                run / "environment.json",
                dict(
                    started=utc(),
                    python=PY,
                    numpy=np.__version__,
                    gpu=subprocess.check_output(["nvidia-smi", "-L"], text=True),
                    examples=read(R3 / "inputs/example_ids.json"),
                ),
            )
        save(run / "missing.json", missing)
    print(
        "R7 preflight",
        len(parents),
        "parents, 30 historical cells, issues",
        missing,
        flush=True,
    )
    return missing


def regression(run, rank):
    import torch, compare
    from r6_train import make_model, batches, gradient, params
    from r6_loss import loss, reduce, world, weight_map
    from r3_loss import objective
    from r7_loss import terms

    model = make_model("R6-F2-B1-s0").cuda().train()
    ps = params(model)
    fn = compare.fusion_loss_vif_rec().cuda()
    a, b, _ = next(batches(run, "B1", 0, rank, 0))
    side = torch.full_like(a[:2], 0.2)
    side[..., 64:] = 0.8
    flat = torch.full_like(side, 0.35)
    cases = dict(
        real=(a, b),
        single=(flat, side),
        opposed=(1 - side, side),
        weak=(1 - side * 0.01, side * 0.01),
        constant=(flat, flat),
        one_empty=(flat if rank == 0 else 1 - side, side),
        both_empty=(flat, 1 - flat),
    )
    configs = {
        x.source_cell.split("-")[2]: x
        for x in matrix().values()
        if x.source_cell and x.seed == 0
    }
    results = []
    for label, (a, b) in cases.items():
        a, b = a.cuda(), b.cuda()
        f = model(a, b, stage="predict").float()
        for arm, x in configs.items():
            new, z, c, factor, h = terms(fn, a, b, f, x, True)
            if arm in ("B0", "B1"):
                _, g, i, s = fn.fusion_terms(a, b, f)
                old = (
                    i,
                    g,
                    s,
                    objective(
                        a, b, f, "L0" if arm == "B0" else "VIS", distributed=True
                    )[0],
                )
            else:
                old = loss(fn, a, b, f, arm, {})[0]
            for term, (u, v) in enumerate(zip(new, old)):
                errors = []
                for left, right in [
                    (u, v),
                    (gradient(u, [f]), gradient(v, [f])),
                    (
                        reduce(gradient(u, ps)) / world(),
                        reduce(gradient(v, ps)) / world(),
                    ),
                ]:
                    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
                    errors.append((left - right).abs().max().item())
                results.append(
                    dict(
                        case=label,
                        arm=arm,
                        term=term,
                        loss=errors[0],
                        output=errors[1],
                        parameters=errors[2],
                    )
                )
        check(0 <= c.min() and c.max() <= 1 and not c.requires_grad, label)
        for arm in ("C1", "C2", "C3"):
            torch.testing.assert_close(
                weight_map(c, arm).sum((-1, -2)), c.sum((-1, -2))
            )
        base = terms(fn, a, b, f, configs["B1"])[0]
        for mode in ("local", "mean", "shift"):
            torch.testing.assert_close(
                terms(fn, a, b, f, replace(configs["B1"], map=mode))[0], base
            )
        double = terms(fn, a, b, f, configs["D2"])[0]
        torch.testing.assert_close(base[:3], double[:3])
        torch.testing.assert_close(gradient(base[3], [f]) * 2, gradient(double[3], [f]))
        extreme = terms(fn, a, b, f, replace(configs["C3"], beta=1, lambda_vis=0))
        check(
            extreme[3].min() >= 0
            and torch.isfinite(gradient(sum(extreme[0]), [f])).all()
            and not gradient(extreme[0][3], [f]).count_nonzero(),
            label,
        )
        if label == "opposed":
            check(extreme[3].min() == 0, "no saturated conflict")
        if label in ("both_empty", "constant", "weak", "single"):
            check(h == 0 and z[0] == 0, label)
        print("passed", rank, label, flush=True)
    save(run / f"regression-{rank}.csv", results)
