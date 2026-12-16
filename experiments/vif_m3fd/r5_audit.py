"""Audit all model/seed joins, raw measurements and reported effects."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from r3_common import MSRS, ROOT, check, read, rows, save, sha
from r4_audit import assert_close, direct_ap, direct_seg, verify_images
from r4_data import QUALITY, R3, SIZES, indexed, pairs
from r4_stats import DETECTORS
from r5_archive import check_replay, independent_qy, quality_path
from r5_checks import initialization, smoke
from r5_data import (
    cells,
    checkpoint,
    folder,
    old,
    predictions,
    raw,
    split,
    work,
)
from r5_stats import FIELDS, contrasts, summary
from run_r5 import tasks, validate


def verify_jobs(run, stage):
    jobs = tasks(stage)
    for key, j in jobs.items():
        m = read(run / "done" / (key + ".json"))
        check(m["status"] == "done" and validate(run, j) == m["sha256"], key)
    return len(jobs)


def evidence(run, stage):
    paths = [run / "preflight.json"]
    for c in cells(stage):
        paths.extend(quality_path(run, c, d) for d in SIZES)
        paths.extend(predictions(run, c, d) for d in (*DETECTORS, "LRASPP"))
        paths.extend([folder(run, c) / "protocol.json", work(run, c) / "costs.json"])
        if old(c):
            paths.append(run / "regression" / (c + ".json"))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def tables_check(t, stage):
    n = len(cells(stage))
    effects = list(contrasts(stage))
    counts = {
        "fusion": 4 * n,
        "detection": 2 * n,
        "segmentation": n,
        "costs": n,
        "coverage": 8 * n,
        "by_seed": 87 * n // 3,
        "paired": 80 * len(effects) * 4,
        "cost_deltas": len(FIELDS["costs"]) * len(effects),
        "qy_correction": 4 * n,
    }
    for name, size in counts.items():
        check(len(t[name]) == size, (name, len(t[name]), size))
    points = {}
    for name, fields in FIELDS.items():
        for r in t[name]:
            for k in fields:
                key = (r["dataset"], r["probe"], k, r["model"], int(r["seed"]))
                check(key not in points and np.isfinite(float(r[k])), key)
                points[key] = float(r[k])
    arrays = {}
    for r in t["by_seed"]:
        key = (r["dataset"], r["probe"], r["metric"], r["model"])
        check(key not in arrays, key)
        arrays[key] = np.array([points[(*key, s)] for s in range(3)])
        assert_close(r, summary(arrays[key]))
    coefs = {(kind, name, l): x for kind, name, l, x in effects}
    costs = set()
    for r in t["cost_deltas"]:
        key = (r["dataset"], r["probe"], r["metric"])
        cmp = (r["kind"], r["contrast"], r["condition"])
        check(key[:2] == ("1024x768", "cost") and (key, cmp) not in costs, key)
        costs.add((key, cmp))
        assert_close(r, summary(sum(w * arrays[(*key, m)] for m, w in coefs[cmp].items())))
    seen = set()
    for r in t["paired"]:
        key = (r["dataset"], r["probe"], r["metric"])
        cmp = (r["kind"], r["contrast"], r["condition"])
        label = str(r["seed"])
        k = (*key, *cmp, label)
        check(k not in seen and int(r["n_images"]) == SIZES[key[0]], k)
        seen.add(k)
        scale = 1 if key[1] == "image" else 100
        check(r["unit"] == ("pp" if scale == 100 else "raw"), k)
        v = sum(w * arrays[(*key, m)] for m, w in coefs[cmp].items()) * scale
        assert_close(
            r,
            {
                "delta": v.mean() if label == "mean" else v[int(label)],
                "seed_std": v.std(ddof=1),
                "seed_min": v.min(),
                "seed_max": v.max(),
            },
        )
        check(
            int(r["valid_draws"]) == int(r["draws"]) == 5000
            and -np.inf < float(r["ci_low"]) <= float(r["ci_high"]) < np.inf,
            k,
        )
    return counts


def audit(run, stage, rep):
    meta = read(rep / "protocol.json")
    check(meta["evidence"] == evidence(run, stage), "evidence")
    for f, h in meta["files"].items():
        check(sha(rep / f) == h, f)
    t = {
        k: rows(rep / (k + ".csv"))
        for k in (*FIELDS, "by_seed", "paired", "cost_deltas", "coverage", "qy_correction")
    }
    counts = tables_check(t, stage)
    corrections = {(r["cell"], r["dataset"]): r for r in t["qy_correction"]}

    def find(table, c, ds, probe):
        (result,) = [
            r
            for r in t[table]
            if f"s{r['seed']}-{r['model']}" == c and r["dataset"] == ds and r["probe"] == probe
        ]
        return result

    truth = {}
    for k in pairs("MSRS"):
        with Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")) as im:
            gt = np.asarray(im)
        truth[k] = {"person": int((gt == 2).sum()), "car": int((gt == 1).sum())}
    src = read(R3 / "inputs/sources.json")
    total = 0
    replay = []
    qy_errors = []
    ops = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for c in cells(stage):
            s, a, l = split(c)
            f = folder(run, c)
            p = read(f / "protocol.json")
            digest = checkpoint(run, c)
            check(digest == meta["checkpoints"][c]["sha256"] == sha(f / "2000_G.pth"), c)
            other = read(folder(run, f"s{s}-{a}-L0") / "protocol.json")
            for k in ("init_checkpoint_sha256", "frozen_sha256", "shared_sha256", "vit_sha256"):
                check(p[k] == other[k], (c, k))
            if not old(c) and l == "VIS":
                check(read(f / "step-2000.json")["contrast"] > 0, c)
            if old(c):
                replay.extend(check_replay(run, c))
            cost = read(work(run, c) / "costs.json")
            check(
                cost["operators"] == ops.setdefault(a, cost["operators"])
                and sum(ops[a].values()) == cost["flops"]
                and cost["shape"] == [1, 3, 768, 1024]
                and cost["samples"] == 100
                and cost["warmup"] == 20
                and cost["precision"] == "bf16"
                and 0 < cost["median_ms"] <= cost["p95_ms"]
                and cost["fusion"] <= cost["active"] < cost["parameters"]
                and cost["peak_mib"] > 0,
                c,
            )
            assert_close(
                find("costs", c, "1024x768", "cost"),
                {k: cost["flops"] / 1e9 if k == "GFLOPs" else cost[k] for k in FIELDS["costs"]},
            )
            for d, n in SIZES.items():
                records = indexed(quality_path(run, c, d), pairs(d), (*QUALITY, "Qy_legacy"))
                updated = np.array([float(r["Qy"]) for r in records.values()])
                legacy = np.array([float(r["Qy_legacy"]) for r in records.values()])
                assert_close(
                    corrections[c, d],
                    {
                        "Qy": updated.mean(),
                        "Qy_legacy": legacy.mean(),
                        "n_images": n,
                        "delta": (updated - legacy).mean(),
                        "mean_abs_delta": np.abs(updated - legacy).mean(),
                    },
                )
                fused = raw(run, c, d) / "fused"
                key = list(records)[len(records) // 2]
                ref = independent_qy((*pairs(d)[key], fused / (key + ".png")))
                error = abs(ref - float(records[key]["Qy"]))
                check(error < 1e-7, ("Qy", c, d, key, error))
                qy_errors.append(error)
                list(
                    pool.map(
                        verify_images,
                        ((paths, fused / (k + ".png"), records[k]) for k, paths in pairs(d).items()),
                    )
                )
                assert_close(
                    find("fusion", c, d, "image"),
                    {k: np.mean([float(r[k]) for r in records.values()]) for k in QUALITY},
                )
                total += n
            for det in DETECTORS:
                assert_close(
                    find("detection", c, "M3FD", det),
                    direct_ap(read(predictions(run, c, det)), src, list(pairs("M3FD"))),
                )
            seg = indexed(predictions(run, c, "LRASPP"), pairs("MSRS"))
            assert_close(find("segmentation", c, "MSRS", "LRASPP"), direct_seg(seg, truth))
    recovery = {}
    for j in tasks(stage).values():
        if j["kind"] == "verify":
            _, arch, loss = split(j["cell"])
            recovery[arch + "-" + loss] = smoke(run / "smoke" / arch / loss, persist=False)
    result = {
        "status": "passed",
        "jobs": verify_jobs(run, stage),
        "tables": counts,
        "images": total,
        "quality_values": total * 15,
        "corrected_qy": total,
        "independent_qy_checks": len(qy_errors),
        "max_qy_error": max(qy_errors),
        "recomputed_ap": counts["detection"],
        "recomputed_segmentation": counts["segmentation"],
        "operators": ops,
        "resume_checks": recovery,
        "parent_initialization": initialization(run) if stage != "control" else {},
        "replayed_images": len(replay),
        "replay_max_error": max(replay, default=None),
        "matched_r4": sum(int(r["matched"]) for r in t["coverage"]),
        "max_r4_error": max(float(r["max_abs_error"] or 0) for r in t["coverage"]),
    }
    save(rep / "audit.json", result)
    print(result, flush=True)
