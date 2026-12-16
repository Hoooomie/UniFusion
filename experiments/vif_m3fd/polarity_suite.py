"""Queue G-only evaluations, matched reports and conditional independent replications."""

import sys
from itertools import product

from project import paths as assets

from polarity_plan import FIXED, MATRIX, STEPS, TRAIN, interventions
from run_external_grid import RUN as EXTERNAL
from run_external_grid import atomic_json, digest
from run_external_grid import schedule as evaluate
from run_gate import HERE, checkpoint
from run_msrs_grid import WEIGHT_HASH
from run_msrs_grid import RUN as MSRS
from run_polarity import immutable, read_json, schedule, train_command

SIZES = {"M3FD": 300, "MSRS": 361, "external": 300}


def verify_inputs():
    if digest(assets.LRASPP) != WEIGHT_HASH:
        raise ValueError("Unexpected segmentation model")
    for root, size in ((EXTERNAL, 300), (MSRS, 361)):
        inputs = read_json(root / "protocol.json")["inputs"]
        if len(inputs) != size:
            raise ValueError(f"Incomplete inputs at {root}")
        for key, record in inputs.items():
            for band in ("ir", "vi") if root == EXTERNAL else ("ir", "vi", "Segmentation_labels"):
                path = root / record[band] if root == EXTERNAL else root / "inputs" / band / (key + ".png")
                if digest(path) != record[band + "_sha256"]:
                    raise ValueError(f"Input changed: {path}")


def evaluation_plan(run, seed, names):
    plan = {}
    hashes = read_json(run / "jobs.json")["done"]
    for variant in names:
        base = "A11" if variant in FIXED else variant
        if seed == 0 and base not in TRAIN:
            path = checkpoint(base)
            sha = read_json(run / "manifest.json")["checkpoints"][base]
        else:
            path = run / base / f"{STEPS}_G.pth"
            sha = hashes[base]
        if digest(path) != sha:
            raise ValueError(f"Changed weights for {variant}")
        controls = interventions(MATRIX[base]) if base in MATRIX and not seed else ()
        for control in ("normal", *controls):
            name = variant if control == "normal" else f"{variant}__{control}"
            plan[name] = {
                "seed": seed,
                "variant": variant,
                "checkpoint": str(path),
                "sha256": sha,
                "control": control,
                "sets": list(SIZES) if control == "normal" else ["M3FD"],
            }
    return plan


def evaluate_seed(run, lock, maximum, seed, names):
    from polarity_report import report

    root = run / "eval"
    root.mkdir(exist_ok=True)
    plan = evaluation_plan(run, seed, names)
    immutable(root / "plan.json", plan)

    def check(name):
        task = plan[name]
        folder = root / name
        info = read_json(folder / "complete.json")
        if any(info.get(k) != v for k, v in task.items()):
            raise ValueError(f"Evaluation protocol changed for {name}")
        for dataset in task["sets"]:
            proof = read_json(folder / dataset / "verified.json")
            if proof != {"sha256": task["sha256"], "images": SIZES[dataset]}:
                raise ValueError(f"Unverified {dataset} evaluation for {name}")

    def command(name, folder):
        return [sys.executable, "-Bu", str(HERE / "polarity_eval.py"), str(root), name]

    # All formal models first, then test-only controls.
    names = sorted(plan, key=lambda n: plan[n]["control"] != "normal")
    evaluate(root, names, maximum, lock, command, check, marker="complete.json")
    return report(root, seed)


def repeats(passed):
    """Retain all passing experimental settings and their factorial counterparts."""
    names = {"Aref", "A11", "B12", "E0ft"}
    for name in passed:
        cell = MATRIX[name]
        names.add(name)
        if cell.architecture == "E0":
            continue
        for method, ref in product(("Pos", "Sign"), ("VIS", "Auto")):
            pair = f"{cell.architecture}-{method}-{ref}-{cell.loss}"
            if pair in TRAIN:
                names.add(pair)
    return sorted(names)


def replicate(run, lock, maximum, seed, names):
    run.mkdir(exist_ok=True)
    immutable(run / "replication.json", {"seed": seed, "names": names})
    # These parents are trained from scratch. No seed-0 parent is on this path.
    for parents in (True, False):
        order = ("E0", "E2") if parents else names
        base = run / "parents" if parents else run

        def parent(n, parents=parents):
            if parents:
                return None
            return run / "parents" / ("E0" if n == "E0ft" else "E2") / "10000_G.pth"

        def verify(n, folder, smoke, parents=parents):
            p = read_json(folder / "protocol.json")
            end = 20 if smoke else 10000 if parents else STEPS
            stats = read_json(folder / f"step-{end}.json")
            if (
                p["seed"] != seed
                or p["experiment"] != n
                or stats["step"] != end
                or not stats["frozen_verified"]
                or (smoke and (stats["resumed_from"] != 10 or not stats["reload_verified"]))
            ):
                raise ValueError(f"Failed replication checks for {n}")
            if not parents:
                if p["init_checkpoint_sha256"] != digest(parent(n)):
                    raise ValueError(f"Wrong seed parent for {n}")
                if not smoke and not (folder / "500_G.pth").is_file():
                    raise ValueError(f"Missing snapshot for {n}")
                for rank, step in product((0, 1), (1, 20) if smoke else (1, 20, 200)):
                    key = f"batch-{rank}-{step}.sha256"
                    if (folder / key).read_bytes() != (parent(n).parent / key).read_bytes():
                        raise ValueError(f"Crop drift for {n} at {key}")
            return digest(folder / f"{end}_G.pth")

        for smoke in (True, False):
            schedule(
                base / "smoke" if smoke else base,
                order,
                lock,
                maximum,
                lambda n, d, smoke=smoke: train_command(n, d, smoke, parent(n), seed),
                lambda n, d, smoke=smoke: verify(n, d, smoke),
                smoke=smoke,
            )


def evaluate_suite(run, lock, maximum):
    verify_inputs()
    passed = evaluate_seed(run, lock, maximum, 0, ["Aref", *MATRIX, *FIXED])
    extra = repeats(passed) if passed else []
    atomic_json(run / "screening.json", {"passed": passed, "repeat": extra})
    if extra:
        for seed in (1, 2):
            root = run.parent / f"polarity-s{seed}"
            replicate(root, lock, maximum, seed, extra)
            evaluate_seed(root, lock, maximum, seed, extra)
    atomic_json(run / "complete.json", {"seed0": len(TRAIN), "repeats": extra})
