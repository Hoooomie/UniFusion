"""Paired R5 parents, smoke checks and independent loss branches."""

import subprocess
from pathlib import Path

from r3_common import HERE, OUT, PY, ROOT, SPLIT, check, read, save, sha, utc
from r4_data import CELLS, verify_checkpoint, verify_inputs
from r4_iqa import weights
from r4_train import fingerprints

R4 = OUT.parent / "r4/r4-20261216-01"
REPORT = ROOT / "reports/m3fd/r4" / R4.name
NEW = ("FZ", "F0", "F1", "F5", "F2", "F3")
SHALLOW = ("F0", "F1", "FZ", "F2", "F3", "F4", "F5")
LOSSES = ("L0", "VIS")


def preflight(run):
    p = read(REPORT / "protocol.json")
    check(read(REPORT / "audit.json")["status"] == "passed" and verify_inputs() == p["assets"], "R4 protocol")
    weights()
    for root, group in [(ROOT, "evidence"), (REPORT, "files")]:
        for f, v in p[group].items():
            check(sha(root / f) == v, f)
    for c in CELLS:
        check(verify_checkpoint(R4, c) == p["checkpoints"][c], c)
    data = {"protocol": sha(REPORT / "protocol.json"), "assets": p["assets"]}
    f = run / "preflight.json"
    if f.exists():
        check(read(f) == data, f)
    else:
        save(f, data)


def train_dir(run, seed, arch, loss):
    return run / "train" / f"s{seed}" / arch / loss


def parent(run, seed, arch):
    if arch == "DINO":
        return (OUT / "E0" if not seed else R4 / f"train/s{seed}/E0") / "10000_G.pth"
    return train_dir(run, seed, arch, "parent") / "10000_G.pth"


def command(run, seed, arch, loss, folder, smoke=False, stop=False):
    tune = loss != "parent"
    name = "E0ftVIS" if arch == "DINO" else "Aref" if tune else "E2"
    steps = 20 if smoke else 2000 if tune else 10000
    args = [
        PY,
        "-Bu",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        HERE / "compare.py",
        "train",
        "--variant",
        "original",
        "--optimization",
        "bilevel",
        "--rec-depth",
        4,
        "--batch",
        16,
        "--inner-lr",
        "8e-4",
        "--experiment",
        name,
        "--workers",
        3,
        "--patch-size",
        128,
        "--seed",
        seed,
        "--amp",
        "--split-manifest",
        SPLIT,
        "--save-every",
        500,
        "--verify-resume",
        "--output",
        folder,
        "--steps",
        steps,
    ]
    if arch != "DINO":
        args += ["--r5-fuser", arch]
    if tune:
        args += [
            "--init-checkpoint",
            parent(run, seed, arch),
            "--r3-loss",
            loss,
            "--outer-lr",
            "2e-5",
            "--lr-final-multiplier",
            1,
        ]
    if stop:
        args += ["--stop-after", 10]
    return list(map(str, args))


def execute(run, seed, arch, loss, mode):
    smoke = mode != "train"
    folder = run / "smoke" / arch / loss / mode if smoke else train_dir(run, seed, arch, loss)
    folder.mkdir(parents=True, exist_ok=True)
    tune = loss != "parent"
    if tune:
        g = parent(run, seed, arch)
        if arch == "DINO":
            check(
                loss == "VIS"
                and sha(g) == read(REPORT / "protocol.json")["checkpoints"][f"s{seed}-E0ft"]["parent_sha256"],
                g,
            )
        else:
            check(sha(g) == read(g.parent / "verified.json")["sha256"], g)
    end = 20 if smoke else 2000 if tune else 10000
    for stop in [True, False] if mode == "resume" else [False]:
        if (folder / "final.pt").exists() or stop and (folder / "latest.pt").exists():
            continue
        cmd = command(run, seed, arch, loss, folder, smoke, stop)
        print(utc(), cmd, flush=True)
        with (folder / "train.log").open("a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    p = read(folder / "protocol.json")
    stats = read(folder / f"step-{end}.json")
    check(
        p["seed"] == seed
        and p["steps"] == end
        and p["split_manifest_sha256"] == sha(SPLIT)
        and p["world"] == 2
        and p["batch"] == 16
        and p["rec_depth"] == 4
        and p["patch_size"] == 128
        and p["amp"]
        and stats["step"] == end
        and stats["frozen_verified"],
        folder,
    )
    if tune:
        check(
            p["init_checkpoint_sha256"] == sha(g)
            and p["r3"]["loss"] == loss
            and p["r3"]["extra"] == "none"
            and p["outer_lr"] == 2e-5
            and p["lr_final_multiplier"] == 1
            and "polarity" not in p,
            folder,
        )
    else:
        check(p["inner_lr"] == 8e-4 and p["outer_lr"] == 2e-4 and p["lr_final_multiplier"] == 0.1, folder)
    if smoke:
        check(stats["reload_verified"] and stats["resumed_from"] == (10 if mode == "resume" else 0), folder)
    fingerprints(folder, seed, [1, 20] if smoke else [1, 20, 200, 2000] if tune else [1, 20, 200])
    file = folder / f"{end}_G.pth"
    marker = folder / "verified.json"
    digest = sha(file)
    if marker.exists():
        check(read(marker)["sha256"] == digest, file)
    else:
        save(marker, {"sha256": digest, "finished": utc(), "seconds": stats["seconds"]})
    return digest


if __name__ == "__main__":
    import sys

    run = Path(sys.argv[1]).resolve()
    if sys.argv[-1] == "verify":
        from r5_checks import smoke

        smoke(run / "smoke" / sys.argv[3] / sys.argv[4])
    else:
        execute(run, int(sys.argv[2]), *sys.argv[3:])
        if sys.argv[-1] == "straight" and (run / "paired-ddp/request.json").is_file():
            from r5_ddp import requested_trial

            requested_trial(run, int(sys.argv[2]), *sys.argv[3:])
