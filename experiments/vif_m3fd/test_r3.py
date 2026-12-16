from types import SimpleNamespace

import compare
import numpy as np
import pytest
import torch
from conflict_map import edge_weight
from r3_adapter import info
from r3_common import ROOT, parent, save, sha
from r3_loss import Adapter, configure, hinge, interventions, objective
from r3_probe import native, patch_labels
from r3_worker import parent_batches
from run_r3 import command, design, jobs_for, matrix


@pytest.mark.parametrize("source", ["train.log", "parent.log", "files"])
def test_parent_batches(tmp_path, source):
    expected = {f"{r}-{s}": f"{1000 * r + s:064x}" for r in range(2) for s in (1, 20, 200)}
    if source == "files":
        for key, value in expected.items():
            (tmp_path / f"batch-{key}.sha256").write_text(value + "\n")
    else:
        (tmp_path / source).write_text(
            "".join(f"BATCH {key.replace('-', ' ')} {value}\n" for key, value in expected.items())
        )
    assert parent_batches(tmp_path) == expected
    (tmp_path / "batch-0-1.sha256").write_text("bad")
    with pytest.raises((ValueError, FileNotFoundError)):
        parent_batches(tmp_path)


@pytest.fixture
def queue_run(tmp_path, monkeypatch):
    # Planning hashes the reused parent but never deserializes a network.
    monkeypatch.setattr("r3_common.OUT", tmp_path / "gate-s0")
    run = tmp_path / "run"
    source = parent(run, 0)
    source.parent.mkdir(parents=True)
    source.write_bytes(b"seed zero parent for scheduler tests")
    save(run / "design.json", design())
    return run


def test_grid_and_dependencies(queue_run):
    jobs = jobs_for(queue_run, False)
    assert jobs["E2-s0"]["sha256"] == sha(parent(queue_run, 0))
    assert len(matrix(design())) == 40
    assert len([j for j in jobs.values() if j["stage"] == "train"]) == 47
    assert len([j for j in jobs.values() if j["stage"] == "adapter"]) == 2
    seen = set()
    for j in jobs.values():
        assert set(j["deps"]) <= seen
        seen.add(j["id"])
        if j["stage"] == "train":
            cmd = command(queue_run, j, ROOT)
            assert str(parent(queue_run, j["seed"])) == cmd[cmd.index("--init-checkpoint") + 1]
            assert cmd[cmd.index("--steps") + 1] == "2000"


def test_hinge():
    i, v = torch.tensor(40.0), torch.tensor(-20.0)
    for f, expected in [(10, [10, 30, 10]), (30, [0, 50, 0])]:
        for m, x in zip(("Lconf", "VIS", "IR"), expected):
            z = torch.tensor(f / 255, requires_grad=True)
            y = hinge(i / 255, v / 255, z, m)[0]
            assert (255 * y).item() == pytest.approx(x)
            torch.testing.assert_close(y, hinge(-i / 255, -v / 255, -z, m)[0])
            if m != "Lconf":
                torch.testing.assert_close(y, hinge(v / 255, i / 255, z, "IR" if m == "VIS" else "VIS")[0])
                y.backward()
                if x:
                    assert z.grad.item() == (1 if m == "VIS" else -1)
    assert edge_weight(i, torch.tensor([0, -5, -20, 15])).tolist() == [0, 0, 1, 0]
    assert hinge(i, v, torch.tensor(10.0), "switch", torch.tensor([31, 32, 223, 224]))[1].tolist() == [
        True,
        False,
        False,
        True,
    ]


@pytest.mark.parametrize("channels", (1, 3))
def test_training_and_injection(channels):
    x = torch.rand(2, channels, 71, 67)
    x = (x > 0.5).float().requires_grad_()
    y = 1 - x.detach()
    z = torch.randn_like(x, requires_grad=True)
    for mode in ["L0", "Lconf", "VIS", "IR"]:
        loss, _ = objective(x, x, z, mode)
        assert loss == 0 and torch.autograd.grad(loss, z)[0].count_nonzero() == 0
    for mode in ("VIS", "IR"):
        loss, stats = objective(x, y, z, mode)
        assert stats[1] > 0
        assert torch.autograd.grad(loss, x, allow_unused=True)[0] is None
    for t in interventions(x, x, z).values():
        assert torch.equal(t, z)
    for t in interventions(x, y, z).values():
        assert (t - z).sum((-2, -1)).abs().max() < 1e-4
    for m in ("VecMax", "AxisMax"):
        assert objective(x, y, z, "L0", m)[0] > 0


def test_patch_probe_and_adapter():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:16, :16] = 2
    mask[16:, :16] = 1
    mask[15:, 16:] = 255
    assert patch_labels(mask)[0].tolist() == [0, 2, 1, -1]
    z = torch.randn(3, 16, 384)
    a = Adapter()
    torch.testing.assert_close(a(z), z)
    assert info(z, z) < info(z, z.roll(1, 0))
    info(a(z), z.roll(1, 0)).backward()
    assert a.layers[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("extra", ["none", "opposed", "shared", "matched"])
def test_gate_changes(extra, tmp_path):
    m = compare.build_model("original", 0, False, 4)
    compare.gates.configure(m, "A11", 0, None)
    m.eval()
    x = torch.rand(1, 3, 41, 55)
    y = 1 - x
    baseline = m.predict(x, y)
    configure(m, "imagenet", extra)
    with torch.no_grad():
        f, g = m.predict(x, y, return_gate=True)
        torch.testing.assert_close(f, baseline)
        assert torch.all(g == 0.5)
        m.gate.head[-1].weight.fill_(0.2)
        g = m.predict(x, y, return_gate=True)[1]
        for mode in ("gate_mean", "gate_shuffle"):
            z = m.predict(x, y, control=mode, return_gate=True)[1]
            torch.testing.assert_close(z.mean(), g.mean())
            if mode == "gate_mean":
                assert z.std() < 1e-6
            else:
                torch.testing.assert_close(z.flatten().sort().values, g.flatten().sort().values)
        if extra in ("opposed", "shared"):
            m.gate.value_conflict.weight.fill_(0.4)
            vals = []
            for layer in (m.crossformer_A0, m.crossformer_B0):
                layer.register_forward_pre_hook(
                    lambda mod, a, kw: vals.append(kw["head_gain"]), with_kwargs=True
                )
            m.predict(x, y)
            torch.testing.assert_close(vals[0], vals[1] if extra == "shared" else 2 - vals[1])
        torch.testing.assert_close(native(x, "native"), m.prepare_pair(x, y)[0])
        p = tmp_path / "20_G.pth"
        torch.save(m.state_dict(), p)
        opts = SimpleNamespace(
            variant="original",
            seed=0,
            experiment="A11",
            rec_depth=4,
            checkpoint=p,
            r3_loss="VIS",
            r3_token_mode="imagenet",
            r3_extra=extra,
        )
        pro = dict(
            seed=0,
            experiment="A11",
            steps=20,
            r3=dict(loss="VIS", token_mode="imagenet", extra=extra, version="r3.1"),
        )
        save(p.with_suffix(".json"), dict(protocol=pro, step=20, sha256=sha(p)))
        restored = compare.load_evaluation_model(opts, 0).eval()
        torch.testing.assert_close(restored.predict(x, y), m.predict(x, y))
        opts.r3_loss = "IR"
        with pytest.raises(ValueError):
            compare.load_evaluation_model(opts, 0)


def test_eval_pairs_and_exclusivity():
    from r3_parallel import card_groups, gpu_shares

    ev = [dict(id=f"job-{i}", gpus=1, stage=("m3fd", "msrs")[i % 2]) for i in range(13)]
    groups = list(card_groups(ev, 6, 2))
    assert len(groups) == 6 and all(len(g) == 2 and g[0]["stage"] == g[1]["stage"] for g in groups)
    assert len({x["id"] for g in groups for x in g}) == 12
    train = dict(id="train", stage="train", gpus=2)
    for width in (1, 2):
        for count in range(9):
            extra = [dict(id="retry", stage="m3fd", gpus=1, retry=1), dict(id="p2", stage="adapter", gpus=1)]
            planned = list(card_groups([train, *ev[:2], *extra, *ev[2:]], count, width))
            assert sum(g[0]["gpus"] for g in planned) <= count
            for g in planned:
                assert len(g) <= width
                if len(g) > 1:
                    assert all(j["stage"] in ("msrs", "m3fd") and not j.get("retry") for j in g)
    assert [len(g) for g in card_groups(ev[:2], 2, 2)] == [1, 1]
    actual = gpu_shares(
        {k: (None, c, 0, None) for k, c in dict(x=["A", "B"], y=["C"], z=["C"], cpu=[]).items()}
    )
    assert actual == dict(x=2, y=0.5, z=0.5, cpu=0)


def test_profile_barrier(tmp_path):
    import os, subprocess, sys

    program = """from r3_parallel import solo_profile
import os,time
from pathlib import Path
folder=Path(os.environ["R3_PROFILE_GROUP"])
slot=os.environ["R3_PROFILE_SLOT"]
with solo_profile():
    with (folder/"occupied").open("x"): time.sleep(0.1)
    (folder/"occupied").unlink()
assert (folder/"0.ready").exists() and (folder/"1.ready").exists()
"""
    ps = [
        subprocess.Popen(
            [sys.executable, "-c", program],
            cwd=ROOT / "experiments/vif_m3fd",
            env=dict(os.environ, R3_PROFILE_GROUP=str(tmp_path), R3_PROFILE_SLOT=str(i)),
        )
        for i in range(2)
    ]
    try:
        assert [p.wait(timeout=15) for p in ps] == [0, 0]
    finally:
        for p in ps:
            if p.poll() is None:
                p.terminate()
                p.wait()


def test_interleaved_extension_dependencies(queue_run):
    jobs = jobs_for(queue_run, False, pipeline_extensions=True)
    seen = set()
    for k, j in jobs.items():
        assert set(j["deps"]) <= seen
        seen.add(k)
    assert len([k for k in jobs["VecMax.train"]["deps"] if k.endswith(".stats")]) == 40
    assert set(jobs["matched.adapter"]["deps"]) == {"VecMax.train", "AxisMax.train"}
    assert "matched.adapter" in jobs["matched.train"]["deps"]
    assert {"matched.train", "scrambled.train"} <= set(jobs["switch.train"]["deps"])
    for name in ("shared", "opposed"):
        assert "switch.train" in jobs[name + ".train"]["deps"]
    for j in jobs.values():
        if j.get("block") == "P2" and j["stage"] == "smoke":
            assert j["extra"] + ".adapter" in j["deps"]


def test_eight_gpu_resume_and_training_slots(tmp_path):
    from run_r3 import gpu_limit
    from r3_parallel import card_groups

    assert gpu_limit(tmp_path, None) == 6
    save(tmp_path / "manifest.json", dict(max_gpus=8))
    assert gpu_limit(tmp_path, None) == 8
    assert gpu_limit(tmp_path, 4) == 4
    training = [dict(id=f"train-{i}", stage="train", gpus=2) for i in range(5)]
    assert len(list(card_groups(training, 8, 2))) == 4
    assert len(list(card_groups(training, 7, 2))) == 3
    save(tmp_path / "manifest.json", dict(max_gpus=9))
    with pytest.raises(ValueError):
        gpu_limit(tmp_path, None)
