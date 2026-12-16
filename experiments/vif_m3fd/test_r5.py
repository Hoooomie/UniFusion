"""CPU regression tests for the paired DINO control and shallow fusion matrix."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from compare import build_model, gates, load_evaluation_model
from r3_common import save, sha
from r4_data import SIZES
from r5_data import cells, old
from r5_fusion import PARAMS, ROUNDS, configure_fuser
from r5_stats import contrasts, summarize
from r5_train import NEW, command
from run_r5 import tasks

from models.network_dinov3 import CrossTransformerBlock, TransformerBlock


@pytest.mark.parametrize("arch", ROUNDS)
def test_structure_and_gradients(arch):
    model = build_model("original", 0, False, 4)
    gates.configure(model, "E2", 0, None)
    prior = {k: p.detach().clone() for k, p in model.named_parameters()}
    state = torch.random.get_rng_state()
    configure_fuser(model, arch, 0)
    assert torch.equal(state, torch.random.get_rng_state())
    for k, v in model.named_parameters():
        if k in prior:
            assert torch.equal(v, prior[k])
    assert sum(isinstance(m, CrossTransformerBlock) for m in model.modules()) == 2 * ROUNDS[arch]
    assert isinstance(model.former_last, TransformerBlock) == (arch in ("FZ", "F2", "F3", "F4"))
    model.start_gate_tuning(None, gated=False)
    model.train()
    frozen = gates.frozen_hash(model)
    a, b = torch.rand(2, 3, 33, 47), torch.rand(2, 3, 33, 47)
    out = model.predict(a, b)
    assert out.shape == a.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in params)
    assert sum(p.numel() for p in params) == PARAMS[arch]
    assert gates.frozen_hash(model) == frozen
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    if arch == "F4":
        x, y = model.encode(a, b)
        for i in range(4):
            x = getattr(model, "crossformer_A" + str(i))(x, y)
            y = getattr(model, "crossformer_B" + str(i))(y, x)
        z = model.former_last(model.conv_last1(torch.cat((x, y), 1)))
        z = model.conv_last3(model.conv_last2(z)) / model.img_range + model.mean
        torch.testing.assert_close(z[:, :, :33, :47], out, rtol=0, atol=0)


def test_dino_vis_is_not_a_polarity_cell(tmp_path):
    model = build_model("original", 0, False, 4)
    g = tmp_path / "parent.pth"
    torch.save(model.state_dict(), g)
    inp = torch.rand(1, 3, 35, 43)
    other = torch.rand_like(inp)
    y = model.eval().predict(inp, other).detach()
    gates.configure(model, "E0ftVIS", 0, None, parent=g, training=True)
    assert not hasattr(model, "gate") and not hasattr(model, "contrast_fn")
    assert model.extractor is not None
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 501451
    torch.testing.assert_close(model.eval().predict(inp, other), y, rtol=0, atol=0)
    args = command(tmp_path, 0, "DINO", "VIS", tmp_path)
    assert args[args.index("--r3-loss") + 1] == "VIS" and "--r5-fuser" not in args


def test_standalone_rejects_wrong_variant(tmp_path):
    model = build_model("original", 1, False, 4)
    gates.configure(model, "E2", 1, None, fuser="F1")
    path = tmp_path / "20_G.pth"
    torch.save(model.state_dict(), path)
    p = {"seed": 1, "experiment": "E2", "steps": 20, "r5_fuser": "F1"}
    save(path.with_suffix(".json"), {"protocol": p, "sha256": sha(path), "step": 20})
    opt = SimpleNamespace(
        variant="original", seed=1, rec_depth=4, checkpoint=path, experiment="E2", r5_fuser="F1"
    )
    restored = load_evaluation_model(opt, 0)
    assert gates.digest(model.state_dict().items()) == gates.digest(restored.state_dict().items())
    opt.r5_fuser = "F0"
    with pytest.raises(ValueError, match="R5 protocol"):
        load_evaluation_model(opt, 0)


def test_dependencies_and_reuse():
    jobs = tasks("all")
    counts = Counter(j["kind"] for j in jobs.values())
    assert len(cells("all")) == 48 and len([c for c in cells("all") if old(c)]) == 9
    assert counts["train"] == 57 and counts["verify"] == 19 and counts["costs"] == 48
    assert counts["render"] == counts["iqa"] == counts["classical"] == 156
    assert counts["FCOS"] == counts["FRCNN"] == counts["segment"] == 39
    assert sum(SIZES[j["ds"]] for j in jobs.values() if j["kind"] == "render") == 35841
    assert set(jobs) == set(tasks("control")) | set(tasks("fusion"))
    for s in range(3):
        for a in NEW:
            for l in ("L0", "VIS"):
                assert f"s{s}-{a}-parent.train" in jobs[f"s{s}-{a}-{l}.train"]["deps"]
    seen = set()
    for key, j in jobs.items():
        assert set(j["deps"]) <= seen
        seen.add(key)


def test_interaction_same_draw_before_averaging():
    assert len(list(contrasts("all"))) == 59
    t = {"by_seed": [], "paired": []}
    values = {
        m: {s: np.array([base, base + s, base + 2 - s]) for s in range(3)}
        for m, base in [("DINO-L0", 0.51), ("DINO-VIS", 0.54), ("F4-L0", 0.52), ("F4-VIS", 0.54)]
    }
    summarize(t, {("MSRS", "LRASPP", "person_IoU"): values}, "control")
    r = next(r for r in t["paired"] if r["kind"] == "interaction" and r["seed"] == "mean")
    assert r["unit"] == "pp"
    np.testing.assert_allclose([r[k] for k in ("delta", "ci_low", "ci_high")], 1.0)


def test_cost_deltas_use_paired_seeds():
    t = {"by_seed": [], "cost_deltas": [], "paired": []}
    values = {
        model: {s: np.array([v]) for s, v in enumerate(samples)}
        for model, samples in [
            ("DINO-L0", [100, 102, 103]),
            ("DINO-VIS", [99, 103, 104]),
            ("F4-L0", [81, 82, 83]),
            ("F4-VIS", [82, 83, 84]),
        ]
    }
    summarize(t, {("1024x768", "cost", "median_ms"): values}, "control")
    assert not t["paired"] and len(t["cost_deltas"]) == 5
    r = next(r for r in t["cost_deltas"] if r["kind"] == "interaction")
    np.testing.assert_allclose([r["seed_0"], r["seed_1"], r["seed_2"], r["mean"]], [-2, 0, 0, -2 / 3])


def test_all_shallow_comparisons_have_both_losses():
    from itertools import combinations

    from r5_train import LOSSES, SHALLOW

    c = list(contrasts("fusion"))
    for a, b in combinations(SHALLOW, 2):
        for loss in LOSSES:
            rows = [
                weights
                for kind, _, l, weights in c
                if kind == "architecture" and l == loss and set(weights) == {a + "-" + loss, b + "-" + loss}
            ]
            assert len(rows) == 1 and sorted(rows[0].values()) == [-1, 1]
            if "F4" in (a, b):
                assert rows[0]["F4-" + loss] == -1


def test_replay_rejects_wrong_image_and_error(tmp_path, monkeypatch):
    import r5_archive

    monkeypatch.setattr(r5_archive, "replay_ids", lambda: iter([("M3FD", "01234")]))
    monkeypatch.setattr(r5_archive, "checkpoint", lambda *_: "recorded")
    c = "s0-F4-VIS"
    path = tmp_path / "regression" / (c + ".json")
    for image, error in [("01234", 0.0), ("01235", 0.0), ("01234", 1.0)]:
        save(path, {"sha256": "recorded", "records": [{"dataset": "M3FD", "id": image, "error": error}]})
        if image == "01234" and error == 0:
            assert r5_archive.check_replay(tmp_path, c) == [0.0]
        else:
            with pytest.raises(ValueError):
                r5_archive.check_replay(tmp_path, c)


def test_parallel_render_matches_serial_and_resumes(tmp_path, monkeypatch):
    from concurrent.futures import ProcessPoolExecutor

    import r4_eval
    from PIL import Image
    from r3_eval import quality

    rng = np.random.default_rng(5)
    pairs = {}
    outputs = {}
    for k in ("04", "01", "02", "03", "00"):
        a, b, f = rng.integers(0, 256, size=(3, 128, 132, 3), dtype=np.uint8)
        paths = tmp_path / (k + "a.png"), tmp_path / (k + "b.png")
        for data, file in zip((a, b), paths):
            Image.fromarray(data).save(file)
        pairs[k] = paths
        outputs[paths] = Image.fromarray(f)
    monkeypatch.setattr(r4_eval, "predict", lambda _, paths: outputs[paths])
    # Skip a previously saved image and check the order even if jobs finish out of order.
    outputs[pairs["01"]].save(tmp_path / "01.png")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(r4_eval.rendered_pairs(tmp_path, pairs, None, pool, 3))
    assert [k for k, _ in rows] == list(pairs)
    for k, (images, cpu) in rows:
        expected = outputs[pairs[k]]
        with Image.open(tmp_path / (k + ".png")) as im:
            assert im.tobytes() == expected.tobytes()
        raw = [r4_eval.gray(p).astype(np.uint8) for p in pairs[k]] + [np.asarray(expected.convert("L"))]
        assert quality(*images, "cpu", qy="both", cpu_scores=cpu) == quality(*raw, "cpu", qy="both")
    monkeypatch.setattr(r4_eval, "predict", lambda *_: pytest.fail("rendered twice"))
    assert [k for k, _ in r4_eval.rendered_pairs(tmp_path, pairs, None, None, 1)] == list(pairs)


def test_light_job_refill_limits_and_exclusivity(monkeypatch):
    import run_r4

    def active(kind, *cards, retry=0):
        return {"kind": kind, "cards": cards, "gpus": len(cards), "retry": retry}

    def waiting(kind):
        return {"kind": kind, "gpus": 1, "status": "pending"}

    running = [
        active("render", "a"),
        active("iqa", "a"),
        active("render", "b"),
        active("costs", "c"),
        active("train", "d", "e"),
        active("FCOS", "f", retry=1),
        active("iqa", "g"),
        active("FRCNN", "h"),
    ]
    devices = [(k, "16000" if k == "g" else "36000", "95" if k == "h" else "24") for k in "abcdefgh"]
    monkeypatch.setattr(run_r4, "query", lambda *_: devices)
    ready = [waiting(k) for k in ("render", "iqa", "FCOS", "segment", "costs", "FRCNN")]
    selected = list(run_r4.backfill(ready, running, 4, run_r4.light_cards()))
    assert [(j["kind"], cards) for j, cards in selected] == [("iqa", ["b"]), ("FCOS", ["a"])]
    assert len(list(run_r4.backfill(ready, running, 2, run_r4.light_cards()))) == 1
    assert not list(run_r4.backfill(ready, running, 1, run_r4.light_cards()))
    for row in ready[:3]:
        row["retry"] = 1
    ready[3]["status"] = "running"
    assert not list(run_r4.backfill(ready[:-1], running, 4, run_r4.light_cards()))


def test_refill_bounds_per_kind_and_total():
    from run_r4 import backfill

    for kind in ("iqa", "render", "FCOS", "FRCNN", "segment"):
        active = {"kind": kind, "cards": ["a"], "gpus": 1}
        pending = dict(active, status="pending")
        assert len(list(backfill([pending], [active], 4, {"a"}))) == 1
        assert not list(backfill([pending], [active] * 4, 4, {"a"}))
        assert bool(list(backfill([pending], [active] * 2, 4, {"a"}))) == (kind not in ("render", "iqa"))


def test_schedule_adopts_workers_and_fills_free_slots(tmp_path, monkeypatch):
    import time

    import run_r4
    from r3_common import read

    def job(kind):
        return {"kind": kind, "cell": "s1-F0-L0", "ds": "M3FD", "deps": [], "gpus": 1}

    jobs = {kind: job(kind) for kind in ("render", "FCOS", "FRCNN", "iqa", "costs")}
    launches = []

    class Process:
        def __init__(self, kind, pid):
            self.kind = kind
            self.pid = pid
            self.returncode = 0
            self.ticks = 0

        def poll(self):
            self.ticks += 1
            return None if self.kind != "costs" and self.ticks <= 4 else 0

    def launch(args, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "a"
        if args[0] == "costs":
            assert len(list((tmp_path / "done").glob("*.json"))) == 4
        launches.append(args[0])
        return Process(args[0], len(launches) + 10)

    monkeypatch.setattr(run_r4.time, "sleep", lambda *_: None)
    monkeypatch.setattr(run_r4.subprocess, "Popen", launch)
    monkeypatch.setattr(run_r4, "idle", lambda: {"0": "a"})
    monkeypatch.setattr(run_r4, "light_cards", lambda: {"a"})
    prior = dict(jobs["render"], key="render", status="running", cards=["a"], pid=10)
    attached = {"render": (prior, Process("render", 10), time.monotonic())}
    run_r4.schedule(
        tmp_path,
        jobs,
        1,
        4,
        (),
        validate=lambda _, j: j["kind"],
        command=lambda _, j: [j["kind"]],
        attached=attached,
    )
    assert launches == ["FCOS", "FRCNN", "iqa", "costs"]
    assert read(tmp_path / "done/render.json")["pid"] == 10
    assert all(j["status"] == "done" for j in jobs.values())


def test_ddp_trial_needs_training_speedup_and_not_only_faster_startup():
    from r5_ddp import compare_timings

    serial = {"wall_s": 120, "jobs": {k: {"training_s": 45, "steady_s": 36} for k in ("L0", "VIS")}}
    parallel = {"wall_s": 100, "jobs": {k: {"training_s": 80, "steady_s": 75} for k in ("L0", "VIS")}}
    trial = {"serial": serial, "parallel": parallel}
    t = compare_timings(trial)
    assert t["wall_speedup"] == 1.2 and not t["faster"]
    parallel["jobs"]["VIS"]["steady_s"] = 40
    assert not compare_timings(trial)["faster"]
    parallel["jobs"]["L0"]["steady_s"] = 50
    assert compare_timings(trial)["faster"]


def test_ddp_trial_is_opt_in_and_does_not_repeat(tmp_path, monkeypatch):
    import r5_ddp

    calls = []
    monkeypatch.setattr(r5_ddp, "trial", lambda *args: calls.append(args))
    r5_ddp.requested_trial(tmp_path, 0, "F2", "L0", "straight")
    assert not calls
    save(tmp_path / "paired-ddp/request.json", {"seed": 0, "architecture": "F2"})
    for arch in ("F3", "F2", "F2"):
        for loss in ("parent", "VIS", "L0"):
            for mode in ("train", "resume", "straight"):
                r5_ddp.requested_trial(tmp_path, 0, arch, loss, mode)
    assert calls == [(tmp_path, 0, "F2", tmp_path / "paired-ddp/s0-F2")]


def test_fine_tune_pairing_requires_matching_faster_pilot_and_free_pair(tmp_path):
    from r5_train import parent
    from run_r4 import groups
    from run_r5 import paired_tuning

    jobs = tasks("all")
    folders = tmp_path / "paired-ddp"
    assert paired_tuning(tmp_path) is None
    save(folders / "request.json", {"seed": 0, "architecture": "F2"})
    save(folders / "enabled.json", {"architectures": ["F2", "F3"]})
    g = parent(tmp_path, 0, "F2")
    g.parent.mkdir(parents=True)
    g.write_bytes(b"parent")
    pair = [jobs["s0-F2-L0.train"], jobs["s0-F2-VIS.train"]]
    key = paired_tuning(tmp_path)
    assert key(pair[0]) is None
    result = folders / "s0-F2" / "result.json"
    sample = {m: {"training_s": 10, "steady_s": 8} for m in ("L0", "VIS")}
    data = {
        "architecture": "F2",
        "seed": 0,
        "parent_sha256": sha(g),
        "exact": False,
        "serial": {"wall_s": 24, "jobs": sample},
        "parallel": {"wall_s": 13, "jobs": sample},
    }
    save(result, data)
    assert paired_tuning(tmp_path)(pair[1]) is None
    data["exact"] = True
    save(result, data)
    assert key(pair[0]) == key(pair[1]) == (0, "F2")
    assert list(groups(pair, 2, 2, key)) == [pair]
    assert [len(group) for group in groups(pair, 4, 2, key)] == [1, 1]
    assert len(next(groups(pair, 2, 1, key))) == 1
    for k in (
        "s1-F2-VIS.train",
        "s0-F3-VIS.train",
        "s0-F2-parent.train",
        "s0-F2-VIS.resume",
        "s0-DINO-VIS.train",
    ):
        assert len(next(groups([pair[0], jobs[k]], 2, 2, key))) == 1
    assert len(next(groups([pair[0], dict(pair[1], retry=1)], 2, 2, key))) == 1
    g.write_bytes(b"changed")
    assert paired_tuning(tmp_path)(pair[0]) is None
