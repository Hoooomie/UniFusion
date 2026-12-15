"""Algebraic and end-to-end tests without requiring GPU or downloaded weights."""

import pytest
import torch
from compare import build_model, gates
from polarity import (
    Prediction,
    choose,
    contrast_loss,
    correct,
    difference,
    edges,
    midpoint,
    smooth,
    target,
    transpose,
)
from polarity_plan import MATRIX, TRAIN, interventions


def test_design():
    assert len(MATRIX) == 42 and len(TRAIN) == 40
    assert [sum(c.architecture == k for c in TRAIN.values()) for k in ("A11", "B12", "E0")] == [30, 9, 1]
    assert all(c.loss != "Ldir" for c in TRAIN.values() if c.mechanism == "Mix")
    assert {c.name for c in TRAIN.values() if c.parent == "E0"} == {"E0ft"}
    assert all((c.mechanism == "Sign") == bool(interventions(c)) for c in MATRIX.values())


def test_example_and_lower_bound():
    di, dv, g = torch.tensor([62.0]), torch.tensor([-61.0]), torch.tensor([0.5])
    for method, expected in zip(("Mix", "Pick", "Pos", "Sign"), (0.5, -61.0, -30.25, -61.25)):
        assert target(di, dv, g, method, None).item() == expected
    a, b, g = torch.rand(3, 1000) + 0.0001
    for ir in [0, 1]:
        t = target(a, -b, g.clamp_max(1.0), "Sign", ir)
        assert (t.abs() >= torch.minimum(a, b)).all()
        assert ((t > 0) == bool(ir)).all()


def pair():
    a = torch.zeros(1, 3, 49, 65)
    a[..., 26:] = 1
    return a, 1 - a


def test_symmetric_edges_no_wrap_or_duplicate():
    a, b = pair()
    for axis, r in edges(a):
        x = torch.rand_like(a)
        dx = difference(x, axis, r)
        edge = torch.rand_like(dx)
        torch.testing.assert_close(
            (dx * edge).sum(), (x * transpose(edge, axis, r)).sum(), atol=1e-4, rtol=1e-5
        )
    g = torch.full_like(a[:, :1], 0.5)
    p = correct(a, b, a, g, None, method="Sign")
    torch.testing.assert_close(p.residual.sum(), torch.tensor(0.0), atol=1e-4, rtol=0)
    torch.testing.assert_close(p.fused - a, p.residual.expand_as(a))
    assert correct(a, a, b, g, None, method="Sign").residual.count_nonzero() == 0
    torch.testing.assert_close(
        correct(a, b, a, g, None, method="Pos").fused,
        correct(a, b, a, g, None, method="Sign", control="no_flip").fused,
    )
    torch.testing.assert_close(correct(a, b, a, g, None, method="Sign", scale=0.1).residual, p.residual * 0.1)
    x = torch.zeros(1, 1, 1, 9)
    x[..., -3:] = 1
    delta = correct(x, 1 - x, x, torch.zeros_like(x), None, method="Pick").residual
    assert delta.flatten().tolist() == pytest.approx([2 / 24] + [0] * 7 + [-2 / 24])


def test_direction_ste_and_detached_target():
    a, b = pair()
    logits = torch.zeros_like(a[:, :1], requires_grad=True)
    g = torch.full_like(logits, 0.5)
    edge = midpoint(logits, -1, 8)
    assert not choose(edge).any()
    p = correct(a, b, a, g, logits, method="Sign")
    assert torch.autograd.grad(p.fused.square().mean(), logits)[0].abs().sum() > 0
    p = Prediction(a.clone().requires_grad_(), a, g, g, logits)
    loss, valid = contrast_loss(a, b, p, "Ldir")
    assert loss > 0 and 0 < valid < 1 and loss.dtype == torch.float32
    loss.backward()
    assert logits.grad is None and p.fused.grad.abs().sum() > 0
    assert contrast_loss(a, b, p, "Lconf")[0] == 0
    assert contrast_loss(a, b, p._replace(logits=logits + 1), "Ldir")[0] == 0
    flat = p._replace(fused=p.fused * 0)
    assert contrast_loss(a, a, flat, "Lall")[0] > 0
    loss, valid = contrast_loss(a, a, flat, "Lconf")
    assert loss == valid == 0
    assert torch.autograd.grad(loss, flat.fused)[0].count_nonzero() == 0
    assert smooth(a).shape == g.shape


@pytest.mark.parametrize("arch", ["A11", "B12"])
def test_branch_preserves_f0_and_trains_both_heads(tmp_path, arch):
    a, b = pair()
    parent = build_model("original", 0, False, 4)
    gates.configure(parent, "E2", 0, None)
    path = tmp_path / "E2.pth"
    torch.save(parent.state_dict(), path)

    def make(n):
        m = build_model("original", 0, False, 4)
        gates.configure(m, n, 0, None, parent=path, training=True)
        return m.train()

    m = make(arch + "-Sign-Auto-Ldir")
    orig = make(arch)
    with torch.no_grad():
        base = orig.predict(a, b)
        torch.testing.assert_close(base, m.predict(a, b, control="off"))
    p = m(a, b, stage="contrast", scale=0.01)
    assert p.logits.shape == a[:, :1].shape and not p.logits.any()
    torch.testing.assert_close(p.base, base)
    assert p.residual.abs().sum() > 0
    p.fused.square().mean().backward()
    for head in (m.gate.reference, m.gate.head[-1]):
        assert head.weight.grad.abs().sum() > 0
    assert all(t.grad is None for t in m.parameters() if not t.requires_grad)
    with pytest.raises(RuntimeError, match="polarity_v1"):
        orig.load_state_dict(m.state_dict())


def test_edge_diagnostics_and_direction_map(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image
    from polarity_eval import Recorder

    a, b = pair()
    g = torch.full_like(a[:, :1], 0.5)
    logits = torch.zeros_like(g)
    p = correct(a, b, b, g, logits, method="Sign")
    model = SimpleNamespace(variant="A11-Sign-Auto-Ldir", control="normal", parts=p)
    recorder = Recorder(model, tmp_path, True, {"test": []})
    recorder("test", a, b, None)
    row = recorder.rows[0]
    assert row["vis"] > 0 and row["ir"] == 0 and row["vis"] == row["opp_edges"]
    assert row["agree"] == row["vis"] and row["continuous"] == row["adjacent"]
    assert row["entropy"] == pytest.approx(row["vis"])
    assert row["opp_retained"] == row["opp_edges"] and row["opp_flipped"] == 0
    with Image.open(tmp_path / "direction/test.png") as img:
        assert 1 in np.asarray(img) and img.mode == "P"
    with np.load(tmp_path / "residual/test.npz") as saved:
        np.testing.assert_allclose(saved["residual"], p.residual[0, 0].numpy())


def test_paired_design_and_replications(tmp_path):
    import numpy as np
    from polarity_report import LIMITS, contrasts, screen
    from polarity_suite import repeats
    from run_polarity import train_command

    plan = {name: {"control": "normal", "variant": name} for name in ("Aref", *MATRIX)}
    v = np.ones(5001)
    scores = {n: {m: v * x for m, (_, x) in LIMITS.items()} for n in plan}
    scores["Aref"] = {m: v * 0 for m in LIMITS}
    scores["A11-Sign-Auto-Ldir"]["opp_D"] = v * -4
    scores["A11-Pick-Auto-Lconf"]["person_AP50"] = v * -0.0101
    paired, effects = contrasts({"M3FD300": scores}, plan)
    checks, passed = screen(paired)
    assert len(checks) == len(MATRIX) * 4
    assert "A11-Pick-Auto-Lconf" not in passed and "A11-Sign-Auto-Ldir" in passed
    assert len(effects) == 14 * 4
    e = next(r for r in effects if r["left"] == "A11-Sign-Auto-Ldir" and r["metric"] == "opp_D")
    assert e["low"] == e["high"] == e["delta"] == -2 and e["draws"] == 5000
    assert any(r["left"] == "B12-Pos-VIS-Lconf" and r["right"] == "A11-Pos-VIS-Lconf" for r in paired)
    assert any(r["left"] == "A11-Base-VIS-Ldir" and r["right"] == "A11-Base-Lconf" for r in paired)
    follow = repeats(["A11-Sign-Auto-Ldir"])
    assert {"Aref", "E0ft", "A11-Sign-VIS-Ldir", "A11-Pos-Auto-Ldir", "A11-Pos-VIS-Ldir"} <= set(follow)
    cmd = train_command("E2", tmp_path, False, None, seed=2)
    assert "--init-checkpoint" not in cmd and cmd[cmd.index("--steps") + 1] == "10000"
    assert cmd[cmd.index("--seed") + 1] == "2"


def test_queue_placement_and_resume(tmp_path):
    from run_polarity import train_command

    path = tmp_path / "10000_G.pth"
    command = train_command("A11-Mix-L0", tmp_path, True, path)
    assert command[command.index("--init-checkpoint") + 1] == str(path)
    assert command[command.index("--stop-after") + 1] == "10"
    (tmp_path / "latest.pt").touch()
    assert "--stop-after" not in train_command("A11-Mix-L0", tmp_path, True, path)
    full = train_command("A11-Mix-L0", tmp_path, False, path)
    assert full[full.index("--steps") + 1] == "2000" and "--nproc-per-node=2" in full
