"""Regression tests for the optional source-only gate. No GPU or pretrained weights required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import run_gate
from compare import build_model, gates, load_evaluation_model
from conflict_map import conflict_map
from gate_stats import interactions, screening


def edge_pair():
    # Non-square grid. ViT padding adds one 1/8-grid cell in each dimension.
    a = torch.zeros(1, 3, 49, 65)
    a[..., 13:] = 1
    return a, 1 - a


@pytest.fixture
def parent(tmp_path):
    m = build_model("original", 0, False, 4).eval()
    gates.configure(m, "E2", 0, None)
    path = tmp_path / "parent.pth"
    torch.save(m.state_dict(), path)
    return path, m


def configure(name, path):
    m = build_model("original", 0, False, 4)
    gates.configure(m, name, 0, None, training=True, parent=path)
    return m.eval()


@pytest.mark.parametrize(("name", "control"), [("A10", "A00"), ("A11", "A01"), ("A1R", "A0R")])
@torch.no_grad()
def test_matched_initialization_and_reload(name, control, parent, tmp_path):
    path, e2 = parent
    a, b = edge_pair()
    model, ref = configure(name, path), configure(control, path)
    assert (model.extractor is None) == (name == "A10")
    assert gates.backbone_hash(model) == gates.backbone_hash(ref)
    assert gates.frozen_hash(model) == gates.frozen_hash(ref)
    assert gates.digest(model.named_parameters()) == gates.digest(ref.named_parameters())
    assert all(not x.requires_grad for m in model.representation_modules() for x in m.parameters())
    out, gate = model.predict(a, b, return_gate=True)
    assert torch.all(gate == 0.5)
    torch.testing.assert_close(out, e2.predict(a, b), atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match="requires a conflict map"):
        ref.predict(a, b, control="roll")
    with pytest.raises(RuntimeError, match=f"conflict_{name}_v1"):
        ref.load_state_dict(model.state_dict(), strict=True)
    model.gate.head[-1].weight.fill_(0.1)
    checkpoint = tmp_path / f"{name}.pth"
    torch.save(model.state_dict(), checkpoint)
    opts = SimpleNamespace(variant="original", experiment=name, seed=0, checkpoint=checkpoint, rec_depth=4)
    restored = load_evaluation_model(opts, 0).eval()
    torch.testing.assert_close(restored.predict(a, b), model.predict(a, b))


def test_unpadded_source_map_and_gradient(parent):
    path, e2 = parent
    m = configure("A10", path)
    a, b = edge_pair()
    expected = conflict_map(a, b)
    assert expected.shape == (1, 3, 7, 9)
    assert torch.all(expected.amax((-1, -2)) > 0)
    assert not conflict_map(a, a).any()
    torch.testing.assert_close(expected, conflict_map(b, a))
    captured = []
    hook = m.gate.head[0].register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    # Isolate C so that the diagnostic cannot rely on either detail branch.
    with torch.no_grad():
        first, _, last = m.gate.head
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, -3:, 1, 1] = 1
        last.weight[0, 0] = 1
    out, gate = m.predict(a, b, return_gate=True)
    moved = m.predict(a, b, control="roll")
    hook.remove()
    for x, prior in zip(captured, (expected, expected.roll((3, 4), (-2, -1))), strict=True):
        assert x.shape == (1, 67, 8, 10)
        assert not x[:, 32:-3].any()
        torch.testing.assert_close(x[:, -3:], F.pad(prior, (0, 1, 0, 1)))
    assert not torch.equal(out, moved)
    torch.testing.assert_close(m.predict(a, b, control="identity"), e2.predict(a, b), atol=1e-5, rtol=0)
    gate.mean().backward()
    assert torch.all(first.weight.grad[0, -3:, 1, 1] > 0)
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)


def test_queue_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(run_gate, "OUT", tmp_path)
    assert not list(run_gate.tasks(conflict=True))
    assert list(run_gate.tasks(skip_eval=True)) == [("smoke", name, 2) for name in ("E2", "E0", "E3")]
    (tmp_path / "E2").mkdir()
    (tmp_path / "E2/final.pt").touch()
    run_gate.checkpoint("E2").touch()
    assert list(run_gate.tasks(conflict=True)) == [("smoke", name, 2) for name in ("A10", "A11", "A1R")]
    assert not any(n in run_gate.CONFLICT_RUNS for _, n, _ in run_gate.tasks())
    cmd, _ = run_gate.command("smoke", "A11")
    assert cmd[cmd.index("--stop-after") + 1] == "10"
    assert cmd[cmd.index("--init-checkpoint") + 1] == str(run_gate.checkpoint("E2"))
    (tmp_path / "smoke/A11/latest.pt").touch()
    assert "--stop-after" not in run_gate.command("smoke", "A11")[0]


def test_matched_interaction_direction():
    paired = {}
    for name, value in (("A00", 0), ("A10", 1), ("A01", 2), ("A11", 5)):
        data = np.array([value, value + 1, value - 1, value], dtype=float)
        paired[name] = {k: data for k in ("VIF", "Qabf", "person_AP50", "mAP50_95")}
        paired[name].update(opp_D=10 - data, same_D=10 + data)
    rows = interactions(paired, "300")
    assert len(rows) == 6
    for row in rows:
        assert row["draws"] == 3
        target = -2 if row["metric"] == "same_D" else 2
        assert row["interaction"] == row["high"] == row["low"] == target


def test_screening_ap_uses_fractions():

    entries = {"opp_D": -2, "same_D": 1, "Qabf": -0.01, "person_AP50": -0.0101, "VIF": -1}
    data = [
        {"run": "A11", "reference": "Aref", "metric": key, "delta": value} for key, value in entries.items()
    ]
    result = screening([*data, dict(data[0], reference="A01")])
    assert {r["metric"]: r["meets_threshold"] for r in result} == {
        "opp_D": True,
        "same_D": True,
        "Qabf": True,
        "person_AP50": False,
    }
