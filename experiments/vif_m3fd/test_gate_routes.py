"""CPU tests of all first-round value routes. No training or external data needed."""

from types import SimpleNamespace

import pytest
import run_gate
import torch
import torch.nn.functional as F
from compare import build_model, gates, load_evaluation_model
from gate_routes import GRID, MODES, ROUTES, VALUE_RUNS, experiment_for, interventions

from models.network_dinov3 import CrossAttention


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    p = tmp_path_factory.mktemp("routes") / "e2.pth"
    base = build_model("original", 0, False, 4).eval()
    gates.configure(base, "E2", 0, None)
    torch.save(base.state_dict(), p)
    a = torch.rand(1, 3, 49, 65)
    a[..., 24:] *= 0.1
    b = 1 - a
    with torch.no_grad():
        return p, a, b, base.predict(a, b)


def make_model(name, path):
    m = build_model("original", 0, False, 4)
    gates.configure(m, name, 0, None, parent=path, training=True)
    return m.eval()


@pytest.mark.parametrize("name", ROUTES)
@torch.no_grad()
def test_grid_zero_init_and_routing(name, source):
    path, a, b, ref = source
    m = make_model(name, path)
    s, c = ROUTES[name]
    assert (m.extractor is not None) == (s != "off")
    assert (m.conflict_fn is not None) == (c != "off")
    assert (m.gate.value_semantic is not None) == (s in ("value", "both"))
    assert (m.gate.value_conflict is not None) == (c in ("value", "both"))
    received = []
    hook = m.gate.head[0].register_forward_pre_hook(lambda _, args: received.append(args[0]))
    out, g = m.predict(a, b, return_gate=True)
    hook.remove()
    assert torch.all(g == 0.5)
    torch.testing.assert_close(ref, out, atol=1e-5, rtol=0)
    assert bool(received[0][:, 32:64].any()) == (s in ("gate", "both"))
    assert bool(received[0][:, 64:].any()) == (c in ("gate", "both"))
    assert received[0].shape == (1, 67, 8, 10)
    for mod in m.representation_modules():
        assert not mod.training and all(not p.requires_grad for p in mod.parameters())
    if m.gate.value_semantic is not None:
        for proj in m.gate.value_semantic:
            proj.weight.normal_(0, 0.1)
    if m.gate.value_conflict is not None:
        m.gate.value_conflict.weight.fill_(0.5)
    m.gate.head[-1].weight.normal_(0, 0.1)
    out, g = m.predict(a, b, return_gate=True)
    for control in interventions(name):
        moved, changed = m.predict(a, b, control=control, return_gate=True)
        assert moved.isfinite().all() and not torch.equal(out, moved), control
        if control.startswith("no_"):
            torch.testing.assert_close(g, changed, rtol=0, atol=0)


def test_donor_and_gradients(source, tmp_path):
    parent, a, b, _ = source
    model = make_model("B12", parent)
    frozen = gates.frozen_hash(model)
    opt = torch.optim.Adam(model.gate.parameters(), lr=2e-4)
    for step in range(2):
        opt.zero_grad()
        F.l1_loss(model(a, b, stage="predict"), a).backward()
        for layer in (*model.gate.value_semantic, model.gate.value_conflict):
            assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().max() > 0
        for layer in model.gate.semantic:
            assert bool(layer.weight.grad.abs().max()) == bool(step)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        opt.step()
    assert gates.frozen_hash(model) == frozen
    observed = {}

    def record(name):
        def capture(_, args, kwargs):
            observed[name] = kwargs

        return capture

    for name in ("A0", "B0", "A1", "B1", "A2", "B2", "A3", "B3"):
        getattr(model, "crossformer_" + name).attn.register_forward_pre_hook(record(name), with_kwargs=True)
    gate_outputs = []
    model.gate.register_forward_hook(lambda _, args, out: gate_outputs.append(out))
    with torch.no_grad():
        out = model.predict(a, b)
        _, (ir, vis), gain = gate_outputs[0]
        assert observed["A0"]["value_delta"] is vis and observed["B0"]["value_delta"] is ir
        assert observed["A0"]["head_gain"] is observed["B0"]["head_gain"] is gain
        assert gain.shape == (1, 8, 64, 80) and gain.min() >= 0.5 and gain.max() <= 1.5
        for name, args in observed.items():
            if name not in ("A0", "B0"):
                assert args["value_delta"] is args["head_gain"] is None
        file = tmp_path / "G.pth"
        torch.save(model.state_dict(), file)
        opts = SimpleNamespace(variant="original", experiment="B12", seed=0, checkpoint=file, rec_depth=4)
        restored = load_evaluation_model(opts, 0).eval()
        torch.testing.assert_close(out, restored.predict(a, b))
        opts.experiment = "B07"
        with pytest.raises(RuntimeError, match="route_B12_v1"):
            load_evaluation_model(opts, 0)


@torch.no_grad()
def test_value_formula():
    # With one channel per head attention is identity. Inspect V just before output projection.
    mod = CrossAttention(dim=8, num_heads=8, bias=False)
    inputs = []
    mod.project_out.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    x, y = torch.randn(2, 8, 6, 10), torch.randn(2, 8, 6, 10)
    delta, gain = torch.randn(2, 8, 3, 5), torch.rand_like(x) + 0.5
    mod(x, y)
    mod(x, y, value_delta=delta, head_gain=gain)
    v = inputs[0]
    residual = F.interpolate(delta, (6, 10), mode="bilinear", align_corners=False).tanh()
    torch.testing.assert_close(
        inputs[1], gain * v + residual * v.square().mean((-2, -1), keepdim=True).sqrt()
    )


def test_grid_scheduler(tmp_path, monkeypatch):
    monkeypatch.setattr(run_gate, "OUT", tmp_path)
    assert len(ROUTES) == 16 and len(VALUE_RUNS) == 12
    assert [experiment_for(s, c) for s in MODES for c in MODES] == [name for row in GRID for name in row]
    assert not list(run_gate.tasks(value_grid=True))
    (tmp_path / "E2").mkdir()
    (tmp_path / "E2/final.pt").touch()
    run_gate.checkpoint("E2").touch()
    assert list(run_gate.tasks(value_grid=True)) == [("smoke", name, 2) for name in VALUE_RUNS]
    for name in VALUE_RUNS:
        cmd, _ = run_gate.command("smoke", name)
        assert "--stop-after" in cmd
        assert cmd[cmd.index("--init-checkpoint") + 1] == str(run_gate.checkpoint("E2"))
        cmd, _ = run_gate.command("train", name)
        assert cmd[cmd.index("--steps") + 1] == "2000" and "--stop-after" not in cmd
    assert all(n not in VALUE_RUNS for _, n, _ in run_gate.tasks())
