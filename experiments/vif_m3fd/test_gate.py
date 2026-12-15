"""CPU regression tests for the semantic gate. No dataset or pretrained files needed."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from compare import build_model, gates, load_evaluation_model


@torch.no_grad()
def test_fair_init(tmp_path):
    a, b = torch.rand(2, 3, 33, 47), torch.rand(2, 3, 33, 47)
    model = build_model("original", 0, False, 4).eval()
    initial = gates.common_hash(model)
    x, y = model.prepare_pair(a, b)
    refs = []
    for source, adapter in zip((x, y), model.representation_modules()[:2]):
        skip = adapter.input_skip_conv(source)
        refs.append(adapter.final_conv(torch.cat([torch.zeros_like(skip), skip], 1)))
    gates.configure(model, "E2", 0, None)
    assert model.extractor is None and initial == gates.common_hash(model)
    for ref, projected in zip(refs, model.encode(a, b)):
        torch.testing.assert_close(ref, projected, atol=1e-5, rtol=0)
    e2 = gates.predict(model, a, b)
    assert e2.shape == a.shape
    assert not torch.equal(e2, model.predict(b, a))
    checkpoint = tmp_path / "E2.pth"
    torch.save(model.state_dict(), checkpoint)
    e3 = build_model("original", 0, False, 4)
    gates.configure(e3, "E3", 0, None, training=True)
    assert gates.common_hash(e3) == initial
    local_weights = None
    for name in ("Aref", "A00", "A0R", "A01"):
        m = build_model("original", 0, False, 4)
        gates.configure(m, name, 0, None, training=True, parent=checkpoint)
        m.train()
        assert all(not mod.training for mod in m.representation_modules())
        if name == "A0R":
            assert gates.backbone_hash(m) == gates.backbone_hash(e3)
        m.eval()
        torch.testing.assert_close(e2, m.predict(a, b), atol=1e-5, rtol=0)
        if name != "Aref":
            if local_weights is None:
                local_weights = m.gate.local[0].weight.clone()
            torch.testing.assert_close(m.gate.local[0].weight, local_weights)
            assert torch.all(m.predict(a, b, return_gate=True)[1] == 0.5)
            m.gate.head[-1].bias.fill_(0.6)
            assert not torch.equal(e2, m.predict(a, b))
            torch.testing.assert_close(e2, m.predict(a, b, control="identity"), atol=1e-5, rtol=0)
        path = tmp_path / f"{name}.pth"
        torch.save(m.state_dict(), path)
        opts = SimpleNamespace(variant="original", experiment=name, seed=0, checkpoint=path, rec_depth=4)
        restored = load_evaluation_model(opts, 0).eval()
        torch.testing.assert_close(restored.predict(a, b), m.predict(a, b))


def test_gate_backward():
    model = build_model("original", 0, False, 4)
    model.keep_input_only()
    model.start_gate_tuning(gates.random_vit(0))
    model.train()
    frozen = gates.frozen_hash(model)
    a, b = torch.rand(2, 3, 32, 48), torch.rand(2, 3, 32, 48)
    opt = torch.optim.Adam(model.gate.parameters(), lr=2e-4)
    for step in range(2):
        opt.zero_grad()
        F.l1_loss(model(a, b, stage="predict"), a).backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        for m in (model.gate.semantic, model.gate.local):
            assert all(bool(p.grad.abs().max() > 0) == bool(step) for p in m.parameters())
        opt.step()
    assert gates.frozen_hash(model) == frozen
    assert not torch.equal(model.predict(a, b), model.predict(a, b, control="shuffle"))
