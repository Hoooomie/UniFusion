"""Small offline tests. The runner separately exercises CUDA and two ranks."""

from collections import Counter
from dataclasses import replace
import numpy as np
import pytest
import torch
from r7_common import matrix, parse
from r7_loss import terms
from r7_report import intervals, effects
from r7_select import arm, B1, C3, D2, X, rank, caught, routes, order, extra
import r7_select
import r7_queue


def test_matrix():
    data = matrix()
    assert len(data) == 180 and Counter(x.phase for x in data.values()) == dict(
        reuse=21, first=30, main=45, complete=48, constant=36
    )
    assert sum(x.row()["new_steps"] for x in data.values()) == 318000
    for x in data.values():
        assert parse(x.row()) == x
    x = data["R7-F2-none_L1_B000_I17p5-s0"]
    assert x.intensity == 17.5
    with pytest.raises(ValueError):
        parse(dict(x.row(), intensity=17))
    assert data["R7-F2-none_L0p5_B000_I20-s1"].lambda_vis == 0.5


class Stub:
    def fusion_terms(self, a, b, f):
        t = (f - torch.maximum(a, b)).abs().mean()
        return 50 * t, 20 * t, 20 * t, 10 * t


@pytest.mark.parametrize("mode", ["local", "shift", "mean"])
def test_vis(mode):
    a = torch.zeros(1, 3, 64, 64)
    a[:, :, :, 32:] = 1
    f = torch.full_like(a, 0.3, requires_grad=True)
    x = matrix()["R7-F2-local_L2_B050_I20-s0"]
    v, _, c, factor, h = terms(Stub(), a, 1 - a, f, replace(x, map=mode, beta=1))
    assert c.max() == 1 and c.min() >= 0 and not c.requires_grad
    torch.testing.assert_close(v[0], (0.7 * factor).mean() * 20)
    torch.testing.assert_close(v[3], 2 * h)
    assert torch.isfinite(torch.autograd.grad(sum(v), f)[0]).all()
    v = terms(Stub(), a, 1 - a, f, replace(x, lambda_vis=0))[0]
    assert torch.autograd.grad(v[3], f)[0].count_nonzero() == 0


def test_contrasts():
    configs = {x.arm: x for x in matrix().values()}
    co = dict(effects(configs))
    assert co["interaction"] == {X: 1, D2: -1, C3: -1, B1: 1}
    assert co["position_change_mean"] == {
        X: 1,
        arm(2, 0.5, "mean"): -1,
        arm(0, 0.5): -1,
        arm(0, 0.5, "mean"): 1,
    }
    assert all(sum(w.values()) == 0 for w in co.values())
    assert all(arm(i, i=10) + " - " + arm(2 * i) in co for i in range(1, 5))
    z = np.arange(5001, dtype=float)[None, :]
    z[0, 0] = 123456
    val, lo, hi, n = next(intervals(z))
    assert (
        val == 123456
        and n == 5000
        and np.allclose([lo, hi], np.percentile(z[0, 1:], [2.5, 97.5]))
    )
    with pytest.raises(ValueError):
        list(intervals(z[:, :5000]))


def test_route_limits():
    d = np.tile([0.5, -0.3, -0.5, 0, -0.5], (3, 1))
    c = np.tile([-0.3, -0.3, 0.3, -0.2, 0], (3, 1))
    assert routes(d, c)["person"] and routes(d, c)["general"]
    d[0, 4] -= 0.001
    assert not routes(d, c)["person"]
    c[:, 2] = [2, 0, -0.1]
    assert not routes(d, c)["general"]
    s = np.tile([-0.3, -0.3, -0.2, -0.2, 0], (3, 1))
    assert caught(s, s * 0)
    s[2, 2] -= 0.001
    assert not caught(s, s * 0)


def test_followups(tmp_path, monkeypatch):
    # Two distinct nondominated arms. Their matched controls need all seeds.
    base = np.zeros((3, 5))
    p = arm(1, 0.75)
    q = arm(2, 0.25)
    v = {
        D2: base,
        C3: base,
        B1: base,
        p: base + [1, 0, 0, 0, 0],
        q: base + [0, 0, 1, 0, 0],
        X: base + [0.6, 0, 0, 0, 0],
    }
    assert rank(v)[0] == [p, q]
    monkeypatch.setattr(r7_select, "scores", lambda run: v)
    assert order(tmp_path) == ["complete", "constant"]
    cells = extra(tmp_path, "matched")
    assert len(cells) == 12 and len(matrix(tmp_path)) == 192
    for x in cells:
        v[x.arm] = base - 0.5
    assert extra(tmp_path, "matched") == cells
    targets = extra(tmp_path, "f4")
    assert len(targets) == 6 and {x.arch for x in targets} == {"F4"}
    assert len(matrix(tmp_path)) == 198


def test_no_candidate(tmp_path, monkeypatch):
    base = np.zeros((3, 5))
    v = {D2: base, C3: base, B1: base, X: base - 1, arm(2, 0.5, "mean"): base - 1}
    monkeypatch.setattr(r7_select, "scores", lambda run: v)
    assert order(tmp_path) == ["constant", "complete"]
    assert not extra(tmp_path, "matched") and not extra(tmp_path, "f4")
    assert len(matrix(tmp_path)) == 180


def test_queue(tmp_path, monkeypatch):
    x = next(x for x in matrix().values() if x.arm == X)
    jobs = {}
    monkeypatch.setattr(r7_queue, "queue", lambda r, j, *args: jobs.update(j))
    r7_queue.save(tmp_path / "missing.json", {"iqa": "absent"})
    r7_queue.stage(tmp_path, [x, replace(x, seed=1)], "first", 8, 4)
    assert all(j["kind"] != "iqa" for j in jobs.values())
    for key, j in jobs.items():
        assert all(jobs[k]["cell"] == j["cell"] for k in j["deps"])
        if j["kind"] == "train":
            assert j["gpus"] == 2


def test_complete_analysis(tmp_path):
    """Exercise the report branches that are only reached after extension and transfer."""
    from collections import defaultdict
    from r7_analysis import interpret
    from r7_select import KEYS, PREC
    from r7_figures import label, table
    from r7_common import transfer_refs
    from r6_common import save

    save(tmp_path / "failures.json", {})
    save(tmp_path / "costs.csv", [])
    data = defaultdict(lambda: defaultdict(dict))
    points = {}
    for x in [*matrix().values(), *transfer_refs()]:
        data[x.arch][x.arm][x.seed] = x
        points[x] = dict.fromkeys((*KEYS, PREC), 0.5)
        if x.arm == X:
            y = replace(x, arch="F4")
            data["F4"][X][y.seed] = y
            points[y] = points[x]
    paired = {}
    for name, _ in effects({a: g[0] for a, g in data["F2"].items()}):
        for k in (*KEYS, PREC, "MSRS|LRASPP|person_recall"):
            paired["F2", name, k] = dict(lo=-1, hi=1, delta=0)
    lines = interpret(
        tmp_path, data, points, paired, dict(locked=[X], decisions={X: X}), label, table
    )
    assert any("F4" in line for line in lines)
    assert any("λ/α" in line for line in lines)
