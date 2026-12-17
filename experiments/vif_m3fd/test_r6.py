import torch
import pytest
from r6_loss import dense, weight_map, sparse, project
from r3_loss import objective


@pytest.mark.parametrize("type_", ["constant", "opposite", "random"])
def test_dense(type_):
    torch.manual_seed(2)
    a, b, f = torch.rand(3, 2, 3, 40, 64)
    if type_ == "constant":
        a.fill_(0.4)
    if type_ == "opposite":
        b = 1 - a
    f.requires_grad_()
    h = objective(a, b, f, "VIS")[0]
    v, _, c, _ = dense(a, b, f, "C3")
    torch.testing.assert_close(h, v)
    torch.testing.assert_close(
        torch.autograd.grad(h, f)[0], torch.autograd.grad(v, f)[0]
    )
    for arm in ["C1", "C2", "C3"]:
        torch.testing.assert_close(weight_map(c, arm).mean((-1, -2)), c.mean((-1, -2)))
    assert dense(a, b, b)[0] < 1e-7
    if type_ == "constant":
        assert v == 0 and c.max() == 0


def test_swap():
    a = torch.tensor([0.0, 1.0]).reshape(1, 1, 1, 2).repeat(1, 3, 1, 1)
    f = a.clone().requires_grad_()
    idx = torch.tensor([0, 1])

    def calc(sign):
        pack = [
            idx,
            idx,
            sign * torch.tensor([1.0, -1.0]),
            torch.tensor([2]),
            torch.ones(1),
        ]
        v = sparse(a, 1 - a, f, pack, "P4")[0]
        return v, torch.autograd.grad(v, f)[0]

    torch.testing.assert_close(calc(1), calc(-1))
    assert calc(1)[0] == 2


def test_project():
    g = torch.tensor([1.0, 0.0])
    torch.testing.assert_close(project([g, g * 0, g * 0, -g]), g * 0)


def test_boundary_match():
    import numpy as np
    from r6_geometry import match

    x = np.stack([np.arange(64), np.full(64, 64)], axis=1)
    normal = np.tile([0, 1], (len(x), 1))
    for shift in (0, 1, 2, 4):
        ok, offset = match(x, normal, x + [0, shift], -normal)
        assert (ok == (shift <= 2)).all()
        if ok.any():
            assert (offset[ok] == [0, shift]).all()
    assert not match(x, normal, x, normal[:, ::-1])[0].any()
    both = np.concatenate([x + [0, 1], x - [0, 1]])
    assert not match(x, normal, both, np.tile(normal, (2, 1)))[0].any()


def test_transform():
    import numpy as np
    from r6_pairs import lookup
    from utils.utils_image import augment_img

    im = np.arange(128**2).reshape(128, 128)
    for mode in range(8):
        assert (augment_img(im, mode).ravel()[lookup(mode)] == im.ravel()).all()


def test_seed_decision():
    from r6_stages import PRIMARY, SECONDARY, qualify

    def one(a, b, c):
        return dict(zip(PRIMARY + SECONDARY, [a, b, c, 0, 0]))

    assert qualify([one(0.5, -0.3, 1)])[2] == PRIMARY[0]
    assert qualify([one(0, -0.3, 0.5)])[2] == SECONDARY[0]
    assert qualify([one(0, -0.31, 1)]) is None
    assert qualify([one(a, 0, 0) for a in (2, 0, -0.1)]) is None
