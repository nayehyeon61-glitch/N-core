import numpy as np
import torch

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance, member_nll

LAT = np.deg2rad(np.linspace(-87.1875, 87.1875, 32))


def _levels(n=3):
    return WorldLevels(torch.tensor(np.sin(LAT)), torch.tensor(np.cos(LAT)), n)


def _w():
    w = torch.tensor(np.cos(LAT), dtype=torch.float32)[:, None]
    return w / w.mean()


def test_levels_add_up_and_are_orthogonal():
    lv, w = _levels(), _w()
    x = torch.randn(2, 3, 32, 64)
    b = lv.bands(x)  # (2, J, 3, H, W)
    assert torch.allclose(b.sum(-4), x, atol=1e-4)
    tot = (x**2 * w).mean()
    parts = sum((b[:, j] ** 2 * w).mean() for j in range(b.shape[1]))
    assert abs(float(parts / tot) - 1) < 1e-3


def test_blue_weights_follow_inverse_error_variance():
    P = torch.tensor([[1.0, 0.0], [0.0, 4.0]], dtype=torch.float64)
    s = blue_weights(P, ridge=0.0)
    assert torch.allclose(s, torch.tensor([0.8, 0.2], dtype=torch.float64))


def test_blend_of_two_noisy_worlds_beats_both():
    g = torch.Generator().manual_seed(0)
    lv, w = _levels(), _w()
    truth = torch.randn(64, 2, 1, 32, 64, generator=g)
    worlds = [truth + 1.0 * torch.randn(truth.shape, generator=g), truth + 2.0 * torch.randn(truth.shape, generator=g)]
    P = error_covariance([x.numpy() for x in worlds], truth.numpy(), lv, w)
    S = blue_weights(P)
    y = blend(worlds, S, lv)
    err = float(((y - truth) ** 2 * w).mean())
    assert err < 0.85 and err < float(((worlds[0] - truth) ** 2 * w).mean())


def test_member_nll_is_smallest_when_truth_is_one_more_member():
    g = torch.Generator().manual_seed(1)
    w = torch.ones(8, 1)
    centre = torch.randn(200, 1, 1, 8, 16, generator=g)
    truth = centre + torch.randn(centre.shape, generator=g)
    nlls = []
    for amp in (0.3, 1.0, 3.0):
        members = centre + amp * torch.randn((5, *centre.shape), generator=g)
        nlls.append(float(member_nll(members, truth, w)[0].mean()))
    assert nlls[1] < nlls[0] and nlls[1] < nlls[2]
