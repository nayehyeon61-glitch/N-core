"""The radial law of the attractor: nothing in the middle, more the further out, nobody beyond nature's highest day."""
import os
import sys

import numpy as np
import pytest
import torch

from ncore.stochastic.radial import Radial

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_radial as dr  # noqa: E402

DEG = np.repeat(np.arange(4), 2 * np.arange(4) + 1)
M = len(DEG)


def law(rate=(0.0, 0.1, 0.4), highest=100.0, **more):
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(40, 40)))[0][:, :M]
    knots = np.log(np.array([1.0, 10.0, highest]))
    bands = ((0, 0), (1, 3))
    return Radial({"bands": bands, "knots": np.broadcast_to(knots, (366, 2, 2, 3)).copy(), "rate": np.broadcast_to(rate, (2, 2, 3)).copy(), "mean": 0.625, **more}, DEG, q.T, q)


def state(L, *powers):
    a = torch.zeros(len(powers), 2, M, dtype=torch.float64)
    a[:, 0, 5] = torch.tensor(powers).sqrt()
    return a @ L.inv


def test_the_further_out_the_more_goes():
    L, powers = law(), [0.5, 1.0, 10.0, 100.0, 250.0]
    x = state(L, *powers)
    d = L(x, torch.tensor([17]))
    left = ((x + d[:, :2]) @ L.fwd).square().sum((1, 2)) / torch.tensor(powers)
    assert torch.equal(d[:2], torch.zeros_like(d[:2]))  # the inner half goes on as it is, to the bit
    assert torch.allclose(left[2:], torch.tensor([np.exp(-0.1), np.exp(-0.4), 100.0 / 250.0], dtype=left.dtype), rtol=1e-6)
    assert torch.allclose(d[:, 2:], 0.625 * d[:, :2])
    assert torch.equal(d[:, 1], torch.zeros_like(d[:, 1]))  # the other row is at rest


def test_a_loop_that_runs_away_stays_on_the_attractor():
    L, g = law(), torch.Generator().manual_seed(0)
    free = held = state(L, *[5.0] * 8)
    for t in range(200):
        new = 0.3 * torch.randn(8, 2, M, generator=g, dtype=torch.float64) @ L.inv
        free, held = 1.05 * free + new, 1.05 * held + new
        held = held + L(held, torch.tensor([t]))[:, :2]
    power = lambda x: (x @ L.fwd)[..., 1:].square().sum(-1)  # noqa: E731
    assert power(free).min() > 1e4 and power(held).max() <= 100.0 * (1 + 1e-9)
    assert 10.0 < power(held).mean() < 60.0  # not at the wall: what comes back grows until it balances the loop


def test_a_law_that_does_not_grow_outwards_is_refused():
    with pytest.raises(ValueError):
        law(rate=(0.0, 0.4, 0.1))
    with pytest.raises(ValueError):
        law(rate=(0.1, 0.2, 0.3))
    L = law()
    with pytest.raises(ValueError, match="degree to degree"):
        Radial({"bands": ((0, 0), (1, 3)), "knots": L.knots, "rate": L.rate, "mean": 0.625}, DEG[::-1], L.inv, L.fwd)


def test_the_thin_direction_of_the_attractor():
    """In nature the two rows go together, a thousandth of their power apart. A state in which they go against each other is one that nature never has, though
    each row alone is where it always is: the coordinates of nature see it, and nothing is taken from a state that is as far out along the thick direction."""
    g = np.random.default_rng(3)
    both, apart = g.normal(size=(2, 4000, M))
    x = np.stack([both + 0.03 * apart, both - 0.03 * apart], 1)
    x[:, 0, 0] = 0.0  # the vorticity has no mean over the globe
    at = [slice(0, 1), slice(1, M)]
    axes = dr.coordinates(x, at)
    p = dr.powers(x, axes, at)
    assert p.shape == (4000, 2, 2) and np.allclose(p[..., 1].mean(0), 1.0, atol=1e-4) and np.allclose(p[:, 1, 0].mean(), 1.0, atol=1e-4)
    knots = np.log(np.stack([np.quantile(p, v, axis=0) for v in (0.5, 0.9, 1.0)], -1).clip(1e-300))
    file = {"axes": axes, "knots": np.broadcast_to(knots, (366, 2, 2, 3)).copy()}
    own, rows = law(rate=(0.0, 0.0, 0.0), **file), law(rate=(0.0, 0.0, 0.0), knots=np.broadcast_to(np.log(np.stack([np.quantile(np.stack([np.square(x[..., m]).sum(-1) for m in at], -1), v, axis=0)
                                                                                                  for v in (0.5, 0.9, 1.0)], -1).clip(1e-300)), (366, 2, 2, 3)).copy())
    a = torch.zeros(2, 2, M, dtype=torch.float64)
    a[:, :, 1:] = torch.as_tensor(both[0, 1:])
    a[1, 1] *= -1  # the same sizes, against each other
    d, by_rows = own(a @ own.inv, torch.tensor([5])), rows(a @ rows.inv, torch.tensor([5]))
    assert by_rows.abs().max() < 1e-12
    assert d[0].abs().max() < 1e-12 and torch.allclose(((a + d[:, :2] @ own.fwd)[1]).square().sum(-1), torch.zeros(2, dtype=torch.float64), atol=0.05 * float(a[1].square().sum()))


def test_the_law_in_the_rows_is_the_one_without_axes():
    x = torch.randn(3, 2, 40, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 4
    assert torch.allclose(law()(x, torch.tensor([9])), law(axes=np.stack([np.eye(2)] * 2))(x, torch.tensor([9])))


def test_the_script_finds_the_return_that_a_world_lacks():
    """Nature: ln P comes back to 0 by a tenth of its distance a day; the world does not come back at all."""
    g = np.random.default_rng(1)

    def run(days, back, start):
        u = np.zeros((days, 1, len(dr.BANDS)))
        u[0] = start
        for t in range(1, days):
            u[t] = (1 - back) * u[t - 1] + 0.3 * g.normal(size=u.shape[1:])
        return np.exp(u)

    p = np.concatenate([run(365, 0.1, 0.0) for _ in range(40)])
    doy = np.tile(np.arange(365), 40)
    refs = dr.of_season(p, doy)
    s = n = 0
    for y in range(40):
        d, c = dr.drift(p[365 * y:365 * (y + 1)][None], 0, refs)
        s, n = s + np.nan_to_num(d) * c, n + c
    nature = s / np.maximum(n, 1)
    nature[3] = nature[2]
    world = np.stack([dr.drift(np.stack([run(30, 0.0, 0.8) for _ in range(8)]), 100 * k, refs, least=5)[0] for k in range(4)])
    rate = dr.rates(world - nature)
    sd = 0.3 / np.sqrt(1 - 0.9**2)
    assert (rate[..., 0] == 0).all() and (np.diff(rate, axis=-1) >= 0).all()
    assert 0.05 * sd < rate[0, :, 1].mean() < 0.2 * sd and 0.1 * sd < rate[0, :, 2].mean() < 0.35 * sd
    one = np.full((4, 4, 1, 5), np.nan)
    one[0] = 0.5  # a single forecast that has run away is no law
    assert (dr.rates(one) == 0).all()
