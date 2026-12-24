"""The map that gives what the flow has made of a noon creation the covariances between its rows it was drawn with (scripts/topo/day_inside.py, design.md §65.48)."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "topo"))

import day_inside as di  # noqa: E402


def spd(gen, n, R, units):
    a = gen.normal(size=(n, R, 3 * R)) + gen.normal(size=(n, 1, 3 * R))  # rows that go together
    c = a @ np.swapaxes(a, 1, 2) / (3 * R)
    return c * units[:, None] * units[None, :]


def test_the_map_gives_the_covariance_and_moves_least():
    gen, R = np.random.default_rng(0), 6
    units = np.array([1.0, 1e-3, 5.0, 1e5, 2.0, 0.1])  # kelvins, metres a second, ln of pressure …
    D, W = spd(gen, 4, R, units), spd(gen, 4, R, units)
    T = di.least_moving(D, W)
    s = np.sqrt(np.einsum("nr,nq->nrq", np.diagonal(W, axis1=1, axis2=2), np.diagonal(W, axis1=1, axis2=2)))
    assert np.abs((T @ D @ np.swapaxes(T, 1, 2) - W) / s).max() < 1e-6
    # another map with the same covariance, by the Cholesky factors, moves every degree's rows further (in units of their sizes)
    w = np.sqrt(np.diagonal(W, axis1=1, axis2=2))
    d, u = D / s, W / s
    other = np.linalg.cholesky(u) @ np.linalg.inv(np.linalg.cholesky(d))
    mine = T * w[:, None, :] / w[:, :, None]
    far = lambda M: np.trace((M - np.eye(R)) @ d @ np.swapaxes(M - np.eye(R), 1, 2), axis1=1, axis2=2)  # noqa: E731
    assert (far(mine) < 0.95 * far(other)).all()
    assert np.allclose(di.least_moving(W, W), np.eye(R), atol=1e-6)  # what is right already stays


def test_every_degree_is_read_with_its_neighbours():
    C, count = np.arange(8.0)[:, None, None] * np.ones((8, 2, 2)), np.r_[0.0, np.ones(7)]
    out = di.near(C, count)
    assert np.allclose(out[1:, 0, 0], [(1 + 1 + 1 + 2 + 3) / 5, (1 + 1 + 2 + 3 + 4) / 5, 3, 4, 5, (4 + 5 + 6 + 7 + 7) / 5, (5 + 6 + 7 + 7 + 7) / 5]) and out[0].max() == 0


def test_the_operator_gives_the_draw_its_covariance_back(tmp_path):
    from ncore.stochastic.day_operator import DayOperator
    from ncore.stochastic.fine import harmonics as sphere
    from test_day_operator import LEVELS, N, P, checkpoint, field
    f, ck = checkpoint(tmp_path, "start")
    to_modes, to_grid, deg = sphere(ck["lat"], ck["lon"], N)
    ck.update(state=None, tie=None, to_grid=to_grid.T, to_modes=to_modes.T, inv=to_grid.T, deg=deg)
    torch.save(ck, f)
    gen, back, at = torch.Generator().manual_seed(4), torch.as_tensor(to_modes.T).float(), torch.as_tensor(deg)
    # drawn: two temperatures against each other; the flow has lined them up, and made the first of them twice as large
    u = torch.randn(4000, P, 16, generator=gen) * (at > 0)
    w = torch.stack([u[:, 0], -0.6 * u[:, 0] + 0.8 * u[:, 1], u[:, 2]], 1)
    d = torch.stack([2 * w[:, 0], 0.9 * w[:, 0] + 0.4 * w[:, 1], w[:, 2]], 1)
    cov = lambda v: np.stack([np.einsum("brm,bqm->rq", q, q) for q in (v[..., at == n].double().numpy() for n in range(N + 1))])  # noqa: E731
    like = np.zeros((N + 1, P, P))
    like[1:] = di.least_moving(cov(d)[1:], cov(w)[1:])
    torch.save({"like": torch.tensor(like)}, tmp_path / "like.pt")
    asked = {"after": 0.5, "share": 1.0}
    grow = lambda **k: DayOperator(field(4, 3), f, LEVELS, inside={**asked, **k}).grown_inside(w @ torch.tensor(to_grid.T).float(), d @ torch.tensor(to_grid.T).float()) @ back  # noqa: E731
    r = lambda v: np.array([np.corrcoef(v[:, 0][:, at == n].ravel(), v[:, 1][:, at == n].ravel())[0, 1] for n in range(1, N + 1)])  # noqa: E731
    was, now = grow(), grow(like=str(tmp_path / "like.pt"))
    assert np.allclose(r(w), -0.6, atol=0.03) and (r(was) > 0.5).all() and np.allclose(r(now), -0.6, atol=0.05)
    assert torch.allclose(now.square().mean((0, 2)), w.square().mean((0, 2)), rtol=0.02)
    assert np.corrcoef(now[:, 2].ravel(), d[:, 2].ravel())[0, 1] > 0.999  # what was right has not moved
    with pytest.raises(ValueError):
        torch.save({"like": torch.zeros(N + 1, P, P + 1)}, tmp_path / "bad.pt")
        grow(like=str(tmp_path / "bad.pt"))
