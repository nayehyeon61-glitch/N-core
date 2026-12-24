"""The core's day as a linear map and its inverse (ncore/stochastic/response.py, design.md §65.30)."""
import os
import sys

import numpy as np
import pytest
import torch

from ncore.stochastic.response import BLOCKS, Banded, DayResponse, cholesky, projection

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Degrees 0 … 5, three rows of very different units, a random response that leaves most of a source in its own row."""
    rng = np.random.default_rng(0)
    P, N = 3, 5
    deg = np.concatenate([np.full(2 * n + 1, n) for n in range(N + 1)])
    M = len(deg)
    ops = []
    for reach in (1, 2, 0):
        a = rng.normal(size=(M, M)) / M**0.5
        ops.append(np.where(np.abs(deg[:, None] - deg[None]) <= reach, a, 0))
    R = 0.15 * rng.normal(size=(N + 1, 4 * P, 6 * P))
    for k in range(4):
        R[:, k * P:(k + 1) * P, :P] += np.eye(P) * (k + 1) / 4
    sd = np.array([1e-5, 1.0, 1e-3])
    path = tmp_path_factory.mktemp("r") / "response.npz"
    np.savez(path, R=R.astype(np.float32), sd=sd, amp=sd[:, None] * np.ones((P, N + 1)), inv=np.zeros((M, 4)), deg=deg, kinds=np.array(BLOCKS))
    return DayResponse(str(path), ops=ops), sd, rng


def test_the_way_from_the_cells_to_the_modes_is_the_pseudo_inverse():
    rng = np.random.default_rng(1)
    q = np.linalg.qr(rng.normal(size=(30, 20)))[0].T + 0.02 * rng.normal(size=(20, 30))
    for inv in (q, np.concatenate([q, q[:1] + q[1:2]]), rng.normal(size=(30, 20))):  # modes; one is the sum of two others; more modes than cells
        assert np.allclose(projection(inv.astype(np.float32)), np.linalg.pinv(inv.astype(np.float32).astype(np.float64)), atol=1e-8)


def test_banded_keeps_what_couples_near_degrees():
    deg = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
    op = np.random.default_rng(1).normal(size=(9, 9))
    b = Banded(op, deg, 1)
    m = np.where(np.abs(deg[:, None] - deg[None]) <= 1, op, 0)
    c = torch.randn(2, 3, 9)
    assert torch.allclose(b(c), c @ torch.tensor(m, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(b.transpose(c), c @ torch.tensor(m.T, dtype=torch.float32), atol=1e-5)
    assert b.lost == pytest.approx(((op - m) ** 2).sum() / (op**2).sum())


def test_transpose(world):
    R, sd, _ = world
    f = torch.randn(2, R.P, R.M) * torch.tensor(sd, dtype=torch.float32)[None, :, None]
    f[..., R.deg == 0] = 0
    y = torch.randn(2, 4 * R.P, R.M) / torch.tensor(np.tile(sd, 4), dtype=torch.float32)[None, :, None]
    a, b = (R.forward(f) * y).sum(), (f * R.transpose(y)).sum()
    assert abs(float(a - b)) < 1e-4 * abs(float(a))


def test_the_source_is_found_and_draws_have_its_covariance(world):
    R, sd, rng = world
    S = np.stack([np.diag(sd) @ (0.5 * np.eye(3) + 0.5) @ np.diag(sd)] * (R.N + 1))
    L = cholesky(S)
    gen = torch.Generator().manual_seed(0)
    g = R.shape(L, torch.randn(400, R.P, R.M, generator=gen))
    e = R.forward(g)
    size = torch.tensor(np.stack([np.sqrt((e[..., R.deg == n].double().numpy() ** 2).mean((0, 2))) for n in range(R.N + 1)], 1))
    exact = R.invert(e[:8], L, (1e-3 * size) ** 2, steps=300, tol=1e-5)
    assert float((exact - g[:8]).square().sum((0, 2)).div(g[:8].square().sum((0, 2))).max()) < 1e-3
    noise = (1.0 * size) ** 2  # errors that a constant source explains only half
    obs = e + torch.randn(e.shape, generator=gen) * noise[:, R.deg].sqrt().float()
    mean, draw = R.invert(obs, L, noise), R.invert(obs, L, noise, draw=gen)
    unit = torch.tensor(sd, dtype=torch.float32)[None, :, None]
    on = torch.tensor(R.deg > 0)
    cov = lambda x: torch.einsum("bpm,bqm->pq", (x / unit)[..., on], (x / unit)[..., on]) / (len(x) * int(on.sum()))  # noqa: E731
    want = torch.tensor(0.5 * np.eye(3) + 0.5, dtype=torch.float32)
    assert float((cov(draw) - want).abs().max()) < 0.08  # the draws have the sources' covariance
    assert float(cov(mean).diagonal().max()) < 0.9  # the answers themselves have less


def test_an_offset_is_told_from_a_source(world):
    R, sd, _ = world
    both = np.concatenate([sd, 0.5 * sd])
    L = cholesky(np.stack([np.diag(both**2)] * (R.N + 1)))
    gen = torch.Generator().manual_seed(3)
    u = R.shape(L, torch.randn(300, 2 * R.P, R.M, generator=gen))
    e = R.errors(u)
    size2 = torch.tensor(np.stack([(e[..., R.deg == n].double().numpy() ** 2).mean((0, 2)) for n in range(R.N + 1)], 1))
    got = R.invert(e[:8], L, 1e-6 * size2, steps=600, tol=1e-6)
    assert float((got - u[:8]).square().sum((0, 2)).div(u[:8].square().sum((0, 2))).max()) < 1e-2
    y = torch.randn(300, 4 * R.P, R.M, generator=gen)
    assert float((e * y).sum()) == pytest.approx(float((u * R.errors_transpose(y, 2 * R.P)).sum()), rel=1e-3)
    draw = R.invert(e + torch.randn(e.shape, generator=gen) * (0.3 * size2)[:, R.deg].sqrt().float(), L, 0.3 * size2, draw=gen)
    var = draw[..., torch.tensor(R.deg > 0)].square().mean((0, 2)) / torch.tensor(both, dtype=torch.float32) ** 2
    assert torch.allclose(var, torch.ones(6), atol=0.15)


@pytest.fixture(scope="module")
def moving(tmp_path_factory):
    """The same on the smallest meshes, in the moving frame: two layers' ζ, a row that stays; a day's wind."""
    from ncore.manifold import ManifoldOperators, SphereMesh
    from ncore.stochastic.response import Carrier
    rng = np.random.default_rng(0)
    mesh = SphereMesh.icosahedral(2)
    ops = ManifoldOperators(mesh)
    x = np.asarray(ops.unit_xyz.numpy(), np.float64)
    q = [np.ones(len(x)), *x.T, x[:, 0] * x[:, 1], x[:, 1] * x[:, 2], x[:, 0] * x[:, 2], x[:, 0] ** 2 - x[:, 1] ** 2, 3 * x[:, 2] ** 2 - 1]
    deg = np.array([0] + [1] * 3 + [2] * 5)
    inv = np.stack([v / np.sqrt((v**2).mean()) for v in q])
    P, N = 3, 2
    R = 0.15 * rng.normal(size=(N + 1, 4 * P, 6 * P))
    path = tmp_path_factory.mktemp("m") / "response.npz"
    np.savez(path, R=R.astype(np.float32), sd=np.array([1e-5, 1e-5, 1e-3]), amp=np.ones((P, N + 1)), inv=inv, fwd=np.linalg.pinv(inv), deg=deg, kinds=np.array(BLOCKS),
             layers=np.array([0, 1, -1]), mu=x[:, 2])
    car = Carrier(inv, deg)
    # rotation of the first layer about the axis at 45° a day, the second one at rest
    zeta = np.zeros((2, len(deg)), np.float32)
    zeta[0] = 2 * (np.pi / 4 / 86400.0) * x[:, 2] @ np.linalg.pinv(inv)
    return DayResponse(str(path)), car, zeta, x, inv


def test_a_layer_carries_its_source(moving):
    R, car, zeta, x, inv = moving
    i, w = car.departures(zeta, 6.0)
    lon = np.arctan2((x[i[0]] * w[0][..., None]).sum(1)[:, 1], (x[i[0]] * w[0][..., None]).sum(1)[:, 0])
    far = np.abs(x[:, 2]) < 0.8
    moved = (np.arctan2(x[:, 1], x[:, 0]) - lon + np.pi) % (2 * np.pi) - np.pi
    assert np.allclose(moved[far], np.pi / 16, atol=0.02)  # 45° a day are 11.25° in six hours, from the west
    assert np.allclose((x[i[1]] * w[1][..., None]).sum(1), x, atol=1e-6)
    f = torch.zeros(1, 3, len(R.deg))
    f[0, :, 1] = 1.0  # x = cos φ cos λ in every row
    flow = tuple(torch.tensor(q)[None] for q in car.flow(zeta))
    got = R._carried(f, flow)[3][0, :3]
    # the mean of a source carried eastward for 24 h at 45° a day: cos λ turns by half of it, less what the averaging takes
    want = np.array([np.sin(np.pi / 8) / (np.pi / 8)] * 1)
    size, angle = float(torch.hypot(got[0, 1], got[0, 2])), float(torch.atan2(got[0, 2], got[0, 1]))
    assert abs(angle - np.pi / 8) < 0.02 and abs(size - want[0]) < 0.06  # linear interpolation damps a little
    assert torch.allclose(got[1:], f[0, 1:], atol=1e-5)


def test_the_moving_transpose(moving):
    R, car, zeta, _, _ = moving
    gen = torch.Generator().manual_seed(0)
    flow = [np.stack([q, q]) for q in car.flow(zeta + np.random.default_rng(1).normal(size=zeta.shape).astype(np.float32) * 1e-6)]
    f, y = torch.randn(2, 3, len(R.deg), generator=gen), torch.randn(2, 12, len(R.deg), generator=gen) * 1e3
    f[..., 0] = 0
    f = f.requires_grad_()
    out = (R.leaves(f, flow) * y).sum()
    out.backward()
    assert torch.allclose(f.grad, R.transpose(y, flow))
    assert float((f.detach() * f.grad).sum()) == pytest.approx(float(out.detach()), rel=1e-4)


def test_memory_of_force_and_offset_is_read_off_the_errors(world):
    import day_noise
    R, sd, _ = world
    P, T = R.P, 1500
    S = np.stack([np.diag(np.concatenate([sd, 0.7 * sd])) ** 2] * (R.N + 1))
    L, gen, rho = cholesky(S), torch.Generator().manual_seed(3), torch.tensor([0.6] * P + [0.2] * P)[:, None]
    u = R.shape(L, torch.randn(T, 2 * P, R.M, generator=gen))
    for t in range(1, T):
        u[t] = rho * u[t - 1] + (1 - rho**2).sqrt() * u[t]
    y = R.errors(u)
    y = (y + 0.5 * y.std((0, 2), keepdim=True) * torch.randn(y.shape, generator=gen)).numpy()
    at = [slice(*np.where(R.deg == n)[0][[0, -1]] + np.array([0, 1])) for n in range(R.N + 1)]
    size2 = np.stack([(y[..., s] ** 2).mean((0, 2)) for s in at], 1)
    pair = np.stack([np.arange(T - 1), np.arange(1, T)], 1)
    lag = day_noise.memory(y, pair, S, R, lambda i: None, at, size2, draws=400)
    assert np.abs(lag[0, 1:] - 0.6).max() < 0.1 and np.abs(lag[1, 1:] - 0.2).max() < 0.1
