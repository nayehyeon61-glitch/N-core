"""The refined field drawn on the board (ncore/stochastic/downscale.py)."""
import numpy as np
import pytest
import torch

from ncore.stochastic import downscale as ds
from ncore.stochastic.refined import ROWS, Board

LAT, LON = np.arange(-90, 90.1, 1.5), np.arange(0, 360, 1.5)
CLAT, CLON = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64)


@pytest.fixture(scope="module")
def sphere():
    return ds.Sphere(LAT, len(LON))


def test_what_the_core_holds_is_a_projection(sphere):
    y = torch.randn(2, 2, 121, 240, generator=torch.Generator().manual_seed(0))
    y[..., 0, :], y[..., -1, :] = 0.3, -0.2
    x = sphere.low(y, 25)
    assert torch.allclose(sphere.low(x, 25), x, atol=1e-4) and float(sphere.power(sphere.coef(x))[..., 26:].max()) < 1e-6
    assert abs(float(((y - x) * x * sphere.area[:, None]).sum(-2).mean())) < 1e-2 * float((x * x * sphere.area[:, None]).sum(-2).mean())


def test_harmonics_are_known_again_and_noise_has_its_power(sphere):
    g = torch.Generator().manual_seed(2)
    p = np.zeros((120, 2, 2))
    for n, (a, b, r) in {3: (1.0, 0.5, 0.6), 40: (0.3, 2.0, -0.5), 90: (0.2, 0.1, 0.0)}.items():
        p[n] = [[a, r * np.sqrt(a * b)], [r * np.sqrt(a * b), b]]
    y = ds.Normal(sphere, p)(64, g)
    a = sphere.coef(y)
    assert torch.allclose(sphere.grid(a), y, atol=0.02)
    v = sphere.power(a[:, 0], a[:, 1]).mean(0)
    for n in (3, 40, 90):
        for i, j in ((0, 0), (1, 1), (0, 1)):
            q = float(sphere.power(a[:, i], a[:, j]).mean(0)[n])
            assert abs(q - p[n][i, j]) < 0.2 * np.sqrt(p[n][i, i] * p[n][j, j]) + 1e-3
    assert float(v[[2, 5, 41, 89]].abs().max()) < 1e-3
    assert abs(float((y[:, 0] ** 2 * sphere.area[:, None]).mean(0).mean(-1).sum()) - 1.5) < 0.25


def test_the_wind_of_a_solid_turn(sphere):
    la = np.deg2rad(LAT)
    zeta = torch.as_tensor(2 * 20 * np.sin(la) / ds.EARTH).float()[None, None, :, None].expand(1, 1, -1, 240)  # u = 20 cos φ
    u, v = sphere.wind(zeta)
    assert torch.allclose(u[0, 0, :, 7], torch.as_tensor(20 * np.cos(la)).float(), atol=0.05) and float(v.abs().max()) < 0.05


def small(net=True):
    g = np.random.default_rng(0)
    p = np.eye(6)[None] / (1 + np.arange(120)[:, None, None] / 10.0) ** 2
    la = np.broadcast_to(np.sin(np.deg2rad(LAT))[:, None], (121, 240))
    ck = dict(rows=ROWS, lat=LAT, lon=LON, clat=CLAT, clon=CLON, top=25, power=p, clim=np.zeros((4, 3, 6, 121, 240), np.float32),
              sd=np.ones((6, 121)) * 2, free=np.full(6, 0.4), full=np.stack([np.zeros(6), np.full(6, 3.0)]), static=np.stack([la, 1 - la**2, g.normal(size=(121, 240))]), net=dict(width=8))
    torch.manual_seed(0)
    r = ds.Refiner(ck)
    if net:
        for q in r.flow.net.last.parameters():
            torch.nn.init.normal_(q, std=0.1)
    return r


def board(g, B=1):
    """Some pairs at their places, no two of them at one point."""
    z = torch.rand(B, 12, 32, 64, generator=g) * (torch.rand(B, 12, 32, 64, generator=g) < 0.3)
    return torch.cat([z, 0.48 * (2 * torch.rand(B, 24, 32, 64, generator=g) - 1)], 1)


def test_the_pairs_lie_on_the_refined_grid_where_the_board_says():
    r, z = small(), torch.zeros(1, 36, 32, 64)
    z[0, 5, 20, 63], z[0, 12 + 10, 20, 63], z[0, 12 + 11, 20, 63] = 0.7, 0.25, 0.5  # half a cell to the east of the last column: at 357.1875° E
    p = r.pairs(z)
    at = torch.nonzero(p[0])
    assert at.tolist() == [[5, int(np.abs(LAT - (CLAT[20] + 0.25 * 5.625)).argmin()), 238]] and float(p.max()) == pytest.approx(0.7)
    f = torch.randn(2, 6, 121, 240, generator=torch.Generator().manual_seed(7))
    f[..., 0, :], f[..., -1, :] = 0.0, 0.0  # the deepest pairs of a field that ``refined.Board`` finds, and nothing but them
    d, where = Board(LAT, LON, CLAT, CLON, np.ones((6, 121)), moments=False)(f, places=True)
    p = r.pairs(torch.cat([torch.log1p(d[:, :, :2]).flatten(1, 2), where.flatten(1, 3)], 1))[..., 1:-1, :]
    high, low, f = p[:, ::2], p[:, 1::2], f[..., 1:-1, :]
    assert float(f[high > 0.5].min()) > 0 and float(f[low > 0.5].max()) < 0 and 1500 < int((p > 0).sum()) / 24 < 2048


def test_every_draw_keeps_what_the_coarse_state_says():
    r = small()
    g = torch.Generator().manual_seed(3)
    x, S = r.low(torch.randn(2, 6, 121, 240, generator=g)), torch.tensor([[1.0, 0.3, 0.9], [1.0, -1.0, 0.0]])
    z = board(g, 2)
    y = r.draw(x, S, [0, 3], z, steps=2, generator=g, guide=1.5)
    assert y.shape == (2, 6, 121, 240) and torch.allclose(r.low(y), x, atol=2e-3) and float((y - x).std()) > 0.1
    assert float((y[..., [0, -1], :] - y[..., [0, -1], :1]).abs().max()) < 1e-4


def test_the_board_matters_only_where_it_is_told():
    r = small()
    x, S, z = torch.zeros(1, 6, 121, 240), torch.tensor([[1.0, 1.0, 0.0]]), board(torch.Generator().manual_seed(9))
    start = r.start(1, torch.Generator().manual_seed(4))
    at = lambda b: r.draw(x, S, [1], b, steps=1, start=start)  # noqa: E731
    more = torch.cat([z[:, :12] * 1.5, z[:, 12:]], 1)
    assert float((at(z) - at(more)).abs().max()) > 1e-3
    assert torch.equal(r.known(x, S, [1], z, told=torch.tensor([False])), r.known(x, S, [1]))


def test_without_a_network_the_noise_stays_as_it_is():
    r = small(net=False)
    x, S = torch.zeros(1, 6, 121, 240), torch.tensor([[1.0, 1.0, 0.0]])
    w = r.start(1, torch.Generator().manual_seed(5))
    assert torch.allclose(r.draw(x, S, [1], steps=1, start=w), w * r.sd * r.free, atol=1e-3)


def test_the_mirrored_world_is_told_as_the_true_one_would_be():
    """What the flow is told of the mirrored state is the mirror image of what it is told of the state."""
    r = small()
    g = torch.Generator().manual_seed(6)
    r.static[2] = 0.5 * (r.static[2] + r.static[2].flip(0))  # an earth whose mountains are the same on both sides
    x = ds.Normal(r.sphere, (np.arange(120) < 26)[:, None, None] * np.eye(6)[None] / 26)(1, g)
    z, S, kinds = board(g), torch.tensor([[1.0, 0.6, -0.8]]), [1, 0, 3, 2, 5, 4, 6, 7, 8, 9, 10, 11]
    other = torch.cat([z[:, kinds], (z[:, 12:].view(1, 12, 2, 32, 64) * torch.tensor([-1.0, 1.0])[:, None, None])[:, kinds].flatten(1, 2)], 1).flip(-2)
    a = r.known(x, S, [2], z)
    b = r.known((x * r.spin).flip(-2), S * torch.tensor([1.0, -1.0, -1.0]), [2], other)
    a = a[:, r.order].flip(-2) * r.sign
    assert torch.allclose(a, b, atol=1e-3)
    w, t = r.start(1, g), torch.tensor([0.3])
    assert torch.allclose(r.way(w, t, a, torch.tensor([False])), r.way(w, t, a))


def test_fields_ride_the_wind(sphere):
    lat, lon = torch.deg2rad(sphere.lat)[:, None], 2 * np.pi * torch.arange(240) / 240
    spin, seconds = 2 * np.pi / (10 * 86400), 21600.0  # once around in ten days
    u = (spin * ds.EARTH * lat.cos()).expand(1, 1, 121, 240)
    f = lambda t: (torch.cos(9 * (lon - spin * t)) * lat.cos() ** 9 + lat.sin()).expand(1, 1, 121, 240)  # noqa: E731
    assert float((ds.carried(sphere.lat, f(0), u, 0 * u, seconds) - f(seconds)).abs().max()) < 3e-3
    north = (spin * ds.EARTH * lon.cos()).expand(1, 1, 121, 240)  # over the poles: a turn about the axis 90° W – 90° E
    east = (spin * ds.EARTH * lon.sin() * lat.sin()).expand(1, 1, 121, 240)
    x = lambda a: torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin() * torch.ones(240)])[a]  # noqa: E731
    c, s = np.cos(spin * seconds), np.sin(spin * seconds)
    g = ds.carried(sphere.lat, x(2).expand(1, 1, 121, 240), east, north, seconds)
    assert float((g - (c * x(2) - s * x(0))).abs().max()) < 3e-3


def test_the_noise_keeps_its_strength_while_it_lives():
    r, g = small(), torch.Generator().manual_seed(2)
    C, none = r.covariance, torch.zeros(120, 6, 6, dtype=torch.float64)
    D = torch.cat([torch.cat([C, none], 2), torch.cat([none, torch.eye(6).double().expand(120, 6, 6)], 2)], 1)
    r.lives["noise"] = r.life(np.ones(6), torch.cat([0.6 * C, none], 2), D)
    w, still = r.start(8, g), r.sky(torch.zeros(8, 6, 121, 240), torch.zeros(8, 3), [0] * 8)
    old, size = w, float(w.square().mean())
    for _ in range(3):
        w = r.live(w, still, still, generator=g)
    assert abs(float(w.square().mean()) / size - 1) < 0.1 and abs(float((w * old).mean()) / size - 0.6**3) < 0.05


def test_the_way_back_finds_the_noise():
    r, g = small(), torch.Generator().manual_seed(4)
    x, S, z = r.low(torch.randn(1, 6, 121, 240, generator=g)), torch.tensor([[1.0, 0.0, 1.0]]), board(g)
    w = r.start(1, g)
    y = r.draw(x, S, [2], z, steps=6, start=w)
    assert float((r.noise_of(y, S, [2], z, steps=6) - w).std()) < 0.03 * float(w.std())


def test_the_core_s_maps_are_read_on_the_refined_grid(sphere):
    g, core = torch.Generator().manual_seed(1), ds.Sphere(CLAT, 64, 30)
    a = torch.view_as_complex(torch.randn(2, 2, 31, 31, 2, generator=g)) * (torch.arange(31) >= torch.arange(31)[:, None])
    a[:, :, 0] = a[:, :, 0].real + 0j
    assert torch.allclose(core.coef(core.grid(a)), a, atol=2e-3)
    ck = dict(lat=CLAT, lon=CLON, gain=np.full((2, 26), 2.0), size=np.array([1.0, 3.0]), offset=np.zeros((4, 3, 2, 26, 26), complex))
    x = ds.Reading(ck, sphere)(core.grid(a), torch.ones(2, 3), [0, 1])
    assert torch.allclose(sphere.coef(x)[..., :26, :26], a[..., :26, :26] * 2 * torch.tensor([1.0, 3.0])[:, None, None], atol=1e-2)


def test_transport_of_a_wave_and_what_a_coarse_core_lacks():
    ball, h, w = ds.Sphere(np.linspace(-90, 90, 121), 240), 121, 240
    lam, om, m, n = 2 * np.pi / w * torch.arange(w).float(), 1e-6, 4, 9
    P = torch.as_tensor(ds.legendre(n, np.linspace(-90, 90, 121))[m, n]).float()[:, None]
    wave, turned = P * torch.cos(m * lam), -m * P * torch.sin(m * lam)
    # a Rossby–Haurwitz wave only drifts west: −V · ∇(ζ + f) = 2 Ω / (n (n + 1)) ∂ζ/∂λ; what it carries at rest in its own lines stays
    f = torch.stack([wave, wave])[None]
    d = ds.transport(ball, f)[0]
    want = 2 * 7.292e-5 / (n * (n + 1)) * turned
    assert (d[0] - want).abs().max() < 2e-3 * want.abs().max() and d[1].abs().max() < 2e-3 * want.abs().max()
    # air that turns as a whole carries a wave around
    solid = (2 * om * 1e5 * torch.sin(torch.deg2rad(ball.lat)))[:, None].expand(h, w)
    d = ds.transport(ball, torch.stack([solid, wave])[None])[0, 1]
    assert (d + om * turned).abs().max() < 2e-3 * om * m * wave.abs().max()
    # nothing is lacking where nothing is smaller, and small waves alone do carry something into the large ones
    g = torch.Generator().manual_seed(0)
    x = ball.low(torch.randn(1, 2, h, w, generator=g), 20)
    assert ds.missing(ball, x, 20).abs().max() < 1e-3 * ds.transport(ball, x).abs().max()
    y = x + torch.randn(1, 2, h, w, generator=g)
    lost = ds.missing(ball, y, 20)
    assert lost.abs().max() > 0 and torch.allclose(ball.low(lost, 20), lost, atol=1e-3 * float(lost.abs().max()))
