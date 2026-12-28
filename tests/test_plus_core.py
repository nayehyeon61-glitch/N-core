"""One day of the core on the 1.5° grid without dense matrices (design.md §65.75)."""

import numpy as np
import pytest
import torch

from ncore.devcheck import DeviceCheck
from ncore.dynamics.sigma_dual import BlowUp
from ncore.plus.core import CoreDay
from ncore.plus.sphere import SparseMap, rows_of
from ncore.plus.store import CHANNELS, LEVELS, C, H, W, at, group


def an_atmosphere(B=1, seed=0):
    """A smooth, roughly balanced state on the grid: a jet in each hemisphere, a wave in it, dry-adiabatic nowhere."""
    lat = torch.deg2rad(torch.as_tensor(rows_of(H), dtype=torch.float32))[:, None]
    lon = torch.arange(W) * 2 * np.pi / W
    p = torch.tensor(LEVELS, dtype=torch.float32)[:, None, None]
    shape = (p / 1000).clamp_min(0.2) ** -0.5
    x = torch.zeros(B, C, H, W)
    u = 12 * torch.sin(2 * lat) ** 2 * shape + 3 * torch.cos(6 * lon) * torch.cos(lat) ** 6
    v = 4 * torch.sin(6 * lon + seed) * torch.cos(lat) ** 6 * torch.ones_like(p)
    t = (300 - 35 * torch.sin(lat) ** 2) * (p / 1000).clamp_min(0.22) ** 0.19 * torch.ones(W)
    x[:, group("u")], x[:, group("v")], x[:, group("t")] = u, v, t
    x[:, group("q")] = 0.01 * (p / 1000) ** 3 * torch.cos(lat) ** 2
    x[:, group("z")] = -287 * 260 * torch.log(p / 1000)
    x[:, at("sp")] = 1e5 - 300 * torch.sin(lat) ** 2
    x[:, at("t2m")] = t[-1]
    return x


def a_day(cache):
    t_ref = an_atmosphere()[0, group("t")].mean((-1, -2)).numpy()
    ground = {"orography": np.zeros((H, W), np.float32), "land": np.zeros((H, W), np.float32)}
    return CoreDay(ground, t_ref, level=3, oro_path="none", cache=cache)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return str(tmp_path_factory.mktemp("faces"))


@pytest.fixture(scope="module")
def day(cache):
    return a_day(cache)


def test_a_day_moves_the_air_and_keeps_the_rest(day):
    x = an_atmosphere(2)
    x[1, group("v")] *= -1
    normal = x[:, group("t")]
    y = day(x, normal)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert torch.equal(y[:, at("t2m")], x[:, at("t2m")]) and float(y[:, group("q")].min()) >= 0
    moved = (y - x)[:, at("v500")].abs().max()
    assert 0.5 < float(moved) < 60
    area = torch.cos(torch.deg2rad(torch.as_tensor(rows_of(H), dtype=torch.float32)))[:, None]
    mass = lambda s: float((s[:, at("sp")] * area).mean() / area.mean())  # noqa: E731
    assert mass(y) == pytest.approx(mass(x), rel=2e-4)
    alone = day(x[:1], normal[:1])
    assert float((alone - y[:1]).abs().amax()) < 1e-2 * float((y - x)[:, group("z")].abs().amax())  # the days of a batch do not see each other


def test_the_states_on_the_way(day):
    x = an_atmosphere()
    on = day(x, x[:, group("t")], on_the_way=4)
    assert len(on) == 4 and torch.equal(on[-1], day(x, x[:, group("t")]))
    six = day(x, x[:, group("t")], hours=6.0)
    assert torch.allclose(six, on[0], atol=1e-3 * float(on[0].abs().max()))


def test_everything_moves_with_the_module(cache, monkeypatch):
    monkeypatch.setenv("NCORE_STENCIL", "gather")  # the compressed rows are the CPU's
    x, day = an_atmosphere(), a_day(cache)
    for m in day.modules():
        if isinstance(m, SparseMap):
            m._made = None  # as after a move: the tensor is made where the arrays are
    with DeviceCheck(models=[day], inputs=[x]) as c:
        day(x, x[:, group("t")])
    assert not c.sites and not c.host, c.report()


def test_the_channels():
    assert C == 67 and CHANNELS[at("t850")] == "t850" and group("q") == slice(52, 65)


def test_a_day_that_does_not_hold_is_taken_again(day, monkeypatch):
    """With a half and with a quarter of the step; then it is given up."""
    x, asked = an_atmosphere(), []

    def go(x, normal_t, hours, n, steps):
        asked.append(steps)
        if len(asked) == 1:
            raise BlowUp("too fast")
        return [x * (float("nan") if len(asked) == 2 else 1.0)]

    monkeypatch.setattr(day, "_go", go)
    assert torch.equal(day(x, None), x) and asked == [16, 32, 64]
    monkeypatch.setattr(day, "_go", lambda x, *a: [x * float("nan")])
    with pytest.raises(BlowUp):
        day(x, None)
