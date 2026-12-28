"""The + version's store, and the laws in closed form that are read from it (design.md §65.75)."""

import numpy as np
import pytest
import torch
from conftest import smooth

from ncore.plus.closure import DAY, Closure, Coefficients, Seeds, by_degree, lessons, through
from ncore.plus.store import (C, H, W, Climate, Feed, Store, Units, at, at_random, first_of, group, in_turn, moment, season, sunlight, year_of)

YEAR = 2015


def test_times():
    assert moment(first_of(2020)) == "2020-01-01 00Z" and year_of(first_of(2020) - 1) == 2019
    k = torch.tensor([first_of(2019) + 4 * 172 + 2, first_of(2019) + 4 * 172])  # 22 June, 12 and 00 UTC
    s = sunlight(k, torch.deg2rad(torch.tensor([23.4, -80.0])), torch.tensor([0.0, np.pi]))
    assert s[0, 0, 0] > 0.999 and s[1, 0, 1] > 0.999 and s[0, 0, 1] == 0 and s[:, 1].max() == 0
    assert float(season(k)[0]) == pytest.approx(2 * np.pi * 172 / 365, abs=0.03)


def test_store_and_feed(plus_root):
    d, ks, x = plus_root
    st, u = Store(d), Units(d)
    assert (st.have("state", [YEAR]) == ks).all() and st.years("state") == [YEAR]
    got = [(k, raw) for k, raw in Feed(st, [("state", 0), ("state", DAY)], in_turn(ks[:-DAY], 5), "cpu", workers=3)]
    assert torch.cat([k for k, _ in got]).tolist() == ks[:-DAY].tolist()
    assert torch.allclose(torch.cat([r[1] for _, r in got]).float(), x[DAY:], atol=2e-3)
    assert torch.allclose(u.state(got[0][1][0]), 5 + x[:5] * u.unit, atol=1e-2)
    need = torch.randn(2, C, H, W) * u.need_unit * 3
    assert (u.need(u.pack(need)) - need).abs().div(u.need_unit + need.abs()).max() < 0.04
    a, b = (list(map(tuple, at_random(ks, 4, 12, 3, start=s))) for s in (0, 7))
    assert a[7:] == b and sorted(sum(map(list, a[:5]), [])) == sorted(ks.tolist())
    assert (lessons(st, [YEAR]) == ks[DAY:-DAY]).all()


def test_climate(plus_root, tmp_path):
    d, ks, x = plus_root
    st, u = Store(d), Units(d)
    Climate.fit(st, u, [YEAR], str(tmp_path / "c.pt"), every_days=1, waves=0)
    c = Climate(str(tmp_path / "c.pt"))
    at_noon = ks % 4 == 2
    assert torch.allclose(c.table[2, 0], 5 + x[at_noon].mean(0) * u.unit, atol=2e-2)


def test_coefficients(plus_sphere):
    g, sphere = torch.Generator().manual_seed(1), plus_sphere
    f, x = Coefficients(sphere), smooth(sphere, 2, torch.Generator().manual_seed(2))
    assert torch.allclose(f.grid(f(x)), x, atol=2e-4)
    c = f(x)
    area = sphere.area
    wind = ((x[:, group("u")] ** 2 + x[:, group("v")] ** 2).mean(-1) * area).sum(-1)
    told = (sphere.power(c)[:, group("u")] + sphere.power(c)[:, group("v")]).sum(-1)
    assert torch.allclose(wind, told, rtol=2e-3)
    A = torch.randn(H, 2, C, generator=g)
    y = through(A, c)
    assert torch.allclose(y[1, 1, 3, 7], (A[7, 1] * c[1, :, 3, 7]).sum(), atol=1e-5)
    assert by_degree(c).shape == (H, C, 2 * H * 2)


def test_annihilation_is_found(plus_root, plus_sphere, tmp_path):
    d, ks, _ = plus_root
    st, u = Store(d), Units(d)
    law = Closure(u, Climate(st.path("climate.pt")), Coefficients(plus_sphere))
    law.fit(st, u, [YEAR], str(tmp_path / "closure.pt"), every_days=1, batch=5, doubt=0.02, log=lambda s: None)
    # truth − need = arrival; need = −0.1 of the truth's departure → −0.1 / 1.1 of the arrival's
    gone = law.decay("z500")
    assert gone[60:110].mean() == pytest.approx(0.1 / 1.1, abs=0.01) and gone[5:18].abs().max() < 0.02
    again = Closure(u, Climate(st.path("climate.pt")), Coefficients(plus_sphere), str(tmp_path / "closure.pt"))
    k = torch.as_tensor(ks[DAY:DAY + 2])
    x, y, need, before = (f(torch.from_numpy(st.read(n, k.numpy() + o))) for f, n, o in ((u.state, "state", 0), (u.state, "state", DAY), (u.need, "need", 0), (u.need, "need", -DAY)))
    left = need - again.known(k, x, y - need, before)
    assert left[:, at("t850")].square().mean() < 0.1 * need[:, at("t850")].square().mean()
    assert torch.allclose(again.rest_unit, law.rest_unit) and again.about["known"]["z500"] > 0.9


def test_seeds_have_the_covariance_of_the_rest(plus_sphere):
    g = torch.Generator().manual_seed(3)
    sphere = plus_sphere
    f = Coefficients(sphere)
    a, b = at("z500"), at("t500")

    def rest(n):
        c = sphere.draw(n, C, generator=g) * (sphere.degree + 5.0) ** -1.5
        c[:, b] = 0.8 * c[:, a] + 0.6 * c[:, b]
        return f.grid(c)

    law = Seeds(f)
    law.begin()
    for _ in range(3):
        law.add(rest(8))
    law.end(doubt=0.05)
    x, y = rest(12), law.draw(12, g)
    for q in (x, y):
        assert float((q[:, a] * q[:, b]).mean() / (q[:, a].std() * q[:, b].std())) == pytest.approx(0.8, abs=0.1)
    assert float(y[:, a].std() / x[:, a].std()) == pytest.approx(1, abs=0.1)
    assert float((y[:, a] * y[:, at("q700")]).mean() / (y[:, a].std() * y[:, at("q700")].std())) == pytest.approx(0, abs=0.12)
