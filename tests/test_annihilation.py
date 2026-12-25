"""The annihilation of the day's end (ncore/stochastic/annihilation.py, scripts/topo/day_annihilation.py, design.md §65.32)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_day_parts import FORCE, model, rows, state  # noqa: F401 (rows: a fixture)

from ncore.stochastic.annihilation import Annihilation, Blocks, slices

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def field(rows_, P=3):
    pi = model(rows_[0]).pi
    deg = np.asarray(pi.deg)
    return SimpleNamespace(deg=pi.deg, inv=pi.inv, fwd=pi.fwd, P=P, seasonal=lambda c, doy: c[0].expand(len(doy), -1, -1)), deg


def test_blocks_are_products_with_sin_latitude_and_the_eastward_derivative(rows):  # noqa: F811
    from ncore.manifold import ManifoldOperators, SphereMesh
    pi, deg = field(rows)
    x, y, mu = np.asarray(ManifoldOperators(SphereMesh.icosahedral(2)).unit_xyz, np.float64).T
    f = np.stack([x, y, x * mu])  # ∂_λ x = −y, ∂_λ y = x
    b = Blocks(pi.inv, pi.fwd, deg)(torch.tensor(f, dtype=torch.float32)[None] @ pi.fwd.float())[0] @ pi.inv.float()
    want = np.concatenate([f, [-y, x, -y * mu], f * mu, np.array([-y, x, -y * mu]) * mu, f * mu**2, np.array([-y, x, -y * mu]) * mu**2])
    assert np.abs(b.numpy() - want).max() < 0.08


def test_what_goes_with_the_state_is_taken_off_and_the_rest_keeps_the_variance(rows):  # noqa: F811
    import day_annihilation as da
    pi, deg = field(rows)
    rng, P, at, T = np.random.default_rng(0), pi.P, slices(deg), 400
    blocks = Blocks(pi.inv, pi.fwd, deg)
    f, x = (rng.normal(size=(T, P, len(deg))).astype(np.float32) for _ in range(2))
    c = torch.cat([blocks(torch.tensor(f)), blocks(torch.tensor(x))], 1).numpy()
    D = 0.05 * rng.normal(size=(len(at), P, c.shape[1]))
    D[:, range(P), range(P)] -= 0.5
    r = 0.7 * rng.normal(size=f.shape)
    e = np.zeros(f.shape)
    for n, m in enumerate(at):
        e[..., m] = np.einsum("pq,tqm->tpm", D[n], c[..., m]) + r[..., m]
    for n in range(1, len(at)):
        u, v, g = (z[..., at[n]].transpose(1, 0, 2).reshape(z.shape[1], -1).astype(np.float64) for z in (c, e, f))
        G, H, E = u @ u.T, v @ u.T, (v**2).sum(1)
        d = da.solve(G, H, 1e-6)
        assert np.abs(da.left(d, G, H, E) / v.shape[1] - 0.49).max() < 0.12
        o, out = ((g + v) ** 2).sum(1), ((g + d @ u) ** 2).sum(1)
        assert np.abs((out + da.left(d, G, H, E)) / o - 1).max() < 1e-3
    tables = {"D": torch.tensor(D).expand(4, -1, -1, -1), "forecast": torch.zeros(4, 3, P, pi.inv.shape[1]), "start": torch.zeros(3, P, pi.inv.shape[1])}
    got = Annihilation(tables, pi)([torch.tensor(f[:2]) @ pi.inv.float()] * 4, torch.tensor(x[:2]) @ pi.inv.float(), torch.tensor([0, 0]))
    assert np.abs((got[3] @ pi.fwd.float()).numpy() - (e - r)[:2]).max() < 0.02


def test_the_mass_is_created_with_the_wind_on_both_hemispheres(rows):  # noqa: F811
    """Low pressure where the vorticity is cyclonic, which has opposite signs on the two sides of the equator: a covariance per
    degree does not see it, ``Creation`` with its tie draws it."""
    import day_end as de
    from ncore.stochastic.day_operator import Creation
    pi, deg = field(rows)
    at, T, P = slices(deg), 800, 3  # vorticity, temperature, ln p_s; for the end and for the mean of the day
    blocks = Blocks(pi.inv, pi.fwd, deg)
    w = np.random.default_rng(0).normal(size=(T, 2 * P, len(deg))).astype(np.float32)
    w[..., deg == 0] = 0  # nothing is created in the mean of the sphere
    signed = lambda c: blocks(torch.as_tensor(c[:, [0, P]])).numpy()[:, 4:8]  # noqa: E731  sin φ × and sin φ ∂_λ of the two vorticities
    b = signed(w)
    w[:, 2], w[:, 4] = -1.2 * b[:, 0] + 0.5 * w[:, 2], 0.4 * b[:, 3] + 0.8 * w[:, 4]
    S0 = np.stack([np.zeros((2 * P, 2 * P))] + [np.einsum("tpm,tqm->pq", w[..., s], w[..., s]) / (T * (s.stop - s.start)) for s in at[1:]])
    assert np.abs(S0[2:, 2, 0]).max() < 0.05
    S, tie, lead = de.balanced(w, np.arange(T) < 600, at, {"zeta": (0, 1)}, {"inv": pi.inv, "fwd": pi.fwd, "deg": deg}, S0)
    assert lead == [0, P] and np.allclose(S[1:, 2, 2], 0.25, atol=0.03) and not S[:, 0, 1:3].any()
    x = Creation(S, deg, pi.inv, pi.fwd, tie, lead)(torch.randn(T, 2 * P, len(deg), generator=torch.Generator().manual_seed(1))).numpy()
    corr = lambda c, p, q: (c[:, p] * signed(c)[:, q]).sum() / np.sqrt((c[:, p] ** 2).sum() * (signed(c)[:, q] ** 2).sum())  # noqa: E731
    for p, q in ((2, 0), (4, 3), (1, 0), (5, 1)):
        assert abs(corr(x, p, q) - corr(w, p, q)) < 0.03
    assert corr(x, 2, 0) < -0.7
    size = lambda c: np.stack([(c[..., s] ** 2).mean((0, 2)) for s in at[1:]])  # noqa: E731
    assert np.abs(size(x) / size(w) - 1).max() < 0.12


def test_the_next_day_sets_out_from_what_is_left(rows, tmp_path):  # noqa: F811
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    V = t["xbar"].shape[-1]
    D = torch.zeros(4, t["n_max"] + 1, P, 12 * P)
    D[3, 1:, range(L, 2 * L), range(L, 2 * L)] = -1.0  # the day's end loses its temperature waves …
    D[3, 1:, range(L, 2 * L), range(6 * P + L, 6 * P + 2 * L)] = 0.5  # … and has half of the start's instead
    torch.save({**t, "annihilation": {"D": D, "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    m, m0 = model(str(tmp_path / "a.pt")), model(plain)
    waves = lambda m, s: (m.pi.pack_state(s) @ m.pi.fwd)[:, L:2 * L, 1:]  # noqa: E731
    with torch.no_grad():
        y, y0 = m(state(), FORCE), m0(state(), FORCE)
        start, end = waves(m, m.began[0]), waves(m, m._last[3])
        assert float(waves(m0, m0.passed[-1]).abs().max()) > 10 * float((end - 0.5 * start).abs().max())
        assert torch.equal(m.passed[0].temp, m0.passed[0].temp) and not torch.equal(y["t"], y0["t"])
        m(y, FORCE)  # goes on from there
        assert float((waves(m, m._last[3]) - 0.5 * end).abs().max()) < 0.02 * float(start.abs().max())


def test_every_day_is_a_first_day(rows, tmp_path):  # noqa: F811
    """With a balance at the start: what it takes is in what is handed out, and the second day is the forecast that a start
    from the first day's end gives."""
    plain, _, P, _ = rows
    t = torch.load(plain, weights_only=False)
    V = t["xbar"].shape[-1]
    D = torch.zeros(4, t["n_max"] + 1, P, 12 * P)
    D[:, 1:, range(P), range(P)] = -0.1
    torch.save({**t, "annihilation": {"D": D, "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    m = model(str(tmp_path / "a.pt"), initialization="nnmi")
    rows_ = lambda s: m.pi.pack_state(s)  # noqa: E731
    with torch.no_grad():
        y = m(state(), FORCE)
        e0, s0 = m.began
        held = rows_(e0) - rows_(s0)
        assert float(held.abs().max()) > 0
        _, _, grid, mesh = m._last
        assert torch.allclose(rows_(mesh), rows_(m.passed[-1]) + held, atol=1e-6 * float(rows_(mesh).abs().max()))
        z = m(y, FORCE)
        other = model(str(tmp_path / "a.pt"), initialization="nnmi")
        other.encode = lambda x: mesh  # an analysis that is this state
        w = other(grid, FORCE)
    assert all(torch.allclose(z[k], w[k]) for k in ("t", "u", "q", "sp"))


def test_what_the_day_before_needed_is_read_and_carried_on(rows, tmp_path):  # noqa: F811
    """The third input: given for the first day, afterwards what the core itself was given at the end of its last day. The
    rest of the yearly error is added every day and is not part of it."""
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    V = t["xbar"].shape[-1]
    D = torch.zeros(4, t["n_max"] + 1, P, 18 * P)
    D[3, 1:, range(L, 2 * L), range(12 * P + L, 12 * P + 2 * L)] = 0.5
    rest = torch.zeros(4, 3, P, V)
    rest[3, 0, L:2 * L] = 0.25
    torch.save({**t, "annihilation": {"D": D, "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V), "rest": rest}}, tmp_path / "a.pt")
    m, m0 = model(str(tmp_path / "a.pt")), model(plain)
    x, y_, _ = torch.tensor(np.asarray(xyz_of(2)), dtype=torch.float32).T
    e = torch.zeros(2, P, V)
    e[:, L:2 * L] = x**2 - y_**2  # a wave of degree 2
    m.yesterday = e
    T = slice(L, 2 * L)
    with torch.no_grad():
        y, _ = m(state(), FORCE), m0(state(), FORCE)
        assert torch.allclose(m.needed[:, T], 0.5 * e[:, T], atol=0.02) and float(m.needed[:, :L].abs().max()) < 1e-6
        assert torch.allclose(m._last[3].temp - m0.passed[-1].temp, m.needed[:, T].to(m._last[3].temp) + 0.25, atol=5e-3)
        m(y, FORCE)
        assert torch.allclose(m.needed[:, T], 0.25 * e[:, T], atol=0.02)
        m(state(), FORCE)  # a new forecast: the given past again
        assert torch.allclose(m.needed[:, T], 0.5 * e[:, T], atol=0.02)


def xyz_of(level):
    from ncore.manifold import ManifoldOperators, SphereMesh
    return ManifoldOperators(SphereMesh.icosahedral(level)).unit_xyz


def test_a_forecast_is_told_what_the_day_before_it_needed(rows, tmp_path):  # noqa: F811
    from ncore.forecast import Forecaster
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    rest = torch.zeros(4, 3, P, V)
    rest[3, 0] = 0.25
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 18 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V), "rest": rest}}, tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(2 * P), range(2 * P)] = 1.0
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    m = model(str(tmp_path / "a.pt"), operator={"file": str(tmp_path / "op.pt")})
    fc = Forecaster.__new__(Forecaster)
    fc.models, fc.cosz = {"w": m}, None
    today, yesterday = state(), {k: v * (1.01 if k == "t" else 1.0) for k, v in state().items()}
    one = lambda x: {k: v[1:] for k, v in x.items()}  # noqa: E731
    # the first of the two starts has no day before it
    fc._packed_past = lambda m, t0, b: (None, [False, True], one(yesterday), t0[1:] - 86400.0)
    assert fc.pi_warm_start(today, torch.tensor([86400.0 * 40, 86400.0 * 41]), members=2) == ["w"]
    with torch.no_grad():
        quiet = model(str(tmp_path / "a.pt"))
        quiet(one(yesterday), {"time": torch.tensor([86400.0 * 40])})
    want = m.pi.pack_state(m.encode(today))[1] - quiet.handed[-1][0] - 0.25
    assert m.yesterday.shape == (4, P, V) and not m.operator.silent
    assert float(m.yesterday[:2].abs().max()) == 0 and torch.allclose(m.yesterday[2], want, rtol=1e-3, atol=1e-3 * float(want.abs().max()))
    assert torch.equal(m.yesterday[2], m.yesterday[3])


def test_the_members_are_bred_before_a_forecast(rows, tmp_path):  # noqa: F811
    from ncore.forecast import Forecaster
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 18 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    fc, need, first = Forecaster.__new__(Forecaster), {}, {}
    today, days = {k: v[:1] for k, v in state().items()}, []

    def past(m, t0, b):
        days.append(b)
        return None, [True], {k: v * (1 + 0.003 * b if k == "t" else 1.0) for k, v in today.items()}, t0 - 86400.0 * b

    for lived in (0.0, 0.7):
        m = model(str(tmp_path / "a.pt"), operator={"file": str(tmp_path / "op.pt"), "lived": lived, "breed": 2})
        fc.models, fc.cosz, fc._packed_past = {"w": m}, None, past
        days.clear()
        assert fc.pi_warm_start(today, torch.tensor([86400.0 * 40]), members=4) == ["w"]
        need[lived], first[lived] = m.yesterday, m.operator.first
        assert not m.operator.silent and m.pi.noise == model(plain).pi.noise
    assert days[-2:] == [1, 2] and first[0.0] is None
    assert torch.equal(need[0.0], need[0.7])  # what the day before needed is as it was
    d = first[0.7]
    assert d.shape == (4, 2 * P, V) and float(d.abs().max()) > 0 and float(d.sum(0).abs().max()) < 1e-3 * float(d.abs().max())
    rms = lambda v: float(v[:, L:2 * L].square().mean().sqrt())  # noqa: E731
    assert 0.03 < rms(d[:, :P]) < 0.3  # one day's creation (a tenth of a degree), a day later
    with torch.no_grad():
        y = m({k: v.repeat_interleave(4, 0) for k, v in today.items()}, {"time": torch.full((4,), 86400.0 * 40)})
    w = m.created[:, :P]
    assert float(w.sum(0).abs().max()) < 1e-3 * float(w.abs().max()) and 0.05 < rms(w) < 0.2 and torch.isfinite(y["t"]).all()
    e = m.operator.departures(m.grown)[:, :P]
    assert float(e.abs().max()) < 1e-3 * rms(d[:, :P])  # the members of the forecast itself set out as one


def end_network(path, P, L, unit):
    from test_day_parts import LAT, LON

    from ncore.manifold import ManifoldOperators, SphereMesh
    from ncore.stochastic.panel import FULL, UNet, grid_to_cells, start_signs
    torch.manual_seed(1)
    n, sg = len(start_signs()), np.where(np.arange(P) < L, -1.0, 1.0)
    cin = n + 2 * P + 6
    net = UNet(cin, 4 * P, 8)
    torch.nn.init.normal_(net.last.weight, std=0.3)
    xyz = np.asarray(ManifoldOperators(SphereMesh.icosahedral(2)).unit_xyz, np.float64)
    W = grid_to_cells(LAT, LON, xyz)
    keep = {v: {"clim": np.zeros((3, 1 if v == "sp" else 13, 32, 64), np.float32), "sd": np.full(1 if v == "sp" else 13, 1e5 if v in ("z", "sp") else 300.0),
                "full_mean": np.zeros(len(FULL)), "full_sd": np.full(len(FULL), 300.0)} for v in ("u", "v", "t", "q", "z", "sp")}
    torch.save({"state": net.state_dict(), "cin": cin, "cout": 4 * P, "width": 8, "blocks": 1, "keep": {"start": keep, "arrival": np.full(P, 300.0), "last": np.full(P, 1.0)}, "xyz": xyz,
                "unit": torch.full((2 * P,), unit), "cells_to_grid": (W / W.sum(0).clip(1e-9)).T, "sign": np.concatenate([start_signs(), sg, sg]),
                "out_signs": np.concatenate([sg, sg, np.ones(2 * P)]), "lat": LAT, "lon": LON, "land": np.zeros((32, 64)), "height": np.zeros((32, 64))}, path)
    return str(path)


def test_panel_and_creation_act_on_the_end_and_the_mean_of_the_day(rows, tmp_path):  # noqa: F811
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    a = str(tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)  # a tenth of a degree at the day's end …
    S[1:, range(P + L, P + 2 * L), range(P + L, P + 2 * L)] = 4 * S[1, L, L]  # … and twice that in the mean of the day
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    net = end_network(tmp_path / "net.pt", P, L, 5.0)
    m0, m1, m2, m3 = model(a), model(a, end_panel={"file": net}), model(a, operator={"file": str(tmp_path / "op.pt")}), \
        model(a, end_panel={"file": net}, operator={"file": str(tmp_path / "op.pt")})
    with torch.no_grad():
        y = [m(state(), FORCE) for m in (m0, m1, m2, m3)]
        end = [m._last[3].temp for m in (m0, m1, m2, m3)]
        mean, size = m1.end_panel(state(), torch.tensor([0, 0]), m1.pi.pack_state(m1.passed[-1]), torch.zeros(2, P, V))
        assert torch.allclose(end[1] - end[0], mean[:, L:2 * L].to(end[0]), atol=2e-3) and float(mean.abs().max()) > 0.01
        w = end[2] - end[0]  # two members: the same field with the other sign
        assert torch.allclose(w[0], -w[1], atol=1e-3) and 0.05 < float(w.std()) < 0.2
        assert 0.08 < float((y[2]["t"] - y[0]["t"])[:, 2:11].std()) < 0.4 and float((y[2]["t"] - y[0]["t"]).mean(0).abs().max()) < 1e-2
        both = end[3] - end[1]
        assert float(both.std()) > 0 and torch.allclose(both[0], -both[1], atol=0.05) and float(size.min()) > 0
        # what goes on is the end, not the mean of the day
        z = [m(q, FORCE) for m, q in zip((m0, m2), (y[0], y[2]))]
        assert torch.isfinite(z[1]["t"]).all() and not torch.equal(z[0]["t"], z[1]["t"])


def test_the_creation_is_brought_to_its_level(rows, tmp_path):  # noqa: F811
    """Factors by row and degree on the size of the creation, those of a forecast's first day and those of the days after it."""
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = S[1:, range(P + L, P + 2 * L), range(P + L, P + 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    net, gen, one = end_network(tmp_path / "net.pt", P, L, 0.05), torch.Generator().manual_seed(2), torch.ones(2 * P, N)
    ck = torch.load(net, weights_only=False)
    ck["unit"][:L] = ck["unit"][P:P + L] = 1e-7  # 1/s: a wind that the next day can start from
    torch.save(ck, net)
    f = {"first": 1 + torch.rand(2 * P, N, generator=gen), "later": 1 + torch.rand(2 * P, N, generator=gen)}

    def days(n=2, **kw):
        m = model(str(tmp_path / "a.pt"), end_panel={"file": net}, operator={"file": str(tmp_path / "op.pt"), **kw})
        m.pi.generator, out = torch.Generator().manual_seed(0), []
        with torch.no_grad():
            y = state()
            for _ in range(n):
                y = m(y, FORCE)
                out.append(m.created @ m.pi.fwd)
        return out

    def level(first, later, n=2):
        torch.save({"first": first, "later": later}, tmp_path / "level.pt")
        return days(n, level=str(tmp_path / "level.pt"))

    at, plain_days, same = pi.deg.long(), days(), lambda a, b: torch.allclose(a, b, atol=1e-5 * float(b.abs().max()))  # noqa: E731
    assert all(float(d[:, L:2 * L].abs().max()) > 0 for d in plain_days)
    assert all(torch.equal(a, b) for a, b in zip(level(one, one), plain_days))
    a, b = level(one, f["later"])  # the first day is what it was, and so is the state that the next one sets out from
    assert torch.equal(a, plain_days[0]) and same(b, plain_days[1] * f["later"].to(b)[:, at]) and not same(b, plain_days[1])
    assert same(level(f["first"], one)[0], plain_days[0] * f["first"].to(b)[:, at])
    with pytest.raises(ValueError):
        level(one[:P], one[:P])
    # a table for the second day and one for all that follow it
    c, d = level(one, torch.stack([one, f["later"]]), 4), days(4)
    assert torch.equal(c[1], d[1]) and same(c[2], d[2] * f["later"].to(b)[:, at]) and float((c[3] - d[3]).abs().max()) > 1e-3 * float(d[3].abs().max())


def test_the_vapour_has_rows_of_its_own(rows, tmp_path):  # noqa: F811
    """The humidity of the layers after the Π field's rows, in units of its anomalies' size at the place: what the day before
    needed of it is read, the day's end is moved by it (never below nothing), and the next day sets out from there."""
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V, Q = t["n_max"] + 1, t["xbar"].shape[-1], P + L
    size = 1e-4 * (1 + torch.arange(L))[:, None].expand(L, V)
    variance = torch.zeros(3, L, V)
    variance[0] = size**2
    D, rest = torch.zeros(4, N, Q, 18 * Q), torch.zeros(4, 3, Q, V)
    D[3, 1:, range(P, Q), range(12 * Q + P, 13 * Q)] = 0.5
    rest[3, 0, P:] = 0.25
    torch.save({**t, "annihilation": {"D": D, "forecast": torch.zeros(4, 3, Q, V), "start": torch.zeros(3, Q, V), "rest": rest, "vapour": variance}}, tmp_path / "a.pt")
    m, m0 = model(str(tmp_path / "a.pt")), model(plain)
    x, y_, _ = torch.tensor(np.asarray(xyz_of(2)), dtype=torch.float32).T
    e = torch.zeros(2, Q, V)
    e[:, P:] = x**2 - y_**2
    m.yesterday = e
    with torch.no_grad():
        y, _ = m(state(), FORCE), m0(state(), FORCE)
        assert m.pi.annihilation.P == Q and torch.allclose(m.needed[:, P:], 0.5 * e[:, P:], atol=0.02) and float(m.needed[:, :P].abs().max()) < 1e-6
        q, q0 = m._last[3].q, m0.passed[-1].q
        want = q0 + size.to(q0) * (0.5 * e[:, P:].to(q0) + 0.25)
        assert float(q0.min()) >= 0 and float(q.min()) >= 0 and float((want < 0).float().mean()) < 0.5
        assert torch.allclose(q, want.clamp_min(0), atol=0.03 * float(size.max())) and torch.equal(m._last[3].temp, m0.passed[-1].temp)
        z = m(y, FORCE)
        assert torch.allclose(m.needed[:, P:], 0.25 * e[:, P:], atol=0.02) and torch.isfinite(z["q"]).all()
    v = m.pi.annihilation.vapour
    dry = v.added(torch.full((1, L, V), 1e-5), torch.full((1, L, V), -9.0), torch.tensor([0]))
    assert float(dry.abs().max()) == 0


def test_the_humidity_lives_between_the_members_too(rows, tmp_path):  # noqa: F811
    from ncore.forecast import Forecaster
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V, Q = t["n_max"] + 1, t["xbar"].shape[-1], P + L
    variance = torch.zeros(3, L, V)
    variance[0] = 4e-8  # an anomaly of 0.2 g/kg
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, Q, 18 * Q), "forecast": torch.zeros(4, 3, Q, V), "start": torch.zeros(3, Q, V), "vapour": variance}}, tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * Q, 2 * Q))
    S[1:, range(P, Q), range(P, Q)] = 0.09 * 4 * np.pi * 6.371e6**2 / len(pi.deg)  # three tenths of the anomaly's size, nothing else
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    m = model(str(tmp_path / "a.pt"), operator={"file": str(tmp_path / "op.pt"), "lived": 0.7, "breed": 2})
    today = {k: v[:1] for k, v in state().items()}
    today["q"] = torch.full_like(today["q"], 2e-3)
    fc = Forecaster.__new__(Forecaster)
    fc.models, fc.cosz = {"w": m}, None
    fc._packed_past = lambda m, t0, b: (None, [True], today, t0 - 86400.0 * b)
    assert fc.pi_warm_start(today, torch.tensor([86400.0 * 40]), members=4) == ["w"]
    d = m.operator.first
    assert d.shape == (4, 2 * Q, V)
    rms = lambda v: float(v.square().mean().sqrt())  # noqa: E731
    assert 0.05 < rms(d[:, P:Q]) < 0.6 and rms(d[:, L:2 * L]) < 0.05  # the humidity's departures live, the temperature's hardly
    with torch.no_grad():
        y = m({k: v.repeat_interleave(4, 0) for k, v in today.items()}, {"time": torch.full((4,), 86400.0 * 40)})
    w = m.created[:, P:Q]
    assert 0.15 < rms(w) < 0.6 and float(w.sum(0).abs().max()) < 1e-3 * float(w.abs().max())
    q = m._last[3].q  # what goes on to the next day
    assert float(q.min()) >= 0 and 0.15 < rms(q - q.mean(0)) / 2e-4 < 0.6 and torch.isfinite(y["q"]).all()


def test_what_is_created_inside_the_day_has_followed_its_flow(rows, tmp_path):  # noqa: F811
    """A draw that enters the state at noon: the rest of the day is the day itself where nothing was drawn, and what was drawn
    has moved with the wind by the evening."""
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    pi, made = model(plain).pi, {}
    for name, size in (("nothing", 0.0), ("draw", 1.0)):
        S = np.zeros((N, 2 * P, 2 * P))
        S[1:, range(L, 2 * L), range(L, 2 * L)] = size * 0.09 * 4 * np.pi * 6.371e6**2 / len(pi.deg)  # 0.3 K in the state's rows
        S[1:, range(P + L, P + 2 * L), range(P + L, P + 2 * L)] = S[1:, range(L, 2 * L), range(L, 2 * L)] / 4
        torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / f"{name}.pt")
        for inside in (None, {"after": 0.5, "share": 0.0}, {"after": 0.5, "share": 1.0}):
            m = model(str(tmp_path / "a.pt"), operator={"file": str(tmp_path / f"{name}.pt"), **({} if inside is None else {"inside": inside})})
            m.pi.generator, seen = torch.Generator().manual_seed(0), []
            if inside is not None:
                whole = m.operator.grown_inside
                m.operator.grown_inside = lambda w, d, whole=whole, seen=seen: seen.append(d) or whole(w, d)
            with torch.no_grad():
                y = m(state(), FORCE)
            assert torch.isfinite(y["t"]).all() and (inside is None or seen[0].shape == m.created.shape)
            made[name, None if inside is None else inside["share"]] = m.created, seen
    assert float(made["nothing", 1.0][1][0].abs().max()) < 1e-3  # K, and a rounding error of the day's own increments
    w, _ = made["draw", None]
    assert torch.allclose(made["draw", 0.0][0], w, atol=1e-4 * float(w.abs().max()))
    r, (d,) = made["draw", 1.0]
    T = slice(L, 2 * L)
    corr = lambda a, b: float((a[:, T] * b[:, T]).sum() / (a[:, T].square().sum() * b[:, T].square().sum()).sqrt())  # noqa: E731
    assert abs(float(r[:, T].square().mean() / w[:, T].square().mean()) - 1) < 0.1 and corr(r, d) > 0.9  # one factor per degree
    assert 0.3 < corr(d, w) < 0.995  # what the flow has made of it is still that draw, and not the draw as it was
    assert float(d[:, P + L:P + 2 * L].square().mean()) < 0.5 * float(d[:, T].square().mean())  # half of the day went by without it


def test_the_panel_stays_inside_what_it_was_shown(rows, tmp_path):  # noqa: F811
    """A need of yesterday far beyond nature's asks for no more than the largest size nature ever asked for."""
    from ncore.stochastic.panel import limits, within
    x = np.random.default_rng(0).normal(size=(100, 2, 32, 64)).astype(np.float32)
    lim = limits(x)
    assert lim.shape == (2, 32) and np.array_equal(lim, lim[:, ::-1]) and torch.equal(within(torch.tensor(x), lim), torch.tensor(x))
    far = within(torch.tensor(10 * x), lim).abs()
    assert float(far.amax((0, 3)).sub(torch.tensor(lim)).abs().max()) < 1e-6 and torch.equal(within(torch.tensor(x), None), torch.tensor(x))
    plain, _, P, L = rows
    pi, net = model(plain).pi, end_network(tmp_path / "net.pt", P, L, 5.0)
    ck = torch.load(net, weights_only=False)
    ck["keep"]["limit"] = {"start": np.full((ck["cin"] - 2 * P - 6, 32), 9.0), "arrival": np.full((P, 32), 9.0), "last": np.full((P, 32), 9.0)}
    ck["range"] = np.stack([np.full((2 * P, 32), -1.0), np.full((2 * P, 32), 1.0)], -1)
    torch.save(ck, tmp_path / "held.pt")
    from test_day_parts import LEVELS

    from ncore.stochastic.panel import EndPanel
    need, end = 1e4 * torch.randn(2, P, pi.inv.shape[1]), torch.zeros(2, P, pi.inv.shape[1])
    free, held = (EndPanel(pi, f, LEVELS)(state(), torch.tensor([0, 0]), end, need) for f in (net, str(tmp_path / "held.pt")))
    assert float(held[1].max()) <= np.exp(0.5) + 1e-5 < float(free[1].max()) and float(held[1].min()) >= np.exp(-0.5) - 1e-5
    assert float(held[0].abs().max()) < 0.1 * float(free[0].abs().max())


def test_several_networks_make_one_panel(rows, tmp_path):  # noqa: F811
    """Every network's mean with its own weight for a row and degree, and the size between theirs."""
    from test_day_parts import LEVELS

    from ncore.stochastic.panel import end_panel
    plain, _, P, L = rows
    pi = model(plain).pi
    V, N = pi.inv.shape[1], int(pi.deg.max()) + 1
    two = [end_network(tmp_path / f"{k}.pt", P, L, 5.0) for k in ("one", "two")][1]
    ck = torch.load(two, weights_only=False)
    ck["state"] = {k: 1.5 * v if k.startswith("last") else v for k, v in ck["state"].items()}
    torch.save(ck, two)
    weight = np.stack([np.full((2 * P, N), 0.3), np.full((2 * P, N), 0.7)])
    weight[:, 1] = [[1.0], [0.0]]
    torch.save({"panels": ["one.pt", "two.pt"], "weight": weight}, tmp_path / "both.pt")
    a = state(), torch.tensor([0, 0]), torch.randn(2, P, V), torch.randn(2, P, V)
    (m1, s1), (m2, s2), (m, s) = (end_panel(pi, str(tmp_path / f"{k}.pt"), LEVELS)(*a) for k in ("one", "two", "both"))
    assert float((m1 - m2).abs().max()) > 0.01 and torch.allclose(m[:, 1], m1[:, 1], atol=1e-5)
    assert torch.allclose(m[:, 2:], 0.3 * m1[:, 2:] + 0.7 * m2[:, 2:], atol=1e-4) and torch.allclose(s, (s1 * s2) ** 0.5, rtol=1e-4)
    torch.save({"panels": ["one.pt", "two.pt"], "weight": weight, "sized": [True, False]}, tmp_path / "both.pt")  # the second one tells its mean alone
    both = end_panel(pi, str(tmp_path / "both.pt"), LEVELS)
    n, t = both(*a)
    assert torch.equal(n, m) and torch.allclose(t, s1, rtol=1e-5) and both.panels[0].to_modes is both.panels[1].to_modes
    fast = end_panel(pi, str(tmp_path / "both.pt"), LEVELS, half=True)(*a)
    assert not torch.equal(fast[0], n) and float((fast[0] - n).abs().max()) < 0.03 * float(n.abs().max()) and torch.allclose(fast[1], t, rtol=0.03)
    torch.save({**ck, "turns": 4}, two)  # asked with the globe turned by 0 ... 3 cells
    turned = end_panel(pi, two, LEVELS)
    assert turned.net.turns == 4 and not torch.allclose(turned(*a)[0], m2, atol=1e-3)


def test_a_place_may_read_the_network_for_itself(rows, tmp_path):  # noqa: F811
    """A readout of every place's own adds to the mean what it reads there, on the modes and with the factors by degree; the size stays."""
    from test_day_parts import LEVELS

    from ncore.stochastic.panel import EndPanel
    plain, _, P, L = rows
    pi = model(plain).pi
    ck = torch.load(end_network(tmp_path / "net.pt", P, L, 5.0), weights_only=False)
    F, HW = 2 * ck["width"] + 1, len(ck["lat"]) * len(ck["lon"])
    W = torch.zeros(HW, F, 2 * P)
    W[:, -1, 1] = torch.sin(torch.arange(HW) % len(ck["lon"]) * 2 * torch.pi / len(ck["lon"]))  # what is read off the map of ones: a wave around the globe
    gain = np.ones((2 * P, int(pi.deg.max()) + 1))
    gain[1] = 0.5
    for name, more in (("plain", {}), ("placed", {"place": {"weight": 4 * W.half(), "unit": 4 * torch.ones(F), "gain": torch.full(gain.shape, 3.0)}})):
        torch.save({**ck, "gain": gain, **more}, tmp_path / f"{name}.pt")
    a = state(), torch.tensor([0, 0]), torch.randn(2, P, pi.inv.shape[1]), torch.randn(2, P, pi.inv.shape[1])
    one, two = (EndPanel(pi, str(tmp_path / f"{k}.pt"), LEVELS) for k in ("plain", "placed"))
    (m, s), (n, t) = one(*a), two(*a)
    wave = 3 * 0.5 * (W[:, -1, 1] @ one.to_modes.float()) @ pi.inv.float() * float(ck["unit"][1])
    assert torch.equal(s, t) and torch.allclose((n - m)[:, 1].float(), wave.expand(2, -1), atol=2e-3 * float(wave.abs().max()) + 1e-6 * float(m[:, 1].abs().max()))
    assert float((n - m)[:, [0, 2]].abs().max()) == 0 and float(wave.abs().max()) > 0
    # two networks as one: the mean of what both say, and a readout that finds the maps of the second one behind those of the first
    last = {k for k in ck["state"] if k.startswith("last")}
    times = lambda f: {k: v * f if k in last else v for k, v in ck["state"].items()}  # noqa: E731
    W1, W2 = torch.zeros(HW, F, 2 * P), torch.zeros(HW, 2 * F - 1, 2 * P)
    W1[:, 3, 0] = W2[:, 8 + 3, 0] = W1[:, 8 + 2, 1] = W2[:, 16 + 2, 1] = 0.5  # a map of the view as it is, one of the mirrored view
    for name, state_, width, w in (("mean", times(2.0), 8, W1), ("both", {f"nets.{i}.{k}": v for i, f in enumerate((1.0, 3.0)) for k, v in times(f).items()}, [8, 8], W2)):
        torch.save({**ck, "gain": gain, "state": state_, "width": width, "place": {"weight": w.half(), "unit": torch.ones(w.shape[1]), "gain": torch.ones(gain.shape)}}, tmp_path / f"{name}.pt")
    (m, s), (n, t) = (EndPanel(pi, str(tmp_path / f"{k}.pt"), LEVELS)(*a) for k in ("mean", "both"))
    assert torch.allclose(m, n, atol=1e-4 * float(m.abs().max())) and torch.allclose(s, t, rtol=1e-4) and not torch.allclose(m, one(*a)[0], rtol=0.1)


def test_the_first_day_reads_the_six_hours_before_it(rows, tmp_path):  # noqa: F811
    """A network that was shown how the analysis changed before the start is told it on the day that sets out from the analysis, in the units of its fit, and
    nothing on the days after; a start without it and a network that does not know of it say the same as ever."""
    from test_day_parts import LEVELS

    from ncore.stochastic.panel import EndPanel, earlier_signs, end_panel, widened
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    ck = torch.load(end_network(tmp_path / "old.pt", P, L, 5.0), weights_only=False)
    sign, size = earlier_signs(13), np.random.default_rng(0).uniform(1, 9, 66)
    assert len(sign) == 67 and (sign[13:26] == -1).all() and (np.delete(sign, range(13, 26)) == 1).all()
    more = widened(ck["state"], 67)
    more["first.weight"][:, -73:-6] = 0.2 * torch.randn_like(more["first.weight"][:, -73:-6])
    torch.save({**ck, "state": more, "cin": ck["cin"] + 67, "sign": np.concatenate([ck["sign"], sign]), "earlier": {"size": size}}, tmp_path / "new.pt")
    torch.save({"panels": ["old.pt", "new.pt"], "weight": np.ones((2, 2 * P, N))}, tmp_path / "both.pt")
    pi, x = model(plain).pi, state()
    change = torch.cat([torch.randn(2, 66, 32, 64) * torch.tensor(size, dtype=torch.float32)[None, :, None, None], torch.ones(2, 1, 32, 64)], 1)
    a = torch.tensor([0, 0]), torch.randn(2, P, V), torch.randn(2, P, V)
    old, new, both = (end_panel(pi, str(tmp_path / f"{k}.pt"), LEVELS) for k in ("old", "new", "both"))
    assert (old.reads_earlier, new.reads_earlier, both.reads_earlier) == (False, True, True)
    seen = []
    new.net.register_forward_pre_hook(lambda m, i: seen.append(i[0]))
    told = new({**x, "earlier": change}, *a)[0]
    c = seen[0][:, -73:-6]
    assert torch.allclose(c[:, :66], change[:, :66] / torch.tensor(size, dtype=torch.float32)[None, :, None, None], atol=1e-5) and (c[:, 66] == 1).all()
    near = 1e-4 * float(told.abs().max())
    assert torch.allclose(new(x, *a)[0], old(x, *a)[0], atol=near) and torch.equal(old({**x, "earlier": change}, *a)[0], old(x, *a)[0])  # its new weights meet nothing but zeros
    assert not torch.allclose(told, new(x, *a)[0], rtol=0.05) and torch.allclose(both({**x, "earlier": change}, *a)[0], told + old(x, *a)[0], atol=near)
    # in the core: on the first day, and not on the second
    m, shown = model(str(tmp_path / "a.pt"), end_panel={"file": str(tmp_path / "new.pt")}), []
    ask = m.end_panel.before
    m.end_panel.before = lambda x, B: shown.append(ask(x, B)) or shown[-1]
    assert isinstance(m.end_panel, EndPanel)
    with torch.no_grad():
        m(m({**x, "earlier": change}, FORCE), FORCE)
    assert len(shown) == 2 and shown[0].shape == shown[1].shape == (2, 67, 32, 64) and (shown[0][:, 66] == 1).all() and not shown[1].any()
