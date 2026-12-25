"""What the days of a forecast need beside what a day from an analysis needs (scripts/topo/day_offset.py, ncore/stochastic/annihilation.py, design.md §65.58)."""
import datetime as dt
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_day_parts import FORCE, model, rows, state  # noqa: F401 (rows: a fixture)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def with_drift(rows_, tmp_path, days):
    """The small core with an annihilation that takes nothing and the drift ``days`` [K, 3, P, M], and its Π field."""
    from ncore.stochastic.annihilation import Annihilation
    t = torch.load(rows_[0], weights_only=False)
    P, V = t["xbar"].shape[1:]
    tables = {"D": torch.zeros(4, t["n_max"] + 1, P, 18 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}
    torch.save({**t, "annihilation": tables}, tmp_path / "a.pt")
    m = model(str(tmp_path / "a.pt"))
    if days is not None:
        torch.save({"days": days}, tmp_path / "w.drift.pt")
        m.pi.annihilation = Annihilation(tables, m.pi, torch.float32, str(tmp_path / "w.drift.pt"))
    return m


def test_a_day_of_a_forecast_is_given_what_it_needs_besides(rows, tmp_path):  # noqa: F811
    """The first day its own, all later days the last one's, growing in step with the time; what a day needed stays free of it."""
    P, L = rows[2:]
    pi = model(rows[0]).pi
    T, one = slice(L, 2 * L), (torch.ones(pi.inv.shape[1], dtype=pi.fwd.dtype) @ pi.fwd).float()
    days = torch.zeros(2, 3, P, len(one))
    days[0, 0, T], days[1, 0, T] = 0.2 * one, -0.4 * one  # degrees everywhere, after the first day and after each that follows
    m, m0 = (with_drift(rows, tmp_path, d) for d in (days, None))
    m.yesterday = m0.yesterday = torch.full((2, P, pi.inv.shape[1]), 0.01)
    with torch.no_grad():
        x, x0 = state(), state()
        for much in (0.2, -0.4, -0.4):
            x, x0 = m(x, FORCE), m0(x0, FORCE)
            for h in range(4):
                given = m.pi.pack_state(m.passed[h]) - m.handed[h]
                assert torch.allclose(given[:, T], torch.full_like(given[:, T], much * (h + 1) / 4), atol=2e-3) and float(given[:, :L].abs().max()) < 1e-6
            assert not m.needed.any()
        assert torch.equal(m0.pi.pack_state(m0.passed[3]), m0.handed[3])
        assert m.pi.annihilation.yearly(3, torch.tensor([0, 0])) == 0.0  # a day that is no forecast's has none
    with pytest.raises(ValueError, match="rows"):
        with_drift(rows, tmp_path, days[:, :, 1:])


def test_the_zonal_modes_are_those_of_the_sphere(rows):  # noqa: F811
    import day_offset as do
    from ncore.manifold import SphereMesh
    pi, lat = model(rows[0]).pi, np.asarray(SphereMesh.icosahedral(2).lat, float)
    Z = do.zonal(lat, pi.fwd.double().numpy(), np.asarray(pi.deg).astype(int))
    f = Z @ pi.inv.double().numpy()
    for n, want in enumerate((np.ones_like(lat), np.sin(lat), 1.5 * np.sin(lat) ** 2 - 0.5)):
        assert abs(np.corrcoef(f[n], want)[0, 1] if n else 1.0) > 0.999 and np.abs(f[n] / f[n].max() - want / want.max()).max() < 0.03


def test_the_drift_is_found_in_forecasts_and_taken_back(tmp_path, monkeypatch, capsys):
    """Nature with weather of her own, forecasts that lose the same in every day after the first and are wrong by chance besides."""
    import day_offset as do
    from ncore.stochastic.panel import season
    rng, deg = np.random.default_rng(0), np.array([n for n in range(6) for _ in range(2 * n + 1)])
    M, on = len(deg), [dt.date(2013, 1, 1) + dt.timedelta(days=i) for i in range(730)]
    truth, names = rng.normal(size=(730, 7, M)), {"zeta": (0, 2), "temp": (2, 4), "lnps": (4, 5), "q": (5, 7)}
    monkeypatch.setattr(do, "ROOT", str(tmp_path))
    monkeypatch.setattr(do.df, "load", lambda *a, **k: {"dates": np.array([d.isoformat() for d in on]), "deg": deg})
    monkeypatch.setattr(do.df, "rows_of", lambda *a, **k: (truth.copy(), dict(names)))
    Z = np.eye(M)[[n * (n + 1) for n in range(6)]]  # the zonal mode of every degree
    S = season(np.array([d.timetuple().tm_yday - 1 for d in on])).astype(np.float64)
    clean, lost = truth.copy(), np.zeros((3, 7, M))
    do.df.yearly(clean, S)
    # the pressure along the circles of latitude in the mean, a temperature with a yearly cycle, a vorticity that is not the same around them
    lost[0, 4, 6], lost[0, 2, 2], lost[1, 2, 2], lost[0, :2, 1], lost[0, 6, 20] = -3.0, 1.0, 1.6, 2.0, 1.5
    os.makedirs(tmp_path / "runs/topo/day_operator")
    os.makedirs(tmp_path / "w")
    for y in (0, 365):
        s = np.arange(y, y + 360, 4)
        e1 = rng.normal(size=(len(s), 7, M))
        e2 = e1 + rng.normal(size=(len(s), 7, M)) + np.einsum("ts,spm->tpm", S[s + 1], lost)
        np.savez(tmp_path / f"w/{y}.npz", dates=[on[i].isoformat() for i in s], states=np.stack([clean[s] + e1, clean[s + 1] + e2], 1), zonal=Z)
    do.fit(SimpleNamespace(collection="", runs="w", name="w", train=[2013, 2014], top=4))
    got, out = torch.load(tmp_path / "runs/topo/day_operator/w.drift.pt", weights_only=False)["days"].numpy(), capsys.readouterr().out
    assert got.shape == (2, 3, 7, M) and not got[..., deg > 4].any() and "180 starts of 2 days" in out
    raw = 180 ** -1 * 5 * 7 * 25  # what chance alone would leave in the fit of every coefficient
    assert ((got[1] + lost) ** 2).sum() < 0.5 * raw and (got[0] ** 2).sum() < 0.35 * raw
    assert np.allclose(got[1][0, 4, 6], 3.0, atol=0.3) and np.allclose(got[1][0, :2, 1], -2.0, atol=0.4)


def test_the_forecasts_go_on_after_an_interruption(tmp_path, monkeypatch, capsys):
    """What a run keeps is the same whether the machine has stopped in the middle or not; what was asked otherwise is not gone on with."""
    import day_offset as do
    monkeypatch.setattr(do, "ROOT", str(tmp_path))
    monkeypatch.setitem(sys.modules, "ito_exchange", SimpleNamespace(states_of=lambda m: m.states))
    (tmp_path / "w.arg").write_text("w={}")
    a = SimpleNamespace(world="w.arg", out="whole", years=[2013, 2014], every=100, days=2, members=3, batch=2, seed=0)

    def forecasts(a, days, arg, drift, stop=99):
        assert not drift
        for n in range(0, len(days), a.batch):
            some = days[n:n + a.batch]
            rng = np.random.default_rng(some[0].toordinal())
            for k in range(a.days):
                if n // a.batch == stop and k:
                    raise KeyboardInterrupt
                yield SimpleNamespace(states=rng.normal(size=(len(some) * a.members, 2, 4, 9)), mesh=SimpleNamespace(lat=np.linspace(-1, 1, 9)),
                                      pi=SimpleNamespace(fwd=torch.eye(9), deg=np.array([0, 1, 1, 1, 2, 2, 2, 2, 2]))), some, k
    monkeypatch.setattr(do, "forecasts", forecasts)
    do.run(a)
    monkeypatch.setattr(do, "forecasts", lambda *b, drift: forecasts(*b, drift, stop=2))
    a.out = "stopped"
    with pytest.raises(KeyboardInterrupt):
        do.run(a)
    assert sorted(os.listdir(tmp_path / "stopped")) == ["2013-2014.part"] and "4 of 6 starts" in capsys.readouterr().out
    monkeypatch.setattr(do, "forecasts", forecasts)
    do.run(a)
    assert "goes on after 4 of 6 starts" in capsys.readouterr().out
    x, y = (np.load(tmp_path / d / "2013-2014.npz") for d in ("whole", "stopped"))
    assert x["states"].shape == (len(do.starts(a)), 2, 4, 9) and all(np.array_equal(x[k], y[k]) for k in ("dates", "states", "zonal"))
    assert os.listdir(tmp_path / "stopped") == ["2013-2014.npz"]
    with pytest.raises(KeyboardInterrupt):
        monkeypatch.setattr(do, "forecasts", lambda *b, drift: forecasts(*b, drift, stop=1))
        do.run(a)
    a.seed = 1
    monkeypatch.setattr(do, "forecasts", forecasts)
    capsys.readouterr()
    do.run(a)
    assert "goes on after 0 of" in capsys.readouterr().out
