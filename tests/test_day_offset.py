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


def test_the_drift_is_found_in_forecasts_and_taken_back(tmp_path, monkeypatch):
    """Nature with weather of her own, forecasts that lose the same in every day after the first and are wrong by chance besides."""
    import day_offset as do
    rng, deg = np.random.default_rng(0), np.array([n for n in range(4) for _ in range(2 * n + 1)])
    M, on = len(deg), [dt.date(2013, 1, 1) + dt.timedelta(days=i) for i in range(730)]
    names = {"zeta": (0, 2), "temp": (2, 4), "lnps": (4, 5), "q": (5, 7)}
    truth = rng.normal(size=(730, 7, M))
    monkeypatch.setattr(do, "ROOT", str(tmp_path))
    monkeypatch.setattr(do.df, "load", lambda *a, **k: {"dates": np.array([d.isoformat() for d in on]), "deg": deg})
    monkeypatch.setattr(do.df, "rows_of", lambda *a, **k: (truth.copy(), dict(names)))
    Z = np.zeros((4, M))
    Z[range(4), [0, 2, 6, 12]] = 1.0  # the zonal mode of every degree
    from ncore.stochastic.panel import season
    lost = np.zeros((3, 7, 4))
    lost[0, 4, 2], lost[0, 2, 1], lost[1, 2, 1] = -3.0, 0.5, 0.8  # the pressure in the mean, a temperature with a yearly cycle
    os.makedirs(tmp_path / "runs/topo/day_operator")
    os.makedirs(tmp_path / "w")
    clean = truth.copy()
    do.df.yearly(clean, season(np.array([d.timetuple().tm_yday - 1 for d in on])).astype(np.float64))
    for y in (0, 365):
        s = np.arange(y, y + 360, 4)
        S = season(np.array([on[i + 1].timetuple().tm_yday - 1 for i in s])).astype(np.float64)
        e1 = rng.normal(size=(len(s), 7, M))
        e2 = e1 + rng.normal(size=(len(s), 7, M)) + np.einsum("ts,spn->tpn", S, lost) @ Z
        np.savez(tmp_path / f"w/{y}.npz", dates=[on[i].isoformat() for i in s], states=np.stack([clean[s] + e1, clean[s + 1] + e2], 1), zonal=Z, size=np.ones(4))
    do.fit(SimpleNamespace(collection="", runs="w", name="w", train=[2013, 2014], levels=((0, 250), (1, 500))))
    got = torch.load(tmp_path / "runs/topo/day_operator/w.drift.pt", weights_only=False)["days"].numpy()
    assert got.shape == (2, 3, 7, M)
    assert not got[..., [m for m in range(M) if m not in (0, 2, 6, 12)]].any()  # nothing but means around the circles of latitude
    want = -lost @ Z
    assert ((got[1] - want) ** 2).sum() < 0.05 * (want**2).sum() and (got[0] ** 2).sum() < 0.05 * (want**2).sum()
