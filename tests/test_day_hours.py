"""How what a day needs at its end and in its mean lies within it (scripts/topo/day_hours.py, ``Annihilation.spread``, design.md §65.61)."""
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_annihilation import field
from test_day_parts import rows  # noqa: F401 (a fixture)

from ncore.stochastic.annihilation import Annihilation, slices

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def law(pi, deg, tmp_path, within=None):
    N, V = int(deg.max()), pi.inv.shape[1]
    tables = {"D": torch.zeros(4, N + 1, pi.P, 12 * pi.P), "forecast": torch.zeros(4, 3, pi.P, V), "start": torch.zeros(3, pi.P, V)}
    if within is not None:
        torch.save({"within": within}, tmp_path / "w.within.pt")
    return Annihilation(tables, pi, within=None if within is None else str(tmp_path / "w.within.pt"))


def test_the_hours_are_given_their_shares(rows, tmp_path):  # noqa: F811
    pi, deg = field(rows)
    P, N, inv = pi.P, int(deg.max()), pi.inv.float()
    made = torch.randn(2, 2 * P, len(deg), generator=torch.Generator().manual_seed(0)) @ inv
    end, mean = made.chunk(2, 1)
    old = law(pi, deg, tmp_path).spread(made)
    assert torch.allclose(old[0], 1.2 * mean - 0.5 * end, atol=1e-5) and torch.allclose(old[2], 1.2 * mean, atol=1e-5) and torch.equal(old[3], end)
    assert torch.allclose(sum(old) / 4, mean, atol=1e-5)
    w = torch.tensor([[-0.5, 1.2], [-0.5, 1.6], [0.0, 1.2]])[:, :, None, None].expand(3, 2, P, N + 1).clone()
    for a, b in zip(law(pi, deg, tmp_path, w).spread(made), old):  # the same shares at every degree: the parabola
        assert torch.allclose(a, b, atol=1e-4)
    w[1, 0, 2, 3] = 7.0  # the third row, degree 3, after twelve hours
    new = law(pi, deg, tmp_path, w).spread(made)
    more = (new[1] - old[1]) @ pi.fwd.float()
    assert torch.allclose(more[:, 2, deg == 3], 7.5 * (end @ pi.fwd.float())[:, 2, deg == 3], atol=1e-3)
    assert float(more[:, :2].abs().max()) < 1e-4 and float(more[:, 2, deg != 3].abs().max()) < 1e-4 and torch.allclose(new[0], old[0], atol=1e-4)
    with pytest.raises(ValueError, match="hours"):
        law(pi, deg, tmp_path, w[:, :, 1:])


def test_the_shares_are_a_regression_as_strong_as_the_need():
    import day_hours as dh
    rng, deg = np.random.default_rng(0), np.repeat(np.arange(8), 2 * np.arange(8) + 1)
    T, P = 300, 2
    end, other = rng.normal(size=(2, T, P, len(deg)))
    way = lambda a, b: a * end + b * other  # noqa: E731
    e = np.stack([way(0.2, 0.3), way(0.5, 0.6), way(0.8, 0.4), end], 1)
    w = dh.shares(e, deg)
    mean = e.mean(1)
    for h in range(3):  # all of it lies in the two: found as it is
        assert np.allclose(w[h, 0][:, deg] * end + w[h, 1][:, deg] * mean, e[:, h], atol=1e-6)
    rest = rng.normal(size=(T, P, len(deg)))
    e[:, 0] += rest  # what no regression on the two tells …
    e[:, 1] -= rest  # … and what leaves them as they were
    w = dh.shares(e, deg)
    for h in range(3):
        given = w[h, 0][:, deg] * end + w[h, 1][:, deg] * mean
        assert abs((given**2).mean() / (e[:, h] ** 2).mean() - 1) < 0.03  # as strong as the hour needs …
        assert np.corrcoef(given.ravel(), (e[:, h] - (rest if h == 0 else -rest if h == 1 else 0)).ravel())[0, 1] > 0.99  # … and along what it is told


def test_the_needs_are_what_the_annihilation_leaves(rows, tmp_path, monkeypatch, capsys):  # noqa: F811
    """Of a collection in three parts, some days: at the day's end and in its mean what ``day_annihilation.py --keep`` has written."""
    import day_annihilation as da
    import day_frame as df
    import day_hours as dh
    import day_noise
    pi, deg = field(rows)
    rng, M, V, T = np.random.default_rng(1), len(deg), pi.inv.shape[1], 40
    top = tmp_path / "runs" / "topo"
    (top / "frame").mkdir(parents=True)
    for module in (da, df, dh, day_noise):
        monkeypatch.setattr(module, "ROOT", str(tmp_path))
    offset = 0.1 * torch.randn(3, 2, M, generator=torch.Generator().manual_seed(2)).double() @ pi.inv.double()
    for name, more in {"c": {}, "o": {"offset": offset}}.items():  # the world of the collection, and one that adds an offset to what it hands out
        torch.save({"xbar": torch.zeros(3, 2, V), **more}, top / f"{name}.pt")
        (top / f"{name}.arg").write_text(f"{name}=" + json.dumps({"pi_field": {"tables": f"runs/topo/{name}.pt"}}))
    for k, year in enumerate((2013, 2014, 2015)):
        p = top / "frame" / "c" / f"p{k}"
        p.mkdir(parents=True)
        dates = [(dt.date(year, 1, 1) + dt.timedelta(days=d)).isoformat() for d in range(T)]
        np.savez(p / "basis.npz", inv=pi.inv.double().numpy(), fwd=pi.fwd.double().numpy(), deg=deg, dates=dates, rows=json.dumps({"zeta": [0, 1], "temp": [1, 2]}),
                 levels=[500], arg=json.dumps({"world": "runs/topo/c.arg"}))
        (p / "state.json").write_text(json.dumps({"done": T}))
        way = rng.normal(size=(T, 4, 3, M)).cumsum(1)
        for name, x in {"err": way[:, :, :2], "q_err": way[:, :, 2:], "truth": rng.normal(size=(T, 4, 2, M)), "q_truth": rng.normal(size=(T, 4, 1, M)),
                        "start": rng.normal(size=(T, 2, 2, M)), "q_start": rng.normal(size=(T, 1, M)), "balance": 0.1 * rng.normal(size=(T, 2, M))}.items():
            np.save(p / f"{name}.npy", x.astype(np.float32))
    np.savez(top / "frame" / "c" / "vapour.npz", variance=np.ones((3, 1, V), np.float32))
    some = [3, 38, 40, 41, 119]
    assert np.array_equal(df.rows_of("runs/topo/frame/c", "err", 2, True, days=some)[0], df.rows_of("runs/topo/frame/c", "err", 2, True)[0][some])
    monkeypatch.setattr(sys, "argv", ["x", "--collection", "runs/topo/frame/c", "--train", "2013", "2014", "--world", "runs/topo/o.arg", "--name", "f", "--last", "--vapour", "--keep"])
    da.main()
    left = np.load(top / "frame" / "c" / "left_f.npy")
    a = SimpleNamespace(world="runs/topo/f.arg", collection="runs/topo/frame/c")
    dates, e, d = dh.needs(a, [2014, 2015], 7)
    ix = [T * (x.year - 2013) + x.timetuple().tm_yday - 1 for x in dates]
    assert ix == [i for i in range(T, 3 * T) if i % T][::7] and np.array_equal(d, deg)  # the first day of a part has no day before
    assert np.abs(e[:, 3] - left[ix, 0]).max() < 1e-3 and np.abs(e.mean(1) - left[ix, 1]).max() < 1e-3
    (top / "day_operator").mkdir()
    monkeypatch.setattr(sys, "argv", ["x", "--collection", "runs/topo/frame/c", "--train", "2013", "2014", "--every", "2", "--world", "runs/topo/f.arg", "--name", "f"])
    dh.main()
    w = torch.load(top / "day_operator" / "f.within.pt", weights_only=False)["within"]
    assert w.shape == (3, 2, 3, len(slices(deg))) and "39 days" in capsys.readouterr().out
