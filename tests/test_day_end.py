import datetime as dt
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def test_a_day_is_told_by_the_networks_that_have_not_seen_it(tmp_path, monkeypatch):
    """Two networks, each fitted on two years and knowing nine tenths of them by heart: what the joined panel's files leave of those years is
    what it leaves of a year that neither has seen, a little more, because only one of the two tells it."""
    import day_end as de
    rng, deg, P = np.random.default_rng(0), np.repeat(np.arange(4), 2 * np.arange(4) + 1), 3
    dates = [dt.date(y, 1, 1) + dt.timedelta(days=k) for y in range(2001, 2006) for k in range(200)]
    year, T = np.array([d.year for d in dates]), len(dates)
    known = rng.normal(size=(T, 2 * P, len(deg)))
    w = (known + rng.normal(size=known.shape)).astype(np.float32)
    D = SimpleNamespace(w=w, P=P, deg=deg, dates=dates, train=year < 2005, rows={"zeta": (0, 1), "temp": (1, 2), "lnps": (2, 3)}, lat=np.zeros(2), lon=np.zeros(3))
    held = de.held_out(D)
    for k, (name, years) in enumerate({"a": [2001, 2002], "b": [2003, 2004]}.items()):
        m, own = known + 0.7 * rng.normal(size=known.shape), np.isin(year, years)
        own[held] = False
        m[own] = 0.9 * w[own]
        np.save(tmp_path / f"{name}_mean.npy", m.astype(np.float32))
        np.save(tmp_path / f"{name}_lnvar.npy", np.full((T, 2 * P, 2, 3), float(k), np.float16))
        torch.save({"only": years}, tmp_path / f"{name}.pt")
    monkeypatch.setattr(de, "Days", lambda a: D)
    monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0]), 1.0))
    de.together(SimpleNamespace(out_dir=str(tmp_path), panels=["a", "b"], name="c", train=[2001, 2002, 2003, 2004], year=2005, counts="scores"))
    left, s = ((w - np.load(tmp_path / "c_mean.npy")) ** 2)[..., 1:].mean((1, 2)), np.load(tmp_path / "c_lnvar.npy")[:, 0, 0, 0]
    seen = lambda *y: np.setdiff1d(np.where(np.isin(year, y))[0], held)  # noqa: E731  the days that the networks of these years were fitted on
    new = left[year == 2005].mean()
    assert 1 < new < 1.3 and abs(left[held].mean() / new - 1) < 0.1  # one is noise that nobody knows
    for years, other in (((2001, 2002), 1.0), ((2003, 2004), 0.0)):
        assert 1.0 < left[seen(*years)].mean() / new < 1.2
        assert (s[seen(*years)] == other).all()
    assert (s[held] == 0.5).all() and (s[year == 2005] == 0.5).all()
    assert torch.load(tmp_path / "c.pt", weights_only=False)["panels"] == ["a.pt", "b.pt"]
