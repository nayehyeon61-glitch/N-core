"""What the loss of panel 1's mean is counted in (scripts/topo/day_end.py, design.md §65.34)."""
import argparse
import datetime as dt
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402

LAT, LON = np.array([-60.0, -20.0, 20.0, 60.0]), np.arange(8) * 45.0
ROWS = {"zeta": [0, 2], "temp": [2, 4], "lnps": [4, 5]}
DEG = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])


def collection(d, rng, weights, T=40):
    """A collection in which the height of 500 hPa is ``weights`` · (T₁, T₂, ln p_s) and a little noise."""
    P, M, HW = 5, len(DEG), len(LAT) * len(LON)
    to_grid = np.eye(HW, dtype=np.float32)
    inv = np.linalg.qr(rng.normal(size=(HW, M)))[0].T.astype(np.float32)  # the "vertices" are the grid's cells
    os.makedirs(d / "p0")
    err, taken = rng.normal(size=(T, 4, P, M)).astype(np.float32), rng.normal(size=(T, P, M)).astype(np.float32)  # taken: by the balance, from the start
    g = np.zeros((T, len(df.FIELDS), len(LAT), len(LON)), np.float32)
    x = (err.mean(1) - taken)[:, 2:] @ inv
    g[:, list(df.FIELDS).index("z500")] = (np.tensordot(weights, x, (0, 1)) + 0.01 * rng.normal(size=(T, HW))).reshape(T, len(LAT), len(LON))
    np.save(d / "p0" / "err.npy", err)
    np.save(d / "p0" / "balance.npy", taken)
    np.save(d / "p0" / "err_grid.npy", g)
    json.dump({"done": T}, open(d / "p0" / "state.json", "w"))
    np.savez(d / "p0" / "basis.npz", inv=inv, fwd=inv.T, deg=DEG, dates=np.array([f"2013-01-{i % 28 + 1:02d}" for i in range(T)]), rows=json.dumps(ROWS),
             levels=np.array([500, 1000]), arg=json.dumps({"world": "w"}))
    w = rng.normal(size=(T, 2 * P, M)).astype(np.float32)
    w[..., DEG == 0] = 0
    return types.SimpleNamespace(P=P, M=M, deg=DEG, rows=ROWS, lat=LAT, lon=LON, cells_to_grid=to_grid, w=w, train=np.arange(T) < 30)


def test_the_loss_counts_what_forecasts_are_judged_by(tmp_path):
    rng, c = np.random.default_rng(0), np.array([20.0, 7.0, 300.0])
    D = collection(tmp_path, rng, c)
    a = argparse.Namespace(collection=str(tmp_path))
    got, known = de.height(a, D)
    assert np.allclose(got, [0, 0, *c], rtol=2e-3) and known > 0.999
    for name, share in de.COUNTS.items():
        count = de.Counted(a, D, share)
        assert abs(sum(share.values()) - 1) < 1e-12
        W = torch.from_numpy(D.w[D.train])
        assert all(abs(float(v) - 1) < 1e-5 for v in count.left(W).values())  # nothing known: everything is left
        assert abs(float(count(W * 0.5)) - 0.25) < 1e-5
    # each row alike is the loss as it was
    r = torch.from_numpy(D.w[30:]) * torch.rand(1, 10, 1)
    size = np.sqrt((D.w[D.train].astype(np.float64) ** 2).sum(-1).mean(0))
    old = (r / torch.tensor(size, dtype=torch.float32)[None, :, None]).square().sum(-1).mean()
    assert torch.allclose(de.Counted(a, D, de.COUNTS["rows"])(r), old, rtol=1e-5)
    # an error of the two layers that adds up to nothing in the height does not count there, one of a single layer does
    e = torch.zeros(1, 10, len(DEG))
    e[0, 2, 1], e[0, 3, 1] = 7.0, -20.0
    assert float(count.left(e)["z500"]) < 1e-3 * float(count.left(e * torch.tensor([1.0, 1, 1, 0, 1, 1, 1, 1, 1, 1])[None, :, None])["z500"])
    # the wind weighs a large vortex more than a small one of the same vorticity
    e = torch.zeros(2, 10, len(DEG))
    e[0, 0, 1] = e[1, 0, 4] = 1.0
    assert np.isclose(float(count.left(e[:1])["wind"]) / float(count.left(e[1:])["wind"]), 3.0, rtol=1e-4)


def test_the_loss_on_the_grid_is_the_loss_in_the_modes(tmp_path):
    """On a grid whose cells carry the modes exactly the maps give what the modes give; the network's answer may hold more than
    the modes can, which counts as an error."""
    rng = np.random.default_rng(1)
    D = collection(tmp_path, rng, np.array([20.0, 7.0, 300.0]))
    a = argparse.Namespace(collection=str(tmp_path))
    HW = len(LAT) * len(LON)
    cosw = np.repeat(np.cos(np.deg2rad(LAT)), len(LON))
    aw = cosw / cosw.sum()
    D.area = 4.0
    # modes that are orthonormal with the grid's areas
    q = np.linalg.qr((np.concatenate([np.ones((HW, 1)), rng.normal(size=(HW, len(DEG) - 1))], 1)) * np.sqrt(aw)[:, None])[0]
    D.to_grid = (q / np.sqrt(aw)[:, None] / np.sqrt(D.area)).T.astype(np.float32)
    D.to_modes = (q * np.sqrt(aw)[:, None] * np.sqrt(D.area)).astype(np.float32)
    assert np.allclose(D.to_grid @ D.to_modes, np.eye(len(DEG)), atol=1e-5)
    size = np.sqrt((D.w[D.train].astype(np.float64) ** 2).sum(-1).mean(0))
    unit = torch.tensor(size / D.area**0.5, dtype=torch.float32)
    r = torch.from_numpy(D.w[30:]) * torch.rand(1, 10, 1)
    there = lambda x: x @ torch.tensor(D.to_grid) / unit[:, None]  # noqa: E731
    for share in de.COUNTS.values():
        count = de.Counted(a, D, share)
        want = count(r)
        assert torch.allclose(count.on_grid(D, unit, there(torch.from_numpy(D.w)).numpy())(there(r)), want, rtol=1e-4)


def test_the_factors_by_degree_undo_what_the_grid_smooths():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(400, 3, len(DEG)))
    damp = np.array([1.0, 0.8, 0.5])[DEG]
    f = de.factors([x * damp], x + rng.normal(size=x.shape), DEG)[0]
    # a degree goes with its neighbours: Σ (modes · damping) / Σ (modes · damping²)
    assert f.shape == (3, 3) and np.allclose(f[:, 2], (3 * 0.8 + 5 * 0.5) / (3 * 0.64 + 5 * 0.25), atol=0.15) and (f[:, 0] < f[:, 2]).all()


def test_what_the_day_before_needed_is_found_in_place():
    """Days in two runs of years, the earlier years after the later ones, longer than a chunk of the copy."""
    e = np.random.default_rng(3).normal(size=(200, 2, 3)).astype(np.float32)
    before = np.concatenate([[199], np.arange(119), [-1], np.arange(120, 199)])  # 0 follows on 199, 120 has no day before
    want = np.where((before >= 0)[:, None, None], e[before], 0)
    assert np.array_equal(de.shifted(e.copy(), before), want)


def test_two_networks_share_a_row_by_what_each_knows():
    """Two means with errors of their own: the sum of both comes closer than either, one that knows nothing gets nothing."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4000, 3, len(DEG)))
    a, b = x + rng.normal(size=x.shape), x + 0.5 * rng.normal(size=x.shape)
    b[:, 2] = -x[:, 2]
    f = de.factors([a, b], x, DEG)
    # least squares: 1 / (1 + 1 / 1 + 1 / 0.25) of each error's precision
    assert f.shape == (2, 3, 3) and np.allclose(f[0, :2], 1 / 6, atol=0.02) and np.allclose(f[1, :2], 4 / 6, atol=0.02)
    assert np.allclose(f[0, 2], 0.5, atol=0.02) and (f[1, 2] == 0).all()


def test_a_day_is_told_by_the_networks_that_have_not_seen_it(tmp_path, monkeypatch):
    """Two networks, each fitted on two years and knowing nine tenths of them by heart: what the joined panel's files leave of those years is
    what it leaves of a year that neither has seen, a little more, because only one of the two tells it. No network is asked about its own days."""
    rng, deg, P = np.random.default_rng(0), np.repeat(np.arange(4), 2 * np.arange(4) + 1), 3
    dates = [dt.date(y, 1, 1) + dt.timedelta(days=k) for y in range(2001, 2006) for k in range(200)]
    year, T = np.array([d.year for d in dates]), len(dates)
    known = rng.normal(size=(T, 2 * P, len(deg)))
    w = (known + rng.normal(size=known.shape)).astype(np.float32)
    D = types.SimpleNamespace(w=w, P=P, M=len(deg), deg=deg, dates=dates, train=year < 2005, rows={"zeta": (0, 1), "temp": (1, 2), "lnps": (2, 3)}, lat=np.zeros(2), lon=np.zeros(3), size=np.sqrt((w.astype(np.float64) ** 2).sum(-1).mean(0)))
    held, asked, says = de.held_out(D), [], {}

    class Net:  # a network that is there already
        def __init__(self, D, X, width, blocks, drop, state):
            self.net, self.name = types.SimpleNamespace(eval=lambda: None), state

        def ask(self, i):
            asked.append((self.name, i))
            return torch.tensor(says[self.name][i], dtype=torch.float32), torch.full((len(i), 2 * P, 6), float("ab".index(self.name)))

    monkeypatch.setattr(de, "Days", lambda a: D)
    monkeypatch.setattr(de, "Net", Net)
    monkeypatch.setattr(de, "channels", lambda a, D: (None, {"limit": 3.0}))
    monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0]), 1.0))
    a = types.SimpleNamespace(out_dir=str(tmp_path), panels=["a", "b"], train=[2001, 2002, 2003, 2004], year=2005, counts="scores")
    for name, years in {"a": [2001, 2002], "b": [2003, 2004]}.items():
        own = np.isin(year, years)
        own[held] = False
        says[name] = np.where(own[:, None, None], 0.9 * w, known + 0.7 * rng.normal(size=known.shape))
        torch.save({"only": years, "state": name, "width": 1, "blocks": 1, "keep": {}}, tmp_path / f"{name}.pt")
        de.predict(types.SimpleNamespace(**vars(a), name=name))
        assert (np.sort(np.concatenate([i for n, i in asked if n == name])) == np.where(~own)[0]).all()
        ck = torch.load(tmp_path / f"{name}.pt", weights_only=False)
        assert ck["keep"]["limit"] == 3.0 and ck["range"].shape == (2 * P, 2, 2) and not (np.load(tmp_path / f"{name}_mean.npy")[own]).any()
        assert (ck["range"] == "ab".index(name)).all()  # the holes are no answers
    de.together(types.SimpleNamespace(**vars(a), name="c"))
    left, s = ((w - np.load(tmp_path / "c_mean.npy")) ** 2)[..., 1:].mean((1, 2)), np.load(tmp_path / "c_lnvar.npy")[:, 0, 0, 0]
    seen = lambda *y: np.setdiff1d(np.where(np.isin(year, y))[0], held)  # noqa: E731  the days that the networks of these years were fitted on
    new = left[year == 2005].mean()
    assert 1 < new < 1.3 and abs(left[held].mean() / new - 1) < 0.1  # one is noise that nobody knows
    for years, other in (((2001, 2002), 1), ((2003, 2004), 0)):
        assert 1.0 < left[seen(*years)].mean() / new < 1.2 and (s[seen(*years)] == other).all()
    assert (s[held] == 0.5).all() and (s[year == 2005] == 0.5).all()
    assert torch.load(tmp_path / "c.pt", weights_only=False)["panels"] == ["a.pt", "b.pt"]
