"""The fine part (ncore/stochastic/fine.py, scripts/topo/fine_part.py, design.md §65.32 (9)): what the grid's fields hold beyond the
state of the core, inferred and drawn at the end of every day."""
import argparse
import datetime as dt
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from test_day_parts import FORCE, LAT, LON, model, rows, state  # noqa: F401 (rows: a fixture)

from ncore.stochastic.fine import FIELDS, SCALE, FinePart, harmonics, stack, unstack

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def pi(members=4):
    return SimpleNamespace(members=members, generator=torch.Generator().manual_seed(0))


def test_the_fit_finds_what_stays_and_what_the_mesh_takes_off(tmp_path):
    """Two years of made-up analyses in which 0.6 of the fine part is there a day later, and a fifth of the state's own waves."""
    import fine_part as fp
    H, W, top, C = 8, 16, 3, len(fp.NAMES)
    lat, lon = -90 + 180 * (np.arange(H) + 0.5) / H, 360 * np.arange(W) / W
    to_coef, to_grid, deg = harmonics(lat, lon, top)
    rng = np.random.default_rng(0)
    days = [dt.date(2001, 1, 1) + dt.timedelta(days=i) for i in range(730)]
    T = len(days)
    own = {k: (rng.normal(size=(T, C, len(deg))) @ to_grid.T).astype(np.float32) for k in ("end", "mean")}  # of the day that starts here / the next one
    eps = {k: 0.3 * rng.normal(size=(T, C, H * W)).astype(np.float32) for k in ("end", "mean")}
    rest = {k: np.zeros((T, C, H * W), np.float32) for k in ("start", "mean")}
    for i in range(1, T):
        rest["start"][i] = 0.6 * rest["start"][i - 1] + 0.2 * own["end"][i] + eps["end"][i]
        rest["mean"][i - 1] = 0.8 * rest["start"][i - 1] + 0.1 * own["mean"][i] + eps["mean"][i]
    os.makedirs(tmp_path / "rests")
    for k in rest:
        np.save(tmp_path / "rests" / f"{k}.0.npy", rest[k].reshape(T, C, H, W).astype(np.float16))
    np.save(tmp_path / "rests" / "days.0.npy", np.array([d.isoformat() for d in days]))
    end, mean = own["end"] + rest["start"], own["mean"].copy()
    mean[1:] += rest["mean"][:-1]
    for where, a in (("starts", end), ("daily", mean)):
        for y in (2001, 2002):
            os.makedirs(tmp_path / where / str(y))
            for j, v in enumerate(FIELDS):
                f = a[[d.year == y for d in days], 13 * j:13 * (j + 1)].reshape(365, -1, H, W) * SCALE[v]
                np.save(tmp_path / where / str(y) / f"{v}.npy", f[:, 0] if v == "sp" else f)
    fp.fit(argparse.Namespace(rests=str(tmp_path / "rests"), starts=str(tmp_path / "starts"), daily=str(tmp_path / "daily"), train=[2001], year=2002, top=top, out_dir=str(tmp_path), name="f"))
    ck = torch.load(tmp_path / "f.pt", weights_only=False)
    for q, a, p in (("end", 0.6, 0.2), ("mean", 0.8, 0.1)):
        assert np.abs(ck["alpha"][q].mean(0) - a).max() < 0.03 and np.abs(ck["phi"][q].mean(0) - p).max() < 0.03 and abs(ck["beyond"][q].mean() - a) < 0.03
    left = np.load(tmp_path / "f_left.npy").astype(np.float32)
    assert left.shape[0] == 365 and abs(left.std() - 0.3) < 0.01

    m = FinePart(pi(), str(tmp_path / "f.pt"))
    fields = lambda c: unstack(torch.tensor(c), {k: torch.zeros(4, 13, H, W) for k in FIELDS[:-1]} | {"sp": torch.zeros(4, H, W)})  # noqa: E731
    i = 400
    x, word = fields(end[[i] * 4]), fields(own["end"][[i] * 4])
    carried = {k: fields(own[k][[i + 1] * 4] + rest["start"][[i] * 4]) for k in ("mean", "end")}  # what a perfect core would hand out
    doy = torch.full((4,), days[i].timetuple().tm_yday - 1)
    y, z = m(x, word, carried["mean"], carried["end"], doy, random=False)
    assert all(torch.equal(y[k][0], y[k][1]) for k in FIELDS)
    q = 13 * FIELDS.index("q")  # specific humidity cannot be negative
    keep = [c for c in range(C) if not q <= c < q + 13]
    for got, true, e in ((y, mean, eps["mean"]), (z, end, eps["end"])):
        assert (stack(got)[0].numpy() - true[i + 1] + e[i + 1])[keep].std() < 0.12  # all but what nobody knows
    a, b = m(x, word, carried["mean"], carried["end"], doy)
    d = (stack(b) - stack(z)).numpy()[:, keep]
    assert np.abs(d.sum(0)).max() < 1e-4 and abs(d.std() - 0.3) < 0.03 and float(b["q"].min()) >= 0
    corr = np.corrcoef(d[0].ravel(), left[:, 1][:, keep].reshape(365, -1))[0, 1:]
    assert abs(np.argmax(corr) - (i - 365)) % 365 <= 31 or abs(abs(np.argmax(corr) - (i - 365)) - 365) <= 31  # a day near the date


def test_carried_along_it_changes_nothing_and_every_day_starts_from_the_new_one(rows, tmp_path):  # noqa: F811
    plain, _, P, _ = rows
    t = torch.load(plain, weights_only=False)
    V, C, G = t["xbar"].shape[-1], 66, len(LAT) * len(LON)
    a = str(tmp_path / "a.pt")
    torch.save({**t, "annihilation": {"D": torch.zeros(4, t["n_max"] + 1, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, a)
    for name, keep in (("one", 1.0), ("half", 0.5)):
        torch.save({"lat": LAT, "lon": LON, "top": 5, "doy": np.arange(365), "rest": {k: np.zeros((3, C, G), np.float32) for k in ("start", "mean", "end")},
                    "own": {k: np.zeros((3, C, G), np.float32) for k in ("mean", "end")}, "alpha": {k: np.full((C, 6), keep, np.float32) for k in ("mean", "end")},
                    "phi": {k: np.zeros((C, 6), np.float32) for k in ("mean", "end")}, "beyond": {k: np.full(C, keep, np.float32) for k in ("mean", "end")}}, tmp_path / f"{name}.pt")
    m0, m1, m2 = model(a), model(a, fine={"file": str(tmp_path / "one.pt"), "draw": False}), model(a, fine={"file": str(tmp_path / "half.pt"), "draw": False})
    x = state()
    rest = lambda m, f: stack(f) - stack(m.own_word(f))  # noqa: E731
    with torch.no_grad():
        y0, y1, y2 = (m(x, FORCE) for m in (m0, m1, m2))
        z0, z1, z2 = (m(y, FORCE) for m, y in ((m0, y0), (m1, y1), (m2, y2)))
        e0, e2 = m0._last[2], m2._last[2]
    for f, g in ((y0, y1), (z0, z1)):
        for k in FIELDS:
            assert float((f[k] - g[k]).abs().max()) < 1e-3 * SCALE[k]
    r = rest(m0, x)
    d1, d2 = stack(y2) - stack(y0), stack(e2) - stack(e0)
    assert torch.allclose(d1, -0.5 * r, atol=2e-3)  # half of the start's fine part after a day …
    c = torch.stack([(d2 * r).sum((0, 2)), (r * r).sum((0, 2))])[:, 26:39]
    assert torch.allclose(c[0] / c[1], torch.full((13,), -0.75), atol=0.05)  # … and a quarter after two
