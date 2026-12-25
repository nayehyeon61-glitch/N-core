"""The fine part (ncore/stochastic/fine.py, scripts/topo/fine_part.py, design.md §65.32 (9)): what the grid's fields hold beyond the
state of the core, inferred and drawn at the end of every day."""
import argparse
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from test_annihilation import end_network
from test_day_parts import FORCE, LAT, LON, model, rows, state  # noqa: F401 (rows: a fixture)

from ncore.stochastic.fine import FIELDS, SCALE, FinePart, harmonics, stack, unstack

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))


def pi(members=4):
    return SimpleNamespace(members=members, generator=torch.Generator().manual_seed(0))


def analyses(tmp_path, years, column=0.0):
    """Made-up analyses on 8 x 16 cells, kept as ``fit`` reads them: 0.6 of the fine part is there a day later, and a fifth of the
    state's own waves is missing. ``column``: what the end's own word for the 41st channel does to the 8th channel of the fine part, with
    the other sign in every other cell. → (days, the start's fine part, own words, what nobody knows, the fields of the starts and of the daily means)."""
    import fine_part as fp
    H, W, C = 8, 16, len(fp.NAMES)
    _, to_grid, deg = harmonics(-90 + 180 * (np.arange(H) + 0.5) / H, 360 * np.arange(W) / W, 3)
    rng = np.random.default_rng(0)
    days = [dt.date(years[0], 1, 1) + dt.timedelta(days=i) for i in range((dt.date(years[-1], 12, 31) - dt.date(years[0], 1, 1)).days + 1)]
    T = len(days)
    own = {k: (rng.normal(size=(T, C, len(deg))) @ to_grid.T).astype(np.float32) for k in ("end", "mean")}  # of the day that starts here / the next one
    eps = {k: 0.3 * rng.normal(size=(T, C, H * W)).astype(np.float32) for k in ("end", "mean")}
    rest = {k: np.zeros((T, C, H * W), np.float32) for k in ("start", "mean")}
    for i in range(1, T):
        rest["start"][i] = 0.6 * rest["start"][i - 1] + 0.2 * own["end"][i] + eps["end"][i]
        rest["start"][i, 7] += column * (-1.0) ** np.arange(H * W) * own["end"][i, 40]
        rest["mean"][i - 1] = 0.8 * rest["start"][i - 1] + 0.1 * own["mean"][i] + eps["mean"][i]
    os.makedirs(tmp_path / "rests")
    for k in rest:
        np.save(tmp_path / "rests" / f"{k}.0.npy", rest[k].reshape(T, C, H, W).astype(np.float16))
    np.save(tmp_path / "rests" / "days.0.npy", np.array([d.isoformat() for d in days]))
    end, mean = own["end"] + rest["start"], own["mean"].copy()
    mean[1:] += rest["mean"][:-1]
    for where, a in (("starts", end), ("daily", mean)):
        for y in years:
            os.makedirs(tmp_path / where / str(y))
            for j, v in enumerate(FIELDS):
                f = a[[d.year == y for d in days], 13 * j:13 * (j + 1)].reshape(-1, 1 if v == "sp" else 13, H, W) * SCALE[v]
                np.save(tmp_path / where / str(y) / f"{v}.npy", f[:, 0] if v == "sp" else f)
    return days, rest["start"], own, eps, end, mean


def told(m, days, start, own, end, i, **kw):
    """What the fine part ``m`` makes of the day ``i`` when the core's own words for the next one are nature's."""
    fields = lambda c: unstack(torch.tensor(c), {k: torch.zeros(4, 13, 8, 16) for k in FIELDS[:-1]} | {"sp": torch.zeros(4, 8, 16)})  # noqa: E731
    carried = {k: fields(own[k][[i + 1] * 4] + start[[i] * 4]) for k in ("mean", "end")}  # what a perfect core would hand out
    return m(fields(end[[i] * 4]), fields(own["end"][[i] * 4]), carried["mean"], carried["end"], torch.full((4,), days[i].timetuple().tm_yday - 1), **kw)


def options(tmp_path, **kw):
    return argparse.Namespace(**{**dict(rests=[str(tmp_path / "rests")], starts=str(tmp_path / "starts"), daily=str(tmp_path / "daily"), train=[2001], year=2002, top=3,
                                        out_dir=str(tmp_path), name="f", columns=False, ridge=0.01), **kw})


def test_the_fit_finds_what_stays_and_what_the_mesh_takes_off(tmp_path):
    import fine_part as fp
    days, start, own, eps, end, mean = analyses(tmp_path, [2001, 2002])
    fp.fit(options(tmp_path))
    ck = torch.load(tmp_path / "f.pt", weights_only=False)
    for q, a, p in (("end", 0.6, 0.2), ("mean", 0.8, 0.1)):
        assert np.abs(ck["alpha"][q].mean(0) - a).max() < 0.03 and np.abs(ck["phi"][q].mean(0) - p).max() < 0.03 and abs(ck["beyond"][q].mean() - a) < 0.03
    left = np.load(tmp_path / "f_left.npy").astype(np.float32)
    assert left.shape[0] == 365 and abs(left.std() - 0.3) < 0.01

    m = FinePart(pi(), str(tmp_path / "f.pt"))
    i, C = 400, len(fp.NAMES)
    y, z = told(m, days, start, own, end, i, random=False)
    assert all(torch.equal(y[k][0], y[k][1]) for k in FIELDS)
    q = 13 * FIELDS.index("q")  # specific humidity cannot be negative
    keep = [c for c in range(C) if not q <= c < q + 13]
    for got, true, e in ((y, mean, eps["mean"]), (z, end, eps["end"])):
        assert (stack(got)[0].numpy() - true[i + 1] + e[i + 1])[keep].std() < 0.12  # all but what nobody knows
    a, b = told(m, days, start, own, end, i)
    d = (stack(b) - stack(z)).numpy()[:, keep]
    assert np.abs(d.sum(0)).max() < 1e-4 and abs(d.std() - 0.3) < 0.03 and float(b["q"].min()) >= 0
    corr = np.corrcoef(d[0].ravel(), left[:, 1][:, keep].reshape(365, -1))[0, 1:]
    assert abs(np.argmax(corr) - (i - 365)) % 365 <= 31 or abs(abs(np.argmax(corr) - (i - 365)) - 365) <= 31  # a day near the date


def test_a_cell_is_told_by_the_other_levels_of_its_column(tmp_path):
    """One level's word hangs on another's, with the other sign in every other cell: no factor per degree sees it, the law of the
    cells does, and the core makes of a day what the fit made of it."""
    import fine_part as fp
    days, start, own, eps, end, _ = analyses(tmp_path, [2001, 2002, 2003], column=0.5)
    err = {}
    for name, kw in (("f", {}), ("g", {"columns": True, "ridge": 0.3})):
        fp.fit(options(tmp_path, train=[2001, 2002], year=2003, name=name, **kw))
        m = FinePart(pi(), str(tmp_path / f"{name}.pt"))
        at = range(730, 1094, 14)
        e = np.stack([stack(told(m, days, start, own, end, i, random=False)[1])[0].numpy() - end[i + 1] for i in at])
        err[name] = np.sqrt((e**2).mean((0, 2)))
        kept = json.load(open(tmp_path / f"{name}.json"))["rms error, unseen: carried along | now"]
        assert abs(err[name][7] / (kept["z500"][3] / SCALE["z"]) - 1) < 0.05
    assert err["f"][7] > 0.5 and err["g"][7] < 0.4 and np.load(tmp_path / "g_left.npy").shape == (730, 2, 66, 128)


def test_every_unit_of_years_is_told_by_the_law_of_the_others():
    import fine_part as fp
    assert fp.units_of(np.array([2005, 2006, 2008, 2009, 2013, 2014, 2015, 2016, 2017])).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]
    rng = np.random.default_rng(1)
    X, unit = rng.normal(size=(300, 6, 5)).astype(np.float32), np.repeat([0, 1, -1], 100)
    W = rng.normal(size=(5, 6, 4))
    E = (np.einsum("tkg,gkc->tcg", X, W) + 0.1 * rng.normal(size=(300, 4, 5))).astype(np.float32)
    left = E.copy()
    law = fp.columns(X, left, unit, 0.0)
    for g in range(5):
        w = [np.linalg.lstsq(X[on, :, g], E[on, :, g], rcond=None)[0] for on in (unit == 0, unit == 1, unit >= 0)]
        assert np.abs(law[g] - w[2]).max() < 1e-3
        for u, k in ((0, 1), (1, 0), (-1, 2)):  # told by the other unit; an unseen day by the law of all
            assert np.abs(left[unit == u][:, :, g] - (E[unit == u][:, :, g] - X[unit == u][:, :, g] @ w[k])).max() < 1e-3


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


def test_the_later_days_have_a_panel_of_their_own(rows, tmp_path):  # noqa: F811
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V, C, G = t["n_max"] + 1, t["xbar"].shape[-1], 66, len(LAT) * len(LON)
    a, op, fine = (str(tmp_path / f"{k}.pt") for k in ("a", "op", "fine"))
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, a)
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, op)
    zero, kept = np.zeros((3, C, G), np.float32), np.full((C, 6), 0.5, np.float32)
    torch.save({"lat": LAT, "lon": LON, "top": 5, "doy": np.arange(365), "rest": {k: zero for k in ("start", "mean", "end")}, "own": {k: zero for k in ("mean", "end")},
                "alpha": {k: kept for k in ("mean", "end")}, "phi": {k: 0 * kept for k in ("mean", "end")}, "beyond": {k: kept[:, 0] for k in ("mean", "end")}}, fine)
    np.save(tmp_path / "fine_left.npy", np.random.default_rng(0).normal(size=(365, 2, C, G)).astype(np.float16))
    one, two = end_network(tmp_path / "one.pt", P, L, 5.0), end_network(tmp_path / "two.pt", P, L, 1.0)
    alone, both = (model(a, end_panel={"file": one, **kw}, operator={"file": op}, fine={"file": fine, "known": bool(kw)}) for kw in ({}, {"later": two}))
    shown, speaks = [], both.later_panel.forward
    both.later_panel.forward = lambda x, *rest: (shown.append(x), speaks(x, *rest))[1]
    with torch.no_grad():
        for m in (alone, both):
            m.pi.generator = torch.Generator().manual_seed(0)
        y1, y2 = alone(state(), FORCE), both(state(), FORCE)
        assert not shown and all(torch.equal(y1[k], y2[k]) for k in FIELDS)  # the first day is the first panel's
        told, last = both.fine.told, both._last[2]
        z1, z2 = alone(y1, FORCE), both(y2, FORCE)
    assert len(shown) == 1 and shown[0] is told and not torch.equal(z1["t"], z2["t"])
    drawn = (last["u"] - told["u"])  # what its start holds beside what is known of it: the members' draws, whose sum is zero
    assert 0.5 < float(drawn.std()) < 2 and torch.allclose(drawn[0], -drawn[1], atol=1e-2)
