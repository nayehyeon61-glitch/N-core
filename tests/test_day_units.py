"""Panel 1 from units of years on the disk (scripts/topo/day_units.py, design.md §65.41)."""
import argparse
import datetime as dt
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
from test_annihilation import field
from test_day_parts import rows  # noqa: F401 (a fixture)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_end as de  # noqa: E402
import day_units as du  # noqa: E402
from ncore.stochastic.annihilation import Blocks, slices  # noqa: E402
from ncore.stochastic.panel import FULL, season, start_channels, start_signs  # noqa: E402


def test_the_files_of_several_units_are_read_as_one(tmp_path):
    x = np.random.default_rng(0).normal(size=(50, 2, 3)).astype(np.float16)
    for k, (i, j) in enumerate(((0, 20), (20, 21), (21, 50))):
        np.save(tmp_path / f"{k}.npy", x[i:j])
    f = du.Files([tmp_path / f"{k}.npy" for k in range(3)])
    i = np.random.default_rng(1).permutation(50)[:30]
    f.ahead(i), f.ahead(i[:0]), f.ahead(np.array([49, 0]))  # nothing comes back; the days are read as before
    assert f.shape == x.shape and len(f) == 50 and np.array_equal(f[i], x[i]) and np.array_equal(f[[20, 20]], x[[20, 20]])


def test_units_in_bytes_say_the_same(tmp_path):
    """Maps written in bytes come back to half a step of the largest value over 127, a map of zeros as zeros; a unit is written anew in its place, and units
    of both kinds are read as one."""
    rng = np.random.default_rng(0)
    x = {u: (rng.normal(size=(70, 3, 4, 5)) * [[[[1e-3]], [[2.0]], [[50.0]]]]).astype(np.float16) for u in ("u1", "u2")}
    x["u1"][7, 1] = 0
    for u, v in x.items():
        os.makedirs(tmp_path / u)
        np.save(tmp_path / u / "X.npy", v)
        np.save(tmp_path / u / "target.npy", v.reshape(70, 3, 20))
    du.in_bytes(argparse.Namespace(units=["u1"], units_dir=str(tmp_path)))
    assert sorted(os.listdir(tmp_path / "u1")) == ["X.npy", "X.size.npy", "target.npy", "target.size.npy"] and np.load(tmp_path / "u1/X.npy").dtype == np.int8
    both, i = du.Files([tmp_path / u / "X.npy" for u in x]), rng.permutation(140)[:50]
    then, now = np.concatenate(list(x.values()))[i].astype(np.float32), both[i]
    assert now.dtype == np.float32 and np.array_equal(now[i >= 70], then[i >= 70])
    assert np.all(np.abs(now - then) <= 0.502 / 127 * np.abs(then).max((2, 3), keepdims=True)) and not np.array_equal(now, then)
    assert np.array_equal(both[i[i >= 70]], then[i >= 70])  # no day of the unit in bytes is asked for
    assert not both[[7]][0, 1].any() and np.array_equal(du.Files([tmp_path / "u1/target.npy"])[i[i < 70]], both[i[i < 70]].reshape(-1, 3, 20))


def little(tmp_path, monkeypatch, units, before=0.0):
    """A reference and units (name, year, days) on a small grid. Their days show the network a half of what it is asked for, in the last maps of X; with ``before``
    that much more of it lies in how the analysis changed in the six hours before the start. The rest is noise that nobody knows. → the arguments of a fit, the
    reference and the random numbers."""
    rng, lat, lon, P = np.random.default_rng(0), -90 + 180 * (np.arange(8) + 0.5) / 8, 360.0 * np.arange(16) / 16, 4
    deg = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
    aw = np.repeat(np.cos(np.deg2rad(lat)), 16)
    aw /= aw.sum()
    q = np.linalg.qr(np.concatenate([np.ones((128, 1)), rng.normal(size=(128, 8))], 1) * np.sqrt(aw)[:, None])[0]  # modes orthonormal with the areas
    ref = {"P": P, "M": 9, "rows": {"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3], "q": [3, 4]}, "deg": deg, "size": np.ones(2 * P), "area": 1.0, "lat": lat, "lon": lon,
           "to_grid": (q / np.sqrt(aw)[:, None]).T.astype(np.float32), "to_modes": (q * np.sqrt(aw)[:, None]).astype(np.float32), "cells_to_grid": np.eye(128), "xyz": np.zeros((128, 3)),
           "st": {"land_sea_mask": np.zeros((8, 16)), "geopotential_at_surface": np.zeros((8, 16)), "lat": lat}, "levels": [500], "keep": {}, "left": "f", "collection": "c", "train": [2009]}
    os.makedirs(tmp_path / "all")
    for unit, year, T in units:
        known, new = rng.normal(size=(2, T, 2 * P, 9)) / 3 * (deg > 0)
        X = rng.normal(size=(T, len(start_signs()) + 2 * P, 8, 16)).astype(np.float16)
        X[:, -2 * P:] = (known @ ref["to_grid"]).reshape(T, 2 * P, 8, 16)
        os.makedirs(tmp_path / unit)
        w = ((known + new) / 2**0.5).astype(np.float32)
        if before:
            told, size = rng.normal(size=(T, 2 * P, 9)) / 3 * (deg > 0), np.geomspace(0.01, 100, 66)[:, None, None]
            maps, w = rng.normal(size=(T, 66, 8, 16)), (w + before * told).astype(np.float32)
            maps[:, [13, 0, 1, 2, 14, 3, 4, 5]] = (told @ ref["to_grid"]).reshape(T, 2 * P, 8, 16)  # the vorticity's in maps that change their sign in the mirror as it does
            out = du.Bytes(tmp_path / unit / "earlier.npy", maps.shape)
            out[np.arange(T)] = (maps * size).astype(np.float32)
            out.flush()
        np.save(tmp_path / unit / "X.npy", X)
        np.save(tmp_path / unit / "target.npy", (w @ ref["to_grid"]).astype(np.float16))
        np.savez(tmp_path / unit / "days.npz", dates=np.array([(dt.date(year, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(T)]))
        if "counts" not in ref:
            monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0, 0.0]), 1.0))
            D = types.SimpleNamespace(**{k: ref[k] for k in du.KEPT}, w=w, train=np.ones(T, bool))
            ref["counts"] = {k: de.Counted(None, D, s).on_grid(D, torch.ones(2 * P), w @ ref["to_grid"]) for k, s in de.COUNTS.items()}
    torch.save(ref, tmp_path / "reference.pt")
    return argparse.Namespace(units=["u1", "u2"], units_dir=str(tmp_path), out_dir=str(tmp_path), year=2017, name="n", width=16, blocks=1, drop=0.0, epochs=12, batch=16, lr=4e-3,
                              decay=0.0, full=True, precision=0.5, counts="scores", seed=0, begin=None, steps="adamw", faster=1.0, earlier=False, hide=0.0, remade=None, turns=None, old_north=None), ref, rng


def test_a_network_is_fitted_from_units(tmp_path, monkeypatch, capsys):
    """The days of two units show the network half of what it is asked for: it leaves less than all of it on days of other years, and its
    file is one that ``day_end.predict`` and the core can read, marked with the years it has seen. ``check`` asks it about a unit that it
    does not know and leaves out one that it does."""
    a, ref, rng = little(tmp_path, monkeypatch, (("u1", 2001, 96), ("u2", 2002, 96), ("held", 2009, 32), ("2017", 2017, 32), ("u3", 2003, 96)))
    P = ref["P"]
    # a fit that is stopped goes on from its last epoch to the same weights; 192 days are 24 steps of 8 or 12 of 16, and both take the size of the steps as far
    b, save, left, went = argparse.Namespace(**{**vars(a), "name": "whole", "epochs": 4, "batch": [8, 16], "drop": 0.1, "turns": 4}), torch.save, [0], []

    def watched(x, file):
        save(x, file)
        if "sched" in x:  # after an epoch
            went.append((x["sched"]["last_epoch"], x["sched"]["total_steps"], int(x["opt"]["state"][0]["step"])))
            left[0] -= 1
            if left[0] == 0:
                raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", watched)
    du.fit(b)
    assert went == [(24, 96, 24), (48, 96, 48), (72, 96, 60), (96, 96, 72)]
    b.name, left[0] = "parts", 2
    with pytest.raises(KeyboardInterrupt):
        du.fit(b)
    monkeypatch.setattr(torch, "save", save)
    os.replace(tmp_path / "parts.part.new", tmp_path / "parts.part")
    capsys.readouterr()
    du.fit(b)
    assert "goes on after epoch 2" in capsys.readouterr().out and not os.path.exists(tmp_path / "parts.part")
    x, y = (torch.load(tmp_path / f"{n}.pt", weights_only=False)["state"] for n in ("whole", "parts"))
    assert all(torch.equal(x[k], y[k]) for k in x)
    du.fit(a)
    ck = torch.load(tmp_path / "n.pt", weights_only=False)
    assert ck["only"] == [2001, 2002] and ck["train"] == [2009] and ck["left"] == "f"
    X, t = (np.load(tmp_path / "2017" / f"{k}.npy") for k in ("X", "target"))
    D = types.SimpleNamespace(**{k: ref[k] for k in du.KEPT}, st=ref["st"], doy=np.arange(32))
    N = de.Net(D, X, ck["width"], ck["blocks"], 0.0, state=ck["state"])
    N.net.eval()
    with torch.no_grad():
        m = N.ask(np.arange(32))[0]  # on the modes
    left = float(ref["counts"]["rows"].square("rows", torch.from_numpy(t.astype(np.float32)) - m @ torch.tensor(ref["to_grid"])).mean())
    assert 0.45 < left < 0.9  # a half of it is noise that nobody knows
    capsys.readouterr()
    for unit in ("held", "u1"):
        du.check(argparse.Namespace(unit=unit, year=2017, nets=["n"], days=32, units_dir=str(tmp_path), out_dir=str(tmp_path)))
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("  ")]
    shares = [float(x.split("rows ")[1].split()[0]) for x in said if "share left" in x]
    assert len(said) == 4 and "has seen" in said[2] and len(shares) == 3 and shares[1] == shares[2] and all(0.45 < v < 0.9 for v in shares)
    # another fit goes on from there and remembers all the years; it asks for the same network in the same units
    a.units, a.name, a.begin, a.epochs, a.lr = ["u2"], "m", "n", 1, 1e-9
    du.fit(a)
    on = torch.load(tmp_path / "m.pt", weights_only=False)
    assert on["only"] == [2001, 2002] and all(torch.allclose(v, ck["state"][k], atol=1e-6) for k, v in on["state"].items())
    for k, v in (("width", 8), ("begin", "other")):
        torch.save({**ck, "keep": {"last": np.ones(2)}}, tmp_path / "other.pt")
        with pytest.raises(SystemExit):
            du.fit(argparse.Namespace(**{**vars(a), k: v}))
    # two of them get one readout of every place's own, from a unit that neither has seen
    a.units, a.name, a.begin, a.width, a.blocks, a.turns = ["u2"], "small", None, 8, [2, 1, 1], 4
    du.fit(a)
    with pytest.raises(SystemExit):
        du.places(argparse.Namespace(**{**vars(a), "begin": ["n", "small"], "units": ["u1"], "name": "both"}))
    du.places(argparse.Namespace(**{**vars(a), "begin": ["n", "small"], "units": ["u3"], "name": "both"}))
    both, small = (torch.load(tmp_path / f"{k}.pt", weights_only=False) for k in ("both", "small"))
    assert (ck["turns"], small["turns"], both["turns"]) == (1, 4, [1, 4])  # one of them has been taught with the globe turned, and is asked so
    assert both["width"] == [16, 8] and both["blocks"] == [1, [2, 1, 1]] and both["only"] == [2001, 2002, 2003] and both["place"]["weight"].shape == (128, 2 * 24 + 1, 2 * P)
    one, two, all_ = (de.known(D, X, x) for x in (ck, small, {**both, "place": None}))
    with torch.no_grad():
        m = [x.ask(np.arange(32))[0] for x in (one, two, all_, de.known(D, X, both))]
    assert torch.allclose(m[2], (m[0] + m[1]) / 2, atol=1e-5) and not torch.allclose(m[3], m[2], atol=1e-3)
    # the two as one panel for the later days of a forecast: the held-out days whose start can be remade give its factors, no other is asked for
    dates, w = (np.concatenate(v) for v in zip(*((np.load(tmp_path / u / "days.npz")["dates"], np.load(tmp_path / u / "target.npy") @ ref["to_modes"]) for u in ("held", "2017"))))
    os.makedirs(tmp_path / "c")
    np.save(tmp_path / "c" / "left_f.npy", w.reshape(64, 2, P, 9).astype(np.float32))

    class Remade:
        def __init__(self, X, dates, files, keep, levels):
            self.X, self.at, self.shape, self.there = X, X.at, X.shape, np.arange(64) % 4 < 3

        def __getitem__(self, i):
            assert self.there[i].all()
            return self.X[i]

    monkeypatch.setattr(de, "Remade", Remade)
    monkeypatch.setattr(du, "ROOT", str(tmp_path))
    monkeypatch.setattr(du.df, "load", lambda *_: {"dates": dates})
    torch.save({**ref, "keep": {"start": {}}}, tmp_path / "reference.pt")
    capsys.readouterr()
    du.join(argparse.Namespace(**{**vars(a), "begin": ["n", "small"], "name": "late", "remade": ["r.pt"]}))
    late, said = torch.load(tmp_path / "late.pt", weights_only=False), capsys.readouterr().out.splitlines()
    assert late["panels"] == ["n.pt", "small.pt"] and late["weight"].shape == (2, 2 * P, 3) and late["sized"] == [True, True]
    assert all(torch.load(tmp_path / f, weights_only=False)["range"].shape == (2 * P, 8, 2) for f in late["panels"])
    shares = [float(x.split("rows ")[1].split()[0]) for x in said if x.startswith("share left by the mean, held-out")]
    assert len(shares) == 3 and 0.45 < shares[2] < min(shares[:2]) + 0.01
    assert late["left"].shape == late["asked"].shape == (2 * P, 3) and np.isclose(late["asked"].sum(), (w[:32][np.arange(32) % 4 < 3].reshape(24, -1) ** 2).sum(1).mean(), rtol=2e-3)
    assert (late["left"][:, 1:] <= late["asked"][:, 1:] * 1.001).all() and late["left"].sum() < 0.75 * late["asked"].sum()
    # and for the first day, of whole starts: every held-out day is asked for
    du.join(argparse.Namespace(**{**vars(a), "begin": ["n", "small"], "name": "first", "remade": None}))
    first = torch.load(tmp_path / "first.pt", weights_only=False)
    assert np.isclose(first["asked"].sum(), (w[:32].reshape(32, -1) ** 2).sum(1).mean(), rtol=2e-3) and abs(first["left"].sum() / first["asked"].sum() - late["left"].sum() / late["asked"].sum()) < 0.05


def test_a_network_is_shown_the_six_hours_before_the_start(tmp_path, monkeypatch, capsys):
    """Half of what can be known of a day lies in how the analysis changed before its start. One network learns to use it and to do without: the days that have none are
    told no worse than by what the start says. It goes on from one that did not know of those maps, and so do its readout and its panels for the first day and for later ones."""
    a, ref, _ = little(tmp_path, monkeypatch, (("u1", 2001, 96), ("u2", 2002, 96), ("held", 2009, 32), ("2017", 2017, 32), ("u3", 2003, 96)), before=0.7)
    share = lambda x, k="rows": float(x.split(f" {k} ")[1].split()[0])  # noqa: E731
    du.fit(a)
    said = [x for x in capsys.readouterr().out.splitlines() if "share left by the mean" in x]
    plain = share(said[0])
    du.fit(argparse.Namespace(**{**vars(a), "name": "e", "begin": "n", "earlier": True, "hide": 0.4, "epochs": 16}))
    out = capsys.readouterr().out.splitlines()
    ck = torch.load(tmp_path / "e.pt", weights_only=False)
    size = np.sqrt(np.mean([(du.Files([tmp_path / u / "earlier.npy"])[np.arange(96)] ** 2 * np.cos(np.deg2rad(ref["lat"]))[:, None]).sum((2, 3)).mean(0) for u in ("u1", "u2")], 0)
                   / (16 * np.cos(np.deg2rad(ref["lat"])).sum()))
    assert ck["cin"] == len(start_signs()) + 2 * ref["P"] + 67 + 6 and np.allclose(ck["earlier"]["size"], size, rtol=1e-4) and len(ck["sign"]) == ck["cin"] - 6
    assert any("known of 192 of the days fitted, 32 held out, 32 read; 0.40 of" in x for x in out)
    shown, hidden = (share(next(x for x in out if x.startswith(k))) for k in ("share left by the mean", "  without the six hours"))
    assert shown < 0.85 * plain and shown < 0.85 * hidden and hidden < 1.1 * plain and "earlier" in torch.load(tmp_path / "n.pt", weights_only=False)
    # asked by others it is shown them, unless it is told not to be or the unit has none
    X, target, D = du.of_units(a, ref, ["u3", "2017"])
    ix = np.arange(96, 128)
    asked = lambda D, **kw: du.left(de.known(D, X, ck, **kw), ref["counts"]["scores"], target, ix)["rows"]  # noqa: E731
    here, away = asked(D), asked(D, shown=False)
    os.rename(tmp_path / "2017" / "earlier.size.npy", tmp_path / "2017" / "kept.npy")
    D2 = du.of_units(a, ref, ["u3", "2017"])[2]
    assert np.array_equal(D2.earlier[1], np.where(np.arange(128) < 96, np.arange(128), -1)) and len(D2.earlier[0]) == 96 and asked(D2) == away and here < 0.9 * away
    assert asked(types.SimpleNamespace(**{k: v for k, v in vars(D).items() if k != "earlier"})) == away  # days of a collection
    os.rename(tmp_path / "2017" / "kept.npy", tmp_path / "2017" / "earlier.size.npy")
    # one that has learnt to read them is not gone on from without them, or in other units
    for more in ({}, {"earlier": True}):
        torch.save({**ck, "earlier": {"size": 2 * size}} if more else ck, tmp_path / "other.pt")
        if more:
            monkeypatch.setattr(de.Earlier, "__init__", lambda s, X, D, size=None, days=None, was=de.Earlier.__init__: was(s, X, D, None, np.arange(96)))
        with pytest.raises(SystemExit):
            du.fit(argparse.Namespace(**{**vars(a), "name": "no", "begin": "other", **more}))


def test_days_before_the_satellites_count_in_the_north_only(tmp_path, monkeypatch, capsys):
    """Half of the days are from before 1979 and wrong in the south beyond all that a state can tell. A network taught on all of them knows less of later days than one that is
    asked for them in the north only; without being told where they count nothing is fitted."""
    a, ref, rng = little(tmp_path, monkeypatch, (("u1", 1978, 96), ("u2", 2002, 32), ("held", 2009, 32), ("2017", 2017, 32)))
    lat = np.repeat(ref["lat"], 16)
    t = np.load(tmp_path / "u1/target.npy").astype(np.float32)
    np.save(tmp_path / "u1/target.npy", (t + (lat < 0) * 4 * rng.normal(size=t.shape)).astype(np.float16))
    with pytest.raises(SystemExit, match="north"):
        du.fit(a)
    w, old = du.of_the_north([dt.date(1978, 12, 31), dt.date(1979, 1, 1)], ref["lat"], ref["lon"], 11.25)
    assert old.tolist() == [1, 0] and (w[0] == 1).all() and np.allclose(w[1].reshape(8, 16)[:, 0], [0, 0, 0, 0, 0.5, 1, 1, 1])
    share = {}
    for name, edge in (("north", 11.25), ("all", -200.0)):
        capsys.readouterr()
        du.fit(argparse.Namespace(**{**vars(a), "name": name, "old_north": edge}))
        out = capsys.readouterr().out
        assert "96 days before 1979-01-01 count north of" in out
        share[name] = float(next(x for x in out.splitlines() if "2017" in x and "share left" in x).split(" rows ")[1].split()[0])
    assert share["north"] < share["all"] - 0.03


def test_the_six_hours_before_the_starts_are_read_from_the_archive(tmp_path, monkeypatch, capsys):
    """The analysis of 18 UTC less that of 12 UTC, both without the standing tide of their hour, for the days of a unit in their order."""
    from hourly import tide_season

    from ncore.data import wb2_download as wb
    rng, L, H, W, days, short = np.random.default_rng(0), 2, 4, 8, {2003: 365, 2004: 366}, {**wb.LEVEL_VARS, **wb.SURFACE_VARS}
    six = {(y, n): rng.normal(size=(4 * T, *((H, W) if short[n] == "sp" else (L, H, W)))).astype(np.float32) for y, T in days.items() for n in short}
    tide = {h: {v: 0.3 * rng.normal(size=(5, *((H, W) if v == "sp" else (L, H, W)))) for v in du.EARLIER} for h in (12, 18)}
    for h, t in tide.items():
        np.savez(tmp_path / f"tide_{h}.npz", **t)
    fetched = []
    monkeypatch.setattr(wb, "_meta", dict)
    monkeypatch.setattr(wb, "_time_index", lambda meta, y: (y, y + 1))
    monkeypatch.setattr(wb, "_fetch_range", lambda name, meta, y, end, workers: fetched.append(name) or six[y, name])
    dates = [dt.date(2004, 12, 31), *(dt.date(2003, 5, 1) + dt.timedelta(days=k) for k in range(5)), dt.date(2004, 1, 1)]
    os.makedirs(tmp_path / "u")
    np.savez(tmp_path / "u" / "days.npz", dates=np.array([d.isoformat() for d in dates]))
    a = argparse.Namespace(units=["u"], units_dir=str(tmp_path), starts=str(tmp_path), workers=1, six="archive")
    du.earlier(a)
    got, name = du.Files([tmp_path / "u" / "earlier.npy"])[np.arange(7)], {v: k for k, v in short.items()}
    for k, d in enumerate(dates):
        i, want = d.timetuple().tm_yday - 1, []
        S = tide_season(days[d.year])[i]
        for v in du.EARLIER:
            was, now = (six[d.year, name[v]][4 * i + h // 6] - np.tensordot(S, tide[h][v], 1) for h in (12, 18))
            want.append((now.clip(0) - was.clip(0) if v == "q" else now - was).reshape(-1, H, W))
        want = np.concatenate(want)
        assert np.all(np.abs(got[k] - want) <= 0.51 / 127 * np.abs(want).max((1, 2), keepdims=True) + 1e-6)
    assert len(fetched) == 12
    du.earlier(a)
    assert len(fetched) == 12  # it is there

    os.makedirs(tmp_path / "s")  # days that begin at 06 UTC, from analyses on the disk
    np.savez(tmp_path / "s" / "days.npz", dates=np.array([d.isoformat() for d in dates]), hour=6)
    for h, t in ((0, tide[12]), (6, tide[18])):
        np.savez(tmp_path / f"tide_{h:02d}.npz", **t)
    for y in days:
        os.makedirs(tmp_path / "six" / str(y))
        for v in du.EARLIER:
            np.save(tmp_path / "six" / str(y) / f"{v}.npy", np.roll(six[y, name[v]], -2, 0))  # 12 and 18 UTC at the places of 00 and 06
    du.earlier(argparse.Namespace(**{**vars(a), "units": ["s"], "six": str(tmp_path / "six")}))
    assert len(fetched) == 12 and np.allclose(du.Files([tmp_path / "s" / "earlier.npy"])[np.arange(7)], got, atol=1e-6)
    np.savez(tmp_path / "s" / "days.npz", dates=np.array([d.isoformat() for d in dates]), hour=0)
    os.remove(tmp_path / "s" / "earlier.size.npy")
    with pytest.raises(SystemExit, match="day before"):
        du.earlier(argparse.Namespace(**{**vars(a), "units": ["s"]}))


def test_a_start_with_only_what_is_known_of_its_fine_part(tmp_path):
    """The maps of a start without what the day before does not know of its fine part are those of the fields without it, the ones that
    are shown whole too. A day whose day before is in none of the files keeps its own. ``draw`` puts a rest of the season in its place."""
    from ncore.stochastic.fine import FIELDS, SCALE
    rng, levels, L, T = np.random.default_rng(0), [250, 500, 700, 850, 925], 5, 40
    for name, year in (("f", 2005), ("g", 2017)):
        torch.save({"doy": np.arange(365), "train": [year]}, tmp_path / f"{name}.pt")
        np.save(tmp_path / f"{name}_left.npy", rng.normal(size=(365, 2, 5 * L + 1, 32)).astype(np.float16))
    keep = {v: {"clim": rng.normal(size=(3, 1 if v == "sp" else L, 4, 8)), "sd": rng.uniform(1, 2, 1 if v == "sp" else L) * SCALE[v],
                "full_mean": rng.normal(size=len(FULL)), "full_sd": rng.uniform(1, 2, len(FULL)) * SCALE[v]} for v in ("u", "v", "t", "q", "z", "sp")}
    dates = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in (2005, 2017) for i in range(T // 2)]
    S, maps, less = season([d.timetuple().tm_yday - 1 for d in dates]), {}, {}
    for v in keep:
        x = rng.normal(size=(T, 1 if v == "sp" else L, 4, 8)) * SCALE[v]
        f, r = FIELDS.index(v) * L, [np.load(tmp_path / f"{n}_left.npy").astype(np.float64) for n in "fg"]
        rest = np.stack([r[i // 20][i % 20 - 1, 1, f:f + x.shape[1]].reshape(x.shape[1:]) if i % 20 else 0 * x[0] for i in range(T)]) * SCALE[v]
        maps[v], less[v] = (y[:, 0] if v == "sp" else y for y in (x, x - rest))
    X, known = (start_channels(m, S, keep, levels) for m in (maps, less))
    files = [str(tmp_path / f"{n}.pt") for n in "fg"]
    R = de.Remade(X, dates, files, keep, levels)
    assert np.array_equal(R.there, np.arange(T) % 20 > 0) and np.allclose(R[np.arange(T)], known, atol=2e-3) and not np.allclose(X, known, atol=0.1)
    drawn = de.Remade(X, dates, files, keep, levels, draw=True)[np.arange(T)] - known
    assert np.array_equal(drawn[[0, 20]] != 0, np.zeros_like(drawn[:2], bool)) or np.abs(drawn[[0, 20]]).max() < 2e-3
    assert 0.8 < drawn[R.there].std() / (X - known)[R.there].std() < 1.2


def test_a_unit_holds_what_the_annihilation_leaves(rows, tmp_path):  # noqa: F811
    """One-day forecasts whose errors are a yearly part, what the annihilation takes off and a rest: the files of the unit hold the rest,
    the arrival and what the day before needed, in every degree. A day without a day before it is left out."""
    pi, deg = field(rows)
    rng, inv, fwd, P0, P, M, V = np.random.default_rng(0), pi.inv.double().numpy(), pi.fwd.double().numpy(), 3, 4, len(deg), pi.inv.shape[1]
    at, blocks, on_cells = slices(deg), Blocks(inv, fwd, deg), lambda c: torch.tensor(c @ inv)
    dates = [dt.date(2005, 1, 20) + dt.timedelta(days=i) for i in range(24) if i != 9]
    day = [i for i in range(len(dates)) if i not in (0, 9)]
    S = season([d.timetuple().tm_yday - 1 for d in dates]).astype(np.float64)
    draw = lambda *s: rng.normal(size=(*s, M))  # noqa: E731
    yearly = lambda c: np.einsum("ts,shpm->thpm", S, c)  # noqa: E731

    x, f, left, D = draw(23, P), draw(23, 4, P), draw(23, 4, P), 0.03 * rng.normal(size=(4, len(at), P, 18 * P))
    e = left.copy()  # the errors without their yearly part, the annihilation's share by the forecast, the start and yesterday's error
    for i in day:
        read = [blocks(torch.tensor(v, dtype=torch.float32)).numpy() for v in (f[i], np.repeat(x[i][None], 4, 0), np.repeat(e[i - 1, 3][None], 4, 0))]
        for h in range(4):
            for n, q in enumerate(at):
                e[i, h][:, q] += D[h, n] @ np.concatenate([v[h] for v in read])[:, q]
    start, forecast, rest = draw(3, P), draw(3, 4, P), draw(3, 4, P)  # yearly parts
    old, new = draw(3, P0), draw(3, P0)  # what the collection's world hands out more than its state, and what the new one does
    more = np.concatenate([new - old, np.zeros((3, P - P0, M))], 1)[:, None]
    err = e + yearly(rest + more)
    got = {"start": (x + yearly(start[:, None])[:, 0])[:, None], "err": err, "truth": err + f + yearly(forecast - more)}

    part = tmp_path / "c" / "p0"
    os.makedirs(part)
    for k, v in got.items():
        np.save(part / f"{k}.npy", v[..., :P0, :].astype(np.float32))
        np.save(part / f"q_{k}.npy", (v[:, 0] if k == "start" else v)[..., P0:, :].astype(np.float32))
    np.save(part / "balance.npy", np.zeros((23, P0, M), np.float32))
    (part / "state.json").write_text(json.dumps({"done": 23}))
    np.savez(part / "basis.npz", inv=inv, fwd=fwd, deg=deg, dates=np.array([d.isoformat() for d in dates]), rows=json.dumps({"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3]}),
             levels=np.arange(1), arg=json.dumps({"world": str(tmp_path / "w.arg")}))
    torch.save({"offset": on_cells(old)}, tmp_path / "w.pt")
    (tmp_path / "w.arg").write_text("w=" + json.dumps({"pi_field": {"tables": str(tmp_path / "w.pt")}}))
    xbar = np.concatenate([rng.normal(size=(3, P0, V)), np.zeros((3, P - P0, V))], 1)
    law = {"D": torch.tensor(D), "start": on_cells(start) + torch.tensor(xbar), "forecast": on_cells(forecast.transpose(1, 0, 2, 3)) + torch.tensor(xbar),
           "rest": on_cells(rest.transpose(1, 0, 2, 3))}
    torch.save({"xbar": torch.tensor(xbar[:, :P0]), "offset": on_cells(new), "annihilation": law}, tmp_path / "pi.pt")

    lat, lon, levels = np.array([-60.0, -20.0, 20.0, 60.0]), 45.0 * np.arange(8), [250, 500, 700, 850, 925]
    os.makedirs(tmp_path / "starts" / "2005")
    maps = {v: rng.normal(size=(365, *(() if v == "sp" else (len(levels),)), 4, 8)).astype(np.float32) for v in ("u", "v", "t", "q", "z", "sp")}
    for v, m in maps.items():
        np.save(tmp_path / "starts" / "2005" / f"{v}.npy", m)
    one = lambda v: {"clim": np.zeros((3, 1 if v == "sp" else len(levels), 4, 8)), "sd": np.ones(1 if v == "sp" else len(levels)), "full_mean": np.zeros(len(FULL)), "full_sd": np.ones(len(FULL))}
    keep = {"start": {v: one(v) for v in maps}, "arrival": np.full(P, 2.0), "last": np.full(P, 0.5)}
    to_grid = rng.normal(size=(V, 32))
    to_grid /= np.sqrt(M) * (inv @ to_grid).std()  # maps of the order of one, as half precision needs them
    ref = {"P": P, "M": M, "rows": {"all": [0, P]}, "size": np.full(2 * P, 3.0), "area": 4.0, "lat": lat, "lon": lon, "levels": levels, "keep": keep,
           "cells_to_grid": to_grid.T, "to_grid": (inv @ to_grid).astype(np.float32)}
    os.makedirs(tmp_path / "units")
    torch.save(ref, tmp_path / "units" / "reference.pt")

    a = argparse.Namespace(units_dir=str(tmp_path / "units"), tables=str(tmp_path / "pi.pt"), collection=str(tmp_path / "c"), starts=str(tmp_path / "starts"), unit="u", hour=18, apart=None)
    du.make(a)
    X, target = (du.Files([tmp_path / "units" / "u" / f"{k}.npy"])[np.arange(len(day))].astype(np.float64) for k in ("X", "target"))
    assert [dt.date.fromisoformat(str(d)) for d in np.load(tmp_path / "units" / "u" / "days.npz")["dates"]] == [dates[i] for i in day]
    same = lambda a, b: np.abs(a - b).max() < 5e-3 * np.abs(b).max()  # noqa: E731  (a byte: half of 1/127)
    on_grid = lambda c: c @ inv @ to_grid  # noqa: E731
    assert same(target, on_grid(np.concatenate([left[day, 3], left[day].mean(1)], 1)) / 1.5)
    then = X[:, -2 * P:].reshape(len(day), 2, P, 32)
    assert same(then[:, 0], on_grid((f + e - left)[day, 3]) / 2) and same(then[:, 1], on_grid(e[[i - 1 for i in day], 3]) / 0.5)
    yday = [dates[i].timetuple().tm_yday - 1 for i in day]
    assert same(X[:, :-2 * P], start_channels({v: m[yday] for v, m in maps.items()}, season(yday), keep["start"], levels))

    os.makedirs(tmp_path / "units" / "held")  # the same days, begun at 06 UTC, beside held-out ones that begin at 18 UTC as units of before say nothing of
    np.savez(tmp_path / "units" / "held" / "days.npz", dates=np.array([dates[i].isoformat() for i in (4, 5, 15)]))
    du.make(argparse.Namespace(**{**vars(a), "unit": "s", "hour": 6, "apart": "held"}))
    rest = [k for k, i in enumerate(day) if i not in (4, 5, 6, 15, 16)]
    assert np.array_equal(du.begins(a, "s"), np.array([f"{dates[day[k]]}T06" for k in rest], "datetime64[h]")) and du.begins(a, "u")[0] == np.datetime64(f"{dates[1]}T18")
    X6, target6 = (du.Files([tmp_path / "units" / "s" / f"{k}.npy"])[np.arange(len(rest))] for k in ("X", "target"))
    assert np.allclose(X6, X[rest], atol=1e-5) and np.allclose(target6, target[rest], atol=1e-5)
