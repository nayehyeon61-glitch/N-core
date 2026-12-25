"""The network for the fine part (scripts/topo/day_fine.py, ncore/stochastic/fine.py, design.md §65.55)."""
import argparse
import datetime as dt
import os
import sys
import types

import numpy as np
import torch
from test_annihilation import end_network
from test_day_parts import FORCE, LAT, LON, model, rows, state  # noqa: F401 (rows: a fixture)

from ncore.stochastic.fine import stack
from ncore.stochastic.panel import network, start_signs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_end as de  # noqa: E402
import day_fine as df  # noqa: E402

C, SIGN = len(df.NAMES), np.array([-1.0 if n[0] == "v" else 1.0 for n in df.NAMES])


def small(d):
    """Units of days whose fine part follows from the cell to the west and from what the day needed, and what a law of the cells leaves of them."""
    rng, lat, lon, P = np.random.default_rng(0), -90 + 180 * (np.arange(8) + 0.5) / 8, 360.0 * np.arange(16) / 16, 4
    aw = np.repeat(np.cos(np.deg2rad(lat)), 16)
    aw = torch.tensor(aw / aw.sum(), dtype=torch.float32)
    ref = {"P": P, "M": 9, "rows": {"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3], "q": [3, 4]}, "deg": np.arange(9), "size": np.full(2 * P, 3.0), "area": 4.0, "lat": lat, "lon": lon,
           "to_grid": np.zeros((9, 128)), "to_modes": np.zeros((128, 9)), "cells_to_grid": np.eye(128), "xyz": np.zeros((128, 3)), "levels": [500], "keep": {"last": np.ones(2)},
           "st": {"land_sea_mask": np.zeros((8, 16)), "geopotential_at_surface": np.zeros((8, 16)), "lat": lat}, "counts": {"scores": types.SimpleNamespace(area=aw)}}
    torch.save(ref, d / "reference.pt")
    signs = np.concatenate([start_signs(), *[np.array([-1.0, 1.0, 1.0, 1.0])] * 2])
    odd, even, left = np.where(signs < 0)[0][0], np.where(signs > 0)[0][0], {}
    for name, years in (("f", [2002, 2009]), ("f_2017", [2017])):
        left[name] = np.lib.format.open_memmap(d / f"{name}_left.npy", mode="w+", dtype=np.float16, shape=(365 * len(years), 2, C, 128))
        torch.save({"doy": np.tile(np.arange(365), len(years)), "train": years, "columns": "the law"}, d / f"{name}.pt")
    for unit, year, T in (("u2", 2002, 192), ("held", 2009, 32), ("2017", 2017, 64)):
        X, need = rng.normal(size=(T, len(signs), 8, 16)).astype(np.float16), rng.normal(size=(T, 2 * P, 128)).astype(np.float16)
        west = np.roll(X, 1, -1).reshape(T, len(signs), 128).astype(np.float32)
        y = np.where(SIGN[:, None] < 0, west[:, [odd]], 0.6 * west[:, [even]] + 0.8 * need[:, [1]])
        e = 5.0 * (0.8 * np.stack([y, y], 1) + 0.6 * rng.normal(size=(T, 2, C, 128)))
        at = {2002: 0, 2009: 365, 2017: 0}[year]
        left["f_2017" if year == 2017 else "f"][at:at + T] = e
        os.makedirs(d / unit)
        np.save(d / unit / "X.npy", X)
        np.save(d / unit / "target.npy", need)
        np.savez(d / unit / "days.npz", dates=np.array([(dt.date(year, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(T)]))
    left["f"][-1] = 7.0  # a day that no unit holds
    return aw


def test_it_finds_what_the_law_of_the_cells_leaves(tmp_path, monkeypatch, capsys):
    area = small(tmp_path)
    monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0, 0.0]), 1.0))
    a = argparse.Namespace(units=["u2"], units_dir=str(tmp_path), rests=[str(tmp_path / f"{n}.pt") for n in ("f", "f_2017")], year=2017, out_dir=str(tmp_path), fine_dir=str(tmp_path), name="n",
                           begin=None, width=16, blocks=1, drop=0.0, epochs=12, batch=16, lr=4e-3, decay=0.0, steps="adamw", faster=1.0, full=True, precision=0.5, seed=0)
    df.fit(a)
    ck = torch.load(tmp_path / "n.pt", weights_only=False)
    assert ck["cout"] == 4 * C and np.allclose(ck["need"], 1.5) and np.allclose(ck["unit"], 5.0, rtol=0.1) and ck["only"] == [2002]
    a.name, a.begin, a.epochs, a.lr = "m", "n", 1, 1e-9  # it goes on from its own weights
    df.fit(a)
    assert all(torch.allclose(v, ck["state"][k], atol=1e-6) for k, v in torch.load(tmp_path / "m.pt", weights_only=False)["state"].items())
    a.name = "n"
    a.out_dir, a.fine_dir = str(tmp_path), str(tmp_path / "told")
    os.makedirs(a.fine_dir)
    capsys.readouterr()
    df.tell(a)
    said = [float(x.split("its end ")[1].split()[0]) for x in capsys.readouterr().out.splitlines()]
    for name, ix, share in (("n", np.arange(365, 397), said[1]), ("n_2017", np.arange(64), said[2])):
        now, was = (np.load(tmp_path / f).astype(np.float32) for f in (f"told/{name}_left.npy", f"{name.replace('n', 'f', 1)}_left.npy"))
        got = ((now[ix] ** 2) @ area.numpy()).sum(0) / ((was[ix] ** 2) @ area.numpy()).sum(0)
        assert abs(got[1].mean() - share) < 2e-3 and 0.36 < share < 0.6  # 0.36 of it nobody knows
        assert got[1][SIGN < 0].mean() < 0.65 and got[1][SIGN > 0].mean() < 0.65
        kept = torch.load(tmp_path / "told" / f"{name}.pt", weights_only=False)
        assert np.array_equal(kept["doy"], np.tile(np.arange(365), len(kept["train"])))
    assert (np.load(tmp_path / "told" / "n_left.npy")[729] == 7).all() and "columns" not in torch.load(tmp_path / "told" / "n.pt", weights_only=False)


def test_in_the_core_it_is_told_what_the_day_was_given(rows, tmp_path):  # noqa: F811
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V, G = t["n_max"] + 1, t["xbar"].shape[-1], len(LAT) * len(LON)
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    zero, kept = np.zeros((3, C, G), np.float32), np.full((C, 6), 0.5, np.float32)
    torch.save({"lat": LAT, "lon": LON, "top": 5, "doy": np.arange(365), "rest": {k: zero for k in ("start", "mean", "end")}, "own": {k: zero for k in ("mean", "end")},
                "alpha": {k: kept for k in ("mean", "end")}, "phi": {k: 0 * kept for k in ("mean", "end")}, "beyond": {k: kept[:, 0] for k in ("mean", "end")}}, tmp_path / "f.pt")
    left = np.random.default_rng(0).normal(size=(365, 2, C, G)).astype(np.float16)
    for k, name in enumerate(("f", "g")):
        np.save(tmp_path / f"{name}_left.npy", (1 + k) * left)
    panel, sg = end_network(tmp_path / "p.pt", P, L, 5.0), np.where(np.arange(P) < L, -1.0, 1.0)
    ck = torch.load(panel, weights_only=False)
    ck["unit"][:L] = ck["unit"][P:P + L] = 1e-7
    torch.save(ck, panel)
    torch.manual_seed(3)
    net = network(ck["cin"] + 2 * P, 4 * C, 8, 1)
    torch.nn.init.normal_(net.last.weight, std=0.01)
    need = np.where(np.arange(2 * P) % P < L, 1e-5, 1.0)
    torch.save({**ck, "state": net.state_dict(), "cin": ck["cin"] + 2 * P, "cout": 4 * C, "sign": np.concatenate([ck["sign"], sg, sg]), "out_signs": np.concatenate([SIGN, SIGN, np.ones(2 * C)]),
                "unit": np.linspace(0.5, 1.5, 2 * C), "need": need, "weights": np.full(G, 1 / G)}, tmp_path / "g.pt")
    pi, S = model(plain).pi, np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    fine = {"file": str(tmp_path / "f.pt"), "known": True}
    without, m = (model(str(tmp_path / "a.pt"), end_panel={"file": panel}, operator={"file": str(tmp_path / "op.pt")}, fine=kw) for kw in (fine, {**fine, "net": str(tmp_path / "g.pt")}))
    seen, asked, drawn, draws = [], m.fine.net.forward, [], without.fine._draws
    m.fine.net.forward = lambda *x: seen.append((x, asked(*x))) or seen[-1][1]
    without.fine._draws = lambda doy: drawn.append(draws(doy)) or drawn[-1]
    with torch.no_grad():
        for w in (without, m):
            w.pi.generator = torch.Generator().manual_seed(0)
        y0, y1 = without(state(), FORCE), m(state(), FORCE)
        (_, doy, arrival, last, made), new = seen[0]
        assert float(new.mean(-1).abs().max()) < 1e-4 * float(new.std())
        assert torch.equal(made[:, :P], m.needed) and torch.equal(arrival, m.arrival) and not last.any() and doy.tolist() == [0, 0]
        told, needed = m.fine.told, m.needed
        for a, b, k, more in ((y0, y1, 0, 1), (without._last[2], m._last[2], 1, 1), (without.fine.told, told, 1, 0)):
            now = slice(0, 52)  # z t u v: the vapour stays above nothing
            assert torch.allclose((stack(b) - stack(a))[:, now], (new + more * drawn[0])[:, k, now], atol=5e-3)  # it draws from twice as much
        m(y1, FORCE)
    assert seen[1][0][0] is told and torch.equal(seen[1][0][3], needed)
