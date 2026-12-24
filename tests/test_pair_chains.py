"""Which pair goes on as which, and what that costs, learned from the boards alone (scripts/topo/pair_chains.py, design.md §65.45)."""
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import pair_chains as pc  # noqa: E402

LAT, LON, K, T = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64), 12, 160
TURN, OFF, BORN = 0.4, 100.0, 0.05  # cells to the east in six hours; km that the wind leaves unsaid; births in 10⁶ km² and six hours
A = 6371.0


def chains(rng):
    """The boards of pairs that turn with the planet: the flat ones live on with a chance of one half, the deep ones with nine tenths."""
    pairs, out, place = np.zeros((0, 4)), np.zeros((T, 6, 6, 32, 64), np.float16), np.zeros((T, 6, 2, 2, 32, 64), np.int8)
    for t in range(T):
        k, z, y, x = pairs.T
        on = rng.random(len(k)) < np.where(z < np.log(1.8), 0.5, 0.9)
        north, east = OFF * rng.standard_normal((2, len(k)))
        y2, x2 = y + np.degrees(north / A), (x + TURN * 5.625 + np.degrees(east / A / np.cos(np.deg2rad(y)).clip(0.05))) % 360
        n = rng.poisson(BORN * 4 * np.pi * (A / 1e3) ** 2 * K)
        new = np.stack([rng.integers(0, K, n), np.where(rng.random(n) < 0.5, np.log(1.6), np.log(2.8)), np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(0, 360, n)], 1)
        pairs = np.concatenate([np.stack([k, z, y2, x2], 1)[on & (np.abs(y2) < 90)], new])
        k, z, y, x = pairs[np.argsort(pairs[:, 1])].T  # a cell shows the deepest, the last
        k, j, i = k.astype(int), np.round((y - LAT[0]) / 5.625).astype(int).clip(0, 31), np.round(x / 5.625).astype(int)
        out[t, k // 2, k % 2, j, i % 64] = np.expm1(z)
        place[t, k // 2, k % 2, :, j, i % 64] = np.round(254 * np.stack([(y - LAT[j]) / 5.625, x / 5.625 - i], 1).clip(-0.5, 0.5))
    return out, place


def test_the_costs_are_learned_from_the_boards_alone(tmp_path, monkeypatch, capsys):
    out, place = chains(np.random.default_rng(0))
    np.save(tmp_path / "2016.npy", out)
    np.save(tmp_path / "2016.place.npy", place)
    np.savez(tmp_path / "static.npz", lat=LAT, lon=LON)
    wind = np.zeros((T, 6, 32, 64), np.float16)
    for m, share in enumerate(pc.MOVES):  # east, what a level's pairs go with is that share of it
        wind[:, 2 * m] = (np.deg2rad(TURN * 5.625) * A * 1e3 / 21600 * np.cos(np.deg2rad(LAT)) / share)[None, :, None]
    np.savez(tmp_path / "wind.npz", wind=wind, year=np.full(T, 2016, np.int16), index=np.arange(T, dtype=np.int16))
    a = SimpleNamespace(starts=str(tmp_path), board=str(tmp_path), out=str(tmp_path), costs=str(tmp_path / "costs.npz"), years=[2016], every=1, first=0, rounds=6, deep=1.0)
    pc.learn(a)
    q = pc.Costs(**np.load(a.costs))
    flat, deep = pc.Costs.depth(np.log([1.6, 2.8]))
    seen = np.arange(len(q.near)) % 4 < 3  # the caps near the poles are small
    assert abs(q.goes[seen, flat].mean() - 0.5) < 0.06 and abs(q.goes[seen, deep].mean() - 0.9) < 0.04
    assert np.diagonal(q.grows[seen], 0, 1, 2)[:, [flat, deep]].min() > 0.8  # a pair keeps its depth
    off = np.sqrt(q.near * q.wide[:, 0] ** 2 + (1 - q.near) * q.wide[:, 1] ** 2)
    assert abs(off[seen].mean() / OFF - 1) < 0.2
    assert abs(q.birth[seen][:, [flat, deep]].sum(1).mean() / BORN - 1) < 0.25
    go = pc.laws(a)
    assert np.abs(go[:, :3] - 0.9).max() < 0.05 and "by chance alone" in capsys.readouterr().out
    # from the cells alone: how sure that is, and what a chain expects that has the places of some analyses and the cells of all
    (tmp_path / "fine").mkdir()
    np.savez(tmp_path / "fine" / "static.npz", lat=np.linspace(-90, 90, 121), lon=1.5 * np.arange(240))
    a.fine, a.unseen, a.again = str(tmp_path / "fine"), [2016], 20
    pc.sure(a)
    said = [[float(w) for w in re.findall(r"-?\d+\.\d+", x.split("taken")[1])] for x in capsys.readouterr().out.splitlines() if "taken for sure" in x]
    assert len(said) == 24 and (np.array(said)[:, 2] > np.array(said)[:, :2].max(1) - 0.02).all() and (np.array(said)[:, 2] > 0.05).all()
    pc.opened(a)
    seen, true = np.load(tmp_path / "2016.open.npy"), np.log1p(out[:, :, :2].astype(np.float32)).reshape(T, K, 32, 64)
    assert seen.shape == true.shape and np.isnan(seen[0]).all() and np.isfinite(seen[1:]).all()
    likes = [np.mean([np.corrcoef(seen[t, :, 4:-4].ravel(), true[t, :, 4:-4].ravel())[0, 1] for t in range(n, T, 20)]) for n in (1, 2, 5, 19)]
    assert likes[0] > likes[1] + 0.02 and min(likes[1:]) > 0.5 and abs(likes[2] - likes[3]) < 0.05, likes  # what is known of a place is forgotten


def test_how_sure_a_combination_is_is_learned_from_the_places():
    rng, n = np.random.default_rng(0), 40000
    g, gain, truth = rng.integers(3, size=n), rng.normal(1, 2, n), np.array([(0.5, -0.4), (1.0, 0.0), (0.3, 0.6)])
    q = 1 / (1 + np.exp(-(truth[g] * np.stack([gain, np.ones(n)], 1)).sum(1)))
    p = rng.dirichlet(np.full(16, 0.15), n)  # where in its cell the wind has taken it; with 1 − q it is another one, that lies anywhere
    point = np.where(rng.random(n) < q, (p.cumsum(1) < rng.random((n, 1))).sum(1).clip(max=15), rng.integers(16, size=n))
    got = pc.sureness(gain, np.log(16 * p[np.arange(n), point] + 1e-30), g, 4)
    assert np.abs(got[:3] - truth).max() < 0.12
    assert np.abs(got[3] - got[:3].mean(0)).max() < 0.5  # one of which nothing was seen: what holds for all


def test_what_binds_the_pairs_is_learned_from_their_places(tmp_path, capsys):
    """Boards whose pairs have settled where they lie by known bonds: warm air at 250 hPa next to cold air at 500 hPa, and two warm pairs of one kind apart."""
    import torch
    out, _ = chains(np.random.default_rng(1))
    row, east = np.meshgrid(np.arange(-pc.Bonds.ROWS, pc.Bonds.ROWS + 1), np.arange(-pc.Bonds.HALF, pc.Bonds.HALF + 1) * pc.Bonds.STEP, indexing="ij")
    phi = np.zeros(pc.Bonds.SHAPE(K), np.float32)
    phi[1, :, 6, 9] = 2.5 * np.exp(-0.5 * ((row + 1) ** 2 + ((east - 100) / 150) ** 2))
    phi[1, :, 6, 6] = -2.0 * (np.hypot(row * 167, east) < 450)
    np.savez(tmp_path / "static.npz", lat=LAT, lon=LON)
    (tmp_path / "fine").mkdir()
    np.savez(tmp_path / "fine" / "static.npz", lat=np.linspace(-90, 90, 121), lon=1.5 * np.arange(240))
    wind, q = np.zeros((T, 6, 32, 64), np.float32), pc.Costs.first(K)
    np.savez(tmp_path / "wind.npz", wind=wind, year=np.full(T, 2016, np.int16), index=np.arange(T, dtype=np.int16))
    np.savez(tmp_path / "costs.npz", **q.state())
    chain, z, rng = pc.Chain(LAT, LON, pc.MOVES, costs=q.state(), bonds=phi, sweeps=4), torch.tensor(np.log1p(out[:, :, :2]).reshape(T, K, 32, 64)).float(), torch.Generator().manual_seed(0)
    z[:, [k for k in range(K) if k not in (0, 6, 9)]] = 0  # of the others there is nothing to learn, a cyclone's kind shall stay free
    first = chain.combined(None, z[:-1], rng)  # every board goes on from one whose pairs lie as they do by the same bonds
    then = chain.combined(chain.carried(first, torch.zeros(T - 1, 6, 32, 64)), z[1:], rng)
    boards = {t: (first[t: t + 1], then[t: t + 1]) for t in range(T - 1)}
    a = SimpleNamespace(starts=str(tmp_path), fine=str(tmp_path / "fine"), out=str(tmp_path), board="", costs=str(tmp_path / "costs.npz"), bonds=str(tmp_path / "bonds.npz"), years=[0], unseen=[0], every=1, first=0,
                        worth=0.1, lean=2.0, rate=0.6, turns=4, epochs=24)
    parts = []
    for i in np.array_split(np.arange(T - 1), 40):
        was, now = (torch.cat([boards[t][n] for t in i]) for n in (0, 1))
        cell, p = chain.laws(chain.carried(was, torch.zeros(len(i), 6, 32, 64)), now[:, :K])
        point = chain.points(cell, now[:, K:].reshape(len(i), K, 2, 32, 64).permute(0, 1, 3, 4, 2).reshape(-1, 2)[cell])
        parts.append((cell, p, point, now[:, :K]))
    pc.settling, kept = (lambda *_: parts), pc.settling
    try:
        pc.bonds(a)
    finally:
        pc.settling = kept
    got, at = np.load(a.bonds)["table"], phi != 0
    assert (at.any((-1, -2)) == (got != 0).any((-1, -2))).mean() > 0.99, np.argwhere((got != 0).any((-1, -2)))  # only the laws that are there
    row, east, on = row[2:-2, 3:-3], east[2:-2, 3:-3], (got != 0).any((-1, -2))
    pull, push = (np.stack([v[1, :, 6, k][on[1, :, 6, k]].mean(0)[2:-2, 3:-3] for v in (got, phi)]) for k in (9, 6))
    assert np.corrcoef(pull.reshape(2, -1))[0, 1] > 0.85 and abs(pull[0].max() - 2.5) < 0.8
    assert push[0][(np.abs(row) <= 1) & (np.abs(east) <= 300)].mean() < -0.8  # where so few couples are left it comes near its −2 slowly
    said = [float(x.split("gained by the bonds ")[1].split()[0]) for x in capsys.readouterr().out.splitlines() if x.startswith("round")]
    assert said[-1] > 0.9 * float(torch.cat([pc.told_by_bonds(chain, q) for q in parts]).mean()) > 0


def test_the_winds_of_a_collection_are_those_of_the_operator(tmp_path, monkeypatch):
    """Departures from the yearly mean state, in the units of every part, back on the grid with that mean and its season."""
    import torch
    import day_net as dn

    from ncore.stochastic.fine import harmonics
    from ncore.stochastic.panel import season

    levels, rng = [50, 250, 500, 850], np.random.default_rng(1)
    to_modes, to_grid, deg = (np.asarray(v).T if np.ndim(v) == 2 else v for v in harmonics(LAT, LON, 8))
    V, unit = 32 * 64, np.array([1.0, 2.0, 4.0, 8.0, 1.0])[:, None]
    zeta = rng.normal(size=(3, 4, 4, len(deg))) * 1e-5 * (deg > 0)  # [days, hours, rows, modes]
    xbar = np.zeros((3, 4, V))
    xbar[0] = 1e-5 * np.sin(np.deg2rad(LAT)).repeat(64)
    truth = np.concatenate([zeta - (season(np.arange(3)) @ (xbar @ to_modes).reshape(3, -1)).reshape(3, 1, 4, -1), np.zeros((3, 4, 1, len(deg)))], 2)
    part = tmp_path / "p"
    part.mkdir()
    json.dump({"done": 3}, open(part / "state.json", "w"))
    monkeypatch.setattr("day_frame.load", lambda out, names=(): {"rows": {"zeta": [0, 4]}, "levels": np.array(levels), "inv": to_grid, "fwd": to_modes, "deg": deg, "world": "none",
                                                                "dates": np.array(["2016-01-01", "2016-01-02", "2016-01-03"])})
    monkeypatch.setattr("day_frame.parts", lambda out: [str(part)])
    monkeypatch.setattr("day_frame.stored", lambda p, name: (truth / unit, unit))
    monkeypatch.setattr("day_noise.tables_of", lambda w: ({"xbar": torch.tensor(xbar)}, {}))
    monkeypatch.setattr(dn, "sphere", lambda V: (V, None))
    monkeypatch.setattr(dn, "cells_to_grid", lambda V, faces, lat, lon: np.eye(V))
    np.savez(tmp_path / "static.npz", lat=LAT, lon=LON)
    pc.winds(SimpleNamespace(collection="c", starts=str(tmp_path), out=str(tmp_path)))
    w = np.load(tmp_path / "wind.npz")
    assert w["wind"].shape == (12, 6, 32, 64) and list(w["index"][:5]) == [4, 5, 6, 7, 8] and set(w["year"]) == {2016}
    want = pc.Carrier(LAT, LON, deg, to_grid.astype(np.float32)).wind(torch.tensor(zeta[1, 2, 1:4][None]).float())[0]
    assert np.abs(w["wind"][6] - want.numpy()).max() < 0.02 * np.abs(want.numpy()).max()
