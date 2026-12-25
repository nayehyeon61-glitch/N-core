"""The creation that belongs to the state of its day (ncore/stochastic/matched.py, scripts/topo/day_matched.py, design.md §65.53)."""
import argparse
import datetime as dt
import os
import sys
import types

import numpy as np
import pytest
import torch
from test_annihilation import end_network
from test_day_parts import FORCE, model, rows, state  # noqa: F401 (rows: a fixture)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402
import day_matched as dm  # noqa: E402
import day_reader as dr  # noqa: E402
import day_units as du  # noqa: E402
from ncore.stochastic.matched import Matched, between, by_degree, carried, slices  # noqa: E402
from ncore.stochastic.panel import start_signs  # noqa: E402

DEG = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
UNITS = ["u1", "u2"]


def test_a_draw_gets_the_covariances_and_is_moved_as_little_as_can_be():
    g = np.random.default_rng(0)
    a, b = g.normal(size=(2, 3, 5, 5))
    was, to = a @ a.transpose(0, 2, 1) + 0.1 * np.eye(5), b @ b.transpose(0, 2, 1)
    T = carried(was, to)
    assert (T[0] == 0).all() and np.allclose(T[1:] @ was[1:] @ T[1:].transpose(0, 2, 1), to[1:])
    s = np.sqrt(np.einsum("nrr->nr", was))
    optimal = T / s[:, :, None] * s[:, None]
    assert np.allclose(optimal, optimal.transpose(0, 2, 1))  # a symmetric positive map is the gradient of a convex function
    assert np.allclose(carried(was, was)[1:], np.eye(5))
    c = torch.randn(4, 5, 9)
    got = by_degree(torch.as_tensor(T).float(), c, slices(DEG))
    assert (got[..., 0] == 0).all() and torch.allclose(got[..., 4:], torch.as_tensor(T[2]).float() @ c[..., 4:], atol=1e-5)


def test_the_path_and_its_velocity():
    b, e, t, h = torch.randn(3, 2, 7, dtype=torch.float64), torch.randn(3, 2, 7, dtype=torch.float64), torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64), 1e-6
    w, v = between(b, e, t)
    assert torch.allclose(w[0], b[0]) and torch.allclose(w[2], e[2]) and torch.allclose((between(b, e, t + h)[0] - w) / h, v, atol=1e-4)


def test_the_flow_begins_as_the_law_and_knows_no_hemisphere():
    torch.manual_seed(0)
    signs = np.array([1.0, -1.0, 1.0]), np.array([-1.0, 1.0])
    flow = Matched(*signs, 8)
    shown, known, size, w, fixed = torch.randn(2, 3, 8, 16), *torch.randn(3, 2, 2, 8, 16), torch.randn(2, 6, 8, 16)
    assert torch.equal(flow.draw(shown, known, size, w, fixed, 3), w)
    torch.nn.init.normal_(flow.net.last.weight, std=0.1)
    x = flow.mirror.into(torch.cat([shown, known, size, w, torch.ones(2, 2, 8, 16), fixed], 1))
    a, b, c, d, f = x[:, :3], x[:, 3:5], x[:, 5:7], x[:, 7:9], x[:, 11:]
    t = torch.zeros(2)
    there, here = flow(a, b, c, d, t, f), flow(shown, known, size, w, t, fixed)
    assert float(here.detach().abs().max()) > 1e-3 and torch.allclose(flow.mirror.back(there), here, atol=1e-5) and torch.allclose(c.flip(-2), size)


def test_a_motion_counts_as_far_as_it_has_been_right():
    g, deg, rows = torch.Generator().manual_seed(0), np.repeat(np.arange(13), 2 * np.arange(13) + 1), {"zeta": [0, 2], "lnps": [2, 3]}
    true, wrong = torch.randn(2, 400, 3, len(deg), generator=g)
    small = torch.as_tensor(deg >= 6).float()
    said = torch.where(torch.arange(3)[:, None] < 2, small * true + (1 - small) * wrong, 0.8 * true)  # the first kind of rows is wrong about the large scales, the other says a little too little
    got = dm.right(true + torch.randn(true.shape, generator=g), said, deg, rows)
    assert (got[:, 0] == 0).all() and np.allclose(got[:2, 1:4], 0, atol=0.03) and np.allclose(got[:2, 9:], 1, atol=0.03) and np.allclose(got[2, 1:], 1.25, atol=0.05)
    assert np.array_equal(got[0], got[1])


def small(d, monkeypatch):
    """Units in which the need of a day is told by the maps that it is shown, by what arrives and by the need of the day before."""
    rng, lat, lon, P = np.random.default_rng(0), -90 + 180 * (np.arange(8) + 0.5) / 8, 360.0 * np.arange(16) / 16, 4
    aw = np.repeat(np.cos(np.deg2rad(lat)), 16)
    aw /= aw.sum()
    la, lo = (v.ravel() for v in np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij"))
    q = np.linalg.qr(np.concatenate([np.ones((128, 1)), rng.normal(size=(128, 8))], 1) * np.sqrt(aw)[:, None])[0]  # modes orthonormal with the areas
    to_grid, to_modes = (q / np.sqrt(aw)[:, None]).T.astype(np.float32), (q * np.sqrt(aw)[:, None]).astype(np.float32)
    ref = {"P": P, "M": 9, "rows": {"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3], "q": [3, 4]}, "deg": DEG, "size": np.ones(2 * P), "area": 1.0, "lat": lat, "lon": lon, "to_grid": to_grid,
           "to_modes": to_modes, "cells_to_grid": np.eye(128), "xyz": np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1),
           "st": {"land_sea_mask": np.zeros((8, 16)), "geopotential_at_surface": np.zeros((8, 16)), "lat": lat}, "levels": [500], "keep": {}, "left": "f", "collection": "c", "train": [2009]}
    monkeypatch.setattr(df, "load", lambda C, names=(): {"inv": to_grid, "fwd": to_modes})
    monkeypatch.setattr(dm, "ROOT", str(d))
    monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0, 0.0]), 1.0))
    os.makedirs(d / "runs/topo/day_operator")
    for unit, year, T in (("u1", 2001, 160), ("u2", 2002, 160), ("held", 2009, 32), ("2017", 2017, 64)):
        known, last = rng.normal(size=(2, T, 2 * P, 9)) / 3 * (DEG > 0)
        last[:, :P] = last[:, :1]  # the rows go together
        X = rng.normal(size=(T, len(start_signs()) + 2 * P, 8, 16)).astype(np.float16)
        X[:, -2 * P:-P], X[:, -P:] = ((v[:, :P] @ to_grid).reshape(T, P, 8, 16) for v in (known, last))
        w = (known + last).astype(np.float32) / 2**0.5
        os.makedirs(d / unit)
        np.save(d / unit / "X.npy", X)
        np.save(d / unit / "target.npy", (w @ to_grid).astype(np.float16))
        np.savez(d / unit / "days.npz", dates=np.array([(dt.date(year, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(T)]))
        if unit == "u1":
            D = types.SimpleNamespace(**{k: ref[k] for k in du.KEPT}, w=w, train=np.ones(T, bool))
            ref["counts"] = {k: de.Counted(None, D, s).on_grid(D, torch.ones(2 * P), w @ to_grid) for k, s in de.COUNTS.items()}
    torch.save(ref, d / "reference.pt")
    S = np.zeros((3, 2 * P, 2 * P))
    S[1:] = 0.2 * np.eye(2 * P) + 0.1 * np.eye(2 * P, k=P) + 0.1 * np.eye(2 * P, k=-P)
    torch.save({"S": S, "lag1": np.zeros((2, 3)), "inv": to_grid, "deg": DEG, "when": "end"}, d / "runs/topo/day_operator/c.pt")
    du.fit(argparse.Namespace(units=["u2"], units_dir=str(d), out_dir=str(d), year=2017, name="n", width=8, blocks=1, drop=0.0, epochs=1, batch=16, lr=4e-3, decay=0.0, full=True, precision=0.5,
                              counts="scores", seed=0, begin=None, steps="adamw", faster=1.0, turns=None, earlier=False, hide=0.0, remade=None))
    net = torch.load(d / "n.pt", weights_only=False)
    torch.save({**net, "only": [1999], "range": np.tile([-9.0, 9.0], (2 * P, 8, 1))}, d / "n.pt")  # as if it had learnt from other years
    return ref


def args(d, **kw):
    return argparse.Namespace(**{**dict(units=UNITS, units_dir=str(d), out_dir=str(d), panel="n", known="n", creation="c", name="m", year=2017, some=1000, every_unseen=1, hold=16, width=16, blocks=1, drop=0.0,
                                        epochs=30, batch=16, lr=4e-3, decay=0.0, steps="adamw", faster=1.0, slow=0.9, full=True, pool=64, verbose=False, members=4, flow_steps=4, keep=None, seed=0, begin=None,
                                        reader=None, weight=1.0, scored=16, counted=4, lessons=64, ridge=0.02, along=8, noises=1, best=0.0, sparse=1, kept=None, own=None, inherited=0.75), **kw})


def test_the_flow_learns_what_belongs_to_the_day(tmp_path, monkeypatch, capsys):
    ref = small(tmp_path, monkeypatch)
    P, G, F = ref["P"], torch.tensor(ref["to_grid"]), torch.tensor(ref["to_modes"])
    dm.answers(args(tmp_path, units=[*UNITS, "2017"]))
    # what is read back of an answer is what the panel says, seen on the grid
    a = args(tmp_path)
    X, target, days = du.of_units(a, ref, ["u1"])
    with torch.no_grad():
        m, s = dm.dl.panel(a, ref, X, days)(np.arange(20))
    known, size = dm.read(*(torch.from_numpy(np.load(tmp_path / f"u1/n.{k}.npy")[:20]) for k in ("known", "size")))
    assert torch.allclose(known, m[:, :P] @ G, atol=0.02) and torch.allclose(size, 0.5 * s[:, :P], atol=0.016)
    torch.save({**torch.load(tmp_path / "n.pt", weights_only=False), "only": [2001]}, tmp_path / "seen.pt")
    with pytest.raises(SystemExit):  # of days that it has learnt from a panel knows too much
        dm.answers(args(tmp_path, units=["u1"], panel="seen"))

    dm.law(a)
    z = torch.load(tmp_path / "runs/topo/day_operator/m.law.pt", weights_only=False)
    for side in ("lessons", "use"):
        E, was, T = (z[side][k][1:] for k in ("E", "was", "T"))
        assert np.allclose(T @ was @ T.transpose(0, 2, 1), E, atol=0.02 * E.max())
    assert np.allclose(z["back"][:, 1:], 1.0, atol=1e-3) and (z["back"][:, 0] == 0).all()  # this grid holds its modes
    assert np.allclose(z["of_end"][1:], 0.5 * np.eye(P), atol=0.12) and (z["of_end"][0] == 0).all()
    L = dm.Lessons(a, ref, UNITS, "n", z)
    i = np.arange(0, 320, 2)
    known, size = L.panel(i)
    law, rest = dm.Law("c", L, torch.Generator().manual_seed(3)), (L.need(i) - known) / L.q
    b = torch.cat([L.base(law.draw(len(i), P), size) for _ in range(8)])
    c = [torch.einsum("bpm,brm->pr", *[x @ F * torch.tensor(DEG > 0)] * 2) / len(x) for x in (b, rest)]
    assert torch.allclose(c[0], c[1], atol=0.15 * float(c[1].max())) and abs(float((rest.square() @ L.area).mean()) - 1) < 0.1

    # a fit that is stopped goes on from its last epoch to the same weights
    save, left = torch.save, [3]

    def stopped(x, file):
        save(x, file)
        left[0] -= str(file).endswith(".part.new")
        if not left[0]:
            raise KeyboardInterrupt

    b = args(tmp_path, epochs=4, drop=0.1)
    for n in ("whole", "parts", "more"):
        os.link(tmp_path / "runs/topo/day_operator/m.law.pt", tmp_path / f"runs/topo/day_operator/{n}.law.pt")
    b.name = "whole"
    dm.fit(b)
    b.name = "parts"
    monkeypatch.setattr(torch, "save", stopped)
    with pytest.raises(KeyboardInterrupt):
        dm.fit(b)
    monkeypatch.setattr(torch, "save", save)
    f = tmp_path / "runs/topo/day_operator/parts.matched.part"
    os.replace(f"{f}.new", f)
    capsys.readouterr()
    dm.fit(b)
    assert "goes on after epoch 3" in capsys.readouterr().out and not os.path.exists(f)
    x, y = (torch.load(tmp_path / f"runs/topo/day_operator/{n}.matched.pt", weights_only=False)["state"] for n in ("whole", "parts"))
    assert all(torch.equal(x[k], y[k]) for k in x)
    dm.fit(args(tmp_path, name="more", begin="whole", epochs=1, lr=1e-12))  # another fit begins where this one has ended
    y = torch.load(tmp_path / "runs/topo/day_operator/more.matched.pt", weights_only=False)["state"]
    assert all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)

    dm.fit(a)
    ck = torch.load(tmp_path / "runs/topo/day_operator/m.matched.pt", weights_only=False)
    assert ck["years"] == [2001, 2002] and ck["law"]["creation"] == "c"
    told = lambda: (dm.tell(args(tmp_path, keep=str(tmp_path / "told.npz"))), np.load(tmp_path / "told.npz"))[1]  # noqa: E731
    size = lambda t: np.einsum("dmpk,dmpk->pk", *[t["flow"].astype(np.float64) @ F.numpy()] * 2) / t["flow"].shape[0] / 4  # noqa: E731
    before = size(told())
    dm.even(a)  # what the network has made too large or too small
    t, g = told(), torch.load(tmp_path / "runs/topo/day_operator/m.matched.pt", weights_only=False)["gain"]
    assert (g[:, 0] == 0).all() and (g[:, 1:] > 0.8).all() and (g[:, 1:] < 1.5).all()
    out, E = capsys.readouterr().out, np.einsum("nrr->rn", ck["law"]["use"]["E"])[:, DEG]
    off = [float(np.abs(np.log(s[:, DEG > 0].mean(1) / E[:, DEG > 0].mean(1))).max()) for s in (before, size(t))]
    assert off[1] < 0.02 and off[1] < off[0]
    assert t["ix"].tolist() == list(range(2, 64)) and t["law"].shape == t["flow"].shape == (62, 4, P, 128) and "CRPS" in out
    # the panel has learnt next to nothing: what it leaves goes with the need of the day before. A draw of the law does so by chance, one that the flow has moved lies along it
    last = np.load(tmp_path / "2017/X.npy")[2:, -P:].reshape(62, P, 128).astype(np.float32) @ ref["to_modes"]
    along = {}
    for k in ("law", "flow"):
        c = t[k].astype(np.float32) @ ref["to_modes"]
        along[k] = float(np.mean(np.einsum("dmpk,dpk->dm", c, last) ** 2 / np.einsum("dmpk,dmpk->dm", c, c) / np.einsum("dpk,dpk->d", last, last)[:, None]))
    print(out, along)
    assert along["law"] < 0.3 and along["flow"] > along["law"] + 0.25


class Plain:
    """A reader that is told the odds of every pair by the rows themselves."""
    def __call__(self, x, fixed, turned=None):
        return (x.view(len(x), 12, 3, *x.shape[2:]) - 1).sigmoid()


def test_the_boards_score_is_that_of_nature_and_least_for_its_law():
    """Two states drawn of nature's law, of one with the same single pairs that knows nothing of their company, and of one that makes too few of them: the
    score is what the mean of many draws gives for each of them, and nature's law has the least."""
    g, lat, B, H, W = torch.Generator().manual_seed(0), -90 + 180 * (np.arange(8) + 0.5) / 8, 200, 8, 16
    T, known = dr.Topology(Plain(), lat), torch.randn(B, 1, H, W, generator=g)
    new = lambda n=1: torch.randn(B, n, H, W, generator=g)  # noqa: E731
    law = {"nature": lambda: (known + new()).expand(B, 36, H, W), "alone": lambda: known + new(36), "few": lambda: 0.4 * (known + new()).expand(B, 36, H, W)}
    fixed, true = torch.zeros(B, 6, H, W), law["nature"]()
    T.fit([(true[:100], fixed[:100]), (true[100:], fixed[100:])])
    said, many, level = {}, 24, lambda v: v + ((true - v).mean(-1) @ T.area)[..., None, None]
    for k, f in law.items():
        said[k] = float(torch.stack([T(f(), f(), true, fixed)[0] for _ in range(many)]).mean())
        one, two = (sum(T.seen(level(f()), fixed) for _ in range(many)) / many - T.seen(true, fixed) for _ in range(2))
        assert abs(float(T.score(one, two)) / said[k] - 1) < 0.03
    assert said["nature"] < said["alone"] - 0.02 and said["nature"] < said["few"] - 0.02 and said["nature"] < 1
    # all of a field may go up or down: its pairs stay the same
    one, two = law["alone"](), law["alone"]()
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(T(one + 3, two - new(1).mean((-2, -1), keepdim=True), true, fixed), T(one, two, true, fixed)))
    # what a law has in excess on every day is nothing for nature's, and less than nothing for one that makes fewer storms
    more = {k: sum(T(f(), f(), true, fixed)[1] for _ in range(many)) / many for k, f in law.items()}
    assert more["few"].shape == (36 + 2 * 12, 3)
    T.wrong = more["few"] * T.daily  # as much less, said by a reader that is wrong about draws, is not an excess
    assert float(T(law["few"](), law["few"](), true, fixed)[1].abs().max()) < 0.3 * float(more["few"].abs().max())
    T.wrong = 0.0
    assert float(T.common(more["nature"], more["nature"])) < 0.2 * float(T.common(more["few"], more["few"])) and (more["few"][dr.ALL] @ T.share) < -0.05
    # the five of a storm in one cell; south of the equator the vorticity's lows are the cyclones
    p = torch.zeros(1, 12, 3, H, W)
    p[0, [2, 0, 4, 6, 9], :, 6, 3] = p[0, [3, 1, 5, 6, 9], :, 1, 5] = 1.0
    f = T.told(p)[0]
    assert f.shape == (36 + 2 * 12, H, W) and f[dr.ALL].nonzero().tolist() == [[1, 5], [6, 3]] and f[36 + 12:].sum() == 0
    n = T(law["few"](), law["few"](), true, fixed)[2]
    assert n[0] < 0.7 * n[1] and abs(float(T(law["nature"](), law["nature"](), true, fixed)[2] @ torch.tensor([1.0, -1.0]) / n[1])) < 0.1


def test_the_flow_learns_from_the_board(tmp_path, monkeypatch, capsys):
    """On lessons of which the flow has learnt nothing yet the board's score alone makes its draws better, on days that are held out too."""
    ref = small(tmp_path, monkeypatch)
    P, at = ref["P"], tmp_path / "runs/topo/day_operator"
    torch.save({**ref, "keep": {"arrival": np.ones(P)}}, tmp_path / "reference.pt")
    dm.answers(args(tmp_path, units=[*UNITS, "2017"]))
    dm.law(args(tmp_path))
    dm.fit(args(tmp_path, epochs=1, lr=1e-9))
    dm.even(args(tmp_path))
    torch.manual_seed(1)
    had = np.zeros((12, 3, 8, 1))
    net = dr.Reader(de.signs(ref["rows"], P), dr.SWAPPED, had, 8)
    torch.nn.init.normal_(net.net.last.weight, std=0.5)
    torch.save({"sign": de.signs(ref["rows"], P), "kinds": dr.SWAPPED, "had": had, "width": 8, "state": net.net.state_dict(), "size": np.full(P, 0.5), "limit": np.full((P, 8), 50.0)}, at / "r.reader.pt")
    r, x, fixed = dr.Reader.of(at / "r.reader.pt"), torch.randn(3, P, 8, 16), torch.randn(3, 6, 8, 16)
    there = r.mirror.into(torch.cat([x, fixed], 1))
    assert torch.allclose(r.turned(r(there[:, :P], there[:, P:])), r(x, fixed), atol=1e-5) and not any(q.requires_grad for q in r.parameters())

    a, z = args(tmp_path, name="b", begin="m", reader="r", weight=30.0, epochs=3, lr=1e-3), torch.load(at / "m.law.pt", weights_only=False)
    L = dm.Lessons(a, torch.load(tmp_path / "reference.pt", weights_only=False), UNITS, "n", z)
    i, unit = np.arange(5), L.unit[0, :P, 0]
    assert torch.allclose(L.arrival(i), torch.from_numpy(L.X[i][:, -2 * P:-P].astype(np.float32)).flatten(2) / unit[:, None])
    board = dm.ByTheBoard(a, L, torch.load(at / "m.matched.pt", weights_only=False))
    assert torch.allclose(board.state(L, i, L.need(i)).flatten(2), ((L.arrival(i) + L.need(i)) * unit[:, None] / 0.5))
    os.link(at / "m.law.pt", at / "b.law.pt")
    capsys.readouterr()
    dm.fit(a)
    out = [x.split("the board's score: ")[1].split("; ") for x in capsys.readouterr().out.splitlines() if "the board's score" in x]
    said = np.array([[float(v) for v in x[0].split(", ")][-2:] for x in out])
    print(said)
    assert len(said) == 4 and (said[-1] < 0.8 * said[0]).all()
    was, new = (torch.load(at / f"{k}.matched.pt", weights_only=False) for k in "mb")  # it was scored with the old one's factors, and has them
    assert (was["gain"] == new["gain"]).all() and (was["even"] == new["even"]).all()
    # a fiftieth of what is counted in excess goes by one move of the weights, in both halves of the days, and the velocities are moved less at every step
    def excess(name):
        ck = torch.load(at / f"{name}.matched.pt", weights_only=False)
        flow = Matched(*L.signs, ck["width"], ck["blocks"])
        flow.net.load_state_dict(ck["state"])
        law = dm.Law(z["creation"], L, torch.Generator().manual_seed(0), 64)
        return torch.stack([dm.judged(L, flow, law, i, board)[-1] for i in np.array_split(np.arange(len(L)), 2)]), ck
    had = excess("m")[0]
    torch.save({"more": 0.02 * had.mean(0) * board.topology.daily}, at / "m.count.pt")
    dm.meet(args(tmp_path, name="e", begin="m", reader="r", counted=1))
    way = [x for x in capsys.readouterr().out.splitlines() if x.startswith("length")][0]
    way = np.array([[float(v) for v in x.split()] for x in way.split("by: ")[1].split(" (")[0].split(", ")])
    has, moved = excess("e")
    had, has = ((board.topology.groups @ v).flatten(1) for v in (had, has))
    gone = ((had - has) * had).sum(1) / (0.02 * had.square().sum(1))
    print(way, gone)
    assert (np.diff(way[:, 1]) <= 0).all() and way[-1, 1] < 0.9 * way[0, 1] and (np.diff(way[:, 0]) >= 0).all() and (moved["gain"] == was["gain"]).all() and (at / "e.law.pt").exists()
    assert ((gone > 0.5) & (gone < 2)).all()
    # so it does where what the draws of a day have in common weighs more; those of a day are told apart from those of the next
    dm.meet(args(tmp_path, name="f", begin="m", reader="r", counted=1, noises=4, best=9.0, sparse=4))
    out = capsys.readouterr().out.splitlines()
    way, common = ([x for x in out if x.startswith(k)][0] for k in ("length", "of the change"))
    way = np.array([[float(v) for v in x.split()] for x in way.split("by: ")[1].split(" (")[0].split(", ")])
    common = [float(x.split(" ")[0]) for x in common.split("in common ")[1].split(", ")]
    has = (board.topology.groups @ excess("f")[0]).flatten(1)
    gone = ((had - has) * had).sum(1) / (0.02 * had.square().sum(1))
    print(way, common, gone)
    assert (np.diff(way[:, 1]) <= 0).all() and way[-1, 1] < 0.9 * way[0, 1] and ((gone > 0.5) & (gone < 2)).all() and all(0 < x < 1 for x in common)
    flow = Matched(*L.signs, was["width"], was["blocks"])
    d, v = dm.miss(L, flow, lambda n: torch.zeros(n, P, L.to_grid.shape[0]), i, torch.Generator().manual_seed(0), False, 3)
    assert d.shape == (3 * len(i), P, L.to_grid.shape[1]) and torch.allclose(v[:len(i)], v[len(i):-len(i)]) and torch.allclose(v[:len(i)], v[-len(i):]) and not torch.allclose(v[0], v[1])
    # the states that its draws make are kept for the next reader
    torch.save({"size": np.full(P, 0.5), "limit": np.full((P, 8), 2.0)}, at / "w.pt")
    dm.states(args(tmp_path, name="b", board="w", every_unseen=4, keep=str(tmp_path / "s.npz")))
    f, days = np.load(tmp_path / "s.npz"), [str(d) for u in UNITS for d in np.load(tmp_path / u / "days.npz")["dates"]]
    assert list(f["dates"]) == days + [str(d) for d in np.load(tmp_path / "2017/days.npz")["dates"]][::4] and f["fixed"].shape == (len(f["dates"]), 6, 8, 16)
    nature = ((L.arrival(np.arange(len(L))) + L.need(np.arange(len(L)))) * unit[:, None] / 0.5).view(len(L), P, 8, 16)
    assert np.abs(f["x"]).max() <= 2 and np.corrcoef(f["x"][:len(L)].ravel(), nature.clamp(-2, 2).numpy().ravel())[0, 1] > 0.5
    # and its storms are counted beside those of nature's states of the same days: as many in these themselves, more where the rows that the board looks at are higher
    word = lambda c: torch.cat([1 - c[:, :12, None].sigmoid(), 0 * c[:, :12, None].expand(-1, -1, 7, -1, -1), c[:, :12, None].sigmoid()], 2)  # noqa: E731
    word.classes = types.SimpleNamespace(PARTS=0)
    monkeypatch.setattr("ncore.stochastic.refined.RefinedBoard", lambda f: types.SimpleNamespace(word=word, size=np.full((P, 1), 0.5), limit=np.full((P, 8), 2.0)))
    monkeypatch.setattr(dr, "Asked", lambda R: lambda x, S: x.repeat(1, 3, 1, 1))
    for more, low, high in ((0.0, 1.0, 1.0), (0.5, 1.2, 3.0)):
        np.savez(tmp_path / "k.npz", x=(nature.clamp(-2, 2) + more).numpy(), dates=days)
        capsys.readouterr()
        dm.count(args(tmp_path, board="w", keep=str(tmp_path / "k.npz")))
        out = capsys.readouterr().out.splitlines()
        assert len(out) == 1 and out[0].startswith(f"{len(L)} days of u1 u2") and low - 1e-3 <= float(out[0].split("complete storms ")[1].split(" ")[0]) <= high + 1e-3, out
    # days of the world's own forecasts, from states that it has made itself: as many storms as nature has in the season, and more where the rows are higher
    lead = np.arange(160) % 3 + 2
    days_ = [str(d) for d in np.load(tmp_path / "u1/days.npz")["dates"]]
    level = np.ones((4, P, 3), np.float32)
    level[2:] = 1.5  # what is drawn on the later days grows
    dm.count(args(tmp_path, board="w", keep=str(tmp_path / "k.npz")))  # what nature has in every season
    for more, low, high in ((0.0, 0.9, 1.1), (0.5, 1.2, 3.0)):
        os.makedirs(tmp_path / "own", exist_ok=True)
        np.save(tmp_path / "own/X.npy", np.load(tmp_path / "u1/X.npy"))
        np.save(tmp_path / "own/target.npy", np.load(tmp_path / "u1/target.npy")[:, :P] + np.float16(0.5 * more) / unit.numpy()[None, :, None].astype(np.float16))
        for k in ("known", "size"):
            np.save(tmp_path / f"own/core.{k}.npy", np.load(tmp_path / f"u1/n.{k}.npy"))
        np.savez(tmp_path / "own/days.npz", dates=days_, start=days_, lead=lead, level=level)
        (tmp_path / "own/world.arg").write_text('w={"operator": {"matched": "some/where/m.matched.pt"}}')
        capsys.readouterr()
        dm.count(args(tmp_path, board="w", own=["own"]))
        out = capsys.readouterr().out.splitlines()
        assert [x.split(":")[0] for x in out] == ["level 2", "level 3", "level 4"], out
        assert low < np.mean([float(x.split("complete storms ")[1].split(",")[0]) for x in out]) < high, out
    # a flow that has not made these days itself: what it makes more of them than the one that has comes beside; one with larger draws makes more, and the other way round
    mine = torch.load(at / "m.own.pt", weights_only=False)
    torch.save({**was, "even": 1.5 * was["even"]}, at / "l.matched.pt")
    for k in ("count", "law"):
        torch.save(torch.load(at / f"m.{k}.pt", weights_only=False), at / f"l.{k}.pt")
    dm.count(args(tmp_path, name="l", board="w", own=["own"]))
    assert "l beside m, which has made these days: complete storms +" in capsys.readouterr().out
    more = torch.load(at / "l.own.pt", weights_only=False)
    (tmp_path / "own/world.arg").write_text('w={"operator": {"matched": "some/where/l.matched.pt"}}')
    dm.count(args(tmp_path, board="w", own=["own"]))
    less = torch.load(at / "m.own.pt", weights_only=False)
    assert mine["maker"] == more["maker"] == "m" and less["maker"] == "l" and not mine["apart"].any() and torch.equal(more["apart"], -less["apart"]) and more["apart"].sum() > 0
    assert all(torch.equal(k["more"], mine["more"]) for k in (more, less))  # what is in the days themselves is the same whoever asks
    O, law = dm.Lessons(a, torch.load(tmp_path / "reference.pt", weights_only=False), ["own"], "core", z, "use"), dm.Law(z["creation"], L, torch.Generator(), 64)
    assert O.more.shape == (160, P, 3) and (O.more == 1.5).all()
    ends, flow, two = dm.DayEnds(a, O, was, np.full(P, 0.5), np.full((P, 8), 50.0)), Matched(*L.signs, was["width"], was["blocks"]), []
    for more in (np.ones_like(O.more), O.more):
        O.more = more
        law.gen.manual_seed(3)
        law.fill()
        two.append(ends.drawn(O, flow, law, i, M=1)[0].flatten(2) - (O.arrival(i) + O.panel(i)[0]) * unit[:, None] / 0.5)
    back = lambda v: (v @ O.to_modes)[..., DEG > 0]  # noqa: E731
    assert float((back(two[1]) - 1.5 * back(two[0])).abs().max()) < 0.2 * float(back(two[1]).abs().max())
    # what they lack is one more side of the change: both sides move by what is asked of them, of the forecast's days the part that the day before does not leave to them
    mine = dm.ByTheBoard(a, O, was, board.topology)

    def gone(name):
        ck = torch.load(at / f"{name}.matched.pt", weights_only=False)
        flow.net.load_state_dict(ck["state"])
        return [board.topology.groups @ dm.judged(d, flow, dm.Law(z["creation"], L, torch.Generator().manual_seed(0), 64), np.arange(0, len(d), 2), b)[-1] for d, b in ((L, board), (O, mine))]
    had = gone("m")
    x = 0.08 * torch.load(at / "m.own.pt", weights_only=False)["more"].sign() * board.topology.daily
    torch.save({"more": 0.5 * x, "apart": 0.125 * x}, at / "m.own.pt")  # half of what lacks is there because another flow has made the days
    torch.save({"more": 0.0 * x}, at / "m.count.pt")
    dm.meet(args(tmp_path, name="o", begin="m", reader="r", counted=8, own=["own"]))
    first, later = ((u - v).flatten() for u, v in zip(had, gone("o")))
    asked = (board.topology.groups @ (0.25 * x / board.topology.daily)).flatten()  # of the other half three quarters are what the day before has left
    print("asked", float(asked.norm()), "of the forecast's days", float(later @ asked / asked.square().sum()), "of the first days", float(first.norm() / asked.norm()))
    assert 0.5 < float(later @ asked / asked.square().sum()) < 1.7 and float(first @ asked / asked.square().sum()) < 0.5
    # interrupted after its second step and started again it comes to the same flow, also when it makes most of its lessons anew at every step
    told, real, again = [], os.replace, args(tmp_path, name="i", begin="m", reader="r", counted=8, own=["own"])

    def stops(x, y):
        real(x, y)
        told.append("along" in str(y))
        if sum(told) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(os, "replace", stops)
    with pytest.raises(KeyboardInterrupt):
        dm.meet(again)
    monkeypatch.setattr(os, "replace", real)
    assert not (at / "i.matched.pt").exists() and len(list(at.glob("i.*.going.pt"))) == 2
    capsys.readouterr()
    again.kept = 1
    dm.meet(again)
    assert "goes on with 2 of 2 parts of J and 2 of 8 steps" in capsys.readouterr().out and not list(at.glob("*.going.pt"))
    x, y = (torch.load(at / f"{k}.matched.pt", weights_only=False)["state"] for k in "oi")
    assert all(torch.equal(x[k], y[k]) for k in x)


def test_days_of_own_forecasts_go_on_after_an_interruption(tmp_path, monkeypatch):
    """The unit that ``own`` keeps is the same whether the machine has stopped in the middle or not."""
    import day_offset as do
    P, modes, W = 3, 5, 32
    law = types.SimpleNamespace(deg=np.array([0, 1, 1, 2, 2]), level=1 + torch.arange(2 * 2 * P * modes).view(2, 2 * P, modes) / 10)
    flow = types.SimpleNamespace(P=P, fwd=torch.eye(modes), from_modes=torch.ones(modes, W), to_grid=torch.ones(modes, W), unit=torch.ones(1, 2 * P, 1))
    monkeypatch.setitem(sys.modules, "ito_exchange", types.SimpleNamespace(states_of=lambda m: m.states))
    a = argparse.Namespace(units_dir=str(tmp_path), into="own", years=[2013, 2014], every=100, days=4, first=2, members=2, batch=2, world="w.arg")

    def forecasts(a, days, arg, stop=99):
        for n, i in enumerate(range(0, len(days), a.batch)):
            some = days[i:i + a.batch]
            g, B = torch.Generator().manual_seed(some[0].toordinal()), len(some) * a.members
            for k in range(a.days):
                if n == stop and k == 3:
                    raise KeyboardInterrupt
                flow.saw = (torch.randn(B, 7, 4, 8, generator=g), torch.randn(B, P, W, generator=g), torch.rand(B, P, W, generator=g))
                yield types.SimpleNamespace(operator=types.SimpleNamespace(matched=flow, deg=law.deg, level=law.level), arrival=torch.randn(B, P, modes, generator=g),
                                            states=torch.randn(B, 2, P, modes, generator=g).numpy()), some, k
    monkeypatch.setattr(do, "forecasts", forecasts)
    dm.own(a)
    monkeypatch.setattr(do, "forecasts", lambda *b: forecasts(*b, stop=2))
    a.into = "stopped"
    with pytest.raises(KeyboardInterrupt):
        dm.own(a)
    assert not (tmp_path / "stopped/days.npz").exists()
    monkeypatch.setattr(do, "forecasts", forecasts)
    dm.own(a)
    x, y = (np.load(tmp_path / f"{k}/days.npz") for k in ("own", "stopped"))
    assert len(x["lead"]) == 2 * 2 * len(do.starts(a)) and all(np.array_equal(x[k], y[k]) for k in ("dates", "lead", "start", "level"))
    for k in ("X", "target", "core.known", "core.size"):
        x, y = (np.load(tmp_path / f"{d}/{k}.npy") for d in ("own", "stopped"))
        assert x.std() > 0 and np.array_equal(x, y), k
    assert not (tmp_path / "stopped/part.npz").exists()


def test_a_state_on_the_grid_is_asked_about_as_in_the_core():
    """The pairs are found in its rows in their physical units, and the wind is that of its modes."""
    P, M, H, W = 5, 12, 8, 16
    G, c, size = torch.randn(M, H * W), torch.randn(3, P, M), torch.rand(1, P, 1) + 0.5
    R = types.SimpleNamespace(to_grid=G, size=size, own_rows=[1, 4], scale=torch.tensor([2.0, 3.0]).view(1, 2, 1), shape=(H, W), own=lambda v: v, own_mean=1.0, own_sd=0.5,
                              motion=types.SimpleNamespace(wind=lambda c, S, h: (c, S, h)), alone=lambda x, wind, S, h: (x, wind))
    x, (at, S, h) = dr.Asked(R)(((c @ G) / size).view(3, P, H, W), "season", 2)
    f = (c @ G).view(3, P, H, W)
    assert torch.allclose(x[:, :P] * size[..., None], f, atol=1e-5) and torch.allclose(x[:, P:] * 0.5 + 1, f[:, [1, 4]] * torch.tensor([2.0, 3.0]).view(1, 2, 1, 1), atol=1e-4)
    assert torch.allclose(at, c, atol=2e-3) and (S, h) == ("season", 2)


def test_in_the_core_it_takes_the_place_of_the_draw(rows, tmp_path):  # noqa: F811
    plain, _, P, L = rows
    t = torch.load(plain, weights_only=False)
    N, V = t["n_max"] + 1, t["xbar"].shape[-1]
    torch.save({**t, "annihilation": {"D": torch.zeros(4, N, P, 12 * P), "forecast": torch.zeros(4, 3, P, V), "start": torch.zeros(3, P, V)}}, tmp_path / "a.pt")
    pi = model(plain).pi
    S = np.zeros((N, 2 * P, 2 * P))
    S[1:, range(L, 2 * L), range(L, 2 * L)] = S[1:, range(P + L, P + 2 * L), range(P + L, P + 2 * L)] = 0.01 * 4 * np.pi * 6.371e6**2 / len(pi.deg)
    torch.save({"S": S, "lag1": np.zeros((2, N)), "inv": np.asarray(pi.inv), "deg": np.asarray(pi.deg), "when": "end"}, tmp_path / "op.pt")
    net, sg = end_network(tmp_path / "net.pt", P, L, 0.05), np.where(np.arange(P) < L, -1.0, 1.0)
    ck = torch.load(net, weights_only=False)
    ck["unit"][:L] = ck["unit"][P:P + L] = 1e-7
    torch.save(ck, net)
    signs = np.concatenate([start_signs(), sg, sg]), sg
    flow = Matched(*signs, 8)

    def file(T=1.0, of_end=0.0, weight=0.0, creation="op", even=None, gain=None):
        torch.manual_seed(5)
        torch.nn.init.normal_(flow.net.last.weight, std=weight) if weight else torch.nn.init.zeros_(flow.net.last.weight)
        eye = np.eye(P)[None] * (np.arange(N) > 0)[:, None, None]
        torch.save({"state": flow.net.state_dict(), "width": 8, "blocks": 1, "signs": signs, "unit": ck["unit"], **{k: ck[k] for k in ("keep", "xyz", "cells_to_grid", "lat", "lon", "land", "height")},
                    "law": {"creation": creation, "use": {"T": T * eye, "q": np.ones(P)}, "back": np.ones((P, N)) * (np.arange(N) > 0), "of_end": of_end * eye},
                    **({} if even is None else {"even": even * eye}), **({} if gain is None else {"gain": np.full((P, N), gain)})}, tmp_path / "m.matched.pt")
        return str(tmp_path / "m.matched.pt")

    def day(n=1, **kw):
        m = model(str(tmp_path / "a.pt"), end_panel={"file": net}, operator={"file": str(tmp_path / "op.pt"), **kw})
        m.pi.generator, y = torch.Generator().manual_seed(0), state()
        with torch.no_grad():
            for _ in range(n):
                y = m(y, FORCE)
        return m, m.created @ m.pi.fwd

    (_, was), on = day(), pi.deg > 0
    same = lambda a, b: torch.allclose(a, b, atol=2e-5 * float(was.abs().max()))  # noqa: E731
    m, got = day(matched=file())
    assert same(got[:, :P], was[:, :P] * on) and same(got[:, P:], was[:, P:])  # the flow has learnt nothing yet: the law's draw without its mean over the globe
    m, got = day(matched=file(even=1.2))
    assert same(got[:, :P], 1.2 * was[:, :P] * on)
    _, got = day(matched=file(weight=0.3, gain=0.0))  # a motion of which nothing is right
    assert same(got[:, :P], was[:, :P] * on)
    m, got = day(matched=file(T=3.0, of_end=0.5))
    assert same(got[:, :P], 3 * was[:, :P] * on)
    size = (m.end_panel.said @ m.end_panel.size_to_cells).exp()
    moved = ((((got - was)[:, :P] @ pi.inv) / size[:, :P]) @ pi.fwd * 0.5 * on) @ pi.inv * size[:, P:]
    assert same(got[:, P:], was[:, P:] + (moved * ck["unit"][P:, None] / ck["unit"][:P, None]) @ pi.fwd)
    _, got = day(matched=file(weight=0.3))
    assert torch.isfinite(got).all() and not same(got[:, :P], was[:, :P] * on)
    # it is given the draw of a first day on every day, and what it has made of it grows with the later ones
    f = 1 + torch.rand(2, 2 * P, N, generator=torch.Generator().manual_seed(2))
    f[0, :P] = 1.0
    torch.save({"first": f[0], "later": f[1]}, tmp_path / "level.pt")
    at, level = pi.deg.long(), str(tmp_path / "level.pt")
    assert same(day(matched=file(), level=level)[1][:, P:], was[:, P:] * f[0].to(was)[P:, at])
    torch.save({"first": 0 * f[0] + 1, "later": f[1]}, level)
    a, b = (day(2, matched=file(weight=0.3), **kw)[1] for kw in ({}, {"level": level}))
    assert torch.allclose(b, a * f[1].to(a)[:, at], atol=1e-3 * float(a.abs().max())) and not torch.allclose(a, b, atol=0.05 * float(a.abs().max()))
    with pytest.raises(ValueError, match="draws of other"):
        day(matched=file(creation="other"))
    with pytest.raises(ValueError):
        day(matched=file(), inside={"after": 0.5, "share": 1.0})
    with pytest.raises(ValueError, match="there is none"):
        model(str(tmp_path / "a.pt"), operator={"file": str(tmp_path / "op.pt"), "matched": file()})
