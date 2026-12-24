"""The board that every member's evening state has: fitted on true states and boards, inferred in the core (design.md §65.37)."""
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ncore.stochastic.chain import LEAST, Bonds, Costs
from ncore.stochastic.day_operator import DayOperator
from ncore.stochastic.fine import harmonics
from ncore.stochastic.panel import season, within
from ncore.stochastic.refined import MOVES, Arranged, RefinedBoard, graded

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "topo"))
import day_board as script  # noqa: E402

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
H, W, P, K, HOURS = 16, 32, 40, 12, 4


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A collection of made-up states whose boards follow from them: where the vorticity or temperature of a row is high there are deep
    highs and flat lows. The mesh is the grid itself."""
    rng = np.random.default_rng(0)
    lat, lon = -90 + 180 * (np.arange(H) + 0.5) / H, np.arange(W) * 360 / W
    to_modes, to_grid, deg = (np.asarray(v).T if np.ndim(v) == 2 else v for v in harmonics(lat, lon, 10))
    dates = [dt.date(2016, 1, 1) + dt.timedelta(days=3 * i) for i in range(120)] + [dt.date(2017, 1, 1) + dt.timedelta(days=i) for i in range(30)]
    T, rms = len(dates), np.where(np.arange(P) < 13, 2e-5, np.where(np.arange(P) < 26, 3.0, 1e-2))
    truth = rng.normal(size=(T, HOURS, P, len(deg))).astype(np.float32) * (deg > 0) * rms[:, None].astype(np.float32)
    own = [LEVELS.index(p) + 13 * v for v in (0, 1) for p in (250, 500, 850)]
    u = (truth[:, :, own] @ to_grid).reshape(T, HOURS, 6, H, W) / (rms[own] * ((deg > 0).sum() / 4 / np.pi) ** 0.5)[None, None, :, None, None]
    boards = 3 + 0.8 * np.stack([u, -u], 3).reshape(T, HOURS, K, H, W) + 0.6 * rng.normal(size=(T, HOURS, K, H, W))
    basis = {"dates": np.array([d.isoformat() for d in dates]), "inv": to_grid, "fwd": to_modes, "deg": deg, "levels": np.array(LEVELS), "rows": {"zeta": [0, 13], "temp": [13, 26], "lnps": [26, 27]}}
    monkeypatch.setattr(script.df, "load", lambda out, names=(): basis)
    monkeypatch.setattr(script.df, "rows_of", lambda out, name, hour, vapour: (truth[:, hour].copy(), {**basis["rows"], "q": [27, 40]}))
    monkeypatch.setattr(script.dn, "sphere", lambda V: (V, None))
    monkeypatch.setattr(script.dn, "cells_to_grid", lambda V, faces, lat, lon: np.eye(V))
    monkeypatch.setattr(script.dn, "board_channels", lambda a, days, back, kept: np.stack([boards[dates.index(d), -back // 6 - 1] if back < 0 else 3 + rng.normal(size=(K, H, W)) for d in days]).astype(np.float32))
    np.savez(tmp_path / "static.npz", lat=lat, lon=lon, land_sea_mask=np.zeros((H, W)), geopotential_at_surface=np.zeros((H, W)))
    (tmp_path / "fine").mkdir()
    np.savez(tmp_path / "fine" / "static.npz", lat=np.linspace(-90, 90, 25), lon=np.arange(48) * 7.5)
    np.savez(tmp_path / "reference.npz", sd=np.ones((6, 25), np.float32))
    for y in (2016, 2017):
        np.save(tmp_path / f"{y}.npy", np.zeros(1))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    a = SimpleNamespace(mode="fit", collection=str(tmp_path), starts=str(tmp_path), fine=str(tmp_path / "fine"), board=str(tmp_path), out_dir=str(tmp_path), name="z", many=1, train=[2016], year=2017,
                        hours=[1, 3], step=24, width=8, blocks=1, drop=0.0, epochs=12, flow_epochs=8, batch=16, lr=6e-3, decay=0.02, precision=0.5, forget=0.1, steps=4, reach=4000.0, members=4, days=30, seed=0, times=0, rounds=3,
                        exact=False, open=0.0, spread=90.0, costs=None, bonds=None, begin=None)
    return a, truth, boards, basis, dates


def test_the_board_follows_from_the_state(world, capsys):
    a, truth, boards, basis, dates = world
    threads = torch.get_num_threads()
    script.fit(a)
    said, res = capsys.readouterr().out, json.load(open(Path(a.out_dir) / "z.json"))
    assert np.mean(res["2017"]["known"]) > 0.4, said  # 0.64 is all there is to know
    assert abs(np.mean(res["2017"]["sizes"]) - 1) < 0.15 and abs(np.mean(res["fitted"]["sizes"]) - 1) < 0.1, said
    assert np.mean(res["draws"]["crps over the season's"]) < 0.8 and np.mean(res["draws"]["placed"]) > 0.6, said
    held = np.array(res["draws"]["held, born, gone (nature, drawn)"])
    assert np.allclose(held[1, 1], held[0, 1], atol=0.12), said  # as many of the deep pairs are new after a day as in nature
    script.test(a)
    # the core tells the networks of a state what the fit told them
    R, (D, _) = RefinedBoard(str(Path(a.out_dir) / "z.pt")), script.pairs_of(a, [3])
    late = np.where(D["year"] == 2017)[0][:3]
    x = torch.tensor(truth[late, 3] - np.tensordot(season(D["doy"][late]), _cycle(truth[:, 3], D), 1)).float()
    seen = []
    told = R.told
    R.told = lambda c, *rest: seen.append(c) or told(c, *rest)
    S = season(D["doy"][late])
    z = R(x, torch.full((3, K, H, W), 3.0), S, torch.Generator().manual_seed(0))
    assert z.shape == (3, K, H, W) and (z >= 0).all()
    fitted = torch.tensor(D["x"][late].astype(np.float32))
    assert (seen[0][:, :P] - within(fitted[:, :P], R.limit)).abs().max() < 0.01  # half precision, and never farther out than the fitted years went
    assert (seen[0][:, P:] - fitted[:, P:]).abs().mean() < 5e-3
    # and in the operator the board is that of the state that is settled, member by member
    N = basis["deg"].max()
    sd = np.concatenate([np.where(np.arange(P) < 13, 2e-5, 1.0)] * 2)
    torch.save({"S": np.stack([np.diag(sd**2)] * (N + 1)), "inv": basis["inv"], "deg": basis["deg"], "when": "end"}, Path(a.out_dir) / "g.pt")
    pi = SimpleNamespace(members=2, generator=torch.Generator().manual_seed(0), P=27, inv=torch.zeros(1), annihilation=SimpleNamespace(P=P))
    op = DayOperator(pi, str(Path(a.out_dir) / "g.pt"), LEVELS, refined=str(Path(a.out_dir) / "z.pt"))
    op.begin(torch.full((3, K, H, W), 3.0), None)
    op.reset()
    op.record = []
    state = pi.generator.get_state().clone()
    rows = torch.tensor(x.numpy() @ basis["inv"]).repeat_interleave(2, 0)
    op.settle([rows], torch.tensor(D["doy"][late]).repeat_interleave(2))
    assert torch.equal(pi.generator.get_state(), state)  # the draws of the creation are those of the world without a board
    assert op.z.shape == (6, K, H, W) and len(op.record) == 1 and torch.equal(op.z_before, torch.full((6, K, H, W), 3.0))
    mean, true = op.z.view(3, 2, K, H, W).mean(1).numpy(), boards[[dates.index(dt.date(2017, 1, 1) + dt.timedelta(days=int(i))) for i in range(3)], 3]
    assert np.corrcoef(mean.ravel(), true.ravel())[0, 1] > 0.6
    first = op.z.clone()
    op.settle([-rows], torch.tensor(D["doy"][late]).repeat_interleave(2))
    assert torch.equal(op.z_before, first) and np.corrcoef(op.z.numpy().ravel(), first.numpy().ravel())[0, 1] < 0  # highs where the lows were
    torch.set_num_threads(threads)


def _cycle(o, D):
    """The yearly cycle that the fit takes off the rows of one hour, over the days of its training years."""
    doy, on = np.concatenate([D["doy"][D["year"] == y] for y in (2016, 2017)]), np.r_[np.ones(120, bool), np.zeros(30, bool)]
    S = season(doy).astype(float)
    return np.linalg.lstsq(S[on], o[on].reshape(on.sum(), -1).astype(float), rcond=None)[0].reshape(3, *o.shape[1:])


def test_in_steps_of_six_hours_the_wind_carries_the_board(world, monkeypatch, capsys):
    """A planet that turns as a whole, by one cell in six hours at the speed of every level's pairs: what a board shows is what the cell to the west
    showed, four fifths of it, and something new. The fit finds that, the chain keeps the pairs as long as nature does, and the core tells the
    networks what the fit told them."""
    a, truth, _, basis, dates = world
    rng, T, threads = np.random.default_rng(1), len(dates), torch.get_num_threads()
    lat = -90 + 180 * (np.arange(H) + 0.5) / H
    turn = 2 * (2 * np.pi / W / 21600) * np.sin(np.deg2rad(lat))[:, None] * np.ones(W)
    xbar = np.zeros((3, 27, H * W))
    for p, share in zip((250, 500, 850), MOVES):
        xbar[0, LEVELS.index(p)] = turn.ravel() / share
    truth[:, :, :13] *= 0.01  # hardly any wind but this
    boards = np.zeros((T, HOURS + 1, K, H, W))
    for i in range(T):
        boards[i, 0] = boards[i - 1, 4] if i and dates[i] - dates[i - 1] == dt.timedelta(days=1) else rng.normal(size=(K, H, W))
        for h in range(HOURS):
            boards[i, h + 1] = 0.8 * np.roll(boards[i, h], 1, -1) + 0.6 * rng.normal(size=(K, H, W))
    monkeypatch.setattr(script.dn, "board_channels", lambda a, days, back, kept: np.stack([3 + boards[dates.index(d), -back // 6] for d in days]).astype(np.float32))
    monkeypatch.setattr("day_noise.tables_of", lambda w: ({"xbar": torch.tensor(xbar)}, {}))
    basis["world"] = "none"
    a.step, a.hours, a.name, a.days, a.times, a.rounds, a.ruled, a.many = 6, [0, 1, 2, 3], "six", 29, 96, 1, 160, 1
    script.fit(a)
    said, res = capsys.readouterr().out, json.load(open(Path(a.out_dir) / "six.json"))
    assert 0.3 < np.mean(res["2017"]["known"]) < 0.66, said  # 0.64 is all there is to know, and a small network finds half of it in some seconds
    assert np.shape(res["chain"]["born"]) == (2, 5, K) and np.isclose(np.mean(res["chain"]["born"][0]), 0.8, atol=0.02), said  # what moves on is new to every cell
    after = np.array(res["chain"]["after a true board"]).mean(-1)
    assert after[0] > 0.5 and (np.diff(after[:4]) < 0).all(), said
    R, (D, _) = RefinedBoard(str(Path(a.out_dir) / "six.pt")), script.pairs_of(a, [0, 1, 2, 3])
    here, moved = (np.corrcoef(D["was"][:, k: k + K, 1:-1].astype(np.float64).ravel(), D["z"][:, :, 1:-1].astype(np.float64).ravel())[0, 1] for k in (0, K))
    assert abs(here) < 0.02 and abs(moved - 0.8) < 0.02
    assert R.step == 6 and np.allclose(R.motion.wind_unit[0, ::2, 0, 0], R.motion.wind_unit[0, 1::2, 0, 0])
    assert R.kept.nature.shape == (R.kept.classes, len(R.kept.at)) and len(R.kept.turns) == 16 and "the rule of exclusion and conservation from 160 times" in said
    a.on, a.rounds, a.ruled, a.many, a.to = True, 0, 60, 4, "beside"  # the same networks and seeds, and boards drawn four beside each other
    script.seeds(a)
    said, other = capsys.readouterr().out, RefinedBoard(str(Path(a.out_dir) / "beside.pt"))
    assert isinstance(other.kept, Arranged) and other.kept.many == 4 and len(other.kept.laws) == 24 and "the choice among 4 boards from 60 times: 24 turns" in said
    assert all(torch.equal(v, other.nets.state_dict()[k]) for k, v in R.nets.state_dict().items()) and torch.equal(other.seeds, R.seeds)
    knows = np.array(json.load(open(Path(a.out_dir) / "beside.json"))["chain"]["after a true board"]).mean(-1)
    assert abs(knows[0] - after[0]) < 0.05 and knows[3] > after[3] - 0.05, (knows, after)
    for h in (0, 3):
        at = np.where((D["year"] == 2017) & (D["hour"] == h))[0][:3]
        o, cycle = truth[:, h], _cycle(truth[:, h], {k: D[k][D["hour"] == h] for k in ("doy", "year")})
        x, S, seen, told = torch.tensor(o[-30:][:3] - np.tensordot(season(D["doy"][at]), cycle, 1)).float(), season(D["doy"][at]), [], R.told
        monkeypatch.setattr(R, "told", lambda c, before, S, g, centred, was, hour: seen.append(was) or told(c, before, S, g, centred, was, hour))  # noqa: B023
        z = R(x, torch.tensor(3 + boards[-30:][:3, h]).float(), S, torch.Generator().manual_seed(0), hour=h)
        R.told = told
        assert z.shape == (3, K, H, W) and (seen[0] - torch.tensor(D["was"][at].astype(np.float32))).abs().max() < 0.02
        east = np.corrcoef(seen[0][:, K:2 * K, 2:-2].ravel(), seen[0][:, :K, 2:-2].roll(1, -1).ravel())[0, 1]
        assert east > 0.95  # carried by one cell
    torch.set_num_threads(threads)


def test_a_board_that_is_a_chain_of_pairs_at_their_places(world, monkeypatch, tmp_path, capsys):
    """A planet that turns by two fifths of a cell in six hours, and pairs that live for 60 hours. Cell by cell the wind smears the board; pairs that know
    where they are arrive in the right cell, and in the core as in the fit."""
    a, truth, _, basis, dates = world
    rng, T, threads, n = np.random.default_rng(2), len(dates), torch.get_num_threads(), (K, H, W)
    lat, xbar = -90 + 180 * (np.arange(H) + 0.5) / H, np.zeros((3, 27, H * W))
    for p, share in zip((250, 500, 850), MOVES):
        xbar[0, LEVELS.index(p)] = (0.4 * 2 * (2 * np.pi / W / 21600) * np.sin(np.deg2rad(lat))[:, None] * np.ones(W)).ravel() / share
    truth[:, :, :13] *= 1e-3  # hardly any wind but this

    def fresh(share):
        """[3, K, H, W]: depth, place to the north and to the east."""
        return np.stack([rng.uniform(LEAST + 0.1, 1.5, n), *rng.uniform(-0.5, 0.5, (2, *n))]) * (rng.random(n) < share)

    def later(b):
        b = b * (rng.random(n) < 0.9)
        b[2] += 0.4 * (b[0] > 0)
        over = b[2] > 0.5
        came = np.roll((b - np.array([0, 0, 1.0])[:, None, None, None]) * over, 1, -1)
        out = fresh(0.03)
        for v in (b * ~over, came):  # the deeper one is what a cell shows
            out = np.where(v[0] > out[0], v, out)
        return out

    chains = np.zeros((T, HOURS + 1, 3, *n))
    for i in range(T):
        chains[i, 0] = chains[i - 1, 4] if i and dates[i] - dates[i - 1] == dt.timedelta(days=1) else fresh(0.2)
        for h in range(HOURS):
            chains[i, h + 1] = later(chains[i, h])

    def at(d, back):
        return chains[dates.index(d), -back // 6] if d in dates else chains[dates.index(d - dt.timedelta(days=1)), 4]

    flat = lambda v: v[1:].swapaxes(0, 1).reshape(2 * K, H, W)  # noqa: E731
    monkeypatch.setattr(script.dn, "board_channels", lambda a, days, back, kept: np.stack([at(d, back)[0] for d in days]).astype(np.float32))
    monkeypatch.setattr(script.dn, "place_channels", lambda a, days, back: np.stack([flat(at(d, back)) for d in days]).astype(np.float16))
    monkeypatch.setattr("day_noise.tables_of", lambda w: ({"xbar": torch.tensor(xbar)}, {}))
    basis["world"] = "none"
    np.savez(tmp_path / "costs.npz", **Costs.first(K).state())
    a.step, a.hours, a.days, a.epochs, a.flow_epochs, a.costs = 6, [0, 1, 2, 3], 6, 1, 1, str(tmp_path / "costs.npz")
    alike = lambda D: np.corrcoef(*(v[:, :, 2:-2].astype(np.float64).ravel() for v in (D["was"][:, K:2 * K], D["z"])))[0, 1]  # noqa: E731
    cells = alike(script.pairs_of(a, a.hours)[0])
    a.exact, a.name = True, "chain"
    script.fit(a)
    R, (D, keep) = RefinedBoard(str(Path(a.out_dir) / "chain.pt")), script.pairs_of(a, a.hours)
    assert alike(D) > 0.8 and alike(D) > cells + 0.1
    assert R.placed and "after a true board" in capsys.readouterr().out
    for h in (0, 3):
        ix = np.where((D["year"] == 2017) & (D["hour"] == h))[0][:3]
        o, cycle = truth[:, h], _cycle(truth[:, h], {k: D[k][D["hour"] == h] for k in ("doy", "year")})
        x, S, seen, told = torch.tensor(o[-30:][:3] - np.tensordot(season(D["doy"][ix]), cycle, 1)).float(), season(D["doy"][ix]), [], R.told
        monkeypatch.setattr(R, "told", lambda c, before, S, g, centred, was, hour: seen.append(was) or told(c, before, S, g, centred, was, hour))  # noqa: B023
        before = torch.tensor(np.stack([np.concatenate([v[0], flat(v)]) for v in chains[-30:][:3, h]])).float()
        z = R(x, before, S, torch.Generator().manual_seed(0), hour=h)
        monkeypatch.setattr(R, "told", told)
        assert (seen[0] - torch.tensor(D["was"][ix].astype(np.float32))).abs().max() < 0.02
        assert z.shape == (3, 3 * K, H, W) and z[:, K:].abs().max() <= 0.5 and not z[:, K:][(z[:, :K] <= LEAST).repeat_interleave(2, 1)].any()
    # the core can keep what a refined field is drawn from: the states, the boards, the places of their pairs
    N, sd = basis["deg"].max(), np.concatenate([np.where(np.arange(P) < 13, 2e-5, 1.0)] * 2)
    torch.save({"S": np.stack([np.diag(sd**2)] * (N + 1)), "inv": basis["inv"], "deg": basis["deg"], "when": "end"}, tmp_path / "g.pt")
    pi = SimpleNamespace(members=1, generator=torch.Generator().manual_seed(0), P=27, inv=torch.zeros(1), annihilation=SimpleNamespace(P=P))
    op = DayOperator(pi, str(tmp_path / "g.pt"), LEVELS, refined=str(Path(a.out_dir) / "chain.pt"))
    op.begin(before, None)
    op.reset()
    op.record, op.record_hours, op.record_maps, op.record_places = [], [], [], []
    op.settle([torch.tensor(x.numpy() @ basis["inv"])] * 4, torch.tensor(D["doy"][ix]))
    maps, places = torch.from_numpy(op.record_maps[0]).float(), torch.from_numpy(op.record_places[0]).float() / 254
    assert maps.shape == (3, 4, 7, H, W) and torch.allclose(within(maps[:, 1], R.limit[list(R.TOLD)]), R.maps(x)[:, list(R.TOLD)], atol=0.01)
    assert places.shape == (3, 4, 2 * K, H, W) and torch.allclose(places[:, 3], op.z[:, K: 3 * K], atol=0.003)
    assert np.allclose(op.record_hours[0][:, 3], op.z[:, :K].numpy(), atol=0.01)
    # where in their cells the pairs lie may be settled between them: the same pairs in the same cells
    np.savez(tmp_path / "bonds.npz", table=3 * rng.normal(size=Bonds.SHAPE(K)))
    a.bonds, a.sweeps, a.to = str(tmp_path / "bonds.npz"), 2, "bound"
    script.bonded(a)
    y = RefinedBoard(str(Path(a.out_dir) / "bound.pt"))(x, before, S, torch.Generator().manual_seed(0), hour=h)
    assert torch.equal(y[:, :K], z[:, :K]) and 0.1 < (y[:, K:] != z[:, K:])[(z[:, :K] > LEAST).repeat_interleave(2, 1)].float().mean() < 0.9
    # an open chain gives the pairs of its own boards no places; and some of the fitted times are told what such a chain expects, in the seen years only
    monkeypatch.setattr(script, "remembered", lambda a, days, h: np.where([d == days[0] for d in days], np.nan, 2.5)[:, None, None, None] * np.ones(n, np.float32))
    a.open, a.name = 1.0, "chain"
    D2, keep2 = script.pairs_of(a, a.hours)
    other = (D2["was"] != D["was"]).any((2, 3))
    assert not other[D["year"] == 2017].any() and not np.delete(other, np.s_[K: 2 * K], 1).any() and 0.9 < other[D["year"] == 2016][:, K: 2 * K].mean() < 1
    assert keep2["motion"]["chain"]["open"] and not keep["motion"]["chain"]["open"]
    R.motion.chain.open = True
    vague = R(x, before, S, torch.Generator().manual_seed(0), hour=h)
    assert vague.shape == (3, 5 * K, H, W) and torch.equal(vague[:, :K], z[:, :K]) and R(x, vague, S, torch.Generator().manual_seed(0), hour=h).shape == vague.shape
    a.open = 0.0
    # and another board's networks may go on from its own
    a.lr = 1e-12
    for u, v in zip(script.Fitter(a, D, keep).panel(np.arange(16), R.nets.state_dict()).state_dict().values(), R.nets.state_dict().values()):
        assert torch.allclose(u, v, atol=1e-6)
    torch.set_num_threads(threads)


def test_the_noise_that_the_flow_sets_out_from_binds_the_kinds_of_pairs(world, monkeypatch, capsys):
    """Two kinds of pairs that share something the state does not tell, one that lies a cell farther east of them, and two that exclude each other. A flow
    that has hardly learnt that draws them apart; seeds that are bound to each other put it right, on days that they were not fitted on, and leave each kind
    as it is."""
    a, truth, boards, basis, dates = world
    rng, threads = np.random.default_rng(3), torch.get_num_threads()
    both = rng.normal(size=boards[:, :, 0].shape)
    for k, sign, east in ((0, 1, 0), (5, 1, 0), (2, 1, 7), (9, -1, 7), (7, 1, 1)):  # in the mirrored world 0 and 5 are other kinds (highs and lows of vorticity change places)
        boards[:, :, k] += sign * 0.9 * np.roll(both, east, -1)
    a.epochs, a.flow_epochs = 6, 1
    script.fit(a)
    capsys.readouterr()
    a.to, a.times, a.rounds, a.on = "bound", 240, 4, False
    script.seeds(a)
    said = [x for x in capsys.readouterr().out.splitlines() if x.startswith("round")]
    slope, beside = ([float(x.split(what)[1].split(",")[0]) for x in said] for what in ("in one cell ", "one cell beside "))
    assert len(slope) == 5 and slope[0] < 0.7 and abs(slope[-1] - 1) < 0.1 and beside[0] < 0.8 and abs(beside[-1] - 1) < 0.15, said
    D, _ = script.pairs_of(a, [3])
    late = np.where(D["year"] == 2017)[0]
    S, c, apart = season(D["doy"][late]), torch.from_numpy(D["x"][late].astype(np.float32)), {}
    for name in ("z", "bound"):
        R = RefinedBoard(str(Path(a.out_dir) / f"{name}.pt"))
        R.told(c[:1], None, S[:1], torch.Generator().manual_seed(0))
        with torch.no_grad():
            z = torch.stack([R.told(c, None, S, torch.Generator().manual_seed(k)) for k in range(8)])
        z = (z - z.mean(0))[..., 2:-2, :]
        apart[name] = [float(np.corrcoef(z[:, :, i].ravel(), z[:, :, j].ravel())[0, 1]) for i, j in ((0, 5), (2, 9), (0, 1))]
        apart[name].append(float(z.square().mean()))
        apart[name] += [float(np.corrcoef(z[:, :, 0].ravel(), z[:, :, 7].roll(-s, -1).ravel())[0, 1]) for s in (1, -1)]
    assert apart["z"][4] < 0.6 * apart["bound"][4] and apart["bound"][4] > 0.2 and abs(apart["bound"][5]) < 0.1, apart
    assert R.seeds.shape == (W // 2 + 1, K * H, K * H) and apart["z"][0] < 0.6 * apart["bound"][0] and apart["bound"][1] < -0.2 and abs(apart["bound"][2]) < 0.2, apart
    assert 0.8 < apart["bound"][3] / apart["z"][3] < 1.5, apart
    torch.set_num_threads(threads)


def test_a_covariance_is_localized_by_the_distance():
    """The taper is 1 at no distance and 0 beyond the reach, falls in between, is the same for both cells, and leaves a covariance one (no negative variance)."""
    lat, reach = -90 + 180 * (np.arange(H) + 0.5) / H, 4000.0
    near = script.nearby(lat, W, reach)
    assert near.shape == (W, H, H) and np.allclose(near[0].diagonal(), 1) and near.min() >= 0 and near.max() <= 1
    assert near[1, H // 2, H // 2] > near[2, H // 2, H // 2] > 0 == near[W // 2, H // 2, H // 2] and near[W // 2, 0, 0] > 0.5  # across the pole it is not far
    assert np.allclose(near[3], near[-3].T) and np.allclose(near[3], near[3, ::-1, ::-1])
    assert np.linalg.eigvalsh(np.fft.rfft(near.astype(np.float64), axis=0)).min() > -1e-4


def test_boards_are_put_on_natures_scale_of_depths(world, capsys):
    """Half of nature's cells have no pair and its deepest pairs have an end; a flow draws something smooth in their stead. On nature's scale as many
    cells are empty, the mean is right, nothing is deeper than nature's deepest, and what was deeper stays so."""
    rng, lat = np.random.default_rng(0), 1 + np.arange(H)[:, None]
    nature, drawn = (f(rng.normal(size=(2, 300, K, H, W))) for f in (lambda v: np.minimum(np.maximum(v, 0), 3) * lat, lambda v: 0.4 + 1.3 * v * lat))
    q = [torch.tensor(np.quantile(v[0].transpose(1, 2, 0, 3).reshape(K, H, -1), script.LEVELS_OF_DEPTH, axis=-1).transpose(1, 2, 0)).float() for v in (drawn, nature)]
    v = torch.tensor(drawn[1]).float()
    v[0, :, :, 0], v[0, :, :, 1] = 1e9, -1e9
    z = graded(v, *q)
    assert (z[0, :, :, 0] == q[1][:, :, -1]).all() and (z[0, :, :, 1] == 0).all()
    assert torch.allclose((z == 0).float().mean((0, 1, 3)), torch.tensor(nature[1] == 0).float().mean((0, 1, 3)), atol=0.03)
    assert np.allclose(z.mean((0, 1, 3)) / lat[:, 0], nature[1].mean((0, 1, 3)) / lat[:, 0], atol=0.03)
    i = v[:, 3, 2].flatten().argsort()
    assert (z[:, 3, 2].flatten()[i].diff() >= 0).all()
    # and the fit keeps what it takes for a board of its own
    a = world[0]
    a.epochs, a.flow_epochs, a.times, a.rounds = 2, 1, 96, 1
    script.fit(a)
    R = RefinedBoard(str(Path(a.out_dir) / "z.pt"))
    assert "depths, ln(1 + d)" in capsys.readouterr().out and R.depths.shape == (2, K, H, len(script.LEVELS_OF_DEPTH)) and (R.depths.diff(dim=-1) >= 0).all()
