"""The board as a chain of pairs at their places (design.md §65.45): carried by the wind, onto the cells, combined with the next board."""
import math

import numpy as np
import torch

from ncore.stochastic.chain import EARTH, LEAST, Bonds, Chain, Costs, cells

LAT, LON, K = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64), 12


def spun(rate):
    """The wind of a solid rotation about the axis, rad/s: u = Ω a cos φ on all levels."""
    w = torch.zeros(1, 6, 32, 64)
    w[:, 0::2] = torch.as_tensor(rate * EARTH * np.cos(np.deg2rad(LAT))).float()[None, None, :, None]
    return w


def some(seed=0, B=2, share=0.15):
    g = torch.Generator().manual_seed(seed)
    z = torch.where(torch.rand(B, K, 32, 64, generator=g) < share, LEAST + 1.5 * torch.rand(B, K, 32, 64, generator=g), torch.zeros(1))
    place = (torch.rand(B, 2 * K, 32, 64, generator=g) - 0.5) * (z > LEAST).repeat_interleave(2, 1)
    return torch.cat([z, place], 1)


def test_a_solid_rotation_takes_every_pair_round_by_the_same_angle():
    board, chain = some(), Chain(LAT, LON, (1.0, 1.0, 1.0))
    angle = 2.3 * math.radians(5.625)  # 2.3 cells in six hours
    b, k, z, y, x, _ = chain.carried(board, spun(angle / 21600).expand(2, -1, -1, -1))
    b0, k0, z0, y0, x0, _ = chain.carried(board, torch.zeros(2, 6, 32, 64))
    assert len(b) == int((board[:, :K] > LEAST).sum()) and torch.equal(z, z0)  # as many as before, as deep as before: no class changes
    inner = np.abs(LAT[0] + 5.625 * y0.numpy()) < 80
    turn = ((x - x0 + 32) % 64 - 32).numpy()[inner]
    assert np.abs(turn - 2.3).max() < 0.02 and np.abs((y - y0).numpy()).max() < 1e-6


def test_the_cells_expect_every_pair_once_and_where_it_is():
    board, chain = some(1), Chain(LAT, LON, (0.5, 0.8, 0.9), spread=90.0)
    pairs = chain.carried(board, 12 * torch.randn(2, 6, 32, 64, generator=torch.Generator().manual_seed(2)))
    E = chain.onto(pairs, 2, K)
    total = torch.zeros(2 * K).index_add_(0, pairs[0] * K + pairs[1], pairs[2]).view(2, K)
    assert torch.allclose(E.sum((2, 3)), total, rtol=1e-4)
    still = chain.onto(chain.carried(torch.cat([board[:, :K], torch.zeros(2, 2 * K, 32, 64)], 1), torch.zeros(2, 6, 32, 64)), 2, K)
    sure = Chain(LAT, LON, (0.5, 0.8, 0.9), spread=1.0).onto(chain.carried(torch.cat([board[:, :K], torch.zeros(2, 2 * K, 32, 64)], 1), torch.zeros(2, 6, 32, 64)), 2, K)
    z = board[:, :K] * (board[:, :K] > LEAST)
    assert torch.allclose(sure, z, atol=1e-5)  # in the middle of its cell and nowhere else
    row = 16  # 90 km around the middle of a cell of 625 km: nearly all of it stays
    assert (still[:, :, row] >= 0.98 * z[:, :, row]).all()


def costs(goes=0.9):
    c = Costs.first(K)
    c.goes[:] = goes
    return c


def test_a_board_that_the_wind_has_moved_is_the_same_pairs():
    board, chain = some(3, B=1, share=0.03), Chain(LAT, LON, (1.0, 1.0, 1.0), costs=costs().state())
    pairs = chain.carried(board, spun(1.0 * math.radians(5.625) / 21600))  # one cell to the east
    new = board.roll(1, -1)
    e, gain, mate = chain.match(pairs, new[:, :K], new[:, K:])
    b, k, z, y, x, _ = pairs
    assert (mate >= 0).mean() > 0.97
    there = new[:, :K].reshape(-1)[mate[mate >= 0]]
    assert torch.allclose(there, z[torch.as_tensor(mate >= 0)], atol=1e-6)
    born = int((new[:, :K] > LEAST).sum()) - int((mate >= 0).sum())
    died = int((mate < 0).sum())
    assert born - died == int((new[:, :K] > LEAST).sum()) - int((board[:, :K] > LEAST).sum())  # ε ∘ ∂ = 0


def test_pairs_that_go_on_keep_their_place_and_new_ones_get_one():
    board, chain = some(4, B=1, share=0.03), Chain(LAT, LON, (1.0, 1.0, 1.0), costs=costs().state())
    pairs = chain.carried(board, torch.zeros(1, 6, 32, 64))
    out = chain.combined(pairs, board[:, :K], torch.Generator().manual_seed(1))
    assert torch.equal(out[:, :K], board[:, :K]) and out[:, K:].abs().max() <= 0.5
    on = (board[:, :K] > LEAST).repeat_interleave(2, 1)
    off = (out[:, K:] - board[:, K:])[on]
    assert off.abs().median() * 625 < 90 and not out[:, K:][~on].any()  # what the wind leaves unsaid, not anywhere in the cell
    alone = chain.combined(tuple(v[:0] for v in pairs), board[:, :K], torch.Generator().manual_seed(1))[:, K:][on]
    assert abs(float(alone.std()) - 1 / math.sqrt(12)) < 0.02


def test_a_pair_of_which_only_the_cell_is_known_goes_along_as_a_chain_over_it():
    z, wind, more = some(5, B=1, share=0.03)[:, :K], spun(0.4 * math.radians(5.625) / 21600), {"costs": costs().state()}
    chain, drawn, n = Chain(LAT, LON, (1.0, 1.0, 1.0), open=True, **more), Chain(LAT, LON, (1.0, 1.0, 1.0), **more), 300
    known = chain.combined(None, z)
    assert known.shape[1] == 5 * K and torch.allclose(known[:, 3 * K:].max(), torch.tensor(1 / 12), atol=0.02)
    E = chain.onto(chain.carried(known, wind, K), 1, K)[0]
    many = drawn.combined(None, z.expand(n, -1, -1, -1), torch.Generator().manual_seed(1))
    D = drawn.onto(drawn.carried(many, wind.expand(n, -1, -1, -1)), n, K).mean(0)
    assert (E - D).square().sum() < 0.02 * D.square().sum()  # φ_# of the mean is the mean of φ_#
    # a place that is known stays known as far as it is sure that the pair is the same one
    board, vague = some(5, B=1, share=0.03), {}
    for b in (-50.0, 0.0, 50.0):
        c = costs()
        c.sure[:] = (0.0, b)
        chain = Chain(LAT, LON, (1.0, 1.0, 1.0), costs=c.state(), open=True)
        pairs = chain.carried(board, torch.zeros(1, 6, 32, 64))
        (cell, p), (at, goes, _, _), born = chain.laws(pairs, z), chain.going(pairs, z), chain.laws(None, z)[1]
        n = torch.searchsorted(cell, at)
        assert torch.allclose(p.exp().sum(1), torch.ones(len(p))) and torch.allclose(p[n].exp(), goes.exp() if b > 0 else 0.5 * (goes.exp() + born[n].exp()) if b == 0 else born[n].exp(), atol=1e-5)
        out = chain.combined(pairs, z)
        vague[b] = float(out[:, 3 * K:][(z > LEAST).repeat_interleave(2, 1)].mean())
    assert vague[50.0] < 0.5 * vague[0.0] < 0.5 * vague[-50.0]


def test_the_points_of_a_cell_are_those_of_the_refined_field():
    chain, lat, lon = Chain(LAT, LON, (1, 1, 1)), np.linspace(-90, 90, 121), 1.5 * np.arange(240)
    own, east, north, _ = cells(lat, lon, LAT, LON)
    r, q = np.meshgrid(np.arange(121), np.arange(240), indexing="ij")
    place = 0.5 * torch.as_tensor(np.stack([north, east], 1)).float()
    cell = torch.as_tensor(own)
    n = chain.points(cell, place)
    assert torch.allclose(chain._places(cell, n), place, atol=1e-6)
    P, Q = (v.shape[1] for v in chain.at)
    assert (chain.first[0][cell // 64] + n // Q == torch.as_tensor(r.ravel())).all() and ((chain.first[1][cell % 64] + n % Q) % 240 == torch.as_tensor(q.ravel())).all()
    assert int(torch.isfinite(chain.at[0][:, :, None, None] + chain.at[1]).sum()) == 121 * 240  # each in one cell


def table(seed=0, scale=1.5):
    return scale * torch.randn(Bonds.SHAPE(K), generator=torch.Generator().manual_seed(seed))


def gained(phi, up, east):
    """φ, read off the table of a law by another way: 0 beyond its edge."""
    row = np.zeros(17) if abs(up) >= 5 else np.r_[0.0, phi[up + 5, 1:-1], 0.0]
    return np.interp(east / 100.0, np.arange(-8, 9), row)


def test_the_places_come_from_the_law_of_all_pairs_together():
    # a deep warm one at 250 hPa and a flat cold one at 500 hPa in the next cell to the east; two deep warm ones near the pole with a cell between them
    for row, one, two, step, deep in ((25, 6, 9, 1, 1), (27, 6, 6, 2, 2)):
        phi, chain = table().numpy()[1, deep, one, two], Chain(LAT, LON, (1, 1, 1), bonds=table(), sweeps=12)
        phi = 0.5 * (phi + phi[::-1, ::-1]) if one == two else phi
        B, i = 300, torch.arange(0, 64, 8)  # eight such couples on every board
        z = torch.zeros(B, K, 32, 64)
        z[:, two, row, i + step], z[:, one, row, i] = (1.0 if deep == 2 else 0.5), 1.0
        out = chain.combined(None, z, torch.Generator().manual_seed(3))
        at = [out[:, K + 2 * k: K + 2 * k + 2, row, i + n].permute(0, 2, 1).reshape(-1, 2) for k, n in ((one, 0), (two, step))]
        a, c = (chain.points(torch.full((B * 8,), row * 64 + n), v).numpy() for n, v in zip((0, step), at))
        lat, lon = 1.5 * np.arange(121) - 90, 1.5 * np.arange(-2, 12)
        rows = np.where(np.abs(lat - LAT[row]) < 2.8125)[0]
        here, there = np.where(np.abs(lon) < 2.8125)[0], np.where(np.abs(lon - 5.625 * step) < 2.8125)[0]
        km = math.pi / 180 * EARTH / 1e3 * math.cos(math.radians(LAT[row]))
        want = np.array([[gained(phi, r2 - r1, (lon[q2] - lon[q1]) * km) for r2 in rows for q2 in there] for r1 in rows for q1 in here])
        p = np.exp(want)
        p /= p.sum()
        Q = chain.at[1].shape[1]
        n = np.zeros(p.shape)
        np.add.at(n, (a // Q * len(here) + a % Q, c // Q * len(there) + c % Q), 1)
        chi2 = ((n - B * 8 * p) ** 2 / (B * 8 * p)).sum() / (p.size - 1)
        assert 0.6 < chi2 < 1.4, (one, two, chi2)  # each couple of places comes as often as it should
        even = ((n - n.sum() / p.size) ** 2 / (n.sum() / p.size)).sum() / (p.size - 1)
        assert even > 2, (one, two, even)  # and that is not evenly


def test_the_mirrored_world_has_the_mirrored_bonds():
    chain, z = Chain(LAT, LON, (1, 1, 1), bonds=table(1)), torch.zeros(1, K, 32, 64)
    z[0, 0, 24, 10], z[0, 6, 25, 11], z[0, 0, 24, 11] = 1.0, 1.0, 0.4  # a cyclone in the north, warm air to the north-east, another cyclone beside it
    z[0, 1, 7, 10], z[0, 6, 6, 11], z[0, 1, 7, 11] = 1.0, 1.0, 0.4  # the same in the south, where a cyclone is a low
    cell = torch.nonzero(z.reshape(-1) > LEAST)[:, 0]
    Q = chain.at[1].shape[1]
    j, i = cell // 64 % 32, cell % 64
    # (row, column) of the refined field, the southern ones mirrored at the equator
    row = torch.where(j == 24, 92, torch.where(j == 25, 97, torch.where(j == 7, 28, 23)))
    column = torch.where(i == 10, 37, 42)
    point = (row - chain.first[0][j]) * Q + column - chain.first[1][i]
    a, c, law, up, km = chain.couples(cell, z)
    rows, east = chain.offsets(cell, point, a, c, up, km)
    g = Bonds.gain(chain.bonds.table, law, rows, east)
    own = g[torch.arange(len(a)), point[a] // Q, point[a] % Q]
    south = j[a] < 16
    assert len(a) == 12 and torch.allclose(own[~south].sort().values, own[south].sort().values, atol=1e-4) and own.abs().max() > 0.1
    both = {(int(m), int(n)): float(v) for m, n, v in zip(a, c, own)}
    assert all(abs(v - both[n, m]) < 1e-4 for (m, n), v in both.items())  # what one gains by the other, the other gains by it


def test_the_costs_are_those_of_the_mirrored_kind_in_the_south():
    k, lat = np.array([0, 1, 6, 0]), np.array([-40.0, -40.0, -40.0, 40.0])
    g = Costs.group(k, lat, K)
    assert g[1] == g[3] and g[0] == Costs.group(np.array([1]), np.array([40.0]), K)[0] and g[2] == 6 * 4 + 2


def test_a_poor_grid_is_refused():
    try:
        Chain(LAT[::-1], LON, (1, 1, 1))
    except ValueError:
        return
    raise AssertionError
