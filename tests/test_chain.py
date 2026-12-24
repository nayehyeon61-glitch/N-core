"""The board as a chain of pairs at their places (design.md §65.45): carried by the wind, onto the cells, combined with the next board."""
import math

import numpy as np
import torch

from ncore.stochastic.chain import EARTH, LEAST, Chain, Costs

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
    b, k, z, y, x = chain.carried(board, spun(angle / 21600).expand(2, -1, -1, -1))
    b0, k0, z0, y0, x0 = chain.carried(board, torch.zeros(2, 6, 32, 64))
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
    b, k, z, y, x = pairs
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
