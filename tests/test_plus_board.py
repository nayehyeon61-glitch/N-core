"""The topology panel of the + version (design.md §65.75)."""

import numpy as np
import torch

from ncore.plus.board import ASSET, CLAT, CLON, HOURS, LAT, LON, WINDS, K, Paint, Pairs, Ride, Word, depths_of, nats, shares, shown
from ncore.plus.sphere import rows_of
from ncore.plus.store import H, W, Climate, Store, Units
from ncore.plus.world import Rides
from ncore.stochastic.chain import LEAST
from ncore.stochastic.refined import Board


def of_root(plus_root, plus_sphere):
    d, ks, _ = plus_root
    st = Store(d)
    x = Units(d).state(torch.from_numpy(st.read("state", ks[:8])))
    P = Pairs(plus_sphere, Climate(st.path("climate.pt")))
    P.measure([(torch.as_tensor(ks[:8]), x)])
    return P, torch.as_tensor(ks[:8]), x


def test_boards_are_those_of_the_coarse_core(plus_root, plus_sphere):
    P, k, x = of_root(plus_root, plus_sphere)
    b = P(k, x)
    old, place = Board(LAT, LON, CLAT, CLON, P.unit.numpy(), moments=False, season=True)(P.rows(k, x), places=True)
    assert torch.equal(b[:, :K], old[:, :, :2].flatten(1, 2).log1p()) and torch.equal(b[:, K:], place.flatten(1, 3))
    assert 0.8 < float((P.rows(k, x) / P.unit[:, :, None]).square().mean()) < 1.2


def test_shares_are_means_over_the_cells():
    north, east = shares(rows_of(H), 360 / W * np.arange(W))
    assert torch.allclose(north.sum(1), torch.ones(32)) and torch.allclose(east.sum(1), torch.ones(64))
    s = torch.sin(torch.deg2rad(torch.as_tensor(rows_of(H)))).float()
    e = torch.deg2rad(torch.linspace(-90, 90, 33).double())
    exact = ((e[1:].sin() + e[:-1].sin()) / 2).float()  # the mean of sin φ over a belt
    assert torch.allclose(north @ s, exact, atol=1e-3)
    lon = torch.deg2rad(1.5 * torch.arange(W))
    assert torch.allclose(east @ lon.cos(), torch.cos(torch.deg2rad(torch.as_tensor(CLON))).float() * np.sinc(5.625 / 360), atol=1e-3)


def test_paint_puts_every_pair_at_its_place():
    b = torch.zeros(1, 3 * K, 32, 64)
    b[0, 5, 20, 63], b[0, K + 10, 20, 63], b[0, K + 11, 20, 63] = 1.2, 0.2, 0.4  # beyond the last column of the grid
    b[0, 6, 0, 0] = 0.9 * LEAST  # too shallow to be followed
    m = Paint()(b)
    assert m[0, 5].sum() == torch.tensor(1.2) and m.sum() == m[0, 5].sum()
    lat, lon = torch.as_tensor(rows_of(H)).float(), 1.5 * torch.arange(W)
    assert abs(float((m[0, 5].sum(1) * lat).sum() / 1.2) - (CLAT[20] + 5.625 * 0.2)) < 1e-3
    east = torch.where(lon > 180, lon - 360, lon)
    assert abs(float((m[0, 5].sum(0) * east).sum() / 1.2) - (CLON[63] - 360 + 5.625 * 0.4)) < 1e-3


def test_word_begins_with_what_nature_has():
    z = np.load(ASSET)
    r = Ride()
    word = Word(6, 3, "tiny", r.classes.width)
    p = word(torch.randn(2, 6, H, W), torch.randn(2, 3))
    assert p.shape == (2, HOURS, K, 20, 32, 64)
    assert torch.allclose(p.exp().sum(3), torch.ones(2, HOURS, K, 32, 64), atol=1e-5)
    assert torch.allclose(p[1, 2, :, :, :, 5].exp(), (r.classes.width / r.classes.width.sum(-1, keepdim=True)).permute(0, 2, 1), atol=1e-5)
    cell = torch.randint(0, 20, (2, HOURS, K, 32, 64), dtype=torch.uint8)
    loss = nats(p, cell, torch.ones(32, 1))
    loss.backward()
    assert loss > 0 and word.mid[-1].weight.grad.abs().max() > 0 and z["ranks"].shape == (74,)


def test_the_ride_keeps_to_the_word(plus_root, plus_sphere):
    P, k, x = of_root(plus_root, plus_sphere)
    z = np.load(ASSET)
    b = P(k, x)
    d = depths_of(b.numpy(), z["ranks"], z["kinds"])
    r = Ride(d, z["ranks"])
    word = r.classes.width.permute(0, 2, 1)[None, None, ..., None].expand(2, HOURS, -1, -1, -1, 64).contiguous()
    north, east = shares(rows_of(H), LON)
    winds = 5 * (north @ x[:2, None, WINDS].expand(-1, HOURS, -1, -1, -1) @ east.T)
    a = Rides(d, z["ranks"], workers=1).day(b[:2], None, word, winds, [3, 4])
    assert a.shape == (2, HOURS, 3 * K, 32, 64) and not torch.equal(a[0], a[1])
    deep = float(np.log1p(0.8))
    asked = word[:, -1, :, r.classes.PARTS + 4:].sum(2).sum((0, 2, 3))
    got = (a[:, -1, :K] > deep).float().sum((0, 2, 3))
    assert torch.allclose(got.sum(), asked.sum(), rtol=0.12)
    again = Rides(d, z["ranks"], workers=2).day(b[:2], None, word, winds, [3, 4])
    assert torch.equal(a, again)
    there, own = shown(b, b)
    assert torch.allclose(there[there > 0], torch.ones(1)) and torch.allclose(own[there > 0], torch.ones(1))

