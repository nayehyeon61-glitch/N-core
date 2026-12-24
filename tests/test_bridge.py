"""The way from one open chain to the next (design.md §65.46): what it keeps, where it arrives, what it leaves to nature."""
import numpy as np
import torch

from ncore.stochastic.bridge import DEPTHS, Bridge, Classes, at_least
from ncore.stochastic.chain import LEAST, Chain, Costs

LAT, LON, K, Q = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64), 12, len(DEPTHS)
LEVELS = np.linspace(0, 1, 201)


def bridge(goes=0.8, birth=0.02):
    c = Costs.first(K)
    c.goes[:], c.birth[:] = goes, birth
    return Bridge(Chain(LAT, LON, (0.5, 0.8, 0.9), costs=c.state()))


def classes():
    """Four cells in ten without any pair, the others' depths spread evenly up to 1.9."""
    return Classes(np.broadcast_to(1.9 * np.clip((LEVELS - 0.4) / 0.6, 0, 1), (K, 32, len(LEVELS))), LEVELS)


def wind(B, seed=0):
    w = torch.randn(B, 6, 32, 64, generator=torch.Generator().manual_seed(seed))
    for _ in range(3):  # smooth
        w = (w + w.roll(1, -1) + w.roll(-1, -1)) / 3
    return 25 * w


def chain_of(seed, most=0.6):
    """How likely every cell has a pair of each class: a smooth field of chances, the deep ones rarer."""
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.interpolate(torch.rand(1, K, 5, 9, generator=g), (32, 64), mode="bilinear", align_corners=True)
    share = torch.softmax(-0.35 * torch.arange(Q) + 0.3 * torch.randn(K, 1, 1, Q, generator=g), -1)
    return (most * x**2)[..., None] * share


def drawn(p, n, generator):
    """n boards [n, 3K, 32, 64] of the chain p, every pair anywhere in its cell."""
    p = p.expand(n, -1, -1, -1, -1)
    e = (torch.rand(*p.shape[:-1], 1, generator=generator) < at_least(p)).sum(-1) - 1
    z = torch.where(e >= 0, DEPTHS[e.clamp_min(0)] + 1e-4, torch.zeros(()))
    return torch.cat([z, (torch.rand(n, 2 * K, 32, 64, generator=generator) - 0.5) * (z > 0).repeat_interleave(2, 1)], 1)


def test_classes_are_ranks_among_natures_boards():
    c, g = classes(), torch.Generator().manual_seed(0)
    assert c.C == c.PARTS + Q and torch.allclose(c.width.sum(-1), torch.ones(K, 32), atol=1e-4)
    z = c._read(c.levels, c.depths, torch.rand(K, 32, 640, generator=g)).view(K, 32, 10, 64).permute(2, 0, 1, 3)
    e = c.of(z, g)
    assert ((e >= c.PARTS) == (z >= DEPTHS[0])).all()
    assert torch.equal(e[z >= DEPTHS[0]] - c.PARTS, torch.bucketize(z[z >= DEPTHS[0]], DEPTHS, right=True) - 1)
    often = torch.bincount(e.flatten(), minlength=c.C) / e.numel()
    assert torch.allclose(often, c.width.mean((0, 1)), atol=0.004)  # as often as nature has them, the empty cells spread over the lowest
    back = c.of(c.depth(e, torch.full(e.shape, 0.5)), g)
    assert torch.equal(back[e >= c.PARTS], e[e >= c.PARTS])


def test_boards_drawn_from_the_first_chain_arrive_at_the_second():
    b, w, p, q, g = bridge(), wind(1), chain_of(1), chain_of(2), torch.Generator().manual_seed(3)
    lnE, low, n = b.solve(p, q, w), torch.full((1, K, 32, 64, Classes.PARTS), 1.0), 24
    had = torch.zeros(K, 32, 64, Q)
    for _ in range(10):
        pairs = b.chain.carried(drawn(p, n, g), w.expand(n, -1, -1, -1), K)
        z = b.step(pairs, lnE.expand(n, -1, -1, -1, -1), classes(), low.expand(n, -1, -1, -1, -1), g)[:, :K]
        had += torch.stack([(z >= d).float().mean(0) for d in DEPTHS], -1) / 10
    want, inner = at_least(q)[0], np.abs(LAT) < 75
    for got, asked in ((had[..., 0], want[..., 0]), (had[..., 5], want[..., 5])):
        got, asked = got[:, inner], asked[:, inner]
        assert abs(float(got.mean() / asked.mean()) - 1) < 0.03
        noise = (asked * (1 - asked) / (10 * n)).mean()
        assert float((got - asked).square().mean() - noise) < 0.03 * float(asked.var())  # beyond what 240 boards leave to chance


def test_nothing_to_be_asked_for_leaves_nature_as_it_is():
    b, w, p = bridge(), wind(1, 5), chain_of(4, 0.3)
    pairs = b.chain.carried(drawn(p, 1, torch.Generator().manual_seed(0)), w, K)
    i, c, s, dies, born, g = b.law(pairs, torch.zeros(1, K, 32, 64, Q))
    assert torch.allclose(dies + torch.zeros(len(dies)).index_add_(0, i, s.sum(1)), torch.ones(len(dies)), atol=1e-5)
    away = pairs[3].sub(15.5).abs() < 13  # where no part of the way is beyond a pole
    assert abs(float(dies[away].mean()) - 0.2) < 0.01  # as many die as the costs say
    assert torch.allclose(born.view(K, 32, 64, Q), b.births[:, :, None].expand(-1, -1, 64, -1))


def test_a_pair_goes_on_as_one_or_not_at_all():
    b, g, n = bridge(0.95, 1e-6), torch.Generator().manual_seed(1), 16
    z = torch.zeros(n, 3 * K, 32, 64)
    z[:, 6:12, 11:22:10, ::8] = 1.0  # pairs of six kinds that are far from each other
    w = torch.zeros(n, 6, 32, 64)
    w[:, 0::2] = 10.0
    new = b.step(b.chain.carried(z, w, K), torch.zeros(n, K, 32, 64, Q), classes(), torch.ones(n, K, 32, 64, Classes.PARTS), g)[:, :K]
    got = new[:, 6:12] >= LEAST
    beside = torch.stack([got[:, :, 11 + 10 * r + dj][..., (8 * torch.arange(8) + di) % 64] for r in range(2) for dj in (-1, 0, 1) for di in range(-1, 3)], -1).view(n, 6, 8, 2, 12).sum(-1)
    assert int(beside.max()) == 1 and abs(float(beside.float().mean()) - 0.95) < 0.02  # none is in two cells, and one in twenty dies
    assert int((new >= LEAST).sum()) - int(beside.sum()) < 5  # and hardly any is born


def test_the_places_follow_the_wind():
    b, g, n = bridge(0.99, 1e-6), torch.Generator().manual_seed(2), 24
    z = torch.zeros(n, 3 * K, 32, 64)
    z[:, 6, 18, 2::8], z[:, K + 12, 18, 2::8], z[:, K + 13, 18, 2::8] = 1.2, 0.3, -0.2
    pairs = b.chain.carried(z, torch.full((n, 6, 32, 64), 8.0), K)
    new = b.step(pairs, torch.zeros(n, K, 32, 64, Q), classes(), torch.ones(n, K, 32, 64, Classes.PARTS), g)
    m, j, i = torch.nonzero(new[:, 6] >= LEAST, as_tuple=True)
    y, x = j + new[m, K + 12, j, i] - pairs[3][0], (i + new[m, K + 13, j, i] - pairs[4][0] + 4) % 8 - 4
    assert abs(float(y.mean())) < 0.07 and abs(float(x.mean())) < 0.07
    two = b.wide[Costs.group(np.array([6]), LAT[[18]], K)[0]] / b.chain.high
    assert abs(float(y.std()) / float((0.8 * two[0] ** 2 + 0.2 * two[1] ** 2 + (1.5 / 5.625) ** 2 / 12).sqrt()) - 1) < 0.2


def test_the_noise_of_a_storm_changes_no_pair_s_law():
    b, w, p, q, g = bridge(), wind(1), chain_of(1), chain_of(2), torch.Generator().manual_seed(4)
    lnE, low, n = b.solve(p, q, w), torch.full((1, K, 32, 64, Classes.PARTS), 1.0), 24
    had, both = torch.zeros(2, K, 32, 64), torch.zeros(2)
    for m, share in enumerate((0.0, 1.0)):
        b.way = b.birth = b.death = b.depth = share
        for _ in range(3):
            z = b.step(b.chain.carried(drawn(p, n, g), w.expand(n, -1, -1, -1), K), lnE.expand(n, -1, -1, -1, -1), classes(), low.expand(n, -1, -1, -1, -1), g)[:, :K] >= LEAST
            had[m] += z.float().mean(0) / 3
            both[m] += float((z[:, 6, 16:] & z[:, 9, 16:]).float().mean()) / 3  # warm air at 250 hPa and cold air at 500 hPa of one northern cyclone
    asked = at_least(q)[0, ..., 0]
    assert ((had[1].mean((1, 2)) / asked.mean((1, 2))) - 1).abs().max() < 0.06 and abs(float(had[1].mean() / had[0].mean()) - 1) < 0.02
    assert both[1] > 1.6 * both[0]
