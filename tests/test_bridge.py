"""The way from one open chain to the next (design.md §65.46): what it keeps, where it arrives, what it leaves to nature."""
import numpy as np
import torch

from ncore.stochastic.bridge import DEPTHS, Bridge, Classes, Couples, at_least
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
    assert abs(float(y.mean())) < 0.11 and abs(float(x.mean())) < 0.07  # three or four rows of the refined field lie unevenly in a cell: half a tenth of it
    two = b.wide[Costs.group(np.array([6]), LAT[[18]], K)[0]] / b.chain.high
    assert abs(float(y.std()) / float((0.8 * two[0] ** 2 + 0.2 * two[1] ** 2 + (1.5 / 5.625) ** 2 / 12).sqrt()) - 1) < 0.2


KINDS = [1, 0, 3, 2, 5, 4, 6, 7, 8, 9, 10, 11]  # in the mirrored world the highs of the vorticity are its lows


def couples(**phi):
    """Couples that hold each other as told: ``gains_by_there=φ`` …, both ways, in all belts."""
    A = Couples(LAT, KINDS)
    for name, v in phi.items():
        k, l, j, i = (int(n) for n in name[1:].replace("m", "-").split("_"))
        A.phi[:, k, l, 1 + j, 3 + i] = A.phi[:, l, k, 1 - j, 3 - i] = v
    return A


def test_a_pair_gains_by_what_lies_around_it():
    A, n, q = couples(p3_9_1_m2=0.7), torch.zeros(1, K, 32, 64), torch.zeros(1, K, 32, 64)
    n[0, 9, 24, 1] = n[0, 9, 7, 40] = 1  # a cold pair at 500 hPa in the north and one in the south
    h = A.gain(n)
    want = torch.zeros_like(h)
    want[0, 3, 23, 3], want[0, 2, 8, 42] = 0.7, 0.7  # a low has it to its west and poleward; the low of the south is a high of the vorticity there
    assert torch.allclose(h, want, atol=1e-6)
    m = torch.zeros_like(n)
    m[0, 3, 23, 3] = 1
    assert torch.allclose(A.gain(m)[0, 9, 24, 1], torch.tensor(0.7)) and A.gain(m).count_nonzero() == 1  # what one gains by the other the other gains by it
    q[0, 9, 24, 1] = 0.3
    off = A.alone(q)
    assert abs(float(off[0, 3, 23, 3]) + float(torch.log(1 + 0.3 * torch.expm1(torch.tensor(0.7))))) < 1e-5 and off.count_nonzero() == 1
    A.theta[:, 9] = torch.tensor(A.NODES) * 2
    assert abs(float(A.alone(q)[0, 9, 24, 1]) - 0.6) < 1e-5


def test_what_lies_together_changes_and_the_open_chain_does_not():
    b, g, n = bridge(0.8, 1.0), torch.Generator().manual_seed(6), 24
    b.births = torch.ones_like(b.births)  # nobody was there before: all pairs are born, by an open chain that says one in five
    born = torch.zeros(n * K * 32 * 64, Q)
    born[:, 4:] = -np.log(1 - 0.2) / (Q - 4)
    none = (torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0, Q), torch.zeros(0), born, torch.full((n, K, 32, 64), 0.2), lambda *m: torch.rand(*m, generator=g))
    had = []
    for A in (None, couples(p6_6_0_1=-3.0, p6_6_1_0=-3.0, p3_9_0_0=1.5)):
        b.couples = A
        z = torch.stack([b.together(*none)[2].view(n, K, 32, 64).float() for _ in range(3)]).flatten(0, 1)[..., 2:-2, :]
        beside = (z[:, 6] * z[:, 6].roll(1, -1)).mean() + (z[:, 6, 1:] * z[:, 6, :-1]).mean()
        had.append([z[:, k].mean() for k in (6, 3, 9, 0)] + [beside, (z[:, 3, 16:] * z[:, 9, 16:]).mean(), (z[:, 0] * z[:, 5]).mean()])
    had = np.array(had)
    assert np.abs(had[0, :4] / 0.2 - 1).max() < 0.02 and np.abs(had[1, :4] / 0.2 - 1).max() < 0.1
    assert had[1, 4] < 0.12 * had[0, 4] and had[1, 5] > 1.9 * had[0, 5] and abs(had[1, 6] / had[0, 6] - 1) < 0.05


def test_the_pairs_choose_together():
    """Two of a kind that lie beside each other, each to stay with four chances in five: the more they shun each other the more often one of them dies alone."""
    b, g, B = bridge(0.8, 1e-9), torch.Generator().manual_seed(7), 16
    b.couples = couples(p6_6_0_1=-2.0)
    m, r, x = (v.flatten() for v in torch.meshgrid(torch.arange(B), torch.arange(32), torch.arange(16), indexing="ij"))
    n = len(m)
    c = ((((m * K + 6) * 32 + r) * 64 + 4 * x)[:, None] + torch.arange(2)).flatten()
    s, had = torch.zeros(2 * n, Q), np.zeros(3)
    s[:, 5] = 0.8
    for _ in range(3):
        way, big, _ = b.together(torch.arange(2 * n), c, s, torch.full((2 * n,), 0.2), torch.zeros(B * K * 32 * 64, Q), torch.zeros(B, K, 32, 64), lambda *m: torch.rand(*m, generator=g))
        assert (big == (way >= 0)).all()
        had += np.bincount((way >= 0).view(n, 2).sum(1).numpy(), minlength=3) / n / 3
    f = 4 * np.exp(-2.0)  # the odds of the second to live, given the first does
    p = np.array([1, 2 * 4, 4 * f]) / (1 + 8 + 4 * f)
    assert np.abs((had - p) / np.sqrt(p * (1 - p) / (3 * n))).max() < 4


def test_what_one_gives_is_what_the_other_gains():
    g, A = torch.Generator().manual_seed(8), Couples(LAT, KINDS)
    A.phi = 0.3 * torch.randn(A.phi.shape, generator=g)
    n, gives = (torch.rand(1, K, 32, 64, generator=g) < 0.05).float(), A.giving()
    m, k, j, i = torch.nonzero(n, as_tuple=True)
    got, r, w = torch.zeros(K, 34, 64), torch.arange(-1, 2)[:, None], torch.arange(-3, 4)  # with a row beyond each pole
    got.index_put_((torch.arange(K)[:, None, None], 1 + j[:, None, None, None] + r, (i[:, None, None, None] + w) % 64), gives[j, k], accumulate=True)
    assert torch.allclose(got[:, 1:-1], A.gain(n)[0], atol=1e-5) and got[:, [0, -1]].abs().max() == 0
    assert len(A.cells(64).unique()) == K * 32 * 64  # every cell in one part


def test_the_couples_of_a_board_are_counted_one_by_one():
    g, A = torch.Generator().manual_seed(9), Couples(LAT, KINDS)
    n, q = torch.rand(2, K, 32, 64, generator=g) < 0.2, torch.rand(2, K, 32, 64, generator=g) * 0.4
    near, varies, one, spread = A.sums(n.float(), q)
    x = np.asarray(n.float() - q)
    both = np.concatenate([x, x[:, KINDS][:, :, ::-1]])  # the southern hemisphere is a mirrored northern one
    for k, l, dj, di in ((6, 6, 0, 1), (3, 9, 1, -2), (0, 7, -1, 3)):
        want = 0.0
        for j in range(16, 32):
            if j + dj < 32:  # nothing lies beyond the pole
                want += (both[:, k, j] * np.roll(both[:, l, j + dj], -di, -1)).sum()
        assert abs(float(near[:, k, l, 1 + dj, 3 + di].sum()) / want - 1) < 1e-3
    assert abs(float(one[:, 5].sum()) / float((n.float() - q)[:, [5]][:, :, 16:].sum() + (n.float() - q)[:, [4]][:, :, :16].sum()) - 1) < 1e-3
    assert (varies >= 0).all() and abs(float(spread.sum()) / float((q * (1 - q)).sum()) - 1) < 1e-4


def test_the_couples_are_learnt_from_what_lies_together():
    b, g, n = bridge(0.8, 1.0), torch.Generator().manual_seed(10), 16
    b.births = torch.ones_like(b.births)
    born, q = torch.zeros(n * K * 32 * 64, Q), torch.full((n, K, 32, 64), 0.2)
    born[:, 4:] = -np.log(1 - 0.2) / (Q - 4)
    none = (torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0, Q), torch.zeros(0), born, q, lambda *m: torch.rand(*m, generator=g))

    def boards(A):
        b.couples = A
        return A.sums(b.together(*none)[2].view(n, K, 32, 64).float(), q)

    nature = [sum(v) for v in zip(*(boards(couples(p6_6_0_1=-1.5, p3_9_0_0=1.0)) for _ in range(2)))]
    A = Couples(LAT, KINDS)
    for turn in range(5):
        A.toward([v / 2 for v in nature], boards(A), 0.7)
        assert torch.allclose(A.phi, A.phi.transpose(1, 2).flip(-1, -2)) and A.phi.diagonal(dim1=1, dim2=2)[:, 1, 3].abs().max() == 0
    learnt = A.phi[1]  # the belt in the middle latitudes
    assert abs(float(learnt[6, 6, 1, 4]) + 1.5) < 0.35 and abs(float(learnt[3, 9, 1, 3]) - 1.0) < 0.25
    rest = learnt.clone()
    rest[6, 6, 1, [2, 4]] = rest[3, 9, 1, 3] = rest[9, 3, 1, 3] = 0
    assert rest.square().mean().sqrt() < 0.12  # nothing else holds anything


def test_the_deeper_ones_hold_each_other_by_a_law_of_their_own():
    b, g, n, two = bridge(0.8, 1.0), torch.Generator().manual_seed(11), 24, ((4, 7),) * 6 + ((0, 4),) * 6
    b.births = torch.ones_like(b.births)
    level = Couples(LAT, KINDS, levels=two).level
    born = torch.stack([-np.log(1 - 0.2) / 2 * (level == m) / (level == m).sum(1, keepdim=True) for m in (1, 2)]).sum(0)  # each level as likely as the other
    born = born[None, :, None, None].expand(n, K, 32, 64, Q).reshape(-1, Q).float()
    p = torch.stack([1 - np.exp(-born[0, level[0] == m].sum()) for m in (1, 2)]) * torch.tensor([np.exp(-born[0, level[0] == 2].sum()), 1.0])  # what a cell shows
    q, had = p.repeat_interleave(K).view(1, -1, 1, 1).expand(n, 2 * K, 32, 64).float(), []
    for same in (0.0, 1.5):  # a low at 500 hPa and a cold pair in one cell, but only the deeper of both
        A = Couples(LAT, KINDS, levels=two)
        A.phi[:, K + 3, K + 9, 1, 3] = A.phi[:, K + 9, K + 3, 1, 3] = same
        b.couples = Couples(LAT, **A.state)
        assert torch.equal(b.couples.phi, A.phi) and torch.equal(b.couples.kinds, A.kinds)
        none = (torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0, Q), torch.zeros(0), born, q, lambda *m: torch.rand(*m, generator=g))
        z = torch.stack([b.together(*none)[2].view(n, K, 32, 64) for _ in range(3)]).flatten(0, 1)[..., 16:, :]
        one = lambda k, m: (z[:, k] == m).float()  # noqa: E731
        had.append([float((one(3, i) * one(9, j)).mean()) for i in (1, 2) for j in (1, 2)] + [float(one(k, m).mean()) for k in (3, 9) for m in (1, 2)])
    had = np.array(had)
    assert np.abs(had[:, 4:] / np.tile(p.numpy(), 2) - 1).max() < 0.04  # the open chain stays what it is
    shares = np.array([1 - float(p.sum()), *p.tolist()])  # none, the first level, the second
    for row, table in zip(had, (np.ones((3, 3)), 1 + np.expm1(1.5) * np.outer([0, 0, 1], [0, 0, 1]))):  # the nearest table to these odds with the open chain's shares
        for _ in range(60):
            table = table * (shares / table.sum(1))[:, None]
            table = table * (shares / table.sum(0))
        assert np.abs(row[:4] / table[1:, 1:].ravel() - 1).max() < 0.12


def test_levels_that_hold_alike_are_one():
    """Two levels under the same law draw the boards of one level."""
    g, e = torch.Generator().manual_seed(12), torch.randint(-1, Q, (2, K, 32, 64), generator=torch.Generator().manual_seed(12))
    one, two = couples(p3_9_1_m2=0.7), Couples(LAT, KINDS, levels=((4, 7),) * 6 + ((0, 4),) * 6)
    two.phi = one.phi.repeat(1, 2, 2, 1, 1)
    x, y = one.shown(e), two.shown(e)
    assert torch.equal(x, y[:, :K] + y[:, K:]) and torch.equal(x, ((e >= torch.tensor([4] * 6 + [0] * 6)[:, None, None])).float())
    assert torch.allclose(one.gain(x), two.gain(y)[:, :K], atol=1e-5) and torch.allclose(one.gain(x), two.gain(y)[:, K:], atol=1e-5)
    p = torch.rand(2, K, 32, 64, Q, generator=g) / Q
    assert torch.allclose(one.chances(p), two.chances(p)[:, :K] + two.chances(p)[:, K:], atol=1e-6)


def test_a_price_keeps_the_number_of_the_pairs():
    """Five kinds that hold each other strongly, all in one cell, come out more often than the open chain says where θ knows nothing of it. A price for every number
    leaves as many as the pairs' own laws make, and those still lie together."""
    g, n, storm, two = torch.Generator().manual_seed(13), 12, [0, 2, 4, 7, 9], ((4, 7),) * 6 + ((0, 4),) * 6
    b, w, p, q = bridge(), wind(1, 6), chain_of(1, 0.4), chain_of(2, 0.4)
    lnE, low = b.solve(p, q, w).expand(n, -1, -1, -1, -1), torch.ones(n, K, 32, 64, Classes.PARTS)
    pairs, A = b.chain.carried(drawn(p, n, g), w.expand(n, -1, -1, -1), K), Couples(LAT, KINDS, levels=two)
    hold = torch.zeros(K, K)
    hold[np.ix_(storm, storm)] = 1.5 * (1 - torch.eye(5))
    A.phi[..., 1, 3] = hold.repeat(2, 2)
    had, together = [], []
    for law in (None, A, Couples(LAT, **A.state | {"priced": True})):
        b.couples = law
        z = b.step(pairs, lnE, classes(), low, g, None if law is None else law.chances(q).expand(n, -1, -1, -1))[:, :K]
        s = A.shown(torch.bucketize(z.contiguous(), DEPTHS, right=True) - 1)
        had.append(A.number(s).sum(0).view(2, K)[:, storm])
        deep = s[:, :K] + s[:, K:]
        together.append(float((deep[:, 2, 16:] * deep[:, 9, 16:]).sum()))
    own, free, priced = (v.sum(1) for v in had)  # [the first level, the second]
    assert float(free[1] / own[1]) > 1.25 and abs(float(priced[0] / own[0]) - 1) < 0.03 and abs(float(priced[1] / own[1]) - 1) < 0.08
    assert together[2] > 3 * together[0]
