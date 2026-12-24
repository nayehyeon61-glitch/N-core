"""Exclusion and conservation of the pairs (ncore/stochastic/refined.py ``Kept``, design.md §65.44), and their combination chosen within a network's
probabilities (``Arranged``, §65.45 (10))."""
import numpy as np
import pytest
import torch

from ncore.stochastic.refined import Arranged, Kept

K, H, W = 4, 8, 16
LAT, LEVELS = -90 + 180 * (np.arange(H) + 0.5) / H, np.linspace(0, 1, 201)


def around(x):
    return Kept._around(x)


def smooth(x):
    x = 2 * x + x.roll(1, -1) + x.roll(-1, -1)
    return (2 * x + torch.cat([x[..., 1:, :], x[..., -1:, :]], -2) + torch.cat([x[..., :1, :], x[..., :-1, :]], -2)) / 4


def flow(now, g):
    return 0.5 * smooth((now > 0).float()) + 0.4 * smooth(torch.randn(now.shape, generator=g))


def days(n, seed):
    """(the boards six hours before, those now, what a flow draws of them): in nature no pair has another of its kind in the eight cells around, and
    nearly every pair goes on where the wind takes it, one cell farther east. The flow knows only about where, and its boards are smooth."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda: torch.rand((n, K, H, W), generator=g)  # noqa: E731

    def alone(p, least):  # of the cells that want a pair the first in rank among its neighbours gets it
        return ((p > least) & (p > around(p))).float()

    before = alone(rand(), 0.85)
    now = alone(rand() + 1.0 * before.roll(1, -1), 0.93)
    seen = flow(now, g)
    return before * (1 + rand()), now * (1 + rand()), seen


def of(drawn, now):
    return np.stack([np.quantile(v.permute(1, 2, 0, 3).reshape(K, H, -1).numpy(), LEVELS, axis=-1).transpose(1, 2, 0) for v in (drawn, now)])


def said(before, now):
    """(a pair has another of its kind beside it, one of six hours ago has none near by any more, one is new)"""
    a, b = (before > 0.9).float(), (now > 0.9).float()
    near = lambda x: torch.maximum(around(x), x) > 0  # noqa: E731
    return np.array([float((b * (around(b) > 0)).sum() / b.sum()), float((a * ~near(b)).sum() / a.sum()), float((b * ~near(a)).sum() / b.sum())])


@pytest.fixture(scope="module")
def rule():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    before, now, drawn = days(3000, 0)
    depths = of(drawn, now)
    r = Kept(LAT, np.full((K, H), 0.9), LEVELS, depths)
    r.fit(drawn, now, r.was(before, before.roll(1, -1)))
    yield r, depths
    torch.set_num_threads(threads)


def test_a_pair_takes_its_room_and_stays_one(rule):
    r, depths = rule
    r = Kept(LAT, depths=depths, **r.state())  # as a file has it
    before, now, drawn = days(400, 1)  # other days than those it was fitted on
    plain = r._read(r.true, r.levels, r.rank(drawn), back=True)
    z = r(drawn, before, before.roll(1, -1))
    nature, without, with_ = said(before, now), said(before, plain), said(before, z)
    assert nature[0] == 0 and without[0] > 0.5 and with_[0] < 0.1, (nature, without, with_)
    assert nature[1] < 0.35 and without[1] > nature[1] + 0.1 and abs(with_[1] - nature[1]) < 0.06, (nature, without, with_)
    assert abs((z > 0.9).float().mean() - (now > 0.9).float().mean()) < 0.01
    for p in (0.95, 0.99, 0.999):  # as many are deep and very deep as in nature
        assert 0.75 < float((z > np.quantile(now, p)).float().mean()) / (1 - p) < 1.3, p
    told = [float(np.corrcoef(v.ravel(), now.ravel())[0, 1]) for v in (plain, z)]
    assert told[1] > told[0] > 0.1, told  # it knows the place of the pairs no worse


def test_the_last_step_is_told_by_draws_that_the_turns_have_not_seen():
    """Of few days the turns know the draws by heart: other draws come out too deep, and only those can say how much."""
    before, now, drawn = days(200, 3)
    new, truth, other = days(1500, 4)
    many = []
    for again in (None, flow(now, torch.Generator().manual_seed(5))):
        r = Kept(LAT, np.full((K, H), 0.9), LEVELS, of(drawn, now))
        r.fit(drawn, now, r.was(before, before.roll(1, -1)), again=again)
        z = r(other, new, new.roll(1, -1))
        many.append([float((z > q).float().mean() / (truth > q).float().mean()) for q in (1.5, 1.8, 1.9)])
    print(many)
    assert max(many[1]) < 1.1 and all(a > b for a, b in zip(*many)), many


def test_ranks_go_there_and_back(rule):
    r = rule[0]
    _, now, drawn = days(20, 2)
    u = r.rank(drawn)
    assert u.min() >= 0 and u.max() <= 1 and abs(u.mean() - 0.5) < 0.02
    x = r._read(r.drawn, r.levels, u, back=True)
    ok = (u > 0.01) & (u < 0.99)
    assert torch.allclose(x[ok], drawn[ok], atol=1e-3)
    assert ((r._read(r.true, r.levels, r.rank(now, nature=True), back=True) - now).abs() < 0.05).float().mean() > 0.99


def test_the_eight_lattices_cover_every_cell_once_and_look_at_no_cell_of_their_own(rule):
    r = rule[0]
    seen = torch.zeros(H, W)
    for a, b in r.EIGHT:
        seen[a::2, b::4] += 1
    assert (seen == 1).all()
    z, was = torch.zeros(1, K, H, W), torch.zeros(1, K, H, W, dtype=torch.long)
    base = r.given(z, was, 1, 2)
    z[..., 1::2, 2::4] = 5  # a lattice does not see itself
    assert (r.given(z, was, 1, 2) == base).all()
    z[:] = 0
    z[0, 2, 4, 6] = 5  # the cell nearer to the equator than (5, 6): around it; two cells east of (4, 4): on the outer ring
    assert (r.given(z, was, 1, 2) - base).flatten().nonzero().tolist() == [[2 * (H // 2) * (W // 4) + 1 * (W // 4) + 1], [2 * (H // 2) * (W // 4) + 2 * (W // 4) + 1]]
    assert ((r.given(z, was, 0, 0) - r.given(torch.zeros_like(z), was, 0, 0)) == 1).sum() == 2  # (4, 4) and (4, 8)


def test_a_cyclone_is_one_kind_on_both_halves():
    k = Kept.kinds(LAT, 12)
    assert k[:, 0].tolist() == [1, 0, 3, 2, 5, 4, 6, 7, 8, 9, 10, 11] and k[:, -1].tolist() == list(range(12))


def heard(n, seed, many, whole=False):
    """(nature's boards, the mean and the spread that a network says which hears of every cell how likely it is to have a pair, ``many`` draws for each board):
    in nature no pair has another of its kind in the eight cells around; the network draws every cell for itself. ``whole``: the draws are other boards of
    nature, of which the network hears the same."""
    g = torch.Generator().manual_seed(seed)
    told = torch.randn((n, K, H, W), generator=g)

    def nature(told):
        p = 0.8 * told + 0.6 * torch.randn(told.shape, generator=g)
        return ((p > 0.9) & (p > around(p))).float() * (1 + torch.rand(p.shape, generator=g))

    now, ends = nature(told), torch.linspace(-2, 3, 21)
    a, b = (torch.searchsorted(ends, v.contiguous()) for v in (told, around(told)))  # it has learnt what a cell's own word and the loudest beside it mean
    k = (a * 22 + b).flatten()
    seen = torch.zeros(484).index_add_(0, k, torch.ones(k.numel())).clamp_min(1)
    mean, square = (torch.zeros(484).index_add_(0, k, v.flatten()) / seen for v in (now, now**2))
    m, s = mean[k].view(now.shape), (square - mean**2).clamp_min(1e-4).sqrt()[k].view(now.shape)
    more = lambda v: v.repeat_interleave(many, 0)  # noqa: E731
    return now, m, s, nature(more(told)) if whole else more(m) + more(s) * torch.randn((n * many, K, H, W), generator=g)


def arranged(now, m, s, z, many):
    q = of(z, now)
    r = Arranged(LAT, np.full((K, H), 0.9), LEVELS, q, many)
    r.fit(z, now, m, s, torch.Generator().manual_seed(2))
    return Arranged(LAT, depths=q, **r.state())  # as a file has it


def test_the_combination_is_chosen_within_the_probabilities():
    many, g = 4, torch.Generator().manual_seed(3)
    r = arranged(*heard(1500, 10, many), many)
    now, m, s, z = heard(600, 11, many)  # other boards than those it has learnt from
    plain, new = r.ranked(z, m, s), r(z, m, s, g, whole=True)
    held = lambda v: v.view(len(now), many, K, H, W).sort(1).values  # noqa: E731
    assert torch.equal(held(plain), held(new))  # what a cell holds over the many boards is what the network has given it
    cells = lambda v: {tuple(x) for x in v.view(len(now), many, K, H, W)[0, :, :, 3, 5].tolist()}  # noqa: E731
    assert cells(plain) == cells(new)  # and all kinds of a cell go together
    beside = [float(((v > 0.9) & (around(v) > 0.9)).sum() / (v > 0.9).sum()) for v in (now, plain, new)]
    assert beside[0] == 0 and beside[1] > 0.2 and beside[2] < 0.6 * beside[1], beside
    one = r(z, m, s, torch.Generator().manual_seed(3))
    assert torch.equal(one, new[::many])  # the board that goes on is one of them
    told = [float(np.corrcoef(v.ravel(), now.ravel())[0, 1]) for v in (plain[::many], one)]
    assert abs(told[1] - told[0]) < 0.01, told


def test_boards_combined_as_nature_does_stay_as_they_are():
    many, g = 4, torch.Generator().manual_seed(4)
    moved = []
    for whole in (False, True):
        r = arranged(*heard(1500, 12, many, whole), many)
        _, m, s, z = heard(400, 13, many, whole)
        moved.append(float((r(z, m, s, g, whole=True) != r.ranked(z, m, s)).float().mean()))
    assert moved[1] < 0.35 * moved[0], moved


def test_the_draws_are_put_right_by_the_word_of_the_network():
    """A flow that draws pairs too shallow where they are likely, and that has nature's depths at every latitude all the same."""
    many = 4

    def told(n, seed):
        now, m, s, z = heard(n, seed, many)
        return now, m, s, z * (1 - 0.4 * (m > 0.5).float()).repeat_interleave(many, 0)

    r = arranged(*told(1500, 14), many)
    now, m, s, z = told(600, 15)
    k = (r.expected(m, s) % (len(r.WORDS) + 1)).flatten()
    share = lambda v: (torch.bincount(k, (v.view(len(now), -1, K, H, W) > 0.9).float().mean(1).flatten(), minlength=9) / torch.bincount(k, minlength=9).clamp_min(1))  # noqa: E731
    often = torch.bincount(k, minlength=9) > 2000
    plain = r._read(r.true, r.levels, r.rank(z), back=True)
    off = [float((share(v) - share(now))[often].abs().max()) for v in (plain, r.ranked(z, m, s))]
    assert off[0] > 0.05 and off[1] < 0.025, off
