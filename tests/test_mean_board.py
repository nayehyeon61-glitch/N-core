import itertools
import os
import sys

import numpy as np

from ncore.manifold.mean_board import EARTH, Board, board, matched, mean, middle, way
from ncore.manifold.persistence import grid_edges


def at(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def lows(lat, lon, birth, death, sign=1):
    n = len(lat)
    return Board(at(lat, lon), np.asarray(birth, float), np.asarray(death, float), np.full(n, sign), np.ones(n))


def some(rng, n):
    b = rng.normal(-2, 1, n)
    return Board(at(rng.uniform(20, 70, n), rng.uniform(0, 60, n)), b, b + rng.gamma(2, 0.7, n), rng.choice([1, -1], n), np.ones(n))


def test_the_pairs_of_a_field():
    lat, lon = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64)
    xyz = at(*np.meshgrid(lat, lon, indexing="ij")).reshape(-1, 3)
    bump = lambda la, lo, h: h * np.exp(-(way(xyz, at([la], [lo]))[:, 0] / 900) ** 2)  # noqa: E731
    f = -bump(47.8, 90, 30) - bump(42.2, 180, 12) + bump(-47.8, 270, 20)
    B = board(f, grid_edges(32, 64), xyz, 5)
    order = lambda b: b.where(np.argsort(b.birth))  # noqa: E731
    low, high = order(B.where(B.sign == 1)), B.where(B.sign == -1)
    assert len(low.sign) == 2 and len(high.sign) == 1  # the deepest too, up to the season's value
    np.testing.assert_allclose(low.depth, [30, 12], atol=1)
    np.testing.assert_allclose(high.depth, 20, atol=1)
    assert way(low.place, at([47.8, 42.2], [90, 180])).diagonal().max() < 400
    # the other becomes the deepest: nothing changes but its own depth
    other = order(board(f - bump(42.2, 180, 25), grid_edges(32, 64), xyz, 5).where(np.array([True, True, False])))
    np.testing.assert_allclose(other.depth, [37, 30], atol=1)
    # two lows in one trough: the shallower ends where it meets the deeper
    two = board(-bump(42.2, 180, 12) - bump(42.2, 208, 10) - 4, grid_edges(32, 64), xyz, 1)
    assert len(two.sign) == 2 and min(two.depth) < 7 and max(two.depth) > 15
    assert not len(board(f, grid_edges(32, 64), xyz, 5, among=np.zeros(len(xyz), bool)).sign)


def test_a_board_is_its_own_mean():
    A = some(np.random.default_rng(0), 12)
    mate, d = matched(A, A, 1000, 1)
    assert (mate == np.arange(12)).all() and abs(d) < 1e-9
    B, total = mean([A, A, A], 1000, 1)
    assert total < 1e-9 and matched(A, B, 1000, 1)[1] < 1e-9 and (B.held == 1).all()


def test_a_low_in_two_places_lies_between_them_and_keeps_its_depth():
    A, C = lows([40], [0], [-30], [0]), lows([40], [8], [-20], [0])  # 680 km from each other
    B, _ = mean([A, C], 1000, 10)
    assert len(B.sign) == 1 and B.held[0] == 1
    np.testing.assert_allclose(B.depth, 25)
    np.testing.assert_allclose(way(B.place, A.place), way(B.place, C.place))
    # too far to be one low: each stays with half its depth
    far, _ = mean([A, lows([40], [90], [-20], [0])], 1000, 10)
    assert sorted(far.depth.round(6)) == [10, 15] and (far.held == 0.5).all()


def test_a_low_and_a_high_are_never_one():
    A, C = lows([40], [0], [-30], [0]), lows([40], [0], [-30], [0], sign=-1)
    assert matched(A, C, 1000, 10)[0][0] == -1
    assert len(mean([A, C], 1000, 10)[0].sign) == 2


def test_the_mean_has_the_least_sum_of_squares():
    rng = np.random.default_rng(1)
    boards = [some(rng, n) for n in (9, 11, 10, 8)]
    B, total = mean(boards, 1000, 1)
    F = lambda b: sum(matched(A, b, 1000, 1)[1] for A in boards)  # noqa: E731
    np.testing.assert_allclose(F(B), total)
    assert total <= min(F(A) for A in boards) + 1e-9
    for _ in range(40):  # nothing near it is better
        k = len(B.sign)
        place = B.place + rng.normal(0, 0.01, (k, 3))
        near = Board(place / np.linalg.norm(place, axis=1, keepdims=True), B.birth + rng.normal(0, 0.05, k), B.death + rng.normal(0, 0.05, k), B.sign, B.held)
        assert F(near) >= total - 1e-9


def test_two_boards_have_the_mean_of_the_best_matching():
    """For two boards the sum is Σ d²/2 of the one matching: no grouping of their pairs is better."""
    rng = np.random.default_rng(2)
    A, C = some(rng, 4), some(rng, 4)
    half = mean([A, C], 1500, 1)[1]
    np.testing.assert_allclose(half, matched(A, C, 1500, 1)[1] / 2, rtol=2e-3)  # the middle of an arc is a little nearer than the plane's

    def sum_of(match):
        B = middle([A, C], [np.arange(4), np.array(match)], 4)
        return matched(A, B, 1500, 1)[1] + matched(C, B, 1500, 1)[1]

    options = [m for m in itertools.product([-1, 0, 1, 2, 3], repeat=4) if len(set(x for x in m if x >= 0)) == sum(x >= 0 for x in m)
               and all(x < 0 or A.sign[x] == C.sign[i] for i, x in enumerate(m))]
    assert half <= min(map(sum_of, options)) + 1e-9


def test_a_turned_earth_has_a_turned_mean():
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    boards = [some(rng, 7) for _ in range(3)]
    B, a = mean(boards, 1000, 1)
    C, b = mean([A._replace(place=A.place @ Q) for A in boards], 1000, 1)
    np.testing.assert_allclose(a, b)
    assert matched(B._replace(place=B.place @ Q), C, 1000, 1)[1] < 1e-9
    assert EARTH == 6371.0


def test_what_is_found_is_counted_one_for_one():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
    import mean_board as mb

    nature = lows([40, 40, 60], [0, 5, 180], [-30, -20, -40], [0, 0, 0])
    assert mb.found(nature, lows([40], [2], [-9], [0]), 700) == 1  # one low is not two
    assert mb.found(nature, lows([40, 41], [2, 9], [-9, -9], [0, 0]), 700) == 2
    assert mb.found(nature, nature, 1) == 3 and mb.found(nature, nature.where(nature.birth > 0), 700) == 0
    # every kind shows as many lows as nature: the deepest ones, how shallow they may be
    flat = lows([40, 40, 60, -50], [1, 6, 181, 90], [-3, -2, -4, -1], [0, 0, 0, 0])
    T = mb.table({"nature": [[nature]], "a member": [[[flat, nature]]], "mean of the fields": [[flat]]}, 10, 700)
    np.testing.assert_allclose(T["mean of the fields"][0, 0], [3, 3, 3])
    assert mb.share(T["mean of the fields"]) == 1
    assert T["a member"][0, 0, 1] == 3 and T["a member"][0, 0, 2] == 3
    # a low that both members hold and nature has, and one of a single member that nature lacks
    both = lows([40, 60], [1, 180], [-30, -15], [0, 0])._replace(held=np.array([1, 0.5]))
    C = mb.kept({"nature": [[lows([40], [0], [-5], [0])]], "a member": [[[flat, nature]]], "mean of the boards": [[both]]}, 10, 700)
    assert C.tolist() == [[[0, 1], [1, 1]]]


def test_the_best_mean_of_a_few_boards_is_proven():
    """Against every way of parting the pairs of three small boards into groups with at most one pair of each board."""
    from ncore.manifold.mean_board import best_mean, middle
    rng = np.random.default_rng(3)

    def some(n):
        birth = -rng.uniform(1500, 4000, n)
        return Board(at(rng.uniform(30, 60, n), rng.uniform(0, 40, n)), birth, birth + rng.uniform(500, 1500, n), rng.choice([1, 1, -1], n), np.ones(n))

    def partings(signs):
        """All lists of partners: a pair joins a group of the boards before it that has its sign and none of its board, or begins one."""
        def go(m, k, now, groups):
            if m == len(signs):
                yield [np.array(v) for v in now]
                return
            if k == len(signs[m]):
                yield from go(m + 1, 0, now, groups)
                return
            for g in range(len(groups) + 1):
                if g < len(groups) and (groups[g][0] != signs[m][k] or m in groups[g][1]):
                    continue
                new = groups + [(signs[m][k], {m})] if g == len(groups) else groups[:g] + [(groups[g][0], groups[g][1] | {m})] + groups[g + 1:]
                yield from go(m, k + 1, now[:m] + [now[m] + [g]] + now[m + 1:], new)
        yield from go(0, 0, [[] for _ in signs], [])

    dearer = 0
    for _ in range(15):
        boards = [some(n) for n in rng.integers(1, 4, 3)]
        B, total, bound = best_mean(boards, 1500.0, 900.0)
        assert np.isclose(total, bound, rtol=1e-7)  # the prices of the pairs prove it
        least = min(sum(matched(A, middle(boards, mates, 9), 1500.0, 900.0)[1] for A in boards) for mates in partings([b.sign for b in boards]))
        assert np.isclose(total, least, rtol=1e-7)
        turned = mean(boards, 1500.0, 900.0)[1]
        assert turned >= total * (1 - 1e-9)
        dearer += turned > total * (1 + 1e-6)
    assert dearer < 15
