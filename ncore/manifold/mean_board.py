"""The mean of several boards, taken where the boards live (design.md §65.50).

An ensemble hands out several fields. Their mean, number by number, is the best guess of every cell's value, but it is no weather: a low that the
members have in different places becomes a wide and shallow one, or none. The pairs of the mean field are not the mean of the members' pairs,
because taking the pairs is not linear.

Here the pairs come first. A board is a 0-chain: the persistent pairs of the lows and of the highs, each with its place. Two boards are as far
from each other as the cheapest combination that takes the one to the other (``combination.best``, so it is the best one and not a guess):

        d²(A, B) = min Σ_moves [(way / reach)² + ((b − b′)² + (d − d′)²) / unit²] + Σ_left alone (d − b)² / 2 unit²,

a pair that is left alone goes to the diagonal, where its death meets its birth. The mean of the boards A_m is the board B with the least
Σ d²(A_m, B), as the mean of numbers is the number with the least sum of squares (Fréchet; for diagrams Turner et al. 2014,
https://arxiv.org/abs/1206.2790). A pair of the mean lies in the middle of the members' pairs that were matched, and is as deep as they are in
the mean over all the members, those that have none counting as depth 0.

For two boards one matching gives the mean. For more it is a problem over groups of pairs, one of each member at most; ``mean`` goes from every
member to the nearest minimum, in turns: match, take the middle, match again. Each turn lowers the sum, so it ends.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .combination import best
from .persistence import lower_star_pairs

EARTH = 6371.0  # km


class Board(NamedTuple):
    """k pairs: where on the unit sphere [k, 3], birth and death [k] of the field times ``sign`` [k] (1: a low, −1: a high), and the share of
    the boards that hold the pair [k] (1 in the board of a field)."""
    place: np.ndarray
    birth: np.ndarray
    death: np.ndarray
    sign: np.ndarray
    held: np.ndarray

    @property
    def depth(self):
        return self.death - self.birth

    def where(self, on):
        return Board(*(v[on] for v in self))


def board(f, edges, xyz, least: float = 0.0, among=None, top: float = 0.0) -> Board:
    """The pairs deeper than ``least`` of the field ``f`` [V], a departure from the season, on the graph ``edges``; ``among`` [V] is where their
    extrema may lie.

    A low is followed from its bottom up to the level ``top`` (0: the season's value), a high down to it. It dies where it meets a deeper one
    or, if it meets none, at that level. So the deepest low of all, which never dies in the whole filtration, has a depth like the others; and
    two storms with fair weather between them do not change their depths when the one becomes deeper than the other."""
    out = []
    for sign in (1, -1):
        g = np.minimum(sign * np.asarray(f, float), top)
        at, up = lower_star_pairs(g, edges).T
        birth, death = np.append(g[at], g.min()), np.append(g[up], top)
        at = np.append(at, g.argmin())
        on = death - birth > least
        if among is not None:
            on &= among[at]
        out.append(Board(xyz[at[on]], birth[on], death[on], np.full(on.sum(), sign), np.ones(on.sum())))
    return Board(*(np.concatenate(v) for v in zip(*out)))


def way(p, q):
    """Kilometres between the places p [n, 3] and q [m, 3]: [n, m]."""
    return EARTH * np.arccos(np.clip(p @ q.T, -1, 1))


def matched(A: Board, B: Board, reach: float, unit: float):
    """(the partner in B of each of A, or −1; d²(A, B)) of the cheapest combination."""
    a, b = (X.depth ** 2 / (2 * unit ** 2) for X in (A, B))  # to the diagonal
    alone = a.sum() + b.sum()
    if not len(a) or not len(b):
        return np.full(len(a), -1), alone
    cost = (way(A.place, B.place) / reach) ** 2 + ((A.birth[:, None] - B.birth) ** 2 + (A.death[:, None] - B.death) ** 2) / unit ** 2
    gain = np.where(A.sign[:, None] == B.sign, a[:, None] + b - cost, 0)
    i, j = np.nonzero(gain > 0)
    mate = best(i, j, gain[i, j], len(a), len(b))
    on = mate >= 0
    return mate, alone - gain[on, mate[on]].sum()


def middle(boards, mates, n: int) -> Board:
    """The board whose pairs lie in the middle of the groups that the ``mates`` (one for each of the ``boards``, into n pairs) make. A pair
    without a partner is a group of its own."""
    group, first = [], n
    for m in mates:
        g = m.copy()
        alone = np.where(g < 0)[0]
        g[alone] = first + np.arange(len(alone))
        first += len(alone)
        group.append(g)
    kept, group = np.unique(np.concatenate(group), return_inverse=True)
    A, k = Board(*(np.concatenate(v) for v in zip(*boards))), len(kept)
    total = lambda v: np.bincount(group, v, k)  # noqa: E731
    count = total(np.ones(len(group)))
    place = np.stack([total(v) for v in A.place.T], 1)
    centre, half = total(A.birth + A.death) / count / 2, total(A.depth) / len(boards) / 2
    sign = np.zeros(k, A.sign.dtype)
    sign[group] = A.sign
    return Board(place / np.linalg.norm(place, axis=1, keepdims=True), centre - half, centre + half, sign, count / len(boards))


def mean(boards, reach: float, unit: float, turns: int = 100):
    """(the mean board, Σ d² of the boards to it): the best of the minima to which the turns lead from each of the ``boards``."""
    least, out = np.inf, None
    for B in boards:
        old = np.inf
        for _ in range(turns):
            mates, d = zip(*(matched(A, B, reach, unit) for A in boards))
            if sum(d) > old * (1 - 1e-12) - 1e-12:
                break
            old, best_ = sum(d), B
            B = middle(boards, mates, len(B.sign))
        if old < least:
            least, out = old, best_
    return out, least
