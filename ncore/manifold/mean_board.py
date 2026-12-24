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

For two boards one matching gives the mean. For more the pairs of all boards are to be parted into groups, at most one pair of each board in
a group: ``groups`` lists all that can be of use, and the best choice among them is an integer programme (weighted set packing), solved with
the proof that nothing is better (``best_mean``). Its number of groups grows as the pairs to the power of the boards, so it is meant for a few
boards. For many, ``mean`` goes from every board to the nearest minimum in turns: match, take the middle, match again.
"""
from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy import optimize, sparse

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


def groups(boards, reach: float, unit: float, room: int = 4_000_000):
    """The groups of pairs, one of a board at most, that the mean of the ``boards`` may be made of: [(the boards of the group, their pairs [n, k], what the
    group saves [n] of Σ d² against leaving its pairs alone)]. None that could be of use is left out:

    A group g of k pairs saves (W² − Σ w²)/M − S(g), where w is a pair's half depth · √2 in units, W = Σ w and S(g) the sum of squares of the ways
    and of the levels about the middle. Two pairs of it are not further from each other than √(2 S(g)), and a group that saves something has
    S(g) < (W² − Σ w²)/M. So pairs of two boards are asked for only within √(4 Σ w w′/M), with the deepest pairs of the boards that are still to come.
    A group that saves less than its parts do is not needed."""
    M = len(boards)
    out = []
    for sign in (1, -1):
        B = [np.where(b.sign == sign)[0] for b in boards]
        P = [b.place[k] for b, k in zip(boards, B)]
        u = [(b.birth + b.death)[k] / 2 ** 0.5 / unit for b, k in zip(boards, B)]
        w = [b.depth[k] / 2 ** 0.5 / unit for b, k in zip(boards, B)]
        most = [v.max(initial=0) for v in w]
        far = {(a, b): (way(P[a], P[b]) / reach) ** 2 + (u[a][:, None] - u[b]) ** 2 for a, b in combinations(range(M), 2)}

        def saves(of, g):
            p, lv, dp = (np.stack([v[m][i] for m, i in zip(of, g.T)], 1) for v in (P, u, w))
            c = p.sum(1)
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            km = EARTH * np.arccos(np.clip(np.einsum("nki,ni->nk", p, c), -1, 1))
            return (dp.sum(1) ** 2 - (dp ** 2).sum(1)) / M - ((km / reach) ** 2 + (lv - lv.mean(1, keepdims=True)) ** 2).sum(1)

        known = {}
        for of in (c for k in range(2, M + 1) for c in combinations(range(M), k)):
            g = np.arange(len(B[of[0]]))[:, None]
            for n, m in enumerate(of[1:], 1):  # one board after the other
                rest = [most[q] for q in of[n + 1:]]
                if len(g) * len(B[m]) > room:
                    raise ValueError("too many pairs for all their groups: use turns")
                i, j = (v.ravel() for v in np.meshgrid(np.arange(len(g)), np.arange(len(B[m])), indexing="ij"))
                x = np.concatenate([g[i], j[:, None]], 1)
                dp = np.stack([w[q][v] for q, v in zip(of, x.T)], 1)
                total, square = dp.sum(1) + sum(rest), (dp ** 2).sum(1) + sum(v ** 2 for v in rest)
                on = np.ones(len(x), bool)
                for a, q in enumerate(of[:n]):
                    on &= far[q, m][x[:, a], j] <= 2 * (total ** 2 - square) / M
                g = x[on]
            if not len(g):
                continue
            s = saves(of, g)
            parts = np.zeros(len(g))
            for r in range(1, len(of) // 2 + 1):  # what its parts save by themselves
                for one in combinations(range(len(of)), r):
                    two = tuple(v for v in range(len(of)) if v not in one)
                    parts = np.maximum(parts, sum(known[c][tuple(g[:, v] for v in q)] for q in (one, two) if (c := tuple(of[v] for v in q)) in known))
            on = s > parts + 1e-12
            table = np.zeros([len(B[m]) for m in of]) if len(of) < M else None  # the most that a group or its parts save
            if table is not None:
                table[tuple(g.T)] = np.maximum(s, parts)
                known[of] = table
            if on.any():
                out.append((of, np.stack([B[m][v] for m, v in zip(of, g[on].T)], 1), s[on]))
    return out


def best_mean(boards, reach: float, unit: float):
    """(the mean board, Σ d² of the boards to it, the bound below which no board has it): the bound is the sum of the prices of the pairs in the linear
    programme's dual; where it meets the sum, the mean is proven to be the best."""
    M, size = len(boards), [len(b.sign) for b in boards]
    first = np.concatenate([[0], np.cumsum(size)])
    single = sum((b.depth ** 2).sum() for b in boards) / (2 * unit ** 2) * (1 - 1 / M)  # every pair by itself
    G = groups(boards, reach, unit)
    group = np.arange(first[-1])
    bound = single
    if G:
        gain = np.concatenate([s for _, _, s in G])
        row = [(first[list(of)] + g) for of, g, _ in G]
        col = np.concatenate([np.repeat(np.arange(len(r)) + at, r.shape[1]) for r, at in zip(row, np.cumsum([0] + [len(r) for r in row]))])
        A = sparse.csr_array((np.ones(len(col)), (np.concatenate([r.ravel() for r in row]), col)), shape=(first[-1], len(gain)))
        lp = optimize.linprog(-gain, A_ub=A, b_ub=np.ones(first[-1]), bounds=(0, None), method="highs")
        x, bound = lp.x, single + lp.fun
        if np.abs(x - x.round()).max() > 1e-6:
            whole = optimize.milp(-gain, constraints=optimize.LinearConstraint(A, ub=np.ones(first[-1])), integrality=np.ones(len(gain)), bounds=optimize.Bounds(0, 1),
                                  options={"mip_rel_gap": 0})
            x, bound = whole.x, single + whole.mip_dual_bound
        members = [r for v in row for r in v]
        for n in np.where(x > 0.5)[0]:
            group[members[n]] = members[n][0]
    kept, group = np.unique(group, return_inverse=True)
    B = middle(boards, [group[a:b] for a, b in zip(first, first[1:])], len(kept))
    return B, sum(matched(A, B, reach, unit)[1] for A in boards), bound
