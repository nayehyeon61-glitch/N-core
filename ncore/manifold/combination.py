"""Two sets of persistent pairs, and the best way to combine them (design.md §65.45).

감자 (12-24 17:12, 17:15): how topologies combine is a topological operation, not arithmetic with numbers in cells; and in that algebraic form the best
combination can be looked for, and learned.

The highs of a field are the generators of H₀ of its superlevel sets. With their places they are a 0-chain c = Σ [v_a]. The wind φ takes it to φ_# c, and
since φ is a homeomorphism every class stays what it is. What has become of it when the next analysis c′ comes is written with the boundary ∂ of the
graph whose edges are the moves that are possible:

        c′ − φ_# c = ∂m + b − d.

The moves m change a chain by a boundary: no class is touched. What changes the class are the pairs that are born, b, and those that die, d; and because
ε ∘ ∂ = 0 for the augmentation ε (a move has two ends), there are as many more pairs as b has more than d.

Of the many (m, b, d) that fulfil it the best one has the least cost Σ γ m + Σ β b + Σ δ d. The matrix [∂ | 1 | −1] is totally unimodular, as the boundary
of every graph is, so that the linear programme has its optimum in whole numbers: a pair goes on as one pair or not at all, and no rule has to say so. It
is a matching, found here by ``best`` for the gain β + δ − γ of a move over a death with a birth. Its dual is a 0-cochain u ≥ 0 whose sum over the two ends
of every edge is no less than the gain; where the two agree the combination is the best one (``cochain``)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _two_best(k, w, n):
    """The greatest and the second greatest of the w ≥ 0 at every end k (0 where there is none)."""
    o = np.lexsort((-w, k))
    k, w = k[o], w[o]
    first = np.r_[True, k[1:] != k[:-1]]
    one, two = np.zeros(n), np.zeros(n)
    one[k[first]] = w[first]
    second = np.r_[False, first[:-1]] & ~first
    two[k[second]] = w[second]
    return one, two


def best(a, b, gain, n: int, m: int):
    """The matching of greatest gain in the graph with the edges (a, b) between ``n`` pairs and ``m`` pairs: [n], the partner of each or −1.

    An edge whose gain is no less than what its two ends could have at most elsewhere belongs to a best matching (whatever two edges it
    takes the place of, nothing is lost). Taking these and what they rule out away over and over leaves small knots, each solved by itself."""
    a, b, gain = np.asarray(a, np.int64), np.asarray(b, np.int64), np.asarray(gain, float)
    mate, left = np.full(n, -1, np.int64), np.where(gain > 0)[0]
    while len(left):
        i, j, w = a[left], b[left], gain[left]
        (a1, a2), (b1, b2) = _two_best(i, w, n), _two_best(j, w, m)
        rest = np.where(w == a1[i], a2[i], a1[i]) + np.where(w == b1[j], b2[j], b1[j])
        sure = np.where(w >= rest)[0]
        if not len(sure):
            break
        sure = sure[np.unique(i[sure], return_index=True)[1]]  # of equal ones, one
        sure = sure[np.unique(j[sure], return_index=True)[1]]
        mate[i[sure]] = j[sure]
        gone, taken = np.zeros(n, bool), np.zeros(m, bool)
        gone[i[sure]], taken[j[sure]] = True, True
        left = left[~(gone[i] | taken[j])]
    if len(left):
        i, j, w = a[left], b[left], gain[left]
        knot = connected_components(coo_matrix((np.ones(len(i)), (i, n + j)), shape=(n + m, n + m)), directed=False)[1][i]
        o = np.argsort(knot, kind="stable")
        for e in np.split(o, np.where(np.diff(knot[o]))[0] + 1):
            (p, r), (q, s) = np.unique(i[e], return_inverse=True), np.unique(j[e], return_inverse=True)
            c = np.zeros((len(p), len(q)))
            np.maximum.at(c, (r, s), w[e])
            for x, y in zip(*linear_sum_assignment(c, maximize=True)):
                if c[x, y] > 0:
                    mate[p[x]] = q[y]
    return mate


def cochain(a, b, gain, mate, n: int, m: int, rounds: int = 10_000):
    """(u [n], v [m]) ≥ 0 with u_a + v_b ≥ gain on every edge and Σ u + Σ v = the gain of the matching ``mate``: the proof that no combination is
    better. None if there is none, i.e. if ``mate`` is not the best. By relaxation along the residual graph (Bellman and Ford)."""
    a, b, gain = np.asarray(a, np.int64), np.asarray(b, np.int64), np.asarray(gain, float)
    on, v = mate[a] == b, np.zeros(m)
    own = np.zeros(n)  # the gain of the edge that each of the n has
    np.maximum.at(own, a[on], gain[on])
    for _ in range(rounds):  # v rises until no edge is worth more than its two ends; u = own − v of the partner
        u = np.where(mate >= 0, own - np.where(mate >= 0, v[mate], 0.0), 0.0)
        new = v.copy()
        np.maximum.at(new, b, gain - u[a])
        if np.allclose(new, v, rtol=0, atol=1e-12):
            break
        v = new
    else:
        return None
    free = np.ones(m, bool)
    free[mate[mate >= 0]] = False
    return (u, v) if (u >= -1e-9).all() and (v[free] <= 1e-9).all() else None
