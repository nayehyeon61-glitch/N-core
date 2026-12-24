"""The best combination of two sets of pairs (design.md §65.45): the linear programme on the boundary matrix, its whole-numbered optimum, its proof."""
import numpy as np
import pytest
from scipy.optimize import linprog

from ncore.manifold.combination import best, cochain


def graph(rng, n, m, share, whole=False):
    a, b = np.where(rng.random((n, m)) < share)
    gain = rng.integers(-1, 4, len(a)).astype(float) if whole else rng.normal(0.5, 1.0, len(a))
    return a, b, gain


def programme(a, b, gain, n, m):
    """min γ·m + β·b + δ·d over c′ − c = ∂m + b − d with costs that give an edge its gain: every pair costs 10 to be born, 10 to die."""
    E = len(a)
    D = np.zeros((n + m, E + n + m))  # the ends of every move, the deaths, the births
    D[a, np.arange(E)], D[n + b, np.arange(E)] = -1, 1
    D[np.arange(n), E + np.arange(n)] = -1
    D[n + np.arange(m), E + n + np.arange(m)] = 1
    r = linprog(np.r_[20 - gain, np.full(n + m, 10.0)], A_eq=D, b_eq=np.r_[-np.ones(n), np.ones(m)], method="highs-ds")
    return r.x[:E], 10.0 * (n + m) - r.fun


@pytest.mark.parametrize("whole", [False, True])
def test_the_best_matching_is_the_optimum_of_the_programme(whole):
    rng = np.random.default_rng(3)
    for k in range(60):
        n, m = rng.integers(1, 14, 2)
        a, b, gain = graph(rng, n, m, rng.choice([0.1, 0.3, 0.7]), whole)
        if not len(a):
            continue
        x, value = programme(a, b, gain, n, m)
        assert np.abs(x - np.round(x)).max() < 1e-9  # totally unimodular: nothing is asked to be whole
        mate = best(a, b, gain, n, m)
        got = mate[mate >= 0]
        assert len(np.unique(got)) == len(got)  # one pair goes on as one
        table = np.full((n, m), -np.inf)
        table[a, b] = gain
        total = table[np.where(mate >= 0)[0], got].sum()
        assert abs(total - value) < 1e-9
        u, v = cochain(a, b, gain, mate, n, m)
        assert (u >= -1e-9).all() and (v >= 0).all() and (u[a] + v[b] >= gain - 1e-9).all() and abs(u.sum() + v.sum() - total) < 1e-9


def test_a_worse_combination_has_no_proof():
    a, b, gain = np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([1.0, 0.9, 0.8])
    assert best(a, b, gain, 2, 2).tolist() == [1, 0]  # 0.9 + 0.8: the greatest edge alone is not the best combination
    assert cochain(a, b, gain, np.array([0, -1]), 2, 2) is None
    assert cochain(a, b, gain, np.array([-1, -1]), 2, 2) is None


def test_a_large_sparse_graph_is_solved_with_a_proof():
    rng = np.random.default_rng(5)
    n = m = 20_000
    a = np.repeat(np.arange(n), 4)
    b = (a + rng.integers(-3, 4, len(a))) % m
    a, b = np.unique(np.stack([a, b]), axis=1)
    gain = rng.normal(0.3, 1.0, len(a))
    mate = best(a, b, gain, n, m)
    assert cochain(a, b, gain, mate, n, m) is not None
