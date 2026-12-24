"""The nerve of the pairs' combination: where partners lie, and the direction of time in how the combination changes (scripts/topo/pair_nerve.py)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "topo")]
import pair_nerve as pn  # noqa: E402


def test_partners_are_found_among_the_strewn():
    """A third of the pairs have a partner 300 km to the east; three times as many others lie anywhere."""
    rng, n, gate, true = np.random.default_rng(0), 6000, 1500.0, (1 / 3, np.array([300.0, -50.0]), np.diag([120.0, 90.0]) ** 2)
    has = np.where(rng.random(n) < true[0])[0]
    others = rng.poisson(3.0, n)
    x = np.concatenate([true[1] + rng.normal(size=(len(has), 2)) @ np.sqrt(true[2]), gate * np.sqrt(rng.random((others.sum(), 1))) * (lambda t: np.stack([np.cos(t), np.sin(t)], 1))(rng.uniform(0, 2 * np.pi, others.sum()))])
    p, mean, spread = pn.partner(np.r_[has, np.repeat(np.arange(n), others)], x, n, 3.0 / (np.pi * (gate / 1e3) ** 2))
    assert p == pytest.approx(true[0], abs=0.02)
    assert np.allclose(mean, true[1], atol=10)
    assert np.allclose(np.sqrt(np.diag(spread)), np.sqrt(np.diag(true[2]) + 30.0**2), atol=10)


def test_offsets_are_seen_from_the_pole_of_the_hemisphere():
    P = {"lat": np.array([50.0, 52.0, -50.0, -52.0, 50.0]), "lon": np.array([359.0, 1.0, 10.0, 8.0, 0.0]), "t": np.array([3, 3, 3, 3, 4])}
    i, j, x = pn.around(P, np.array([0, 2]), np.array([1, 3, 4]), 500.0)
    assert i.tolist() == [0, 1] and j.tolist() == [0, 1]  # the last one is at another time
    assert np.allclose(np.abs(x), np.abs([[np.deg2rad(2) * pn.RADIUS * np.cos(np.deg2rad(51)), np.deg2rad(2) * pn.RADIUS]] * 2))
    assert (x[:, 1] > 0).all() and x[0, 0] > 0 > x[1, 0]


def test_a_loop_tells_the_direction_of_time_alone():
    """Rates k between the four states of two partners; whatever the numbers of pairs in the states, the loop has the sum of ln k (forward) − ln k (backward)."""
    k = np.array([[0, 0.10, 0, 0.05], [0.30, 0, 0.12, 0], [0, 0.20, 0, 0.25], [0.35, 0, 0.08, 0]])  # none, one, both, two
    order = np.array([0, 1, 3, 2])  # as bits: none 0, one 1, two 2, both 3
    for seed in range(3):
        many = np.random.default_rng(seed).uniform(1e5, 1e6, 4)
        C = np.zeros((4, 4))
        C[np.ix_(order, order)] = many[:, None] * k
        v, e = pn.loop(C, 0, 1)
        assert v == pytest.approx(np.log(0.10 * 0.12 * 0.25 * 0.35 / (0.30 * 0.20 * 0.08 * 0.05)), abs=1e-3)
        assert 0 < e < 0.05
    C, still = np.zeros((4, 4)), many[:, None] * many * 1e-7  # as many there as back
    C[np.ix_(order, order)] = still
    assert abs(pn.loop(C, 0, 1)[0]) < 1e-3


def test_a_partner_that_does_not_matter_drops_out():
    """The loop of two of four partners is that of the two alone, the others summed over."""
    rng = np.random.default_rng(1)
    C = rng.uniform(100, 200, (16, 16))
    has = (np.arange(16)[:, None] >> np.array([1, 3])) & 1
    two = has @ np.array([1, 2])
    small = np.zeros((4, 4))
    np.add.at(small, (two[:, None], two[None]), C)
    assert pn.loop(C, 1, 3)[0] == pytest.approx(pn.loop(small, 0, 1)[0], abs=1e-9)
