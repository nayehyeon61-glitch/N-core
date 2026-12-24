"""The level of the creation: what is not known of a day has to be created (scripts/topo/day_level.py, design.md §65.48 (9))."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "topo"), os.path.join(ROOT, "scripts")]

import day_level as dl  # noqa: E402

DEG = np.repeat(np.arange(9), 2 * np.arange(9) + 1)


def test_powers_are_mean_squares_by_degree():
    gen, size = np.random.default_rng(0), np.array([[1.0], [3.0]])
    x = gen.normal(size=(5000, 2, len(DEG))) * size * (1 + DEG)
    p = dl.power(x, DEG)
    assert p.shape == (2, 9) and np.allclose(p, size**2 * (1 + np.arange(9)) ** 2, rtol=0.06)
    flat = np.where(np.arange(9) > 0, 2.0, 7.0)[None]
    assert np.allclose(dl.smooth(flat, 2), flat)  # the mean of the sphere is not a neighbour of the waves
    a = np.arange(9.0)[None]
    assert np.allclose(dl.smooth(a, 1)[0, 3], (2 * 5 + 3 * 7 + 4 * 9) / 21) and np.allclose(dl.smooth(a, 1)[0, 8], (7 * 15 + 8 * 17) / 32)


def test_what_is_not_known_is_created():
    need, created = np.full((3, 5), 4.0), np.array([0.0, 1.0, 3.0, 3.0, 100.0]) * np.ones((3, 1))
    known = np.array([0.0, 0.0, 1.0, 5.0, 0.0]) * np.ones((3, 1))
    f = dl.factors(need, known, created)
    assert np.allclose(f, [1.0, 2.0, 1.0, 0.5, 0.5])  # nothing drawn: as it is; and no factor beyond 2 or a half
    on = f[:, 1:3]
    assert np.allclose(known[:, 1:3] + on**2 * created[:, 1:3], need[:, 1:3])


def test_an_ensemble_keeps_what_was_known_and_created():
    from ito_exchange import powers_of
    P, M, gen = 2, len(DEG), torch.Generator().manual_seed(0)
    draw = lambda rows: torch.randn(3, rows, M, generator=gen, dtype=torch.float64)  # noqa: E731
    m = SimpleNamespace(pi=SimpleNamespace(deg=torch.as_tensor(DEG), fwd=torch.eye(M, dtype=torch.float64)), arrival=draw(P), known=draw(2 * P), created=2 * draw(2 * P), needed=draw(P))
    x = powers_of(m)
    by = lambda v: np.stack([dl.power(q.numpy(), DEG) for q in v])  # noqa: E731
    assert x.shape == (3, 3, 2 * P, 9) and np.allclose(x[:, 0], by(m.known), rtol=1e-5) and np.allclose(x[:, 1], by(m.created), rtol=1e-5)
    assert np.allclose(x[:, 2, P:], by(m.needed), rtol=1e-5) and np.allclose(x[:, 2, :P], by(m.arrival + (m.known + m.created)[:, :P]), rtol=1e-5)
    m.known = None
    assert powers_of(m)[:, 0].max() == 0
