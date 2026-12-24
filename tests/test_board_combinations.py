"""The combination of the refined pairs and what it turns into (scripts/topo/board_combinations.py, design.md §65.39)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import board_combinations as bc  # noqa: E402


def test_what_goes_together_and_what_follows_is_found():
    """Kind 7 sits where kind 0 is; kind 3 comes up two cells farther east a day after kind 0; everything else is chance."""
    rng, w = np.random.default_rng(0), bc.belts(8)["outside"]
    z = (rng.random((400, 12, 8, 64)) < 0.1).astype(np.float32)
    z[:, 7] = np.where(rng.random(z[:, 7].shape) < 0.5, z[:, 0], z[:, 7])
    z[1:, 3] = np.where(rng.random(z[1:, 3].shape) < 0.5, np.roll(z[:-1, 0], 2, -1), z[1:, 3])
    together, follows = bc.law(z[:-1], z[1:], w)
    i, j = np.triu_indices(12, 1)
    assert (i[np.argmax(together)], j[np.argmax(together)]) == (0, 7) and abs(together.max() - 0.5) < 0.03
    p, q, s = np.unravel_index(follows.argmax(), follows.shape)
    assert (p, q, bc.EAST[s]) == (0, 3, 2) and abs(follows.max() - 0.5) < 0.03
    follows[0, 3, s] = follows[7, 3, s] = 0  # kind 7 is where kind 0 was, so kind 3 follows it too
    assert np.abs(follows).max() < 0.05
    slope, same = bc.beside(0.8 * follows, follows)
    assert abs(slope - 0.8) < 1e-5 and same > 0.9999


def test_the_correlation_is_the_usual_one_weighted_by_the_area():
    rng, w = np.random.default_rng(1), bc.belts(8)["tropics"]
    x, y = ((rng.random((5, 12, 8, 16)) < 0.3).astype(np.float32) for _ in range(2))
    c = bc.correlation(x, y, w, (3,))[2, 9, 0]
    a, b, k = x[:, 2].ravel(), np.roll(y[:, 9], -3, -1).ravel(), np.broadcast_to(w[:, None], (5, 8, 16)).ravel()
    a, b = a - np.average(a, weights=k), b - np.average(b, weights=k)
    assert abs(c - (k * a * b).sum() / np.sqrt((k * a * a).sum() * (k * b * b).sum())) < 1e-5


def test_cyclones_are_one_kind_on_both_halves():
    z = np.zeros((1, 12, 4, 2), np.float32)
    z[0, 1, 0], z[0, 0, 3], z[0, 7, 0] = 2, 2, 5  # a low of the vorticity in the south, a high in the north; a low of the temperature stays one
    k = bc.as_kinds(z)
    assert (k[0, 0, [0, 3]] == 2).all() and (k[0, 1] == 0).all() and (k[0, 7, 0] == 5).all()
    assert (z[0, 1, 0] == 2).all()  # what was read is left as it was
