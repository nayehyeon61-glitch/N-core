"""Scores of the state at whole days after the start (scripts/topo/day_ends.py)."""
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_ends as de  # noqa: E402


def test_scores_are_those_of_the_definition():
    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(3, 4, 6, 8)), rng.normal(size=(3, 6, 8)), np.linspace(0.5, 1.5, 6)[:, None]
    mean, member, spread, crps = de.scores(x, y, w)
    a = lambda v: (v * w).mean()  # noqa: E731
    assert np.isclose(mean**2, a((x.mean(1) - y) ** 2)) and np.isclose(member**2, np.mean([a((x[:, i] - y) ** 2) for i in range(4)]))
    assert np.isclose(spread**2, a(x.var(1, ddof=1)))
    pairs = np.mean([np.abs(x[:, i] - x[:, j]) for i in range(4) for j in range(4) if i != j], 0)
    assert np.isclose(crps, a(np.abs(x - y[:, None]).mean(1) - 0.5 * pairs))


def test_the_analysis_is_the_start_of_that_day(tmp_path):
    z = np.arange(365 * 2 * 2 * 3, dtype=np.float32).reshape(365, 2, 2, 3)
    os.makedirs(tmp_path / "2017")
    np.save(tmp_path / "2017" / "z.npy", z)
    y = de.analysis(str(tmp_path), "z500", [dt.date(2017, 1, 1), dt.date(2017, 1, 3)], [250, 500])
    assert (y == z[[0, 2], 1]).all()
