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


def test_the_later_days_go_on_from_the_first():
    n = np.arange(9)
    need, drawn = np.where(n > 0, 100.0 / (1 + n), 0.0)[None], np.where(n > 0, 60.0 / (1 + n) * np.array([1, 4, 2, 1, 1, 1, 1, 1, 1]), 0.0)[None]  # too much at the largest scales
    old = {"need": need, "known": 0.4 * need, "drawn": drawn, "first": dl.factors(need, 0.4 * need, drawn)}
    assert np.allclose(old["first"][0, 1:4], [0.5, 0.5**0.5, 1.0])
    same = dl.goes_on(old, 0.4 * need, drawn, 2)
    assert np.allclose(same[0, 1:], old["first"][0, 1:]) and same[0, 0] == 1.0
    # half of the knowledge gone: .8 instead of .6 of the need is to be created, by a law that gives a tenth more
    f = dl.goes_on(old, 0.2 * need, 1.1 * drawn, 2)
    assert np.allclose((f / same)[0, 3:] ** 2, 0.8 / 0.6 / 1.1, rtol=0.02)


def test_a_flow_is_right_about_the_first_day_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "ROOT", str(tmp_path))
    monkeypatch.setattr(dl.du, "common", lambda a: {"P": 1, "rows": {"zeta": (0, 1)}})
    os.makedirs(tmp_path / "runs/topo/day_operator")
    n = np.arange(9)
    need = np.where(n > 0, 100.0 / (1 + n), 0.0) * np.ones((2, 1))  # one row of the day's end, one of its mean
    old = {"need": need, "known": 0.6 * need, "drawn": 0.2 * need, "first": np.full((2, 9), 2**0.5), "later": need}
    torch.save({k: torch.as_tensor(v).float() for k, v in old.items()}, tmp_path / "runs/topo/day_operator/m.level.pt")
    x = np.zeros((2, 4, 3, 3, 2, 9), np.float32)  # [dates, members, days, known | created | state, rows, degrees]
    x[:, :, 0, 0], x[:, :, 1:, 0], x[:, :, :, 1] = 0.5 * need, 0.3 * need, 0.4 * need
    np.save(tmp_path / "powers.npy", x)
    a = SimpleNamespace(mode="later", name="m", powers=["powers.npy"], used=None, begin=[2, 3], half=2, matched=True)
    monkeypatch.chdir(tmp_path)
    dl.later(a)
    t = {k: v.numpy() for k, v in torch.load(tmp_path / "runs/topo/day_operator/m.level.pt", weights_only=False).items()}
    assert (t["first"][0] == 1).all() and np.allclose(t["first"][1], 2**0.5) and t["later"].shape == (2, 2, 9)
    assert np.allclose(t["later"][:, 0, 1:] ** 2, 0.7 / 0.5, rtol=1e-3)  # against the forecasts' own first day
    assert np.allclose(t["later"][:, 1, 1:] ** 2, 0.7 / 0.4, rtol=1e-3)  # against nature's days: 2 · (.7 / .4) / (.4 / .2)


def test_an_ensemble_keeps_what_was_known_and_created():
    from ito_exchange import powers_of, states_of
    P, M, gen = 2, len(DEG), torch.Generator().manual_seed(0)
    draw = lambda rows: torch.randn(3, rows, M, generator=gen, dtype=torch.float64)  # noqa: E731
    m = SimpleNamespace(pi=SimpleNamespace(deg=torch.as_tensor(DEG), fwd=torch.eye(M, dtype=torch.float64)), arrival=draw(P), known=draw(2 * P), created=2 * draw(2 * P), needed=draw(P),
                        returned=None)
    x = powers_of(m)
    by = lambda v: np.stack([dl.power(q.numpy(), DEG) for q in v])  # noqa: E731
    assert x.shape == (3, 3, 2 * P, 9) and np.allclose(x[:, 0], by(m.known), rtol=1e-5) and np.allclose(x[:, 1], by(m.created), rtol=1e-5)
    assert np.allclose(x[:, 2, P:], by(m.needed), rtol=1e-5) and np.allclose(x[:, 2, :P], by(m.arrival + (m.known + m.created)[:, :P]), rtol=1e-5)
    end = m.arrival + (m.known + m.created)[:, :P]
    assert np.allclose(states_of(m), torch.stack([end, end], 1).numpy(), rtol=1e-6)
    m.returned = draw(2 * P)  # what a radial law of the attractor takes
    assert np.allclose(states_of(m), torch.stack([end, end + m.returned[:, :P]], 1).numpy(), rtol=1e-5) and np.allclose(powers_of(m)[:, 2, :P], by(end + m.returned[:, :P]), rtol=1e-5)
    m.known = None
    assert powers_of(m)[:, 0].max() == 0
