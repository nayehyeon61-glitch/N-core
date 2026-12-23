"""Reading the collections of one-day forecasts (scripts/topo/day_frame.py, design.md §65.30)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "topo"))
df = pytest.importorskip("day_frame")

P, M, V, DAYS = 3, 9, 20, (5, 4)


@pytest.fixture()
def collection(tmp_path):
    """Two parts of one collection whose modes are two bases of the same space; the second one has not finished."""
    rng = np.random.default_rng(0)
    deg = np.repeat([0, 1, 2], [1, 3, 5])
    inv = np.linalg.qr(rng.normal(size=(V, M)))[0].T
    turn = np.zeros((M, M))
    for n in range(3):
        s = deg == n
        turn[np.ix_(s, s)] = np.linalg.qr(rng.normal(size=(s.sum(), s.sum())))[0]
    truth = rng.normal(size=(sum(DAYS), 4, P, M))
    taken = rng.normal(size=(sum(DAYS), P, M))
    for k, (basis, days) in enumerate(((inv, slice(0, 5)), (turn @ inv, slice(5, 9)))):
        p = tmp_path / f"p{k}"
        p.mkdir()
        to = np.linalg.pinv(inv @ np.linalg.pinv(basis)) if k else np.eye(M)  # coefficients of the first basis → this one's
        there = lambda c: (c @ np.linalg.inv(to)).astype(np.float32)  # noqa: E731
        fill = np.zeros((2, 4, P, M)) if k else np.zeros((0, 4, P, M))
        np.save(p / "err.npy", np.concatenate([there(truth[days]), fill]).astype(np.float32))
        np.save(p / "balance.npy", np.concatenate([there(taken[days]), fill[:, 0]]).astype(np.float32))
        n = days.stop - days.start
        np.savez(p / "basis.npz", inv=basis, fwd=np.linalg.pinv(basis), deg=deg, dates=np.array([f"2013-01-{i + 1:02d}" for i in range(days.start, days.stop + len(fill))]),
                 rows=json.dumps({"x": [0, P]}), levels=np.arange(2), arg=json.dumps({"world": "w.arg"}))
        json.dump({"done": n}, open(p / "state.json", "w"))
    return str(tmp_path), truth, taken


def test_parts_come_in_one_basis(collection):
    out, truth, taken = collection
    z = df.load(out)
    assert len(z["dates"]) == len(truth) and z["dates"][-1] == "2013-01-09"
    assert np.allclose(z["err"], truth, atol=1e-5)
    assert np.allclose(df.load(out, handed=True)["err"], truth - taken[:, None], atol=1e-5)  # what the core hands out


def test_a_compact_part_reads_like_the_others(collection):
    out, truth, taken = collection
    p = os.path.join(out, "p1")  # the second part in half precision, its rows in units of their own
    unit = {"err": np.array([0.3, 2.0, 40.0], np.float32), "balance": np.array([0.05, 1.0, 7.0], np.float32)}
    for k, u in unit.items():
        np.save(os.path.join(p, f"{k}.npy"), (np.load(os.path.join(p, f"{k}.npy")) / u[:, None]).astype(np.float16))
    np.savez(os.path.join(p, "units.npz"), **unit)
    z = df.load(out)
    assert z["err"].dtype == np.float32 and np.allclose(z["err"], truth, atol=5e-3)
    assert np.allclose(df.load(out, handed=True)["err"], truth - taken[:, None], atol=1e-2)
    assert np.allclose(df.load(out, take=lambda v: v[:, 2])["err"], truth[:, 2], atol=5e-3)


def test_the_yearly_part_is_taken_off_every_day():
    rng = np.random.default_rng(1)
    days = np.arange(1500)
    S = df.rm.season(days)
    C = rng.normal(size=(3, 2, 4))
    x = np.tensordot(S, C, 1) + 0.1 * rng.normal(size=(1500, 2, 4))
    train = days < 1100
    got = df.yearly(y := x.astype(np.float32).copy(), S, train)
    assert np.allclose(got, C, atol=0.02)
    assert np.allclose(y, x - np.tensordot(S, got, 1), atol=1e-5)
