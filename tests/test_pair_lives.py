"""What makes a pair be born or die within six hours (scripts/topo/pair_lives.py, design.md §65.44)."""
import datetime as dt
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import board_combinations as bc  # noqa: E402
import pair_lives as pl  # noqa: E402

PLACE = list(pl.PLACES).index


def made(rng, T, H=8, W=64):
    """Two boards six hours apart: a pair lives on in its cell seven times out of ten; kind 3 is born where kind 0 lies two cells west, kind 5 dies
    where kind 1 lies one cell nearer to the pole."""
    now = rng.random((T, 12, H, W)) < 0.03
    later = now & (rng.random(now.shape) < 0.7) | (rng.random(now.shape) < 0.01)
    later[:, 3] |= pl.at(now[:, 0], (0, -2)) & (rng.random(now[:, 0].shape) < 0.5)
    later[:, 5] &= ~(pl.at(now[:, 1], (1, 0)) & (rng.random(now[:, 0].shape) < 0.9))
    return now, later


def test_places_are_seen_from_the_cell():
    x = np.zeros((8, 16), bool)
    x[1, 5] = x[6, 5] = True  # one cell off the last row of either half
    assert np.argwhere(pl.at(x, (0, -2))).tolist() == [[1, 7], [6, 7]]  # the pair is two cells west of these
    assert np.argwhere(pl.at(x, (1, 0))).tolist() == [[2, 5], [5, 5]]  # … nearer to the pole than these
    assert np.argwhere(pl.at(x, (-1, 0))).tolist() == [[0, 5], [7, 5]]
    x[3] = x[4] = True
    assert not pl.at(x, (-1, 0))[3:5].any()  # nothing beyond the equator
    x = np.zeros((4, 8), bool)
    x[0, 0] = True
    assert np.argwhere(pl.near(x)).tolist() == [[0, 0], [0, 1], [0, 7], [1, 0], [1, 1], [1, 7]]


def test_what_bears_and_what_kills_a_pair_is_found():
    rng, w = np.random.default_rng(0), bc.belts(8)["outside"]
    c = [pl.count(*made(rng, 300), w) for _ in range(6)]
    rate, f, e = pl.factors(np.stack([v["born"] for v in c]))
    assert rate[3] > 1.5 * rate[4] and f[3, 0, PLACE("2 W")] > 10
    f[3, 0, PLACE("2 W")] = 1
    free = ~np.eye(12, dtype=bool)  # a kind beside itself is excluded by what "born" means
    assert (np.abs(np.log(f)) < 5 * np.maximum(e, 0.03))[free].mean() > 0.99
    rate, f, e = pl.factors(np.stack([v["died"] for v in c]))
    assert f[5, 1, PLACE("poleward")] > 2 and abs(np.log(f[5, 1, PLACE("equatorward")])) < 0.3
    none = (1 - 0.03 * 0.7) * 0.99  # a cell has no pair six hours later
    assert np.allclose(np.delete(rate, (3, 5)), 0.3 * 0.99 * none ** 8, atol=0.015)


def test_a_forecast_is_held_against_nature(tmp_path, monkeypatch, capsys):
    """One forecast is nature itself, in the other pairs are thrown anew every six hours."""
    rng, H, W = np.random.default_rng(1), 8, 64
    for y in (2001, 2002):
        x, z = np.zeros((12, H, W)), np.zeros((365 * 4, 6, 2, H, W), np.float16)
        for t in range(len(z)):
            new = (rng.random(x.shape) < 0.02) | (np.roll(np.roll(x, 5, 0), 2, -1) > 0) & (rng.random(x.shape) < 0.3)  # every kind bears another two cells east
            x = np.where((x > 0) & (rng.random(x.shape) < 0.6), x, new * (1 + rng.random(x.shape)))
            z[t] = np.expm1(x).reshape(6, 2, H, W)
        np.save(tmp_path / f"{y}.npy", z)
    dates = [dt.date(2002, m, 5) for m in range(1, 12)]
    first = [(d - dt.date(2002, 1, 1)).days * 4 + 4 for d in dates]  # 00 UTC of the next day
    f = np.stack([np.log1p(z[i: i + 20].astype(np.float32)).reshape(5, 4, 12, H, W) for i in first])[:, None]
    thrown = f.reshape(-1, 12, H * W)
    thrown = np.stack([v[:, rng.permutation(H * W)] for v in thrown]).reshape(f.shape)
    for name, q in (("same", f), ("thrown", thrown)):
        os.makedirs(tmp_path / name)
        np.save(tmp_path / name / "w.hours.npy", q)
        json.dump({"meta": {"dates": [str(d) for d in dates]}}, open(tmp_path / name / "result.json", "w"))
        monkeypatch.setattr(sys, "argv", ["pair_lives.py", f"{tmp_path / name}:w", "--board", str(tmp_path), "--train", "2001", "--out", str(tmp_path / f"{name}.json")])
        pl.main()
    said = capsys.readouterr().out
    assert "is born where none was near" in said
    same, thrown = (json.load(open(tmp_path / f"{n}.json")) for n in ("same", "thrown"))
    for k in ("tropics, born", "outside, died"):
        nature = np.array(same["nature on these days"][k]["rate"])
        assert np.allclose(same["w"][k]["rate"], nature, rtol=1e-3) and np.allclose(nature, same["nature"][k]["rate"], rtol=0.35)
    assert same["w"]["outside, born"]["correlation"] > 0.5 > abs(thrown["w"]["outside, born"]["correlation"])
    assert same["w"]["outside, born"]["slope"] == pytest.approx(1, abs=0.25)
    assert np.mean(thrown["w"]["outside, died"]["rate"]) > 1.2 * np.mean(same["w"]["outside, died"]["rate"])
