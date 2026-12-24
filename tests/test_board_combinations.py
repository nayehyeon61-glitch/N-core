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


def test_what_lies_around_is_found_on_both_halves():
    """Kind 4 stands two cells east of kind 1, kind 9 one cell nearer to the pole than kind 2."""
    rng, H = np.random.default_rng(2), 8
    z = (rng.random((400, 12, H, 64)) < 0.1).astype(np.float32)
    z[:, 4] = np.where(rng.random(z[:, 4].shape) < 0.5, np.roll(z[:, 1], 2, -1), z[:, 4])
    nearer = np.concatenate([z[:, 2, 1: H // 2], z[:, 5, :2], z[:, 2, H // 2: -1]], 1)  # of the equator's two rows none
    z[:, 9] = np.where(rng.random(nearer.shape) < 0.5, nearer, z[:, 9])
    for belt in ("tropics", "outside"):
        c = bc.around(z, bc.belts(H)[belt])
        assert abs(c[1, 4, 1] - 0.5) < 0.05 and abs(c[2, 9, 2] - 0.5) < 0.05
        c[1, 4, 1] = c[2, 9, 2] = 0
        assert np.abs(c).max() < 0.05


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


def test_a_forecast_in_steps_of_six_hours_is_read_beside_nature(tmp_path, monkeypatch, capsys):
    """Boards on which a pair lives on for six hours seven times out of ten and goes one cell east: one member is nature itself, the other one has nature's
    boards of another time. The first holds, bears and binds them as nature does and knows where they are."""
    import datetime as dt
    import json

    import board_hours as bh
    rng, H, W = np.random.default_rng(0), 8, 64
    for y in (2001, 2002):
        z = np.zeros((365 * 4, 6, 2, H, W), np.float16)
        pairs = lambda: (rng.random((12, H, W)) < 0.2) * (1 + rng.random((12, H, W)))  # noqa: E731
        x = pairs()
        for t in range(len(z)):
            x = np.where(rng.random(x.shape) < 0.7, np.roll(x, 1, -1), pairs())
            z[t] = np.expm1(x).reshape(6, 2, H, W)
        np.save(tmp_path / f"{y}.npy", z)
    dates = [dt.date(2002, m, 5) for m in range(1, 12)]
    at = lambda d, s: (d - dt.date(2002, 1, 1)).days * 4 + 3 + s  # noqa: E731
    f = np.stack([[np.log1p(z[at(d, 1 + late): at(d, 13 + late)].astype(np.float32).reshape(12, 12, H, W)) for late in (0, 40)] for d in dates])
    for name, q in (("same", f[:, :1]), ("other", f[:, 1:])):
        os.makedirs(tmp_path / name)
        np.save(tmp_path / name / "w.hours.npy", q.reshape(len(dates), 1, 3, 4, 12, H, W))
        json.dump({"meta": {"dates": [str(d) for d in dates]}}, open(tmp_path / name / "result.json", "w"))
        monkeypatch.setattr(sys, "argv", ["board_hours.py", f"{tmp_path / name}:w", "--board", str(tmp_path), "--train", "2001"])
        bh.main()
    capsys.readouterr()
    same, other = (json.load(open(tmp_path / n / "w_hours.json")) for n in ("same", "other"))
    assert np.allclose(same["placed"], 1, atol=1e-3) and np.abs(np.mean(other["placed"])) < 0.05
    for r in (same, other):
        nature, own = (np.array(v, float) for v in r["born"])
        born = np.nanmean(own, (0, 2))  # nothing stays in its cell, so a deep pair is new after any time
        assert np.allclose(born, np.nanmean(nature, (0, 2)), atol=0.03) and (born > 0.9).all() and np.isnan(own[0, 1]).all()
        assert abs(r["bound"]["days 2–3, outside"]["6 h later"][0] - 1) < 0.05 and r["bound"]["days 1–1, tropics"]["6 h later"][1] > 0.95
        assert set(r["bound"]["days 2–3, outside"]) == {"together", "6 h later", "24 h later", "around"}
    assert np.allclose(same["born"][0][5], same["born"][1][5])
    numbers = np.load(tmp_path / "same" / "w_law.npz")
    assert numbers["outside, nature, together"].shape == (66,) and numbers["outside, days 2–3, around"].shape == (12, 12, 3)
