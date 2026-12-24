"""Panel 1 from units of years on the disk (scripts/topo/day_units.py, design.md §65.41)."""
import argparse
import datetime as dt
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import day_end as de  # noqa: E402
import day_units as du  # noqa: E402
from ncore.stochastic.panel import start_signs  # noqa: E402


def test_the_files_of_several_units_are_read_as_one(tmp_path):
    x = np.random.default_rng(0).normal(size=(50, 2, 3)).astype(np.float16)
    for k, (i, j) in enumerate(((0, 20), (20, 21), (21, 50))):
        np.save(tmp_path / f"{k}.npy", x[i:j])
    f = du.Files([tmp_path / f"{k}.npy" for k in range(3)])
    i = np.random.default_rng(1).permutation(50)[:30]
    assert f.shape == x.shape and len(f) == 50 and np.array_equal(f[i], x[i]) and np.array_equal(f[[20, 20]], x[[20, 20]])


def test_a_network_is_fitted_from_units(tmp_path, monkeypatch):
    """The days of two units show the network half of what it is asked for: it leaves less than all of it on days of other years, and its
    file is one that ``day_end.predict`` and the core can read, marked with the years it has seen."""
    rng, lat, lon, P = np.random.default_rng(0), -90 + 180 * (np.arange(8) + 0.5) / 8, 360.0 * np.arange(16) / 16, 4
    deg = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
    aw = np.repeat(np.cos(np.deg2rad(lat)), 16)
    aw /= aw.sum()
    q = np.linalg.qr(np.concatenate([np.ones((128, 1)), rng.normal(size=(128, 8))], 1) * np.sqrt(aw)[:, None])[0]  # modes orthonormal with the areas
    ref = {"P": P, "M": 9, "rows": {"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3], "q": [3, 4]}, "deg": deg, "size": np.ones(2 * P), "area": 1.0, "lat": lat, "lon": lon,
           "to_grid": (q / np.sqrt(aw)[:, None]).T.astype(np.float32), "to_modes": (q * np.sqrt(aw)[:, None]).astype(np.float32), "cells_to_grid": np.eye(128), "xyz": np.zeros((128, 3)),
           "st": {"land_sea_mask": np.zeros((8, 16)), "geopotential_at_surface": np.zeros((8, 16)), "lat": lat}, "levels": [500], "keep": {}, "left": "f", "collection": "c", "train": [2009]}
    os.makedirs(tmp_path / "all")
    for unit, year, T in (("u1", 2001, 96), ("u2", 2002, 96), ("held", 2009, 32), ("2017", 2017, 32)):
        known, new = rng.normal(size=(2, T, 2 * P, 9)) / 3 * (deg > 0)
        X = rng.normal(size=(T, len(start_signs()) + 2 * P, 8, 16)).astype(np.float16)
        X[:, -2 * P:] = (known @ ref["to_grid"]).reshape(T, 2 * P, 8, 16)
        os.makedirs(tmp_path / unit)
        w = ((known + new) / 2**0.5).astype(np.float32)
        np.save(tmp_path / unit / "X.npy", X)
        np.save(tmp_path / unit / "target.npy", (w @ ref["to_grid"]).astype(np.float16))
        np.savez(tmp_path / unit / "days.npz", dates=np.array([(dt.date(year, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(T)]))
        if unit == "u1":
            monkeypatch.setattr(de, "height", lambda a, D: (np.array([0.0, 1.0, 1.0, 0.0]), 1.0))
            D = types.SimpleNamespace(**{k: ref[k] for k in du.KEPT}, w=w, train=np.ones(T, bool))
            ref["counts"] = {k: de.Counted(None, D, s).on_grid(D, torch.ones(2 * P), w @ ref["to_grid"]) for k, s in de.COUNTS.items()}
    torch.save(ref, tmp_path / "reference.pt")
    a = argparse.Namespace(units=["u1", "u2"], units_dir=str(tmp_path), out_dir=str(tmp_path), year=2017, name="n", width=16, blocks=1, drop=0.0, epochs=12, batch=16, lr=4e-3,
                           decay=0.0, full=True, precision=0.5, counts="scores", seed=0)
    du.fit(a)
    ck = torch.load(tmp_path / "n.pt", weights_only=False)
    assert ck["only"] == [2001, 2002] and ck["train"] == [2009] and ck["left"] == "f"
    X, t = (np.load(tmp_path / "2017" / f"{k}.npy") for k in ("X", "target"))
    D = types.SimpleNamespace(**{k: ref[k] for k in du.KEPT}, st=ref["st"], doy=np.arange(32))
    N = de.Net(D, X, ck["width"], ck["blocks"], 0.0, state=ck["state"])
    N.net.eval()
    with torch.no_grad():
        m = N.ask(np.arange(32))[0]  # on the modes
    left = float(ref["counts"]["rows"].square("rows", torch.from_numpy(t.astype(np.float32)) - m @ torch.tensor(ref["to_grid"])).mean())
    assert 0.45 < left < 0.9  # a half of it is noise that nobody knows
