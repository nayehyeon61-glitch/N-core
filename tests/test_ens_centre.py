"""The centre / spread split of an ensemble score (design.md §62.20) for every verified variable."""
import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("ens_centre", os.path.join(ROOT, "scripts", "discovery", "ens_centre.py"))
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def _world(n=4, days=10):
    cen = {"z500": np.linspace(100.0, 700.0, days), "t850": np.linspace(1.0, 3.0, days)}
    spr = {"z500": np.linspace(90.0, 780.0, days), "t850": np.linspace(0.5, 2.8, days)}
    v = {"members": n, "rmse_member": {}, "rmse_mean": {}}
    for k in cen:  # member² = centre² + spread², (mean of N)² = centre² + spread² / N
        v["rmse_member"][k] = np.sqrt(cen[k] ** 2 + spr[k] ** 2).tolist()
        v["rmse_mean"][k] = np.sqrt(cen[k] ** 2 + spr[k] ** 2 / n).tolist()
    return v, cen, spr


def test_centre_and_spread_of_every_variable_from_the_totals():
    v, cen, spr = _world()
    out = ec.by_variable(v)
    for k in cen:
        assert np.allclose(out[k]["centre"], cen[k]) and np.allclose(out[k]["spread"], spr[k])
        assert np.allclose(out[k]["spread_over_centre"], spr[k] / cen[k])
    assert ec.by_variable({**v, "members": 1}) == {}  # one run has no spread


def test_feedback_names_the_variables_that_are_not_reliable():
    v, cen, spr = _world()
    o = {"spread_over_centre": (spr["z500"] / cen["z500"]).tolist()}
    text = ec.feedback_text(v, o, [0, 2, 4, 6, 9])
    assert "temperature at 850 hPa day 1: 0.50" in text and "day 10: 0.93" in text
    assert "humidity" not in text  # only what the result holds
