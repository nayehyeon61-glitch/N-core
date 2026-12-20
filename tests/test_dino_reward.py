"""The Dinosaur environment of the edit model's reinforcement (design.md §63.9). Needs jax, the dinosaur package (or
its checkout on NCORE_DINOSAUR) and the 5.625° daily data; skipped without them."""
import os
import sys

import pytest

DATA = os.environ.get("NCORE_DATA", "data/era5_5p625_daily")
pytest.importorskip("jax")
if os.environ.get("NCORE_DINOSAUR"):
    sys.path.insert(0, os.environ["NCORE_DINOSAUR"])
pytest.importorskip("dinosaur")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "2016", "t.npy")), reason="no ERA5 data")


def test_a_term_is_rewarded_by_what_it_does_to_the_run():
    from ncore.discovery.dino_reward import DinoReward

    R = DinoReward(DATA, n_dates=1, days=1)
    assert (R.base[0] < 1.0).all()  # the bare core beats the climatology after a day
    assert R("Add(Mul(c, T), Mul(c, q))", [1.0, 1.0]) is None  # not one term
    assert R("Mul(c, Mul(T, omega_p))", [0.05]) < 0  # the adiabatic term a second time
    assert R("Mul(c, Exp(T))", [1.0]) == -1.0  # right units are not needed to blow up
    prof = R.term("Mul(cz, Ta)", [0.0] * 5 + [-1e-6] * 8)[1]  # a profile over 13 layers stays one
    assert prof.shape == (13,) and float(prof[0]) == 0.0 and float(prof[-1]) < 0
