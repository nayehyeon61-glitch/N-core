"""Forecast front end (design.md §19): the Kalman graph blend weights round-trip and favour the better world."""

import numpy as np
import torch

from ncore.forecast import KalmanBlend, day_of_year


def test_kalman_blend_fit_save_load(tmp_path):
    g = np.random.default_rng(0)
    lat = np.linspace(-87.1875, 87.1875, 32)
    N, D, C, H, W = 6, 2, 3, 32, 64
    truth = g.standard_normal((N, D, C, H, W)).astype(np.float32)
    good = truth + 0.1 * g.standard_normal(truth.shape).astype(np.float32)
    bad = truth + 1.0 * g.standard_normal(truth.shape).astype(np.float32)
    kg = KalmanBlend.fit({"good": good, "bad": bad}, truth, lat, vnet=2, ridge=0.0, specs={"good": "core", "bad": "clim"})
    assert kg.S.shape[0] == D and kg.S.shape[-1] == 2
    assert (kg.S[..., 0] > 0.9).all()  # the BLUE puts ~σ_bad²/(σ_good²+σ_bad²) ≈ 0.99 on the good world
    kg.save(tmp_path / "kg.pt")
    kg2 = KalmanBlend.load(tmp_path / "kg.pt")
    assert kg2.names == ["good", "bad"] and kg2.specs == {"good": "core", "bad": "clim"}
    y = kg2({"good": good, "bad": bad})
    assert np.abs(y - truth).mean() < np.abs(good - truth).mean()
    assert torch.equal(kg.S, kg2.S)


def test_day_of_year():
    assert day_of_year(1514764800.0) == 0  # 2018-01-01 00 UTC
    assert day_of_year(1546214400.0) == 364  # 2018-12-31
    assert day_of_year(1483142400.0) == 364  # 2016-12-31 (leap year, capped)
