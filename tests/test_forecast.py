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


def test_forecaster_runs_ensemble_worlds_and_returns_their_mean():
    """An ensemble world (M centred members per date) runs every date M times and gives the members' mean."""
    from types import SimpleNamespace

    from ncore.forecast import Forecaster

    N, M, H, W, D = 2, 3, 4, 8, 2

    class Members(torch.nn.Module):  # each member walks off by its own centred offset every day
        pi = SimpleNamespace(noise=1.0, members=M, reset=lambda: None)
        exchange = None

        def forward(self, x, f):
            off = (torch.arange(x["t"].shape[0]) % M - (M - 1) / 2).float()[:, None, None, None]
            return {k: (v + off if v.dim() == 4 else v) for k, v in x.items()}

    fc = Forecaster.__new__(Forecaster)
    fc.L, fc.lat, fc.lon, fc.cosz = 1, np.linspace(-60, 60, H), np.arange(W) * 45.0, (0.0,)
    fc._clim = torch.zeros(365, 6, H, W)
    fc.models, fc.specs = {"ens": Members()}, {"ens": "x", "cl": "clim"}
    g = torch.Generator().manual_seed(0)
    x0 = {v: torch.randn(N, 1, H, W, generator=g) for v in ("u", "v", "t", "z", "q")}
    x0["sp"], x0["t2m"] = torch.randn(N, H, W, generator=g), torch.randn(N, H, W, generator=g)
    t0 = torch.tensor([1514764800.0, 1514851200.0], dtype=torch.float64)
    out = fc.run(x0, t0, D, ensemble=True)
    assert fc.members_of("ens") == M and fc.members_of("cl") == 1
    assert out["ens"].shape == (N, D, 6, H, W) and fc.members_out["ens"].shape == (N, M, D, 6, H, W)
    np.testing.assert_allclose(out["ens"][:, -1, 2], x0["t"][:, 0].numpy(), atol=1e-5)  # centred: mean stays
    spread = fc.members_out["ens"][:, :, -1, 2].std(1)
    assert np.allclose(spread, np.std([-D, 0.0, D]), atol=1e-5)  # members D·offset apart after D days
    out1 = fc.run(x0, t0, D)  # without ensemble the batch is taken as it is
    assert out1["ens"].shape == (N, D, 6, H, W) and not fc.members_out


def test_core_r_and_v6r_world_kwargs():
    """The worlds of design.md §33.8: the pure core with its four changes, and core v6 refitted on it."""
    import os

    from ncore.forecast import CORE_R, core_r, core_v6, core_v6r

    kr, k6, k6r = core_r(), core_v6(4), core_v6r(4)
    assert all(kr[k] == v for k, v in CORE_R.items()) and "pi_field" not in kr and "energy_exchange" not in kr
    assert kr["structure_preserving"] and kr["conservation"] == []
    assert all(k6r[k] == v for k, v in CORE_R.items())
    ex = k6r["energy_exchange"]
    assert ex["c_visc"] == ex["c_ape"] == 0.27 and ex["members"] == 4 and ex["init"] == "zero"
    assert k6r["pi_field"]["members"] == 4 and os.path.exists(k6r["pi_field"]["tables"])
    assert "c_visc" not in k6["energy_exchange"] and "continuous_mesh" not in k6  # core v6 itself is unchanged
