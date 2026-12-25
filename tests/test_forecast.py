"""Forecast front end (design.md §19): the Kalman graph blend weights round-trip and favour the better world."""

import numpy as np
import pytest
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


def test_core_l_world_kwargs():
    """The long-range worlds of design.md §34: boundary conditions and the 17 layers on the core of §33.8."""
    import numpy as np

    from ncore.dynamics.sigma import DEFAULT_BOUNDARIES
    from ncore.forecast import CORE_R, LONG_RANGE_COLUMN, SIGMA_17, core_l, core_r

    kr, kl, kl17, kr17 = core_r(), core_l(), core_l(17), core_l(17, conditions=False)
    for k in (kl, kl17, kr17):
        assert all(k[key] == v for key, v in CORE_R.items()) and "pi_field" not in k and "energy_exchange" not in k
    assert all(kl["column_physics"][key] == v for key, v in LONG_RANGE_COLUMN.items())
    assert kl["column_physics"]["newtonian_ref"] == "climatology" and "sigma_boundaries" not in kl
    adj = {"dry_adjustment": True}  # the 17 layers carry the dry convective adjustment, the 13 layers do not
    assert kl17["sigma_boundaries"] == SIGMA_17 and kl17["column_physics"] == {**kl["column_physics"], **adj}
    assert kr17["column_physics"] == {**kr["column_physics"], **adj} and "hs_lat_power" not in kr17["column_physics"]
    assert "dry_adjustment" not in kl["column_physics"] and "dry_adjustment" not in kr["column_physics"]
    b13, b17 = np.asarray(DEFAULT_BOUNDARIES, dtype=float), np.asarray(SIGMA_17)
    assert len(b17) == 18 and set(np.round(b13, 6)) <= set(np.round(b17, 6))  # a refinement of the 13 layers
    new = sorted(set(np.round(b17, 6)) - set(np.round(b13, 6)))
    assert new == [0.1, 0.15, 0.2, 0.25]  # the four layers between 75 and 275 hPa, split in two
    assert "sigma_boundaries" not in kr and "top_relax_days" not in kr["column_physics"]  # the core of §33.8 is unchanged
    try:
        core_l(18)
    except ValueError:
        pass
    else:
        raise AssertionError("core_l(18) should be refused")


def test_core_v6l17_world_kwargs():
    """Core v6 refitted on corel17 (design.md §34.9): the 17-layer long-range core + Itô exchange + its own Π law."""
    import os

    from ncore.forecast import core_l, core_v6l17, core_v6r

    k, kl17, k6r = core_v6l17(4), core_l(17), core_v6r(4)
    assert all(k[key] == v for key, v in kl17.items())  # the core is corel17 unchanged
    ex = k["energy_exchange"]
    assert ex["c_visc"] == ex["c_ape"] == 0.28 and ex["members"] == 4 and ex["init"] == "zero"
    assert k["pi_field"]["members"] == 4 and os.path.exists(k["pi_field"]["tables"])
    assert k["pi_field"]["tables"] != k6r["pi_field"]["tables"] and "sigma_boundaries" not in k6r


def test_a_start_brings_the_six_hours_before_it(tmp_path):
    """For a panel 1 that reads them: the change since the analysis six hours earlier in its own units and a map of ones; nothing but zeros where there is none."""
    from ncore.forecast import Forecaster, six_hours_before
    assert six_hours_before("data/era5_5p625_18utc_calm/") == "data/era5_5p625_12utc_calm"
    for bad in ("data/daily", "data/era5_00utc"):
        with pytest.raises(ValueError):
            six_hours_before(bad)
    rng, now, was = np.random.default_rng(0), tmp_path / "x_18utc", tmp_path / "x_12utc"
    maps = {(d, y, v): rng.normal(size=(365, 2, 4, 8) if v in "uvtqz" else (365, 4, 8)).astype(np.float32) for d in (now, was) for y in (2001, 2002) for v in ("u", "v", "t", "q", "z", "sp", "t2m")}
    for (d, y, v), x in maps.items():
        if (d, y) != (was, 2002):
            (d / str(y)).mkdir(parents=True, exist_ok=True)
            np.save(d / str(y) / f"{v}.npy", x)
    np.savez(now / "static.npz", lat=np.arange(4), lon=np.arange(8), levels=[500, 850], geopotential_at_surface=np.zeros((4, 8)), land_sea_mask=np.zeros((4, 8)))
    (now / "meta.json").write_text('{"step_hours": 24}')
    fc = Forecaster.__new__(Forecaster)
    fc.L, fc.lat, fc.lon, fc.starts, fc.before = 2, np.arange(4), np.arange(8), str(now), None
    dates = ["2001-02-01", "2002-01-01"]
    plain, t = fc.initial_state(dates)
    fc.before = six_hours_before(fc.starts)
    x, s = fc.initial_state(dates)
    assert "earlier" not in plain and torch.equal(s, t) and all(torch.equal(x[k], v) for k, v in plain.items())
    want = np.concatenate([(maps[now, 2001, v][31] - maps[was, 2001, v][31]).reshape(-1, 4, 8) for v in ("u", "v", "t", "q", "z", "sp")] + [np.ones((1, 4, 8))])
    assert x["earlier"].shape == (2, 12, 4, 8) and np.allclose(x["earlier"][0], want, atol=1e-6) and not x["earlier"][1].any()
