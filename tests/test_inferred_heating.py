"""Panel 1's inferred heating as a forcing of the σ core (design.md §65.29)."""
import math
import types

import numpy as np
import pytest
import torch

from ncore.dynamics.moisture import LATENT_HEAT
from ncore.dynamics.primitive import CP_DRY, GRAVITY
from ncore.dynamics.sigma_dual import SigmaDualState
from ncore.physics.inferred_heating import HEAT_LEVELS, InferredHeating, Net, heat_channels, seasonal_eval

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
LAT = np.linspace(-87.1875, 87.1875, 32)
LON = np.arange(64) * 5.625
L, V, E, B = 13, 162, 480, 3


def _file(tmp_path, seed=0):
    torch.manual_seed(seed)
    net = Net(40, 4, 8)
    clim = np.zeros((3, 2, 32, 64), np.float32)
    clim[0, 0] = 80.0
    path = tmp_path / "heating_net.pt"
    torch.save({"state": net.state_dict(), "mu": np.zeros((1, 40, 1, 1), np.float32), "sd": np.ones((1, 40, 1, 1), np.float32),
                "scale": np.array([100.0, 15.0], np.float32).reshape(1, 2, 1, 1), "clim": clim, "levels": HEAT_LEVELS,
                "width": 8, "train": [2015], "land": np.zeros((32, 64), np.float32),
                "height_km": np.zeros((32, 64), np.float32), "lat": LAT, "lon": LON}, path)
    return str(path)


def _world(seed=0):
    g = torch.Generator().manual_seed(seed)
    edges = torch.linspace(0, 1, L + 1)
    core = types.SimpleNamespace(sigma=0.5 * (edges[1:] + edges[:-1]), dsigma=edges[1:] - edges[:-1])
    lat_v = torch.asin(torch.rand(V, generator=g) * 2 - 1).numpy()
    lon_v = (torch.rand(V, generator=g) * 2 * math.pi).numpy()
    x = {"u": 10 * torch.randn(B, L, 32, 64, generator=g), "v": 10 * torch.randn(B, L, 32, 64, generator=g),
         "t": 250 + 20 * torch.rand(B, L, 32, 64, generator=g), "q": 5e-3 * torch.rand(B, L, 32, 64, generator=g),
         "z": 5e4 * torch.rand(B, L, 32, 64, generator=g), "sp": 1e5 - 2e3 * torch.rand(B, 32, 64, generator=g),
         "t2m": 280 + 10 * torch.rand(B, 32, 64, generator=g)}
    s0 = SigmaDualState(torch.zeros(B, L, E), 260 + 10 * torch.rand(B, L, V, generator=g),
                        1e-3 + 8e-3 * torch.rand(B, L, V, generator=g), math.log(1e5) + 0.02 * torch.randn(B, V, generator=g))
    return core, lat_v, lon_v, x, s0


def _size(ih, x, doy, wm2):
    """Rescale the (random) network so that its largest anomaly is ``wm2`` W/m²."""
    ih.scale.mul_(wm2 / float(ih.infer(x, doy)[0].abs().max()))


def test_column_budgets(tmp_path):
    """The temperature rate carries the two heatings and the vapour rate the rain of the latent one."""
    core, lat_v, lon_v, x, s0 = _world()
    for sink in ("q", "q deep"):
        ih = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), sink=sink)
        doy = torch.tensor([10, 100, 300])
        _size(ih, x, doy, 50.0)  # a heating no layer's vapour runs out under
        out = ih(x, s0, doy)
        ps, ds = torch.exp(s0.lnps.double()), core.dsigma.double()
        q = ih.last["applied"].double()  # [B, 2, V] W/m²
        heat = (out.temp.double() * ds[None, :, None]).sum(1) * CP_DRY * ps / GRAVITY
        assert torch.allclose(heat, q.sum(1), rtol=1e-4, atol=1e-6)
        rain = -(out.q.double() * ds[None, :, None]).sum(1) * ps / GRAVITY * LATENT_HEAT
        assert torch.allclose(rain, q[:, 0], rtol=1e-4, atol=1e-6)
        assert float(out.u.abs().max()) == 0 and float(out.lnps.abs().max()) == 0
        assert float(q.abs().max()) > 0


def test_sink_is_capped_and_can_be_left_out(tmp_path):
    core, lat_v, lon_v, x, s0 = _world(1)
    ih = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), sink="q deep")
    _size(ih, x, torch.tensor([0, 1, 2]), 1e6)  # a rain no column can give
    out = ih(x, s0, torch.tensor([0, 1, 2]))
    assert float((out.q.double() * 86400.0 + 0.9 * s0.q.double()).abs().min()) < 1e-9  # the cap is reached somewhere
    assert float((out.q.double() * 86400.0 + 0.9 * s0.q.double().clamp_min(0)).min()) > -1e-9
    dry = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), sink=None)
    assert float(dry(x, s0, torch.tensor([0, 1, 2])).q.abs().max()) == 0
    with pytest.raises(ValueError):
        InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), sink="all")


def test_factors_and_min_degree(tmp_path):
    core, lat_v, lon_v, x, s0 = _world(2)
    doy = torch.tensor([5, 6, 7])
    off = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), latent=0.0, sensible=0.0)
    out = off(x, s0, doy)
    assert float(out.temp.abs().max()) == 0 and float(out.q.abs().max()) == 0
    # with an orthonormal basis of the cells and every degree kept, min_degree changes nothing; dropping all degrees
    # leaves the vapour sink (the rain still falls) and no heating
    basis = torch.linalg.qr(torch.randn(V, V, generator=torch.Generator().manual_seed(3)))[0]
    full = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path))
    ref = full(x, s0, doy)
    for deg, same in ((torch.full((V,), 9), True), (torch.zeros(V, dtype=torch.long), False)):
        ih = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), min_degree=6)
        ih.set_modes(basis, basis.T, deg)
        out = ih(x, s0, doy)
        assert torch.allclose(out.q, ref.q)
        size = float(ref.temp.abs().max())
        assert size > 0
        if same:
            assert float((out.temp - ref.temp).abs().max()) < 1e-4 * size
        else:
            assert float(out.temp.abs().max()) < 1e-6 * size


def test_random_part(tmp_path):
    """spread > 0: a per-row field of unit variance times the network's spread; silent and reset as documented."""
    core, lat_v, lon_v, x, s0 = _world(4)
    doy = torch.tensor([5, 6, 7])
    basis = torch.linalg.qr(torch.randn(V, V, generator=torch.Generator().manual_seed(5)))[0]
    deg = torch.arange(V) % 20
    mk = lambda **kw: InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path), **kw)  # noqa: E731
    mean = mk()(x, s0, doy).temp
    ih = mk(spread=1.0, seed=7)
    with pytest.raises(ValueError):
        ih(x, s0, doy)  # needs the harmonics
    ih.set_modes(basis, basis.T, deg)
    a = ih(x, s0, doy).temp
    assert not torch.allclose(a, mean)
    ih.reset()
    assert torch.allclose(ih(x, s0, doy).temp, a)  # the same seed after a reset: the same field
    b = ih(x, s0, doy).temp  # the next day remembers part of it
    assert not torch.allclose(a, b)
    ih.silent = True
    assert torch.allclose(ih(x, s0, doy).temp, mean)
    # K members of one initial state: their random parts sum to zero, so the mean heating of the group is the mean
    cen = mk(spread=1.0, members=3, seed=7)
    cen.set_modes(basis, basis.T, deg)
    same = {k: v[:1].expand_as(v).clone() for k, v in x.items()}
    s_same = SigmaDualState(s0.u[:1].expand_as(s0.u).clone(), s0.temp[:1].expand_as(s0.temp).clone(),
                            s0.q[:1].expand_as(s0.q).clone(), s0.lnps[:1].expand_as(s0.lnps).clone())
    got = cen(same, s_same, doy[:1].expand(3)).temp
    ref = mk()(same, s_same, doy[:1].expand(3)).temp
    assert float((got - ref).abs().max()) > 1e-3 * float(ref.abs().max())
    assert float((got.mean(0) - ref[0]).abs().max()) < 1e-4 * float(ref.abs().max())
    odd = mk(spread=1.0, members=2, seed=7)
    odd.set_modes(basis, basis.T, deg)
    with pytest.raises(ValueError, match="whole groups"):
        odd(x, s0, doy)  # three rows are not whole groups of two members


def test_grid_to_cells_and_channels(tmp_path):
    core, lat_v, lon_v, x, s0 = _world(6)
    ih = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, _file(tmp_path))
    const = torch.full((2, 32, 64), 3.5)
    assert torch.allclose(ih.to_cells(const), torch.full((2, V), 3.5))
    f = torch.as_tensor(np.sin(np.deg2rad(LON)))[None, :].expand(32, 64).float()  # periodic in longitude
    got = ih.to_cells(f)
    assert float((got - torch.as_tensor(np.sin(lon_v)).float()).abs().max()) < 5e-3
    ch = heat_channels(x, LEVELS, LAT, ih.land, ih.height, torch.tensor([0, 100, 200]), seasonal_eval(ih.clim, torch.tensor([1, 101, 201])))
    assert ch.shape == (B, 40, 32, 64)
    k = [LEVELS.index(p) for p in HEAT_LEVELS]
    assert torch.allclose(ch[:, :5], x["u"][:, k]) and torch.allclose(ch[:, 30], x["sp"] / 1e5)
    assert torch.allclose(ch[:, 38], torch.full((B, 32, 64), 80.0))  # the latent climate of the file
    mean, sd = ih.infer(x, torch.tensor([0, 100, 200]))
    assert mean.shape == (B, 2, 32, 64) and float(sd.min()) > 0


def test_in_the_model(tmp_path):
    """A world with ``inferred_heating``: the heating of the state the day starts from goes into the dual core's
    step; with both factors zero and no sink the forecast is the one without the module."""
    from ncore.model.riemann_gcm import RiemannianGCM

    lat, levels = np.linspace(-90 + 2.8125, 90 - 2.8125, 32), [250, 500, 700, 850, 925]

    def model(**kw):
        return RiemannianGCM(levels, lat, LON, step_hours=6.0, n_substeps=4, mesh_level=2, vertical="sigma",
                             orography=np.zeros((32, 64)), initialization=None, structure_preserving=True,
                             input_remap="face", output_remap="face", dual_variables={"scalar_order": 2, "pv_order": 2},
                             **kw).eval()

    la = torch.deg2rad(torch.as_tensor(lat, dtype=torch.float32))[:, None]
    lo = torch.deg2rad(torch.as_tensor(LON, dtype=torch.float32))[None, :]
    wave = torch.cos(la) ** 2 * torch.sin(3 * lo)
    x = {"u": (20 * torch.cos(la) * torch.ones_like(lo))[None, None].repeat(1, 5, 1, 1) + 2 * wave,
         "v": (2 * wave)[None, None].repeat(1, 5, 1, 1),
         "t": torch.tensor([220.0, 255.0, 268.0, 278.0, 282.0])[None, :, None, None] + (3 * wave)[None, None],
         "z": torch.tensor([1.03e5, 5.5e4, 3.0e4, 1.45e4, 7.6e3])[None, :, None, None] + (200 * wave)[None, None],
         "q": torch.tensor([1e-4, 1e-3, 3e-3, 6e-3, 8e-3])[None, :, None, None] * torch.ones(1, 1, 32, 64),
         "sp": torch.full((1, 32, 64), 1.0e5) + 100 * wave[None], "t2m": torch.full((1, 32, 64), 285.0)}
    f = {"time": torch.tensor([1.5e9])}
    path = _file(tmp_path)
    with torch.no_grad():
        base = model()(x, f)
        hot = model(inferred_heating={"file": path, "sink": "q"})
        _size(hot.inferred, x, torch.tensor([0]), 300.0)
        y = hot(x, f)
        assert hot.inferred.last["applied"].shape[:2] == (1, 2)
        assert float((y["t"] - base["t"]).abs().max()) > 1e-3 and float((y["q"] - base["q"]).abs().max()) > 0
        assert all(torch.isfinite(v).all() for v in y.values())
        off = model(inferred_heating={"file": path, "latent": 0.0, "sensible": 0.0, "sink": None})(x, f)
        for k in ("t", "u", "q", "z"):
            assert torch.allclose(off[k], base[k], atol=1e-6 * float(base[k].abs().max()))
    with pytest.raises(ValueError, match="time"):
        hot(x, None)


def test_reference_climate_shifts_the_anomaly(tmp_path):
    """With ``reference`` the anomaly is counted from that climate: the two climates' difference is added."""
    core, lat_v, lon_v, x, s0 = _world(5)
    file = _file(tmp_path)
    g = torch.Generator().manual_seed(3)
    ref = {"latent": (60.0 + 10 * torch.randn(3, 32, 64, generator=g)).numpy(),
           "sensible": (5 * torch.randn(3, 32, 64, generator=g)).numpy()}
    path = tmp_path / "heating_ref.npz"
    np.savez(path, **ref, years=np.array([2017]))
    plain = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, file)
    shifted = InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, file, reference=str(path))
    doy = torch.tensor([10, 100, 300])
    _size(plain, x, doy, 50.0)  # the random network's 10⁵ W/m² would drown the difference in rounding
    shifted.scale.copy_(plain.scale)
    m0, s0_ = plain.infer(x, doy)
    m1, s1 = shifted.infer(x, doy)
    clim = seasonal_eval(plain.clim, doy + 1)  # the training years' climate of the day the window ends in
    want = clim - seasonal_eval(torch.stack([torch.as_tensor(ref["latent"]), torch.as_tensor(ref["sensible"])], 1).float(), doy + 1)
    assert torch.allclose(m1 - m0, want, atol=1e-3)
    assert torch.equal(s0_, s1)  # the spread is the network's
    assert float((m1 - m0).abs().max()) > 1.0
    with pytest.raises(ValueError, match="grid"):
        np.savez(path, latent=np.zeros((3, 16, 32)), sensible=np.zeros((3, 16, 32)))
        InferredHeating(core, lat_v, lon_v, LEVELS, LAT, LON, file, reference=str(path))
