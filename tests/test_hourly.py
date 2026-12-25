"""Steps shorter than a day (design.md §65.30): the Π field's forcing is a rate and does not depend on the step."""
import argparse
import importlib.util
import math
import os

import numpy as np
import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.pifield import PiField

F64 = torch.float64
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("hourly", os.path.join(ROOT, "scripts", "topo", "hourly.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_law_in_four_steps_of_six_hours_is_the_law_of_the_day():
    mesh = SphereMesh.icosahedral(2)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    core = SigmaPrimitiveEquations(ops, torch.zeros(ops.mass.shape[0], dtype=F64))
    core.flux_continuity = core.exact_harmonic = True
    L, V, n_max = len(core.sigma), ops.mass.shape[0], 4
    P = 2 * L + 1
    g = torch.Generator().manual_seed(0)
    B = -0.3 * torch.eye(P, dtype=F64).expand(n_max + 1, P, P).clone()
    pi = PiField(core, {"n_max": n_max, "xbar": torch.zeros(3, P, V, dtype=F64), "src": 1e-6 * torch.randn(3, P, V, generator=g, dtype=F64),
                        "B": B, "Q": torch.eye(P, dtype=F64).expand(n_max + 1, P, P).clone(), "sx": torch.ones(P, dtype=F64), "sd": torch.ones(P, dtype=F64)},
                 evolution="flow", noise=0.0)
    lat = torch.tensor(mesh.lat, dtype=F64)
    z = torch.zeros(2, L, V, dtype=F64)
    s = SigmaState(3e-5 * torch.sin(2 * lat) * torch.ones_like(z), z, core.t_ref[:, None] + 15 * torch.cos(lat) * torch.ones_like(z), z.clone(),
                   torch.full((2, V), math.log(1e5), dtype=F64))
    doy = torch.tensor([30, 200])
    day, part = pi.forcing(core, s, doy, 86400.0, 16), pi.forcing(core, s, doy, 21600.0, 4)
    assert part.seconds == day.seconds and part.n_steps == day.n_steps and part._dt == day._dt
    assert float(day.f["zeta"].abs().max()) > 0
    for f in day.f:
        assert torch.allclose(part.f[f], day.f[f])


def test_clock_gives_every_hour_its_own_mean_and_annual_cycle():
    h = load()
    C = h.clock(1460)
    assert C.shape == (1460, 12) and int(torch.linalg.matrix_rank(C)) == 12
    hour = torch.arange(1460) % 4
    y = torch.tensor([1.0, -2.0, 0.5, 3.0])[hour] * (1 + 0.3 * torch.cos(2 * np.pi * torch.arange(1460) / 4 / 365.25))
    left = y - C @ torch.linalg.lstsq(C, y[:, None]).solution[:, 0]
    assert float(left.abs().max()) < 1e-4


def test_square_error_is_the_area_mean():
    h = load()
    lat = np.linspace(-87.1875, 87.1875, 32)
    x = {"t": torch.zeros(2, 13, 32, 64), "sp": torch.zeros(2, 32, 64)}
    y = {"t": x["t"] + 2.0, "sp": x["sp"] - 3.0}
    assert h.square_error(y, x, ("t", 4), lat) == pytest.approx([4.0, 4.0])
    assert h.square_error(y, x, ("sp", None), lat) == pytest.approx([9.0, 9.0])


def small_model(**kw):
    from ncore.model.riemann_gcm import RiemannianGCM
    lat, lon = np.linspace(-87.1875, 87.1875, 32), np.arange(64) * 5.625
    return RiemannianGCM([250, 500, 850], lat, lon, mesh_level=2, vertical="sigma", orography=np.zeros((32, 64)), initialization=None,
                         structure_preserving=True, continuous_mesh=True, **kw).eval(), lat, lon


def test_a_day_hands_out_the_mean_of_the_states_it_passes_through():
    """day_means = 2: one step of 6 h gives the mean of the states at 3 and 6 h, and the next goes on from its end."""
    whole, lat, lon = small_model(step_hours=6.0, n_substeps=4, day_means=2)
    half, _, _ = small_model(step_hours=3.0, n_substeps=2)
    la, lo = torch.deg2rad(torch.tensor(lat, dtype=torch.float32))[:, None], torch.deg2rad(torch.tensor(lon, dtype=torch.float32))[None]
    wave = torch.cos(la) ** 2 * torch.sin(3 * lo)
    x = {"u": (20 * torch.cos(la) + 2 * wave)[None, None].repeat(1, 3, 1, 1), "v": (2 * wave)[None, None].repeat(1, 3, 1, 1),
         "t": (torch.tensor([220.0, 255.0, 280.0])[:, None, None] + 3 * wave)[None], "q": torch.full((1, 3, 32, 64), 1e-3),
         "z": (torch.tensor([1.0e5, 5.5e4, 1.4e4])[:, None, None] + 200 * wave)[None], "sp": 1.0e5 + 100 * wave[None]}
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    with torch.no_grad():
        y1 = whole(x, f)
        y2 = whole(y1, f)
        z = [x]
        for _ in range(4):
            z.append(half(z[-1], f))
    for k in ("u", "v", "t", "z", "sp"):
        for y, (a, b) in ((y1, z[1:3]), (y2, z[3:5])):
            assert torch.allclose(y[k], (a[k] + b[k]) / 2, atol=2e-5 * float(a[k].abs().max())), k
    assert not torch.allclose(y1["u"], z[2]["u"], atol=1e-4 * 20)  # the mean of the states is not the end of the step
    with pytest.raises(ValueError):
        small_model(step_hours=6.0, n_substeps=4, day_means=3)


def test_the_two_kernels_of_a_stencil_give_the_same_sums(monkeypatch):
    import scipy.sparse as sp
    from ncore.dynamics.sigma_dual import Stencil
    M = sp.random(50, 40, density=0.12, random_state=0, format="csr") + sp.eye(50, 40)
    x = torch.randn(3, 2, 40, generator=torch.Generator().manual_seed(1), dtype=F64)
    gather = Stencil(M, dtype=F64)
    monkeypatch.setenv("NCORE_STENCIL", "csr")
    csr = Stencil(M, dtype=F64)
    assert gather._csr is None and csr._csr is not None
    assert torch.allclose(csr(x), gather(x), rtol=1e-12, atol=1e-12) and csr(x).shape == (3, 2, 50)
    assert torch.allclose(gather(x), torch.tensor((M @ x.reshape(-1, 40).numpy().T).T).reshape(3, 2, 50), rtol=1e-12, atol=1e-12)
    y = x.clone().requires_grad_(True)  # gradients take the gathers
    csr(y).sum().backward()
    assert torch.allclose(y.grad, torch.tensor(np.asarray(M.sum(0)).ravel()).expand_as(x))


def test_the_starts_are_the_same_straight_from_the_archive(tmp_path, monkeypatch):
    """Read a variable of a year at a time from the public archive they are those that are made of the states on the disk, and calm: without the standing part of their hour."""
    from ncore.data import wb2_download as wb
    h, rng, short = load(), np.random.default_rng(0), {**wb.LEVEL_VARS, **wb.SURFACE_VARS}
    six = {(y, n): rng.normal(size=(4 * T, *((4, 8) if n in wb.SURFACE_VARS else (2, 4, 8)))).astype(np.float32) for y, T in ((2003, 365), (2004, 366)) for n in short}
    for (y, n), x in six.items():
        os.makedirs(tmp_path / f"six/{y}", exist_ok=True)
        np.save(tmp_path / f"six/{y}/{short[n]}.npy", x)
    np.savez(tmp_path / "six/static.npz", lat=np.arange(4.0))
    args = lambda **kw: argparse.Namespace(**{**dict(hour=12, calm=True, six=str(tmp_path / "six"), tide_from="", tide_years=[2003, 2004], years=[2003, 2004]), **kw})  # noqa: E731
    h.starts(args(out=str(tmp_path / "disk")))
    monkeypatch.setattr(wb, "_meta", dict)
    monkeypatch.setattr(wb, "_time_index", lambda meta, y: (y, y + 1))
    monkeypatch.setattr(wb, "_fetch_range", lambda name, meta, y, end, workers: six[y, name])
    h.starts(args(out=str(tmp_path / "far"), six="archive", tide_from=str(tmp_path / "disk")))
    files = sorted(f.relative_to(tmp_path / "disk") for f in (tmp_path / "disk").rglob("*.np[yz]"))
    assert len(files) == 2 * 7 + 5
    for f in files:
        x, y = np.load(tmp_path / "disk" / f), np.load(tmp_path / "far" / f)
        assert np.array_equal(x, y) if f.suffix == ".npy" else all(np.array_equal(x[k], y[k]) for k in x.files), f
    t = np.load(tmp_path / "far/2004/t.npy")
    own = np.concatenate([x[:365 * 4 + 4 * (y == 2004)].reshape(-1, 4, *x.shape[1:]) for y in (2003, 2004) for x in (six[y, "temperature"],)])
    S = np.concatenate([h.tide_season(365), h.tide_season(366)])
    left = np.concatenate([np.load(tmp_path / f"far/{y}/t.npy") for y in (2003, 2004)]) - own.mean(1)
    assert t.shape == (366, 2, 4, 8) and np.abs(np.tensordot(S.T, left, 1)).max() < 1e-2 * np.abs(np.tensordot(S.T, own[:, 2] - own.mean(1), 1)).max()
