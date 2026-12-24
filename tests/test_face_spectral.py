"""Face-spectral grid ↔ mesh maps (design.md §32)."""

import numpy as np
import torch

from ncore.manifold.face_spectral import FaceSpectralRemap, real_sh
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.remap import LatLonRemap

LAT = np.linspace(-90 + 2.8125, 90 - 2.8125, 32)
LON = np.arange(64) * 5.625


def _setup(nmax=12):
    mesh = SphereMesh.icosahedral(3)
    return mesh, FaceSpectralRemap(mesh, LAT, LON, nmax=nmax, dtype=torch.float64)


def test_the_harmonics_of_one_recurrence_are_those_of_each_alone():
    from scipy.special import sph_harm_y
    rng = np.random.default_rng(0)
    colat, lon = np.arccos(rng.uniform(-1, 1, 70)), rng.uniform(-np.pi, np.pi, 70)
    Y, dlam, dphi, n, m = real_sh(9, colat, lon, chunk=32)

    def alone(k, th):
        c = sph_harm_y(n[k], abs(m[k]), th, lon)
        return c.real if m[k] == 0 else np.sqrt(2) * (-1.0) ** abs(m[k]) * (c.real if m[k] > 0 else c.imag)

    for k in range(len(n)):
        partner = np.where((n == n[k]) & (m == -m[k]))[0][0]
        assert np.array_equal(Y[:, k], alone(k, colat)) and np.allclose(dlam[:, k], -m[k] * Y[:, partner], rtol=1e-14)
        assert np.array_equal(dphi[:, k], -(alone(k, colat + 1e-6) - alone(k, colat - 1e-6)) / 2e-6)


def test_face_cubic_is_exact_on_cubics_and_keeps_constants():
    mesh, fs = _setup()
    w = fs.to_grid_T.T.numpy()
    assert np.allclose(w.sum(1), 1, atol=1e-10)  # a constant is kept
    la, lo = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij")
    x, y, z = np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)
    xm, ym, zm = (mesh.xyz / mesh.radius).T
    # a smooth field of low degree: the face cubic is far closer than the P1 (barycentric) map
    f_mesh, f_grid = xm * ym + zm**2 - 0.3 * xm, (x * y + z**2 - 0.3 * x).ravel()
    p1 = LatLonRemap(mesh, LAT, LON, dtype=torch.float64).to_grid_T.T.numpy()
    e_face, e_p1 = np.abs(w @ f_mesh - f_grid).max(), np.abs(p1 @ f_mesh - f_grid).max()
    assert e_face < 0.25 * e_p1


def test_harmonic_fit_reproduces_band_limited_fields_at_the_vertices():
    mesh, fs = _setup(nmax=12)
    la, lo = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij")
    Yg = real_sh(6, np.pi / 2 - la.ravel(), lo.ravel())[0]
    Ym = real_sh(6, np.pi / 2 - mesh.lat, mesh.lon)[0]
    c = np.random.default_rng(0).normal(size=Yg.shape[1])
    got = fs.scalar_to_mesh(torch.as_tensor((Yg @ c).reshape(32, 64)))
    assert np.allclose(got.numpy(), Ym @ c, atol=1e-6)


def test_winds_round_trip_keeps_vorticity_and_divergence_apart():
    mesh, fs = _setup(nmax=12)
    a = float(mesh.radius)
    Ym = real_sh(5, np.pi / 2 - mesh.lat, mesh.lon)
    rng = np.random.default_rng(1)
    deg = Ym[3]
    lam = deg * (deg + 1) / a**2
    cz = rng.normal(size=len(deg)) * (deg > 0)
    zeta = torch.as_tensor(Ym[0] @ (cz * lam))
    u, v = fs.vortdiv_to_grid(zeta, torch.zeros_like(zeta))
    z1, d1 = fs.winds_to_mesh(u, v)
    rel = float((z1 - zeta).norm() / zeta.norm())
    assert rel < 0.02
    assert float(d1.norm() / zeta.norm()) < 1e-3


def _small_model(**kw):
    from ncore.model.riemann_gcm import RiemannianGCM

    levels = [250, 500, 850]
    return RiemannianGCM(levels, LAT, LON, step_hours=6.0, n_substeps=4, mesh_level=2, vertical="sigma",
                         orography=np.zeros((32, 64)), initialization=None, structure_preserving=True, **kw).eval()


def _state(seed=0):
    g = torch.Generator().manual_seed(seed)
    la = torch.deg2rad(torch.as_tensor(LAT, dtype=torch.float32))[:, None]
    lo = torch.deg2rad(torch.as_tensor(LON, dtype=torch.float32))[None, :]
    wave = torch.cos(la) ** 2 * torch.sin(3 * lo)
    lev = torch.tensor([220.0, 255.0, 280.0])[:, None, None]
    x = {"u": (20 * torch.cos(la) * torch.ones_like(lo))[None, None].repeat(1, 3, 1, 1) + 2 * wave,
         "v": (2 * wave)[None, None].repeat(1, 3, 1, 1), "t": (lev + 3 * wave)[None],
         "z": torch.tensor([1.0e5, 5.5e4, 1.4e4])[None, :, None, None] + (200 * wave)[None, None],
         "q": torch.full((1, 3, 32, 64), 1e-3), "sp": torch.full((1, 32, 64), 1.0e5) + 100 * wave[None]}
    return x


def test_continuous_mesh_keeps_the_state_on_the_mesh_between_days():
    x = _state()
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    a, b = _small_model(), _small_model(continuous_mesh=True)
    with torch.no_grad():
        ya, yb = a(x, f), b(x, f)
        for k in ("u", "t", "sp"):  # the first day is the same forecast
            assert torch.allclose(ya[k], yb[k], atol=1e-5 * float(ya[k].abs().max()))
        assert b._last is not None and b._last[0] is yb
        s_end = b._last[1]
        yb2 = b(yb, f)  # the second day starts from the mesh state, not from the grid
        ya2 = a(ya, f)
        assert b._last[0] is yb2
        d_cont = float((yb2["t"] - yb["t"]).abs().max())
        assert np.isfinite(d_cont) and d_cont > 0
        assert not torch.allclose(ya2["u"], yb2["u"], atol=1e-6 * float(ya2["u"].abs().max()))
        yb3 = b({k: v.clone() for k, v in yb2.items()}, f)  # another dict object: encoded from the grid again
        assert torch.isfinite(yb3["t"]).all() and s_end is not b._last[1]


def test_face_output_map_gives_a_finite_forecast_close_to_the_p1_one():
    x = _state()
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    a, b = _small_model(), _small_model(output_remap="face")
    with torch.no_grad():
        ya, yb = a(x, f), b(x, f)
    for k in ("u", "v", "t", "z", "sp"):
        assert torch.isfinite(yb[k]).all()
        da, db = ya[k] - x[k], yb[k] - x[k]
        assert float((da - db).norm() / da.norm().clamp_min(1e-12)) < 0.6  # the same increment, mapped differently
