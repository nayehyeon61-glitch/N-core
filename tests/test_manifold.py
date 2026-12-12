"""Discrete differential geometry of the mesh: metric, Hodge star, Laplace–Beltrami, wedge."""

import numpy as np
import torch


def test_mesh_is_delaunay_and_closed(mesh):
    assert mesh.cot.min() > 0  # all angles acute → positive cotangent Hodge star
    V, E, F = mesh.n_vertices, len(mesh.edges), len(mesh.faces)
    assert V - E + F == 2  # Euler characteristic of S² (Gauss–Bonnet / de Rham)
    np.testing.assert_allclose(mesh.area.sum(), 4 * np.pi * mesh.radius**2, rtol=1e-12)


def test_laplace_beltrami_spectrum(ops64, mesh):
    lat = torch.tensor(mesh.lat)
    a2 = mesh.radius**2
    for f, ev in ((torch.sin(lat), -2.0), (3 * torch.sin(lat) ** 2 - 1, -6.0)):
        lap = ops64.laplacian(f) * a2
        ratio = (lap * f * ops64.mass).sum() / (f * f * ops64.mass).sum()  # Rayleigh quotient
        assert abs(ratio.item() - ev) / abs(ev) < 0.01


def test_hodge_decomposition_solid_body(ops64, mesh):
    lat = torch.tensor(mesh.lat)
    U, a = 20.0, mesh.radius
    z, d = ops64.vort_div(ops64.en_to_xyz(U * torch.cos(lat), torch.zeros_like(lat)))
    assert (z - 2 * U * torch.sin(lat) / a).abs().max() < 0.01 * 2 * U / a
    assert d.abs().max() < 0.005 * 2 * U / a
    psi = ops64.inverse_laplacian(z)
    assert (psi + U * a * torch.sin(lat)).abs().max() < 2e-3 * U * a
    u, v = ops64.velocity_en(psi, torch.zeros_like(psi))
    assert (u - U * torch.cos(lat)).abs().max() < 0.2 and v.abs().max() < 0.2


def test_poisson_is_inverse_on_mean_zero(ops64):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, ops64.mass.shape[0], generator=g, dtype=torch.float64)
    x = x - ops64.mean(x)[:, None]
    y = ops64.laplacian(ops64.inverse_laplacian(x))
    assert torch.allclose(y, x, atol=1e-9 * x.abs().max().item())


def test_jacobian_is_antisymmetric_and_conservative(ops64):
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(2, ops64.mass.shape[0], generator=g, dtype=torch.float64)
    J = ops64.jacobian(a, b)
    scale = ops64.integrate(J.abs()).item()
    assert torch.allclose(J, -ops64.jacobian(b, a))
    for w in (torch.ones_like(a), a, b):  # ∫J = ∫aJ = ∫bJ = 0 (Arakawa)
        assert abs(ops64.integrate(w * J).item()) < 1e-12 * scale * max(1.0, w.abs().max().item())


def test_div_flux_is_conservative_and_symmetric(ops64):
    g = torch.Generator().manual_seed(2)
    a = torch.rand(ops64.mass.shape[0], generator=g, dtype=torch.float64) + 1
    b, c = torch.randn(2, ops64.mass.shape[0], generator=g, dtype=torch.float64)
    D = ops64.div_flux(a, b)
    assert abs(ops64.integrate(D).item()) < 1e-12 * ops64.integrate(D.abs()).item()
    # ∫ c ∇·(a∇b) = ∫ b ∇·(a∇c)  (self-adjoint, negative)
    lhs, rhs = ops64.integrate(c * D), ops64.integrate(b * ops64.div_flux(a, c))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


def test_remap_handles_pole_inclusive_grid(mesh):
    """A grid with ±90° rows (e.g. 0.25° ERA5) must not give NaN weights at the mesh's pole vertices."""
    from ncore.manifold.remap import LatLonRemap

    lat = np.linspace(-90, 90, 19)
    lon = np.arange(36) * 10.0
    assert np.isclose(np.abs(mesh.lat).max(), np.pi / 2)  # the mesh has exact pole vertices
    r = LatLonRemap(mesh, lat, lon)
    f = torch.sin(torch.deg2rad(torch.tensor(lat, dtype=torch.float32)))[:, None].expand(19, 36)
    out = r.scalar_to_mesh(f)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.sin(torch.tensor(mesh.lat, dtype=torch.float32)), atol=0.02)


def test_remap_cell_centred_roundtrip_is_finite(mesh):
    from ncore.manifold.remap import LatLonRemap

    lat = -90 + 2.8125 / 2 + np.arange(64) * 2.8125
    lon = np.arange(128) * 2.8125
    r = LatLonRemap(mesh, lat, lon)
    x = torch.randn(2, 64, 128)
    assert torch.isfinite(r.scalar_to_grid(r.scalar_to_mesh(x))).all()
