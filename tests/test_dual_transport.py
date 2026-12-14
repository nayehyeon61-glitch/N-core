"""Transport on the two staggered manifolds and the same-vertex phase-speed correction (design.md §33.6)."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from dual_manifolds import build  # noqa: E402
from dual_transport import p1_jacobian, staggered, stiffness, symbol, ylm  # noqa: E402

from ncore.manifold.mesh import SphereMesh  # noqa: E402
from ncore.manifold.operators import ManifoldOperators  # noqa: E402

C = 1 / (4 * np.sqrt(3))


def test_vorticity_on_the_dual_manifold_moves_faster_than_on_the_vertices():
    _, x, F, _, cc, edges = build(3)
    S = staggered(x, F, cc, edges)
    LA, mA = p1_jacobian(x, F, -x[:, 2])
    n, m = 8, 4
    reA, imA = ylm(n, m, x)
    reB, imB = ylm(n, m, S["cB"])
    s_A = symbol(-(LA @ reA), reA, imA, m, mA.mass)[0]
    s_hex = symbol(S["DA"] @ (S["PA"] @ reA), reA, imA, m, S["aA"])[0]
    s_tri = symbol(S["DB"] @ (S["PB"] @ reB), reB, imB, m, S["aB"])[0]
    assert abs(s_hex - s_A) < 0.01  # a finer stream function alone changes nothing
    assert 1 - s_tri < 0.5 * (1 - s_A)  # the transported quantity on the finer manifold does
    # exact: no net creation of circulation on either manifold (fluxes are differences of ψ)
    z = np.random.default_rng(0).normal(size=len(reB))
    assert abs((S["aB"] * (S["DB"] @ (S["PB"] @ z))).sum()) < 1e-12


def test_laplacian_factor_gives_fourth_order_speed_and_keeps_circulation_and_energy():
    mesh = SphereMesh.icosahedral(3, radius=1.0)
    x = mesh.xyz
    ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False)
    ops.coboundary_form = True
    n, m = 8, 4
    re, im = ylm(n, m, x)
    psi = torch.as_tensor(-x[:, 2])
    f = torch.as_tensor(re)
    M = mesh.mass
    plain = ops.jacobian(psi, f).numpy()
    fixed = ops.jacobian(psi, f + C * ops.stiffness(f)).numpy()
    s0, s1 = symbol(-plain, re, im, m, M)[0], symbol(-fixed, re, im, m, M)[0]
    assert 1 - s1 < 0.35 * (1 - s0)  # 0.80 → 0.95 here (the same kd as n = 16 on mesh level 4)
    # a general flow: circulation and energy stay exact; the tendency is orthogonal to ζ + cKζ
    rng = np.random.default_rng(1)
    p = torch.as_tensor(sum(rng.normal() * ylm(k, 1, x)[0] for k in range(1, 5)))
    z = torch.as_tensor(sum(rng.normal() * ylm(k, 2, x)[0] for k in range(2, 8)))
    zt = z + C * ops.stiffness(z)
    T = -ops.jacobian(p, zt).numpy()
    scale = np.sqrt((M * T * T).sum())
    assert abs((M * T).sum()) < 1e-10 * scale
    assert abs((M * p.numpy() * T).sum()) < 1e-10 * scale * np.sqrt((M * p.numpy() ** 2).sum())
    assert abs((M * zt.numpy() * T).sum()) < 1e-10 * scale * np.sqrt((M * zt.numpy() ** 2).sum())
    K = stiffness(mesh)
    assert np.allclose(K @ re, ops.stiffness(f).numpy(), atol=1e-10)


def test_transport_correction_in_the_core_keeps_mass_and_runs():
    from test_face_spectral import _small_model, _state

    x = _state()
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    a, b = _small_model(), _small_model(transport_correction=float(C))
    assert a.core.transport_correction == 0.0 and abs(b.core.transport_correction - C) < 1e-12
    with torch.no_grad():
        ya, yb = a(x, f), b(x, f)
        s0 = b.encode(x)
        s1 = b.core.integrate(s0, 6 * 3600.0, 4) if hasattr(b.core, "integrate") else None
    assert torch.isfinite(yb["t"]).all() and torch.isfinite(yb["u"]).all()
    assert not torch.allclose(ya["u"], yb["u"], atol=1e-6 * float(ya["u"].abs().max()))  # the option acts
    if s1 is not None:  # ∫pₛ dA is kept by the corrected mass flux as well (∫J = 0 for any second argument)
        m0 = b.ops.integrate(torch.exp(s0.lnps)).double()
        m1 = b.ops.integrate(torch.exp(s1.lnps)).double()
        assert float(((m1 - m0) / m0).abs().max()) < 5e-6


def test_stokes_on_the_rhombi_keeps_the_vorticity_the_p1_encode_loses():
    from ncore.manifold.face_spectral import FaceSpectralRemap, dual_rhombi, real_sh
    from ncore.manifold.remap import LatLonRemap

    lat = np.linspace(-90 + 2.8125, 90 - 2.8125, 32)
    lon = np.arange(64) * 5.625
    mesh = SphereMesh.icosahedral(3)
    a = mesh.radius
    i, j, f, g, m, tB, nu, s = dual_rhombi(mesh)
    assert len(i) == 3 * len(mesh.faces) // 2 and np.abs((tB * nu).sum(1)).max() < 1e-6 * np.linalg.norm(tB, axis=1).max()
    fs = FaceSpectralRemap(mesh, lat, lon, nmax=12, dtype=torch.float64, stokes=True)
    ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False)
    rm = LatLonRemap(mesh, lat, lon, dtype=torch.float64)
    la, lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    Yg, Yl, Yp, deg, _ = real_sh(6, np.pi / 2 - la.ravel(), lo.ravel())
    Ym = real_sh(6, np.pi / 2 - mesh.lat, mesh.lon)[0]
    sel = np.where(deg == 6)[0]
    cl = np.cos(la.ravel())[:, None]
    u = torch.as_tensor((-Yp[:, sel] / a).T.reshape(-1, 32, 64))  # the wind of ψ = Y_6^m
    v = torch.as_tensor((Yl[:, sel] / (a * cl)).T.reshape(-1, 32, 64))
    ex = -(6 * 7 / a**2) * Ym[:, sel].T
    M = mesh.mass
    z1, d1 = fs.edges_to_vortdiv(*fs.winds_to_edges(u, v))
    r = ops.unit_xyz
    uxyz = rm.vector_to_mesh(u, v)
    z0, _ = ops.vort_div(uxyz - (uxyz * r).sum(-1, keepdim=True) * r)
    gain = lambda z: float((M * z.numpy() * ex).sum() / (M * ex * ex).sum())  # noqa: E731
    assert gain(z1) > 0.95 and 1 - gain(z1) < 0.3 * (1 - gain(z0))  # 0.970 against 0.859 here
    assert float(np.sqrt((M * d1.numpy() ** 2).sum() / (M * ex * ex).sum())) < 0.03  # a rotational wind has no δ
    assert abs(float((M * z1.numpy()).sum(-1).max())) < 1e-12 * float(np.abs(M * z1.numpy()).sum())  # ∮ cancels edge by edge


def test_input_remap_stokes_gives_a_sharper_initial_vorticity_and_a_finite_forecast():
    from test_face_spectral import _small_model, _state

    x = _state()
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    a, b, c = _small_model(), _small_model(input_remap="stokes"), _small_model(input_remap="face")
    with torch.no_grad():
        sa, sb, sc = a.encode(x), b.encode(x), c.encode(x)
        yb, yc = b(x, f), c(x, f)
    assert torch.allclose(sa.temp, sb.temp) and torch.allclose(sa.lnps, sb.lnps)  # "stokes" changes the winds only
    assert not torch.allclose(sa.zeta, sb.zeta, atol=1e-3 * float(sa.zeta.abs().max()))
    assert float(sb.zeta.square().mean()) > float(sa.zeta.square().mean())  # the wave-3 vorticity is kept better
    assert not torch.allclose(sa.temp, sc.temp, atol=1e-4)
    for y in (yb, yc):
        assert all(torch.isfinite(y[k]).all() for k in ("u", "v", "t", "q", "sp"))
    assert float(sc.q.min()) >= 0


def test_poisson_correction_gives_a_fourth_order_advecting_stream_function():
    """design.md §34.3: ψ = Δ_h⁻¹ζ is too large by (kd)²/16 on the hexagonal dual; ψ − p Kψ with p = 1/(8√3) removes
    the leading term. In the core it is an option of the advecting ψ alone and is off by default."""
    from scipy.special import sph_harm_y

    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    x = mesh.xyz / np.linalg.norm(mesh.xyz, axis=1, keepdims=True)
    lat, lon = np.arcsin(x[:, 2]), np.arctan2(x[:, 1], x[:, 0])
    M, a, p = ops.mass.double(), float(mesh.radius), 1.0 / (8.0 * np.sqrt(3.0))
    for n, m in ((4, 2), (6, 3)):
        z = torch.as_tensor(np.sqrt(2) * np.real(sph_harm_y(n, m, np.pi / 2 - lat, lon)), dtype=torch.float64)
        z = z - (M * z).sum() / M.sum()
        exact = -a * a * z / (n * (n + 1))
        psi = ops.inverse_laplacian(z)
        gain = lambda u: float((M * u * exact).sum() / (M * exact * exact).sum())  # noqa: E731
        g0, g1 = gain(psi), gain(psi - p * ops.stiffness(psi))
        assert g0 > 1.02 and abs(g1 - 1) < 0.25 * (g0 - 1)

    from test_face_spectral import _small_model, _state

    xs = _state()
    f = {"time": torch.tensor([1514764800.0], dtype=torch.float64)}
    a_, b_ = _small_model(), _small_model(poisson_correction=p)
    assert a_.core.poisson_correction == 0.0 and abs(b_.core.poisson_correction - p) < 1e-12
    psi = torch.randn(1, 3, a_.ops.mass.shape[0])
    assert a_.core._pa(psi) is psi
    with torch.no_grad():
        ya, yb = a_(xs, f), b_(xs, f)
    assert torch.isfinite(yb["u"]).all() and not torch.allclose(ya["u"], yb["u"], atol=1e-6 * float(ya["u"].abs().max()))


def test_other_layers_than_the_pressure_levels_get_an_interpolated_reference_profile():
    """design.md §34.4: with more σ layers than pressure levels the semi-implicit reference T_ref is the level
    profile, linear in ln p at the layer centres, not the standard atmosphere."""
    from test_face_spectral import _small_model, _state

    t_ref = np.array([220.0, 255.0, 280.0])
    bnd = [0.0, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
    m = _small_model(t_ref=t_ref, sigma_boundaries=bnd)
    sc = 0.5 * (np.array(bnd)[1:] + np.array(bnd)[:-1])
    want = np.interp(np.log(sc * 1000.0), np.log([250.0, 500.0, 850.0]), t_ref)
    assert len(m.core.sigma) == 6 and np.allclose(m.core.t_ref.numpy(), want, atol=1e-3)
    with torch.no_grad():
        y = m(_state(), {"time": torch.tensor([1514764800.0], dtype=torch.float64)})
    assert torch.isfinite(y["t"]).all() and y["t"].shape[1] == 3  # the output stays on the pressure levels
