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
    # a general flow: circulation and energy stay exact, the conserved quadratic is the modified enstrophy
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
