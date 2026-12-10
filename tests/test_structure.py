"""Structure-preserving discretisation of the σ core (design.md §20): coboundary-form DEC operators, mass-flux
continuity, exact harmonic part of δ, implicit midpoint, invariant budgets, and Zeitlin's exact Lie–Poisson su(N)."""

import math

import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState


@pytest.fixture(scope="module")
def flow(mesh, ops):
    """Zonal jet over a 3 km mountain: δ, ω and pₛ tendencies from the first step."""
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    oro = 9.81 * 3000 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.05)
    core = SigmaPrimitiveEquations(ops, oro)
    L, V = len(core.sigma), ops.mass.shape[0]
    g = torch.Generator().manual_seed(3)
    zeta = 3e-5 * torch.sin(2 * lat)[None, None] * torch.ones(1, L, 1) + 2e-6 * torch.randn(1, L, V, generator=g)
    s0 = SigmaState(zeta, torch.zeros(1, L, V), core.t_ref[:, None] + 15 * torch.cos(lat)[None, None],
                    torch.zeros(1, L, V), (np.log(1e5) - oro / (R_DRY * 280.0))[None])
    return core, s0


class structure:
    """Switch the structure-preserving options on for one block (the session's ops are shared)."""

    def __init__(self, core, on=True):
        self.core, self.on = core, on

    def __enter__(self):
        self.core.ops.coboundary_form = self.on
        self.core.flux_continuity = self.core.exact_harmonic = self.on
        return self.core

    def __exit__(self, *exc):
        self.core.ops.coboundary_form = False
        self.core.flux_continuity = self.core.exact_harmonic = False


def test_coboundary_operators_are_exact_on_constants(mesh, ops, ops64):
    V = ops.mass.shape[0]
    g = torch.Generator().manual_seed(0)
    x = 250 + torch.randn(3, V, generator=g)
    c = torch.full((3, V), 11.5)
    lap_old = ops.laplacian(x)
    try:
        ops.coboundary_form = True
        assert ops.laplacian(c).abs().max() == 0  # d·1 = 0 in floating point
        assert ops.div_flux(x, c).abs().max() == 0 and ops.grad_dot(x, c).abs().max() == 0
        lap = ops.laplacian(x)
        # ∫Δx dA cancels edge by edge: the residual scales with the differences, not with the offset 250
        rel = (ops.integrate(lap).abs() / ops.integrate(lap.abs())).max()
        rel_old = (ops.integrate(lap_old).abs() / ops.integrate(lap_old.abs())).max()
        assert rel < 0.2 * rel_old
    finally:
        ops.coboundary_form = False
    # the same operator: float64 assembled vs coboundary agree to round-off
    x64 = x.double()
    a = ops64.laplacian(x64)
    try:
        ops64.coboundary_form = True
        b = ops64.laplacian(x64)
    finally:
        ops64.coboundary_form = False
    assert ((a - b).abs().max() / a.abs().max()) < 1e-12


def test_mass_conserved_without_fixer(flow):
    """Mass-flux continuity: ∫pₛ dA is conserved by the equations and the step, not restored by a fixer."""
    from ncore.dynamics.structure import invariants

    core, s0 = flow
    lat = torch.as_tensor(core.ops.mesh.lat, dtype=torch.float32)
    q = 1e-3 * (1 + torch.cos(lat))[None, None] * torch.linspace(0.1, 1, s0.q.shape[1])[None, :, None]
    s0 = SigmaState(s0.zeta, s0.div, s0.temp, q, s0.lnps)
    m0 = core.total_mass(s0).double()
    w0 = invariants(core, s0)["tracer"].double()
    with structure(core):
        s1 = core.integrate(s0, 24 * 3600.0, 16)
        s2 = core.integrate(s0, 6 * 3600.0, 4, scheme="midpoint")
        assert float(s1.div.abs().max()) > 1e-7  # the flow over the mountain is not trivial
        for x in (s1, s2):
            assert float(((core.total_mass(x).double() - m0) / m0).abs().max()) < 2e-7
            # water mass ∫∫q dm too: flux-form tracer update and mass-weighted ∇⁴
            assert float(((invariants(core, x)["tracer"].double() - w0) / w0).abs().max()) < 2e-6


def test_harmonic_part_of_divergence_is_kept(flow):
    """δ = Δχ has no constant part; the Helmholtz solve must pass the area mean of δ through unchanged."""
    core, s0 = flow
    with structure(core):
        s1 = core.integrate(s0, 24 * 3600.0, 16)
        mean = core.ops.mean(s1.div).abs().max()
        assert float(mean) < 1e-6 * float(s1.div.abs().max())


def test_midpoint_converges_at_second_order(flow):
    """The implicit midpoint step (Anderson-accelerated SIQN) converges at O(Δt²) to a fine RK4 solution."""
    core, s0 = flow
    with structure(core), torch.no_grad():
        ref = core.integrate(s0, 6 * 3600.0, 72, scheme="rk4")
        err = []
        for n in (12, 24):
            x = core.integrate(s0, 6 * 3600.0, n, scheme="midpoint")
            err.append(float((x.zeta - ref.zeta).abs().max() / (ref.zeta - s0.zeta).abs().max()))
    assert err[0] < 0.05 and err[1] < 0.35 * err[0]


def test_invariant_rates_flux_continuity_conserves_mass(mesh, ops64):
    from ncore.dynamics.structure import invariant_rates, tendency_terms

    lat = torch.tensor(mesh.lat, dtype=torch.float64)
    lon = torch.tensor(mesh.lon, dtype=torch.float64)
    oro = 9.81 * 3000 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.05)
    core = SigmaPrimitiveEquations(ops64, oro, hyperdiffusion_tau_s=1e30)
    core.flux_continuity = True
    L, V = len(core.sigma), ops64.mass.shape[0]
    g = torch.Generator().manual_seed(4)
    s = SigmaState(2e-5 * torch.randn(1, L, V, generator=g, dtype=torch.float64),
                   2e-6 * torch.randn(1, L, V, generator=g, dtype=torch.float64),
                   core.t_ref[:, None].double() + torch.randn(1, L, V, generator=g, dtype=torch.float64),
                   1e-3 * torch.rand(1, L, V, generator=g, dtype=torch.float64),
                   (np.log(1e5) - oro / (R_DRY * 280.0))[None])
    terms = tendency_terms(core, s)
    total = sum(terms.values(), start=SigmaState(*(torch.zeros_like(x) for x in (s.zeta, s.div, s.temp, s.q, s.lnps))))
    core.nu = 0.0
    ref = core.tendency(s)
    for f in ("zeta", "div", "temp", "q", "lnps"):
        assert torch.allclose(getattr(total, f), getattr(ref, f), rtol=1e-9, atol=1e-18)
    r = invariant_rates(core, s, terms)
    m = r["mass"]["total"].abs() / core.total_mass(s).abs()
    assert float(m) < 1e-13  # per second


def test_zeitlin_su_n_is_exact_lie_poisson():
    from ncore.manifold import ManifoldOperators, SphereMesh
    from ncore.manifold.zeitlin import MeshQuantizer, ZeitlinSphere

    zs = ZeitlinSphere(7)
    mesh = SphereMesh.icosahedral(2)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    q = MeshQuantizer(zs, mesh.lat, mesh.lon, mesh.mass)
    xyz = ops.unit_xyz
    for k in range(3):  # coordinate functions ↦ −iħS_k (phases of the T_lm basis)
        assert torch.allclose(q.to_matrix(xyz[:, k]), zs.X[k], atol=1e-12)
    # (1/ħ)[X, Y] = Z ↔ {x, y} = z, and Δ_N T_lm = −l(l+1) T_lm
    assert torch.allclose(zs.bracket(zs.X[0], zs.X[1]), zs.X[2], atol=1e-12)
    for k in (0, 5, 20, 48):
        l = zs.lm[k][0]
        assert torch.allclose(zs.laplacian(zs.T[k]), -l * (l + 1) * zs.T[k], atol=1e-9)
    g = torch.Generator().manual_seed(0)

    def rand():
        c = torch.randn(zs.N**2, generator=g, dtype=torch.float64)
        return q.to_matrix(q.to_mesh(zs.from_coefficients(c.to(torch.complex128))))

    A, B, C = rand(), rand(), rand()
    br = zs.bracket
    jac = br(A, br(B, C)) + br(B, br(C, A)) + br(C, br(A, B))
    assert float(jac.abs().max()) < 1e-10 * float(br(A, br(B, C)).abs().max())  # Jacobi to round-off
    # isospectral midpoint: every Casimir tr((W + F)ᵏ) kept, whatever the solver tolerance
    W = 1e-4 * A / float(A.abs().max())
    c0 = zs.casimirs(W + zs.F_cor, 5)
    for _ in range(10):
        W = zs.step_isospectral(W, 3600.0, iters=3)
    c1 = zs.casimirs(W + zs.F_cor, 5)
    for a, b in zip(c0[1:], c1[1:]):
        assert abs(b - a) <= 1e-9 * abs(a)
    assert math.isfinite(zs.energy(W))
