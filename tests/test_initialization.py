"""Slow-manifold (Machenhauer) initialisation: mode algebra, convergence, invariance of slow fields."""

import numpy as np
import pytest
import torch

from ncore.dynamics.initialization import fast_mode_mask, imbalance, machenhauer
from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState


@pytest.fixture(scope="module")
def sigma_core(mesh, ops):
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    oro = 9.81 * 3000 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.05)
    return SigmaPrimitiveEquations(ops, oro), oro


def _rest(core, oro, V, T0=280.0):
    L = len(core.sigma)
    return SigmaState(torch.zeros(1, L, V), torch.zeros(1, L, V), torch.full((1, L, V), T0), torch.zeros(1, L, V),
                      (np.log(1e5) - oro / (R_DRY * T0))[None])


def _warm_bubble(core, oro, mesh, V):
    """Unbalanced initial state: a 3 K warm anomaly at rest (it radiates gravity waves)."""
    s = _rest(core, oro, V)
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    blob = 3.0 * torch.exp(-((lat - 0.3) ** 2 + (lon - 3.0) ** 2) / 0.02)
    q = 1e-3 * torch.exp(-((lat + 0.2) ** 2) / 0.1).expand_as(s.q)
    vort = 2e-5 * torch.exp(-((lat + 0.4) ** 2 + (lon - 4.5) ** 2) / 0.02)  # an (unbalanced) vortex, also small-scale
    return s.with_fields(temp=s.temp + blob, q=q, zeta=vort.expand_as(s.zeta).clone())


@pytest.mark.parametrize("which", ["isobaric", "sigma"])
def test_gravity_modes_are_eigenvectors_of_the_linear_operator(which, core, sigma_core, ops):
    """g_lin(implicit_terms(δ = e_m)) = −c_m² e_m: the (δ, g) pairs used by the iteration are exact modes."""
    c = core if which == "isobaric" else sigma_core[0]
    V = ops.mass.shape[0]
    L = c.vm_E.shape[0]
    for m in range(L):
        if c.vm_c2[m] < 1e-6 * c.vm_c2.max():
            continue
        d = c.vm_E[:, m][None, :, None].expand(1, L, V).contiguous()
        if which == "isobaric":
            from ncore.dynamics import CoreState

            s = CoreState(torch.zeros(1, L, V), d, torch.zeros(1, L, V), torch.zeros(1, L, V), torch.zeros(1, V))
        else:
            s = SigmaState(torch.zeros(1, L, V), d, torch.zeros(1, L, V), torch.zeros(1, L, V), torch.zeros(1, V))
        lin = c.implicit_terms(s)
        g = c.linear_geopotential(lin.temp, lin.surface)[0, :, 0]
        ref = -c.vm_c2[m] * c.vm_E[:, m]
        assert (g - ref).abs().max() < 1e-3 * ref.abs().max()


def test_machenhauer_converges_and_keeps_slow_fields(sigma_core, mesh, ops):
    core, oro = sigma_core
    s0 = _warm_bubble(core, oro, mesh, ops.mass.shape[0])
    i0 = imbalance(core, s0).item()
    s1 = machenhauer(core, s0, n_iter=1)
    s3 = machenhauer(core, s0, n_iter=3)
    i1, i3 = imbalance(core, s1).item(), imbalance(core, s3).item()
    # contraction is fastest in the first sweep; later sweeps are limited by T_ref ≠ T and terrain (Λ is
    # the linearisation about a flat, resting reference)
    assert i1 < 0.2 * i0 and i3 < 0.9 * i1, (i0, i1, i3)
    # vorticity and moisture are slow coordinates: untouched
    assert torch.equal(s3.zeta, s0.zeta) and torch.equal(s3.q, s0.q)
    # slow modes are untouched too: the update lives in the fast-mode subspace
    mask = fast_mode_mask(core)
    d_hat = core._vmat(core.vm_Einv, s3.div - s0.div) @ core.hm_fwd
    assert (d_hat * ~mask).abs().max() < 1e-4 * d_hat.abs().max()


def test_balanced_rest_state_is_a_fixed_point(sigma_core, mesh, ops):
    core, oro = sigma_core
    s0 = _rest(core, oro, ops.mass.shape[0])
    s1 = machenhauer(core, s0)
    # float32 round-off of the dense mode transforms only (ulp(280 K) = 3e-5, ulp(ln 1e5) = 1e-6)
    assert (s1.div - s0.div).abs().max() < 1e-9
    assert (s1.temp - s0.temp).abs().max() < 5e-3 and (s1.lnps - s0.lnps).abs().max() < 2e-5


def test_initialisation_removes_surface_pressure_noise(sigma_core, mesh, ops):
    """Noise parameter N₁ = ⟨|∂pₛ/∂t|⟩ over the first 6 h (Lynch & Huang 1992) drops after initialisation."""
    core, oro = sigma_core
    s0 = _warm_bubble(core, oro, mesh, ops.mass.shape[0])

    def n1(s):
        out = []
        for _ in range(6):
            s_new = core.integrate(s, 3600.0, 1)
            out.append((s_new.lnps.exp() - s.lnps.exp()).abs().mean().item())
            s = s_new
        return np.mean(out)

    # here 36 → 25 Pa/h: what remains is the slow (period > 12 h) internal-mode adjustment of the bubble.
    # On ERA5 2018 states the same initialisation takes N₁ from 1.1 to 0.35 hPa/h (docs/design.md §10).
    assert n1(machenhauer(core, s0)) < 0.8 * n1(s0)


def test_helmholtz_identities(sigma_core, ops):
    """(I − H⁻¹)/c² = γ²(−Δ)H⁻¹ with H = I − γ²c²Δ: the soft cutoff needs no eigenmodes or Δ⁻¹."""
    from ncore.dynamics.initialization import helmholtz_vmodes

    core, _ = sigma_core
    L, V = core.vm_E.shape[0], ops.mass.shape[0]
    gamma = 6 * 3600 / (2 * np.pi)
    r = torch.randn(1, L, V, generator=torch.Generator().manual_seed(1), dtype=torch.float64).float()
    r = r - (r * ops.mass).sum(-1, keepdim=True) / ops.mass.sum()
    h = helmholtz_vmodes(core, r, gamma)
    # H h = r
    back = h - gamma**2 * core.vm_c2[:, None] * ops.laplacian(h)
    assert (back - r).abs().max() < 1e-3 * r.abs().max()
    m = 2  # an internal mode with c² > 0
    lhs = (r[:, m] - h[:, m]) / core.vm_c2[m]
    rhs = -(gamma**2) * ops.laplacian(h[:, m])
    assert (lhs - rhs).abs().max() < 1e-3 * rhs.abs().max()


def test_helmholtz_variant_balances_without_eigenmodes(sigma_core, mesh, ops):
    """The solver-agnostic variant (only Helmholtz solves, as with a sparse LU) also removes the fast part."""
    core, oro = sigma_core
    s0 = _warm_bubble(core, oro, mesh, ops.mass.shape[0])
    sh = machenhauer(core, s0, method="helmholtz")
    assert imbalance(core, sh, 6.0).item() < 0.25 * imbalance(core, s0, 6.0).item()
    assert torch.equal(sh.zeta, s0.zeta) and torch.equal(sh.q, s0.q)


def test_diabatic_nnmi_balances_the_forced_system(sigma_core, mesh, ops):
    """Diabatic NNMI (Smith & Stechmann 2017: latent heating is part of the balanced dynamics): with a steady
    heating Q the iteration finds the root set of the forced fast tendency, which the adiabatic root set misses."""
    core, oro = sigma_core
    s0 = _warm_bubble(core, oro, mesh, ops.mass.shape[0])
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    L = len(core.sigma)
    prof = torch.sin(torch.pi * torch.as_tensor(core.sigma, dtype=torch.float32)).clamp_min(0)[:, None]
    heat = 5.0 / 86400 * prof * torch.exp(-((lat - 0.2) ** 2 + (lon - 2.0) ** 2) / 0.03)  # 5 K/day, deep column
    zero = s0.map(torch.zeros_like)
    q_tend = zero.with_fields(temp=heat[None].expand(1, L, -1).contiguous())
    forcing = lambda s: q_tend  # noqa: E731
    s_ad = machenhauer(core, s0)
    s_di = machenhauer(core, s0, n_iter=6, relax=0.5, forcing=forcing)  # full steps overshoot (period-2 swing)
    i_ad = imbalance(core, s_ad, forcing=forcing).item()
    i_di = imbalance(core, s_di, forcing=forcing).item()
    assert i_di < 0.5 * i_ad, (i_ad, i_di)
    # the heating drives a divergent circulation (low-level convergence, upper divergence) that is kept
    assert (s_di.div - s_ad.div).abs().max() > 1e-7
    assert torch.equal(s_di.zeta, s0.zeta) and torch.equal(s_di.q, s0.q)
