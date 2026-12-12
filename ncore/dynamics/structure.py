"""State-evolution diagnostics of the σ core (design.md §20): which discrete terms create or destroy the invariants
of the adiabatic, inviscid primitive equations.

For a state S and the semi-discrete dynamics dS/dt = F(S) = Σ_term F_term(S), the rate of an invariant I is
⟨∇I(S), F(S)⟩ (exact, by automatic differentiation of the core's own discrete I), and its split over the terms of F
shows where the discrete structure breaks: in the continuum every invariant's rate is zero, and the terms pair up
(e.g. the kinetic-energy loss of the pressure-gradient work equals the gain of the ω α conversion).

Invariants (all as the core defines them, on σ layers of mass dm = pₛ Δσ dA / g):
    mass      M = ∫ pₛ/g dA                                     (Casimir)
    energy    E = ∫∫ (K + c_p T) dm + ∫ Φₛ pₛ/g dA              (Hamiltonian)
    aam       L = ∫∫ (a cosφ u_λ + Ω a² cos²φ) dm              (Noether charge of the axial rotation)
    entropy   S = ∫∫ c_p ln θ dm,  θ = T (p₀/σpₛ)^κ              (Casimir of the adiabatic flow)
    tracer    Q = ∫∫ q dm                                       (Casimir)
"""
from __future__ import annotations

import torch

from ncore.dynamics.primitive import CP_DRY, GRAVITY, KAPPA, OMEGA, R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState

INVARIANTS = ("mass", "energy", "aam", "entropy", "tracer")


def _zero(s: SigmaState) -> SigmaState:
    return SigmaState(*(torch.zeros_like(x) for x in (s.zeta, s.div, s.temp, s.q, s.lnps)))


def tendency_terms(core: SigmaPrimitiveEquations, s: SigmaState) -> dict[str, SigmaState]:
    """The adiabatic, inviscid tendency of the sb81 σ core split into its terms (they sum to ``core.tendency`` with
    ν = 0 and no Casimir dissipation)."""
    assert core.vertical_scheme == "sb81"
    o = core.ops
    J, D, Gd = o.jacobian, o.div_flux, o.grad_dot
    psi, chi = core.streamfunctions(s)
    eta = s.zeta + core.f
    phi = core.geopotential(s.temp, s.q)
    tv = core.virtual_temperature(s.temp, s.q)
    ke = o.kinetic_energy(psi, chi)
    _, sdot, omega_p, dlnps, _ = core.vertical(s, psi, chi)
    lnps = s.lnps.unsqueeze(-2).expand_as(s.temp)
    z = _zero(s)
    out = {}

    def put(name, **kw):
        out[name] = SigmaState(kw.get("zeta", z.zeta), kw.get("div", z.div), kw.get("temp", z.temp), kw.get("q", z.q),
                               kw.get("lnps", z.lnps))

    put("vorticity_flux", zeta=-J(psi, eta) - D(eta, chi), div=D(eta, psi) + J(eta, chi))
    put("ke_gradient", div=-o.laplacian(ke))
    put("pgf_phi", div=-o.laplacian(phi))
    put("pgf_lnps", zeta=-R_DRY * J(tv, lnps), div=-R_DRY * D(tv, lnps))
    put("t_advection", temp=-J(psi, s.temp) - Gd(chi, s.temp))
    put("conversion", temp=KAPPA * s.temp * omega_p)
    put("q_advection", q=-J(psi, s.q) - Gd(chi, s.q))
    psi_h, chi_h = core._half_diff(psi), core._half_diff(chi)
    put("momentum_vadv", zeta=-core._to_centres(D(sdot, psi_h) + J(sdot, chi_h)),
        div=-core._to_centres(J(psi_h, sdot) + D(sdot, chi_h)))
    put("t_vadv", temp=core.vertical_advection(sdot, s.temp))
    put("q_vadv", q=core.vertical_advection(sdot, s.q))
    put("continuity", lnps=dlnps)
    return out


def invariants(core: SigmaPrimitiveEquations, s: SigmaState) -> dict[str, torch.Tensor]:
    """[B] values of the invariants (SI units: kg, J, kg m²/s, J/K, kg)."""
    o = core.ops
    a = o.mesh.radius if hasattr(o, "mesh") else 6.371e6
    ps = torch.exp(s.lnps)
    dm = ps.unsqueeze(-2) * core.dsigma[:, None] / GRAVITY  # [B, L, V] kg/m²
    psi, chi = core.streamfunctions(s)
    xyz = o.unit_xyz.to(s.zeta.dtype)  # [V, 3] unit vectors
    u = o.velocity_xyz(psi, chi)  # [B, L, V, 3]
    east = torch.stack([-xyz[:, 1], xyz[:, 0], torch.zeros_like(xyz[:, 0])], -1)  # k × r̂ (= cosφ λ̂)
    coslat2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    m_rel = a * (u * east).sum(-1)  # a cosφ u_λ
    m_om = OMEGA * a**2 * coslat2
    theta = s.temp * (1e5 / (core.sigma[:, None] * ps.unsqueeze(-2))) ** KAPPA
    col = lambda f: (dm * f).sum(-2)  # noqa: E731
    return {
        "mass": o.integrate(ps / GRAVITY),
        "energy": core.total_energy(s),
        "aam": o.integrate(col(m_rel + m_om)),
        "entropy": o.integrate(col(CP_DRY * torch.log(theta))),
        "tracer": o.integrate(col(s.q)),
    }


def invariant_rates(core: SigmaPrimitiveEquations, s: SigmaState,
                    terms: dict[str, SigmaState] | None = None) -> dict[str, dict[str, torch.Tensor]]:
    """{invariant: {term: ⟨∇I(S), F_term(S)⟩ [B]}} plus "total"; ``terms`` default: ``tendency_terms``."""
    terms = tendency_terms(core, s) if terms is None else terms
    leaves = [x.detach().clone().requires_grad_(True) for x in (s.zeta, s.div, s.temp, s.q, s.lnps)]
    inv = invariants(core, SigmaState(*leaves))
    out = {}
    for name, val in inv.items():
        grads = torch.autograd.grad(val.sum(), leaves, retain_graph=True, allow_unused=True)
        grads = [torch.zeros_like(x) if g is None else g for g, x in zip(grads, leaves)]
        rates = {}
        for tname, t in terms.items():
            r = sum((g * f).flatten(1).sum(1) for g, f in zip(grads, (t.zeta, t.div, t.temp, t.q, t.lnps)))
            rates[tname] = r.detach()
        rates["total"] = sum(rates.values())
        out[name] = rates
    return out


def rate_scales(core: SigmaPrimitiveEquations, s: SigmaState) -> dict[str, torch.Tensor]:
    """Natural units for reporting: energy and entropy per unit Earth area (W/m², W/m²/K), the rest as a fraction
    of the invariant per day."""
    inv = invariants(core, s)
    area = core.ops.integrate(torch.ones_like(s.lnps[:1]))[0]
    return {"mass": inv["mass"].abs() / 86400, "energy": area.expand_as(inv["energy"]),
            "aam": inv["aam"].abs() / 86400, "entropy": area.expand_as(inv["entropy"]),
            "tracer": inv["tracer"].abs().clamp_min(1e-30) / 86400}
