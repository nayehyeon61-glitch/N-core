"""The Π law as a complex-linear map on a Kähler phase space (design.md §28).

Geometry. The sphere is the Riemann sphere and the planet's rotation is the Möbius map z ↦ e^{iα}z (Needham, Visual
Complex Analysis, ch. 6: spatial rotations as Möbius transformations). A field on a latitude circle is the boundary
value of the real part of a function holomorphic in the disc, F(z) = Σ_{m≥0} ψ_m zᵐ; its harmonic conjugate (the
field a quarter wavelength to the east) is the imaginary part, and ∂_λ acts on the coefficients as i m. The mode
coefficients of one degree n and zonal wavenumber m are then a complex vector ψ ∈ C^P (P components: levels of ζ, T
and ln pₛ), a flat Kähler space with

    metric  g = the energy metric W_n (ψ̃ = W^½ ψ, |ψ̃|² = 2 × anomaly energy),
    complex structure  J = i (the zonal quadrature),   Kähler form  ω = Im⟨·, ·⟩.

A law that is a function of the degree and of the rotation generator, d = A x + R ∂_λx + S ∂_λ²x, commutes with J:
it is the complex matrix G(m) = A + i m R − m² S ∈ GL(P, C) (Hori et al., Mirror Symmetry, ex. 5.4.1). It is an
amplitwist (Needham ch. 4): in the energy metric

    G̃(m) = −i Ĥ(m) − Γ(m),    Ĥ = Ĥ†  (twist: conversion and propagation, a Kähler isometry in u(P): it keeps
                                          the energy, J and ω),
                               Γ = Γ†  (amplification: annihilation where Γ > 0, stimulated creation where Γ < 0).

u(P) = u(1) ⊕ su(P): the trace of Ĥ is a common phase rate of all components (a drift along the planet's rotation,
which converts nothing); the traceless part keeps the holomorphic volume dψ₁ ∧ … ∧ dψ_P as well (the Calabi–Yau
condition, SU(P)) and is the conversion between the components. In the log-polar coordinates of a normal mode,
log ψ_k = ln|ψ_k| + i arg ψ_k (the dual coordinate of the T-duality on a phase, Mirror Symmetry §20.3: Re Y = |φ|²,
Im Y = the dual phase), the law is additive: d log ψ_k/dt = −γ_k − i ω_k.

In real form the three terms of each part are (K̃ = W^½ K W^-½ for a block K, sym/anti in the energy metric)

    conversion        anti(Ã) x + sym(R̃) ∂_λx + anti(S̃) ∂_λ²x      (energy-conserving: ⟨x̃, ·⟩ = 0)
    annihilation      −Γ₀⁺ x,   stimulated creation  +Γ₀⁻ x          (sym(Ã) = Γ₀⁻ − Γ₀⁺, both positive)
    odd               anti(R̃) ∂_λx + sym(S̃) ∂_λ²x                  (the m-dependent part of Γ)

and, for a law on the phase space (x, Π) with the conjugate momentum Π (``pifield``: the leaky integral of the
core's own tendency), the momentum part C Π + E ∂_λΠ.

The second way to deform the dynamics and keep the structure is to change the Kähler metric instead of the
Hamiltonian (the two families of deformations that mirror symmetry exchanges: of the Kähler form and of the complex
structure). The metric part of a law scales the core's own change c of a sub-step without delay, x ← x + (K c +
E ∂_λc), i.e. the core moves by M(m) c with M(m) = 1 + K̃ + i m Ẽ. If M is Hermitian and positive in the energy
metric, the scaled flow of an energy-conserving core is an isometry of the deformed Kähler metric g′ = g M⁻¹: it
conserves ⟨x̃, M⁻¹x̃⟩ and creates nothing (``metric_parts``: hermitian = sym(K̃) + i m anti(Ẽ), the rest is not).
Hermitian is not enough: where M has a negative eigenvalue the core's change is reversed and g′ is indefinite (no
longer an energy), so ``PiField(metric="kahler")`` keeps the eigenvalues of 1 + sym(K̃) inside bounds and scales the
rotation part until M(m) is positive for every |m| ≤ n (the fitted law of §28.5 reverses 0.4 % of the directions).
The same response taken with a delay (the conjugate momentum with a lifetime τ, the factor 1/(1 + iωτ)) rotates a
conversion iω into a growth κω²τ/(1 + ω²τ²): it is not a positive-real function, and the forecasts blow up (§28.6).
"""
from __future__ import annotations

import torch

from ncore.dynamics.sigma import GRAVITY

__all__ = ["T_REF", "P_REF", "energy_weights", "blocks", "kahler_parts", "metric_parts", "generator", "amplitwist",
           "PARTS"]

T_REF, P_REF = 280.0, 1.0e5
PARTS = ("conversion", "annihilation", "stimulated", "odd", "momentum", "metric")


def energy_weights(core, rows: dict, n: int) -> torch.Tensor:
    """[P]: the moist total-energy metric (Ehrendorfer, Errico & Raeder 1999; the g of design.md §25) on the mode
    coefficients of degree n, E = ½ Σ W_a x_a² (J/m² × area): KE a²/(n(n+1)) Δm for ζ and δ, c_p/T_r Δm for T,
    L²/(c_p T_r) Δm for q, R T_r p_r/g for ln pₛ. ``rows``: the layout of the components (``pifield.layout``)."""
    from ncore.dynamics.moisture import LATENT_HEAT
    from ncore.dynamics.primitive import CP_DRY, R_DRY
    dm = core.dsigma.double() * P_REF / GRAVITY
    a2 = float(core.ops.mesh.radius) ** 2
    w = torch.zeros(max(r.stop for r in rows.values()), dtype=torch.float64)
    for f, r in rows.items():
        w[r] = {"zeta": dm * a2 / (n * (n + 1)), "div": dm * a2 / (n * (n + 1)), "temp": dm * CP_DRY / T_REF,
                "q": dm * LATENT_HEAT**2 / (CP_DRY * T_REF), "lnps": torch.tensor([R_DRY * T_REF * P_REF / GRAVITY])}[f]
    return w


def blocks(Bn: torch.Tensor, kinds) -> dict:
    """The law of one degree [P, R] (physical units, per day) as its blocks {kind: [P, P]}."""
    P = Bn.shape[0]
    return {k: Bn[:, i * P:(i + 1) * P].double() for i, k in enumerate(kinds)}


def _sym(a):
    return (a + a.T) / 2


def _anti(a):
    return (a - a.T) / 2


def kahler_parts(Bn: torch.Tensor, kinds, h: torch.Tensor) -> dict:
    """Split the law of one degree, Bn [P, R] in physical units with ``h`` = W_n^½ [P], into its Kähler parts:
    {part: [P, R]} (physical units, the same regressor layout; they add up to Bn)."""
    P = Bn.shape[0]
    blk = blocks(Bn, kinds)
    if h.device != Bn.device:
        h = h.to(Bn.device)
    to = lambda g: h[:, None] * g / h[None, :]  # noqa: E731   K̃ = W^½ K W^-½
    back = lambda g: g / h[:, None] * h[None, :]  # noqa: E731
    out = {p: {k: torch.zeros(P, P, dtype=torch.float64, device=Bn.device) for k in kinds} for p in PARTS}
    if "x" in blk:
        a = to(blk["x"])
        out["conversion"]["x"] = back(_anti(a))
        ev, U = torch.linalg.eigh(_sym(a))
        out["stimulated"]["x"] = back((U * ev.clamp_min(0)) @ U.T)
        out["annihilation"]["x"] = back((U * ev.clamp_max(0)) @ U.T)
    if "dx" in blk:
        r = to(blk["dx"])
        out["conversion"]["dx"], out["odd"]["dx"] = back(_sym(r)), back(_anti(r))
    if "ddx" in blk:
        s = to(blk["ddx"])
        out["conversion"]["ddx"], out["odd"]["ddx"] = back(_anti(s)), back(_sym(s))
    for k in ("v", "dv"):
        if k in blk:
            out["momentum"][k] = blk[k]
    for k in ("c", "dc"):
        if k in blk:
            out["metric"][k] = blk[k]
    return {p: torch.cat([out[p][k] for k in kinds], 1) for p in PARTS}


def metric_parts(Bn: torch.Tensor, kinds, h: torch.Tensor) -> dict:
    """The metric part of the law of one degree (its blocks on the core's own change c and on ∂_λc) split into
    {"hermitian", "rest"}, each as the pair (K [P, P], E [P, P]) in physical units. Hermitian: M(m) − 1 = sym(K̃) +
    i m anti(Ẽ), a deformation of the Kähler metric; rest: anti(K̃) + i m sym(Ẽ)."""
    P = Bn.shape[0]
    blk = blocks(Bn, kinds)
    to = lambda g: h[:, None] * g / h[None, :]  # noqa: E731
    back = lambda g: g / h[:, None] * h[None, :]  # noqa: E731
    z = torch.zeros(P, P, dtype=torch.float64)
    k, e = to(blk.get("c", z)), to(blk.get("dc", z))
    return {"hermitian": (back(_sym(k)), back(_anti(e))), "rest": (back(_anti(k)), back(_sym(e)))}


def generator(Bn: torch.Tensor, kinds, h: torch.Tensor, m: int, momentum: bool = False,
              metric: bool = False) -> torch.Tensor:
    """The complex matrix of the law of one degree on the amplitudes of zonal wavenumber m, in the energy metric:
    G̃(m) = Ã + i m R̃ − m² S̃ (``momentum``: the matrix on the momentum instead, C̃ + i m Ẽ; ``metric``: the
    matrix on the core's own change, K̃ + i m Ẽ = M(m) − 1)."""
    blk = blocks(Bn, kinds)
    to = lambda g: (h[:, None] * g / h[None, :]).to(torch.complex128)  # noqa: E731
    P = Bn.shape[0]
    G = torch.zeros(P, P, dtype=torch.complex128)
    if momentum or metric:
        a, b = ("v", "dv") if momentum else ("c", "dc")
        if a in blk:
            G = G + to(blk[a])
        if b in blk:
            G = G + 1j * m * to(blk[b])
        return G
    if "x" in blk:
        G = G + to(blk["x"])
    if "dx" in blk:
        G = G + 1j * m * to(blk["dx"])
    if "ddx" in blk:
        G = G - m * m * to(blk["ddx"])
    return G


def amplitwist(G: torch.Tensor):
    """G = −i Ĥ − Γ with Ĥ, Γ Hermitian: (Ĥ, Γ, trace of Ĥ / P = the u(1) phase rate)."""
    Gh = G.conj().T
    H = 1j * (G - Gh) / 2
    Gam = -(G + Gh) / 2
    return H, Gam, float(torch.diagonal(H).real.mean())
