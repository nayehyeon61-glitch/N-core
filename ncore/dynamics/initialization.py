"""Slow-manifold initialisation: put the encoded state on (an approximation of) the slow invariant manifold.

Why
---
Separate the state into the gravity-wave coordinates ``y`` (divergence δ and the linear geopotential g,
per vertical mode m and Laplace–Beltrami mode k) and the slow coordinates ``x`` (vorticity, the
non-gravity part of T/ln pₛ, q).  On every gravity-wave coordinate the core reads

    ẏ_mk = Λ_mk y_mk + N_mk(x, y),       Λ_mk = [[0, μ_k], [−c_m², 0]],   |ω_mk| = c_m √μ_k,

so for fast modes (|ω| ≫ the advective rates of N) this is a singularly perturbed system
ε ẏ = g(x, y) with ε = 1/|ω|.  Nipp & Stoffer (*Invariant Manifolds in Discrete and Continuous
Dynamical Systems*, ch. 10) show that such a system has an invariant manifold y = h(x, ε) that is
O(ε)-close to the root set g(x, h) = 0 (attractive when the fast part is damped, hyperbolic/centre-like
otherwise), and ch. 11 that a stiff Runge–Kutta method — the SIL3 IMEX scheme here treats Λ implicitly —
has its own invariant manifold O(ε)-close to it.  A state that is *off* that manifold excites the
fast oscillations: the 6-hour "shock" in the pure core forecast.

What
----
Machenhauer's (1977) nonlinear normal-mode iteration is the fixed-point (graph-transform) iteration for
the root set ``ẏ = 0``.  With the exact linear part Λ inverted per mode,

    y ← y − Λ⁻¹ ẏ(x, y)       (only modes with c_m √μ_k > ω_c),

which for one (δ, g) pair gives

    Δδ̂ = ġ̂ / c_m²,      Δĝ = − δ̇̂ / μ_k.

Δg is realised through the gravity-wave eigenvectors in (T, surface): with δ' = E α the linear response
(T', s') = (A δ', b·δ') changes g by G_v δ' = −E c² α, so α = δ̇̂ /(μ c²) and (ΔT, Δs) is the core's own
``implicit_terms`` applied to δ' = E α — no extra operator is introduced.  Vorticity and q are left
untouched (they are slow coordinates).  The tendency uses the adiabatic core (hyperdiffusion switched
off), as in classical NNMI.

Diabatic (moist) slow manifold
------------------------------
Smith & Stechmann (2017, J. Atmos. Sci. 74) show that with phase changes the balanced state is fixed by PV *and*
a moist variable M, and that the saturated/unsaturated interface is part of the balance: latent heating belongs to
the slow dynamics, not to the gravity waves. The adiabatic root set ẏ_fast = 0 instead removes the divergent
circulation that the heating drives (the "spin-up" of precipitation after adiabatic NNMI). With ``forcing`` (a
callable s ↦ tendency, e.g. the column physics of the fibres) the iteration is done on the forced system
ẏ = Λy + N(x, y) + Q(x, y), whose root set is the slow manifold of the moist dynamics (diabatic NNMI).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch


@contextmanager
def _adiabatic(core):
    nu = core.nu
    core.nu = 0.0
    try:
        yield core
    finally:
        core.nu = nu


def fast_mode_mask(core, period_cutoff_h: float = 12.0) -> torch.Tensor:
    """[L modes, V modes] boolean: gravity modes with period shorter than the cutoff."""
    omega_c = 2 * math.pi / (period_cutoff_h * 3600.0)
    c2, mu = core.vm_c2, core.hm_mu
    freq2 = c2[:, None] * mu[None, :]
    rel = 1e-8 * c2.max()
    return (freq2 > omega_c**2) & (c2[:, None] > rel) & (mu[None, :] > 0)


def _tendency(core, s, forcing=None):
    with _adiabatic(core):
        F = core.tendency(s)
    if forcing is not None:  # diabatic: the slow manifold of the forced system
        Q = forcing(s)
        F = F.with_fields(div=F.div + Q.div, temp=F.temp + Q.temp, **{F.surface_name: F.surface + Q.surface})
    return F


def gravity_mode_tendencies(core, s, forcing=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(δ̇̂, ġ̂) in vertical × horizontal mode space for the adiabatic (or forced) core tendency at s."""
    F = _tendency(core, s, forcing)
    g_dot = core.linear_geopotential(F.temp, F.surface)
    to_modes = lambda x: core._vmat(core.vm_Einv, x) @ core.hm_fwd  # noqa: E731
    return to_modes(F.div), to_modes(g_dot)


def imbalance(core, s, period_cutoff_h: float = 12.0, forcing=None) -> torch.Tensor:
    """Size of the fast-mode tendency, sqrt Σ_fast (δ̇̂²/μ + ġ̂²/c²) — the rate of change of the linear
    gravity-wave amplitude (energy norm).  Zero on the slow root set ẏ_fast = 0; one value per batch."""
    mask = fast_mode_mask(core, period_cutoff_h)
    dd, gd = gravity_mode_tendencies(core, s, forcing)
    one = torch.ones((), dtype=core.vm_c2.dtype)
    mu = torch.where(mask, core.hm_mu[None, :].expand_as(mask), one)
    c2 = torch.where(mask, core.vm_c2[:, None].expand_as(mask), one)
    e = torch.where(mask, dd**2 / mu + gd**2 / c2, 0.0)
    return e.sum((-2, -1)).sqrt()


def helmholtz_vmodes(core, r: torch.Tensor, gamma: float) -> torch.Tensor:
    """(I − γ² c_m² Δ)⁻¹ r for r in vertical-mode space [..., L, V] (grid in the horizontal): the Helmholtz
    operator of the IMEX implicit step.  A core may provide its own ``helmholtz_vmodes`` (e.g. a sparse LU
    on fine meshes); otherwise the dense Laplace–Beltrami eigenmodes are used."""
    if hasattr(core, "helmholtz_vmodes"):
        return core.helmholtz_vmodes(r, gamma)
    rh = r @ core.hm_fwd
    rh = rh / (1 + gamma**2 * core.vm_c2[:, None] * core.hm_mu[None, :])
    return rh @ core.hm_inv


DEFAULT_CUTOFF_H = {"modes": 12.0, "helmholtz": 6.0}  # best z500/wind skill on ERA5 2018 (docs/design.md §9.2)


def machenhauer(core, s, n_iter: int = 3, period_cutoff_h: float | None = None, relax: float = 1.0,
                method: str = "auto", forcing=None):
    """Return the state projected (iteratively) onto ẏ_fast = 0.  Differentiable; ``relax`` < 1 damps
    the update if the iteration is used far from balance.

    ``method="modes"``: sharp cutoff on the Laplace–Beltrami eigenmodes (needs the dense ``hm_*`` buffers).
    ``method="helmholtz"``: smooth cutoff w(ω) = ω²/(ω² + ω_c²), which needs only the Helmholtz solve
    H_m = I − γ² c_m² Δ with γ = 1/ω_c — the IMEX implicit operator — because
        w/c² ↔ (I − H_m⁻¹)/c_m²,     w/(μ c²) ↔ γ² H_m⁻¹,
    so no eigenmodes and no inverse Laplacian are required (sparse solvers on fine meshes).
    ``"auto"``: "modes" when the dense eigenmodes exist, else "helmholtz".
    ``period_cutoff_h=None``: 12 h for "modes", 6 h for "helmholtz" (its weight is still 0.5 at the cutoff).
    ``forcing``: optional callable s ↦ tendency state (diabatic NNMI, see the module docstring)."""
    if method == "auto":
        method = "modes" if hasattr(core, "hm_fwd") else "helmholtz"
    if period_cutoff_h is None:
        period_cutoff_h = DEFAULT_CUTOFF_H[method]
    if method == "helmholtz":
        return _machenhauer_helmholtz(core, s, n_iter, period_cutoff_h, relax, forcing)
    if method != "modes":
        raise ValueError(method)
    mask = fast_mode_mask(core, period_cutoff_h)
    one = torch.ones((), dtype=core.vm_c2.dtype)
    # 1/c² and 1/(μ c²) on the fast modes, 0 elsewhere (no 0·∞ on the null modes)
    inv_c2 = torch.where(mask, relax / torch.where(mask, core.vm_c2[:, None].expand_as(mask), one), 0.0)
    inv_muc2 = torch.where(mask, inv_c2 / torch.where(mask, core.hm_mu[None, :].expand_as(mask), one), 0.0)
    from_modes = lambda x: core._vmat(core.vm_E, x @ core.hm_inv)  # noqa: E731
    zero = s.map(torch.zeros_like)
    for _ in range(n_iter):
        dd, gd = gravity_mode_tendencies(core, s, forcing)
        d_delta = from_modes(gd * inv_c2)
        w = from_modes(dd * inv_muc2)
        lin = core.implicit_terms(zero.with_fields(div=w))
        surf = {s.surface_name: s.surface + lin.surface}
        s = s.with_fields(div=s.div + d_delta, temp=s.temp + lin.temp, **surf)
    return s


def _machenhauer_helmholtz(core, s, n_iter: int, period_cutoff_h: float, relax: float, forcing=None):
    gamma = period_cutoff_h * 3600.0 / (2 * math.pi)  # 1/ω_c
    c2 = core.vm_c2
    vmask = c2 > 1e-8 * c2.max()
    inv_c2 = torch.where(vmask, relax / torch.where(vmask, c2, torch.ones_like(c2)), 0.0)[:, None]
    g2 = torch.where(vmask, torch.full_like(c2, relax * gamma**2), 0.0)[:, None]
    to_v = lambda x: core._vmat(core.vm_Einv, x)  # noqa: E731
    from_v = lambda x: core._vmat(core.vm_E, x)  # noqa: E731
    zero = s.map(torch.zeros_like)
    for _ in range(n_iter):
        F = _tendency(core, s, forcing)
        dd = to_v(F.div)
        gd = to_v(core.linear_geopotential(F.temp, F.surface))
        d_delta = from_v((gd - helmholtz_vmodes(core, gd, gamma)) * inv_c2)
        w = from_v(helmholtz_vmodes(core, dd, gamma) * g2)
        lin = core.implicit_terms(zero.with_fields(div=w))
        surf = {s.surface_name: s.surface + lin.surface}
        s = s.with_fields(div=s.div + d_delta, temp=s.temp + lin.temp, **surf)
    return s
