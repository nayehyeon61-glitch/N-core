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


def gravity_mode_tendencies(core, s) -> tuple[torch.Tensor, torch.Tensor]:
    """(δ̇̂, ġ̂) in vertical × horizontal mode space for the adiabatic core tendency at s."""
    with _adiabatic(core):
        F = core.tendency(s)
    g_dot = core.linear_geopotential(F.temp, F.surface)
    to_modes = lambda x: core._vmat(core.vm_Einv, x) @ core.hm_fwd  # noqa: E731
    return to_modes(F.div), to_modes(g_dot)


def imbalance(core, s, period_cutoff_h: float = 12.0) -> torch.Tensor:
    """Size of the fast-mode tendency, sqrt Σ_fast (δ̇̂²/μ + ġ̂²/c²) — the rate of change of the linear
    gravity-wave amplitude (energy norm).  Zero on the slow root set ẏ_fast = 0; one value per batch."""
    mask = fast_mode_mask(core, period_cutoff_h)
    dd, gd = gravity_mode_tendencies(core, s)
    one = torch.ones((), dtype=core.vm_c2.dtype)
    mu = torch.where(mask, core.hm_mu[None, :].expand_as(mask), one)
    c2 = torch.where(mask, core.vm_c2[:, None].expand_as(mask), one)
    e = torch.where(mask, dd**2 / mu + gd**2 / c2, 0.0)
    return e.sum((-2, -1)).sqrt()


def machenhauer(core, s, n_iter: int = 3, period_cutoff_h: float = 12.0, relax: float = 1.0):
    """Return the state projected (iteratively) onto ẏ_fast = 0.  Differentiable; ``relax`` < 1 damps
    the update if the iteration is used far from balance."""
    mask = fast_mode_mask(core, period_cutoff_h)
    one = torch.ones((), dtype=core.vm_c2.dtype)
    # 1/c² and 1/(μ c²) on the fast modes, 0 elsewhere (no 0·∞ on the null modes)
    inv_c2 = torch.where(mask, relax / torch.where(mask, core.vm_c2[:, None].expand_as(mask), one), 0.0)
    inv_muc2 = torch.where(mask, inv_c2 / torch.where(mask, core.hm_mu[None, :].expand_as(mask), one), 0.0)
    from_modes = lambda x: core._vmat(core.vm_E, x @ core.hm_inv)  # noqa: E731
    zero = s.map(torch.zeros_like)
    for _ in range(n_iter):
        dd, gd = gravity_mode_tendencies(core, s)
        d_delta = from_modes(gd * inv_c2)
        w = from_modes(dd * inv_muc2)
        lin = core.implicit_terms(zero.with_fields(div=w))
        surf = {s.surface_name: s.surface + lin.surface}
        s = s.with_fields(div=s.div + d_delta, temp=s.temp + lin.temp, **surf)
    return s
