"""Stochastic term of the core:  dS = [Dyn(S) + Phys_θ(S)] dt + Σ_θ dW   (Itô).

``Σ_θ`` is diagonal per variable and level with learned amplitude; ``dW`` is the Q-Wiener process of
:mod:`ncore.stochastic.wiener` (independent across variables and levels). The integrator adds
``Σ_θ ΔW_k`` after each deterministic sub-step with Σ evaluated at the *start* of the step — the
non-anticipating (Itô) choice, i.e. Euler–Maruyama for the stochastic part.

Units: an amplitude of 1 gives, over one model step T, a noise standard deviation equal to the
typical T-change of that variable (``tscale·T``):  ΔS = a · tscale · √T · ΔW,  Var[ΣΔW] = T.

Itô's formula gives the energy the noise injects: for E = ½∫S² dA, dE = ⟨S, dS⟩ + ½ Tr(ΣQΣᵀ) dt —
the second (Itô correction) term is a deterministic source that Stratonovich calculus would hide.

Itô vs Stratonovich (Émery, *Stochastic Calculus in Manifolds*, ch. VI–VII): the state lives in a vector
space of discrete 0-forms (vertex values), and Σ does not depend on S, so the Itô and Stratonovich
integrals coincide here and no connection is needed. A state-dependent Σ(S) (e.g. SPPT-type multiplicative
noise) would need the drift correction ½ Σ_i (∂Σ_i)Σ_i to switch interpretations; on a manifold-valued
state the Itô form additionally needs a connection (Schwartz morphism), which is why the point-valued
scheme in :mod:`ncore.stochastic.geometric_sde` uses Exp of the Levi-Civita connection.

Hypoelliptic (sub-Riemannian) noise: ``fields`` restricts the noise to a sub-bundle of the state space,
e.g. ``fields=("zeta",)`` forces the rotational wind only (the structure of stochastic kinetic-energy
backscatter). The diffusion is then degenerate, dS = A₀(S)dt + Σ_i A_i ∘ dW^i with {A_i} not spanning;
by Hörmander's theorem (Thalmaier, *Geometry of subelliptic diffusions*, in Barilari–Boscain–Sigalotti
vol. II; Baudoin in vol. I) the law still has a smooth density when the brackets [A₀, A_i], [A₀,[A₀, A_i]],
… span: the drift carries the vorticity noise into divergence (Coriolis, D(f, ψ)) and from there into
temperature and surface pressure (the gravity-wave terms). The variance of a field reached through k
brackets grows like t^(2k+1) at short times (Kolmogorov scaling) — tested in tests/test_hypoelliptic.py.
"""

from __future__ import annotations

import torch
from torch import nn

from ncore.dynamics import CoreState
from ncore.stochastic.wiener import ManifoldWiener

FIELDS = ("zeta", "div", "temp", "q", "surface")  # "surface": Φ_b (isobaric) or ln pₛ (σ)


class StochasticForcing(nn.Module):
    def __init__(self, core, n_levels: int, length_scale_m: float = 1.5e6, init_amplitude: float = 0.05,
                 fields: tuple[str, ...] = FIELDS):
        super().__init__()
        unknown = set(fields) - set(FIELDS)
        if unknown or not fields:
            raise ValueError(f"fields must be a non-empty subset of {FIELDS}, got {fields}")
        self.fields = tuple(f for f in FIELDS if f in fields)
        if not hasattr(core, "hm_inv"):
            raise NotImplementedError(
                "stochastic forcing needs the dense Laplace–Beltrami eigenbasis, which is only built with "
                "solver='dense' (mesh_level <= 4 by default); use stochastic=False on finer meshes or pass "
                "solver='dense' (needs O(V²) memory)")
        self.wiener = ManifoldWiener(core.hm_inv, core.hm_mu, core.ops.mass, length_scale_m)
        init = torch.log(torch.tensor(init_amplitude))
        self.log_amp = nn.ParameterDict(
            {f: nn.Parameter(init.repeat(n_levels if f != "surface" else 1)) for f in self.fields}
        )
        self.generator: torch.Generator | None = None

    def increment(self, s: CoreState, dt: float, step_seconds: float, tscale: dict[str, torch.Tensor]) -> CoreState:
        out = []
        for f in FIELDS:
            x = getattr(s, f)
            if f not in self.fields:
                out.append(torch.zeros_like(x))
                continue
            dW = self.wiener.increment(tuple(x.shape[:-1]), dt, self.generator)
            amp = self.log_amp[f].exp() * tscale[f] * step_seconds**0.5
            out.append(dW * (amp[:, None] if f != "surface" else amp))
        return type(s)(*out)
