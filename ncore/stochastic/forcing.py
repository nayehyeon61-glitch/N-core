"""Stochastic term of the core:  dS = [Dyn(S) + Phys_θ(S)] dt + Σ_θ dW   (Itô).

``Σ_θ`` is diagonal per variable and level with learned amplitude; ``dW`` is the Q-Wiener process of
:mod:`ncore.stochastic.wiener` (independent across variables and levels). The integrator adds
``Σ_θ ΔW_k`` after each deterministic sub-step with Σ evaluated at the *start* of the step — the
non-anticipating (Itô) choice, i.e. Euler–Maruyama for the stochastic part.

Units: an amplitude of 1 gives, over one model step T, a noise standard deviation equal to the
typical T-change of that variable (``tscale·T``):  ΔS = a · tscale · √T · ΔW,  Var[ΣΔW] = T.

Itô's formula gives the energy the noise injects: for E = ½∫S² dA, dE = ⟨S, dS⟩ + ½ Tr(ΣQΣᵀ) dt —
the second (Itô correction) term is a deterministic source that Stratonovich calculus would hide.
"""

from __future__ import annotations

import torch
from torch import nn

from ncore.dynamics import CoreState
from ncore.stochastic.wiener import ManifoldWiener

FIELDS = ("zeta", "div", "temp", "q", "surface")  # "surface": Φ_b (isobaric) or ln pₛ (σ)


class StochasticForcing(nn.Module):
    def __init__(self, core, n_levels: int, length_scale_m: float = 1.5e6, init_amplitude: float = 0.05):
        super().__init__()
        self.wiener = ManifoldWiener(core.hm_inv, core.hm_mu, core.ops.mass, length_scale_m)
        init = torch.log(torch.tensor(init_amplitude))
        self.log_amp = nn.ParameterDict(
            {f: nn.Parameter(init.repeat(n_levels if f != "surface" else 1)) for f in FIELDS}
        )
        self.generator: torch.Generator | None = None

    def increment(self, s: CoreState, dt: float, step_seconds: float, tscale: dict[str, torch.Tensor]) -> CoreState:
        out = []
        for f in FIELDS:
            x = getattr(s, f)
            dW = self.wiener.increment(tuple(x.shape[:-1]), dt, self.generator)
            amp = self.log_amp[f].exp() * tscale[f] * step_seconds**0.5
            out.append(dW * (amp[:, None] if f != "surface" else amp))
        return type(s)(*out)
