"""The Helmholtz equation of the implicit step without dense matrices (design.md §65.75).

    (1 + γ² c_m² L) x_m = b_m ,      L = −Δ_A ≥ 0  (A's cell Laplacian, symmetric in the cells' areas),

one equation for every vertical mode m of speed c_m. The core's first form solves it in the eigenmodes of L: three
matrices of V × V numbers, 7 MB on mesh level 3, 0.4 GB each on level 5 and 6.7 GB each on level 6, where their making
alone (V³) takes days. The spectrum of the operator is known beforehand, [1, 1 + γ² c_m² λ_max], and at the steps the
explicit part allows it is short (the fastest gravity wave crosses about a cell and a half in γ), so the Chebyshev
iteration does it in a fixed small number of applications of the 7-point stencil:

    x_{k+1} = x_k + ρ_{k+1}ρ_k (x_k − x_{k−1}) + (2ρ_{k+1}/δ)(b − x_k − γ²c² L x_k),   θ = 1 + a/2, δ = a/2,
    ρ_0 = δ/θ, ρ_{k+1} = 1/(2θ/δ − ρ_k),      ‖x_k − x‖ ≤ ‖x‖ / T_k(θ/δ).

There are no inner products (nothing to wait for on a GPU, and the same sums on every run), and the count follows from
the bound. The vertical modes come in the order of falling speed: the slow ones are done after a few steps and leave the
iteration (13 modes cost as much as about 4 of the fastest)."""

from __future__ import annotations

import math

import torch


def iterations(a: float, tol: float) -> int:
    """How many steps bring the relative error under ``tol`` for the spectrum [1, 1 + a]: T_k(1 + 2/a) ≥ 1/tol."""
    if a <= tol:
        return 0
    return max(1, math.ceil(math.acosh(1.0 / tol) / math.acosh(1.0 + 2.0 / a)))


class Chebyshev:
    """x = (1 + γ² c_m² L)⁻¹ b for b [..., M, V] with M vertical modes of squared speeds ``c2`` (not increasing) and
    ``lap`` = Δ_A = −L, a function of the last dimension, whose largest eigenvalue in size is ``lam``."""

    def __init__(self, lap, c2, lam: float):
        c2 = [float(c) for c in c2]
        if any(b > a for a, b in zip(c2, c2[1:])):
            raise ValueError("the vertical modes must come in the order of falling speed")
        self.lap, self.c2, self.lam = lap, c2, float(lam) * 1.01  # a hair above the largest eigenvalue: eigsh's tolerance
        self._plans = {}

    def plan(self, gamma: float, tol: float):
        """[(modes still at work, a [n, 1], momentum [n, 1], step [n, 1])] of every step, as plain numbers."""
        key = (float(gamma), float(tol))
        if key not in self._plans:
            a = [gamma * gamma * c * self.lam for c in self.c2]
            count = [iterations(x, tol) for x in a]
            rho = [x / (2.0 + x) for x in a]  # δ/θ
            steps = []
            for k in range(max(count, default=0)):
                n = sum(c > k for c in count)
                if k == 0:
                    mom, step = [0.0] * n, [2.0 / (2.0 + x) for x in a[:n]]  # the first step from zero: b/θ
                else:
                    new = [1.0 / (2.0 * (2.0 + x) / x - r) for x, r in zip(a[:n], rho)]
                    mom, step = [p * r for p, r in zip(new, rho)], [4.0 * p / x for p, x in zip(new, a)]
                    rho[:n] = new
                steps.append((n, [gamma * gamma * c for c in self.c2[:n]], mom, step))
            self._plans[key] = steps
        return self._plans[key]

    def __call__(self, b: torch.Tensor, gamma: float, tol: float = 1e-6) -> torch.Tensor:
        steps = self.plan(gamma, tol)
        M = b.shape[-2]
        if M != len(self.c2):
            raise ValueError(f"{M} modes, the equation has {len(self.c2)}")
        col = lambda v: b.new_tensor(v).unsqueeze(-1)  # noqa: E731
        done, x, old = [], None, None
        n = steps[0][0] if steps else 0
        done.append(b[..., n:, :])  # the modes that do not move: 1 + a = 1
        b = b[..., :n, :]
        for k, (m, g, mom, step) in enumerate(steps):
            if k == 0:
                x, old = col(step) * b, torch.zeros_like(b)
                continue
            if m < n:
                done.append(x[..., m:, :])
                x, old, b, n = x[..., :m, :], old[..., :m, :], b[..., :m, :], m
            r = b - x + col(g) * self.lap(x)
            x, old = x + col(mom) * (x - old) + col(step) * r, x
        return torch.cat(([x] if n else []) + done[::-1], -2)
