"""Sparse direct solvers for the two elliptic problems of the core, for meshes where dense V×V matrices
(level ≥ 5: 10242² × 8 B per matrix, O(V³) set-up) dominate time and memory.

* Poisson  Δψ = ζ − ζ̄ on the mean-zero subspace:  Kψ = −M(ζ − ζ̄), the stiffness matrix with one vertex
  pinned (the right-hand side is compatible, so pinning only fixes the additive constant, which is then
  removed by the mass-weighted mean). Same operator as the dense pseudo-inverse P = Π(−K⁺M)Π.
* Helmholtz per vertical mode m:  (M + γ²c_m² K) δ = M r, i.e. (1 + γ²c_m² μ)⁻¹ on the Laplace–Beltrami
  eigenmodes, which is what the dense eigenbasis path computes.

Both are sparse LU factorisations (SuperLU, float64) computed once and reused; gradients go through
the transposed (here: same, symmetric) solve, so the solvers can sit inside trained models.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


def _solve(lu, b: torch.Tensor) -> torch.Tensor:
    """b [N, n] → x [N, n] with A x = b (columns are right-hand sides)."""
    x = lu.solve(b.detach().cpu().double().numpy())
    return torch.as_tensor(x, dtype=b.dtype, device=b.device)


class _Poisson(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, solver):
        ctx.solver = solver
        return solver._apply(x)

    @staticmethod
    def backward(ctx, g):
        return ctx.solver._apply_T(g), None


class PoissonSolver:
    def __init__(self, K: sp.spmatrix, mass: np.ndarray):
        K = sp.csc_matrix(K, dtype=np.float64)
        self.lu = spla.splu(K[1:, 1:].tocsc())
        self.m = torch.as_tensor(mass, dtype=torch.float64)
        self.w = self.m / self.m.sum()

    def _pinned(self, b: torch.Tensor) -> torch.Tensor:  # b [N, V] compatible → ψ [N, V], ψ_0 = 0
        y = _solve(self.lu, b[:, 1:].T).T
        return torch.cat([torch.zeros_like(y[:, :1]), y], 1)

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        f = x.reshape(-1, shp[-1])
        m, w = self.m.to(f), self.w.to(f)
        f = f - (f * w).sum(-1, keepdim=True)
        psi = self._pinned(-m * f)
        psi = psi - (psi * w).sum(-1, keepdim=True)
        return psi.reshape(shp)

    def _apply_T(self, g: torch.Tensor) -> torch.Tensor:  # Pᵀ = Πᵀ(−M K⁺)Πᵀ, Πᵀ g = g − w Σg
        shp = g.shape
        f = g.reshape(-1, shp[-1])
        m, w = self.m.to(f), self.w.to(f)
        f = f - w * f.sum(-1, keepdim=True)
        z = -m * self._pinned(f)
        z = z - w * z.sum(-1, keepdim=True)
        return z.reshape(shp)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return _Poisson.apply(x, self)


class _Helmholtz(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, solver, gamma):
        ctx.solver, ctx.gamma = solver, gamma
        return solver._apply(r, gamma, transpose=False)

    @staticmethod
    def backward(ctx, g):
        return ctx.solver._apply(g, ctx.gamma, transpose=True), None, None


class HelmholtzSolver:
    """r [..., L(modes), V] → δ̂ with (M + γ² c_m² K) δ̂_m = M r_m for every vertical mode m."""

    def __init__(self, K: sp.spmatrix, mass: np.ndarray, c2: np.ndarray):
        self.K = sp.csc_matrix(K, dtype=np.float64)
        self.M = sp.diags(np.asarray(mass, dtype=np.float64)).tocsc()
        self.m = torch.as_tensor(mass, dtype=torch.float64)
        self.c2 = np.asarray(c2, dtype=np.float64)
        self._lu: dict[tuple[float, int], object] = {}

    def _factor(self, gamma: float, k: int):
        key = (round(float(gamma), 9), k)
        if key not in self._lu:
            self._lu[key] = spla.splu((self.M + (gamma**2 * self.c2[k]) * self.K).tocsc())
        return self._lu[key]

    def _apply(self, r: torch.Tensor, gamma: float, transpose: bool) -> torch.Tensor:
        shp = r.shape
        f = r.reshape(-1, shp[-2], shp[-1])
        m = self.m.to(f)
        out = torch.empty_like(f)
        for k in range(shp[-2]):
            lu = self._factor(gamma, k)
            if transpose:  # (A⁻¹M)ᵀ = M A⁻¹
                out[:, k] = m * _solve(lu, f[:, k].T).T
            else:
                out[:, k] = _solve(lu, (m * f[:, k]).T).T
        return out.reshape(shp)

    def __call__(self, r: torch.Tensor, gamma: float) -> torch.Tensor:
        return _Helmholtz.apply(r, self, gamma)


def largest_eigenvalue(K: sp.spmatrix, mass: np.ndarray) -> float:
    """λ_max of M^{-1/2} K M^{-1/2} (= largest eigenvalue of −Δ)."""
    mi = sp.diags(1 / np.sqrt(mass))
    A = (mi @ sp.csr_matrix(K, dtype=np.float64) @ mi).tocsr()
    return float(spla.eigsh(A, k=1, which="LA", return_eigenvectors=False, tol=1e-8)[0])


def smallest_eigenvalues(K: sp.spmatrix, mass: np.ndarray, k: int = 4) -> np.ndarray:
    """The k smallest eigenvalues μ of K v = μ M v (0 = constants, then the l = 1 triplet, …)."""
    Kc = sp.csc_matrix(K, dtype=np.float64)
    shift = -1e-3 * abs(Kc.diagonal()).mean() / np.mean(mass)  # shift-invert just below 0 (K is singular)
    mu = spla.eigsh(Kc, k=k, M=sp.diags(np.asarray(mass, dtype=np.float64)).tocsc(), sigma=shift, which="LM",
                    return_eigenvectors=False)
    return np.sort(np.maximum(mu, 0))
