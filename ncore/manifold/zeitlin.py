"""Zeitlin's su(N) truncation of 2-D vorticity dynamics on the sphere: the exact Lie–Poisson reference (design.md §20.5).

Every discretisation of the vorticity bracket on a mesh (the DEC Jacobian J(a, b) = ⋆(da ∧ db) of this package,
Arakawa's Jacobian, compatible finite elements) is antisymmetric and keeps energy and enstrophy, but none keeps the
Jacobi identity: the discrete bracket is only almost-Poisson (Cotter 2023, Acta Numerica §7; design.md §18.3), so
the higher Casimirs ∫ f(η) dA are not invariants of the discrete flow. The only known finite-dimensional
truncation that is an exact Lie–Poisson system is the quantisation of the sphere (Hoppe 1982; Zeitlin 1991, 2004;
Modin & Viviani 2020, JFM 884 A22): functions of degree < N become skew-Hermitian N×N matrices, the Poisson bracket
becomes the matrix commutator (an exact Lie bracket, so the Jacobi identity holds to round-off), and the N
Casimirs tr(Wᵏ) are kept exactly by the isospectral midpoint rule, a Lie–Poisson integrator.

Conventions (unit sphere; time in seconds, the radius cancels from ζ̇ = J(η, Δ⁻¹ζ)):
    spin s = (N − 1)/2, Sₖ the spin-s matrices, ħ = 2/√(N² − 1)
    x_k ↦ X_k = −iħ S_k                     ((1/ħ)[X_i, X_j] = ε_ijk X_k  ↔  {x_i, x_j} = ε_ijk x_k = J(x_i, x_j))
    Y_lm ↦ T_lm (highest weight T_ll ∝ −i(−1)ˡ S₊ˡ, lowered with ad S₋; Condon–Shortley phases): f ↦ −iH_f with
                                            H_f Hermitian (its eigenvalues ≈ the values of f), so real f ↦ skew-Hermitian
    ⟨F, G⟩ = (4π/N) tr(F†G)                 (T_lm orthonormal, as Y_lm in L²)
    Δ_N F = −Σ_k [S_k, [S_k, F]]            (eigenvalue −l(l + 1) on T_lm: the Hoppe–Yau Laplacian)
    Ẇ = (1/ħ)[W + F_cor, Δ_N⁻¹W],  F_cor = 2Ω X₃   (ζ̇ = J(ζ + f, ψ), as the core's −J(ψ, η))
"""
from __future__ import annotations

import math

import numpy as np
import torch

OMEGA = 7.292e-5


class ZeitlinSphere:
    """Quantised sphere of dimension N (degrees l ≤ N − 1), complex128 matrices."""

    def __init__(self, n: int, omega: float = OMEGA):
        self.N = N = int(n)
        s = (N - 1) / 2
        m = s - np.arange(N)  # row i ↔ m = s − i
        sp = np.zeros((N, N), dtype=np.complex128)
        for i in range(1, N):  # S₊|m_i⟩ = √(s(s+1) − m_i(m_i+1)) |m_i + 1⟩ = row i − 1
            sp[i - 1, i] = math.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
        sm = sp.conj().T
        S = [(sp + sm) / 2, (sp - sm) / 2j, np.diag(m).astype(np.complex128)]
        self.hbar = 2.0 / math.sqrt(N * N - 1)
        self.S = [torch.as_tensor(x) for x in S]
        self.X = [-1j * self.hbar * x for x in self.S]
        # T_lm by the ladder: T_ll ∝ −i(−1)ˡ S₊ˡ (unit norm in ⟨·,·⟩), T_l,m−1 = [S₋, T_lm]/√(l(l+1) − m(m−1))
        sp_t, sm_t = torch.as_tensor(sp), torch.as_tensor(sm)
        basis, lm = [], []
        for l in range(N):
            top = (-1j * (-1) ** l) * torch.linalg.matrix_power(sp_t, l)
            top = top / math.sqrt(4 * math.pi / N * float((top.conj() * top).real.sum()))
            row = {l: top}
            for mm in range(l, -l, -1):
                row[mm - 1] = (sm_t @ row[mm] - row[mm] @ sm_t) / math.sqrt(l * (l + 1) - mm * (mm - 1))
            for mm in range(-l, l + 1):
                basis.append(row[mm])
                lm.append((l, mm))
        self.T = torch.stack(basis)  # [N², N, N]
        self.lm = lm
        self.ell = torch.tensor([l for l, _ in lm], dtype=torch.float64)
        self.F_cor = 2 * omega * self.X[2]

    # ------------------------------------------------------------------ algebra
    def inner(self, F: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        return (4 * math.pi / self.N) * (F.conj() * G).sum((-2, -1))

    def coefficients(self, W: torch.Tensor) -> torch.Tensor:
        """c_lm = ⟨T_lm, W⟩ (complex, [..., N²])."""
        return (4 * math.pi / self.N) * torch.einsum("kij,...ij->...k", self.T.conj(), W)

    def from_coefficients(self, c: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...k,kij->...ij", c, self.T)

    def bracket(self, F: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        """(1/ħ)[F, G] ↔ {f, g} = J(f, g)."""
        return (F @ G - G @ F) / self.hbar

    def laplacian(self, W: torch.Tensor) -> torch.Tensor:
        return -sum(s @ (s @ W - W @ s) - (s @ W - W @ s) @ s for s in self.S)

    def inverse_laplacian(self, W: torch.Tensor) -> torch.Tensor:
        c = self.coefficients(W)
        lam = -(self.ell * (self.ell + 1))
        return self.from_coefficients(torch.where(lam < 0, c / torch.where(lam < 0, lam, torch.ones_like(lam)), 0 * c))

    def casimirs(self, W: torch.Tensor, kmax: int = 6) -> list[float]:
        """(4π/N) tr((iW)ᵏ), k = 1..kmax, real ↔ ∫ ωᵏ dA (iW is Hermitian with the spectrum of ω)."""
        A = 1j * W
        out, P = [], torch.eye(self.N, dtype=W.dtype)
        for _ in range(kmax):
            P = P @ A
            out.append(float((4 * math.pi / self.N) * torch.diagonal(P).sum().real))
        return out

    def energy(self, W: torch.Tensor) -> float:
        """−½⟨ψ, ω⟩ = ½∫|∇ψ|² on the unit sphere (relative vorticity W)."""
        return float(-0.5 * self.inner(self.inverse_laplacian(W), W).real)

    # ------------------------------------------------------------------ dynamics
    def tendency(self, W: torch.Tensor) -> torch.Tensor:
        return self.bracket(W + self.F_cor, self.inverse_laplacian(W))

    def step_isospectral(self, W: torch.Tensor, h: float, iters: int = 20, tol: float = 1e-13) -> torch.Tensor:
        """Isospectral midpoint rule (Modin & Viviani 2020): with Ŵ = W + F_cor and B = −(1/ħ)Δ_N⁻¹W,
        Ŵⁿ = (I − hB̃/2) W̃ (I + hB̃/2),  Ŵⁿ⁺¹ = (I + hB̃/2) W̃ (I − hB̃/2),  B̃ = B(W̃ − F_cor).
        Ŵⁿ⁺¹ = C Ŵⁿ C⁻¹ with the Cayley transform C of hB̃/2, so the spectrum of Ŵ (all Casimirs) is kept exactly
        whatever the accuracy of the fixed-point solve for W̃."""
        I = torch.eye(self.N, dtype=W.dtype)
        Wh = W + self.F_cor
        Wt = Wh
        for _ in range(iters):
            B = -self.inverse_laplacian(Wt - self.F_cor) / self.hbar
            new = Wh + 0.5 * h * (B @ Wt - Wt @ B) + 0.25 * h * h * (B @ Wt @ B)
            done = float((new - Wt).abs().max()) <= tol * float(Wh.abs().max())
            Wt = new
            if done:
                break
        B = -self.inverse_laplacian(Wt - self.F_cor) / self.hbar
        C = torch.linalg.solve((I - 0.5 * h * B).T, (I + 0.5 * h * B).T).T  # (I + hB/2)(I − hB/2)⁻¹
        Ci = torch.linalg.solve((I + 0.5 * h * B).T, (I - 0.5 * h * B).T).T
        return C @ Wh @ Ci - self.F_cor


def spherical_harmonics(lat: np.ndarray, lon: np.ndarray, lmax: int) -> np.ndarray:
    """Complex Y_lm (Condon–Shortley) at points (radians), [P, (lmax+1)²] in the order of ``ZeitlinSphere.lm``."""
    from scipy.special import sph_harm_y

    theta, phi = np.pi / 2 - np.asarray(lat), np.asarray(lon)
    cols = [sph_harm_y(l, m, theta, phi) for l in range(lmax + 1) for m in range(-l, l + 1)]
    return np.stack(cols, 1)


class MeshQuantizer:
    """Maps mesh vertex fields ↔ su(N) matrices through the spherical harmonics up to degree N − 1, with a
    mass-weighted least-squares fit on the mesh vertices (a band-limited field is reproduced exactly)."""

    def __init__(self, zs: ZeitlinSphere, lat: np.ndarray, lon: np.ndarray, mass: np.ndarray):
        self.zs = zs
        Y = spherical_harmonics(lat, lon, zs.N - 1)
        w = np.sqrt(np.asarray(mass, dtype=np.float64) / np.sum(mass) * 4 * np.pi)
        self.Y = torch.as_tensor(Y)
        self.fit = torch.as_tensor(np.linalg.pinv(w[:, None] * Y) * w[None, :])  # [N², V]

    def to_matrix(self, f: torch.Tensor) -> torch.Tensor:
        c = self.fit @ f.to(torch.complex128)
        return self.zs.from_coefficients(c)

    def to_mesh(self, W: torch.Tensor) -> torch.Tensor:
        return (self.Y @ self.zs.coefficients(W)).real
