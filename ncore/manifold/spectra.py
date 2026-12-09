"""Scale-by-scale budgets on the mesh: the Laplace–Beltrami eigenbasis (design.md §15).

The eigenfunctions of the mesh Laplacian, K φ = λ M φ, are the manifold's own "Fourier modes": on the sphere
λ = n(n+1)/a², so every mode has a total wavenumber n = (−1 + √(1 + 4λa²))/2 without any spherical-harmonic
transform. With the M-orthonormal coefficients x̂ = Uᵀ M^{1/2} x,

    ½∫|u|² = ½ Σ_m (ζ̂_m² + δ̂_m²)/λ_m        (u = k×∇ψ + ∇χ, Δψ = ζ, Δχ = δ)
    ½∫ζ²   = ½ Σ_m ζ̂_m²

so the kinetic-energy and enstrophy spectra E(n), Z(n) = n(n+1)/a² E_ψ(n) are exact discrete Parseval sums.
The two-dimensional dual cascade (Kraichnan 1967; Frisch 1995 §9.7) predicts E(n) ∝ n⁻³ in the enstrophy range
(Boer & Shepherd 1983 find n⁻³ for n ≳ 15 in the atmosphere); departures at the large-n end show where a
model's dissipation removes too much or too little.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["ModalSpectrum", "spectral_slope"]


class ModalSpectrum:
    def __init__(self, ops, dtype: torch.dtype = torch.float64):
        M = ops.mass.double().cpu().numpy()
        K = ops.K_dense.double().cpu().numpy()
        r = 1 / np.sqrt(M)
        mu, U = np.linalg.eigh(r[:, None] * K * r[None, :])
        mu = np.maximum(mu, 0)
        a = float(ops.mesh.radius)
        n = (-1 + np.sqrt(1 + 4 * mu * a * a)) / 2
        self.radius = a
        self.area = float(M.sum())
        self.degree = np.rint(n).astype(int)
        self.n_max = int(self.degree.max())
        self.dtype = dtype
        self.fwd = torch.as_tensor(np.sqrt(M)[:, None] * U, dtype=dtype)  # x̂ = x @ fwd
        self.mu = torch.as_tensor(mu, dtype=dtype)
        self._deg = torch.as_tensor(self.degree, dtype=torch.long)
        self._inv_mu = torch.where(self.mu > 0, 1 / self.mu.clamp_min(1e-30), torch.zeros_like(self.mu))

    def coefficients(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.dtype) @ self.fwd

    def _bin(self, e: torch.Tensor) -> torch.Tensor:
        out = e.new_zeros(*e.shape[:-1], self.n_max + 1)
        return out.index_add_(-1, self._deg, e) / self.area

    def kinetic(self, zeta: torch.Tensor, div: torch.Tensor) -> torch.Tensor:
        """Area-mean kinetic energy per total wavenumber n, [..., n_max+1] (m² s⁻²); sums to mean ½|u|²."""
        zh, dh = self.coefficients(zeta), self.coefficients(div)
        return self._bin(0.5 * (zh**2 + dh**2) * self._inv_mu)

    def rotational(self, zeta: torch.Tensor) -> torch.Tensor:
        zh = self.coefficients(zeta)
        return self._bin(0.5 * zh**2 * self._inv_mu)

    def enstrophy(self, zeta: torch.Tensor) -> torch.Tensor:
        """Area-mean enstrophy ½ζ² per n (s⁻²)."""
        return self._bin(0.5 * self.coefficients(zeta) ** 2)

    def transfer(self, ops, zeta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Nonlinear energy and enstrophy transfer T_E(n), T_Z(n) of the 2-D advection ∂ζ/∂t = −J(ψ, ζ).

        The Galerkin Jacobian conserves ∫ψ J and ∫ζ J exactly (Stokes on each triangle, design.md §13), so
        Σ_n T_E = Σ_n T_Z = 0 to round-off and the fluxes Π(n) = Σ_{n'>n} T(n') are exact discrete budgets:
        Π > 0 carries energy/enstrophy to smaller scales (Kraichnan: Π_Z > 0 and Π_E ≤ 0 in the enstrophy range).
        """
        psi = ops.inverse_laplacian(zeta)
        nl = -ops.jacobian(psi, zeta)
        zh, nh = self.coefficients(zeta), self.coefficients(nl)
        return self._bin(zh * nh * self._inv_mu), self._bin(zh * nh)

    @staticmethod
    def flux(t: torch.Tensor | np.ndarray) -> np.ndarray:
        """Π(n) = Σ_{n'>n} T(n'): the transfer out of the scales ≤ n into the scales > n."""
        t = np.asarray(t)
        c = np.cumsum(t[..., ::-1], -1)[..., ::-1]
        return np.concatenate([c[..., 1:], np.zeros_like(c[..., :1])], -1)

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        """Area-mean ½x² per n (any scalar field)."""
        return self._bin(0.5 * self.coefficients(x) ** 2)


def spectral_slope(e: np.ndarray, n_lo: int, n_hi: int) -> float:
    """Least-squares slope of log E against log n over n_lo ≤ n ≤ n_hi."""
    n = np.arange(len(e))
    sel = (n >= n_lo) & (n <= n_hi) & (np.asarray(e) > 0)
    return float(np.polyfit(np.log(n[sel]), np.log(np.asarray(e)[sel]), 1)[0])
