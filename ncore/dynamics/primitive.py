"""Hydrostatic primitive equations on isobaric surfaces, solved on the Riemannian manifold.

Horizontal: each pressure level is a copy of the simplicial sphere (S², g); all horizontal
operators are the exterior-calculus operators of :class:`ncore.manifold.ManifoldOperators`.
The horizontal wind is carried through its Helmholtz–Hodge decomposition

    u = k×∇ψ + ∇χ,      ζ = Δψ,  δ = Δχ          (ζ: vorticity 2-form ⋆dū♭, δ: divergence ⋆d⋆u♭)

so that the momentum equation (vector-invariant form)

    ∂u/∂t = −η k×u − ∇(K + Φ) − ω ∂u/∂p,        η = ζ + f

becomes, with J(a,b) = ⋆(da∧db) and D(a,b) = ∇·(a∇b) only,

    ∂ζ/∂t = −J(ψ,η) − D(η,χ) − D(ω,ψ_p) − J(ω,χ_p)
    ∂δ/∂t =  D(η,ψ) + J(η,χ) − Δ(K+Φ) − J(ψ_p,ω) − D(ω,χ_p)

Thermodynamics, moisture, continuity and hydrostatics on pressure levels p_1 < … < p_L:

    ∂T/∂t = −u·∇T − ω ∂T/∂p + κTω/p,       ∂q/∂t = −u·∇q − ω ∂q/∂p
    ω(p)  = −∫_0^p δ dp',                    ∂Φ/∂ln p = −RT
    ∂Φ_b/∂t = (R T_b/p_b) ω_b − u_b·∇Φ_b    (flat lower boundary at p_b; Φ_b = Φ at p_L)

The lower boundary is the classical flat-surface isobaric model (no orography in the core): the
learned tendencies of the hybrid model account for terrain. This keeps ERA5's own pressure levels
as the vertical coordinate, so no vertical interpolation is needed (dinosaur uses σ levels).

Semi-discrete conservation: J is the Arakawa Jacobian, so for the barotropic part
(ζ̇ = −J(ψ, ζ+f)) total energy ½ψᵀKψ and enstrophy ½ηᵀMη are conserved exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn

from ncore.manifold import ManifoldOperators

R_DRY = 287.05
CP_DRY = 1004.6
KAPPA = R_DRY / CP_DRY
GRAVITY = 9.80665
OMEGA = 7.292e-5


class StateOps:
    """Arithmetic shared by the prognostic state dataclasses (fields are tensors)."""

    def map(self, fn, *others):
        return type(self)(**{f.name: fn(getattr(self, f.name), *(getattr(o, f.name) for o in others)) for f in fields(self)})

    @property
    def surface(self) -> torch.Tensor:
        """The 2-D prognostic field (Φ_b in the isobaric core, ln pₛ in the σ core)."""
        return getattr(self, fields(self)[-1].name)

    @property
    def surface_name(self) -> str:
        return fields(self)[-1].name

    def with_fields(self, **kw):
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d.update(kw)
        return type(self)(**d)

    def __add__(self, o):
        return self.map(lambda a, b: a + b, o)

    def scale(self, c):
        return self.map(lambda a: a * c)


@dataclass
class CoreState(StateOps):
    """Prognostic state on the mesh. Level fields [B, L, V]; ``phib`` [B, V]."""

    zeta: torch.Tensor
    div: torch.Tensor
    temp: torch.Tensor
    q: torch.Tensor
    phib: torch.Tensor


class PressurePrimitiveEquations(nn.Module):
    def __init__(
        self,
        ops: ManifoldOperators,
        levels_hpa: np.ndarray,
        hyperdiffusion_tau_s: float = 3 * 3600.0,
        include_vertical_advection: bool = True,
        t_ref: np.ndarray | None = None,
    ):
        super().__init__()
        self.ops = ops
        p = np.asarray(levels_hpa, dtype=np.float64) * 100.0
        assert np.all(np.diff(p) > 0), "levels must be ordered top → bottom (increasing pressure)"
        assert len(p) >= 2, "at least two pressure levels are needed"
        L = len(p)
        ph = np.concatenate([[0.0], 0.5 * (p[1:] + p[:-1]), [p[-1]]])
        dp = np.diff(ph)
        # ω_k = −(Σ_{j<k} δ_j dp_j + δ_k (p_k − p_{k−½}))  →  ω = W δ
        Wm = np.zeros((L, L))
        for k in range(L):
            Wm[k, :k] = -dp[:k]
            Wm[k, k] = -(p[k] - ph[k])
        # hydrostatic: Φ_k = Φ_b + R ∫_{p_k}^{p_b} T dln p   (trapezoid)  →  Φ = Φ_b + R H T
        lnp = np.log(p)
        H = np.zeros((L, L))
        for k in range(L - 1):
            for j in range(k, L - 1):
                h = lnp[j + 1] - lnp[j]
                H[k, j] += 0.5 * h
                H[k, j + 1] += 0.5 * h
        # ∂/∂p on the non-uniform grid (second-order interior, one-sided ends)
        Dp = np.zeros((L, L))
        for k in range(L):
            if k == 0:
                Dp[0, 0], Dp[0, 1] = -1 / (p[1] - p[0]), 1 / (p[1] - p[0])
            elif k == L - 1:
                Dp[k, k - 1], Dp[k, k] = -1 / (p[k] - p[k - 1]), 1 / (p[k] - p[k - 1])
            else:
                hm, hp = p[k] - p[k - 1], p[k + 1] - p[k]
                Dp[k, k - 1] = -hp / (hm * (hm + hp))
                Dp[k, k] = (hp - hm) / (hm * hp)
                Dp[k, k + 1] = hm / (hp * (hm + hp))
        dt = ops.mass.dtype
        self.register_buffer("p", torch.as_tensor(p, dtype=dt), persistent=False)
        self.register_buffer("Wm", torch.as_tensor(Wm, dtype=dt), persistent=False)
        self.register_buffer("Hm", torch.as_tensor(H, dtype=dt), persistent=False)
        self.register_buffer("Dp", torch.as_tensor(Dp, dtype=dt), persistent=False)
        self.register_buffer("dp", torch.as_tensor(dp, dtype=dt), persistent=False)
        f = 2 * OMEGA * ops.unit_xyz[:, 2]
        self.register_buffer("f", f.clone(), persistent=False)
        self.nu = 1.0 / (hyperdiffusion_tau_s * ops.lambda_max**2)
        self.include_vertical_advection = include_vertical_advection

        # ---- semi-implicit (gravity-wave) machinery, cf. dinosaur's implicit_terms/implicit_inverse
        # linearisation about a resting atmosphere with temperature profile T_ref(p)
        if t_ref is None:
            t_ref = standard_atmosphere_temperature(p)
        t_ref = np.asarray(t_ref, dtype=np.float64)
        s_ref = KAPPA * t_ref / p - Dp @ t_ref  # static stability (κT/p − ∂T/∂p) > 0
        assert np.all(s_ref > 0), "T_ref must be statically stable"
        cb = R_DRY * t_ref[-1] / p[-1]
        # δ-equation after eliminating T and Φ_b:  δ_tt = −Δ(Gv δ) with Gv = R H diag(s) W + 1 cb W_L
        Gv = R_DRY * H @ np.diag(s_ref) @ Wm + np.outer(np.ones(L), cb * Wm[-1])
        lam, E = np.linalg.eig(Gv)
        assert np.allclose(lam.imag, 0) and np.all(lam.real < 0), "vertical modes must be gravity waves"
        lam, E = lam.real, E.real
        Mh = ops.mass.double().cpu().numpy()
        self.register_buffer("s_ref", torch.as_tensor(s_ref, dtype=dt), persistent=False)
        self.register_buffer("t_ref", torch.as_tensor(t_ref, dtype=dt), persistent=False)
        self.cb = float(cb)
        self.register_buffer("vm_E", torch.as_tensor(E, dtype=dt), persistent=False)
        self.register_buffer("vm_Einv", torch.as_tensor(np.linalg.inv(E), dtype=dt), persistent=False)
        self.register_buffer("vm_c2", torch.as_tensor(-lam, dtype=dt), persistent=False)  # squared phase speeds
        if ops.solver == "sparse":  # Helmholtz by sparse LU per (γ, vertical mode)
            from ncore.manifold.sparse import HelmholtzSolver

            self._helmholtz = HelmholtzSolver(ops.K_scipy, Mh, -lam)
            return
        # horizontal eigenbasis of Laplace–Beltrami (only used as an exact solver for the implicit step)
        Kd = ops.K_dense.double().cpu().numpy()
        mu, U = np.linalg.eigh(Kd / np.sqrt(Mh)[:, None] / np.sqrt(Mh)[None, :])
        mu = np.maximum(mu, 0)
        self.register_buffer("hm_fwd", torch.as_tensor(np.sqrt(Mh)[:, None] * U, dtype=dt), persistent=False)
        self.register_buffer("hm_inv", torch.as_tensor((U / np.sqrt(Mh)[:, None]).T, dtype=dt), persistent=False)
        self.register_buffer("hm_mu", torch.as_tensor(mu, dtype=dt), persistent=False)

    # ---------------------------------------------------------------- diagnostics
    def _vmat(self, M: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kj,...jv->...kv", M, x)

    def omega(self, div: torch.Tensor) -> torch.Tensor:
        return self._vmat(self.Wm, div)

    def geopotential(self, temp: torch.Tensor, phib: torch.Tensor) -> torch.Tensor:
        return phib.unsqueeze(-2) + R_DRY * self._vmat(self.Hm, temp)

    def linear_geopotential(self, temp: torch.Tensor, phib: torch.Tensor) -> torch.Tensor:
        """g in the linear gravity-wave operator: δ̇_lin = −Δg."""
        return self.geopotential(temp, phib)

    def streamfunctions(self, s: CoreState) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ops.inverse_laplacian(s.zeta), self.ops.inverse_laplacian(s.div)

    # ---------------------------------------------------------------- tendencies
    def tendency(self, s: CoreState) -> CoreState:
        o = self.ops
        psi, chi = self.streamfunctions(s)
        eta = s.zeta + self.f
        om = self.omega(s.div)
        phi = self.geopotential(s.temp, s.phib)
        ke = o.kinetic_energy(psi, chi)
        J, D, G = o.jacobian, o.div_flux, o.grad_dot

        dzeta = -J(psi, eta) - D(eta, chi)
        ddiv = D(eta, psi) + J(eta, chi) - o.laplacian(ke + phi)
        dT = -J(psi, s.temp) - G(chi, s.temp) + KAPPA * s.temp * om / self.p[:, None]
        dq = -J(psi, s.q) - G(chi, s.q)
        if self.include_vertical_advection:
            omv = self._boundary_upwind(om) if getattr(self, "upwind_boundary", False) else om
            psi_p, chi_p = self._vmat(self.Dp, psi), self._vmat(self.Dp, chi)
            dzeta = dzeta - D(omv, psi_p) - J(omv, chi_p)
            ddiv = ddiv - J(psi_p, omv) - D(omv, chi_p)
            dT = dT - omv * self._vmat(self.Dp, s.temp)
            dq = dq - omv * self._vmat(self.Dp, s.q)
        omb = om[..., -1, :]
        Tb = s.temp[..., -1, :]
        dphib = (R_DRY * Tb / self.p[-1]) * omb - J(psi[..., -1, :], s.phib) - G(chi[..., -1, :], s.phib)
        tend = CoreState(dzeta, ddiv, dT, dq, dphib)
        if self.nu > 0:
            lap2 = lambda x: o.laplacian(o.laplacian(x))  # noqa: E731
            tend = tend + s.map(lambda x: -self.nu * lap2(x - x.mean(-1, keepdim=True)))
        return tend

    @staticmethod
    def _boundary_upwind(om: torch.Tensor) -> torch.Tensor:
        """ω used for vertical advection with one-sided ∂/∂p at the end levels kept *upwind*.

        At the lowest level ∂/∂p only looks upward, which is upwind for sinking air (ω > 0) but downwind
        for rising air: a downwind difference amplifies the shortest resolved waves, and at 2.8125° this
        grows into the 1000 hPa grid-scale blow-up after ~5 days. With no level below, rising air at the
        bottom (and sinking air at the top) carries no vertical gradient information, so its vertical
        advection is dropped (zero-gradient inflow)."""
        top = om[..., :1, :].clamp_max(0.0)
        bot = om[..., -1:, :].clamp_min(0.0)
        return torch.cat([top, om[..., 1:-1, :], bot], dim=-2)

    # ---------------------------------------------------------------- IMEX splitting
    def implicit_terms(self, s: CoreState) -> CoreState:
        """Linear gravity-wave terms about T_ref: −Δ(Φ_b + RHT) in δ, s_ref ω in T, c_b ω_b in Φ_b."""
        om = self.omega(s.div)
        z = torch.zeros_like(s.zeta)
        ddiv = -self.ops.laplacian(self.geopotential(s.temp, s.phib))
        return CoreState(z, ddiv, self.s_ref[:, None] * om, torch.zeros_like(s.q), self.cb * om[..., -1, :])

    def explicit_terms(self, s: CoreState) -> CoreState:
        return self.tendency(s) + self.implicit_terms(s).scale(-1.0)

    def helmholtz_vmodes(self, r: torch.Tensor, gamma: float) -> torch.Tensor:
        """(I − γ² c_m² Δ)⁻¹ per vertical mode m on r [..., L(modes), V] (dense eigenbasis or sparse LU).
        Shared by the IMEX implicit step and the Machenhauer initialisation."""
        if self.ops.solver == "sparse":
            return self._helmholtz(r, gamma)
        r = r @ self.hm_fwd
        r = r / (1 + gamma**2 * self.vm_c2[:, None] * self.hm_mu[None, :])
        return r @ self.hm_inv

    def implicit_inverse(self, s: CoreState, gamma: float) -> CoreState:
        """Solve Y − γ G(Y) = s exactly (G linear): one Helmholtz problem per vertical mode,
        (1 + γ² c_m² μ_k) δ̂ = r̂ on the Laplace–Beltrami eigenmodes μ_k of the mesh."""
        if gamma == 0:
            return s
        rhs = s.div - gamma * self.ops.laplacian(self.geopotential(s.temp, s.phib))
        div = self._vmat(self.vm_E, self.helmholtz_vmodes(self._vmat(self.vm_Einv, rhs), gamma))
        om = self.omega(div)
        temp = s.temp + gamma * self.s_ref[:, None] * om
        phib = s.phib + gamma * self.cb * om[..., -1, :]
        return CoreState(s.zeta, div, temp, s.q, phib)

    def step_imex(self, s: CoreState, dt: float, forcing: CoreState | None = None) -> CoreState:
        """SIL3 IMEX Runge–Kutta (Whitaker & Kar 2013), the scheme dinosaur uses."""
        a_ex = [[1 / 3], [1 / 6, 1 / 2], [1 / 2, -1 / 2, 1]]
        a_im = [[1 / 6, 1 / 6], [1 / 3, 0, 1 / 3], [3 / 8, 0, 3 / 8, 1 / 4]]
        b_ex = [1 / 2, -1 / 2, 1, 0]
        b_im = [3 / 8, 0, 3 / 8, 1 / 4]

        def F(x):
            t = self.explicit_terms(x)
            return t if forcing is None else t + forcing

        G = self.implicit_terms
        f, g = [F(s)], [G(s)]
        for i in range(1, 4):
            y = s
            for j in range(i):
                if a_ex[i - 1][j]:
                    y = y + f[j].scale(dt * a_ex[i - 1][j])
                if a_im[i - 1][j]:
                    y = y + g[j].scale(dt * a_im[i - 1][j])
            y = self.implicit_inverse(y, dt * a_im[i - 1][i])
            f.append(F(y) if (i < 3 and any(a_ex[k][i] for k in range(i, 3))) or b_ex[i] else None)
            g.append(G(y))
        out = s
        for j in range(4):
            if b_ex[j]:
                out = out + f[j].scale(dt * b_ex[j])
            if b_im[j]:
                out = out + g[j].scale(dt * b_im[j])
        return out

    # ---------------------------------------------------------------- time integration
    def step(self, s: CoreState, dt: float, forcing: CoreState | None = None) -> CoreState:
        """Classical RK4; ``forcing`` (e.g. learned physics) is held constant over the step."""

        def F(x: CoreState) -> CoreState:
            t = self.tendency(x)
            return t if forcing is None else t + forcing

        k1 = F(s)
        k2 = F(s + k1.scale(dt / 2))
        k3 = F(s + k2.scale(dt / 2))
        k4 = F(s + k3.scale(dt))
        return s + (k1 + k2.scale(2) + k3.scale(2) + k4).scale(dt / 6)

    def integrate(
        self,
        s: CoreState,
        duration: float,
        n_steps: int,
        forcing: CoreState | None = None,
        scheme: str = "imex",
        noise=None,
    ) -> CoreState:
        """Integrate dS = [Dyn(S) + forcing] dt (+ noise). ``noise(s, dt)`` returns the Itô increment
        Σ(S_k)ΔW_k added after each deterministic sub-step (Euler–Maruyama for the stochastic part)."""
        dt = duration / n_steps
        stepper = self.step_imex if scheme == "imex" else self.step
        s = self.adjust(s)
        for _ in range(n_steps):
            dw = noise(s, dt) if noise is not None else None
            s = stepper(s, dt, forcing)
            if dw is not None:
                s = s + dw
            s = self.adjust(s)
        return s

    def adjust(self, s):
        """Column fixers applied after every sub-step (off by default, v1 behaviour):
        dry convective adjustment (``self.convective_adjustment``) and q ≥ 0 (``self.clip_q``)."""
        if getattr(self, "convective_adjustment", False):
            from ncore.dynamics.adjustment import dry_adjust

            eta, deta = self.column_coords()
            temp, q, _ = dry_adjust(s.temp, s.q, eta, deta, tol=1e-3)
            s = s.with_fields(temp=temp, q=q)
        if getattr(self, "clip_q", False):
            s = s.with_fields(q=s.q.clamp_min(0))
        return s

    def column_coords(self):
        """(η_k, Δη_k) with p_k ∝ η_k in a column (here η = p)."""
        return self.p, self.dp

    # ---------------------------------------------------------------- invariants (for tests/diagnostics)
    def energy(self, s: CoreState) -> torch.Tensor:
        """Mass-weighted total energy (kinetic + enthalpy) per unit area, column integral / g."""
        psi, chi = self.streamfunctions(s)
        ke = self.ops.kinetic_energy(psi, chi)
        e = (ke + CP_DRY * s.temp) * self.dp[:, None] / GRAVITY
        return self.ops.integrate(e.sum(-2))


def standard_atmosphere_temperature(p_pa: np.ndarray) -> np.ndarray:
    """US standard atmosphere 1976 temperature at pressure p (troposphere + lower stratosphere)."""
    T0, L0, g, R = 288.15, 0.0065, GRAVITY, R_DRY
    p0 = 101325.0
    T = T0 * (np.asarray(p_pa) / p0) ** (R * L0 / g)
    T = np.maximum(T, 216.65)
    # 20–32 km: +1 K/km (only matters for p < 55 hPa)
    p20 = 5474.9
    above = np.asarray(p_pa) < p20
    T = np.where(above, 216.65 * (np.asarray(p_pa) / p20) ** (-R * 0.001 / g), T)
    return T
