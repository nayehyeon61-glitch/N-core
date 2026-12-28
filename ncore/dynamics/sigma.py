"""Primitive equations in terrain-following σ = p/pₛ coordinates on the Riemannian manifold.

The 3-D atmosphere is the manifold S² × (0, 1]_σ. The σ surfaces are the leaves of a foliation that
follows the terrain: the bottom leaf σ = 1 is the ground, where the geopotential is the orography Φₛ(x).
Because the leaves are not level sets of Φ, the horizontal pressure-gradient force on a leaf picks up a
second term (the coordinate/connection correction):

    −∇_p Φ  =  −∇_σ Φ − RT ∇ ln pₛ

With J(a,b) = ⋆(da∧db) and D(a,b) = ∇·(a∇b) as in the isobaric core:

    ∂ζ/∂t = −J(ψ,η) − D(η,χ) − R J(T, ln pₛ) − D(σ̇,ψ_σ) − J(σ̇,χ_σ)
    ∂δ/∂t =  D(η,ψ) + J(η,χ) − Δ(K + Φ) − R D(T, ln pₛ) − J(ψ_σ,σ̇) − D(σ̇,χ_σ)
    ∂T/∂t = −u·∇T − σ̇ ∂T/∂σ + κT ω/p ,     ∂q/∂t = −u·∇q − σ̇ ∂q/∂σ
    ∂ln pₛ/∂t = −∫₀¹ G dσ ,   G = δ + u·∇ln pₛ
    σ̇(σ) = −∫₀^σ G dσ' + σ ∫₀¹ G dσ' ,    ω/p = u·∇ln pₛ − (1/σ) ∫₀^σ G dσ'
    Φ(σ) = Φₛ + R ∫_σ^1 T dσ'/σ'

Note R J(T, ln pₛ): a baroclinic (solenoidal) vorticity source that exists only because the σ leaves
are tilted by terrain — in the flat isobaric core it is absent.

Gravity waves are treated semi-implicitly exactly as in the isobaric core (and dinosaur): the linear
operator about (T_ref(σ), ln pₛ) is eliminated to one Helmholtz problem per vertical mode, solved
exactly on the Laplace–Beltrami eigenmodes of the mesh. Hyperdiffusion on ζ and δ is
−ν(Δ + μ₁)², where μ₁ = −(l=1 eigenvalue of Δ): it vanishes on the discrete Killing fields (rigid
rotations), so viscosity cannot spin down solid-body rotation (angular momentum), as for the
Navier–Stokes operator Δ_B + Ric on a Riemannian manifold (μ₁ = 2K on the round sphere).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ncore.dynamics.primitive import (CP_DRY, GRAVITY, KAPPA, OMEGA, R_DRY, StateOps,
                                     standard_atmosphere_temperature)
from ncore.manifold import ManifoldOperators

DEFAULT_SIGMA = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 985]) / 1000.0
# layer boundaries for the energy-consistent scheme (centres ≈ the ERA5 levels / 1000 hPa)
DEFAULT_BOUNDARIES = np.array([0, 75, 125, 175, 225, 275, 350, 450, 550, 650, 775, 887.5, 955, 1000]) / 1000.0


@dataclass
class SigmaState(StateOps):
    """Prognostic σ-core state: ζ, δ, T, q [B, L, V] and ln pₛ [B, V] (pₛ in Pa)."""

    zeta: torch.Tensor
    div: torch.Tensor
    temp: torch.Tensor
    q: torch.Tensor
    lnps: torch.Tensor


class SigmaPrimitiveEquations(nn.Module):
    def __init__(
        self,
        ops: ManifoldOperators,
        orography: torch.Tensor,
        sigma: np.ndarray = DEFAULT_SIGMA,
        hyperdiffusion_tau_s: float = 3 * 3600.0,
        t_ref: np.ndarray | None = None,
        include_vertical_advection: bool = True,
        vertical_scheme: str = "sb81",
        boundaries: np.ndarray = DEFAULT_BOUNDARIES,
    ):
        """``orography``: surface geopotential Φₛ [V] (m²/s²) on the mesh vertices.

        ``vertical_scheme="sb81"`` (default): the energy-consistent Lorenz-grid scheme of Simmons & Burridge
        (1981) / Durran §8.6 as in dinosaur — layers between ``boundaries`` (0 … 1), T at layer centres,
        σ̇ at internal boundaries, ω/p built from the same α weights as the hydrostatic integral. The
        discrete gravity-wave operator is then neutral for every statically stable column.
        ``vertical_scheme="legacy"``: the v2 scheme (full levels ``sigma``, σ̇ averaged to full levels and
        centred ∂/∂σ). It is not energy consistent: the vertical null mode turns unstable for realistic
        tropical profiles and the integration blows up after ~3–4 days. Kept to reproduce v2 checkpoints."""
        super().__init__()
        self.ops = ops
        self.vertical_scheme = vertical_scheme
        # Noether / Casimir fixers (design.md §13): project every sub-step back onto the level set of total
        # mass (and of total energy) along the uniform gauge direction; set by RiemannianGCM(conservation=...)
        self.mass_fixer = False
        self.energy_fixer = False
        # energy-conserving enstrophy (Casimir) dissipation of the absolute vorticity, time scale τ (s; 0 = off) and
        # the factor that scales the hyperdiffusion of ζ when it is on (design.md §15)
        # Π field (design.md §22): the creation–annihilation equation of the core, dx = [Dyn(x) + Π(x, t)] dt. Set by
        # RiemannianGCM(pi_field=...); ``integrate`` applies it when it is given the day of year (``doy``).
        self.pi = None
        self.casimir_tau = 0.0
        self.casimir_kmax = None  # cap of the along-stream diffusivity τ|u|² (m²/s); None = no cap
        self.zeta_hyper_scale = 1.0
        # return the kinetic energy that the ∇⁴ viscosity of ζ and δ removes as local heat (design.md §18.5): the
        # metriplectic condition M∇H = 0 of the dissipative bracket (Morrison 1986; Gay-Balmaz–Yoshimura 2019)
        self.hyper_heating = False
        # continuity and ω from one conservative mass flux pₛu (design.md §20); False = advective u·∇ln pₛ (v1–v4)
        self.flux_continuity = False
        # fourth-order phase speed of the rotational transport (design.md §33.6): J(ψ, x) → J(ψ, x + c K x). On a
        # near-equilateral mesh the Jacobian's leading phase error is isotropic, −(kd)²/8, and c = 1/(4√3) cancels it
        # (K = the cotangent stiffness, so c K x = −(d²/8) Δx with the local d). 0 = off. Circulation and energy stay
        # exact; the tendency is orthogonal to x + cKx instead of x (½∫x² itself is no longer exact).
        self.transport_correction = 0.0
        # fourth-order advecting stream function (design.md §34.3). The lumped cotangent Laplacian has the eigenvalues
        # λ_h = λ(1 + (d²/16)λ) on a near-equilateral mesh, so ψ = Δ_h⁻¹ζ is too large by (kd)²/16 (2.6 % at n = 8,
        # 16 % at n = 20), and with it the β term and the eddy–eddy advection: a phase error that grows with the lead.
        # Δ⁻¹ζ = ψ + (d²/16)ζ + O(d⁴) = ψ − p Kψ, p = 1/(8√3) (K = the cotangent stiffness, Kψ = −Mζ with the local
        # cell area). Used as the advecting ψ of the Jacobians only; χ and the balance terms keep Δ_h Δ_h⁻¹ = 1. 0 = off.
        # Circulation and mass stay exact (∫J = 0); the Jacobian conserves −½⟨ζ, ψ − pKψ⟩ instead of −½⟨ζ, ψ⟩.
        self.poisson_correction = 0.0
        # spectral cover of the two manifolds (design.md §36): the rotational transport J(ψ, x) of ζ + f, T, q, pₛ reads
        # x and dψ from the harmonics n ≤ N on the edges of the dual manifold B and adds them on B's cells (Stokes), so
        # the transport of what the cover sees has no dispersion error and Σ M J = 0 stays exact; what it does not see
        # goes through the mesh's own Jacobian. Set by RiemannianGCM(spectral_cover=N); replaces transport_correction.
        self.cover = None
        self.cover_poisson = False  # ψ of the cover's part from the cover's own Δ⁻¹ (exact) instead of the mesh's
        # k > 0: the ∇⁴ of ζ and δ acts on the cover's part with the exact eigenvalues and k orders more scale
        # selection, rate_n = r_N (e_n/e_N)^(2+k), e_n = n(n+1) − 2, r_N = the mesh's own (Δ+μ₁)² at n = N (the grid
        # scale is damped as before, n ≤ 24 far less); what the cover does not see keeps the mesh's ∇⁴. 0 = off.
        self.cover_dissipation = 0.0
        # True: the four terms of η k×u (−J(ψ, η) − D(η, χ) in ζ, D(η, ψ) + J(η, χ) in δ) all go through the cover and
        # the edges of B (``SpectralCover.eta_terms``), the flux and the circulation of the same η u; False: only
        # −J(ψ, η) does (with cover set), the other three stay on A.
        self.cover_eta = False
        self.ln_p0 = float(np.log(1e5))
        self.midpoint_iters = 5  # quasi-Newton iterations of scheme="midpoint"
        self.midpoint_theta = 0.5  # one-leg θ: F at (1−θ)xⁿ + θxⁿ⁺¹; 0.5 = implicit midpoint (symplectic)
        self.midpoint_anderson = 3  # Anderson-mixing depth of the midpoint solver (0 = plain quasi-Newton)
        # keep the harmonic (constant) part of δ exactly: δ = Δχ is an exact 2-form, but the float32 eigenbasis of
        # the Helmholtz solve leaks ~1e−10 s⁻¹ per call into the global mean of δ, which ω/p sees (design.md §20.3)
        self.exact_harmonic = False
        if vertical_scheme == "sb81":
            bnd = np.asarray(boundaries, dtype=np.float64)
            assert np.isclose(bnd[0], 0) and np.isclose(bnd[-1], 1) and np.all(np.diff(bnd) > 0)
            sigma = 0.5 * (bnd[1:] + bnd[:-1])
        elif vertical_scheme != "legacy":
            raise ValueError(vertical_scheme)
        s = np.asarray(sigma, dtype=np.float64)
        assert np.all(np.diff(s) > 0) and s[0] > 0 and s[-1] < 1 and len(s) >= 2
        L = len(s)
        sh = bnd if vertical_scheme == "sb81" else np.concatenate([[0.0], 0.5 * (s[1:] + s[:-1]), [1.0]])
        ds = np.diff(sh)
        # ∫₀^{σ_k} G dσ ≈ Σ_{j<k} G_j Δσ_j + G_k (σ_k − σ_{k−½})   →  C G
        C = np.zeros((L, L))
        for k in range(L):
            C[k, :k] = ds[:k]
            C[k, k] = s[k] - sh[k]
        # interface integrals Σ_{j≤k} G_j Δσ_j (k = 0..L−2 interior interfaces) and full-level σ̇ average
        Ci = np.tril(np.ones((L, L))) * ds[None, :]  # row k: interface k+½
        sig_half = sh[1:]  # σ_{k+½}
        # σ̇_{k+½} = −Ci G + σ_{k+½} Σ G Δσ ;  σ̇ at full levels = average of the two interfaces (0 at top/bottom)
        Sd_half = -Ci + np.outer(sig_half, ds)  # [L (interfaces ½..L+½ excl. top), L]
        Sd_half[-1] = 0.0  # bottom interface σ̇ = 0 exactly
        Avg = np.zeros((L, L))
        for k in range(L):
            Avg[k, k] = 0.5
            if k > 0:
                Avg[k, k - 1] = 0.5
        Sfull = Avg @ Sd_half  # σ̇ at full levels = Sfull G
        # hydrostatic Φ_k = Φₛ + R [T_L ln(1/σ_L) + Σ_{j≥k} ½(T_j+T_{j+1}) ln(σ_{j+1}/σ_j)]
        H = np.zeros((L, L))
        for k in range(L):
            H[k, L - 1] += np.log(1.0 / s[-1])
            for j in range(k, L - 1):
                h = np.log(s[j + 1] / s[j])
                H[k, j] += 0.5 * h
                H[k, j + 1] += 0.5 * h
        Ds = np.zeros((L, L))  # ∂/∂σ, second order on the non-uniform grid
        for k in range(L):
            if k == 0:
                Ds[0, :2] = [-1 / (s[1] - s[0]), 1 / (s[1] - s[0])]
            elif k == L - 1:
                Ds[k, k - 1 : k + 1] = [-1 / (s[k] - s[k - 1]), 1 / (s[k] - s[k - 1])]
            else:
                hm, hp = s[k] - s[k - 1], s[k + 1] - s[k]
                Ds[k, k - 1 : k + 2] = [-hp / (hm * (hm + hp)), (hp - hm) / (hm * hp), hm / (hp * (hm + hp))]
        dt = ops.mass.dtype
        reg = lambda n, a: self.register_buffer(n, torch.as_tensor(a, dtype=dt), persistent=False)  # noqa: E731
        reg("sigma", s)
        reg("dsigma", ds)
        reg("Cm", C)
        reg("Sfull", Sfull)
        reg("Hm", H)
        reg("Ds", Ds)
        reg("inv_sigma", 1.0 / s)
        self.register_buffer("orography", orography.to(dt), persistent=False)
        self.register_buffer("f", (2 * OMEGA * ops.unit_xyz[:, 2]).clone(), persistent=False)
        self.include_vertical_advection = include_vertical_advection
        self.nu = 1.0 / (hyperdiffusion_tau_s * ops.lambda_max**2)

        # ---- semi-implicit machinery (linearisation about T_ref(σ) at rest, flat ln pₛ)
        if t_ref is None:
            t_ref = standard_atmosphere_temperature(s * 1.0e5)
        t_ref = np.asarray(t_ref, dtype=np.float64)
        # T_lin = A δ ,  ln pₛ_lin = b·δ ,  δ̇_lin = −Δ(R H T + R T_ref ln pₛ)
        if vertical_scheme == "sb81":
            # Durran §8.6 / dinosaur: α_k = ½ ln(σ_{k+1}/σ_k), α_{L−1} = −ln σ_{L−1};
            #   Φ_k − Φₛ = R [α_k T_k + Σ_{j>k} (α_j + α_{j−1}) T_j]
            #   f_k = Σ_{j≤k} G_j Δσ_j ;  σ̇_{k+½} = σ_{k+½} f_{L−1} − f_k ;
            #   ω/p_k = u·∇ln pₛ − (α_k f_k + α_{k−1} f_{k−1}) / Δσ_k
            alpha = np.append(0.5 * np.log(s[1:] / s[:-1]), -np.log(s[-1]))
            H = np.zeros((L, L))
            for k in range(L):
                H[k, k] = alpha[k]
                for j in range(k + 1, L):
                    H[k, j] = alpha[j] + alpha[j - 1]
            Cs = np.tril(np.ones((L, L))) * ds[None, :]
            W = np.outer(sh[1:L], ds) - Cs[: L - 1]  # σ̇ at the L−1 internal boundaries
            aC = alpha[:, None] * Cs
            Om = (aC + np.vstack([np.zeros((1, L)), aC[:-1]])) / ds[:, None]
            dc = np.diff(s)

            def vadv_np(w, x):  # −(σ̇ ∂x/∂σ) at centres from boundary σ̇ (zero at top/bottom)
                pr = np.concatenate([[0.0], w * np.diff(x) / dc, [0.0]])
                return -0.5 * (pr[1:] + pr[:-1])

            A = np.stack([-KAPPA * t_ref * (Om @ e) + vadv_np(W @ e, t_ref) for e in np.eye(L)], 1)
            reg("Hm", H)
            reg("Wm", W)
            reg("Om", Om)
            reg("inv_dc", 1.0 / dc)
        else:
            A = -np.diag(Ds @ t_ref) @ Sfull - KAPPA * np.diag(t_ref / s) @ C
        b = -ds
        Gv = R_DRY * H @ A + R_DRY * np.outer(t_ref, b)
        lam, E = np.linalg.eig(Gv)
        # gravity-wave modes have λ < 0 (c² = −λ); the vertical discretisation leaves one near-null
        # mode (|λ| ~ 1e−7 of the external mode), which is clipped to c² = 0
        assert np.allclose(lam.imag, 0, atol=1e-6 * np.abs(lam).max()), lam
        assert np.all(lam.real < 1e-5 * np.abs(lam).max()), lam
        lam, E = np.minimum(lam.real, 0.0), E.real
        if ops.K_dense is None:  # no eigenmodes (SigmaDualCore solves by iteration): the fastest vertical modes first
            order = np.argsort(lam, kind="stable")
            lam, E = lam[order], E[:, order]
        reg("t_ref", t_ref)
        reg("A_lin", A)
        reg("b_lin", b)
        reg("vm_E", E)
        reg("vm_Einv", np.linalg.inv(E))
        reg("vm_c2", -lam)
        if ops.K_dense is None:
            return
        Mh = ops.mass.double().cpu().numpy()
        Kd = ops.K_dense.double().cpu().numpy()
        mu, U = np.linalg.eigh(Kd / np.sqrt(Mh)[:, None] / np.sqrt(Mh)[None, :])
        mu = np.maximum(mu, 0)
        reg("hm_fwd", np.sqrt(Mh)[:, None] * U)
        reg("hm_inv", (U / np.sqrt(Mh)[:, None]).T)
        reg("hm_mu", mu)
        # discrete Killing eigenvalue: l = 1 modes are eigenvectors 1..3 (0 is the constant)
        self.mu1 = float(mu[1:4].mean())

    # ------------------------------------------------------------- diagnostics
    def gravity_wave_matrix(self, t_col) -> np.ndarray:
        """G_v for a resting column with temperature profile ``t_col`` [L] and flat ln pₛ: δ̈ = Δ(G_v δ),
        so each eigenvalue λ gives gravity waves with c² = −λ. A statically stable column must give λ ≤ 0
        (λ > 0 means exponential growth at a rate √(λμ) on every horizontal scale)."""
        t_col = np.asarray(t_col, dtype=np.float64)
        f = lambda n: getattr(self, n).double().cpu().numpy()  # noqa: E731
        L = len(t_col)
        if self.vertical_scheme == "sb81":
            W, Om, idc = f("Wm"), f("Om"), f("inv_dc")

            def vadv(w, x):
                pr = np.concatenate([[0.0], w * np.diff(x) * idc, [0.0]])
                return -0.5 * (pr[1:] + pr[:-1])

            A = np.stack([-KAPPA * t_col * (Om @ e) + vadv(W @ e, t_col) for e in np.eye(L)], 1)
        else:
            s = f("sigma")
            A = -np.diag(f("Ds") @ t_col) @ f("Sfull") - KAPPA * np.diag(t_col / s) @ f("Cm")
        return R_DRY * f("Hm") @ A + R_DRY * np.outer(t_col, -f("dsigma"))

    def _vmat(self, M, x):
        return torch.einsum("kj,...jv->...kv", M, x)

    def streamfunctions(self, s: SigmaState):
        return self.ops.inverse_laplacian(s.zeta), self.ops.inverse_laplacian(s.div)

    def column_winds(self, s: SigmaState) -> torch.Tensor:
        """The wind vectors [B, L, V, 3] at A's vertices that the column physics works on."""
        psi, chi = self.streamfunctions(s)
        return self.ops.velocity_xyz(psi, chi)

    def column_state(self, s: SigmaState, du, temp, q, lnps) -> SigmaState:
        """The state after the column physics: its wind change ``du`` (vertex vectors or None) enters as ζ, δ."""
        zeta, div = s.zeta, s.div
        if du is not None:
            dz, dd = self.ops.vort_div(du)
            zeta, div = zeta + dz, div + dd
        return SigmaState(zeta, div, temp, q, lnps)

    def vertex_kinematics(self, s: SigmaState):
        """(u_xyz, ζ, δ) at A's vertices for the output maps."""
        psi, chi = self.streamfunctions(s)
        return self.ops.velocity_xyz(psi, chi), s.zeta, s.div

    @staticmethod
    def virtual_temperature(temp: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """T_v = T(1 + 0.608 q): the density temperature that enters hydrostatics and the PGF."""
        return temp * (1 + 0.6078 * q)

    def geopotential(self, temp: torch.Tensor, q: torch.Tensor | None = None) -> torch.Tensor:
        tv = temp if q is None else self.virtual_temperature(temp, q)
        return self.orography + R_DRY * self._vmat(self.Hm, tv)

    def pressure(self, s: SigmaState) -> torch.Tensor:
        return self.layer_pressure(torch.exp(s.lnps))

    # ------------------------------------------------------------- the vertical coordinate (σ or hybrid σ–p)
    # a hybrid core registers the buffers hybrid_a ([L+1] or [L+1, V], Pa) and hybrid_b ([L+1]): the interface
    # pressures p_{k+½} = a_{k+½} + b_{k+½} pₛ (``SigmaDualCore(hybrid=...)``, design.md §48)

    def interface_pressure(self, ps: torch.Tensor) -> torch.Tensor:
        """p at the L+1 layer boundaries [..., L+1, V] (top first): σ_{k+½} pₛ, or a + b pₛ (hybrid)."""
        if getattr(self, "hybrid_a", None) is None:
            bnd = torch.cat([torch.zeros_like(self.dsigma[:1]), torch.cumsum(self.dsigma, 0)])
            return bnd[:, None] * ps.unsqueeze(-2)
        a = self.hybrid_a if self.hybrid_a.dim() == 2 else self.hybrid_a[:, None]
        return a + self.hybrid_b[:, None] * ps.unsqueeze(-2)

    def layer_dp(self, ps: torch.Tensor) -> torch.Tensor:
        """Δp of the L layers [..., L, V] (the layer masses × g)."""
        if getattr(self, "hybrid_a", None) is None:
            return self.dsigma[:, None] * ps.unsqueeze(-2)
        p = self.interface_pressure(ps)
        return p[..., 1:, :] - p[..., :-1, :]

    def layer_pressure(self, ps: torch.Tensor) -> torch.Tensor:
        """p of the L full levels [..., L, V]: σ_k pₛ, or the mean of the layer's two boundaries (hybrid)."""
        if getattr(self, "hybrid_a", None) is None:
            return self.sigma[:, None] * ps.unsqueeze(-2)
        p = self.interface_pressure(ps)
        return 0.5 * (p[..., 1:, :] + p[..., :-1, :])

    def _tc(self, x: torch.Tensor) -> torch.Tensor:
        """The transported field with the phase-speed correction, x + c K x (identity when it is off)."""
        return x if self.transport_correction == 0 else x + self.transport_correction * self.ops.stiffness(x)

    def set_cover(self, cover) -> None:
        self.cover = cover
        self._f_hat = cover.hat(self.f, "point")  # f = 2Ω sin φ is a harmonic of degree 1: exact on the cover

    def _rot(self, psi: torch.Tensor, x: torch.Tensor, kind: str = "point", planetary: bool = False) -> torch.Tensor:
        """J(ψ, x) of the rotational transport. ``kind``: what the vertex values of x are, a 0-form (``"point"``: T, q,
        pₛ) or a 2-form over the lumped mass (``"cell"``: ζ); ``planetary`` adds f to x (the absolute vorticity)."""
        if self.cover is None:
            return self.ops.jacobian(psi, self._tc(x + self.f if planetary else x))
        return self.cover.jacobian(psi, x, kind, self.ops.jacobian, plus=self._f_hat if planetary else None)

    def _eta_pair(self, psi: torch.Tensor, chi: torch.Tensor, s: SigmaState):
        """(−∇·(η u), k·∇×(η u)) with the part the cover sees on B's edges (``SpectralCover.eta_terms``) and the rest
        on A: for a product B(a, b) = B_cover(a_c, b_c) + B_A(a, b_r) + B_A(a_r, b_c)."""
        cv, J, D = self.cover, self.ops.jacobian, self.ops.div_flux
        z_hat = cv.hat(s.zeta, "cell")
        eta_hat = z_hat + self._f_hat
        eta_r = s.zeta - cv.reconstruct(z_hat, "cell")  # f is a harmonic of degree 1: nothing of it is left over
        eta_c = cv.reconstruct(eta_hat, "point")  # what the mesh's operators read of the cover function
        p_hat, c_hat = cv.hat(psi, "point"), cv.hat(chi, "point")
        psi_r, chi_r = psi - cv.reconstruct(p_hat, "point"), chi - cv.reconstruct(c_hat, "point")
        if self.cover_poisson:  # ψ and χ of the cover's part from the cover's own Δ⁻¹
            p_hat, c_hat = cv.inverse_laplacian_hat(z_hat), cv.inverse_laplacian_hat(cv.hat(s.div, "cell"))
        dz, dd = cv.eta_terms(eta_hat, p_hat, c_hat)
        dz = dz - J(psi, eta_r) - J(psi_r, eta_c) - D(eta_r, chi) - D(eta_c, chi_r)
        dd = dd + D(eta_r, psi) + D(eta_c, psi_r) + J(eta_r, chi) + J(eta_c, chi_r)
        return dz, dd

    def _pa(self, psi: torch.Tensor) -> torch.Tensor:
        """The advecting stream function: ψ − p Kψ (fourth-order Δ⁻¹ζ) when ``poisson_correction`` = p > 0."""
        return psi if self.poisson_correction == 0 else psi - self.poisson_correction * self.ops.stiffness(psi)

    def vertical(self, s: SigmaState, psi, chi):
        """G, σ̇ (full levels for "legacy", the L−1 internal boundaries for "sb81"), ω/p, ∂ln pₛ/∂t."""
        lnps = s.lnps.unsqueeze(-2).expand_as(s.div)
        if self.flux_continuity:
            # mass flux form (design.md §20): pₛG = ∇·(pₛu) = D(pₛ, χ) + J(ψ, pₛ), the conservative DEC divergence of
            # one discrete mass flux, so ∫ ∂pₛ/∂t dA = 0 exactly and ω, σ̇ come from the same flux
            ps = torch.exp(lnps - self.ln_p0)
            ps1 = torch.exp(s.lnps - self.ln_p0).unsqueeze(-2)  # one layer: the Jacobian broadcasts over ψ's layers
            G = (self.ops.div_flux(ps, chi) + self._rot(self._pa(psi), ps1)) / ps
            u_grad = G - s.div
        else:
            u_grad = self._rot(self._pa(psi), s.lnps.unsqueeze(-2)) + self.ops.grad_dot(chi, lnps)  # u·∇ln pₛ per level
            G = s.div + u_grad
        dlnps = -(G * self.dsigma[:, None]).sum(-2)
        if self.vertical_scheme == "sb81":
            sdot = self._vmat(self.Wm, G)
            omega_p = u_grad - self._vmat(self.Om, G)
            return G, sdot, omega_p, dlnps, u_grad
        sdot = self._vmat(self.Sfull, G)
        omega_p = u_grad - self.inv_sigma[:, None] * self._vmat(self.Cm, G)
        return G, sdot, omega_p, dlnps, u_grad

    def _half_diff(self, x):
        """(x_{k+1} − x_k)/(σ_{k+1} − σ_k) at the internal boundaries."""
        return (x[..., 1:, :] - x[..., :-1, :]) * self.inv_dc[:, None]

    @staticmethod
    def _to_centres(h):
        """½(h_{k−½} + h_{k+½}) with h = 0 at the top and the ground."""
        z = torch.zeros_like(h[..., :1, :])
        hp = torch.cat([z, h, z], -2)
        return 0.5 * (hp[..., 1:, :] + hp[..., :-1, :])

    def vertical_advection(self, sdot_half, x):
        """−(σ̇ ∂x/∂σ) at layer centres (dinosaur's centred_vertical_advection)."""
        return -self._to_centres(sdot_half * self._half_diff(x))

    # ------------------------------------------------------------- tendencies
    def tendency(self, s: SigmaState) -> SigmaState:
        o = self.ops
        J, D, Gd = o.jacobian, o.div_flux, o.grad_dot
        psi, chi = self.streamfunctions(s)
        eta = s.zeta + self.f
        phi = self.geopotential(s.temp, s.q)
        tv = self.virtual_temperature(s.temp, s.q)
        ke = o.kinetic_energy(psi, chi)
        if self.cover is not None and self.cover_poisson:
            self.cover.stream(self._pa(psi), zeta=s.zeta)  # the advecting ψ of this tendency, inverted on the cover
        _, sdot, omega_p, dlnps, _ = self.vertical(s, psi, chi)
        lnps = s.lnps.unsqueeze(-2).expand_as(s.temp)
        if self.reference_state is not None:
            # design.md §46: −∇_σΦ − RT∇ln pₛ = −∇[Φₛ − Φ_r(pₛ) + RH(T − T_r)] − R(T − T_r)∇ln pₛ
            tv, h_s = self.reference_departures(s, tv)
            phi = h_s.unsqueeze(-2) + R_DRY * self._vmat(self.Hm, tv)
        pa = self._pa(psi)
        if self.cover is not None and self.cover_eta:
            z_eta, d_eta = self._eta_pair(psi, chi, s)
            dzeta = z_eta - R_DRY * J(tv, lnps)
            ddiv = d_eta - o.laplacian(ke + phi) - R_DRY * D(tv, lnps)
        else:
            dzeta = -self._rot(pa, s.zeta, "cell", planetary=True) - D(eta, chi) - R_DRY * J(tv, lnps)
            ddiv = D(eta, psi) + J(eta, chi) - o.laplacian(ke + phi) - R_DRY * D(tv, lnps)
        dT = -self._rot(pa, s.temp) - Gd(chi, s.temp) + KAPPA * s.temp * omega_p
        dq = -self._rot(pa, s.q) - Gd(chi, s.q)
        if self.include_vertical_advection and self.vertical_scheme == "sb81":
            # σ̇ ∂v/∂σ = ½[σ̇_{k+½}(v_{k+1}−v_k)/Δσ + σ̇_{k−½}(v_k−v_{k−1})/Δσ], v = k×∇ψ + ∇χ ⇒ its curl and
            # divergence are D(σ̇, ∂ψ) + J(σ̇, ∂χ) and J(∂ψ, σ̇) + D(σ̇, ∂χ) on each boundary, averaged to centres
            psi_h, chi_h = self._half_diff(psi), self._half_diff(chi)
            dzeta = dzeta - self._to_centres(D(sdot, psi_h) + J(sdot, chi_h))
            ddiv = ddiv - self._to_centres(J(psi_h, sdot) + D(sdot, chi_h))
            dT = dT + self.vertical_advection(sdot, s.temp)
            dq = dq + self.vertical_advection(sdot, s.q)
        elif self.include_vertical_advection:
            psi_s, chi_s = self._vmat(self.Ds, psi), self._vmat(self.Ds, chi)
            dzeta = dzeta - D(sdot, psi_s) - J(sdot, chi_s)
            ddiv = ddiv - J(psi_s, sdot) - D(sdot, chi_s)
            dT = dT - sdot * self._vmat(self.Ds, s.temp)
            dq = dq - sdot * self._vmat(self.Ds, s.q)
        if self.casimir_tau > 0:
            dzeta = dzeta + o.casimir_dissipation(psi, eta, self.casimir_tau, self.casimir_kmax)
        tend = SigmaState(dzeta, ddiv, dT, dq, dlnps)
        if self.nu > 0:
            lap = o.laplacian
            hyp = lambda x: lap(lap(x - x.mean(-1, keepdim=True)))  # noqa: E731
            # (Δ + μ₁)² on ζ, δ (zero on rigid rotations) and ∇⁴ on T_bal: ``hyper_forcing``
            # diffuse departures from the terrain-balanced state, not the raw σ-surface fields (otherwise
            # diffusion of ln pₛ and of T along tilted σ leaves would itself generate circulation over
            # mountains, cf. the orographic correction of horizontal diffusion in IFS):
            #   ln pₛ + Φₛ/(R T_L)  (hydrostatic surface-pressure anomaly)
            #   T − (∂T/∂ln σ)(ln pₛ − mean): first-order transfer from σ leaves to pressure surfaces,
            #   ∇_p T = ∇_σ T − (∂T/∂ln p) ∇ln pₛ  (coefficient frozen)
            lnps_bal = self.diffused_lnps(s, self.virtual_temperature(s.temp, s.q))
            f_zeta, f_div, f_temp = self.hyper_forcing(s)
            heat = self.viscous_heating(s, psi, chi, f_zeta, f_div) / CP_DRY if self.hyper_heating else 0.0
            tend = SigmaState(
                tend.zeta + f_zeta,
                tend.div + f_div,
                tend.temp + f_temp + heat,
                tend.q - self.nu * self._mass_weight(s) * hyp(s.q),
                tend.lnps - self.nu * (self._conservative_lnps_diffusion(s, lnps_bal) if self.flux_continuity
                                       else hyp(lnps_bal)),
            )
        return tend

    # ------------------------------------------------------------- reference state (design.md §46)
    reference_state = None  # design.md §46: "standard" = departures from the US standard atmosphere

    def set_reference_state(self, reference_state: str | None) -> None:
        if reference_state not in (None, "standard"):
            raise ValueError(f"reference_state must be None or 'standard', got {reference_state!r}")
        self.reference_state = reference_state

    def reference_departures(self, s: SigmaState, tv: torch.Tensor):
        """(T_v − T_r(σpₛ), Φₛ − Φ_r(pₛ)) for the pressure-gradient force."""
        from ncore.dynamics import reference

        ps = torch.exp(s.lnps)
        tr = reference.temperature(self.sigma[:, None] * ps.unsqueeze(-2))
        return tv - tr, self.orography - reference.geopotential(ps)

    def diffused_temperature(self, s: SigmaState) -> torch.Tensor:
        """The temperature the ∇⁴ acts on: T − T_r(σpₛ) with the reference state, the balanced T otherwise."""
        if self.reference_state is None:
            return self.balanced_temperature(s)
        from ncore.dynamics import reference

        return s.temp - reference.temperature(self.sigma[:, None] * torch.exp(s.lnps).unsqueeze(-2))

    def diffused_lnps(self, s: SigmaState, tv: torch.Tensor) -> torch.Tensor:
        """ln pₛ − ln p_r(Φₛ) with the reference state; ln pₛ + Φₛ/(R T_v,lowest) (sea-level reduction) otherwise."""
        if self.reference_state is None:
            return s.lnps + self.orography / (R_DRY * tv[..., -1, :].detach())
        from ncore.dynamics import reference

        return s.lnps - reference.log_pressure_of_geopotential(self.orography)

    def balanced_temperature(self, s: SigmaState) -> torch.Tensor:
        """T − (∂T/∂ln σ)(ln pₛ − mean): T carried from the σ leaf to the pressure surface of the layer's mean
        pressure (first order, coefficient frozen). The ∇⁴ diffusion of T and the available potential energy of
        ``ncore.stochastic.exchange`` act on this field, not on T along the tilted σ leaves."""
        dT_dlnsig = (self.sigma[:, None] * self._vmat(self.Ds, s.temp)).detach()
        return s.temp - dT_dlnsig * (s.lnps - s.lnps.mean(-1, keepdim=True)).unsqueeze(-2)

    def hyper_forcing(self, s: SigmaState):
        """The ∇⁴ terms of ``tendency`` alone: (f_ζ, f_δ, f_T) = (−c_ζν(Δ+μ₁)²ζ, −ν(Δ+μ₁)²δ, −ν(p̄/pₛ)∇⁴T_bal)."""
        lap = self.ops.laplacian
        kil = lambda x: lap(x) + self.mu1 * x  # noqa: E731
        hyp = lambda x: lap(lap(x - x.mean(-1, keepdim=True)))  # noqa: E731
        t_bal = self.diffused_temperature(s)
        if self.cover is not None and self.cover_dissipation > 0:
            f_zeta = -self.zeta_hyper_scale * self.nu * self._cover_hyper(s.zeta)
            f_div = -self.nu * self._cover_hyper(s.div)
        else:
            f_zeta = -self.zeta_hyper_scale * self.nu * kil(kil(s.zeta))
            f_div = -self.nu * kil(kil(s.div))
        f_temp = -self.nu * self._mass_weight(s) * hyp(t_bal)
        return f_zeta, f_div, f_temp

    def _cover_hyper(self, x: torch.Tensor) -> torch.Tensor:
        """(Δ + μ₁)² of a cell field with the cover's part replaced by its scale-selective spectral form (cover_dissipation)."""
        cv = self.cover
        kil = lambda y: self.ops.laplacian(y) + self.mu1 * y  # noqa: E731
        if getattr(self, "_cover_rate", None) is None or self._cover_rate[0] != self.cover_dissipation:
            n = torch.as_tensor(cv.degree, dtype=cv.B.dtype)
            e = ((n * (n + 1) - 2) / (n[-1] * (n[-1] + 1) - 2)).clamp(min=0)  # e_n / e_N
            top = cv.Bc[:, n == n[-1]].T.to(self.ops.mass.dtype)  # cell values of the degree-N harmonics
            mesh_N = (self.ops.mass * kil(kil(top)) * top).sum() / (self.ops.mass * top * top).sum()
            rate = mesh_N * e ** (2 + self.cover_dissipation)  # = the mesh's own rate at n = N
            rate[0] = 0.0  # the mean (∫ζ = 0) and n = 1 (e = 0) are not touched
            self._cover_rate = (self.cover_dissipation, rate.to(cv.B.dtype))
        x_hat = cv.hat(x, "cell")
        x_r = x - cv.reconstruct(x_hat, "cell")
        x_r = x_r - (self.ops.mass * x_r).sum(-1, keepdim=True) / self.ops.mass.sum()  # a constant is not damped: Σ M (…) = 0
        return kil(kil(x_r)) + cv.reconstruct(x_hat * self._cover_rate[1], "cell")

    def viscous_heating(self, s: SigmaState, psi, chi, f_zeta, f_div) -> torch.Tensor:
        """Local heating ε ≥ 0 (W/kg) that returns the kinetic energy the viscosity (f_zeta, f_div) removes.

        The loss is the first variation of the core's own discrete K (``ops.kinetic_energy`` is a quadratic form,
        so by polarisation dK = K(ψ+δψ, χ+δχ) − K(ψ, χ) − K(δψ, δχ) exactly), δψ = Δ⁻¹f_ζ, δχ = Δ⁻¹f_δ. Pointwise
        −dK is not sign-definite (it also holds the divergence of a flux of energy), so on every layer its
        positive part is rescaled to the layer's pₛ-weighted total: ∫ dm ε = −∫ dm dK on each σ layer (M∇H = 0,
        the total energy keeps its value) and ε ≥ 0 everywhere (entropy production ε/T ≥ 0)."""
        ke = self.ops.kinetic_energy
        dpsi, dchi = self.ops.inverse_laplacian(f_zeta), self.ops.inverse_laplacian(f_div)
        dk = ke(psi + dpsi, chi + dchi) - ke(psi, chi) - ke(dpsi, dchi)  # [..., L, V], W/kg
        e = -dk
        w = torch.exp(s.lnps).unsqueeze(-2) * self.ops.mass  # pₛ dA: the mass weight on a σ layer
        loss = (w * e).sum(-1, keepdim=True)
        pos = e.clamp(min=0)
        norm = (w * pos).sum(-1, keepdim=True)
        ok = (loss > 0) & (norm > 0)
        return torch.where(ok, pos * loss / torch.where(ok, norm, torch.ones_like(norm)), e)

    def _mass_weight(self, s: SigmaState):
        """p̄/pₛ with ``flux_continuity`` (1 otherwise): the ∇⁴ diffusion of a layer quantity x is then
        pₛ ∂x/∂t = −ν p̄ ∇⁴x, so ∫∫ x dm (tracer mass, enthalpy) is not changed by it (∫∇⁴x dA = 0 exactly)."""
        if not self.flux_continuity:
            return 1.0
        ps = torch.exp(s.lnps)
        pbar = self.ops.integrate(ps) / self.ops.integrate(torch.ones_like(ps))
        return (pbar[..., None] / ps).unsqueeze(-2)

    def _conservative_lnps_diffusion(self, s: SigmaState, lnps_bal: torch.Tensor) -> torch.Tensor:
        """∇⁴ diffusion of the balanced surface pressure in mass form: pₛ ∂ln pₛ/∂t = −ν∇⁴(p̄ ln pₛ_bal) with the
        global-mean p̄, so the diffusion moves mass but never creates it (∫∇⁴x dA = 0 exactly)."""
        lap = self.ops.laplacian
        ps = torch.exp(s.lnps)
        pbar = (self.ops.integrate(ps) / self.ops.integrate(torch.ones_like(ps)))[..., None]
        x = pbar * (lnps_bal - lnps_bal.mean(-1, keepdim=True))
        return lap(lap(x)) / ps

    def lnps_diffusion_mass(self, s: SigmaState):
        """pₛ × (the ∇⁴ part of ∂ln pₛ/∂t) with ``flux_continuity``: mass moved by the numerical diffusion. The tracer
        update leaves it out, so the water in the moved air is not counted twice (∫q × this ≠ 0); 0 otherwise."""
        if not (self.flux_continuity and self.nu > 0):
            return 0.0
        tv = self.virtual_temperature(s.temp, s.q)
        lnps_bal = self.diffused_lnps(s, tv)
        return -self.nu * torch.exp(s.lnps) * self._conservative_lnps_diffusion(s, lnps_bal)

    def mass_tendency(self, x: SigmaState, tend: SigmaState) -> torch.Tensor:
        """∂pₛ/∂t = pₛ ∂ln pₛ/∂t: with ``flux_continuity`` the dynamical part is the conservative divergence of the
        mass flux, so its global integral is zero to round-off."""
        return torch.exp(x.lnps) * tend.lnps

    # ------------------------------------------------------------- mass-conserving and geometric time steps
    def step_imex_mass(self, s: SigmaState, dt: float, forcing: SigmaState | None = None) -> SigmaState:
        """SIL3 IMEX step whose surface pressure is advanced in mass form (design.md §20): the stages are those of
        ``step_imex``; the new pₛ = pₛⁿ + Δt Σ_j [b_j^ex (P_j − L_j) + b_j^im L_j], with P_j = pₛ ∂ln pₛ/∂t at stage j
        (the conservative mass-flux divergence) and L_j = −Σ_k Δσ_k ∇·(pₛⁿ ∇χ_j,k) its stiff (gravity-wave) part.
        Both are divergences, so ∫pₛ dA changes only by what ``forcing`` adds: mass is conserved by the equations
        and the step, not restored afterwards. Also removes the float32 round-off drift of advancing ln pₛ."""
        a_ex = [[1 / 3], [1 / 6, 1 / 2], [1 / 2, -1 / 2, 1]]
        a_im = [[1 / 6, 1 / 6], [1 / 3, 0, 1 / 3], [3 / 8, 0, 3 / 8, 1 / 4]]
        b_ex = [1 / 2, -1 / 2, 1, 0]
        b_im = [3 / 8, 0, 3 / 8, 1 / 4]

        def F(x):
            t = self.explicit_terms(x)
            return t if forcing is None else t + (forcing(x) if callable(forcing) else forcing)

        G = self.implicit_terms
        ps0 = torch.exp(s.lnps)
        ys, f, g = [s], [F(s)], [G(s)]
        for i in range(1, 4):
            y = s
            for j in range(i):
                if a_ex[i - 1][j]:
                    y = y + f[j].scale(dt * a_ex[i - 1][j])
                if a_im[i - 1][j]:
                    y = y + g[j].scale(dt * a_im[i - 1][j])
            y = self.implicit_inverse(y, dt * a_im[i - 1][i])
            ys.append(y)
            f.append(F(y) if (i < 3 and any(a_ex[k][i] for k in range(i, 3))) or b_ex[i] else None)
            g.append(G(y))
        out = s
        dps = torch.zeros_like(ps0)
        dQ = torch.zeros_like(s.q)  # tracer mass pₛq: Σ_j b_j^ex [pₛ ∂q/∂t + q ∂pₛ/∂t]_j, each ∫ = 0 exactly
        for j in range(4):
            if b_ex[j]:
                out = out + f[j].scale(dt * b_ex[j])
            if b_im[j]:
                out = out + g[j].scale(dt * b_im[j])
            psi_j, chi_j = self.streamfunctions(ys[j])
            L_j = -(self.ops.div_flux(ps0.unsqueeze(-2), chi_j) * self.dsigma[:, None]).sum(-2)
            if b_ex[j]:
                ps_j = torch.exp(ys[j].lnps)
                P_j = ps_j * (f[j].lnps + g[j].lnps)
                dps = dps + b_ex[j] * (P_j - L_j)
                Pq = P_j - self.lnps_diffusion_mass(ys[j])  # advective mass flux divergence only
                dQ = dQ + b_ex[j] * (ps_j.unsqueeze(-2) * f[j].q + ys[j].q * Pq.unsqueeze(-2))
            if b_im[j]:
                dps = dps + b_im[j] * L_j
        ps1 = (ps0 + dt * dps).clamp_min(1e3)
        q1 = (ps0.unsqueeze(-2) * s.q + dt * dQ) / ps1.unsqueeze(-2)
        return SigmaState(out.zeta, out.div, out.temp, q1, torch.log(ps1))

    def step_midpoint(self, s: SigmaState, dt: float, forcing: SigmaState | None = None) -> SigmaState:
        """Implicit midpoint rule x¹ = x⁰ + Δt F(½(x⁰ + x¹)) (one-leg θ-rule for ``midpoint_theta`` ≠ ½), design.md §20.

        The implicit midpoint rule is symplectic for canonical systems, a Poisson integrator for linear Poisson
        structures, and keeps every quadratic invariant of the semi-discrete flow, among them the energy and the
        potential enstrophy of the 2-D Lie–Poisson part (Cotter 2023 §7.5; Hairer–Lubich–Wanner VI.4). It neither damps
        nor amplifies gravity waves, so its stability relies on solving the implicit equation, not on numerical
        damping. Solver: ``midpoint_iters`` quasi-Newton iterations x ← x + P⁻¹r(x) preconditioned by the gravity-wave
        operator P = I − θΔt L (ENDGame / LFRic SIQN; Cotter 2023 §5.4), accelerated by Anderson mixing of depth
        ``midpoint_anderson`` (a secant update of the Jacobian on the iterates): L is linearised about T_ref(σ), and
        where the actual static stability is much larger (polar stratosphere of JW2006) the plain iteration contracts
        only by ≈0.7 per sweep at Δt = 90 min and three sweeps let a grid-scale error grow (design.md §20.4).
        pₛ is advanced in mass form with the midpoint mass flux, so ∫pₛ is conserved exactly."""

        def F(x):
            t = self.tendency(x)
            return t if forcing is None else t + (forcing(x) if callable(forcing) else forcing)

        th = self.midpoint_theta
        names = ("zeta", "div", "temp", "q", "lnps")

        def flat(x: SigmaState, w) -> torch.Tensor:
            return torch.cat([(getattr(x, n) * wi).reshape(x.lnps.shape[0], -1) for n, wi in zip(names, w)], 1).double()

        def unflat(v: torch.Tensor, w) -> SigmaState:
            out, i = [], 0
            for n, wi in zip(names, w):
                ref = getattr(s, n)
                k = ref[0].numel()
                out.append((v[:, i:i + k].reshape(ref.shape) / wi).to(ref.dtype))
                i += k
            return SigmaState(*out)

        x1 = s
        hist_x, hist_f, w = [], [], None
        m = self.midpoint_anderson
        self.midpoint_residual = None
        for it in range(self.midpoint_iters):
            mid = s.scale(1 - th) + x1.scale(th)
            r = s + F(mid).scale(dt) + x1.scale(-1.0)  # residual of the midpoint equation
            dx = self.implicit_inverse(r, th * dt)  # P⁻¹ r: quasi-Newton increment
            if m <= 0:
                x1 = x1 + dx
                continue
            if w is None:  # per-field weights: the first increment sets the scale of each field
                w = []
                for n in names:
                    a = getattr(dx, n)
                    sc = float(a.abs().max())
                    w.append(1.0 / sc if sc > 0 else 1.0)
            xv, fv = flat(x1, w), flat(dx, w)
            hist_x.append(xv)
            hist_f.append(fv)
            if len(hist_x) > m + 1:
                hist_x.pop(0)
                hist_f.pop(0)
            if len(hist_x) == 1:
                x1 = x1 + dx
                continue
            dX = torch.stack([hist_x[j + 1] - hist_x[j] for j in range(len(hist_x) - 1)], -1)  # [B, N, k]
            dF = torch.stack([hist_f[j + 1] - hist_f[j] for j in range(len(hist_f) - 1)], -1)
            # γ = argmin ‖f − ΔF γ‖ (per sample, Tikhonov-regularised normal equations)
            A = dF.transpose(1, 2) @ dF
            A = A + 1e-10 * torch.diagonal(A, dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(A.shape[-1], dtype=A.dtype)
            gam = torch.linalg.solve(A, (dF.transpose(1, 2) @ fv[..., None]))[..., 0]
            xn = xv + fv - ((dX + dF) @ gam[..., None])[..., 0]
            x1 = unflat(xn, w)
            self.midpoint_residual = float(fv.abs().max())
        mid = s.scale(1 - th) + x1.scale(th)
        Fm = F(mid)
        ps0, psm = torch.exp(s.lnps), torch.exp(mid.lnps)
        Pm = psm * Fm.lnps
        ps1 = (ps0 + dt * Pm).clamp_min(1e3)
        # tracer mass pₛq in the same flux form: ∫[pₛ ∂q/∂t + q ∂pₛ/∂t]_mid dA = 0 exactly
        Pq = Pm - self.lnps_diffusion_mass(mid)
        q1 = (ps0.unsqueeze(-2) * s.q + dt * (psm.unsqueeze(-2) * Fm.q + mid.q * Pq.unsqueeze(-2))) / ps1.unsqueeze(-2)
        out = s + Fm.scale(dt)
        return SigmaState(out.zeta, out.div, out.temp, q1, torch.log(ps1))

    # ------------------------------------------------------------- IMEX
    def linear_geopotential(self, temp: torch.Tensor, lnps: torch.Tensor) -> torch.Tensor:
        """g in the linear gravity-wave operator: δ̇_lin = −Δg,  g = R H T + R T_ref ln pₛ."""
        return R_DRY * self._vmat(self.Hm, temp) + R_DRY * self.t_ref[:, None] * lnps.unsqueeze(-2)

    def implicit_terms(self, s: SigmaState) -> SigmaState:
        z = torch.zeros_like(s.zeta)
        ddiv = -self.ops.laplacian(self.linear_geopotential(s.temp, s.lnps))
        dT = self._vmat(self.A_lin, s.div)
        dl = (s.div * self.b_lin[:, None]).sum(-2)
        return SigmaState(z, ddiv, dT, torch.zeros_like(s.q), dl)

    def explicit_terms(self, s: SigmaState) -> SigmaState:
        return self.tendency(s) + self.implicit_terms(s).scale(-1.0)

    def implicit_inverse(self, s: SigmaState, gamma: float) -> SigmaState:
        if gamma == 0:
            return s
        geo = self.linear_geopotential(s.temp, s.lnps)
        rhs = s.div - gamma * self.ops.laplacian(geo)
        r = self._vmat(self.vm_Einv, rhs) @ self.hm_fwd
        r = r / (1 + gamma**2 * self.vm_c2[:, None] * self.hm_mu[None, :])
        div = self._vmat(self.vm_E, r @ self.hm_inv)
        if self.exact_harmonic:
            # the Helmholtz operator is the identity on the harmonic 2-form (constant), so the area mean of δ must pass
            # through unchanged; restore it exactly (the eigenbasis is only float32-accurate)
            div = div - self.ops.mean(div)[..., None] + self.ops.mean(s.div)[..., None]
        temp = s.temp + gamma * self._vmat(self.A_lin, div)
        lnps = s.lnps + gamma * (div * self.b_lin[:, None]).sum(-2)
        return SigmaState(s.zeta, div, temp, s.q, lnps)

    # same SIL3 driver as the isobaric core
    from ncore.dynamics.primitive import PressurePrimitiveEquations as _P

    step_imex = _P.step_imex
    step = _P.step
    del _P

    # ------------------------------------------------------------- Noether charges
    def total_mass(self, s: SigmaState) -> torch.Tensor:
        """∫ pₛ/g dA (kg): a Casimir of the compressible Lie–Poisson bracket (density advected by the flow)."""
        return self.ops.integrate(torch.exp(s.lnps)) / GRAVITY

    def total_energy(self, s: SigmaState) -> torch.Tensor:
        """∫∫ (K + c_p T) dp/g dA + ∫ Φₛ pₛ/g dA (J): the Noether charge of time translation (dry, adiabatic)."""
        psi, chi = self.streamfunctions(s)
        ke = self.ops.kinetic_energy(psi, chi)
        dm = torch.exp(s.lnps).unsqueeze(-2) * self.dsigma[:, None] / GRAVITY
        col = (dm * (ke + CP_DRY * s.temp)).sum(-2) + self.orography * torch.exp(s.lnps) / GRAVITY
        return self.ops.integrate(col)

    def integrate(self, s: SigmaState, duration: float, n_steps: int, forcing: SigmaState | None = None,
                  scheme: str = "imex", noise=None, column=None, exchange=None, doy=None, tap=None) -> SigmaState:
        """Integrate dS = [Dyn(S) + forcing] dt (+ noise), as the isobaric core, with optional fixers. ``forcing`` is a
        tendency state held over the call or a callable x ↦ tendency state evaluated at every stage (the Π field's
        pressure tendency is given as ∂pₛ/∂t, so its ln pₛ tendency depends on the stage's pₛ: design.md §22).

        Mass fixer: the ln pₛ form of the continuity equation and the time stepping do not keep ∫pₛ (the pure core
        gained 1.8 % of its mass in 10 days from ERA5 states). After every sub-step ln pₛ is shifted uniformly so
        that the mass equals its value before the sub-step plus what the forcing adds (∫pₛ F_lnps dt); with
        ``mass_fixer = "dry"`` the forcing may only redistribute mass (the dry-air mass of the whole atmosphere is
        conserved, and a learned physics that was trained to offset the core's drift must not keep doing so).
        Energy fixer (no forcing only): the total energy the dynamics lose in a sub-step, mostly the kinetic energy
        taken out by the hyperdiffusion, is put back as a uniform warming, as energy fixers in GCMs do.
        ``column(s, dt)``: fibre-wise physics applied after every sub-step (Lie–Trotter splitting; it exchanges
        energy with the surface and space, so the energy fixer is off when it is given).
        ``exchange``: an ``ncore.stochastic.exchange.ItoEnergyExchange`` (design.md §21). Before the sub-step the
        energy the ∇⁴ terms are about to remove is booked into its sub-grid reservoir; after it the reservoir is
        released as a random rotational kick whose Itô correction is the mean kinetic-energy generation.
        ``doy``: day of year [B] of the start; with ``self.pi`` set the core integrates its full equation
        dx = [Dyn(x) + Π(x, t) + forcing] dt, the Π field's creation and annihilation included (design.md §22.7).
        ``tap(k, s)``: called with the state after the k-th sub-step (k = 1 … n_steps)."""
        if self.pi is not None and doy is not None:
            forcing = self.pi.forcing(self, s, doy, duration, n_steps, extra=forcing)
        dt = duration / n_steps
        if scheme == "imex":
            stepper = self.step_imex_mass if self.flux_continuity else self.step_imex
        elif scheme == "midpoint":
            stepper = self.step_midpoint
        else:
            stepper = self.step
        for k in range(n_steps):
            dw = noise(s, dt) if noise is not None else None
            if hasattr(forcing, "begin_step"):  # a forcing with its own time evolution and ledger (Π field, §22)
                forcing.begin_step(self, s, dt)
            if exchange is not None:
                s = exchange.feed(self, s, dt)
            if self.mass_fixer:
                m_target = self.total_mass(s)
                if forcing is not None and self.mass_fixer != "dry":
                    f_now = forcing(s) if callable(forcing) else forcing
                    m_target = m_target + dt * self.ops.integrate(torch.exp(s.lnps) * f_now.lnps) / GRAVITY
            e0 = self.total_energy(s) if (self.energy_fixer and forcing is None and column is None) else None
            s_begin = s
            s = stepper(s, dt, forcing)
            if self.mass_fixer:
                shift = torch.log(m_target / self.total_mass(s))
                s = SigmaState(s.zeta, s.div, s.temp, s.q, s.lnps + shift[..., None])
            if e0 is not None:
                dT = (e0 - self.total_energy(s)) / (CP_DRY * self.total_mass(s))
                s = SigmaState(s.zeta, s.div, s.temp + dT[..., None, None], s.q, s.lnps)
            if column is not None:
                s_pre = s
                s = column(s, dt)
                if exchange is not None:
                    exchange.feed_column(self, s_pre, s)
            if hasattr(forcing, "end_step"):  # the Π field's metric part: the core's own change, scaled at once (§28)
                s = forcing.end_step(self, s_begin, s, dt)
            if dw is not None:
                s = s + dw
            if exchange is not None:
                s = exchange.release(self, s, dt)
            if tap is not None:
                tap(k + 1, s)
        return s
