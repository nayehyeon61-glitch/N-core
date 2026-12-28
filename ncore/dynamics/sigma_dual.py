"""The σ core with both manifolds carrying variables (design.md §38): the 13-layer form of §37.

The two staggered icosahedral manifolds as a C-grid (TRiSK: Thuburn et al. 2009, Ringler et al. 2010;
``ncore.manifold.trisk.DualMesh``) under the σ layers of ``SigmaPrimitiveEquations``:

    A's vertices i = B's cells       T, q, ln pₛ (cell averages), Φ, σ̇, ω/p, K
    the rhombi e (A edge ⟂ B edge)   u_e, the wind's component along the A edge on every layer (a 1-form)
    B's vertices v = A's triangles   η = ζ + f and the potential vorticity η/pₛ (circulation of A's edges)

Vector-invariant momentum with the mass flux F = pₛ,e u (pₛ,e the mean of the edge's two cells):

    ∂u/∂t = Q⊥(F) − GRAD(K + Φ) − R T̄_v,e GRAD(ln pₛ) − σ̇_e ∂u/∂σ − ν[c_ζ L_r(L_r + μ₁) + L_d(L_d + μ₁)] u
    Q⊥(F) = ½[q_e W F + W(q_e F)],  q = η/pₛ at B's vertices (energy-conserving Coriolis: no work, any q_e)
    ∂pₛ/∂t = −Σ_k Δσ_k DIV(F_k),   G = DIV(F)/pₛ,   σ̇ and ω/p from G as the SB81 layers of the σ core
    ∂T/∂t = [−DIV(F T_e) + T DIV(F)]/pₛ − σ̇ ∂T/∂σ + κT ω/p,   q likewise without the κ term
    ω/p = (u·∇ln pₛ)_i − (SB81 vertical sum of G),   (u·∇ln pₛ)_i = (1/(A_i pₛ,i)) Σ_e∈i ½dc dv pₛ,e u_e GRAD(ln pₛ)_e

Where energy flows: Σ_i A_i Φ_i DIV(F)_i = −Σ_e dc dv F_e GRAD(Φ)_e (the pressure work of A ↔ the kinetic energy of the
rhombi), and the ω/p term of T, Σ_i A_i pₛ R T (u·∇ln pₛ)_i = Σ_e dc dv pₛ,e u_e R T̄_e GRAD(ln pₛ)_e, is the same sum
as the second pressure term on the rhombi. GRAD ln pₛ (not GRAD pₛ / pₛ,e) keeps an isothermal atmosphere at rest
over any terrain exactly: GRAD Φ_k = GRAD Φₛ and R T GRAD ln pₛ = −GRAD Φₛ cancel edge by edge. L_r = −SKEW∘CURL
and L_d = GRAD∘DIV are the rotational and divergent parts of the vector Laplacian (L_r L_d = L_d L_r = 0), μ₁ the
l = 1 eigenvalue of CURL∘SKEW (B's rigid rotations: L_r(L_r + μ₁) is zero on them, so the viscosity keeps the angular
momentum), ν = 1/(τ λ_max²) with λ_max of the vector Laplacian (the scale of B's edges). The scalars on A's cells keep
the ∇⁴ of the vertex core with A's own λ_max. ``apvm_tau`` > 0: anticipated potential vorticity (Ringler et al.
2010), q_e − ½τ u·∇q, which removes potential enstrophy at the grid scale and leaves the energy as it is (the TRiSK form
of the vertex core's Casimir dissipation).

Gravity waves are implicit as in the vertex core, with the Helmholtz problem on A's cells (Δ_A = DIV∘GRAD):
δ = DIV u, u ← u − γ GRAD g. ``step_imex_mass`` advances pₛ in mass form, so ∫pₛ is kept to round-off."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
from torch import nn

from ncore.dynamics.columns import ContinuousColumns
from ncore.dynamics.primitive import CP_DRY, GRAVITY, KAPPA, OMEGA, R_DRY, StateOps
from ncore.dynamics.helmholtz import Chebyshev
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold.trisk import DualMesh


@dataclass
class SigmaDualState(StateOps):
    """u [B, L, E] on the rhombi; T, q [B, L, V] and ln pₛ [B, V] on A's vertices (B's cells)."""

    u: torch.Tensor
    temp: torch.Tensor
    q: torch.Tensor
    lnps: torch.Tensor


class Stencil(nn.Module):
    """A sparse matrix [N_out, N_in] applied to the last dimension by gathers (padded rows).

    ``NCORE_STENCIL=csr`` in the environment applies it on the CPU as a compressed-row matrix product instead (MKL):
    4 to 20 times faster on the core's stencils, the same sums in another order, so results agree to round-off and a
    chaotic run is another realisation. Pairs of runs must therefore use the same setting (as with the number of
    threads); the default keeps the realisations of the runs recorded in docs/design.md. Gradients and other devices
    take the gathers."""

    def __init__(self, M: sp.spmatrix, dtype=torch.float32):
        super().__init__()
        M = sp.csr_matrix(M)
        M.sum_duplicates()
        n = np.diff(M.indptr)
        k = max(int(n.max()), 1)
        rows = np.repeat(np.arange(M.shape[0]), n)
        pos = np.arange(M.nnz) - M.indptr[rows]
        idx = np.zeros((M.shape[0], k), dtype=np.int64)
        w = np.zeros((M.shape[0], k))
        idx[rows, pos] = M.indices
        w[rows, pos] = M.data
        self.shape = M.shape
        self.register_buffer("idx", torch.as_tensor(idx), persistent=False)
        self.register_buffer("w", torch.as_tensor(w, dtype=dtype), persistent=False)
        self._csr = None
        if os.environ.get("NCORE_STENCIL", "gather") == "csr":
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
                self._csr = torch.sparse_csr_tensor(torch.as_tensor(M.indptr, dtype=torch.int64), torch.as_tensor(M.indices, dtype=torch.int64),
                                                    torch.as_tensor(M.data, dtype=dtype), size=M.shape, check_invariants=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A = self._csr
        if A is not None and x.device.type == "cpu" and x.dtype == A.dtype and not x.requires_grad:
            y = A @ x.reshape(-1, self.shape[1]).T.contiguous()
            return y.T.reshape(*x.shape[:-1], self.shape[0]).contiguous()
        g = x.index_select(-1, self.idx.reshape(-1)).unflatten(-1, tuple(self.idx.shape))
        return (g * self.w).sum(-1)


class BlowUp(RuntimeError):
    """The state left the range the scheme can integrate: the CFL split of ``step_imex_mass`` asked for more sub-steps
    than ``cfl_split_max``. Without the limit a run that has gone unstable keeps splitting its steps (k grows with the
    wind) until the memory is gone; with it the caller can drop the sample (design.md §62.7)."""


class SigmaDualCore(SigmaPrimitiveEquations):
    def __init__(self, ops, orography: torch.Tensor, apvm_tau: float = 0.0, zeta_scale: float = 1.0,
                 scalar_nu: str = "cells", wind_nu: str = "own", scalar_order: int = 2, pv_order: int = 2,
                 output_sharpen: float = 0.12, partner_tau_s: float | None = None, partner_heat: bool = False,
                 cfl_max: float | None = None, cfl_total: float | None = None, fourth_rotation: float | None = None,
                 fourth_gamma: float = 0.0,
                 reference_state: str | None = None, continuous_columns: str | None = None,
                 hybrid: dict | None = None, columns_pgf_form: str = "point", columns_diffusion: bool = True,
                 hodge_poly: dict | None = None, ke_corners: float = 0.0, **kw):
        """``ops``/``orography``/``kw``: as ``SigmaPrimitiveEquations`` (vertical_scheme must be "sb81").
        ``partner_tau_s``: the wind's ∇⁴ becomes an exchange with the partners A*, B* (design.md §39–40) with memory
        γ⁻¹ = partner_tau_s (None: the ∇⁴ term); ``partner_heat``: what leaves the partners (2γE*) heats A's cells.
        ``scalar_nu``: the ∇⁴ coefficient of T, q, ln pₛ: "cells" = 1/(τ λ_A²) with λ_A of A's cell Laplacian (the
        vertex core's damping of the scalars), "wind" = the wind's ν. ``wind_nu``: "own" = 1/(τ λ²) with λ of the
        vector Laplacian (B's edge scale), "vertex" = the vertex core's ν (A's vertex scale, 14× larger).
        ``scalar_order`` / ``pv_order`` = 4: the edge values of T, q (from A's cells) and of q = η/pₛ (from B's
        vertices) at fourth order, x_e = mean − (d²/6) mean(Δx): the flux difference is then the fourth-order centred derivative on a uniform line
        (Skamarock & Gassmann 2011 without the upwind term). ``output_sharpen`` = β: the vorticity handed to the output
        maps, ζ_A = Z − β d̄² Δ_A Z with Z = the kite average of B's vorticity onto A's vertices (Z alone keeps 0.91/0.81/
        0.68 of a harmonic's amplitude at n = 12/18/24; β = 0.12 gives 1.00/0.98/0.91, the vertex core's output keeps
        0.99/0.93 at n13–24/25–30, design.md §38). ``cfl_max``: a step whose largest edge wind has u·Δt/dc_min above
        it is split into k = ⌈u·Δt/(cfl_max·dc_min)⌉ equal steps (design.md §41.4: the explicit part of SIL3 with the
        fourth-order edge values loses stability near 1.7 = 1.37 × u·Δt/dc, a 90-minute step at ~120 m/s); None: never.
        ``cfl_total``: the same by all that the explicit part carries at one place, across the cells and through the
        layers (``advective_number``, design.md §65.57), above it; None: never.
        ``fourth_rotation`` = Ω₄/Ω: the rotation in the plane of the polar axis and the fourth direction of the
        600-cell (design.md §45), an exchange of the wind with a velocity along the fourth direction held at A's cells
        (``fourth_step``); ``fourth_gamma`` (1/s): the rate at which that velocity is lost (0: a pure exchange).
        ``reference_state`` = "standard": the pressure-gradient force and the ∇⁴ of T and ln pₛ act on the departures
        from the US standard atmosphere T_r(p) (``ncore.dynamics.reference``, design.md §46): a resting atmosphere
        with T = T_r(p) stays at rest over any terrain. None: the full fields (the balanced T and the sea-level
        reduction with the lowest layer's temperature).
        ``continuous_columns`` = "median" | "linear": every column is one continuous T̃(ln p) (``ncore.dynamics.columns``,
        design.md §47) and the edge terms that sit on the tilted σ leaves take the difference of the two columns at the
        same pressure (the middle of the edge's path): the pressure-gradient force −[Φ̃₂ − Φ̃₁](p*)/dc, the first
        Laplacian of T's ∇⁴ from [T̃₂ − T̃₁](p*), and the first Laplacian of ln pₛ's ∇⁴ from the two columns' ln p at
        the same height (the middle of the two surfaces). "median": T̃ follows a change of lapse rate between two
        levels (the tropopause); "linear": straight between the levels. None: the σ-leaf forms.
        ``hybrid`` = {"eta_top": η_t, "exponent": r}: hybrid σ–p layers (Simmons & Burridge 1981; design.md §48), the
        layer boundaries p_{k+½} = a_{k+½} + b_{k+½} pₛ with η the σ boundaries, b = ((η − η_t)/(1 − η_t))^r above η_t
        and 0 below it, a = (η − b) p₀: pure pressure surfaces above η_t, σ at the ground, and p = η p₀ where
        pₛ = p₀ = 1000 hPa. The same discretisation as the σ layers with p in place of σ pₛ (it is the σ core for
        η_t = 0, r = 1): Φ by the trapezoid in ln p between full levels, ω/p from the same coefficients (energy), the
        mass flux Δp u, the semi-implicit operator linearised about the same resting state at p₀. None: σ layers.
        ``columns_pgf_form`` = "lin" (hybrid + continuous columns): the pressure-gradient force of the ground-following
        layers as Lin's (1997) contour integral around the layer between the two columns (``lin_pgf``) instead of the
        point difference at p*; ``columns_diffusion`` = False: the continuous columns for the pressure-gradient force
        only (the T ∇⁴ then takes CAM's correction to pressure surfaces).
        ``hodge_poly`` = {"flux": [c₁…c_K], "pv": [b₁…b_J]} (design.md §56): a learned non-diagonal Hodge star on the
        rotational part, P = p(L̂), L̂ = SKEW∘CURL/λ_r (≥ 0, self-adjoint in the rhombus areas, zero on gradients, λ_r its
        largest eigenvalue), p(x) = 1 + Σ c_k x^k, around the Coriolis term: Q⊥ → P∘Q⊥∘P. Σ dc dv F·P Q⊥(P F) =
        Σ dc dv (P F)·Q⊥(P F) = 0, so it still does no work; P maps gradients to themselves and SKEW ψ to SKEW p(L_B)ψ,
        so the discrete geostrophic modes stay steady; mass is untouched. "pv": ζ ← p_B(L_B/λ_r) ζ at B's vertices (the
        relative vorticity only, so f = 2Ωz stays exact) before q and its edge values (L_B = CURL∘SKEW). "keep_l1":
        P is 1 on B's discrete rigid rotations (the l = 1 sector, ⋆ of dx, dy, dz), not only ≈ 1. Fitted on level 4
        so that Rossby waves at rest and in a 40 m/s solid-body flow have the sphere's frequencies to n ≈ 20–24 (TRiSK
        alone: 0.91 at n = 12, 0.77 at n = 20); p ≤ 1.25–1.35 keeps the 45-minute step stable (p ≤ 2 blows up on day
        1: the grid-scale Coriolis and vorticity advection grow by p²). None: off.
        ``ke_corners`` = α: the kinetic energy whose gradient drives the wind is (1 − α) of the cell's own edges and α
        of its corners' (each from its three edges, by the kites), as Skamarock et al. (2012, eq. 13) do on this grid
        against the instability of Hollingsworth et al. (1983): the vector-invariant form's vorticity flux and energy
        gradient cancel a uniform wind's self-advection only in part, and what is left feeds grid-scale waves in strong
        winds (design.md §65.66). The explicit terms then no longer keep the total energy exactly: 0.003 W/m² on ERA5's
        winds with α = −0.37. 0: the cell's own edges."""
        super().__init__(ops, orography, **kw)
        if self.vertical_scheme != "sb81":
            raise ValueError("the dual core needs vertical_scheme='sb81'")
        self.flux_continuity = True
        self.apvm_tau = float(apvm_tau)
        self.zeta_hyper_scale = float(zeta_scale)
        d = DualMesh(ops.mesh)
        self.dual = d
        dt = ops.mass.dtype
        for name in ("DIV", "GRAD", "CURL", "SKEW", "W", "KE"):
            setattr(self, name, Stencil(getattr(d, name), dt))
        self.C2V = Stencil(d.CELL_TO_VERTEX, dt)
        self.V2C = Stencil(d.VERTEX_TO_CELL, dt)
        self.C2E = Stencil(d.CELL_TO_EDGE, dt)
        self.V2E = Stencil(d.VERTEX_TO_EDGE, dt)
        self.ke_corners, self.KE_drive = float(ke_corners), self.KE
        if self.ke_corners:
            e, v = np.tile(np.arange(d.n_edges), 2), np.concatenate([d.v1, d.v2])
            corner = sp.csr_matrix((np.tile(d.dc * d.dv / 4, 2) / d.area_tri[v], (v, e)), shape=(d.n_vertices, d.n_edges))
            self.KE_drive = Stencil((1 - self.ke_corners) * d.KE + self.ke_corners * d.VERTEX_TO_CELL @ corner, dt)
        reg = lambda n, a: self.register_buffer(n, torch.as_tensor(np.asarray(a), dtype=dt), persistent=False)  # noqa: E731
        reg("area_cell", d.area_cell)
        reg("area_edge", d.area_edge)
        reg("area_tri", d.area_tri)
        reg("f_v", 2 * OMEGA * d.cB[:, 2])
        a = d.radius
        # Perot's reconstruction of the cell wind, u_i = (1/A_i) Σ_e n_ei dv_e u_e (x_e − x_i), tangent at x_i
        i1, i2 = d.i1, d.i2
        e = np.arange(d.n_edges)
        rows, cols = np.concatenate([i1, i2]), np.concatenate([e, e])
        sgn = np.concatenate([np.ones_like(e), -np.ones_like(e)]).astype(float)
        dvv = np.concatenate([d.dv, d.dv])
        xe = np.concatenate([d.mid, d.mid]) * a
        xi = d.x[rows] * a
        rec = []
        for c in range(3):
            rec.append(Stencil(sp.csr_matrix((sgn * dvv * (xe[:, c] - xi[:, c]) / d.area_cell[rows], (rows, cols)),
                                             shape=(d.n_cells, d.n_edges)), dt))
        self.PEROT = nn.ModuleList(rec)
        reg("unit_cell", d.x)
        reg("n_edge", d.n_e)  # unit direction i1 → i2 at the crossing point
        self.register_buffer("edge_i1", torch.as_tensor(i1, dtype=torch.long), persistent=False)
        self.register_buffer("edge_i2", torch.as_tensor(i2, dtype=torch.long), persistent=False)
        # A's cell Laplacian Δ_A = DIV∘GRAD: −A Δ_A is symmetric; its eigenmodes carry the Helmholtz solve and NNMI. Without
        # dense matrices (``ManifoldOperators(mesh, dense=False)``, the way to mesh level 6) both go by Chebyshev iteration
        LA = (d.DIV @ d.GRAD).tocsr()
        sq = np.sqrt(d.area_cell)
        self.helmholtz = None
        if ops.K_dense is None:
            KA = -(sp.diags(sq) @ LA @ sp.diags(1 / sq))
            self.lambda_cells = float(spl.eigsh(0.5 * (KA + KA.T), k=1, which="LA", tol=1e-6)[0][0])
            self.LAP = Stencil(LA, dt)
            self.helmholtz = Chebyshev(self.LAP, self.vm_c2.tolist(), self.lambda_cells)
        else:
            K = -(sp.diags(d.area_cell) @ LA).toarray()
            K = 0.5 * (K + K.T)
            mu, U = np.linalg.eigh(K / sq[:, None] / sq[None, :])
            mu = np.maximum(mu, 0.0)
            mu[0] = 0.0
            reg("hm_fwd", sq[:, None] * U)
            reg("hm_inv", (U / sq[:, None]).T)
            reg("hm_mu", mu)
            self.lambda_cells = float(mu[-1])
        # B's rotational operator CURL∘SKEW = ½ CURL CURLᵀ (≥ 0, symmetric in triangle areas; L_r = −SKEW∘CURL
        # maps SKEW ψ to −SKEW(CURL SKEW ψ)): μ₁ = its l = 1 eigenvalue, so (L_r + μ₁) SKEW ψ₁ = 0 for B's rotations
        KB = (sp.diags(d.area_tri) @ (d.CURL @ d.SKEW)).tocsr()
        KB = 0.5 * (KB + KB.T)
        sB = np.sqrt(d.area_tri)
        KBs = sp.diags(1 / sB) @ KB @ sp.diags(1 / sB)
        lo = np.sort(spl.eigsh(KBs.tocsc(), k=4, sigma=-1e-3 / a**2, which="LM", return_eigenvectors=False))
        self.mu1 = float(lo[1:4].mean())
        self.mu1_spread = float((lo[3] - lo[1]) / lo[1:4].mean())
        # the vector Laplacian's largest eigenvalue (rhombus-area inner product): the wind's ν
        LAP = (d.GRAD @ d.DIV - d.SKEW @ d.CURL).tocsr()
        s = np.sqrt(d.area_edge)
        Ls = sp.diags(s) @ LAP @ sp.diags(1 / s)
        self.lambda_wind = float(spl.eigsh(-0.5 * (Ls + Ls.T), k=1, which="LA", tol=1e-6)[0][0])
        tau = kw.get("hyperdiffusion_tau_s", 3 * 3600.0)
        if scalar_nu not in ("cells", "wind") or wind_nu not in ("own", "vertex"):
            raise ValueError((scalar_nu, wind_nu))
        lam_w = self.lambda_wind if wind_nu == "own" else ops.lambda_max
        self.nu = 1.0 / (tau * lam_w**2)
        lam_s = self.lambda_cells if scalar_nu == "cells" else self.lambda_wind
        self.nu_scalar_ratio = (lam_w / lam_s) ** 2  # ν_scalar / ν (ν = 0 turns both off)
        # the share of the scalars' ∇⁴ on T and q that stays fixed; the rest is handed to the learned flux through the air
        # parcels' surfaces (design.md §61.6, set by the exchange's ParcelFlux; ln pₛ keeps its ∇⁴)
        self.scalar_tq_scale = 1.0
        self.scalar_order, self.pv_order = int(scalar_order), int(pv_order)
        self.hodge_flux, self.hodge_pv = [], []
        if hodge_poly:
            self.hodge_flux = [float(c) for c in hodge_poly.get("flux", [])]
            self.hodge_pv = [float(c) for c in hodge_poly.get("pv", [])]
            KR = (sp.diags(np.sqrt(d.area_edge)) @ (d.SKEW @ d.CURL) @ sp.diags(1 / np.sqrt(d.area_edge))).tocsr()
            self.hodge_lambda = float(spl.eigsh(0.5 * (KR + KR.T), k=1, which="LA", tol=1e-6)[0][0])
            self.hodge_keep_l1 = bool(hodge_poly.get("keep_l1", False))
            if self.hodge_keep_l1:
                # the l = 1 sector (the discrete rigid rotations, ⋆ of dx, dy, dz): B's three lowest non-zero
                # eigenvectors e_k of CURL∘SKEW, r_k = SKEW e_k orthonormal in the rhombus areas; P is reset to 1 on them
                Kb = sp.diags(d.area_tri) @ (d.CURL @ d.SKEW)
                Kb = 0.5 * (Kb + Kb.T)
                sb = np.sqrt(d.area_tri)
                w_, v_ = spl.eigsh((sp.diags(1 / sb) @ Kb @ sp.diags(1 / sb)).tocsc(), k=4,
                                   sigma=-1e-3 / d.radius**2, which="LM")
                e = (v_[:, np.argsort(w_)[1:4]] / sb[:, None]).T  # [3, Vb]
                r = np.stack([d.SKEW @ ek for ek in e])  # [3, E]
                g = (r * d.area_edge) @ r.T
                r = np.linalg.solve(np.linalg.cholesky(g), r)  # orthonormal: Σ_e area r_k r_l = δ_kl
                reg("hodge_r1", r)
                x1 = self.mu1 / self.hodge_lambda
                self.hodge_p1 = 1.0 + sum(c * x1 ** (k + 1) for k, c in enumerate(self.hodge_flux))
        reg("dc2_6", d.dc**2 / 6)
        self.output_sharpen = float(output_sharpen)
        self.dbar2 = float((d.dc**2).mean())
        reg("dv2_6", d.dv**2 / 6)
        self.partner_gamma = None if partner_tau_s is None else 1.0 / float(partner_tau_s)
        self.partner_heat = bool(partner_heat)
        self.partner = None  # [2, B, L, E]: c_A, c_B (the state of the partners, carried across steps)
        self.cfl_max = None if cfl_max is None else float(cfl_max)
        self.cfl_total = None if cfl_total is None else float(cfl_total)
        self.dc_min = float(d.dc.min())
        self.cfl_splits = 0  # extra steps taken by the CFL split (diagnostic)
        self.cfl_split_max = None  # a step that would need more sub-steps than this raises BlowUp (None: no limit)
        # the second plane of a rotation of R⁴ (design.md §45): its 2-form 2Ω₄ dw∧dz on the faces spanned by a rhombus'
        # A diagonal and the link of the same vertex one shell further is h_i2 − h_i1, h = 2Ω₄ a sin φ
        self.fourth_omega = float(fourth_rotation) * OMEGA if fourth_rotation else None
        self.fourth_gamma = float(fourth_gamma)
        self.fourth = None  # [B, L, V]: the velocity along the fourth direction (carried across steps)
        if self.fourth_omega is not None:
            reg("fourth_g", d.GRAD @ (2 * self.fourth_omega * a * d.x[:, 2]))
        self.set_reference_state(reference_state)
        if continuous_columns not in (None, "median", "linear"):
            raise ValueError(continuous_columns)
        if continuous_columns is not None and reference_state is not None:
            raise ValueError("continuous_columns and reference_state are two forms of the same terms: pick one")
        self.continuous_columns = continuous_columns
        self.columns_pgf = continuous_columns is not None  # which terms use them
        self.columns_diffusion = continuous_columns is not None and bool(columns_diffusion)
        # "point": −[Φ̃₂ − Φ̃₁](p*)/dc at the middle of the edge's path (§47); "lin": Lin's (1997) contour integral
        # of Φ dln p around the layer's quadrilateral between the two columns (hybrid layers only; design.md §48)
        if columns_pgf_form not in ("point", "lin") or (columns_pgf_form == "lin" and hybrid is None):
            raise ValueError(f"columns_pgf_form {columns_pgf_form!r} (\"lin\" needs the hybrid layers)")
        self.columns_pgf_form = columns_pgf_form
        reg("dc_edge", d.dc)
        self.hybrid = None
        if hybrid is not None:
            if partner_tau_s is not None or fourth_rotation or reference_state is not None:
                raise NotImplementedError("the hybrid layers run without the partners, the fourth rotation and the "
                                          "reference state")
            self._setup_hybrid(dict(hybrid), kw.get("boundaries"), kw.get("t_ref"))

    # ------------------------------------------------------------- hybrid σ–p layers (design.md §48)
    def _setup_hybrid(self, opt: dict, boundaries, t_ref) -> None:
        eta_t = float(opt.pop("eta_top", 0.2))
        r = float(opt.pop("exponent", 1.2))
        ps_min = float(opt.pop("ps_min", 4.0e4))
        if opt:
            raise ValueError(f"unknown hybrid options {sorted(opt)}")
        p0 = 1.0e5
        eta = np.concatenate([[0.0], np.cumsum(self.dsigma.double().cpu().numpy())])
        eta[-1] = 1.0
        b = np.where(eta > eta_t, ((eta - eta_t) / (1 - eta_t)).clip(0, None) ** r, 0.0)
        b[-1] = 1.0
        a = (eta - b) * p0
        dp_min = np.diff(a) + np.diff(b) * ps_min
        if np.any(dp_min <= 0):
            raise ValueError(f"hybrid layers fold at pₛ = {ps_min / 100:.0f} hPa (Δp = {dp_min.min():.1f} Pa): lower "
                             f"the exponent or raise eta_top")
        self.hybrid = {"eta_top": eta_t, "exponent": r, "ps_min": ps_min}
        dt = self.dsigma.dtype
        reg = lambda n, x: self.register_buffer(n, torch.as_tensor(np.asarray(x), dtype=dt), persistent=False)  # noqa: E731
        reg("hybrid_a", a)
        reg("hybrid_b", b)
        reg("hybrid_db", np.diff(b))
        # ---- the semi-implicit operator about rest at pₛ = p₀ with T_ref(p) (as the σ core, p in place of σ pₛ)
        L = len(eta) - 1
        t_ref = self.t_ref.double().cpu().numpy() if t_ref is None else np.asarray(t_ref, dtype=np.float64)

        def column(lnps):
            P = a + b * np.exp(lnps)
            p = 0.5 * (P[1:] + P[:-1])
            lnp = np.log(p)
            alpha = np.append(0.5 * np.diff(lnp), lnps - lnp[-1])
            H = np.zeros((L, L))
            for k in range(L):
                H[k, k] = alpha[k]
                for j in range(k + 1, L):
                    H[k, j] = alpha[j] + alpha[j - 1]
            return np.diff(P), p, lnp, alpha, H

        lnp0 = np.log(p0)
        dp, p, lnp, alpha, H = column(lnp0)
        eps = 1e-4
        g = lambda x: column(x)[4] @ t_ref + t_ref * column(x)[2]  # noqa: E731  Φ/R + T_ref ln p at T = T_ref
        c = R_DRY * (g(lnp0 + eps) - g(lnp0 - eps)) / (2 * eps)  # ∂(Φ + R T_ref ln p)/∂ln pₛ
        Cs = np.tril(np.ones((L, L))) * dp[None, :]  # f_k = Σ_{j≤k} Δp_j δ_j
        aC = alpha[:, None] * Cs
        Om = (aC + np.vstack([np.zeros((1, L)), aC[:-1]])) / dp[:, None]
        Mh = -Cs[: L - 1] + np.outer(b[1:L], dp)  # mass flux through the L−1 internal boundaries
        w = Mh / np.diff(p)[:, None]

        def vadv_np(wv, x):
            pr = np.concatenate([[0.0], wv * np.diff(x), [0.0]])
            return -0.5 * (pr[1:] + pr[:-1])

        A = np.stack([-KAPPA * t_ref * (Om @ e) + vadv_np(w @ e, t_ref) for e in np.eye(L)], 1)
        b_lin = -dp / p0
        Gv = R_DRY * H @ A + np.outer(c, b_lin)
        lam, E = np.linalg.eig(Gv)
        assert np.allclose(lam.imag, 0, atol=1e-6 * np.abs(lam).max()), lam
        assert np.all(lam.real < 1e-5 * np.abs(lam).max()), lam
        lam, E = np.minimum(lam.real, 0.0), E.real
        reg("Hm", H)
        reg("A_lin", A)
        reg("b_lin", b_lin)
        reg("c_lin", c)
        reg("vm_E", E)
        reg("vm_Einv", np.linalg.inv(E))
        reg("vm_c2", -lam)

    def linear_geopotential(self, temp: torch.Tensor, lnps: torch.Tensor) -> torch.Tensor:
        if self.hybrid is None:
            return super().linear_geopotential(temp, lnps)
        return R_DRY * self._vmat(self.Hm, temp) + self.c_lin[:, None] * lnps.unsqueeze(-2)

    def hybrid_column(self, lnps: torch.Tensor):
        """(Δp, ln p, α) of every layer [..., L, V]: α_k = ½ ln(p_{k+1}/p_k), α_{L−1} = ln(pₛ/p_{L−1})."""
        P = self.interface_pressure(torch.exp(lnps))
        dp = P[..., 1:, :] - P[..., :-1, :]
        lnp = torch.log(0.5 * (P[..., 1:, :] + P[..., :-1, :]))
        alpha = torch.cat([0.5 * (lnp[..., 1:, :] - lnp[..., :-1, :]), lnps.unsqueeze(-2) - lnp[..., -1:, :]], -2)
        return dp, lnp, alpha

    @staticmethod
    def _hydrostatic(alpha: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        """Σ_j H_kj T_j: α_k T_k + Σ_{j>k} (α_j + α_{j−1}) T_j (the trapezoid in ln p between full levels)."""
        w = (alpha + torch.cat([torch.zeros_like(alpha[..., :1, :]), alpha[..., :-1, :]], -2)) * tv
        rc = torch.flip(torch.cumsum(torch.flip(w, [-2]), -2), [-2])  # Σ_{j≥k}
        return alpha * tv + torch.cat([rc[..., 1:, :], torch.zeros_like(rc[..., :1, :])], -2)

    def geopotential(self, temp: torch.Tensor, q: torch.Tensor | None = None,
                     lnps: torch.Tensor | None = None) -> torch.Tensor:
        """Φ at the full levels; the hybrid layers need ln pₛ (their α depend on it)."""
        if self.hybrid is None:
            return super().geopotential(temp, q)
        if lnps is None:
            raise ValueError("the hybrid layers' geopotential needs ln pₛ")
        tv = temp if q is None else self.virtual_temperature(temp, q)
        return self.orography + R_DRY * self._hydrostatic(self.hybrid_column(lnps)[2], tv)

    def balanced_temperature(self, s: SigmaDualState) -> torch.Tensor:
        """T carried from the model surface to the pressure surface of the layer's mean ln p (first order):
        T − (∂T/∂ln p)(ln p − mean); the σ core's form for σ layers."""
        if self.hybrid is None:
            return super().balanced_temperature(s)
        dT, lnp = self._dT_dlnp(s)
        return s.temp - dT * (lnp - lnp.mean(-1, keepdim=True))

    def _dT_dlnp(self, s: SigmaDualState):
        """(p ∂T/∂p detached, ln p) on the hybrid levels."""
        p = self.layer_pressure(torch.exp(s.lnps))
        lnp = torch.log(p)
        T = s.temp
        # p ∂T/∂p, second order on the column's non-uniform levels (the σ core's σ Ds T)
        hm, hp = p[..., 1:-1, :] - p[..., :-2, :], p[..., 2:, :] - p[..., 1:-1, :]
        mid = (-hp / (hm * (hm + hp)) * T[..., :-2, :] + (hp - hm) / (hm * hp) * T[..., 1:-1, :]
               + hm / (hp * (hm + hp)) * T[..., 2:, :])
        top = (T[..., 1:2, :] - T[..., :1, :]) / (p[..., 1:2, :] - p[..., :1, :])
        bot = (T[..., -1:, :] - T[..., -2:-1, :]) / (p[..., -1:, :] - p[..., -2:-1, :])
        return (p * torch.cat([top, mid, bot], -2)).detach(), lnp

    _GAUSS3 = ((-0.7745966692414834, 5 / 9), (0.0, 8 / 9), (0.7745966692414834, 5 / 9))

    def lin_pgf(self, c1: ContinuousColumns, c2: ContinuousColumns, lnps: torch.Tensor) -> torch.Tensor:
        """Lin (1997): the pressure-gradient force of layer k on the edge as the contour integral −∮Φ dπ / ∮x dπ
        (π = ln p) around the quadrilateral of the layer's two interfaces in the two columns: along each column the
        exact ∫Φ̃ dπ of that column's own layer (3-point Gauss; no value under either column's ground is used), along
        the two interfaces (the hybrid leaves between the columns) Φ = the lower-ground column's Φ̃(π) plus the corners'
        mismatch interpolated linearly in π (Lin's linear distribution corrected by the profile: exact for a resting
        atmosphere whose T is one function of p that the columns carry, and nothing under a ground is read).
        Layers whose upper interface is p = 0 come out as nan (use the point form there)."""
        i1, i2 = self.edge_i1, self.edge_i2
        P = self.interface_pressure(torch.exp(lnps))  # [B, L+1, V]
        xi_i = torch.log(P.clamp_min(1e-6)) - lnps.unsqueeze(-2)  # ξ of the interfaces, 0 at the ground
        xa1, xb1 = xi_i[..., :-1, i1], xi_i[..., 1:, i1]  # upper / lower interface of each layer, column 1
        xa2, xb2 = xi_i[..., :-1, i2], xi_i[..., 1:, i2]
        g1 = c1.geopotential(torch.cat([xa1, xb1], -2))
        g2 = c2.geopotential(torch.cat([xa2, xb2], -2))
        L = xa1.shape[-2]
        pu1, pl1, pu2, pl2 = g1[..., :L, :], g1[..., L:, :], g2[..., :L, :], g2[..., L:, :]

        def side(c, xa, xb):  # ∫_{xa}^{xb} Φ̃ dξ, 3-point Gauss
            h, m = 0.5 * (xb - xa), 0.5 * (xb + xa)
            nodes = torch.cat([m + t * h for t, _ in self._GAUSS3], -2)
            g = c.geopotential(nodes)
            return h * sum(w * g[..., j * L:(j + 1) * L, :] for j, (_, w) in enumerate(self._GAUSS3))

        l1, l2 = lnps[..., i1].unsqueeze(-2), lnps[..., i2].unsqueeze(-2)
        pa1, pb1, pa2, pb2 = xa1 + l1, xb1 + l1, xa2 + l2, xb2 + l2  # π = ln p of the four corners
        low2 = l2 >= l1  # column 2 has the lower ground: its atmosphere covers every π of both interfaces

        def phi_low(pi):  # Φ̃ of the lower-ground column at π (never under its ground)
            return torch.where(low2, c2.geopotential(pi - l2), c1.geopotential(pi - l1))

        def slant(pa, fa, pb, fb):  # ∫ Φ dπ from corner a to b along an interface between the columns:
            # Φ = Φ̃_low(π) + the corners' mismatch interpolated linearly in π (exact where Φ is one function of π)
            h, m = 0.5 * (pb - pa), 0.5 * (pb + pa)
            g = phi_low(torch.cat([m + t * h for t, _ in self._GAUSS3] + [pa, pb], -2))
            prof = h * sum(w * g[..., j * L:(j + 1) * L, :] for j, (_, w) in enumerate(self._GAUSS3))
            return prof + 0.5 * ((fa - g[..., 3 * L:4 * L, :]) + (fb - g[..., 4 * L:, :])) * (pb - pa)

        loop = slant(pa1, pu1, pa2, pu2) + side(c2, xa2, xb2) + slant(pb2, pl2, pb1, pl1) - side(c1, xa1, xb1)
        area = self.dc_edge * 0.5 * ((pb2 - pa2) + (pb1 - pa1))
        return -loop / area

    def _tendency_hybrid(self, s: SigmaDualState) -> SigmaDualState:
        """``tendency`` on the hybrid layers: the σ forms with Δp_k = Δa_k + Δb_k pₛ in place of Δσ_k pₛ."""
        u, T, q = s.u, s.temp, s.q
        ps = torch.exp(s.lnps)
        dp, lnp, alpha = self.hybrid_column(s.lnps)
        dp_e = self.C2E(dp)
        F = dp_e * u
        D = self.DIV(F)
        Dsum = D.sum(-2)
        dlnps = -Dsum / ps
        f = torch.cumsum(D, -2)  # Σ_{j≤k} D_j
        M = -f[..., :-1, :] + self.hybrid_b[1:-1, None] * Dsum.unsqueeze(-2)  # mass flux down through k+½
        w = M / (torch.exp(lnp[..., 1:, :]) - torch.exp(lnp[..., :-1, :]))
        glnp = self.GRAD(lnp)
        u_grad = 2 * self.KE(F * glnp) / dp
        af = alpha * f
        omega_p = u_grad - (af + torch.cat([torch.zeros_like(af[..., :1, :]), af[..., :-1, :]], -2)) / dp
        tv = self.virtual_temperature(T, q)
        cor = self.coriolis(u, F, ps, dp_v=self.C2V(dp))
        K = self.KE_drive(u * u)
        if self.continuous_columns is not None and self.columns_pgf:
            c1, c2, x1, x2 = self.edge_columns(tv, s.lnps)
            pgf = -(c2.geopotential(x2) - c1.geopotential(x1)) / self.dc_edge
            if self.columns_pgf_form == "lin":
                lay = self.hybrid_db > 0  # the layers that follow the ground
                pgf = torch.where(lay[:, None], self.lin_pgf(c1, c2, s.lnps), pgf)
            du = cor - self.GRAD(K) + pgf
        else:
            phi = self.orography + R_DRY * self._hydrostatic(alpha, tv)
            du = cor - self.GRAD(K + phi) - R_DRY * self.C2E(tv) * glnp
        dT = (T * D - self.DIV(F * self.scalar_edge(T))) / dp + self.adiabatic_heating(s, T, omega_p, torch.exp(lnp))
        dq = (q * D - self.DIV(F * self.scalar_edge(q))) / dp
        if self.include_vertical_advection:
            vadv = lambda wv, x: -self._to_centres(wv * (x[..., 1:, :] - x[..., :-1, :]))  # noqa: E731
            du = du + vadv(self.C2E(w), u)
            dT = dT + vadv(w, T)
            dq = dq + vadv(w, q)
        if self.nu > 0:
            f_u, f_T = self.hyper_forcing(s)
            nu_s = self.nu * self.nu_scalar_ratio
            mw = self._mass_weight(s)
            lnps_bal = tv if (self.continuous_columns is not None and self.columns_diffusion) else self.diffused_lnps(s, tv)
            hyp = lambda x: self.lap_cells(self.lap_cells(x - self.cell_mean(x)[..., None]))  # noqa: E731
            du = du + f_u
            dT = dT + self._layer_conserving(self.scalar_tq_scale * f_T, dp)
            dq = dq - self._layer_conserving(self.scalar_tq_scale * nu_s * mw * hyp(q), dp)
            dlnps = dlnps - nu_s * self._conservative_lnps_diffusion(s, lnps_bal)
        return SigmaDualState(du, dT, dq, dlnps)

    def _layer_conserving(self, f: torch.Tensor, dp: torch.Tensor) -> torch.Tensor:
        """f − Σ_i A_i Δp_i f_i / Σ_i A_i Δp_i in every layer: a tendency that leaves ∫Δp x of the layer unchanged."""
        w = self.area_cell * dp
        return f - ((w * f).sum(-1, keepdim=True) / w.sum(-1, keepdim=True))

    # ------------------------------------------------------------- continuous columns (design.md §47)
    def edge_columns(self, temp: torch.Tensor, lnps: torch.Tensor, geopotential: bool = True):
        """The two columns of every edge as continuous functions and ξ = ln(p*/pₛ) of the path's middle pressure
        p* = σ_k √(pₛ₁pₛ₂) in each: (columns₁, columns₂, ξ₁ [B, L, E], ξ₂)."""
        i1, i2 = self.edge_i1, self.edge_i2
        oro = (lambda i: self.orography[i]) if geopotential else (lambda i: None)  # noqa: E731
        if self.hybrid is not None:  # p* = √(p_k,1 p_k,2): the middle of the path along the hybrid leaf
            xc = torch.log(self.layer_pressure(torch.exp(lnps))) - lnps.unsqueeze(-2)  # ξ_k = ln(p_k/pₛ)
            lnp_star = 0.5 * (xc[..., i1] + lnps[..., i1].unsqueeze(-2) + xc[..., i2] + lnps[..., i2].unsqueeze(-2))
            c1 = ContinuousColumns(None, temp[..., i1], oro(i1), self.continuous_columns, xi=xc[..., i1])
            c2 = ContinuousColumns(None, temp[..., i2], oro(i2), self.continuous_columns, xi=xc[..., i2])
            return c1, c2, lnp_star - lnps[..., i1].unsqueeze(-2), lnp_star - lnps[..., i2].unsqueeze(-2)
        half = 0.5 * (lnps[..., i2] - lnps[..., i1]).unsqueeze(-2)
        xi = torch.log(self.sigma)[:, None]
        c1 = ContinuousColumns(self.sigma, temp[..., i1], oro(i1), self.continuous_columns)
        c2 = ContinuousColumns(self.sigma, temp[..., i2], oro(i2), self.continuous_columns)
        return c1, c2, xi + half, xi - half

    def isobaric_laplacian(self, temp: torch.Tensor, lnps: torch.Tensor) -> torch.Tensor:
        """Δ_A of a column field along pressure surfaces: DIV of the two columns' difference at the path's middle
        pressure over dc (zero for any field that is a function of pressure alone)."""
        c1, c2, x1, x2 = self.edge_columns(temp, lnps, geopotential=False)
        return self.DIV((c2.temperature(x2) - c1.temperature(x1)) / self.dc_edge)

    def level_lnps_laplacian(self, tv: torch.Tensor, lnps: torch.Tensor) -> torch.Tensor:
        """Δ_A of ln p along height surfaces: DIV of the two columns' ln p at the height of the middle of their two
        surfaces over dc (zero for a resting atmosphere, whatever the terrain)."""
        i1, i2 = self.edge_i1, self.edge_i2
        xc = None
        if self.hybrid is not None:
            xc = torch.log(self.layer_pressure(torch.exp(lnps))) - lnps.unsqueeze(-2)
        c1 = ContinuousColumns(self.sigma, tv[..., i1], self.orography[i1], self.continuous_columns,
                               xi=None if xc is None else xc[..., i1])
        c2 = ContinuousColumns(self.sigma, tv[..., i2], self.orography[i2], self.continuous_columns,
                               xi=None if xc is None else xc[..., i2])
        mid = (0.5 * (self.orography[i1] + self.orography[i2])).expand(lnps[..., i1].shape).unsqueeze(-2)
        d = (lnps[..., i2] + c2.xi_of_geopotential(mid).squeeze(-2)) - (lnps[..., i1] + c1.xi_of_geopotential(mid).squeeze(-2))
        return self.DIV(d / self.dc_edge)

    # ------------------------------------------------------------- kinematics
    def lap_cells(self, x: torch.Tensor) -> torch.Tensor:
        return self.DIV(self.GRAD(x))

    def scalar_edge(self, x: torch.Tensor) -> torch.Tensor:
        """Cell values → edge values (mean of the two cells; fourth order with ``scalar_order`` = 4)."""
        xe = self.C2E(x)
        return xe if self.scalar_order != 4 else xe - self.dc2_6 * self.C2E(self.lap_cells(x))

    def pv_edge(self, q: torch.Tensor) -> torch.Tensor:
        """B-vertex values → edge values (mean of the two vertices; fourth order with ``pv_order`` = 4, Δ_B = −CURL∘SKEW)."""
        qe = self.V2E(q)
        return qe if self.pv_order != 4 else qe + self.dv2_6 * self.V2E(self.CURL(self.SKEW(q)))

    def cell_mean(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.area_cell).sum(-1) / self.area_cell.sum()

    def vorticity(self, s: SigmaDualState) -> torch.Tensor:
        """ζ at B's vertices [B, L, F] (circulation of A's edges over the triangle)."""
        return self.CURL(s.u)

    def divergence(self, s: SigmaDualState) -> torch.Tensor:
        return self.DIV(s.u)

    def cell_winds(self, u: torch.Tensor) -> torch.Tensor:
        """Perot's cell wind [..., V, 3] (Cartesian, tangent at the cell's vertex)."""
        v = torch.stack([p(u) for p in self.PEROT], -1)
        r = self.unit_cell
        return v - (v * r).sum(-1, keepdim=True) * r

    def edge_component(self, v: torch.Tensor) -> torch.Tensor:
        """Cell vectors [..., V, 3] → the component along the A edge at the crossing point, mean of the two cells."""
        ve = 0.5 * (v.index_select(-2, self.edge_i1) + v.index_select(-2, self.edge_i2))
        return (ve * self.n_edge).sum(-1)

    def vertex_kinematics(self, s: SigmaDualState):
        """(u_xyz, ζ, δ) at A's vertices for the output maps: Perot's wind, ζ from B by the kite weights (sharpened by
        ``output_sharpen``), δ = DIV u."""
        Z = self.V2C(self.CURL(s.u))
        if self.output_sharpen:
            Z = Z - self.output_sharpen * self.dbar2 * self.lap_cells(Z)
        return self.cell_winds(s.u), Z, self.DIV(s.u)

    def column_winds(self, s: SigmaDualState) -> torch.Tensor:
        return self.cell_winds(s.u)

    def column_state(self, s: SigmaDualState, du, temp, q, lnps) -> SigmaDualState:
        u = s.u if du is None else s.u + self.edge_component(du)
        return SigmaDualState(u, temp, q, lnps)

    # ------------------------------------------------------------- tendencies
    def _mass_weight(self, s):
        # p̄/pₛ on the hybrid layers too (the conservative weight there would be mean(Δp_k)/Δp_k, up to 3.4 in the
        # thin lowest layers over Tibet: the explicit ∇⁴ of T then blew up at the 90-minute step, design.md §48);
        # ``_layer_conserving`` restores the layer's ∫Δp x
        ps = torch.exp(s.lnps)
        pbar = self.cell_mean(ps)
        return (pbar[..., None] / ps).unsqueeze(-2)

    def _conservative_lnps_diffusion(self, s, lnps_bal):
        ps = torch.exp(s.lnps)
        pbar = self.cell_mean(ps)[..., None]
        if self.continuous_columns is not None and self.columns_diffusion:  # the first Laplacian along height surfaces
            return self.lap_cells(pbar * self.level_lnps_laplacian(lnps_bal, s.lnps)) / ps
        x = pbar * (lnps_bal - self.cell_mean(lnps_bal)[..., None])
        return self.lap_cells(self.lap_cells(x)) / ps

    def lnps_diffusion_mass(self, s):
        """pₛ × the ∇⁴ part of ∂ln pₛ/∂t (mass moved by the numerical diffusion; the tracer update leaves it out)."""
        if not self.nu > 0:
            return 0.0
        tv = self.virtual_temperature(s.temp, s.q)
        lnps_bal = tv if (self.continuous_columns is not None and self.columns_diffusion) else self.diffused_lnps(s, tv)
        return -self.nu * self.nu_scalar_ratio * torch.exp(s.lnps) * self._conservative_lnps_diffusion(s, lnps_bal)

    def tendency(self, s: SigmaDualState) -> SigmaDualState:
        if self.hybrid is not None:
            return self._tendency_hybrid(s)
        u, T, q = s.u, s.temp, s.q
        ps = torch.exp(s.lnps - self.ln_p0)  # [B, V], in units of 1000 hPa
        ps_c = ps.unsqueeze(-2)
        ps_e = self.C2E(ps).unsqueeze(-2)
        F = ps_e * u
        divF = self.DIV(F)
        G = divF / ps_c
        dlnps = -(G * self.dsigma[:, None]).sum(-2)
        sdot = self._vmat(self.Wm, G)  # internal boundaries
        # u·∇ln pₛ on A's cells from the same edge products as the pressure term on the rhombi (energy, see the module)
        u_grad = 2 * self.KE(ps_e * u * self.GRAD(s.lnps).unsqueeze(-2)) / ps_c
        omega_p = u_grad - self._vmat(self.Om, G)
        tv = self.virtual_temperature(T, q)
        cor = self.coriolis(u, F, ps)
        K = self.KE_drive(u * u)
        if self.continuous_columns is not None and self.columns_pgf:
            c1, c2, x1, x2 = self.edge_columns(tv, s.lnps)
            du = cor - self.GRAD(K) - (c2.geopotential(x2) - c1.geopotential(x1)) / self.dc_edge
        elif self.reference_state is None:
            phi = self.geopotential(T, q)
            du = cor - self.GRAD(K + phi) - R_DRY * self.C2E(tv) * self.GRAD(s.lnps).unsqueeze(-2)
        else:
            t_dev, h_s = self.reference_departures(s, tv)
            phi_dev = h_s.unsqueeze(-2) + R_DRY * self._vmat(self.Hm, t_dev)
            du = cor - self.GRAD(K + phi_dev) - R_DRY * self.C2E(t_dev) * self.GRAD(s.lnps).unsqueeze(-2)
        dT = (T * divF - self.DIV(F * self.scalar_edge(T))) / ps_c + self.adiabatic_heating(
            s, T, omega_p, 1e5 * ps_c * self.sigma[:, None])
        dq = (q * divF - self.DIV(F * self.scalar_edge(q))) / ps_c
        if self.include_vertical_advection:
            du = du + self.vertical_advection(self.C2E(sdot), u)
            dT = dT + self.vertical_advection(sdot, T)
            dq = dq + self.vertical_advection(sdot, q)
        if self.nu > 0:
            f_u, f_T = self.hyper_forcing(s)
            if self.partner_gamma is not None:
                f_u = torch.zeros_like(f_u)  # the wind's ∇⁴ is the partner exchange (``partner_step``)
            nu_s = self.nu * self.nu_scalar_ratio
            mw = self._mass_weight(s)
            lnps_bal = tv if (self.continuous_columns is not None and self.columns_diffusion) else self.diffused_lnps(s, tv)
            hyp = lambda x: self.lap_cells(self.lap_cells(x - self.cell_mean(x)[..., None]))  # noqa: E731
            du = du + f_u
            dT = dT + self.scalar_tq_scale * f_T
            dq = dq - self.scalar_tq_scale * nu_s * mw * hyp(q)
            dlnps = dlnps - nu_s * self._conservative_lnps_diffusion(s, lnps_bal)
        return SigmaDualState(du, dT, dq, dlnps)

    # adiabatic term of the temperature equation, replaceable for the equation-discovery experiment
    adiabatic_mode: str = "original"  # "original" | "masked" | "candidate"
    adiabatic_fn = None  # candidate G_e(X, c): callable(ctx) -> K/s on A's cells, ctx = dict of the current state

    def adiabatic_heating(self, s: SigmaDualState, T: torch.Tensor, omega_p: torch.Tensor, p: torch.Tensor):
        """κ T ω/p (``original``), 0 (``masked``) or ``adiabatic_fn`` of the current state (``candidate``).
        ``omega_p`` is already ω/p (s⁻¹): a candidate must not divide by p again. Only this term changes (KAPPA in the
        semi-implicit operator stays, so explicit + implicit = the chosen tendency)."""
        mode = self.adiabatic_mode
        if mode == "original":
            return KAPPA * T * omega_p
        if mode == "masked":
            return torch.zeros_like(T)
        if mode == "candidate":
            ctx = {"T": T, "q": s.q, "omega_p": omega_p, "p": p.expand_as(T), "lnps": s.lnps, "u": s.u, "core": self}
            return self.adiabatic_fn(ctx)
        raise ValueError(f"adiabatic_mode {mode!r}")

    def coriolis(self, u: torch.Tensor, F: torch.Tensor, ps: torch.Tensor, dp_v: torch.Tensor | None = None) -> torch.Tensor:
        """Q⊥(F) = ½[q_e W F + W(q_e F)] with q = (CURL u + f)/pₛ at B's vertices (anticipated with ``apvm_tau``):
        Σ_e dc dv F_e Q⊥(F)_e = 0 for any q_e (dc dv W is skew). ``dp_v``: the layer thickness at B's vertices
        (hybrid layers; q = η/Δp with F = Δp_e u)."""
        zeta = self.CURL(u)
        if self.hodge_pv:  # on the relative vorticity only: f = 2Ωz (the dz of the embedding) stays exact
            zeta = self._hodge(zeta, self.hodge_pv, lambda x: self.CURL(self.SKEW(x)))
        eta = zeta + self.f_v
        qv = eta / (self.C2V(ps).unsqueeze(-2) if dp_v is None else dp_v)
        qe = self.pv_edge(qv)
        if self.apvm_tau > 0:
            ut = self.W(u)  # the tangential wind (along t = k × n)
            qe = qe - 0.5 * self.apvm_tau * (u * self.GRAD(self.V2C(qv)) + ut * self.SKEW(qv))
        if self.hodge_flux:
            rot = lambda x: self.SKEW(self.CURL(x))  # noqa: E731
            Fp = self._hodge(F, self.hodge_flux, rot)
            return self._hodge(0.5 * (qe * self.W(Fp) + self.W(qe * Fp)), self.hodge_flux, rot)
        return 0.5 * (qe * self.W(F) + self.W(qe * F))

    def _hodge(self, x: torch.Tensor, coef: list, op) -> torch.Tensor:
        """p(op/λ_r) x with p(y) = 1 + Σ_k c_k y^k (Horner); on the rhombi with ``keep_l1`` the rigid rotations keep
        p = 1 (P + (1 − p(x₁)) Π₁, Π₁ the area-orthogonal projector on them: still self-adjoint and commuting)."""
        out = coef[-1] * x
        for c in reversed(coef[:-1]):
            out = c * x + op(out) / self.hodge_lambda
        out = x + op(out) / self.hodge_lambda
        if getattr(self, "hodge_keep_l1", False) and x.shape[-1] == self.hodge_r1.shape[-1] and coef is self.hodge_flux:
            a = torch.einsum("...e,ke->...k", x * self.area_edge, self.hodge_r1)
            out = out + (1.0 - self.hodge_p1) * torch.einsum("...k,ke->...e", a, self.hodge_r1)
        return out

    def hyper_forcing(self, s: SigmaDualState):
        """(f_u, f_T): the wind's −ν[c_ζ L_r(L_r + μ₁) + L_d(L_d + μ₁)]u and the scalars' −ν_s (p̄/pₛ) Δ_A² T_bal."""
        u = s.u
        ur = -self.SKEW(self.CURL(u))
        ud = self.GRAD(self.DIV(u))
        lr = -self.SKEW(self.CURL(ur)) + self.mu1 * ur
        ld = self.GRAD(self.DIV(ud)) + self.mu1 * ud
        f_u = -self.nu * (self.zeta_hyper_scale * lr + ld)
        if self.continuous_columns is not None and self.columns_diffusion:
            g = self.isobaric_roughness_gradient(s.temp, s.lnps)
        elif self.hybrid is not None:
            # CAM's partial correction to pressure surfaces (difcor): ∇⁴T − (∂T/∂ln p) ∇⁴ln p with the vertical
            # derivative OUTSIDE the ∇⁴. The σ core's ∇⁴[T − (∂T/∂ln p)(ln p − mean)] differentiates the frozen
            # ∂T/∂ln p four times along the leaf; over Tibet's thin hybrid layers that fed a 2Δz mode (design.md §48)
            dT, lnp = self._dT_dlnp(s)
            h4 = lambda x: self.lap_cells(self.lap_cells(x - self.cell_mean(x)[..., None]))  # noqa: E731
            g = h4(s.temp) - dT * h4(lnp)
        else:
            t_bal = self.diffused_temperature(s)
            g = self.lap_cells(self.lap_cells(t_bal - self.cell_mean(t_bal)[..., None]))
        f_T = -self.nu * self.nu_scalar_ratio * self._mass_weight(s) * g
        return f_u, f_T

    def isobaric_roughness_gradient(self, temp: torch.Tensor, lnps: torch.Tensor) -> torch.Tensor:
        """Δ_pᵀΔ_p T: the gradient (in A's area metric) of the isobaric roughness R(T) = ½ Σ_i A_i (Δ_p T)_i², Δ_p =
        ``isobaric_laplacian`` (ln pₛ held). The ∇⁴ of T is the gradient flow −ν R′(T): R never grows, whatever the
        terrain (Δ_p alone composed with the σ-leaf Laplacian is not symmetric and amplified the lowest layers over
        steep slopes, design.md §47). For a linear self-adjoint Δ_p (flat ground) it is Δ_p Δ_p T, the σ form."""
        with torch.enable_grad():
            t = temp.detach().requires_grad_(True)
            lap = self.isobaric_laplacian(t, lnps.detach())
            r = 0.5 * (self.area_cell * lap * lap).sum()
            (g,) = torch.autograd.grad(r, t)
        return g / self.area_cell

    # ------------------------------------------------------------- implicit gravity waves
    def implicit_terms(self, s: SigmaDualState) -> SigmaDualState:
        delta = self.DIV(s.u)
        du = -self.GRAD(self.linear_geopotential(s.temp, s.lnps))
        return SigmaDualState(du, self._vmat(self.A_lin, delta), torch.zeros_like(s.q),
                              (delta * self.b_lin[:, None]).sum(-2))

    def implicit_inverse(self, s: SigmaDualState, gamma: float) -> SigmaDualState:
        if gamma == 0:
            return s
        g = self.linear_geopotential(s.temp, s.lnps)
        rhs = self.DIV(s.u) - gamma * self.lap_cells(g)
        if self.helmholtz is not None:
            r = self.helmholtz(self._vmat(self.vm_Einv, rhs), gamma)
        else:
            r = self._vmat(self.vm_Einv, rhs) @ self.hm_fwd
            r = r / (1 + gamma**2 * self.vm_c2[:, None] * self.hm_mu[None, :]) @ self.hm_inv
        delta = self._vmat(self.vm_E, r)
        temp = s.temp + gamma * self._vmat(self.A_lin, delta)
        lnps = s.lnps + gamma * (delta * self.b_lin[:, None]).sum(-2)
        u = s.u - gamma * self.GRAD(self.linear_geopotential(temp, lnps))
        return SigmaDualState(u, temp, s.q, lnps)

    def advective_number(self, s: SigmaDualState, dt: float) -> torch.Tensor:
        """[B, L, V] ω·Δt of the fastest motion that the explicit part of a step has to follow: a |u| Δt/d across the
        cells, a the largest |Im λ| d/|u| of the scalars' advection by a rigid rotation on this mesh (1.15 for the edge
        values of second order, 1.77 for those of fourth, not the 1.37 of a uniform line), and the layers that the air
        crosses up or down. The explicit part of SIL3 has 1 + z + z²/2 + z³/6 and lets a motion grow above √3.
        The wind's own terms are faster than the scalars': 1.95–2.20 |u|/d with ``pv_order`` 4 (1.47–1.50 with 2), so
        a step is safe for them only up to about 1.5 of this number (design.md §65.66), not up to √3."""
        ps = torch.exp(s.lnps - self.ln_p0)
        if self.hybrid is None:
            w = self._vmat(self.Wm, self.DIV(self.C2E(ps).unsqueeze(-2) * s.u) / ps.unsqueeze(-2))
            w = w / (self.sigma[1:] - self.sigma[:-1])[:, None]
        else:
            dp, lnp, _ = self.hybrid_column(s.lnps)
            D = self.DIV(self.C2E(dp) * s.u)
            w = self.hybrid_b[1:-1, None] * D.sum(-2, keepdim=True) - torch.cumsum(D, -2)[..., :-1, :]
            p = torch.exp(lnp)
            w = w / (p[..., 1:, :] - p[..., :-1, :])
        w = torch.nn.functional.pad(w.abs(), (0, 0, 1, 1))
        speed = (2 * self.KE(s.u * s.u)).clamp_min(0).sqrt()
        across = (1.77 if self.scalar_order == 4 else 1.15) * speed / (self.area_cell * 2 / 3**0.5).sqrt()
        return dt * (across + torch.maximum(w[..., 1:, :], w[..., :-1, :]))

    def step_imex_mass(self, s: SigmaDualState, dt: float, forcing=None) -> SigmaDualState:
        """One step of ``imex_step``, split into k equal steps when the wind is too fast for it (``cfl_max``,
        ``cfl_total``)."""
        largest = lambda x: float(torch.nan_to_num(x, nan=0.0).abs().amax())  # noqa: E731
        k = 1
        if self.cfl_max is not None:
            k = max(k, int(np.ceil(largest(s.u) * dt / (self.cfl_max * self.dc_min))))
        if self.cfl_total is not None:
            k = max(k, int(np.ceil(largest(self.advective_number(s, dt)) / self.cfl_total)))
        if self.cfl_split_max is not None and k > self.cfl_split_max:
            raise BlowUp(f"largest wind {largest(s.u):.0f} m/s needs {k} sub-steps (limit {self.cfl_split_max})")
        if k == 1:
            return self.imex_step(s, dt, forcing)
        self.cfl_splits += k - 1
        for _ in range(k):
            s = self.imex_step(s, dt / k, forcing)
        return s

    def imex_step(self, s: SigmaDualState, dt: float, forcing=None) -> SigmaDualState:
        """SIL3 IMEX as ``SigmaPrimitiveEquations.step_imex_mass``; pₛ in mass form, the stiff part of the mass flux
        −Σ Δσ DIV(pₛⁿ,e u_j) with pₛ frozen at the start of the step (a divergence: ∫pₛ is kept)."""
        a_ex = [[1 / 3], [1 / 6, 1 / 2], [1 / 2, -1 / 2, 1]]
        a_im = [[1 / 6, 1 / 6], [1 / 3, 0, 1 / 3], [3 / 8, 0, 3 / 8, 1 / 4]]
        b_ex = [1 / 2, -1 / 2, 1, 0]
        b_im = [3 / 8, 0, 3 / 8, 1 / 4]

        def F(x):
            t = self.explicit_terms(x)
            return t if forcing is None else t + (forcing(x) if callable(forcing) else forcing)

        G = self.implicit_terms
        ps0 = torch.exp(s.lnps)
        ps0_e = self.C2E(ps0).unsqueeze(-2)
        hyb = self.hybrid is not None
        if hyb:
            dp0 = self.layer_dp(ps0)
            dp0_e = self.C2E(dp0)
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
        dQ = torch.zeros_like(s.q)
        for j in range(4):
            if b_ex[j]:
                out = out + f[j].scale(dt * b_ex[j])
            if b_im[j]:
                out = out + g[j].scale(dt * b_im[j])
            if hyb:
                L_j = -self.DIV(dp0_e * ys[j].u).sum(-2)
            else:
                L_j = -(self.DIV(ps0_e * ys[j].u) * self.dsigma[:, None]).sum(-2)
            if b_ex[j]:
                ps_j = torch.exp(ys[j].lnps)
                P_j = ps_j * (f[j].lnps + g[j].lnps)
                dps = dps + b_ex[j] * (P_j - L_j)
                Pq = P_j - self.lnps_diffusion_mass(ys[j])
                if hyb:  # Δp_k q_k: Δp_k f_q + q_k Δb_k ∂pₛ/∂t
                    dQ = dQ + b_ex[j] * (self.layer_dp(ps_j) * f[j].q
                                         + ys[j].q * self.hybrid_db[:, None] * Pq.unsqueeze(-2))
                else:
                    dQ = dQ + b_ex[j] * (ps_j.unsqueeze(-2) * f[j].q + ys[j].q * Pq.unsqueeze(-2))
            if b_im[j]:
                dps = dps + b_im[j] * L_j
        ps1 = (ps0 + dt * dps).clamp_min(1e3)
        if hyb:
            q1 = (dp0 * s.q + dt * dQ) / self.layer_dp(ps1)
        else:
            q1 = (ps0.unsqueeze(-2) * s.q + dt * dQ) / ps1.unsqueeze(-2)
        u1, T1 = out.u, out.temp
        if self.partner_gamma is not None and self.nu > 0:
            u1, dT = self.partner_step(u1, ps1, dt)
            if self.partner_heat:
                T1 = T1 + dT
        if self.fourth_omega is not None:
            u1 = self.fourth_step(u1, ps1, dt)
        return SigmaDualState(u1, T1, q1, torch.log(ps1))

    # ------------------------------------------------------------- partners A*, B* (design.md §39–40)
    def reset_partner(self):
        self.partner = None
        self.fourth = None

    # ------------------------------------------------------------- the rotation through the fourth direction (§45)
    def fourth_step(self, u: torch.Tensor, ps: torch.Tensor, dt: float) -> torch.Tensor:
        """One RK4 step of the Coriolis force of the rotation Ω₄ in the plane (polar axis, fourth direction) of R⁴,
        whose vorticity 2Ω₄ dw∧dz has no component inside a shell: it turns the wind's meridional part into the
        velocity s along the fourth direction and back at the rate N₄ = 2Ω₄ cos φ, and leaves a zonal wind alone:

            ∂u_e/∂t = −s̄_e g_e,    ∂s_i/∂t = (1/(A_i pₛ,i)) Σ_e∈i A_e pₛ,e u_e g_e − γ₄ s_i,    g = GRAD(2Ω₄ a sin φ)

        (s̄_e the mean of the edge's two cells; pₛ fixed at the step's end). The two terms are adjoint in the mass
        metric: Σ pₛ,e Δσ A_e u² + ½ Σ pₛ Δσ A_i s² changes only by −γ₄ Σ pₛ Δσ A_i s²."""
        V = self.area_cell.shape[0]
        s4 = self.fourth
        if s4 is None or s4.shape != (*u.shape[:-1], V):
            s4 = torch.zeros((*u.shape[:-1], V), dtype=u.dtype, device=u.device)
        w = self.area_edge * self.C2E(ps).unsqueeze(-2) * self.fourth_g
        den = (self.area_cell * ps).unsqueeze(-2)
        gam = self.fourth_gamma

        def f(u, s4):
            x = w * u
            ds = torch.zeros_like(s4).index_add(-1, self.edge_i1, x).index_add(-1, self.edge_i2, x) / den
            return -self.C2E(s4) * self.fourth_g, ds - gam * s4

        k1 = f(u, s4)
        k2 = f(u + 0.5 * dt * k1[0], s4 + 0.5 * dt * k1[1])
        k3 = f(u + 0.5 * dt * k2[0], s4 + 0.5 * dt * k2[1])
        k4 = f(u + dt * k3[0], s4 + dt * k3[1])
        self.fourth = s4 + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return u + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])

    def fourth_energy(self, s: SigmaDualState) -> torch.Tensor:
        """The kinetic energy held along the fourth direction (J), ½ Σ pₛ Δσ/g A_i s²."""
        if self.fourth is None:
            return torch.zeros(s.u.shape[0], dtype=s.u.dtype)
        ps = torch.exp(s.lnps).unsqueeze(-2)
        return (0.5 * ps * self.dsigma[:, None] / GRAVITY * self.area_cell * self.fourth**2).sum((-2, -1))

    def partner_step(self, u: torch.Tensor, ps: torch.Tensor, dt: float):
        """One RK4 step of the exchange of the wind with its partners (pₛ fixed at the step's end):

            ∂u/∂t = (p̄/pₛ,e)[L_d(κ_d c_A) + L_r(κ_r c_B)],  ∂c_A/∂t = −κ_d L_d u − γ c_A,  ∂c_B/∂t = −κ_r L_r u − γ c_B

        L_d = GRAD DIV, L_r = −SKEW CURL, κ_d² = νγ, κ_r² = c_ζ νγ: the couplings are adjoint pairs in the rhombus
        metric, so Σ pₛ,e Δσ A_e u² + Σ p̄ Δσ A_e (c_A² + c_B²) changes only by −2γ Σ p̄ Δσ A_e |c|², and for γ ≫ the
        flow's rates the exchange is −ν(c_ζ L_r² + L_d²)u (the ∇⁴ term without the μ₁ shift, ν μ₁² ≈ 1e-11 s⁻¹).
        Returns (u, the heating of A's cells by the loss over the step, with the RK4 stage weights)."""
        g = self.partner_gamma
        kd = float(np.sqrt(self.nu * g))
        kr = float(np.sqrt(self.nu * g * self.zeta_hyper_scale))
        c = self.partner
        if c is None or c.shape[1:] != u.shape:
            c = torch.zeros((2, *u.shape), dtype=u.dtype, device=u.device)
        pbar = self.cell_mean(ps)[..., None, None]
        fac = pbar / self.C2E(ps).unsqueeze(-2)
        Ld = lambda x: self.GRAD(self.DIV(x))  # noqa: E731
        Lr = lambda x: -self.SKEW(self.CURL(x))  # noqa: E731

        def f(u, c):
            du = fac * (Ld(kd * c[0]) + Lr(kr * c[1]))
            dc = torch.stack([-kd * Ld(u) - g * c[0], -kr * Lr(u) - g * c[1]])
            return du, dc

        def loss(c):  # per A cell: Σ_e∈i ½ · 2γ p̄ A_e |c_e|² / (c_p pₛ,i A_i)  (K/s; Δσ and g cancel)
            e = g * pbar * self.area_edge * (c * c).sum(0)
            h = torch.zeros((*e.shape[:-1], self.area_cell.shape[0]), dtype=e.dtype, device=e.device)
            h = h.index_add(-1, self.edge_i1, e).index_add(-1, self.edge_i2, e)
            return h / (CP_DRY * ps.unsqueeze(-2) * self.area_cell)

        c2 = c3 = c4 = None
        k1 = f(u, c)
        c2 = c + 0.5 * dt * k1[1]
        k2 = f(u + 0.5 * dt * k1[0], c2)
        c3 = c + 0.5 * dt * k2[1]
        k3 = f(u + 0.5 * dt * k2[0], c3)
        c4 = c + dt * k3[1]
        k4 = f(u + dt * k3[0], c4)
        heat = dt / 6 * (loss(c) + 2 * loss(c2) + 2 * loss(c3) + loss(c4))  # the loss with the RK4 weights
        u = u + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        c = c + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        self.partner = c
        return u, heat

    def partner_energy(self, s: SigmaDualState) -> torch.Tensor:
        if self.partner is None:
            return torch.zeros(s.u.shape[0], dtype=s.u.dtype)
        ps = torch.exp(s.lnps)
        pbar = self.cell_mean(ps)[..., None, None]
        return (pbar * self.dsigma[:, None] / GRAVITY * self.area_edge * (self.partner ** 2).sum(0)).sum((-2, -1))

    def step_midpoint(self, *a, **k):
        raise NotImplementedError("the dual core runs with scheme='imex'")

    # ------------------------------------------------------------- the vertex view (Π field, design.md §41)
    def vertex_view(self, s: SigmaDualState) -> SigmaState:
        """The state as the vertex core holds it, for the Π field: ζ = the kite average of B's vorticity on A's
        vertices (V2C∘CURL u, not sharpened), δ = DIV u, T, q, ln pₛ as they are."""
        return SigmaState(self.V2C(self.CURL(s.u)), self.DIV(s.u), s.temp, s.q, s.lnps)

    def rot_inverse(self, n_inv: int = 30) -> torch.Tensor:
        """[V, V] P with ψ = dζ P: the rotational wind SKEW(C2V ψ) whose vertex view V2C(CURL ·) is dζ in every A-cell
        mode of degree ≤ ``n_inv`` (the block of the view operator R = V2C∘CURL∘SKEW∘C2V in those modes inverted;
        its response is 1.06/0.98/0.74/0.32 at n = 1/10/20/30 and its condition number 285). Higher modes get ψ =
        dζ/μ (their view keeps the response of R, ≤ 0.3: the inverse never amplifies). Built on first use."""
        P = getattr(self, "_rot_inv", None)
        if P is not None:
            return P
        d = self.dual
        R = (d.VERTEX_TO_CELL @ d.CURL @ d.SKEW @ d.CELL_TO_VERTEX).tocsr()
        fwd, inv, mu = (x.detach().double().cpu().numpy() for x in (self.hm_fwd, self.hm_inv, self.hm_mu))
        Rm = inv @ np.asarray(R.T @ fwd)  # row vectors: (x R^T) in modes
        a = float(d.radius)
        n = np.round((-1 + np.sqrt(1 + 4 * mu * a * a)) / 2)
        sel = (mu > 0) & (n <= n_inv)
        hi = (mu > 0) & ~sel
        Pm = np.zeros_like(Rm)
        Pm[np.ix_(sel, sel)] = np.linalg.inv(Rm[np.ix_(sel, sel)])
        Pm[hi, hi] = 1.0 / mu[hi]
        P = torch.as_tensor(fwd @ Pm @ inv, dtype=self.hm_fwd.dtype, device=self.hm_fwd.device)
        self._rot_inv = P
        return P

    def wind_increment(self, dzeta: torch.Tensor | None = None, ddiv: torch.Tensor | None = None):
        """An increment of the vertex view (dζ, dδ on A's vertices) as a wind increment on the rhombi:
        SKEW(C2V ψ) with ψ = dζ P (``rot_inverse``) + GRAD χ with Δ_A χ = dδ (exact in A's cell modes). DIV∘SKEW = 0 and
        CURL∘GRAD = 0, so the two parts leave each other's view alone. None if both are None."""
        du = None
        if dzeta is not None:
            du = self.SKEW(self.C2V(dzeta @ self.rot_inverse()))
        if ddiv is not None:
            one = torch.ones((), dtype=self.hm_mu.dtype, device=self.hm_mu.device)
            inv_mu = torch.where(self.hm_mu > 0, 1.0 / torch.where(self.hm_mu > 0, self.hm_mu, one), 0.0)
            g = self.GRAD(-((ddiv @ self.hm_fwd) * inv_mu) @ self.hm_inv)
            du = g if du is None else du + g
        return du

    def integrate(self, s: SigmaDualState, duration: float, n_steps: int, forcing=None, scheme: str = "imex",
                  noise=None, column=None, exchange=None, doy=None, tap=None) -> SigmaDualState:
        """``SigmaPrimitiveEquations.integrate`` on the rhombus wind. The Π field (``self.pi``) reads and writes the
        vertex view (``vertex_view``); its ζ, δ tendencies become a wind tendency through ``wind_increment``
        (``DualPiForcing``). The Itô exchange must be a ``DualItoExchange`` (losses and kicks on the rhombi)."""
        if noise is not None or self.mass_fixer or self.energy_fixer:
            raise ValueError("the dual core runs without the noise hook and without the mass and energy fixers")
        if exchange is not None and not getattr(exchange, "dual", False):
            raise ValueError("the dual core needs ncore.stochastic.exchange.DualItoExchange")
        if self.pi is not None and doy is not None:
            if self.pi.metric:
                raise NotImplementedError("the metric laws of the Π field are not ported to the dual core")
            pf = self.pi.forcing(self, self.vertex_view(s), doy, duration, n_steps)
            forcing = DualPiForcing(self, pf, extra=forcing)
        return super().integrate(s, duration, n_steps, forcing=forcing, scheme=scheme, column=column,
                                 exchange=exchange, doy=None, tap=tap)

    # ------------------------------------------------------------- initialisation (NNMI on A's cell modes)
    def nnmi(self, s: SigmaDualState, n_iter: int = 3, period_cutoff_h: float | None = None, relax: float = 1.0,
             forcing=None) -> SigmaDualState:
        """Machenhauer's nonlinear normal-mode initialisation (``ncore.dynamics.initialization``, method "modes") with
        δ = DIV u on A's cells: the δ correction enters the wind as GRAD Δ_A⁻¹ (a divergent wind, ζ untouched). Without
        the eigenmodes the cut-off is the smooth one of ``initialization`` (method "helmholtz", 6 h): with H = 1 − γ²c²Δ_A
        and γ = 1/ω_c, χ = −γ² H⁻¹ ġ and w = γ² H⁻¹ δ̇ in the vertical modes, one solve each."""
        from ncore.dynamics.initialization import DEFAULT_CUTOFF_H, _adiabatic, fast_mode_mask

        if self.helmholtz is not None:
            gamma = (DEFAULT_CUTOFF_H["helmholtz"] if period_cutoff_h is None else period_cutoff_h) * 3600.0 / (2 * np.pi)
            moves = relax * gamma**2 * (self.vm_c2 > 1e-8 * self.vm_c2.max()).to(self.vm_c2.dtype)[:, None]
            for _ in range(n_iter):
                with _adiabatic(self):
                    Fs = self.tendency(s)
                if forcing is not None:
                    Fs = Fs + forcing(s)
                r = torch.stack([-self.linear_geopotential(Fs.temp, Fs.lnps), self.DIV(Fs.u)])
                chi, w = self._vmat(self.vm_E, moves * self.helmholtz(self._vmat(self.vm_Einv, r), gamma, tol=1e-4))
                s = SigmaDualState(s.u + self.GRAD(chi), s.temp + self._vmat(self.A_lin, w), s.q,
                                   s.lnps + (w * self.b_lin[:, None]).sum(-2))
            return s
        mask = fast_mode_mask(self, 12.0 if period_cutoff_h is None else period_cutoff_h)
        one = torch.ones((), dtype=self.vm_c2.dtype)
        inv_c2 = torch.where(mask, relax / torch.where(mask, self.vm_c2[:, None].expand_as(mask), one), 0.0)
        inv_muc2 = torch.where(mask, inv_c2 / torch.where(mask, self.hm_mu[None, :].expand_as(mask), one), 0.0)
        to_modes = lambda x: self._vmat(self.vm_Einv, x) @ self.hm_fwd  # noqa: E731
        from_modes = lambda x: self._vmat(self.vm_E, x @ self.hm_inv)  # noqa: E731
        inv_mu = torch.where(self.hm_mu > 0, 1.0 / torch.where(self.hm_mu > 0, self.hm_mu, one), 0.0)
        for _ in range(n_iter):
            with _adiabatic(self):
                Fs = self.tendency(s)
            if forcing is not None:
                Fs = Fs + forcing(s)
            dd = to_modes(self.DIV(Fs.u))
            gd = to_modes(self.linear_geopotential(Fs.temp, Fs.lnps))
            d_delta = from_modes(gd * inv_c2)
            w = from_modes(dd * inv_muc2)
            chi = -((d_delta @ self.hm_fwd) * inv_mu) @ self.hm_inv  # Δ_A χ = d_delta
            s = SigmaDualState(s.u + self.GRAD(chi), s.temp + self._vmat(self.A_lin, w), s.q,
                               s.lnps + (w * self.b_lin[:, None]).sum(-2))
        return s

    # ------------------------------------------------------------- invariants
    def total_mass(self, s: SigmaDualState) -> torch.Tensor:
        return (torch.exp(s.lnps) * self.area_cell).sum(-1) / GRAVITY

    def kinetic_energy_total(self, s: SigmaDualState) -> torch.Tensor:
        if self.hybrid is not None:
            dm = self.C2E(self.layer_dp(torch.exp(s.lnps))) / GRAVITY
            return (dm * s.u * s.u * self.area_edge).sum((-2, -1))
        ps_e = self.C2E(torch.exp(s.lnps)).unsqueeze(-2)
        dm = ps_e * self.dsigma[:, None] / GRAVITY
        return (dm * s.u * s.u * self.area_edge).sum((-2, -1))

    def total_energy(self, s: SigmaDualState) -> torch.Tensor:
        ps = torch.exp(s.lnps)
        dm = self.layer_dp(ps) / GRAVITY
        col = (dm * CP_DRY * s.temp).sum(-2) + self.orography * ps / GRAVITY
        return self.kinetic_energy_total(s) + (col * self.area_cell).sum(-1)

    def potential_enstrophy(self, s: SigmaDualState) -> torch.Tensor:
        """½ Σ_v A_v pₛ,v Δσ q² per layer summed (q = η/pₛ at B's vertices)."""
        eta = self.CURL(s.u) + self.f_v
        if self.hybrid is not None:  # ½ Σ A_v Δp q², q = η/Δp
            return 0.5 * ((eta * eta / self.C2V(self.layer_dp(torch.exp(s.lnps)))) * self.area_tri).sum((-2, -1))
        ps_v = self.C2V(torch.exp(s.lnps)).unsqueeze(-2)
        return 0.5 * ((eta * eta / ps_v) * self.dsigma[:, None] * self.area_tri).sum((-2, -1))


class DualPiForcing:
    """The Π field's forcing (``ncore.stochastic.pifield.PiForcing``) on the dual core: it is evaluated on the vertex
    view; once per sub-step its ζ, δ rates become a wind rate on the rhombi, and its pₛ rate is re-centred with the
    cell areas of A (``area_cell``: the dual core's mass), so the Π field still makes no mass."""

    def __init__(self, core: SigmaDualCore, pf, extra=None):
        self.core, self.pf, self.extra = core, pf, extra
        self._sync()

    def _sync(self):
        c = self.core
        for f in (self.pf.f, self.pf.f_rand):
            if f is not None and "ps" in f:
                f["ps"] = f["ps"] - c.cell_mean(f["ps"])[..., None]
        f = self.pf.f
        self.du = c.wind_increment(f.get("zeta"), f.get("div"))

    def begin_step(self, core, s, dt: float):
        self.pf.begin_step(core, core.vertex_view(s), dt)
        self._sync()

    def end_step(self, core, s0, s1, dt: float):
        return s1

    def __call__(self, x: SigmaDualState) -> SigmaDualState:
        t = self.pf(x)  # reads x.q and x.lnps only
        du = self.du if self.du is not None else torch.zeros_like(x.u)
        out = SigmaDualState(du, t.temp, t.q, t.lnps)
        if self.extra is not None:
            out = out + (self.extra(x) if callable(self.extra) else self.extra)
        return out
