"""One-layer (shallow-water) cores for design.md §37: both manifolds carry variables (TRiSK C-grid on A and B) against
the present arrangement (every variable at A's vertices, vorticity–divergence form as in the σ core).

    TriskSW   h at A's vertices (cell averages of B's cells), u on the 7,680 rhombi (normal velocity across the B
              edge), potential vorticity at B's vertices (A's triangles). Vector-invariant form
                  ∂u/∂t = q̂ F⊥ − GRAD(K + g(h + b)),   ∂h/∂t = −DIV(F),   F = ĥ u,
              with the energy-conserving Coriolis q̂F⊥ = ½[q_e W F + W(q F)] (Ringler et al. 2010).
    VertexSW  ζ, δ, h at A's vertices; ψ = Δ⁻¹ζ, χ = Δ⁻¹δ (sparse factorisation);
                  ∂ζ/∂t = −J(ψ, η) − D(η, χ),  ∂δ/∂t = D(η, ψ) + J(η, χ) − Δ(K + g(h + b)),  ∂h/∂t = −J(ψ, h) − D(h, χ)
              with the σ core's operators (``ManifoldOperators``).

Both: RK4, optional ∇⁴ with the same coefficient ν (m⁴/s). numpy float64 (the σ core's torch tensors are converted)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from ncore.manifold.mesh import SphereMesh
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.trisk import DualMesh

G = 9.80616
OMEGA = 7.292e-5


def rk4(tend, y, dt):
    k1 = tend(y)
    k2 = tend([a + 0.5 * dt * b for a, b in zip(y, k1)])
    k3 = tend([a + 0.5 * dt * b for a, b in zip(y, k2)])
    k4 = tend([a + dt * b for a, b in zip(y, k3)])
    return [a + dt / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4)]


class TriskSW:
    def __init__(self, mesh: SphereMesh, b_cell=None, nu4: float = 0.0):
        self.d = d = DualMesh(mesh)
        self.f_v = 2 * OMEGA * d.cB[:, 2]
        self.b = np.zeros(d.n_cells) if b_cell is None else np.asarray(b_cell, dtype=np.float64)
        self.nu4 = float(nu4)
        self.Wt = d.W  # CSR
        self.LAP = (d.GRAD @ d.DIV - d.SKEW @ d.CURL).tocsr()  # vector Laplacian on the normal components

    def lambda_max(self):
        """Largest eigenvalue of −LAP (self-adjoint in the rhombus-area inner product)."""
        s = np.sqrt(self.d.area_edge)
        Ls = sp.diags(s) @ self.LAP @ sp.diags(1 / s)
        return float(spl.eigsh(-0.5 * (Ls + Ls.T), k=1, which="LA", tol=1e-6)[0][0])

    def tendency(self, y):
        h, u = y
        d = self.d
        he = d.CELL_TO_EDGE @ h
        F = he * u
        dh = -(d.DIV @ F)
        hv = d.CELL_TO_VERTEX @ h
        q = (d.CURL @ u + self.f_v) / hv
        qe = d.VERTEX_TO_EDGE @ q
        cor = 0.5 * (qe * (self.Wt @ F) + self.Wt @ (qe * F))
        K = d.KE @ (u * u)
        du = cor - d.GRAD @ (K + G * (h + self.b))
        if self.nu4:
            du = du - self.nu4 * (self.LAP @ (self.LAP @ u))
        return [dh, du]

    def vorticity(self, u):
        return self.d.CURL @ u  # at B's vertices

    def divergence(self, u):
        return self.d.DIV @ u

    def energy(self, y):
        h, u = y
        d = self.d
        he = d.CELL_TO_EDGE @ h
        return float((d.area_edge * he * u * u).sum() + (d.area_cell * G * h * (0.5 * h + self.b)).sum())

    def potential_enstrophy(self, y):
        h, u = y
        d = self.d
        hv = d.CELL_TO_VERTEX @ h
        q = (d.CURL @ u + self.f_v) / hv
        return float((d.area_tri * hv * q * q).sum() / 2)

    def mass(self, y):
        return float((self.d.area_cell * y[0]).sum())


class VertexSW:
    def __init__(self, mesh: SphereMesh, b_vertex=None, nu4: float = 0.0):
        self.mesh = mesh
        self.ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False, dense=False)
        self.ops.coboundary_form = True
        V = mesh.n_vertices
        f = mesh.faces
        rows, cols, vals = [], [], []
        for a in range(3):
            b_, c = (a + 1) % 3, (a + 2) % 3
            w = 0.5 * mesh.cot[:, c]
            rows += [f[:, a], f[:, b_], f[:, a], f[:, b_]]
            cols += [f[:, b_], f[:, a], f[:, a], f[:, b_]]
            vals += [-w, -w, w, w]
        Kst = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(V, V))
        fix = sp.csr_matrix((np.ones(V), (np.zeros(V, int), np.arange(V))), shape=(V, V))
        self.lu = spl.splu((Kst + fix).tocsc())
        self.M = np.asarray(mesh.mass, dtype=np.float64)
        self.f = 2 * OMEGA * np.asarray(mesh.xyz[:, 2], dtype=np.float64) / mesh.radius
        self.b = np.zeros(V) if b_vertex is None else np.asarray(b_vertex, dtype=np.float64)
        self.nu4 = float(nu4)

    def inv_lap(self, z):
        M = self.M
        p = self.lu.solve(-M * (z - (M * z).sum() / M.sum()))
        return p - (M * p).sum() / M.sum()

    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float64)

    def tendency(self, y):
        zeta, div, h = y
        o = self.ops
        psi, chi = self.inv_lap(zeta), self.inv_lap(div)
        t = self._t
        P, C, Z, D, H = t(psi), t(chi), t(zeta), t(div), t(h)
        eta = Z + t(self.f)
        K = o.kinetic_energy(P, C)
        dz = -o.jacobian(P, eta) - o.div_flux(eta, C)
        dd = o.div_flux(eta, P) + o.jacobian(eta, C) - o.laplacian(K + G * (H + t(self.b)))
        dh = -o.jacobian(P, H) - o.div_flux(H, C)
        if self.nu4:
            dz = dz - self.nu4 * o.laplacian(o.laplacian(Z))
            dd = dd - self.nu4 * o.laplacian(o.laplacian(D))
        return [dz.numpy(), dd.numpy(), dh.numpy()]

    def energy(self, y):
        zeta, div, h = y
        psi, chi = self.inv_lap(zeta), self.inv_lap(div)
        K = self.ops.kinetic_energy(self._t(psi), self._t(chi)).numpy()
        return float((self.M * (h * K + G * h * (0.5 * h + self.b))).sum())

    def potential_enstrophy(self, y):
        zeta, _, h = y
        return float((self.M * (zeta + self.f) ** 2 / h).sum() / 2)

    def mass(self, y):
        return float((self.M * y[2]).sum())


class TriskPartnerSW(TriskSW):
    """TRiSK with complex partners of the two manifolds instead of the ∇⁴ sink (design.md §39).

    The loss of the ∇⁴ term becomes an exchange with two complex fields on the rhombi, one per manifold:

        A*  c_A ∈ range(GRAD)  (the divergent partner: a complex potential on A's vertices, c_A = GRAD χ*)
        B*  c_B ∈ range(SKEW)  (the rotational partner: a complex stream function on B's vertices, c_B = SKEW ψ*)

        ∂u/∂t   ∋ (H/ĥ) [L_d(κ Re c_A) + L_r(κ Re c_B)]          L_d = GRAD DIV,  L_r = −SKEW CURL
        ∂c_A/∂t = −κ L_d u − (γ + iΩ) c_A [+ j-term]             L_d L_r = L_r L_d = 0,  L_d + L_r = LAP
        ∂c_B/∂t = −κ L_r u − (γ + iΩ) c_B [− j-term]

    Both couplings are adjoint pairs in the rhombus metric (dc dv), so the kinetic energy that leaves the wind
    arrives in E* = Σ A_e H |c|² exactly; only γ removes energy (the true loss), and iΩ turns the partner's phase
    without changing |c|. For γ ≫ Ω and κ² = νγ the partner follows the wind (c ≈ −κ L u / γ) and the exchange is
    −ν (L_d² + L_r²) u = −ν LAP² u, the ∇⁴ term of :class:`TriskSW` (Kac–Zwanzig: a damped system is a system coupled
    to a bath of oscillators). Finite γ and Ω give the bath a memory: what was taken returns with a delay and a turned
    phase. ``quaternion``: q = c_A + c_B j with the j-rotation f W (W the energy-neutral k×, symmetrised as ½(fW + Wf)):
    ∂c_A/∂t ∋ f W c̄_B, ∂c_B/∂t ∋ f W c̄_A (i and j anticommute through the conjugate; Σ A_e(|c_A|² + |c_B|²) is unchanged since W is skew).

    ``omega``: "f" = |f| at the edge, or a number (s⁻¹). ``match``: "coupling" κ² = νγ (the instantaneous
    coupling of the ∇⁴ term; steady damping νγ²/(γ² + Ω²)), or "steady" κ² = ν(γ² + Ω²)/γ (same steady damping)."""

    def __init__(self, mesh: SphereMesh, b_cell=None, nu4: float = 0.0, gamma: float = 1 / 600.0, omega="f",
                 quaternion: bool = False, match: str = "coupling", depth: float = 5500.0):
        super().__init__(mesh, b_cell, nu4=0.0)
        d = self.d
        self.Lr = (-(d.SKEW @ d.CURL)).tocsr()
        self.Ld = (d.GRAD @ d.DIV).tocsr()
        mid = d.x[d.i1] + d.x[d.i2]
        mid /= np.linalg.norm(mid, axis=-1, keepdims=True)
        self.f_e = 2 * OMEGA * mid[:, 2]
        self.omega = np.abs(self.f_e) if omega == "f" else np.full(len(self.f_e), float(omega))
        self.gamma, self.quaternion, self.match, self.H = float(gamma), bool(quaternion), match, float(depth)
        self.set_nu(nu4)

    def set_nu(self, nu4: float):
        self.nu_target = float(nu4)
        g, w = self.gamma, self.omega
        k2 = nu4 * g if self.match == "coupling" else nu4 * (g * g + w * w) / g
        self.kappa = np.sqrt(np.broadcast_to(k2, self.omega.shape).astype(np.float64))

    def initial(self, h, u):
        z = np.zeros(len(u), dtype=np.complex128)
        return [h, u, z, z.copy()]

    def tendency(self, y):
        h, u, cA, cB = y
        dh, du = super().tendency([h, u])
        d = self.d
        he = d.CELL_TO_EDGE @ h
        k = self.kappa
        du = du + (self.H / he) * (self.Ld @ (k * cA.real) + self.Lr @ (k * cB.real))
        rot = self.gamma + 1j * self.omega
        dA = -(k * (self.Ld @ u)) - rot * cA
        dB = -(k * (self.Lr @ u)) - rot * cB
        if self.quaternion:
            dA = dA + self._fw(cB.real) - 1j * self._fw(cB.imag)
            dB = dB + self._fw(cA.real) - 1j * self._fw(cA.imag)
        return [dh, du, dA, dB]

    def _fw(self, x):
        """½(f W + W f) x: skew in the rhombus metric (no work), as the Coriolis term of TRiSK."""
        return 0.5 * (self.f_e * (self.Wt @ x) + self.Wt @ (self.f_e * x))

    def partner_energy(self, y):
        _, _, cA, cB = y
        a = self.d.area_edge * self.H
        return float((a * np.abs(cA) ** 2).sum()), float((a * np.abs(cB) ** 2).sum())

    def true_loss_rate(self, y):
        """dE/dt of the whole system (W per the energy's units / s): −2γ Σ A_e H |c|²."""
        eA, eB = self.partner_energy(y)
        return -2 * self.gamma * (eA + eB)

    def energy(self, y):
        return super().energy(y[:2])

    def potential_enstrophy(self, y):
        return super().potential_enstrophy(y[:2])

    def mass(self, y):
        return super().mass(y[:2])
