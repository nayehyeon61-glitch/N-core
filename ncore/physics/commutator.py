"""Commutator neural operator: the heat that the grid cannot carry (design.md §23.4).

Heat is a continuous colour carried by the wind. On the manifold the core carries it with the discrete Poisson bracket,
the Jacobian J(ψ, T) (Zeitlin's su(N) form makes it a matrix commutator [Ψ, T]) and the divergent part ∇χ·∇T, but only
for the scales the mesh holds and only for the day-mean flow. What it misses is the commutator of averaging and
transport, (J(ψ, T))‾ − J(ψ̄, T̄): the stirring and mixing of the colour by motion the daily 5.6° grid does not hold.
It is closed here with the same structure the resolved transport has,

    C(T) = J(ψ*, T) + ∇·(K ∇T),        ψ* = Δ⁻¹ s,  K = K₀ softplus(k) ≥ 0,

  - J(ψ*, T): a wind–heat commutator with an eddy stream function ψ*; antisymmetric, so it moves heat without making
    or destroying it and keeps ∫T² exactly (∫ T J(ψ*, T) dA = 0): the eddy-induced transport of the colour;
  - ∇·(K∇T): mixing of the colour; keeps the heat and only lowers ∫T² (K ≥ 0).

Only the fields s and k come from a network. It is a neural operator in the sense of Kovachki et al. (2022): lifting,
kernel integral layers, projection, with the kernel κ(x, y) = κ(x·y) of a rotation-invariant integral operator, whose
action on the sphere is one matrix R_n per total wavenumber n in the Laplace–Beltrami eigenbasis (Funk–Hecke; the
manifold's version of the FNO and of neuraloperator's SFNO), so the operator does not depend on the mesh. Physics sits
in the kernels as in the physics-informed kernel functions of Fu, Xu & Liu (2023): ψ* comes out of the Green's function
Δ⁻¹, and the mixing is the generator of the heat kernel. The loss is the residual of the thermodynamic energy equation
over one day against ERA5 (scripts/commutator_fit.py): a physics-informed loss on data.
"""
from __future__ import annotations

import os

import torch
from torch import nn

from ncore.stochastic.pifield import degrees

N_IN = 10


class KernelIntegralLayer(nn.Module):
    """v ↦ σ(W v + K v), (K v)(x) = ∫ κ(x·y) v(y) dA(y) = Σ_n R_n P_n v (per-degree weights on the eigenbasis)."""

    def __init__(self, cin: int, cout: int, n_max: int):
        super().__init__()
        self.R = nn.Parameter(torch.randn(n_max + 1, cout, cin) / cin)
        self.W = nn.Conv1d(cin, cout, 1)

    def forward(self, v, fwd, inv, deg):
        c = v @ fwd  # [B, cin, M]
        c = torch.einsum("moc,bcm->bom", self.R[deg], c)
        return self.W(v) + c @ inv


class CommutatorOperator(nn.Module):
    """Neural operator (lifting → kernel layers → projection) from the local state of a layer to (s, k)."""

    def __init__(self, width: int = 24, depth: int = 3, n_max: int = 20, vertical: bool = False):
        super().__init__()
        self.n_max = n_max
        self.vertical = bool(vertical)
        self.lift = nn.Conv1d(N_IN, width, 1)
        self.layers = nn.ModuleList([KernelIntegralLayer(width, width, n_max) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 3 if vertical else 2, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.constant_(self.proj[-1].bias, 0.0)

    def forward(self, f, fwd, inv, deg):
        v = self.lift(f)
        for layer in self.layers:
            v = torch.nn.functional.gelu(layer(v, fwd, inv, deg))
        return self.proj(v)


class CommutatorClosure:
    """The closure C(T) applied after every sub-step of the σ core (as the column physics is)."""

    S_SCALE = 1e-6  # 1/s: scale of the source s of ψ* = Δ⁻¹ s
    K0 = 2e5  # m²/s
    F_SCALE = 1e-7  # K/s: scale of the vertical exchange flux F (σ units)

    def __init__(self, core, mesh_lat, weights, gain: float = 1.0, every: int = 1, carry_q: bool = False):
        if isinstance(weights, str):
            if not os.path.exists(weights):
                weights = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                       weights)
            weights = torch.load(weights, weights_only=False)
        cfg = weights["config"]
        self.net = CommutatorOperator(**cfg)
        self.net.load_state_dict(weights["state"])
        self.net.eval()
        self.norm = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in weights["norm"].items()}
        self.gain = float(gain)
        self.every = int(every)
        # the eddy flow ψ* and the mixing K move every colour the air carries, not only T (design.md §25): with
        # ``carry_q`` the same J(ψ*, q) + ∇·(K∇q) moves the vapour, so the moist enthalpy m = c_p T + L q is carried
        # consistently, c_p C(T) + L C(q) = C(m), and the relative humidity is not changed by moving T alone (which
        # makes condensation where no air has risen). The vertical exchange flux was fitted for heat: T only.
        self.carry_q = bool(carry_q)
        self.basis = closure_basis(core, cfg["n_max"])
        self.lat = torch.as_tensor(mesh_lat, dtype=torch.float32)
        self.book = {}
        self.k = 0

    def tendency(self, core, s):
        """C(T) in K/s [B, L, V]."""
        return self.tendencies(core, s)[0]

    def tendencies(self, core, s):
        """(C(T) K/s, C(q) kg/kg/s or None without ``carry_q``)."""
        with torch.no_grad():
            out = closure_tendency(self.net, core, s, self.basis, self.lat, self.norm, carry_q=self.carry_q)
        return out if self.carry_q else (out, None)

    def __call__(self, core, s, dt: float):
        tend, tq = self.tendencies(core, s)
        tend = tend.to(s.temp.dtype)
        w = core.ops.mass
        self._note("rms_K_per_day", torch.sqrt((tend ** 2 * w).sum(-1).mean(0) / w.sum()) * 86400.0)
        q = s.q if tq is None else s.q + self.gain * dt * tq.to(s.q.dtype)
        return type(s)(s.zeta, s.div, s.temp + self.gain * dt * tend, q, s.lnps)

    def _note(self, k, v):
        v = v.detach().double()
        b = self.book.get(k)
        self.book[k] = (v, 1) if b is None else (b[0] + v, b[1] + 1)

    def ledger(self):
        return {k: (v / n).tolist() for k, (v, n) in self.book.items()}

    def reset(self):
        self.book = {}


def closure_basis(core, n_max: int):
    deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
    sel = deg <= n_max
    return (core.hm_fwd[:, sel].float(), core.hm_inv[sel].float(), deg[sel].long())


def ring_mean(x, lat_rad, n_rings: int = 32):
    ring = ((lat_rad + torch.pi / 2) / (torch.pi / n_rings)).long().clamp(0, n_rings - 1)
    idx = ring.expand_as(x).reshape(-1, x.shape[-1])
    xf = x.reshape(-1, x.shape[-1])
    num = torch.zeros(xf.shape[0], n_rings, dtype=x.dtype).scatter_add_(1, idx, xf)
    cnt = torch.zeros_like(num).scatter_add_(1, idx, torch.ones_like(xf))
    return (num / cnt.clamp_min(1)).gather(1, idx).reshape(x.shape)


def features(core, s, lat, norm=None):
    """Per-layer inputs [B·L, N_IN, V]: eddy T, its vertical difference, ζ, δ, ψ, χ, ln pₛ anomaly, sin φ, cos φ, σ."""
    psi, chi = core.streamfunctions(s)
    T = s.temp.float()
    B, L, V = T.shape
    Te = T - ring_mean(T, lat)
    dT = torch.cat([T[:, 1:2] - T[:, :1], T[:, 2:] - T[:, :-2], T[:, -1:] - T[:, -2:-1]], 1)
    lnps = (s.lnps.float() - s.lnps.float().mean(-1, keepdim=True)).unsqueeze(1).expand(B, L, V)
    sig = core.sigma.float()[None, :, None].expand(B, L, V)
    f = torch.stack([Te, dT, s.zeta.float(), s.div.float(), psi.float(), chi.float(), lnps,
                     torch.sin(lat).expand(B, L, V), torch.cos(lat).expand(B, L, V), sig], 2)  # [B, L, C, V]
    f = f.reshape(B * L, N_IN, V)
    if norm is not None:
        f = (f - norm["mean"][None, :, None]) / norm["std"][None, :, None]
    return f


def closure_tendency(net, core, s, basis, lat, norm, carry_q: bool = False):
    """C(T) [B, L, V] in K/s from the network's (s, k) fields; with ``carry_q`` also the horizontal part applied to
    the vapour, (C(T), J(ψ*, q) + ∇·(K∇q))."""
    fwd, inv, deg = basis
    B, L, V = s.temp.shape
    out = net(features(core, s, lat, norm), fwd, inv, deg).reshape(B, L, -1, V)
    src = CommutatorClosure.S_SCALE * out[:, :, 0]
    K = CommutatorClosure.K0 * torch.nn.functional.softplus(out[:, :, 1] - 4.0)
    ops = core.ops
    dtype = ops.poisson_T.dtype
    psi_star = ops.inverse_laplacian(src.to(dtype))
    T = s.temp.to(dtype)
    tend = ops.jacobian(psi_star, T) + ops.div_flux(K.to(dtype), T)
    if out.shape[2] > 2:
        # vertical wind–heat exchange: a flux F at the internal σ interfaces (zero at the top and the ground),
        # −ΔF/Δσ keeps every column's heat (the eddy flux ω'T' the daily grid does not resolve)
        f = CommutatorClosure.F_SCALE * out[:, :, 2].to(dtype)
        F = 0.5 * (f[:, 1:] + f[:, :-1])
        z = torch.zeros_like(F[:, :1])
        Fh = torch.cat([z, F, z], 1)
        tend = tend - (Fh[:, 1:] - Fh[:, :-1]) / core.dsigma.to(dtype)[None, :, None]
    if carry_q:
        q = s.q.to(dtype)
        return tend, ops.jacobian(psi_star, q) + ops.div_flux(K.to(dtype), q)
    return tend
