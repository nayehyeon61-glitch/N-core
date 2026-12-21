"""The PH gate of the Π field (design.md §65.4): creation and annihilation that know where the structures are.

The Π law acts per degree n: every anomaly of a scale is damped or fed alike, whether it is the core of a deep,
long-lived low or weak noise around it. Persistent homology says which is which. The gate reads the barotropic
streamfunction ψ = ∇⁻² ζ̄ of the state, labels every vertex with the persistence of the low and of the high whose
closed contours hold it (``ncore.manifold.persistence.basin_persistence``; integers on the host, no gradient), and a
small network turns these into a gain of the law's forcing at that vertex:

    Π_det(v) → g_f(v) · Π_det(v),   g_f = exp(net(p_low(v), p_high(v), ψ′(v)))_f   for f in (ζ rows, T rows)

It starts at g = 1 (the law as fitted) and is trained through the core like the rest of the integral PINN. The
vorticity forcing keeps its zero area mean (Stokes: no net circulation is created) and the pressure row is left
alone (no mass is created).

``feats``: "ph" (p_low, p_high), "state" (ψ′ alone: the control that has no topology in it) or "both".

``noise_seed`` = κ > 0 (design.md §65.7, no learning): the Π random force of the ζ and T rows is moved toward the
seeds of new lows: vertices inside the closed contours of a low whose persistence is below ``seed_max`` (in units of
ψ's standard deviation; a structure too weak to count yet) get the amplitude √(1 + κ), the rest 1, and the envelope is
divided by its area rms, so the total variance of the random force is unchanged: only where creation happens moves.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ncore.manifold.persistence import basin_persistence, neighbours

FEATS = {"ph": (0, 1), "state": (2,), "both": (0, 1, 2)}


class TopoGate(nn.Module):
    def __init__(self, core, pi, feats: str = "both", hidden: int = 16, every: int = 4, state: dict | None = None,
                 noise_seed: float = 0.0, seed_max: float = 0.3):
        super().__init__()
        self.noise_seed, self.seed_max = float(noise_seed), float(seed_max)
        self.register_buffer("area", (core.ops.mass / core.ops.mass.sum()).double(), persistent=False)
        mesh = core.ops.mesh
        self.edges = np.asarray(mesh.edges)
        self.nb = neighbours(self.edges, mesh.n_vertices)
        d = pi.deg.double()
        ilap = torch.where(d > 0, -float(mesh.radius) ** 2 / (d * (d + 1)).clamp_min(1), torch.zeros_like(d))
        self.register_buffer("psi_op", (pi.fwd.double() * ilap[None]) @ pi.inv.double(), persistent=False)
        self.zr, self.tr = pi.rows["zeta"], pi.rows["temp"]
        self.feats, self.every = feats, int(every)
        self.sel = list(FEATS[feats])
        self.net = nn.Sequential(nn.Linear(len(self.sel), hidden), nn.Tanh(), nn.Linear(hidden, 2)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if state is not None:
            self.net.load_state_dict(state)
        self._k, self._f = 0, None

    def reset(self):
        self._k, self._f = 0, None

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Packed state [B, P, V] → [B, V, 3]: (p_low, p_high, ψ′) of the barotropic streamfunction, in units of its
        spatial standard deviation."""
        psi = x[:, self.zr].double().mean(1) @ self.psi_op
        psi = psi - psi.mean(-1, keepdim=True)
        sc = psi.std(-1, keepdim=True).clamp_min(1e-30)
        h = (psi / sc).cpu().numpy()
        lo = np.stack([basin_persistence(a, self.edges, self.nb) for a in h])
        hi = np.stack([basin_persistence(-a, self.edges, self.nb) for a in h])
        return torch.stack([torch.as_tensor(lo, device=x.device), torch.as_tensor(hi, device=x.device), psi / sc], -1)

    def gain(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 2, V]: the gain of the vorticity rows and of the temperature rows. The features are read again every
        ``every`` calls (the structures move about a mesh cell a day)."""
        if self._f is None or self._k % self.every == 0 or self._f.shape[0] != x.shape[0]:
            self._f = self.features(x)
        self._k += 1
        return torch.exp(self.net(self._f[..., self.sel])).transpose(1, 2)

    def noise_envelope(self, x: torch.Tensor) -> torch.Tensor:
        """[B, V]: the amplitude of the random force at each vertex (area rms 1)."""
        if self._f is None or self._f.shape[0] != x.shape[0]:
            self._f = self.features(x)
        p = self._f[..., 0]
        seed = ((p > 0) & (p < self.seed_max)).double()
        a = torch.sqrt(1 + self.noise_seed * seed)
        return a / torch.sqrt((a.square() * self.area.to(a)).sum(-1, keepdim=True))

    def apply_noise(self, core, x: torch.Tensor, rand: torch.Tensor) -> torch.Tensor:
        if self.noise_seed <= 0:
            return rand
        a = self.noise_envelope(x).to(rand.dtype)[:, None]
        z = rand[:, self.zr] * a
        z = z - core.ops.mean(z)[..., None]
        out = rand.clone()
        out[:, self.zr] = z
        out[:, self.tr] = rand[:, self.tr] * a
        return out

    def apply(self, core, x: torch.Tensor, det: torch.Tensor) -> torch.Tensor:
        """The gated forcing [B, P, V] of the state x (packed, full) and the law's forcing det."""
        g = self.gain(x).to(det.dtype)
        z = det[:, self.zr] * g[:, :1]
        z = z - core.ops.mean(z)[..., None]
        out = det.clone()
        out[:, self.zr] = z
        out[:, self.tr] = det[:, self.tr] * g[:, 1:2]
        return out

    def export(self) -> dict:
        return {"feats": self.feats, "every": self.every, "hidden": self.net[0].out_features,
                "noise_seed": self.noise_seed, "seed_max": self.seed_max,
                "state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()}}
