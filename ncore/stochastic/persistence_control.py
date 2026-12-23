"""The controller of the attractor's persistence diagrams: the pairs themselves are created and annihilated
(design.md §65.24).

감자 (12-23): the control of the combination-and-control network is a control of the PH topology, and what the
learning leaves must be a physical structure: a control field of creation and annihilation.

``AttractorControl`` (§65.23) compares the energy of bands of degrees with ERA5's and lets every band grow or decay
as a whole. That folds a member's deep cyclone and the shallow structures the noise put beside it at one rate. Here
the things that are measured and moved are the pairs of the persistence diagrams.

The pairs. A controlled row p of the Π field's state (ζ or T on a layer) is a field on the vertices. Its lows are
minimum–saddle pairs and its highs maximum–saddle pairs (``ncore.manifold.persistence.MergeForest``): for ζ the
vortices of either sign, for T the cold and warm cores. A pair's persistence is how far the structure stands out of
its surroundings; in units of the local standard deviation of the row in ERA5 it is the pair's depth π. C depth
classes are hats over log π (a partition of unity along the depth, at quantiles of ERA5's pairs), so the groups of
structures are (low | high) × depth class.

The measurement. For a group g, a row p and a class k of the cover of the sphere,

    u = log( (Σ_pairs q_g(π) w_k(birth place) · persistence + δ) / (level + δ) )

compares the persistence a member holds with what ERA5 holds there on that day of the year
(scripts/topo/ph_level.py; δ: a share of the mean level, because a class may hold no deep pair on a day). The
reference model, the standard score e and the two laws that give a rate r from it are those of
``AttractorControl``: in ERA5 itself the score has mean 0.00 and variance 0.92–1.00 at 1 to 10 days.

The control. The rate of a pair a is that of its depth classes at its place, r_a = Σ_c q_c(π_a) Σ_k w_k r_{c,k},
and the tendency of the field is the one under which

    d(persistence_a)/dt = r_a · persistence_a          for every pair of that sign

(``Triplets.tendency``: every pair owns the part of the depth of its component that no pair nested in it owns; a
nested pair of the same sign is moved as a whole and keeps its persistence, and the smaller structures of the other
sign that sit inside the part a pair owns are scaled with it). r < 0 fills a low towards its saddle and cuts a high
down to it: annihilation,
which ends with the pair gone (``kill``: a pair of a class that is being annihilated is removed at once when its
depth falls under this). r > 0 deepens the structure that is there: creation by growth. The births come from the
spontaneous creation, and the pair of the learned law ties them to the same signal: the variance of the random
force of Π at the small scales (degrees ≥ ``noise_from``) is multiplied by exp(κ r) of the shallowest class, and
``kick_gate`` gives the same factor to the Itô kicks. So a depth class of a layer and a place that holds more
persistence than the attractor has its shallow pairs filled and fewer born, one that holds less has them deepened
and more born: creation and annihilation as one signed rate per pair.

Simplifying a field by cancelling its pairs of low persistence is Edelsbrunner, Letscher & Zomorodian 2002 and, with
the field changed by filling, Edelsbrunner, Morozov & Pascucci 2006, Tierny & Pascucci 2012 and Lukasczyk et al. 2020
(arXiv:2009.00083); cyclones as the pairs of the 850 hPa vorticity are Inatsu et al. 2017 (SOLA 13). A rate per pair
as a model's tendency, set by a controller that learns it, was not found (which does not mean it does not exist).

The persistence diagrams are found every ``every``-th refresh (they change in hours, the refreshes are 90 minutes
apart); in between the tendency is held.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.manifold.persistence import MergeForest
from ncore.stochastic.attractor import AttractorControl


def hats_at(x: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """[n, C]: the hats at every entry's own rising ``nodes`` [n, C] evaluated at ``x`` [n] (a partition of unity;
    constant beyond the first and the last node)."""
    C = nodes.shape[1]
    x = torch.maximum(torch.minimum(x, nodes[:, -1]), nodes[:, 0])
    one = torch.ones_like(x)
    w = []
    for c in range(C):
        up = ((x - nodes[:, c - 1]) / (nodes[:, c] - nodes[:, c - 1])).clamp(0, 1) if c > 0 else one
        down = ((nodes[:, c + 1] - x) / (nodes[:, c + 1] - nodes[:, c])).clamp(0, 1) if c + 1 < C else one
        w.append(torch.minimum(up, down))
    return torch.stack(w, -1)


class PersistenceControl(AttractorControl):
    """``spec`` as for ``AttractorControl`` with ``measure: "persistence"`` and ``tables`` = the file or dict of
    scripts/topo/ph_level.py (``level`` [3, G, P, V], ``scale`` [P, V], ``nodes`` [P, C], ``count`` [G, P],
    ``signs``, ``classes`` and the reference model). Its own keys: ``every`` (the diagrams are found at every
    ``every``-th refresh, default 4), ``chunk`` (fields per call of the merge forest), ``kill`` (depth π under which
    a pair that is being annihilated is removed within one hold; 0: never) and ``noise_from`` (the random force of
    these degrees and above follows the shallowest class through the pair of the learned law)."""

    extra_names = ["count_ratio"]

    def _groups(self, t: dict, spec: dict) -> list:
        if t.get("kind") != "persistence":
            raise ValueError("measure 'persistence' needs the table of scripts/topo/ph_level.py")
        if "bands" in spec:
            raise ValueError("the persistence measure has depth classes, not bands")
        self.signs, self.C = [str(s) for s in t["signs"]], int(t["classes"])
        if self.signs != ["low", "high"]:
            raise ValueError(f"signs {self.signs}: expected ['low', 'high']")
        self.group_names = [f"{s}{c}" for s in self.signs for c in range(self.C)]
        return list(range(len(self.group_names)))

    def _measure_setup(self, core, pi, t: dict, spec: dict):
        dt, V = pi.inv.dtype, pi.inv.shape[1]
        G = len(self.group_names)
        scale, nodes = torch.as_tensor(t["scale"]).double(), torch.as_tensor(t["nodes"]).double()
        if tuple(scale.shape) != (pi.P, V) or tuple(nodes.shape) != (pi.P, self.C):
            raise ValueError(f"scale {tuple(scale.shape)} and nodes {tuple(nodes.shape)} for {(pi.P, V)} rows × "
                             f"vertices and {self.C} depth classes")
        count = torch.as_tensor(t.get("count", torch.ones(G, pi.P))).double()
        self.register_buffer("scale", scale.clamp_min(1e-300).to(dt), persistent=False)
        rising = torch.cummax(nodes, 1).values + 1e-6 * torch.arange(self.C)  # rows that are not measured hold zeros
        self.register_buffer("nodes", rising.to(dt), persistent=False)
        self.register_buffer("count0", count.clamp_min(1e-6).to(dt), persistent=False)
        self.every, self.chunk = int(spec.get("every", 4)), int(spec.get("chunk", 400))
        self.kill = float(spec.get("kill", 0.0))
        if self.every < 1 or self.chunk < 1 or self.kill < 0:
            raise ValueError("every and chunk must be ≥ 1 and kill ≥ 0")
        self.register_buffer("noise_mask", (pi.deg >= int(spec.get("noise_from", 13))).to(dt), persistent=False)
        self.forest = MergeForest(np.asarray(core.ops.mesh.edges), V)
        self._count = None

    def reset(self):
        super().reset()
        self._n, self._since, self._hold_days, self._tend = 0, 0.0, 0.0, None

    def log_ratio(self, num: torch.Tensor, doy) -> torch.Tensor:
        lev0 = self.levK[0]
        delta = self.floor * torch.maximum(lev0, 1e-3 * lev0.mean(-1, keepdim=True)).clamp_min(1e-300)
        return torch.log((num + delta) / (torch.maximum(self.level(doy, num.shape[0]), delta) + delta))

    @torch.no_grad()
    def measure(self, cx: torch.Tensor):
        """→ (Σ_pairs q_g w_k · persistence [B, G, P, K], the merge trees with every pair's member, row and depth
        classes)."""
        x = cx @ self.inv  # the anomaly on the vertices [B, P, V]
        B, P, V = x.shape
        rows = self.row_idx.to(x.device)
        R, K, G = len(rows), self.W.shape[0], len(self.group_names)
        f = x[:, rows].reshape(B * R, V)
        Wt = self.W.t()  # [V, K]
        num = x.new_zeros(B, G, P, K)
        cnt = x.new_zeros(G, P)
        parts = []
        for s, sign in enumerate((1.0, -1.0)):
            sums = x.new_zeros(self.C, B * R, K)
            for i in range(0, B * R, self.chunk):
                t = self.forest.lows(sign * f[i:i + self.chunk])
                fi = t.field + i
                b, p = torch.div(fi, R, rounding_mode="floor"), rows[fi % R]
                depth = (t.pers / self.scale[p, t.vertex]).clamp_min(1e-30)
                q = hats_at(torch.log(depth), self.nodes[p]) * (~t.alive).unsqueeze(-1)  # [n, C]
                w = q * t.pers.unsqueeze(-1)
                for c in range(self.C):
                    sums[c, i:i + len(t.f)] = t.at_births(w[:, c]) @ Wt
                    cnt[s * self.C + c].index_add_(0, p, q[:, c])
                parts.append((t, q, b, p, depth, s, i))
            for c in range(self.C):
                num[:, s * self.C + c, rows] = sums[c].view(B, R, K)
        self._count = cnt / B / self.count0  # pairs per field over ERA5's [G, P]
        return num, parts

    @torch.no_grad()
    def act(self, r: torch.Tensor, parts) -> torch.Tensor:
        B, G, P, K = r.shape
        V, R = self.W.shape[1], len(self.row_idx)
        Wt = self.W.t()
        out = r.new_zeros(B * R, V)
        for t, q, b, p, depth, s, i in parts:
            rk = r[b, s * self.C:(s + 1) * self.C, p]  # [n, C, K]: the rates of the pair's member, sign and row
            rate = torch.einsum("nc,nck,nk->n", q, rk, Wt[t.vertex])
            if self.kill > 0 and self._hold_days > 0:  # annihilation ends: the pair is gone after this hold
                rate = torch.where((depth < self.kill) & (rate < 0), rate.new_full((), -1.0 / self._hold_days), rate)
            d = t.tendency(rate)
            out[i:i + d.shape[0]] += d if s == 0 else -d
        tend = r.new_zeros(B, P, V)
        tend[:, self.row_idx.to(r.device)] = out.view(B, R, V)
        return tend

    def _rate_dt(self, dt_seconds: float) -> float:
        return self._since

    def _extras(self) -> list:
        return [self._count]

    def refresh(self, cx: torch.Tensor, doy, dt_seconds: float = 0.0) -> torch.Tensor:
        self._since += dt_seconds
        hold = self._tend is not None and self._n % self.every != 0 and self._tend.shape[0] == cx.shape[0]
        self._n += 1
        if hold:
            self._book(dt_seconds)
            return self._tend
        self._hold_days = self.every * dt_seconds / 86400.0
        self._tend = super().refresh(cx, doy, dt_seconds)
        self._since = 0.0
        return self._tend

    def seed_factor(self) -> torch.Tensor | None:
        """[B, P, K]: the factor on the variance of spontaneous creation, exp(κ r) of the shallowest depth class
        (the mean rate of its lows and highs); None without the pair of the learned law or before a refresh."""
        if self.kappa <= 0 or self.last is None:
            return None
        r0 = self.last[1][:, [s * self.C for s in range(len(self.signs))]].mean(1)
        return torch.exp(self.kappa * r0).clamp(*self.pair_range)

    def creation_factor(self):
        g = self.seed_factor()
        return None if g is None else g.unsqueeze(1)

    def scale_noise(self, y: torch.Tensor) -> torch.Tensor:
        g = self.seed_factor()
        if g is None:
            return y
        fac = torch.einsum("npk,kv->npv", torch.sqrt(g), self.W) - 1
        return y + fac * (((y @ self.fwd) * self.noise_mask) @ self.inv)

    def kick_gate(self, lo: int, hi: int) -> torch.Tensor | None:
        g = self.seed_factor()
        if g is None or "zeta" not in self.rows:
            return None
        return torch.einsum("nlk,kv->nlv", g[:, self.rows["zeta"]], self.W)

    def export(self) -> dict:
        out = super().export()
        out.update(measure="persistence", every=self.every, kill=self.kill)
        return out
