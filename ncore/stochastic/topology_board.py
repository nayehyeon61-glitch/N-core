"""The board of the topology and its operator (design.md §65.25).

감자 (12-23): the topology is the board. The future exists, and the operator of the board, a generative model (flow
matching), adjusts the board, creation and annihilation (turbulence, the physical effects of chaos), so that the
forecast arrives at that future. Nothing here follows a reference level: it is not a controller.

The board. One knob per pair of the persistence diagrams of a row of the Π field's state: the lows and the highs of
ζ and T on every layer (``MergeForest``). Turning the knob of pair a by Δπ_a changes its depth (its persistence in
units of the local standard deviation of the row in ERA5) by that much per day and leaves every other pair of that
sign as it is: the tendency of ``Triplets.tendency`` with the rate Δπ_a / π_a. Δπ < 0 fills the structure towards
its saddle (annihilation: the pair is gone when its depth is used up), Δπ > 0 deepens it (creation by growth).

What the operator sees of a pair (``TopologyBoard.features``; the same code reads the training days and the members
of a run): its depth, how extreme its extremum is, the pair it is nested in, its size, how the persistence of its
depth class in its part of the cover compares with ERA5's, the large scales and the small-scale activity around it,
the layers above and below, the other field, latitude, season and layer.

The operator. ``FlowOperator`` is a conditional flow matching model (Lipman et al. 2023) of the turn of one knob:
a velocity field v(x, t | h) carries a standard normal number z at t = 0 to a turn at t = 1 along
dx/dt = v, trained by regressing v on x₁ − x₀ along the straight paths between noise x₀ and the turns x₁ that the
one-day residual of the law world asked of the pairs of the forecast (scripts/topo/pair_target.py: the least
squares fit of the residual by all knobs of a field). In one dimension the map z ↦ Δπ is rising, so z is the knob's
own noise and the map is the whole conditional distribution of the turn: its centre is a state-dependent
annihilation (the data: structures in active surroundings are filled, those in calm surroundings are left alone),
its width the creation and annihilation that cannot be told from the state.

The noise. z of a pair is read at its extremum from a Gaussian field on the vertices, one per row and sign, that is
smooth (``smooth``: the degree of its heat kernel; 0 = white) and remembers (``memory_days``), so that neighbours
are turned alike and a knob keeps its hand from one finding of the pairs to the next. ``layer_corr`` ties the fields
of neighbouring layers, ``sign_corr`` those of the lows and the highs of a row. The fields have their own seeded
generator: the random force of Π draws the same numbers with and without the board.

In a run (``PiField(attractor={"measure": "board", ...})``) every ``every``-th refresh finds the pairs of all
members, lets the operator turn the knobs and holds the tendency in between. ``share`` is the part of the variance
of the random force that the board now carries (a number or {field: number}): the random force of those rows is
multiplied by sqrt(1 − share), so that the board's noise is not counted twice.

Generative models as stochastic parameterizations: Gagne et al. 2020 (GAN, Lorenz 96), Perezhogin et al. 2023
(GAN and VAE, ocean eddy forcing). Vortices as the pairs of a persistence diagram that a control acts on:
Mbangue Lobe Yiphta & Razafindralandy 2026 (arXiv:2611.18336). An operator that turns one knob per pair of a
weather model's own diagrams was not found (which does not mean it does not exist).
"""
from __future__ import annotations

import math
import weakref

import numpy as np
import torch
from torch import nn

from ncore.stochastic import rng
from ncore.stochastic.persistence_control import PersistenceControl

FEATURES = ["log_depth", "height", "log_parent_depth", "parent_step", "log_basin", "log_area", "log_ratio", "large",
            "small", "above", "below", "other", "abs_lat", "turning", "season_cos", "season_sin", "sign", "is_zeta",
            "sigma"]
SMOOTH = 8  # the small-scale activity around a pair: the square of the degrees ≥ 13 under a heat kernel of this degree
YEAR_DAYS = 365.25


class FlowOperator(nn.Module):
    """Conditional flow matching of the turn of a knob. ``h`` [n, F] are the features of ``TopologyBoard.features``
    (standardised inside with ``mu`` and ``sd``), ``row`` [n] the row of the state the pair lives on (it has an
    embedding), turns are in units of ``unit`` [rows] inside."""

    def __init__(self, n_rows: int, n_features: int = len(FEATURES), hidden: int = 96, emb: int = 6, freqs: int = 4):
        super().__init__()
        self.config = {"n_rows": int(n_rows), "n_features": int(n_features), "hidden": int(hidden), "emb": int(emb),
                       "freqs": int(freqs)}
        self.emb = nn.Embedding(n_rows, emb)
        self.net = nn.Sequential(nn.Linear(1 + 2 * freqs + n_features + emb, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sd", torch.ones(n_features))
        self.register_buffer("unit", torch.ones(n_rows))
        self.register_buffer("k", 2 * math.pi * torch.arange(1, freqs + 1, dtype=torch.float32))

    def condition(self, h: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        return torch.cat([(h.float() - self.mu) / self.sd, self.emb(row)], -1)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """v(x, t | c) [n]; ``t`` [n] or a number, ``c`` = ``condition(h, row)``."""
        t = torch.as_tensor(t, dtype=torch.float32, device=x.device).expand(x.shape[0])
        ang = t[:, None] * self.k
        return self.net(torch.cat([x[:, None], torch.sin(ang), torch.cos(ang), c], -1)).squeeze(-1)

    def loss(self, h, row, turn, generator=None) -> torch.Tensor:
        """The flow matching loss of a batch of turns (per day, in depths)."""
        x1 = turn.float() / self.unit[row]
        x0 = torch.randn(x1.shape, generator=generator)
        t = torch.rand(x1.shape, generator=generator)
        v = self.velocity((1 - t) * x0 + t * x1, t, self.condition(h, row))
        return (v - (x1 - x0)).square().mean()

    @torch.no_grad()
    def sample(self, h, row, z, steps: int = 6) -> torch.Tensor:
        """The turns [n] that the noise ``z`` [n] (standard normal) becomes: Euler steps of dx/dt = v from 0 to 1."""
        c = self.condition(h, row)
        x = z.float()
        for i in range(steps):
            x = x + self.velocity(x, i / steps, c) / steps
        return x * self.unit[row]

    @torch.no_grad()
    def invert(self, h, row, turn, steps: int = 6) -> torch.Tensor:
        """The noise that ``sample`` (same steps) turns into ``turn``, by fixed-point steps back from 1 to 0."""
        c = self.condition(h, row)
        x = turn.float() / self.unit[row]
        for i in reversed(range(steps)):
            y = x
            for _ in range(4):  # x_i with x_i + v(x_i, t_i) / steps = x_{i+1}
                y = x - self.velocity(y, i / steps, c) / steps
            x = y
        return x

    @torch.no_grad()
    def mean(self, h, row, steps: int = 6, nodes: int = 7) -> torch.Tensor:
        """The mean turn [n]: Gauss–Hermite quadrature over the noise."""
        z, w = np.polynomial.hermite_e.hermegauss(nodes)
        w = w / w.sum()
        out = 0.0
        for zi, wi in zip(z, w):
            out = out + float(wi) * self.sample(h, row, torch.full((h.shape[0],), float(zi)), steps)
        return out

    def export(self, **meta) -> dict:
        return {"config": dict(self.config), "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "features": list(FEATURES), **meta}

    @staticmethod
    def from_export(d: dict) -> "FlowOperator":
        if list(d.get("features", FEATURES)) != FEATURES:
            raise ValueError("the operator was trained on other features than this board reads")
        op = FlowOperator(**d["config"])
        op.load_state_dict(d["state"])
        return op.eval()


class TopologyBoard(PersistenceControl):
    """``spec``: ``tables`` (scripts/topo/ph_level.py: the scale of the depth, the depth classes and ERA5's level),
    ``every``, ``chunk``, ``sigma``, ``fields``, ``history`` as for ``PersistenceControl``, and
    ``operator`` (what ``FlowOperator.export`` gave, or its file; without it the board only reads),
    ``mode`` ("sample": every member draws its turns; "mean": the mean turn, no noise of the board),
    ``steps`` (of the flow), ``gain`` (a factor on the turns), ``turn_max`` (turns are kept within ± this, in depths
    per day), ``memory_days``, ``smooth``, ``layer_corr``, ``sign_corr`` (the noise field), ``seed``, ``share``."""

    def __init__(self, core, pi, spec: dict):
        spec = dict(spec)
        own = {k: spec.pop(k) for k in ("operator", "mode", "steps", "gain", "turn_max", "memory_days", "smooth",
                                        "layer_corr", "sign_corr", "seed", "share") if k in spec}
        spec.update(measure="persistence", law="pair", fold=0.0, stretch=0.0)
        spec.pop("learned", None)
        super().__init__(core, pi, spec)
        dt, deg = pi.inv.dtype, pi.deg
        sig = torch.as_tensor(core.sigma).double().reshape(-1)
        self.L = len(sig)
        P = pi.P
        if int(self.row_idx.max()) >= 2 * self.L:
            raise ValueError("the board reads the rows of ζ and T (the first 2 L rows of the state)")
        sinlat = core.ops.unit_xyz[:, 2].double()
        area = core.ops.mass.double() / core.ops.mass.double().sum()
        self.register_buffer("large", (deg <= 12).to(dt), persistent=False)
        self.register_buffer("small", (deg >= 13).to(dt), persistent=False)
        self.register_buffer("heat", torch.exp(-(deg * (deg + 1)).double() / (SMOOTH * (SMOOTH + 1))).to(dt),
                             persistent=False)
        self.register_buffer("north", torch.where(sinlat >= 0, 1.0, -1.0).to(dt), persistent=False)
        self.register_buffer("abs_lat", (torch.asin(sinlat.clamp(-1, 1)).abs() / (math.pi / 2)).to(dt), persistent=False)
        self.register_buffer("area", area.to(dt), persistent=False)
        sigma_row = torch.zeros(P, dtype=torch.float64)
        sigma_row[:2 * self.L] = sig.repeat(2)
        self.register_buffer("sigma_row", sigma_row.to(dt), persistent=False)
        row_pos = torch.full((P,), -1, dtype=torch.long)
        row_pos[self.row_idx] = torch.arange(len(self.row_idx))
        self.register_buffer("row_pos", row_pos, persistent=False)
        self.mode = own.get("mode", "sample")
        if self.mode not in ("sample", "mean"):
            raise ValueError("mode must be 'sample' or 'mean'")
        self.steps, self.gain = int(own.get("steps", 6)), float(own.get("gain", 1.0))
        self.turn_max = float(own.get("turn_max", 4.0))
        self.memory_days, self.smooth_deg = float(own.get("memory_days", 0.5)), float(own.get("smooth", 16.0))
        self.layer_corr, self.sign_corr = float(own.get("layer_corr", 0.0)), float(own.get("sign_corr", 0.0))
        if self.steps < 1 or self.turn_max <= 0 or self.memory_days < 0 or self.smooth_deg < 0 or \
                not 0 <= self.layer_corr < 1 or not -1 < self.sign_corr < 1:
            raise ValueError("steps ≥ 1, turn_max > 0, memory_days ≥ 0, smooth ≥ 0, 0 ≤ layer_corr < 1, |sign_corr| < 1")
        op = own.get("operator")
        if isinstance(op, str):
            op = torch.load(op, map_location="cpu", weights_only=False)
        self.op = None if op is None else (op if isinstance(op, FlowOperator) else FlowOperator.from_export(op))
        if self.op is not None and self.op.config["n_rows"] < 2 * self.L:
            raise ValueError("the operator knows fewer rows than the board has")
        share = own.get("share", 0.0)
        keep = torch.ones(P, dtype=torch.float64)
        for f in self.fields:
            x = float(share.get(f, 0.0) if isinstance(share, dict) else share)
            if not 0 <= x < 1:
                raise ValueError("share must lie in [0, 1)")
            keep[pi.rows[f]] = math.sqrt(1 - x)
        self.register_buffer("keep", keep.to(dt), persistent=False)
        s = self.smooth_deg
        filt = torch.exp(-(deg * (deg + 1)).double() / (2 * s * (s + 1))) if s > 0 else torch.ones(len(deg), dtype=torch.float64)
        norm = ((filt.square()[:, None] * pi.inv.double().square()).sum(0)).clamp_min(1e-300).rsqrt()
        self.register_buffer("filt", filt.to(dt), persistent=False)
        self.register_buffer("xi_norm", norm.to(dt), persistent=False)  # the field has unit variance at every vertex
        self.seed = int(own.get("seed", 20261223))
        self.generator = torch.Generator().manual_seed(self.seed)
        try:  # the law says how many members an initial state has when the noise is drawn
            self._pi = weakref.ref(pi)
        except TypeError:
            self._pi = lambda: None
        self._a = None

    def reset(self):
        super().reset()
        self._a = None  # the noise field's modes [B, 2, R, M]

    # ---- what the operator sees ----------------------------------------------------------------------------------
    def context(self, cx: torch.Tensor, doy, u: torch.Tensor) -> dict:
        """The fields the features are read from: the rows of ζ and T in units of their local standard deviation,
        their large scales, the logarithm of the small-scale amplitude around every vertex, the log ratio u and
        the season of every member."""
        n = 2 * self.L
        x = (cx @ self.inv)[:, :n]
        scale = self.scale[:n]
        es = ((((cx[:, :n] * self.small) @ self.inv).square() @ self.fwd) * self.heat) @ self.inv
        d = torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        B = cx.shape[0]
        if d.shape[0] not in (1, B):
            if B % d.shape[0]:
                raise ValueError(f"doy of length {d.shape[0]} for a batch of {B}")
            d = d.repeat_interleave(B // d.shape[0])
        ang = (2 * math.pi * d / YEAR_DAYS).expand(B).to(x)
        return {"xn": x / scale, "xl": ((cx[:, :n] * self.large) @ self.inv) / scale,
                "es": 0.5 * torch.log(es.clamp_min(1e-300)) - torch.log(scale), "u": u,
                "cos": torch.cos(ang), "sin": torch.sin(ang)}

    def features(self, part, ctx: dict) -> torch.Tensor:
        """[n, F] (``FEATURES``) for the pairs of one sign of a batch (an entry of ``measure``'s second result)."""
        t, q, b, p, depth, s, _ = part
        sgn = 1.0 if s == 0 else -1.0
        L, C, V = self.L, self.C, self.W.shape[1]
        v = t.vertex
        scale = self.scale[p, v]
        par = t.parent
        a_, v_, _ = t.ownership()
        comp = torch.zeros(len(t), dtype=scale.dtype).index_add_(0, a_, self.area[v_ % V])
        basin = torch.bincount(t.node, minlength=len(t)).to(scale.dtype)
        ua = torch.einsum("nc,nck,nk->n", q, ctx["u"][b, s * C:(s + 1) * C, p], self.W.t()[v])
        layer = p % L
        xn = ctx["xn"]
        zero = torch.zeros_like(scale)

        def same(dl):  # the same field one layer up or down, in the sense of the pair (positive: as extreme)
            ok = (layer + dl >= 0) & (layer + dl < L)
            return torch.where(ok, -sgn * xn[b, (p + dl).clamp(0, 2 * L - 1), v], zero)

        is_zeta = p < L
        other = torch.where(is_zeta, xn[b, (p + L).clamp_max(2 * L - 1), v], xn[b, (p - L).clamp_min(0), v] * self.north[v])
        pd = torch.where(t.alive[par], torch.full_like(depth, 50.0), depth[par])
        step = torch.nan_to_num((t.death[par] - t.death) / scale, nan=10.0, posinf=10.0).clamp(0, 10)
        turning = torch.where(is_zeta, -sgn * self.north[v], torch.full_like(scale, -sgn))  # cyclonic ζ / warm T: +1
        cols = [torch.log(depth.clamp(1e-3, 50.0)), (-t.birth / scale).clamp(-5, 8), torch.log(pd.clamp(1e-3, 50.0)), step,
                torch.log(basin.clamp_min(1.0)), torch.log(comp.clamp_min(1e-5)), ua.clamp(-2, 2),
                (-sgn * ctx["xl"][b, p, v]).clamp(-5, 5), ctx["es"][b, p, v].clamp(-6, 3), same(-1).clamp(-6, 6),
                same(1).clamp(-6, 6), other.clamp(-6, 6), self.abs_lat[v], turning, ctx["cos"][b] * self.north[v],
                ctx["sin"][b] * self.north[v], torch.full_like(scale, float(s)), is_zeta.to(scale.dtype),
                self.sigma_row[p]]
        return torch.stack(cols, -1).float()

    # ---- the noise of the knobs ----------------------------------------------------------------------------------
    def _advance_noise(self, B: int, hold_days: float) -> torch.Tensor:
        """[B, 2, R, V]: the noise field of every member, sign and row after another ``hold_days``."""
        R, M, dt = len(self.row_idx), self.inv.shape[0], self.inv.dtype
        eps = rng.randn(B, 2, R, M, generator=self.generator, dtype=dt, device=self.inv.device)
        K = int(getattr(self._pi(), "members", 1) or 1)
        if K > 1 and B % K == 0:  # centred over the members of an initial state, as the random force of Π
            e = eps.view(B // K, K, 2, R, M)
            eps = ((e - e.mean(1, keepdim=True)) * (K / (K - 1)) ** 0.5).reshape(B, 2, R, M)
        if self.layer_corr > 0:
            c, d = self.layer_corr, math.sqrt(1 - self.layer_corr ** 2)
            rows = self.row_idx.tolist()
            for j in range(1, R):
                if rows[j] == rows[j - 1] + 1 and rows[j] % self.L != 0:  # the next layer of the same field
                    eps[:, :, j] = c * eps[:, :, j - 1] + d * eps[:, :, j]
        if self.sign_corr != 0:
            c = self.sign_corr
            eps[:, 1] = c * eps[:, 0] + math.sqrt(1 - c * c) * eps[:, 1]
        if self._a is None or self._a.shape != eps.shape:
            self._a = eps
        else:
            phi = math.exp(-hold_days / self.memory_days) if self.memory_days > 0 else 0.0
            self._a = phi * self._a + math.sqrt(1 - phi * phi) * eps
        return ((self._a * self.filt) @ self.inv) * self.xi_norm

    # ---- the turns -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def turn(self, parts, ctx: dict, xi: torch.Tensor | None):
        """The operator's turns of all knobs → (the tendency [B, P, V] per day, the mean turn of every group, row
        and class of the cover [B, G, P, K])."""
        B = ctx["xn"].shape[0]
        P, V, K, C = self.acts.shape[0], self.W.shape[1], self.W.shape[0], self.C
        R = len(self.row_idx)
        rows = self.row_idx.to(self.W.device)
        Wt = self.W.t()
        out = self.W.new_zeros(B * R, V)
        mean = self.W.new_zeros(B, 2 * C, P, K)
        for part in parts:
            t, q, b, p, depth, s, i = part
            fin = ~t.alive
            h = self.features(part, ctx)
            if self.mode == "mean" or xi is None:
                d = self.op.mean(h, p, self.steps)
            else:
                d = self.op.sample(h, p, xi[b, s, self.row_pos[p], t.vertex], self.steps)
            d = (self.gain * d.to(depth.dtype)).clamp(-self.turn_max, self.turn_max)
            rate = d / depth
            if self._hold_days > 0:  # a pair cannot be filled beyond its saddle within a hold
                rate = rate.clamp_min(-1.0 / self._hold_days)
            rate = torch.where(fin, rate, torch.zeros_like(rate))
            tend = t.tendency(rate)
            out[i:i + tend.shape[0]] += tend if s == 0 else -tend
            done = torch.where(fin, rate * depth, torch.zeros_like(rate))  # the turn that is applied
            for c in range(C):
                wsum = (t.at_births(q[:, c] * fin) @ Wt).view(B, R, K)
                dsum = (t.at_births(q[:, c] * done) @ Wt).view(B, R, K)
                mean[:, s * C + c, rows] = dsum / wsum.clamp_min(1e-12)
        tend = self.W.new_zeros(B, P, V)
        tend[:, rows] = out.view(B, R, V)
        return tend, mean

    def refresh(self, cx: torch.Tensor, doy, dt_seconds: float = 0.0) -> torch.Tensor:
        self._since += dt_seconds
        hold = self._tend is not None and self._n % self.every != 0 and self._tend.shape[0] == cx.shape[0]
        self._n += 1
        if hold:
            self._book(dt_seconds)
            return self._tend
        self._hold_days = self.every * dt_seconds / 86400.0
        num, parts = self.measure(cx)
        u = self.log_ratio(num, doy)
        e = self.score(u)
        if self.op is None:
            tend, mean = torch.zeros_like(cx @ self.inv), torch.zeros_like(e)
        else:
            xi = None if self.mode == "mean" else self._advance_noise(cx.shape[0], self._hold_days)
            tend, mean = self.turn(parts, self.context(cx, doy, u), xi)
        self.last, self._dev = (e.detach(), mean), (u - self.m).detach()
        self._book(dt_seconds)
        self._since = 0.0
        self._tend = tend
        return tend

    def seed_factor(self):
        return None

    def scale_noise(self, y: torch.Tensor) -> torch.Tensor:
        """The random force [B, P, V] without the part of its variance that the board carries."""
        return y * self.keep[None, :, None]

    def export(self) -> dict:
        return {"measure": "board", "groups": list(self.group_names), "fields": self.fields, "mode": self.mode,
                "steps": self.steps, "gain": self.gain, "turn_max": self.turn_max, "memory_days": self.memory_days,
                "smooth": self.smooth_deg, "layer_corr": self.layer_corr, "sign_corr": self.sign_corr,
                "every": self.every, "seed": self.seed,
                "share": {f: float(1 - self.keep[self.rows[f]][0] ** 2) for f in self.fields}}
