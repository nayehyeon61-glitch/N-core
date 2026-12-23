"""The controller of the attractor's level: creation and annihilation as a pair around it, and a controller that
learns the pair while the forecast runs (design.md §65.23).

감자 (12-23): the creation and annihilation of the Π field process statistics; they should be formed around an
attractor, which a naive computation of growth cannot hold (it blows up), the two should stay dual, and the nonlinear
control should have a learning structure, so that the whole chain (topological combination → the turbulence of
creation and annihilation → its control) is physics made from data.

What was measured. The reference ensemble leaves the attractor: its members' kinetic energy at n ≥ 6 rises for ten
days to 1.4–2.0 × ERA5 while their temperature variance stays at 0.82–0.97; their persistent-homology dimension is
40–65 % too high; along the directions ERA5 seldom uses they hold 2.2–2.6 × its variance. The Itô kicks and the
random force of Π put structure in, and nothing takes it out again once a member holds more than the atmosphere
does: creation has no partner.

The measurement. For every band b of the Π field's own modes, row p of its state (ζ and T on the layers) and class
k of a cover of the sphere (hats over |latitude| × hemisphere, a partition of unity w_k),

    u = log( Σ_v w_k m x′_b² / Σ_v w_k m E* )

compares the energy a member holds (x′_b: the band of its anomaly) with the level E* of ERA5 on that day of the year
(scripts/topo/attractor_level.py). Classes are large on purpose: a strong cyclone is far above the level at its
place and must be left alone.

The reference model, from ERA5 itself. There u wanders about a mean m₀ with a standard deviation s of 0.20–0.27
and returns with a day-to-day correlation a (return times 4.5 d at n 6–12, 2.5 d at n 13–20, 1.4 d at n 21–30); the
return is a line (a cubic explains nothing more on a year left out). That is weather. A forecast that starts with
the ratio u₀ is therefore expected at u_ref(t) = m₀ + (u₀ − m₀) aᵗ, within √(1 − a²ᵗ) s, and the error the
controller sees is the standard score

    e = (u − u_ref(t)) / (s · tube(t)),      tube(t) = √(1 − (1 − ε²) a²ᵗ),

which for the atmosphere has mean 0 and variance about 1 at every lead (the script prints both). A member that
drifts off the attractor shows it as a population of e (its classes, the members) whose mean or variance leaves
(0, 1).

The control. d x′_b/dt += Σ_k w_k r · x′_b with a rate r per day: negative folds the member's own structures back
(annihilation), positive stretches them (creation of what is there). Two laws give r:

``pair`` (set by hand): r = stretch · (−e − δ)₊ − fold · (e − δ)₊, the normal form of a saturating instability
(Stuart–Landau: a growth rate that falls with the amplitude's own energy and changes sign at the attractor) with a
dead band of δ standard deviations.

``learned``: a recurrent fuzzy neural network with functional-link consequents that is adapted while the forecast
runs, after Khater, Chen, Maoudj & Aouaichia 2026 (Sci. Rep., doi:10.1038/s41598-026-76212-6; there the
path-tracking controller of a mobile robot). The tracking error is that of the population: m, the mean of e over the
members and the classes of one band and row (the atmosphere's is 0). Its rules have Gaussian memberships of a
class's own e (below, inside, above the tube; more are grown where e goes and no rule fires), a first-order
recurrent firing state C ← θ C + μ gives them memory, each rule's consequent is linear in the weights and nonlinear
in the errors, w · [1, m, sin(π m/p), cos(π m/p), e, sin(π e/p), cos(π e/p)], and the rate is the firing-weighted
sum, bounded by a tanh. Every band and row owns its weights; they are updated at every refresh by the paper's
normalised rule, Δw = −η (∂L/∂w)/(1 + 2 |∂U/∂w|²), with the sign of the plant's sensitivity known (a positive rate
raises u). What is tracked is not each e (that would remove the weather) but the population:
L = ½ m² + ½ λ_v (ln var e)₊² + ½ λ_u mean(U²) + ½ λ_w |w|², so the controller acts when the members as a
population leave N(0, 1), prefers to do nothing, and what it learns can be read: the constant of a band and row is
the annihilation (or creation) that its spontaneous creation lacks as a partner. It starts as the proportional law
U = −kp m. The weights carry over from forecast to forecast (``save`` / ``weights``): running the training year is
the training.

The pair of the learned law (``pair`` = κ days): one signal moves creation and annihilation together. Where the
controller folds a band (U < 0) the spontaneous creation of that band and row, the random force of Π, is cut too,
and where it stretches it is raised: its variance is multiplied by exp(κ U), within ``pair_range``.

``creation`` gates the spontaneous creation of the same rows and bands by the ratio to the mean level, for the pair
set by hand: its variance is multiplied by G = clamp((ρ₀ − e^{u−m₀})/(ρ₀ − 1), 0, G_max), the shape of what the
noise-free core lacks in ERA5 (flat below the level, nothing left at ρ₀ ≈ 2). ``kick_gate`` gives the factor for
the Itô kicks of the wind.

The cubic damping is that of stochastic mode reduction (Majda, Timofeyev & Vanden-Eijnden 2003, J. Atmos. Sci. 60:
eliminating fast chaotic modes leaves additive and multiplicative noise and a cubic damping); a backscatter bounded
by the resolved field's own level is close to the flow-dependent limits of SKEB (Shutts 2005; Berner et al. 2009).
The level per class of a cover, the reference path of the weather and the learned pairing are this module's.
"""
from __future__ import annotations

import math
import os

import torch
from torch import nn

from ncore.stochastic.creation_map import hat_weights

YEAR_DAYS = 365.25
N_FEATURES = 7


class RuleController:
    """The learned law: standard scores e [B, G, S] (G groups that own their weights; the population of a group is
    its S samples of all B members) → rates U [B, G, S] per day, and the online update of the weights (see the
    module text).

    ``centres``, ``width``: the Gaussian rules of a sample's e; ``memory_days``: the recurrent firing's memory
    (θ = exp(−Δt / memory)); ``period`` p of the sines and cosines; ``eta`` ∈ (0, 2), ``effort`` λ_u, ``decay``
    λ_w, ``var_weight`` λ_v: the update; ``kp``: the consequents start as U = −kp · m; ``grow``: None or
    {"threshold": a rule is added where the strongest rule fires less than this in more than ``share`` of the
    samples, "max_rules", "share", "overlap"}; ``rate_max``: |U| stays below it; ``adapt``: False freezes the
    weights."""

    def __init__(self, groups: int, centres=(-2.0, 0.0, 2.0), width: float = 1.2, memory_days: float = 0.5,
                 period: float = 4.0, eta: float = 0.02, effort: float = 1.0, decay: float = 0.01,
                 var_weight: float = 1.0, kp: float = 0.1, grow: dict | None = None, rate_max: float = 0.5,
                 adapt: bool = True, dtype=torch.float64):
        if not 0 < eta < 2:
            raise ValueError("eta must lie in (0, 2)")
        self.G, self.dtype = int(groups), dtype
        self.c = torch.as_tensor(centres, dtype=dtype).reshape(-1).clone()
        self.s = torch.full_like(self.c, float(width))
        self.memory_days, self.period = float(memory_days), float(period)
        self.eta, self.effort, self.decay, self.var_weight = float(eta), float(effort), float(decay), float(var_weight)
        self.kp, self.rate_max, self.adapt = float(kp), float(rate_max), bool(adapt)
        self.grow = dict(grow) if grow else None
        self.W = torch.zeros(self.G, len(self.c), N_FEATURES, dtype=dtype)
        self.W[..., 1] = -self.kp
        self.updates = 0
        self.reset()

    def reset(self):
        """Forget the forecast (the recurrent firing, the last population); the weights stay."""
        self.C = None
        self.mean = self.var = None  # of the last step [G]

    def features(self, e: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        m = m.expand_as(e)
        a, b = math.pi * e / self.period, math.pi * m / self.period
        return torch.stack([torch.ones_like(e), m, torch.sin(b), torch.cos(b), e, torch.sin(a), torch.cos(a)], -1)

    def firing(self, e: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * ((e.unsqueeze(-1) - self.c) / self.s) ** 2)  # [B, G, S, R]

    def _grow(self, e: torch.Tensor, mu: torch.Tensor) -> bool:
        weak = mu.amax(-1) < float(self.grow.get("threshold", 0.2))
        if weak.double().mean() <= float(self.grow.get("share", 0.02)):
            return False
        ew = e[weak]
        side = ew[ew > 0] if (ew > 0).sum() >= (ew < 0).sum() else ew[ew < 0]  # the heavier tail
        c_new = side.mean()
        near = (self.c - c_new).abs().argmin()
        w_new = max(float(self.grow.get("overlap", 0.5)) * float((self.c[near] - c_new).abs()), 0.5)
        self.c = torch.cat([self.c, c_new.reshape(1)])
        self.s = torch.cat([self.s, torch.tensor([w_new], dtype=self.dtype)])
        self.W = torch.cat([self.W, self.W[:, near:near + 1].clone()], 1)  # it starts as its neighbour
        if self.C is not None:
            self.C = torch.cat([self.C, torch.zeros_like(self.C[..., :1])], -1)
        return True

    def step(self, e: torch.Tensor, dt_days: float) -> torch.Tensor:
        """One refresh: learn from the population of e (if ``adapt``), then give the rates [B, G, S] per day."""
        e = e.to(self.dtype)
        m = e.mean((0, 2), keepdim=True)  # [1, G, 1]: the population's tracking error
        v = e.var((0, 2), keepdim=True, correction=0).clamp_min(1e-12)
        self.mean, self.var = m.reshape(-1), v.reshape(-1)
        mu = self.firing(e)
        if self.adapt and self.grow is not None and len(self.c) < int(self.grow.get("max_rules", 6)) and self._grow(e, mu):
            mu = self.firing(e)
        theta = math.exp(-dt_days / self.memory_days) if self.memory_days > 0 and dt_days > 0 else 0.0
        self.C = mu if self.C is None or self.C.shape != mu.shape else theta * self.C + mu
        z = self.C / self.C.sum(-1, keepdim=True).clamp_min(1e-30)  # [B, G, S, R]
        phi = self.features(e, m)  # [B, G, S, F]
        if self.adapt:
            U = torch.einsum("bgsr,grf,bgsf->bgs", z, self.W, phi)
            dLde = m + 2 * self.var_weight * torch.log(v).clamp_min(0) * (e - m) / v  # the plant's sign is +
            reg = z.unsqueeze(-1) * phi.unsqueeze(-2)  # ∂U/∂w [B, G, S, R, F]
            grad = ((dLde + self.effort * U)[..., None, None] * reg).mean((0, 2)) + self.decay * self.W
            self.W = self.W - self.eta * grad / (1 + 2 * reg.pow(2).mean((0, 2)))
            self.updates += 1
        U = torch.einsum("bgsr,grf,bgsf->bgs", z, self.W, phi)
        return self.rate_max * torch.tanh(U / self.rate_max)

    def export(self) -> dict:
        return {"centres": self.c.tolist(), "widths": self.s.tolist(), "weights": self.W.tolist(), "updates": self.updates}

    def load(self, d: dict):
        self.c = torch.as_tensor(d["centres"], dtype=self.dtype)
        self.s = torch.as_tensor(d["widths"], dtype=self.dtype)
        W = torch.as_tensor(d["weights"], dtype=self.dtype)
        if W.shape != (self.G, len(self.c), N_FEATURES):
            raise ValueError(f"weights of shape {tuple(W.shape)} for {self.G} groups and {len(self.c)} rules")
        self.W, self.updates = W, int(d.get("updates", 0))
        self.reset()


class AttractorControl(nn.Module):
    """``spec``: ``tables`` (the file or dict of attractor_level.py: ``level`` [3, bands, P, V], ``bands``,
    ``lat_nodes``, ``floor`` and the reference model ``mean_log``, ``sd_log``, ``ar1`` [bands, P, K]; without it the
    mean is 0, the deviation 1 and nothing is remembered), ``bands`` (some of the table's; default all), ``fields``
    (rows it acts on, default ζ and T), ``reference`` ("path": the ratio a forecast starts with is weather and
    fades as in ERA5; "level": the mean alone), ``eps`` (the tube's width at the start), ``law`` ("pair" or
    "learned"), ``rate_max`` (per day), ``sigma`` ([lo, hi]: only the layers whose σ lies in it are controlled;
    default all), ``history`` (a file: the population's mean and variance of e, the mean of u − m₀ and the mean rate
    of every band and row [nb, P], day by day of every forecast).
    For the pair: ``fold``, ``stretch`` (per day per standard deviation beyond the dead band; a number or
    {field: number}), ``dead`` and ``creation`` (None, or {"rho0": ρ₀, "max": G_max, "fields": […]}: the gate of the
    random force by the ratio to the mean level).
    For the learned law: ``learned`` = the keywords of ``RuleController`` and ``weights`` (what ``export`` gave, or
    its file), ``save`` (a file the weights are written to once a forecast day), ``pair`` (κ in days),
    ``pair_range`` (the bounds of exp(κ U)) and ``per_class`` (True: every class of the cover owns its weights and
    its population is the members; what is learned is then a field over the cover: the control field).
    ``kicks``: True lets the model give ``kick_gate`` to the Itô exchange too (the release of the reservoir follows
    the creation factor of the vorticity rows)."""

    def __init__(self, core, pi, spec: dict):
        super().__init__()
        t = spec["tables"]
        if isinstance(t, str):
            t = torch.load(t, map_location="cpu", weights_only=False)
        pick = self._groups(t, spec)  # the table's groups of structures that are controlled; sets ``group_names``
        level = torch.as_tensor(t["level"]).double()[:, pick]
        V = pi.inv.shape[1]
        if level.shape[2] != pi.P or level.shape[3] != V:
            raise ValueError(f"the level table is for {tuple(level.shape[2:])} rows × vertices, the law has {(pi.P, V)}")
        self.fields = list(spec.get("fields", ["zeta", "temp"]))
        for f in self.fields:
            if f not in pi.rows:
                raise ValueError(f"field {f!r} is not a row of the law ({list(pi.rows)})")
        self.lat_nodes = [float(v) for v in t.get("lat_nodes", [0, 30, 60, 90])]
        self.floor = float(t.get("floor", 0.2))
        self.reference = spec.get("reference", "path")
        self.law = spec.get("law", "pair")
        if self.reference not in ("path", "level") or self.law not in ("pair", "learned"):
            raise ValueError("reference must be 'path' or 'level' and law 'pair' or 'learned'")
        self.eps = float(spec.get("eps", 0.5))
        self.dead = float(spec.get("dead", 1.0))
        self.rate_max = float(spec.get("rate_max", 0.5))
        if self.dead < 0 or self.rate_max <= 0 or not 0 < self.eps <= 1:
            raise ValueError("dead must be ≥ 0, rate_max > 0 and eps in (0, 1]")
        dt = pi.inv.dtype
        self.rows = pi.rows

        def per_row(v, fields):  # a number or {field: number} → [P], zero on the rows it does not name
            out = torch.zeros(pi.P, dtype=torch.float64)
            for f in fields:
                x = float(v.get(f, 0.0) if isinstance(v, dict) else v)
                if x < 0:
                    raise ValueError("rates must be ≥ 0")
                out[pi.rows[f]] = x
            return out.to(dt)
        self.register_buffer("fold", per_row(spec.get("fold", 0.0), self.fields), persistent=False)
        self.register_buffer("stretch", per_row(spec.get("stretch", 0.0), self.fields), persistent=False)
        lo, hi = (float(v) for v in spec.get("sigma", (0.0, 1.0)))
        sig = torch.as_tensor(core.sigma).double().reshape(-1)
        keep = [l for l in range(len(sig)) if lo <= float(sig[l]) <= hi]
        if not keep:
            raise ValueError(f"no layer has σ in [{lo}, {hi}]")
        idx = []
        for f in self.fields:
            n = pi.rows[f].stop - pi.rows[f].start
            idx += [pi.rows[f].start + l for l in (keep if n == len(sig) else range(n))]
        self.row_idx = torch.tensor(idx)  # the controlled rows
        acts = torch.zeros(pi.P, dtype=torch.float64)
        acts[self.row_idx] = 1.0
        self.register_buffer("acts", acts.to(dt), persistent=False)  # [P]: 1 on the controlled rows
        self.history_file, self.history = spec.get("history"), []
        self.kicks = bool(spec.get("kicks", False))
        cr = spec.get("creation")
        self.rho0 = self.gate_max = None
        if cr:
            self.rho0, self.gate_max = float(cr.get("rho0", 2.1)), float(cr.get("max", 1.0))
            if self.rho0 <= 1 or self.gate_max <= 0:
                raise ValueError("creation needs rho0 > 1 and max > 0")
            self.register_buffer("gated", per_row(1.0, list(cr.get("fields", self.fields))), persistent=False)
        sinlat = core.ops.unit_xyz[:, 2].double()
        hats = hat_weights(torch.rad2deg(torch.asin(sinlat.clamp(-1, 1))).abs(), self.lat_nodes)  # [n, V]
        north = (sinlat >= 0).double()
        W = torch.cat([hats * (1 - north), hats * north])  # [K, V]: the southern classes, then the northern
        K = W.shape[0]
        area = core.ops.mass.double() / core.ops.mass.double().sum()
        self.register_buffer("W", W.to(dt), persistent=False)
        self.register_buffer("Wm", (W * area).to(dt), persistent=False)
        self.register_buffer("levK", torch.einsum("kv,sbpv->sbpk", W * area, level).to(dt), persistent=False)  # [3, nb, P, K]
        self.fwd, self.inv = pi.fwd, pi.inv
        self._measure_setup(core, pi, t, spec)
        shape = (len(self.group_names), pi.P, K)

        def ref(key, default):
            if key not in t:
                return torch.full(shape, default, dtype=dt)
            x = torch.as_tensor(t[key]).double()[pick]
            if tuple(x.shape) != shape:
                raise ValueError(f"{key} of shape {tuple(x.shape)}, expected {shape}")
            return x.to(dt)
        self.register_buffer("m", ref("mean_log", 0.0), persistent=False)
        self.register_buffer("sd", ref("sd_log", 1.0).clamp_min(1e-3), persistent=False)
        self.register_buffer("a", ref("ar1", 0.0).clamp(0.0, 0.999), persistent=False)
        self.ctrl = self.save = None
        self.per_class = False
        self.kappa, self.pair_range = 0.0, (0.25, 2.0)
        if self.law == "learned":
            kw = dict(spec.get("learned") or {})
            weights, self.save = kw.pop("weights", None), kw.pop("save", None)
            self.kappa = float(kw.pop("pair", 0.0))
            self.pair_range = tuple(float(v) for v in kw.pop("pair_range", self.pair_range))
            if self.kappa < 0 or not 0 < self.pair_range[0] <= 1 <= self.pair_range[1]:
                raise ValueError("pair must be ≥ 0 and pair_range must hold 1")
            self.per_class = bool(kw.pop("per_class", False))
            n = len(self.group_names) * len(self.row_idx) * (K if self.per_class else 1)
            self.ctrl = RuleController(n, rate_max=self.rate_max, **kw)
            if weights is not None:
                self.ctrl.load(torch.load(weights, weights_only=False) if isinstance(weights, str) else weights)
        self.reset()

    def _groups(self, t: dict, spec: dict) -> list:
        """The groups of structures of the table that the spec keeps (their positions in the table); sets their
        names. Here: the bands of degrees."""
        if "bands" not in t:
            raise ValueError("the level table holds no bands (a table of pairs needs measure 'persistence')")
        table_bands = [tuple(int(v) for v in b) for b in t["bands"]]
        self.bands = [tuple(int(v) for v in b) for b in spec.get("bands", table_bands)]
        for b in self.bands:
            if b not in table_bands:
                raise ValueError(f"band {b} is not in the level table ({table_bands})")
        self.group_names = [f"n{lo}-{hi}" for lo, hi in self.bands]
        return [table_bands.index(b) for b in self.bands]

    def _measure_setup(self, core, pi, t: dict, spec: dict):
        """What the measurement needs beyond the level. Here: the modes of every band."""
        self.register_buffer("mask", torch.stack([((pi.deg >= lo) & (pi.deg <= hi)) for lo, hi in self.bands])
                             .to(pi.inv.dtype), persistent=False)  # [nb, M]

    def reset(self):
        """Forget the forecast: the ratio it started with, its age, the controller's memory and the diagnostics
        (the learned weights stay)."""
        self._u0, self._age, self._saved_day = None, 0.0, 0
        self.last = None  # (e, r) of the last refresh [B, nb, P, K]
        self._dev = None  # u − m₀ of the last refresh
        self._sums, self._time = None, 0.0  # of the running forecast day
        if self.ctrl is not None:
            self.ctrl.reset()

    def level(self, doy, B: int) -> torch.Tensor:
        """[B, nb, P, K]: Σ_v w_k m E* at the 0-based days of the year ``doy``."""
        d = torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        ang = 2 * math.pi * d / YEAR_DAYS
        basis = torch.stack([torch.ones_like(ang), torch.cos(ang), torch.sin(ang)], -1).to(self.levK)
        lev = torch.maximum(torch.einsum("ns,sbpk->nbpk", basis, self.levK), self.floor * self.levK[0])
        if lev.shape[0] not in (1, B):
            if B % lev.shape[0]:
                raise ValueError(f"doy of length {lev.shape[0]} for a batch of {B}")
            lev = lev.repeat_interleave(B // lev.shape[0], 0)  # one doy per initial state, members next to each other
        return lev

    def bands_of(self, cx: torch.Tensor) -> torch.Tensor:
        """Mode coefficients [B, P, M] → their bands on the vertices [B, nb, P, V]."""
        return (cx.unsqueeze(1) * self.mask[None, :, None, :]) @ self.inv

    def ratio(self, xb: torch.Tensor, doy) -> torch.Tensor:
        """u [B, nb, P, K]: the logarithm of the member's energy over the attractor's level, class by class."""
        return self.log_ratio(torch.einsum("kv,nbpv->nbpk", self.Wm, xb.square()), doy)

    def log_ratio(self, num: torch.Tensor, doy) -> torch.Tensor:
        """u from the class sums of what a member holds [B, G, P, K]."""
        return torch.log(num.clamp_min(1e-300) / self.level(doy, num.shape[0]))

    def measure(self, cx: torch.Tensor):
        """The state's mode coefficients [B, P, M] → (the class sums [B, G, P, K] that are compared with the level,
        what ``act`` needs to turn rates into a tendency). Here: the energy of the bands, and the bands."""
        xb = self.bands_of(cx)
        return torch.einsum("kv,nbpv->nbpk", self.Wm, xb.square()), xb

    def act(self, r: torch.Tensor, state) -> torch.Tensor:
        """Rates per day [B, G, P, K] → the tendency [B, P, V] per day. Here: every band grows at its rate."""
        return torch.einsum("nbpk,kv,nbpv->npv", r, self.W, state)

    def score(self, u: torch.Tensor) -> torch.Tensor:
        """e [B, nb, P, K]: the standard score of u against the reference at the forecast's age."""
        if self.reference == "level":
            return (u - self.m) / self.sd
        if self._u0 is None or self._u0.shape != u.shape:
            self._u0, self._age = u.detach().clone(), 0.0
        at = self.a ** self._age
        tube = torch.sqrt(1 - (1 - self.eps**2) * at * at)
        return (u - self.m - (self._u0 - self.m) * at) / (self.sd * tube)

    def rate(self, e: torch.Tensor, dt_days: float = 0.0) -> torch.Tensor:
        """r per day [B, nb, P, K] from the standard scores: negative folds, positive stretches."""
        if self.law == "pair":
            f, s = self.fold[None, None, :, None], self.stretch[None, None, :, None]
            return (s * (-e - self.dead).clamp_min(0) - f * (e - self.dead).clamp_min(0)).clamp(-self.rate_max, self.rate_max)
        B, nb, P, K = e.shape
        R = len(self.row_idx)
        x = e[:, :, self.row_idx]  # groups = band × row (× class with ``per_class``), samples = the classes of all
        x = x.reshape(B, nb * R * K, 1) if self.per_class else x.reshape(B, nb * R, K)  # members (or the members)
        U = self.ctrl.step(x, dt_days).reshape(B, nb, R, K).to(e)
        r = torch.zeros_like(e)
        r[:, :, self.row_idx] = U
        return r

    def gate(self, dev: torch.Tensor) -> torch.Tensor:
        """G [same shape] from u − m₀: the factor on the variance of spontaneous creation (the pair set by hand)."""
        return ((self.rho0 - torch.exp(dev)) / (self.rho0 - 1)).clamp(0, self.gate_max)

    def refresh(self, cx: torch.Tensor, doy, dt_seconds: float = 0.0) -> torch.Tensor:
        """The state's mode coefficients [B, P, M] → the controller's tendency [B, P, V] per day; keeps (e, r) for
        the gates and the diagnostics. ``dt_seconds``: the time this refresh stands for."""
        num, state = self.measure(cx)
        u = self.log_ratio(num, doy)
        e = self.score(u)
        r = self.rate(e, self._rate_dt(dt_seconds) / 86400.0) * self.acts[None, None, :, None]
        self.last, self._dev = (e.detach(), r.detach()), (u - self.m).detach()
        self._book(dt_seconds)
        return self.act(r, state)

    def _rate_dt(self, dt_seconds: float) -> float:
        """The time since the last measurement (what the controller's memory counts)."""
        return dt_seconds

    def _extras(self) -> list:
        """More fields [G, P] for the history, with their names in ``extra_names``."""
        return []

    extra_names: list = []

    def _book(self, dt_seconds: float):
        """A refresh has passed: the forecast's age, the day's means for the history, the weights' file."""
        e, r = self.last
        self._age += dt_seconds / 86400.0
        if self.history_file and dt_seconds > 0:
            now = torch.stack([e.mean((0, 3)), e.var((0, 3), correction=0), self._dev.mean((0, 3)), r.mean((0, 3))]
                              + self._extras()).detach()
            self._sums = dt_seconds * now if self._sums is None else self._sums + dt_seconds * now
            self._time += dt_seconds
        if int(self._age + 1e-9) > self._saved_day:  # a forecast day is full
            self._saved_day = int(self._age + 1e-9)
            if self.save and self.ctrl is not None and self.ctrl.adapt:
                os.makedirs(os.path.dirname(os.path.abspath(self.save)), exist_ok=True)
                torch.save(self.ctrl.export(), self.save)
            if self.history_file and self._sums is not None:
                self.history.append({"day": self._saved_day, "members": e.shape[0],
                                     "stats": (self._sums / self._time).float()})  # [4 + extras, G, P]
                self._sums, self._time = None, 0.0
                os.makedirs(os.path.dirname(os.path.abspath(self.history_file)), exist_ok=True)
                torch.save({"groups": self.group_names, "bands": getattr(self, "bands", None),
                            "rows": {f: (r_.start, r_.stop) for f, r_ in self.rows.items()},
                            "names": ["score_mean", "score_var", "log_ratio", "rate"] + list(self.extra_names),
                            "days": self.history}, self.history_file)

    def creation_factor(self) -> torch.Tensor | None:
        """[B, nb, P, K]: the factor on the variance of spontaneous creation after the last refresh (None: 1)."""
        if self._dev is None:
            return None
        g = None
        if self.rho0 is not None:
            g = torch.where(self.gated[None, None, :, None] > 0, self.gate(self._dev), torch.ones_like(self._dev))
        if self.kappa > 0:  # the pair of the learned law: creation moves with the rate (which is 0 on the other rows)
            h = torch.exp(self.kappa * self.last[1]).clamp(*self.pair_range)
            g = h if g is None else g * h
        return g

    def scale_noise(self, y: torch.Tensor) -> torch.Tensor:
        """The random force [B, P, V] with its bands scaled by the root of ``creation_factor``."""
        g = self.creation_factor()
        if g is None:
            return y
        fac = torch.einsum("nbpk,kv->nbpv", torch.sqrt(g), self.W) - 1  # [B, nb, P, V]
        return y + (fac * self.bands_of(y @ self.fwd)).sum(1)

    def kick_gate(self, lo: int, hi: int) -> torch.Tensor | None:
        """[B, L, V]: the creation factor of the vorticity rows on the vertices, the mean over the controlled bands
        that lie in the degrees lo…hi (None before the first refresh, without a factor or without such a band)."""
        g = self.creation_factor()
        pick = [i for i, (a, b) in enumerate(self.bands) if a >= lo and b <= hi]
        if g is None or not pick or "zeta" not in self.rows:
            return None
        return torch.einsum("nlk,kv->nlv", g[:, pick][:, :, self.rows["zeta"]].mean(1), self.W)

    def export(self) -> dict:
        row = lambda v: {f: float(v[self.rows[f]].reshape(-1)[0]) for f in self.fields}  # noqa: E731
        out = {"groups": list(self.group_names), "bands": [list(b) for b in getattr(self, "bands", [])],
               "fields": self.fields, "reference": self.reference,
               "eps": self.eps, "law": self.law, "rate_max": self.rate_max}
        if self.law == "pair":
            out.update(fold=row(self.fold), stretch=row(self.stretch), dead=self.dead)
            if self.rho0 is not None:
                out["creation"] = {"rho0": self.rho0, "max": self.gate_max}
        else:
            out["learned"] = {"weights": self.ctrl.export(), "pair": self.kappa, "pair_range": list(self.pair_range),
                              "per_class": self.per_class}
        return out
