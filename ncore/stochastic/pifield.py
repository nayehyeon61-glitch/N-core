"""Π field: creation and annihilation of the resolved fields as a statistical field theory (design.md §22).

A quantum field is built from a canonical pair: the field ϕ and its conjugate momentum Π give the annihilation and
creation operators, a(k) = ∫ e^{−ikx}(iΠ + ωϕ), H = Σ ω a†a (Srednicki eqs. 3.21–3.28). The statistical counterpart of
that pair is the fluctuating quantity x and the random force y conjugate to it (Landau & Lifshitz, Statistical
Physics §121–124):

    ẋ_i = −γ_ik X_k + y_i ,   X_i = −∂S/∂x_i = β_ik x_k ,   ⟨y_i(t) y_k(t+τ)⟩ = (γ_ik + γ_ki) δ(τ)      (124.9–124.11)

The relaxation −γX removes what is there (annihilation: it acts in proportion to the amplitude), the random force y
puts in what is not (creation), and the Gaussian weight exp(−½ β_ik x_i x_k) of §113 is the probability matrix that
ties the two: a relaxation without its random force is only valid for x far above its mean fluctuation (§121).

Here x are the anomalies of the σ core's state from a seasonal mean (ζ and T on the L layers and ln pₛ, P = 2L + 1
numbers per Laplace–Beltrami mode), and the pair is not postulated but fitted to the past: for every initial day of
the training years the core is run one day, and the residual d = analysis − forecast is written as

    d = J(season, vertex) + B_n [x′, ∂_λ x′] + y ,     y ~ N(0, Q_n)                       n = total wavenumber

J is the source (creation that does not depend on the state: the mean generation the core lacks), B_n the part
proportional to the amplitude (annihilation where it damps, stimulated creation where it amplifies; the ∂_λ columns
are the generator of rotations about the Earth's axis, the part of the kinetic coefficients that is odd in Ω for a
rotating body, §122), and Q_n the covariance of the spontaneous creation. By the isotropy of the sphere the matrices
depend on the mode only through its degree n (Schur), so each is estimated from (2n + 1) × days samples. The fit is
the maximum of the Gaussian path probability (the minimum of the Onsager–Machlup action Σ ½ yᵀQ⁻¹y), i.e. a ridge
regression of the residuals and the covariance of what is left.

Time evolution between creation and annihilation. What the Π field has made is part of the state and is carried by
the core's own flow (advection, rotation, adjustment): that is the Hamiltonian between a† and a. The process itself
has two forms here (``evolution``):

  "day"   the one-day transition law: J + B_n[x′, ∂_λx′] + y from the first state of the day, held over the day as
          a constant forcing, one draw of y per day.
  "flow"  the generator of that transition: dx = [core(x) + (J + A_n[x′(t), ∂_λx′(t)] + π(t))/T] dt, T = one day.
          A_n is fitted on the mean state of the day ½(x₀ + x_forecast), so it acts on what is there at every
          sub-step, and the random force is a process with a lifetime: π ← ρ_n π + (1 − ρ_n²)^½ S_n^½ z per sub-step
          (the discrete Ornstein–Uhlenbeck process, correlation e^{−λ|τ|} of Landau 121.14), with ρ_n and S_n set
          so that its one-day mean has the fitted covariance Q_n and the fitted day-to-day correlation.

The work the Π forcing does on the flow is booked along the trajectory, E(x + Δt F) − E(x) per sub-step (the second
order term is the Itô term of the random force), in ``PiField.book`` (J/m²).

With ``members`` = M the random forces of the M adjacent members of an initial state are centred (Σ y = 0), as the
Wiener increments of the Itô exchange (§21.4).
"""
from __future__ import annotations

import math
import os

import torch
from torch import nn

from ncore.dynamics.sigma import CP_DRY, GRAVITY

__all__ = ["PiField", "PiForcing", "season_basis", "fit_seasonal", "fit_operator", "degrees", "FIELDS", "ALL_FIELDS"]

YEAR_DAYS = 365.25
# the components of the state the law reads and writes: layered fields in this order, then ln pₛ (always last)
FIELDS = ("zeta", "temp", "lnps")  # §22: vorticity, temperature, surface pressure
ALL_FIELDS = ("zeta", "div", "temp", "q", "lnps")  # §27: + divergence and water vapour (the Lagrangian law)
LATENT = 2.501e6  # J/kg, latent heat of vaporisation (the ledger's latent energy)


def layout(fields, L: int) -> dict:
    """Row slices of every field in the packed vector [P]: layered fields take L rows each, ln pₛ one row."""
    out, i = {}, 0
    for f in fields:
        n = 1 if f == "lnps" else L
        out[f] = slice(i, i + n)
        i += n
    return out


def season_basis(doy) -> torch.Tensor:
    """[N, 3]: 1, cos, sin of the annual cycle at the 0-based days of year ``doy``."""
    a = 2 * math.pi * torch.as_tensor(doy, dtype=torch.float64).reshape(-1) / YEAR_DAYS
    return torch.stack([torch.ones_like(a), torch.cos(a), torch.sin(a)], -1)


def fit_seasonal(x: torch.Tensor, doy) -> torch.Tensor:
    """Least-squares annual mean and first harmonic of x [T, ...] → coefficients [3, ...]."""
    g = season_basis(doy)  # [T, 3]
    sol = torch.linalg.solve(g.T @ g, g.T @ x.reshape(x.shape[0], -1).double())
    return sol.reshape(3, *x.shape[1:]).to(x.dtype)


def degrees(mu: torch.Tensor, radius: float) -> torch.Tensor:
    """Total wavenumber n of the Laplace–Beltrami eigenvalues μ = n(n+1)/a²."""
    return torch.round((-1 + torch.sqrt(1 + 4 * mu.double().clamp_min(0) * radius**2)) / 2).long()


def fit_operator(xh: torch.Tensor, dh: torch.Tensor, deg: torch.Tensor, n_max: int, ridge: float = 0.05):
    """Per-degree Gaussian transition law d = B_n x + y, y ~ N(0, Q_n).

    xh [T, R, M] regressors and dh [T, P, M] residuals in mode space, ``deg`` [M] the degree of each mode. Returns
    B [n_max+1, P, R], Q [n_max+1, P, P] and the explained fraction r2 [n_max+1, P] (degree 0 is left zero). The
    ridge is relative to the mean diagonal of XᵀX of each degree."""
    T, R, _ = xh.shape
    P = dh.shape[1]
    B = torch.zeros(n_max + 1, P, R, dtype=torch.float64)
    Q = torch.zeros(n_max + 1, P, P, dtype=torch.float64)
    r2 = torch.zeros(n_max + 1, P, dtype=torch.float64)
    for n in range(1, n_max + 1):
        sel = deg == n
        if not bool(sel.any()):
            continue
        X = xh[:, :, sel].double().permute(0, 2, 1).reshape(-1, R)  # [T(2n+1), R]
        D = dh[:, :, sel].double().permute(0, 2, 1).reshape(-1, P)
        G = X.T @ X
        G = G + ridge * G.diagonal().mean() * torch.eye(R, dtype=torch.float64)
        Bn = torch.linalg.solve(G, X.T @ D).T  # [P, R]
        res = D - X @ Bn.T
        B[n], Q[n] = Bn, res.T @ res / X.shape[0]
        r2[n] = 1 - (res**2).sum(0) / (D**2).sum(0).clamp_min(1e-300)
    return B, Q, r2


class PiField(nn.Module):
    def __init__(self, core, tables: dict | str, gain: float = 1.0, noise: float = 1.0, source: float = 1.0,
                 members: int = 1, evolution: str = "day", tau_h: float | None = None, ledger_every: int = 4,
                 write: list | tuple | None = None, latent: str = "remove"):
        """``tables``: the fitted law (a dict or the path of one saved by scripts/pi_field_fit.py) with ``xbar``,
        ``src`` [3, P, V] (seasonal mean state and source), ``n_max`` and, per form (``tables["day"]``,
        ``tables["flow"]``, or at the top level), ``B`` [N+1, P, R], ``Q`` [N+1, P, P], ``sx`` [R], ``sd`` [P] (the
        scales the regression was done in) and optionally ``lag1`` [N+1] (day-to-day correlation of the random
        force). ``gain``, ``noise``, ``source`` scale the amplitude-proportional part, the random force and the
        source (noise = 0: the deterministic part alone). ``members``: adjacent batch entries that are members of
        one initial state (centred random forces). ``evolution``: "day" or "flow" (module docstring). ``tau_h``:
        lifetime of the random force in hours for "flow" instead of the fitted one (0 = white in time).
        ``ledger_every``: the work is sampled every that many sub-steps (0 = no ledger). ``write``: the fields the
        forcing acts on (default all the law holds; the others are read as regressors only). ``latent``: what the
        law's water tendency does to moist enthalpy m = c_p T + L q: "remove" (as fitted: water is added or taken
        away, m changes) or "convert" (each change of q comes with −(L/c_p) δq of temperature, a move along dm = 0 on
        the contact manifold of moist thermodynamics: the water the law takes away condenses and heats, design.md
        §27.7)."""
        super().__init__()
        if isinstance(tables, str):
            if not os.path.exists(tables):  # a path relative to the repository (as the forecast specs give it)
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                if os.path.exists(os.path.join(root, tables)):
                    tables = os.path.join(root, tables)
            tables = torch.load(tables, map_location="cpu", weights_only=False)
        if evolution not in ("day", "flow"):
            raise ValueError(f"evolution must be 'day' or 'flow', got {evolution!r}")
        law = tables.get(evolution, tables)
        if "B" not in law:
            raise ValueError(f"the tables hold no law for evolution={evolution!r}")
        self.gain, self.noise, self.source, self.members = float(gain), float(noise), float(source), int(members)
        self.evolution, self.tau_h, self.ledger_every = evolution, tau_h, int(ledger_every)
        self.n_max = int(tables["n_max"])
        self.fields = tuple(tables.get("fields", FIELDS))
        if self.fields[-1] != "lnps" or not set(self.fields) <= set(ALL_FIELDS):
            raise ValueError(f"unknown field layout {self.fields}")
        dtype = core.hm_inv.dtype
        deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
        sel = deg <= self.n_max
        self.L = core.sigma.shape[0]
        self.rows = layout(self.fields, self.L)
        self.P = self.rows["lnps"].stop
        self.write = tuple(self.fields if write is None else write)
        if latent not in ("remove", "convert"):
            raise ValueError(f"latent must be 'remove' or 'convert', got {latent!r}")
        if latent == "convert" and not {"q", "temp"} <= set(self.write):
            raise ValueError("latent='convert' needs the law to write both q and temp")
        self.latent = latent
        reg = lambda name, v: self.register_buffer(name, torch.as_tensor(v).to(dtype), persistent=False)  # noqa: E731
        self.register_buffer("deg", deg[sel].clone(), persistent=False)
        reg("fwd", core.hm_fwd[:, sel])  # [V, M]
        reg("inv", core.hm_inv[sel])  # [M, V]
        reg("xbar", tables["xbar"])
        reg("src", tables["src"])
        B = torch.as_tensor(law["B"]).double()
        self.rotation = B.shape[-1] == 2 * self.P
        if B.shape[1] != self.P or B.shape[-1] not in (self.P, 2 * self.P):
            raise ValueError(f"tables are for P = {B.shape[1]}, the core has P = {self.P}")
        sx, sd = torch.as_tensor(law["sx"]).double(), torch.as_tensor(law["sd"]).double()
        # the law in physical units, one matrix per mode: d = Bm x, y = Cm z
        Bp = sd[None, :, None] * B / sx[None, None, :]
        Bp[0] = 0  # the law has no n = 0 part: no net circulation, no mass, no mean heating from the state
        Qs = torch.as_tensor(law["Q"]).double()
        eye = torch.eye(self.P, dtype=torch.float64)
        chol = torch.stack([torch.linalg.cholesky(q + 1e-10 * (q.diagonal().mean() + 1e-30) * eye) for q in Qs])
        chol[0] = 0
        reg("Bm", Bp[self.deg])  # [M, P, R]
        reg("Cm", (sd[None, :, None] * chol)[self.deg])  # [M, P, P]
        reg("lam", (float(core.ops.mesh.radius) ** 2) * core.ops.unit_xyz[:, 2])  # a² sin φ
        lag1 = torch.as_tensor(law["lag1"]).double() if "lag1" in law else torch.zeros(self.n_max + 1, dtype=torch.float64)
        self.register_buffer("lag1", lag1.clamp(0.0, 0.95), persistent=False)
        self.generator: torch.Generator | None = None
        self.book: dict = {}
        self.ar: torch.Tensor | None = None  # the random force of "flow" in mode space [B, P, M], a state of the module
        self._warm: torch.Tensor | None = None  # yesterday's day mean of it, if known (``warm_start``)
        self._ar_par: dict = {}

    # ------------------------------------------------------------------ the state as the fit sees it
    @staticmethod
    def pack(s, fields=FIELDS) -> torch.Tensor:
        """[B, P, V]: the layered ``fields`` of the state (default ζ and T) and ln pₛ."""
        return torch.cat([getattr(s, f) for f in fields if f != "lnps"] + [s.lnps.unsqueeze(-2)], -2)

    def pack_state(self, s) -> torch.Tensor:
        """The state as this law reads it (its own field layout)."""
        return self.pack(s, self.fields)

    def seasonal(self, coef: torch.Tensor, doy) -> torch.Tensor:
        """[N, P, V]: the seasonal field of coefficients [3, P, V] at the days of year."""
        return torch.einsum("ns,spv->npv", season_basis(doy).to(coef), coef)

    def rotate(self, core, x: torch.Tensor) -> torch.Tensor:
        """∂x/∂λ = J(x, a² sin φ): the generator of rotations about the Earth's axis on the mesh."""
        return core.ops.jacobian(x, self.lam)

    def regressors(self, core, xa: torch.Tensor) -> torch.Tensor:
        """Mode coefficients [B, R, M] of the anomaly xa [B, P, V] (and of its rotation)."""
        c = xa @ self.fwd
        if self.rotation:
            c = torch.cat([c, self.rotate(core, xa) @ self.fwd], -2)
        return c

    # ------------------------------------------------------------------ annihilation, creation
    def law(self, core, xa: torch.Tensor) -> torch.Tensor:
        """B_n[x′, ∂_λx′] as a field [B, P, V]: annihilation where it damps, stimulated creation where it amplifies."""
        return torch.einsum("mpr,brm->bpm", self.Bm, self.regressors(core, xa)) @ self.inv

    def drift(self, core, s, doy) -> torch.Tensor:
        """One-day increment [B, P, V] of the state-dependent part and the source: J + B_n[x′, ∂_λx′]."""
        xa = self.pack_state(s) - self.seasonal(self.xbar, doy)
        return self.gain * self.law(core, xa) + self.source * self.seasonal(self.src, doy)

    def _z(self, batch: int) -> torch.Tensor:
        """Standard normal mode coefficients [batch, P, M], centred over the members of an initial state."""
        M, P = self.deg.shape[0], self.P
        z = torch.randn(batch, P, M, generator=self.generator, dtype=self.inv.dtype, device=self.inv.device)
        K = self.members
        if K > 1 and batch % K == 0:
            z = z.view(batch // K, K, P, M)
            z = ((z - z.mean(1, keepdim=True)) * (K / (K - 1)) ** 0.5).reshape(batch, P, M)
        return z

    def sample(self, batch: int) -> torch.Tensor:
        """One-day random force y [batch, P, V], y ~ N(0, Q_n) on every mode; centred over the members."""
        return torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) @ self.inv

    @staticmethod
    def day_mean_statistics(rho: torch.Tensor, K: int):
        """For an AR(1) sequence of coefficient ρ and unit variance: the variance g of the mean of K consecutive
        values and the correlation c of the means of two consecutive blocks of K."""
        j = torch.arange(1, K, dtype=torch.float64)
        var = (K + 2 * ((K - j) * rho.double()[..., None] ** j).sum(-1)) / K**2
        r = rho.double().clamp_max(1 - 1e-12)
        cov = r * (1 - r**K) ** 2 / (1 - r) ** 2 / K**2
        return var, cov / var

    def lifetime(self, K: int, dt: float):
        """Per mode: the AR(1) coefficient ρ of the random force over a sub-step and the factor 1/√g that makes its
        one-day mean have the fitted covariance. ρ from ``tau_h`` if given, else from the fitted day-to-day
        correlation (bisection on the correlation of the day means)."""
        key = (K, round(dt, 6))
        if key not in self._ar_par:
            if self.tau_h is not None:
                rho = torch.full_like(self.lag1, math.exp(-dt / (self.tau_h * 3600.0)) if self.tau_h > 0 else 0.0)
            else:
                lo, hi = torch.zeros_like(self.lag1), torch.full_like(self.lag1, 1 - 1e-6)
                for _ in range(50):
                    mid = (lo + hi) / 2
                    c = self.day_mean_statistics(mid, K)[1]
                    lo, hi = torch.where(c < self.lag1, mid, lo), torch.where(c < self.lag1, hi, mid)
                rho = torch.where(self.lag1 > 0, (lo + hi) / 2, torch.zeros_like(lo))
            g = self.day_mean_statistics(rho, K)[0]
            self._ar_par[key] = (rho[self.deg].to(self.inv.dtype), (g[self.deg] ** -0.5).to(self.inv.dtype), rho)
        return self._ar_par[key]

    def advance(self, batch: int, K: int, dt: float) -> torch.Tensor:
        """One sub-step of the random force as a process: π ← ρ π + (1 − ρ²)^½ S^½ z, returned as a field in
        one-day-increment units [batch, P, V]. The first call draws from the stationary law."""
        rho, amp, _ = self.lifetime(K, dt)
        new = torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) * amp
        if (self.ar is None or self.ar.shape[0] != batch) and self._warm is not None and self._warm.shape[0] == batch:
            # the force at the end of yesterday given yesterday's day mean m (jointly Gaussian AR(1) values):
            # E[π_K | m] = (a/g) m, Var = S (1 − a²/g), a = cov(π_K, mean)/S = (1 − ρᴷ)/(K(1 − ρ)), g = var(mean)/S
            a = (1 - rho**K) / (K * (1 - rho))
            g = amp**-2
            self.ar = (a / g) * self._warm + torch.sqrt((1 - a**2 / g).clamp_min(0)) * new
            self._warm = None
            new = torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) * amp
        if self.ar is None or self.ar.shape[0] != batch:
            self.ar = new
        else:
            self.ar = rho * self.ar + torch.sqrt(1 - rho**2) * new
        return self.ar @ self.inv

    def warm_start(self, y_prev: torch.Tensor):
        """Give the random force of "flow" its past: ``y_prev`` [B, P, V] is what the law did not explain of
        yesterday's one-day forecast (analysis − forecast with the deterministic part of the Π field). The process
        then starts from its law conditioned on that day mean instead of from the stationary law, so on the first
        day its mean is the fitted day-to-day correlation times ``y_prev``. Call it after ``reset``-ing or before
        the forecast (``reset`` keeps it); it is used up by the first sub-step."""
        m = (torch.nan_to_num(y_prev).to(self.fwd.dtype) @ self.fwd) * (self.deg > 0)
        self._warm = m

    def forcing(self, core, s, doy, seconds: float, n_steps: int = 16, extra=None) -> "PiForcing":
        """The creation–annihilation forcing of the core over ``seconds`` in ``n_steps`` sub-steps: an object the
        core calls at every stage (x ↦ tendency state) and tells every sub-step (``begin_step``). ``extra``: a
        tendency state added to it (learned physics)."""
        return PiForcing(self, core, s, doy, seconds, n_steps, extra)

    def reset(self):
        """Empty the ledger and forget the random force (call before a new forecast)."""
        self.book = {}
        self.ar = None

    @staticmethod
    def energies(core, s):
        """Kinetic, total and latent energy (J) of a state (the first two as ``core.total_energy``)."""
        psi, chi = core.streamfunctions(s)
        ps = torch.exp(s.lnps)
        dm = ps.unsqueeze(-2) * core.dsigma[:, None] / GRAVITY
        k = core.ops.integrate((dm * core.ops.kinetic_energy(psi, chi)).sum(-2))
        h = core.ops.integrate((dm * CP_DRY * s.temp).sum(-2) + core.orography * ps / GRAVITY)
        lat = core.ops.integrate((dm * LATENT * s.q).sum(-2))
        return k, k + h, lat


class PiForcing:
    """The Π field's forcing during one step of the model (``PiField.forcing``).

    The pressure part is held as ∂pₛ/∂t with zero area integral (the Π field makes no mass), so its ln pₛ tendency is
    evaluated with the pₛ of every stage: with the mass-form continuity of §20 the total mass stays conserved to
    round-off."""

    def __init__(self, pi: PiField, core, s, doy, seconds: float, n_steps: int, extra=None):
        self.pi, self.seconds, self.n_steps, self.extra = pi, float(seconds), int(n_steps), extra
        self.cls = type(s)
        self.xbar = pi.seasonal(pi.xbar, doy)
        self.src = pi.source * pi.seasonal(pi.src, doy)
        self.k = 0
        self.fresh = True
        self.rand = None
        if pi.evolution == "day":  # the transition law of the day: from its first state, one draw
            self.det = pi.gain * pi.law(core, pi.pack_state(s) - self.xbar) + self.src
            if pi.noise > 0:
                self.rand = pi.noise * pi.sample(self.det.shape[0])
        self._refresh(core, s)

    def _rates(self, core, s, d):
        """One-day increment [B, P, V] → tendencies per second of the layered fields it holds (dict; the others are
        zero) and of pₛ (Pa/s, zero area mean) under "ps"."""
        rows = self.pi.rows
        dps = torch.exp(s.lnps) * d[:, -1]
        dps = dps - core.ops.mean(dps)[..., None]
        out = {f: d[:, r] / self.seconds for f, r in rows.items() if f != "lnps" and f in self.pi.write}
        out["ps"] = dps / self.seconds if "lnps" in self.pi.write else torch.zeros_like(dps)
        return out

    def _refresh(self, core, s):
        pi = self.pi
        if pi.evolution == "flow":  # the generator acts on what is there now; the random force lives on
            self.det = pi.gain * pi.law(core, pi.pack_state(s) - self.xbar) + self.src
            if pi.noise > 0:
                self.rand = pi.noise * pi.advance(self.det.shape[0], self.n_steps, self.seconds / self.n_steps)
        self.f = self._rates(core, s, self.det if self.rand is None else self.det + self.rand)
        self.f_rand = None if self.rand is None else self._rates(core, s, self.rand)
        self.zero = torch.zeros_like(s.zeta)

    def begin_step(self, core, s, dt: float):
        """Called by ``core.integrate`` before every sub-step."""
        pi = self.pi
        if pi.evolution == "flow" and not self.fresh:
            self._refresh(core, s)
        self.fresh = False
        if pi.ledger_every and self.k % pi.ledger_every == 0:
            self._book(core, s, dt)
        self.k += 1

    def _get(self, f, name, like):
        return f[name] if name in f else torch.zeros_like(like)

    def _moved(self, s, f, dt):
        g = lambda n, x: x + dt * f[n] if n in f else x  # noqa: E731
        return self.cls(g("zeta", s.zeta), g("div", s.div), g("temp", s.temp), (g("q", s.q)).clamp_min(0),
                        torch.log(torch.exp(s.lnps) + dt * f["ps"]))

    def _book(self, core, s, dt):
        """Work of the forcing over the sub-step, E(x + Δt F) − E(x), scaled to the sub-steps it stands for."""
        pi = self.pi
        w = pi.ledger_every / float(core.ops.mass.sum())
        k0, e0, l0 = pi.energies(core, s)
        k1, e1, l1 = pi.energies(core, self._moved(s, self.f, dt))
        parts = {"kinetic": k1 - k0, "energy": e1 - e0, "latent": l1 - l0}
        if self.f_rand is not None:
            k2, e2, l2 = pi.energies(core, self._moved(s, self.f_rand, dt))
            parts.update(kinetic_random=k2 - k0, energy_random=e2 - e0, latent_random=l2 - l0)
        for name, v in parts.items():
            pi.book[name] = pi.book.get(name, 0.0) + w * v.double()
        pi.book["seconds"] = pi.book.get("seconds", 0.0) + dt * pi.ledger_every

    def __call__(self, x):
        f = self.f
        fq = f.get("q")
        if fq is not None:  # the law may dry a layer only as far as the water it holds (within a sub-step)
            fq = torch.maximum(fq, -x.q.clamp_min(0) * (self.n_steps / self.seconds))
        ft = self._get(f, "temp", self.zero)
        if self.pi.latent == "convert":  # the law's water change condenses / evaporates: c_p δT + L δq = 0
            ft = ft - (LATENT / CP_DRY) * fq
        t = self.cls(self._get(f, "zeta", self.zero), self._get(f, "div", self.zero), ft,
                     self.zero if fq is None else fq, f["ps"] / torch.exp(x.lnps))
        return t if self.extra is None else t + self.extra
