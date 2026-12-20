"""The fast score of a candidate for the equation's noise structure (design.md §62.16).

A world that holds the LLM equation leaves a one-day temperature residual e (scripts/discovery/noise_data.py). A
stationary noise, like the Π field's random force, can only give it a variance map that does not move with the weather.
A noise amplitude g(x) of the state does: the candidates g_j are scored by how well

    E[e²](day, layer, cell) = S²(layer, latitude) · [β₀ + Σ_j β_j r_j],   r_j = g_j(x)² / S², mean one,   β ≥ 0

describes the squared residuals, β by Gaussian maximum likelihood on the fit year. S² is the residual's own variance
map of the fit year (per layer and latitude band): a candidate gains only by saying on which DAYS and where inside a
band the error is large, not by redrawing the climatological map. The score is the gain of the mean negative log
likelihood on the held-out year over the stationary map alone, in milli-nats per point. No core run is needed: a
candidate costs a fraction of a second, so an LLM can be given the score, and where the variance is still unexplained,
as feedback, round after round. Only the survivors go to the ensemble forecasts (CRPS) of the 780 m world.
"""
from __future__ import annotations

import torch

from ncore.discovery import grammar as G

DAY = 86400.0
EQ_PARTS = {"EQ_OM": "g_om", "EQ_REST": "g_rest"}  # the equation's own two parts (the SPPT form of §62.15)
# The backscatter partner of the equation (§62.18): g = √(max(−T′·G, 0) · day), the square root of the temperature
# variance the equation removes at a point in a day. A drift that damps comes with the diffusion that returns what it
# took (Pope §12.3: 2σ²/T_L = C0·ε; §13.5.5 backscatter; the fluctuation–dissipation relation L C + C Lᵀ + Q = 0).
EQ_BACK = "EQ_BACK"
EQ_ALWAYS = (*EQ_PARTS, EQ_BACK)
FEEDBACK = ("omega_p", "q", "D", "Z", "Ta", "Tm", "Tz", "Pa", "T")


def strip_coefficient(node: G.Node) -> G.Node:
    """Mul(c, body) → body: the amplitude's size is the fit's β, not a coefficient of the expression."""
    while node.tok == "Mul" and node.kids[0].tok in ("c", "cz"):
        node = node.kids[1]
    return node


class NoiseFit:
    def __init__(self, data: dict, ops=None, n_bands: int = 16, gates: dict | None = None):
        self.sets = {"fit": data["fit"], "val": data["val"]}
        # the regimes' gates (§62.22; regimes.gate_fields: Gl land, Gt tropics, [V]): with them a candidate may be
        # an amplitude that acts in one regime, Mul(Gl, body), or a regime's own stationary noise (the gate alone)
        self.gates = {k: v.double() for k, v in (gates or {}).items()}
        self.ops = ops  # the core's Lap / Dl for candidates that use them (None: pointwise candidates only)
        if ops is None and "lap" in data:  # saved matrices (noise_data.py): no world has to be built
            self.ops = G.LapOp(data["lap"], data.get("dlam"))
        self.area = data["area"].double()
        band = ((torch.sin(data["lat"].double()) + 1) / 2 * n_bands).long().clamp(0, n_bands - 1)  # equal areas
        onehot = torch.nn.functional.one_hot(band, n_bands).double()  # [V, bands]
        wb = onehot * self.area[:, None]
        e2 = self.sets["fit"]["e"].double().square().mean(0)  # [L, V]
        self.S2 = ((e2 @ wb) / wb.sum(0)) @ onehot.T  # [L, V]: the stationary variance map of the fit year
        self.z2 = {k: d["e"].double().square() / self.S2 for k, d in self.sets.items()}
        self.w = self.area * self.area.shape[0]  # [V], mean one
        self.band, self.reg = band, {}
        for name, key in EQ_PARTS.items():
            self._store(name, {k: d[key].double() * DAY for k, d in self.sets.items()})
        # −T′·G: the rate at which the equation removes temperature variance (K²/s; negative where it creates it)
        rem = {k: -(d["Ta"].double() * (d["g_om"].double() + d["g_rest"].double())) for k, d in self.sets.items()}
        self._store(EQ_BACK, {k: (v.clamp_min(0.0) * DAY).sqrt() for k, v in rem.items()})
        e2 = self._mean(self.sets["fit"]["e"].double().square().mean((0, 1)))
        # the fluctuation–dissipation numbers of the fit year, K² in a day: what the equation removes where it damps
        # (gross), what it removes less what it creates (net), next to the squared one-day residual
        self.fdr = {"removed_gross": 2 * DAY * self._mean(rem["fit"].clamp_min(0.0).mean((0, 1))),
                    "removed_net": 2 * DAY * self._mean(rem["fit"].mean((0, 1))), "residual_e2": e2,
                    "anomaly_var": self._mean(self.sets["fit"]["Ta"].double().square().mean((0, 1)))}

    # ---- regressors
    def _mean(self, x: torch.Tensor) -> float:
        return float((x * self.w).mean())

    def _store(self, name: str, g: dict) -> bool:
        r = {k: v.square() / self.S2 for k, v in g.items()}
        norm = self._mean(r["fit"])
        if not all(bool(torch.isfinite(v).all()) for v in r.values()) or not norm > 0:
            return False
        self.reg[name] = {"fit": (r["fit"] / norm).float(), "val": (r["val"] / norm).float(), "norm": norm}
        return True

    def forget(self, keep):
        """Drop the stored regressors that are not in ``keep`` (a candidate is 14 MB; ``add`` computes it again)."""
        for k in [k for k in self.reg if k not in keep and k not in EQ_ALWAYS]:
            del self.reg[k]

    def ctx(self, split: str) -> dict:
        d = self.sets[split]
        return {**{k: d[k].double() for k in G.STATE}, "core": self.ops, **self.gates}

    def add_gated(self, name: str, gate: str) -> str | None:
        """The stored amplitude ``name`` acting in the regime of ``gate`` only (also for the equation's own parts,
        which are not expressions of the grammar). Returns the new regressor's name, None if it is empty."""
        new = f"Mul({gate}, {name})"
        if new in self.reg:
            return new
        if name not in self.reg and not self.add(name):
            return None
        g2 = self.gates[gate].square()
        r = {k: self.reg[name][k].double() * g2 for k in self.sets}
        norm = self._mean(r["fit"])
        if not norm > 0:
            return None
        self.reg[new] = {"fit": (r["fit"] / norm).float(), "val": (r["val"] / norm).float(),
                         "norm": norm * self.reg[name]["norm"]}
        return new

    def day_gain(self, fit: dict, split: str = "val") -> torch.Tensor:
        """[days]: the gain of ``fit`` over the stationary map alone on every day of ``split`` (milli-nats per point)."""
        z2 = self.z2[split]
        c0 = self._mean(self.z2["fit"])

        def nll(v):
            return 0.5 * ((torch.log(v) + z2 / v) * self.w).mean((1, 2))

        return 1000.0 * (nll(torch.full_like(z2, c0)) - nll(self.variance(split, fit)))

    def add(self, body: str) -> bool:
        """A candidate amplitude g(x) in the grammar's text form (no coefficient). False if it cannot be evaluated."""
        if body in self.reg:
            return True
        node = strip_coefficient(G.parse(G.from_text(body)))
        none = torch.zeros(0, dtype=torch.float64)
        try:
            g = {}
            for k in self.sets:
                c = self.ctx(k)
                g[k] = G.evaluate(node, c, none) * torch.ones_like(c["T"])
        except Exception:  # noqa: BLE001  (Lap / Dl without the core's operators, a domain error)
            return False
        return self._store(body, g)

    # ---- the fit
    def _nll(self, z2: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((torch.log(v) + z2 / v) * self.w).mean()

    def fit(self, names: list[str], iters: int = 60) -> dict:
        """β of the variance model with the regressors ``names`` and its gain over the stationary map alone."""
        R = {k: torch.stack([self.reg[n][k].double() for n in names], -1) if names else None for k in self.sets}
        raw = torch.zeros(len(names) + 1, dtype=torch.float64)
        raw[0], raw[1:] = 0.5413, -3.0  # softplus: β₀ = 1, β_j = 0.05
        raw.requires_grad_(True)

        def var(k, b):
            return b[0] + (R[k] @ b[1:] if names else 0.0)

        opt = torch.optim.LBFGS([raw], max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = self._nll(self.z2["fit"], var("fit", torch.nn.functional.softplus(raw)))
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            b = torch.nn.functional.softplus(raw)
            c0 = self._mean(self.z2["fit"])  # the stationary map's one free number
            out = {"names": list(names), "beta0": float(b[0]), "beta": [float(x) for x in b[1:]]}
            for k in self.sets:
                base = float(self._nll(self.z2[k], torch.full_like(self.z2[k], c0)))
                out[f"gain_{k}"] = 1000.0 * (base - float(self._nll(self.z2[k], var(k, b))))
            out["share"] = 1.0 - out["beta0"] / (out["beta0"] + sum(out["beta"]))  # variance the state-dependent part holds
            out["amp"] = [(b_j / self.reg[n]["norm"]) ** 0.5 for n, b_j in zip(names, out["beta"])]
        return out

    def variance(self, split: str, fit: dict) -> torch.Tensor:
        v = torch.full_like(self.z2[split], fit["beta0"])
        for n, b in zip(fit["names"], fit["beta"]):
            v = v + b * self.reg[n][split].double()
        return v

    def unexplained(self, fit: dict | None = None) -> dict:
        """Where the squared residual is still larger than the model's variance (fit year): the correlation of
        z²/v − 1 with the size of each state variable, and its mean by latitude belt and layer group."""
        z2 = self.z2["fit"]
        rho = z2 / (self.variance("fit", fit) if fit else torch.full_like(z2, self._mean(z2))) - 1
        d, w = self.sets["fit"], self.w.expand_as(z2)
        out = {"corr": {}, "belt": {}, "layers": {}}
        r0 = rho - (rho * w).sum() / w.sum()
        for k in FEEDBACK:
            x = d[k].double().expand_as(z2)
            x = x.abs() if k not in ("T", "q", "Tz") else x
            x0 = x - (x * w).sum() / w.sum()
            out["corr"][k if k in ("T", "q", "Tz") else f"|{k}|"] = float(
                (r0 * x0 * w).sum() / ((r0.square() * w).sum() * (x0.square() * w).sum()).sqrt())
        lat = torch.rad2deg(torch.asin(((self.band.double() + 0.5) / (int(self.band.max()) + 1) * 2 - 1)))
        for name, sel in (("tropics", lat.abs() < 20), ("mid-latitudes", (lat.abs() >= 20) & (lat.abs() < 60)),
                          ("polar", lat.abs() >= 60)):
            out["belt"][name] = float((rho[..., sel] * self.w[sel]).sum() / (self.w[sel].sum() * rho.shape[0] * rho.shape[1]))
        L = rho.shape[1]
        for name, sl in (("upper", slice(0, L // 3)), ("middle", slice(L // 3, 2 * L // 3)), ("lower", slice(2 * L // 3, L))):
            out["layers"][name] = float((rho[:, sl] * self.w).mean())
        if self.gates:  # by regime (§62.22): the same excess, weighted with each gate and with what it leaves out
            out["gates"] = {}
            low, n_low = slice(2 * L // 3, L), L - 2 * L // 3
            for g, (yes, no) in {"Gl": ("land", "sea"), "Gt": ("tropics", "extratropics")}.items():
                if g not in self.gates:
                    continue
                for name, wt in ((yes, self.gates[g]), (no, 1 - self.gates[g])):
                    ww = self.w * wt
                    out["gates"][name] = float((rho * ww).sum() / (ww.sum() * rho.shape[0] * L))
                    out["gates"][f"{name}, lower layers"] = float(
                        (rho[:, low] * ww).sum() / (ww.sum() * rho.shape[0] * n_low))
        return out


# Amplitudes the two textbooks suggest (design.md §62.17), written by hand: the loop's reference next to the LLM's own.
# Pope, Turbulent Flows: §13.5.5 an eddy viscosity comes with a white-noise backscatter, §12.3 the Langevin model's
# diffusion is C0·ε (the dissipation rate), §13.4 Smagorinsky's eddy viscosity ∝ the strain rate; Strogatz, Nonlinear
# Dynamics and Chaos §9.3: errors grow where the flow separates trajectories fastest (gradients, rotation, ascent).
TEXTBOOK = ("Lap(Ta)", "Sqrt(Add(Sq(D), Sq(Z)))", "Mul(Sqrt(Add(Sq(D), Sq(Z))), Ta)",
            "Mul(Sqrt(Add(Sq(D), Sq(Z))), Lap(Ta))", "Mul(T, omega_p)", "Mul(Tz, omega_p)", "Mul(q, omega_p)", "Dl(Ta)")
HINTS = ("Physics hints. Turbulence theory: a model that dissipates must also scatter energy back, and the noise is "
         "large where the dissipation is large (Langevin model: variance rate proportional to the dissipation rate), "
         "e.g. Lap(Ta) or the strain rate Sqrt(Add(Sq(D), Sq(Z))) times an anomaly. Chaos theory: forecast errors "
         "grow fastest where the flow is unstable: strong gradients, strong rotation Z, moist rising air (q, omega_p).")


# ---- the variance budget of DRIFT terms (design.md §62.19)
def neutral_part(g: torch.Tensor, ta: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """g [..., V] without its part proportional to the anomalies ta, per sample and layer (cell weights w, [V] or
    broadcastable to g; the layer means of both are left out first). The same projection as
    ``EquationIntegral.neutral`` with both signs: it is linear in g, so a regression on projected terms is a
    regression of projected sums."""
    wn = w / w.sum(-1, keepdim=True)
    g = g - (g * wn).sum(-1, keepdim=True)
    ta = ta - (ta * wn).sum(-1, keepdim=True)
    return g - (g * ta * wn).sum(-1, keepdim=True) / (ta * ta * wn).sum(-1, keepdim=True).clamp_min(1e-300) * ta


def drift_budget(nf: NoiseFit, bodies: list[str], ref: str = "e0", fields: dict | None = None) -> list[dict]:
    """What a candidate drift term buys and what it costs in variability, on the stored one-day residuals.

    A term g(x) with one coefficient per layer, fitted to the one-day residual ``ref`` of the world (K), lowers the
    mean squared residual by ``gain`` (K²) and changes the variance of the temperature anomalies T′ by
    ``var_rate`` = 2 c ⟨T′, g⟩ (K² in a day; negative: the term removes variability). ``neutral`` is the gain that
    is left when the part of g proportional to T′ is taken out (per day and layer, the projection the core applies
    with ``EquationIntegral.neutral``): a term whose gain was a shrinkage of the anomalies (the conditional mean of
    a squared loss) loses it, a term that moves or converts the anomalies keeps it. ``damping_share`` =
    1 − neutral / gain. The layer mean of every field is left out, as in the loss. ``fields``: terms already
    evaluated, {name: {"fit": g, "val": g}} (e.g. the parts of an attached equation). A body that cannot be
    evaluated (Lap / Dl without the core's operators) is skipped.
    """
    w = nf.w

    def am(x):
        return (x * w).mean(-1, keepdim=True)

    def ip(u, v):  # [L]: mean over days and cells
        return (u * v * w).mean((0, 2))

    base = {k: (d[ref].double() - am(d[ref].double()), d["Ta"].double() - am(d["Ta"].double()))
            for k, d in nf.sets.items()}
    none, rows = torch.zeros(0, dtype=torch.float64), []
    for body in [*bodies, *(fields or {})]:
        if fields and body in fields:
            g = {k: fields[body][k].double() for k in nf.sets}
        else:
            try:
                node = strip_coefficient(G.parse(G.from_text(body)))
                g = {}
                for k in nf.sets:
                    c = nf.ctx(k)
                    g[k] = G.evaluate(node, c, none) * torch.ones_like(c["T"])
            except Exception:  # noqa: BLE001
                continue
        part = {}
        for k in nf.sets:
            e, ta = base[k]
            part[k] = (e, ta, g[k] - am(g[k]), neutral_part(g[k], ta, w))
        e, ta, x, xn = part["fit"]
        if not bool(torch.isfinite(x).all()) or float(ip(x, x).max()) == 0.0:
            continue
        c = (ip(e, x) / ip(x, x).clamp_min(1e-300))[None, :, None]
        left = ip(xn, xn) > 1e-10 * ip(x, x)  # a term that IS the anomaly (a relaxation) leaves only rounding
        cn = torch.where(left, ip(e, xn) / ip(xn, xn).clamp_min(1e-300), torch.zeros_like(left, dtype=xn.dtype))[None, :, None]
        row = {"body": body, "e2": float(ip(e, e).mean()), "var_rate": float((2 * c[0, :, 0] * ip(ta, x)).mean())}
        for k in nf.sets:
            e, ta, x, xn = part[k]
            row[f"gain_{k}"] = float((ip(e, e) - ip(e - c * x, e - c * x)).mean())
            row[f"neutral_{k}"] = float((ip(e, e) - ip(e - cn * xn, e - cn * xn)).mean())
        row["damping_share"] = 1.0 - row["neutral_fit"] / row["gain_fit"] if row["gain_fit"] > 0 else float("nan")
        rows.append(row)
    return rows


def budget_text(rows: list[dict], top: int = 8) -> str:
    """The variance budget as feedback for the LLM that proposes drift terms (``piprompt.prompt(budget=...)``)."""
    rows = sorted(rows, key=lambda r: -r["gain_fit"])[:top]
    if not rows:
        return ""
    e2 = rows[0]["e2"]
    lines = ["Variance budget of terms tried so far (one-day error explained; share of that gain that is only a "
             "rescaling of the anomalies Ta; change of the variance of Ta in K^2 per day): " + "; ".join(
                 f"{r['body']} ({100 * r['gain_fit'] / e2:.1f}%, {100 * min(max(r['damping_share'], 0.0), 1.0):.0f}%, "
                 f"{r['var_rate']:+.2f})" for r in rows) + ".",
             "A term whose gain comes from rescaling the anomalies Ta (second number near 100%: a relaxation or a "
             "diffusion of Ta) is not counted: fitted to forecasts of several days such a term shrinks the anomalies, "
             "lowers the error a little and calms the flow's chaos instead of correcting the model. Propose terms "
             "that move, convert or create anomalies (their gain stays when the part proportional to Ta is removed)."]
    return "\n".join(lines)


# The format examples of the prompt. A small model copies them: the first run of the loop (12-20, Qwen3-0.6B without
# LoRA) had Mul(c, Mul(Ta, D)) here and "found" exactly that. They are therefore two weak amplitudes (0.2 and 0.5
# milli-nats), and the loop does not count a proposal that repeats one of them as the LLM's own.
EXAMPLES = ("Mul(c, Mul(q, omega_p))", "Mul(c, Sqrt(Add(Sq(D), Sq(Z))))")


def prompt(nf: NoiseFit, model: dict | None, elites: list[dict] | None = None, feedback: bool = True,
           hints: bool = False, core: str | None = None) -> str:
    """The task text for the LLM: what a noise amplitude is, what the residual's variance still follows (the
    feedback of the fit so far), the best candidates with their scores, and optionally the textbooks' hints.
    ``core``: the in-core check of the current structure as text (``ens_centre.py --feedback``: spread against the
    centre error by lead, activity by band), the part of the feedback only an ensemble through the core can give."""
    un = nf.unexplained(model)
    lines = [
        "Task: propose the noise amplitude g of a stochastic atmospheric model, dT = (equations) dt + g dW.",
        "The squared one-day temperature forecast error should be proportional to g squared: g must be large where "
        "and when the forecast error is large, and small where the forecast is reliable. Only the size of g counts.",
        "Variables: T (K), Ta = T minus its seasonal mean (K), q (kg/kg), omega_p = omega/p (1/s, rising air < 0), "
        "D = horizontal divergence (1/s), Z = relative vorticity (1/s), Tz = dT/dln p (K, static stability), "
        "Tm = column mean of Ta (K), Pa = surface-pressure anomaly, p (Pa), T0 = 273.15 K, p0 = 1e5 Pa, one = 1, "
        "c = free coefficient (any units).",
        "Operators: Add Sub Mul Div Neg Exp Log Tanh Sqrt Sq Lap (Laplacian on cells), Dl (d/dlongitude).",
    ]
    if nf.gates:  # §62.22: the regimes of the atmosphere as gates of the noise
        lines.append("Gates (between 0 and 1, no units): Gl = land fraction, Gt = 1 in the tropics and 0 poleward of "
                     "about 30 degrees. Mul(Gl, g) is a noise that acts over land only: the turbulence of the surface "
                     "layer over land, of the trade-wind sea and of the storm tracks is not the same, and the "
                     "amplitude may differ between such regimes.")
    if feedback:
        if model and model["names"]:
            lines.append("Noise structure so far: g² = " + " + ".join(
                f"{b:.2f}·[{n}]²" for n, b in zip(model["names"], model["beta"])) +
                f" + {model['beta0']:.2f} (state-independent). It holds {100 * model['share']:.0f}% of the variance.")
        lines.append("The error is still larger than the noise where these are large (correlation): " + ", ".join(
            f"{k} {v:+.2f}" for k, v in sorted(un["corr"].items(), key=lambda kv: -abs(kv[1]))) + ".")
        lines.append("Excess error by region: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in un["belt"].items()) +
                     "; by height: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in un["layers"].items()) + ".")
        if un.get("gates"):
            lines.append("Excess error by regime: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in un["gates"].items()) + ".")
        if core:
            lines.append(core.strip())
    if hints:
        lines.append(HINTS)
    if elites:
        lines.append("Best so far (gain on held-out days in milli-nats, size): " + "; ".join(
            f"{e['expr']} ({e['val']:.1f}, {e['size']})" for e in elites) + ". Propose a better or simpler amplitude.")
    lines.append("Examples of the answer format: " + " ; ".join(EXAMPLES))
    lines.append("Answer with the expression in nested call form only.\nAnswer: ")
    return "\n".join(lines)
