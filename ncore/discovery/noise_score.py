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
FEEDBACK = ("omega_p", "q", "D", "Z", "Ta", "Tm", "Tz", "Pa", "T")


def strip_coefficient(node: G.Node) -> G.Node:
    """Mul(c, body) → body: the amplitude's size is the fit's β, not a coefficient of the expression."""
    while node.tok == "Mul" and node.kids[0].tok in ("c", "cz"):
        node = node.kids[1]
    return node


class NoiseFit:
    def __init__(self, data: dict, ops=None, n_bands: int = 16):
        self.sets = {"fit": data["fit"], "val": data["val"]}
        self.ops = ops  # the core's Lap / Dl for candidates that use them (None: pointwise candidates only)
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

    # ---- regressors
    def _mean(self, x: torch.Tensor) -> float:
        return float((x * self.w).mean())

    def _store(self, name: str, g: dict) -> bool:
        r = {k: v.square() / self.S2 for k, v in g.items()}
        norm = self._mean(r["fit"])
        if not all(bool(torch.isfinite(v).all()) for v in r.values()) or not norm > 0:
            return False
        self.reg[name] = {"fit": r["fit"] / norm, "val": r["val"] / norm, "norm": norm}
        return True

    def ctx(self, split: str) -> dict:
        d = self.sets[split]
        return {**{k: d[k].double() for k in G.STATE}, "core": self.ops}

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
        R = {k: torch.stack([self.reg[n][k] for n in names], -1) if names else None for k in self.sets}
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
            v = v + b * self.reg[n][split]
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
        return out


def prompt(nf: NoiseFit, model: dict | None, elites: list[dict] | None = None, feedback: bool = True) -> str:
    """The task text for the LLM: what a noise amplitude is, what the residual's variance still follows (the
    feedback of the fit so far) and the best candidates with their scores."""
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
    if feedback:
        if model and model["names"]:
            lines.append("Noise structure so far: g² = " + " + ".join(
                f"{b:.2f}·[{n}]²" for n, b in zip(model["names"], model["beta"])) +
                f" + {model['beta0']:.2f} (state-independent). It holds {100 * model['share']:.0f}% of the variance.")
        lines.append("The error is still larger than the noise where these are large (correlation): " + ", ".join(
            f"{k} {v:+.2f}" for k, v in sorted(un["corr"].items(), key=lambda kv: -abs(kv[1]))) + ".")
        lines.append("Excess error by region: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in un["belt"].items()) +
                     "; by height: " + ", ".join(f"{k} {100 * v:+.0f}%" for k, v in un["layers"].items()) + ".")
    if elites:
        lines.append("Best so far (gain on held-out days in milli-nats, size): " + "; ".join(
            f"{e['expr']} ({e['val']:.1f}, {e['size']})" for e in elites) + ". Propose a better or simpler amplitude.")
    lines.append("Examples of the answer format: Mul(c, Mul(q, omega_p)) ; Mul(c, Sqrt(Add(Sq(D), Sq(Z)))) ; "
                 "Mul(c, Mul(Ta, D))")
    lines.append("Answer with the expression in nested call form only.\nAnswer: ")
    return "\n".join(lines)
