"""The LLM's equation inside the core, integrated by an integral structure that knows the equation (design.md §62).

Order of the structure (감자, 12-20): the LLM forms new physics as an equation G(x; c) = Σ_k c_k(σ) g_k(x); the
equation is discretised on the two icosahedral manifolds (every g_k lives on A's cells and is evaluated at every stage of
the core's sub-steps, like κTω/p); the integral PINN then learns the integral structure of the core THAT CONTAINS G.
Three things follow, and this module holds them:

  coefficients   c_k(σ) are parameters of the differentiable core: they are fitted by the one-day integral residual
                 through the core (the inner, continuous level of a bilevel search whose outer, discrete level is the
                 LLM: Ma et al. ICML 2024, arXiv:2405.09783), not by a least-squares fit to a tendency outside it.
  transfer       each term passes its own one-day integral operator before it enters the tendency,
                 t_k ← t_k + Re Σ_nm (h⁽ᵏ⁾_nm − 1) ⟨t_k, Y_nm⟩ Y_nm, the SO(2) × Z₂ transfer of §58 that the Π forcing
                 has: the phase moves the term so that what the flow carries over the day lands where the term meant
                 it, the modulus makes up for what the core damps.
  recognition    h⁽ᵏ⁾ is one network of (n, m, parity) AND of a descriptor e_k of the term's expression tree (which
                 fields, which operators, differential order, polynomial degree): the integral structure is a function
                 of the equation's structure (the equation as a condition of the operator: PDEformer's computational
                 graph, arXiv:2402.12652; Unisolver's embedded equation symbols, arXiv:2405.17527). ``embed`` replaces
                 the hand-made descriptor by any vector per term (an LLM's embedding of the term's text).
                 ``cond="comp"``: the transfer is COMPOSED as the term is, log h⁽ᵏ⁾ = U_0 + Σ_j e_kj U_j, one
                 spectral response U_j(n, m) per operator and field of the grammar (the transfer of ∂λ, of Δ, of ω/p,
                 of q …), so a term's integral structure is the product of its building blocks' and a term never seen
                 gets its transfer from its parts. (The MLP form "struct" was found to give every term nearly the
                 same transfer, §62.9: the descriptor entered only through one hidden layer. Spectral weights
                 generated from an encoding of the PDE's terms: Zhu, Raccuglia & Brenner 2025, arXiv:2511.09729; a
                 hypernetwork over the terms of a residual: arXiv:2609.19915.)

The transfer has to respect what kind of term it acts on (§62.11). A term f(x)·ω/p is a reactive coupling: it changes
the static stability, hence the speed of the gravity waves, and feeds no energy into them as long as the heating stays
proportional to the local ω. A spectral transfer of the PRODUCT f·ω/p breaks that: it moves and phase-shifts the
heating against the vertical motion, which is how heating makes gravity waves grow (wave-CISK; the unstable coupled
modes of Brenowitz et al. 2020), and two of twenty forecasts blew up on their third day. So for these terms the
transfer acts on the FACTOR, S[c_k f_k]·ω/p (``om_mode = "factor"``): the integral structure reshapes the field of the
stability change and the term stays a stability change.

A term that the LLM writes is not safe to integrate just because it has the right units (§62.7). Three guards are part
of the structure, none of them a penalty: the coefficient of a term has ONE scale for the whole column (a per-layer
scale turns "order one" into a 4.6-fold vertical advection where the term happens to be small); the terms of the form
f(x)·ω/p together are a change δΓ of the static stability Γ = κT − ∂T/∂ln p of the temperature equation and are
bounded pointwise, after their transfer, to −β₋Γ ≤ δΓ ≤ β₊Γ (latent heating lowers the stability eddies feel but never to zero, O'Gorman 2011
JAS; the explicit residual of a semi-implicit scheme is stable only while the real stability stays below about twice
the reference's, Simmons–Hoskins–Burridge 1978 MWR); and a coefficient whose sign makes the term ill-posed
(anti-diffusion) is kept on the admissible side by projection (``sign``).
"""
from __future__ import annotations

import torch
from torch import nn

from ncore.discovery import grammar as G
from ncore.dynamics.primitive import KAPPA
from ncore.stochastic import rng

DESC_TOKENS = tuple(t for t in G.VOCAB if t not in G.FREE)


def split_terms(node: G.Node) -> list[G.Node]:
    """Σ_k coef_k · body_k → [body_k]. The formula must be a sum of products of one free coefficient and a body
    without coefficients (linear in its coefficients, as every formula of experiment II is)."""
    if node.tok in ("Add", "Sub"):
        return split_terms(node.kids[0]) + split_terms(node.kids[1])
    if node.tok == "Neg":
        return split_terms(node.kids[0])
    if node.tok == "Mul":
        for i in (0, 1):
            body = node.kids[1 - i]
            if node.kids[i].tok in G.FREE and not any(t in G.FREE for t in G.tokens_of(body)):
                return [body]
    raise ValueError(f"not a sum of coefficient × body terms: {G.to_text(node)}")


def _depth(n: G.Node) -> int:
    return 1 + max((_depth(k) for k in n.kids), default=0)


def descriptor(body: G.Node) -> torch.Tensor:
    """The structure of a term as a vector: how often each operator and field occurs in its expression tree, its
    differential order (Dl counts 1, Lap 2), its polynomial degree in the state and the depth of the tree."""
    toks = G.tokens_of(body)
    order = toks.count("Dl") + 2 * toks.count("Lap")
    degree = sum(t in G.STATE for t in toks)
    v = [toks.count(t) for t in DESC_TOKENS] + [order, degree, _depth(body)]
    return torch.tensor(v, dtype=torch.float64) / 3.0


def omega_factor(body: G.Node) -> bool:
    """Whether the term is f(x)·ω/p with f free of ω: its only ω leaf is reached through products and signs alone.
    Such terms add f to the static stability Γ of the temperature equation, (κT − ∂T/∂ln p + Σ c f)·ω/p."""
    if body.tok == "omega_p":
        return True
    if body.tok == "Neg":
        return omega_factor(body.kids[0])
    if body.tok == "Mul":
        has = ["omega_p" in G.tokens_of(k) for k in body.kids]
        if has[0] != has[1]:
            return omega_factor(body.kids[has.index(True)])
    return False


def wellposed_sign(body: G.Node) -> int:
    """+1 / −1 when only a non-negative / non-positive coefficient leaves the term well-posed, 0 when there is no such
    rule. An even number of horizontal derivatives of the temperature itself is a (hyper)diffusion: its symbol
    (−n(n+1)/a²)ʲ (Lap) or −m² (two Dl) must damp the smallest scales the mesh carries, not grow them at a rate that
    rises with the resolution (anti-diffusion: no solution continuous in its data)."""
    n_lap = n_dl = 0
    n = body
    while n.tok == "Mul" and (n.kids[0].tok in G.GATES or n.kids[1].tok in G.GATES):
        n = n.kids[1] if n.kids[0].tok in G.GATES else n.kids[0]  # a gate (≥ 0) in front leaves the rule as it is
    while n.tok in ("Lap", "Dl"):
        n_lap, n_dl = n_lap + (n.tok == "Lap"), n_dl + (n.tok == "Dl")
        n = n.kids[0]
    if n.tok not in ("T", "Ta") or n_lap + n_dl == 0 or n_dl % 2:
        return 0
    return 1 if (n_lap + n_dl // 2) % 2 else -1


def q_saturation(T: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Saturation specific humidity (kg/kg) over water from Bolton's (1980) formula; T in K, p in Pa."""
    es = 611.2 * torch.exp(17.67 * (T - 273.15) / (T - 29.65))
    return 0.622 * es / (p - 0.378 * es).clamp_min(1.0)


class EquationIntegral(nn.Module):
    """G(x) = Σ_k S_θ(e_k)[c_k(σ) g_k(x)] in K/s on A's cells, with c and θ trainable through the core.

    ``target``: the PiTarget of the world (its feature definitions and the Y_nm matrices of its Π field's transfer).
    ``term_scale`` [K, L]: rms of g_k per layer; ``t_scale`` [L]: the size of a temperature forcing (K/s), so that the
    trainable ``a`` = c · term_scale / t_scale is of order one. ``cond``: "struct" (the transfer network reads the
    term's descriptor), "comp" (the transfer is the sum over the descriptor's entries of one spectral response each),
    "shared" (one transfer for every term: the network does not see the equation) or "none" (h = 1: the term enters
    as a plain tendency, the 12-19 structure).

    ``vbasis`` J > 0: c_k(σ) = Σ_j θ_kj B_j(layer) with J piecewise-linear B-splines over the layers instead of one free
    value per layer (a smooth vertical profile; coefficients that vary in space as a basis expansion, He et al.'s
    GP-IDENT, with a term's whole profile as one group, Rudy et al. 2019). ``center``: the mean of log|h⁽ᵏ⁾| over the
    harmonics is removed, because the size of a term belongs to its coefficient (h and c are otherwise only fixed up to
    a common factor). ``zero_mean``: the area mean of G over each layer is removed, so the equation moves heat inside
    a layer but makes none: the one-day loss does not see the global mean (ℓ = 0 is left out, as for the Π field, which
    cannot change it), and without this constraint the fitted terms cooled the 500 hPa mean by 1 K in three days
    (§62.6; a conservation law built into the architecture rather than asked of the loss, Beucler et al. 2021 PRL).

    ``gamma_clamp`` (β₋, β₊): the ω-proportional terms' summed change of the static stability is held inside
    [−β₋Γ⁺, β₊Γ⁺] at every cell and stage, after the transfer (None: no bound). ``sign`` [K]: +1 / −1 keeps a term's coefficient profile
    non-negative / non-positive (``project`` after every optimiser step), 0 leaves it free."""

    def __init__(self, target, bodies: list[str], term_scale: torch.Tensor, t_scale: torch.Tensor,
                 cond: str = "struct", hidden: int = 32, cap_n: int = 13, embed: torch.Tensor | None = None,
                 vbasis: int = 0, center: bool = True, zero_mean: bool = True,
                 gamma_clamp: tuple[float, float] | None = (0.75, 1.0), sign: list[int] | None = None,
                 om_mode: str = "factor", q_cap: bool = True):
        super().__init__()
        object.__setattr__(self, "target", target)  # not a submodule: the world is not saved with the equation
        self.bodies = list(bodies)
        self.nodes = [G.parse(G.from_text(b)) for b in self.bodies]
        self.cond, self.cap_n, self.center, self.zero_mean = cond, cap_n, center, zero_mean
        self.gamma_clamp = None if gamma_clamp is None else (float(gamma_clamp[0]), float(gamma_clamp[1]))
        self.om_mode = om_mode  # "factor": S[c f]·ω/p for the terms f·ω/p; "product": S[c f ω/p] (runs before §62.11)
        self.q_cap = bool(q_cap)  # the moisture the terms see is at most the saturation value (§62.12)
        # §62.18: None, or "damping": the part of the equation's tendency that only shrinks the layer's temperature
        # anomaly (−d·T′, d = −⟨G, T′⟩/⟨T′, T′⟩ > 0 per layer) is taken out: what is left moves, converts and creates
        # anomalies but does not calm them. ``damping`` keeps the d (1/s per layer) of the last call.
        self.neutral, self.damping = None, None
        # §62.21: the regime gates the terms carry. A gated term could be the relaxation of one regime's anomalies (the
        # layer-wide rule above does not see it), so with gates the damping rate is d(x) = Σ_s d_s b_s(x) over the
        # gate products b_s and is taken out regime by regime.
        self.gate_names = tuple(g for g in G.GATES if any(g in G.tokens_of(n) for n in self.nodes))
        self.clamped = 0.0  # share of cells where the static-stability bound was active at the last call (diagnostic)
        self.noise = None  # the equation's noise structure (§62.15): see ``set_noise``
        self.acc = None  # {"n", "om", "rest"}: sums of the two parts of the tendency over the calls (noise data, §62.16)
        self._xi = None  # the random patterns of the members now [B, 2 + J, 1 or L, V]
        K, L = len(self.nodes), term_scale.shape[-1]
        core = getattr(target, "core", None)
        mass = (torch.as_tensor(core.ops.mass) if core is not None else torch.ones(target.pi.tr_w_re.shape[0])).double()
        self.register_buffer("area", mass / mass.sum())  # [V] cell areas of A, summing to one
        self.register_buffer("om", torch.tensor([omega_factor(n) for n in self.nodes]))
        self.register_buffer("sign", torch.tensor([0] * K if sign is None else list(sign), dtype=torch.float64))
        J = vbasis if 0 < vbasis < L else L
        x = torch.arange(L, dtype=torch.float64)[:, None] * (J - 1) / max(L - 1, 1)  # layer → knot coordinate
        self.register_buffer("vb", (1 - (x - torch.arange(J, dtype=torch.float64)[None]).abs()).clamp_min(0.0))  # [L, J]
        self.theta = nn.Parameter(torch.zeros(K, J, dtype=torch.float64))
        self.register_buffer("term_scale", term_scale.double())
        self.register_buffer("t_scale", t_scale.double())
        desc = torch.stack([descriptor(n) for n in self.nodes]) if embed is None else embed.double()
        if cond == "shared":
            desc = torch.zeros_like(desc)
        self.register_buffer("desc", desc)
        nm = torch.as_tensor(target.pi.transfer["nm"]).long()
        n, m = nm[:, 0].double(), nm[:, 1].double()
        n_max = float(n.max())
        self.register_buffer("nm", nm)
        self.register_buffer("feats", torch.stack([n / n_max, m / n_max, m / n.clamp_min(1),
                                                   ((nm[:, 0] - nm[:, 1]) % 2).double(),
                                                   torch.sqrt(n * (n + 1)) / n_max], -1))
        self.L = L
        if cond != "none":
            n_in = self.feats.shape[1] + (0 if cond == "comp" else desc.shape[1])
            n_out = 2 * L * (desc.shape[1] + 1 if cond == "comp" else 1)
            self.h_net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(),
                                       nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out)).double()
            nn.init.zeros_(self.h_net[-1].weight)
            nn.init.zeros_(self.h_net[-1].bias)
        # the device of the world it is attached to (design.md §64)
        self.to(core.dsigma.device if core is not None else target.pi.tr_w_re.device)

    @property
    def a(self) -> torch.Tensor:
        """The normalised coefficients per layer [K, L] (order one): θ on the vertical basis."""
        return self.theta @ self.vb.T

    def coef(self) -> torch.Tensor:
        """c_k(σ) [K, L] in the units each term needs."""
        return self.a * self.t_scale[None] / self.term_scale

    def set_a(self, a: torch.Tensor):
        """Normalised per-layer coefficients [K, L] → θ (least squares on the vertical basis; exact when J = L)."""
        with torch.no_grad():
            self.theta.copy_(torch.linalg.lstsq(self.vb, a.double().T).solution.T)

    def set_coef(self, c: torch.Tensor):
        self.set_a(c.double().to(self.theta.device).view(self.theta.shape[0], -1) * self.term_scale
                   / self.t_scale[None])

    def param_groups(self, train, lr: float, lr_coef: float) -> list[dict]:
        """What a run trains of the equation: ``coef`` its coefficients, ``transfer`` its own integral structure only
        (the terms' transfer network: the equation stays exactly as the stage before left it, step 1.5 of §62.14),
        ``eq`` both. An equation with ``cond="none"`` has no transfer to train."""
        groups = []
        if "eq" in train or "coef" in train:
            groups.append({"params": [self.theta], "lr": lr_coef})
        if self.cond != "none" and ("eq" in train or "transfer" in train):
            groups.append({"params": list(self.h_net.parameters()), "lr": lr})
        return groups

    # ---- the noise structure of the equation (§62.15)
    def set_noise(self, alpha_om: float = 0.0, alpha_rest: float = 0.0, members: int = 1, tau_days: float = 3.0,
                  n_c: int = 8, clip: float = 2.0, seed: int = 0, extra: list | None = None,
                  keep_sign: bool = True, backscatter: float = 0.0, cap_k_day: float = 5.0,
                  fields: str | dict | torch.Tensor | None = None, rho_v: float = 1.0,
                  fields_n_c: list | None = None, fields_rho_v: list | None = None,
                  spectrum: list | None = None, fields_spectrum: list | None = None):
        """The equation's own noise: its tendency is not only a drift. In an ensemble world

            G̃ = (1 + α_Γ ξ_Γ) · δΓ(x) · ω/p + (1 + α₀ ξ₀) · G₀(x)

        with δΓ the bounded change of the static stability the ω-proportional terms make and G₀ the other terms: the
        noise amplitude is a formula of the state, g(x) = α_Γ δΓ(x) ω/p (large where moist air rises, nothing where
        the equation says nothing), the form of the stochastically perturbed parametrisation tendencies (Buizza et
        al. 1999; Leutbecher et al. 2017). ξ: smooth patterns of unit variance (degrees ≲ ``n_c``), the same in all
        layers, an AR(1) chain over the days with the lifetime ``tau_days``, cut at ±``clip`` (so 1 + αξ keeps its
        sign for α ≤ 1/clip) and centred over the ``members`` adjacent members of an initial state, so the members'
        mean equation is the equation. δΓ is held inside the static-stability bound again after the noise.

        ``extra``: [(body, amp), …], further amplitudes g_j(x) in the grammar's text form, the ones the feedback
        loop of §62.16 selects: each adds amp_j · |g_j(x)| · ξ_j / day to the tendency with a pattern of its own (the
        sum of these and of the backscatter held within ±``cap_k_day`` K/day)
        (amp_j from the variance fit: amp_j·|g_j| is the standard deviation in K it gives the temperature in a day).

        ``backscatter`` a_b (§62.18): the partner of the equation's damping. Where the equation removes temperature
        variance, D = max(−T′·G, 0) K²/s, the tendency gets a_b · √(D · day) · ξ_b / day: what the drift takes from
        the anomalies comes back as a noise of the same place and size (Pope §12.3, §13.5.5; the stochastic
        backscatter of Shutts 2005). a_b² / 2 is the backscatter ratio: the part of the removed variance returned
        (1 = the fluctuation–dissipation relation of a linear system, white in time).

        ``fields`` (§62.22): the regimes' own stationary noise, [J, L, V] standard deviations in K per day (or a .pt
        file / dict with "fields"), e.g. √(β_r · S² · gate) in one layer band from scripts/discovery/regime_noise.py.
        Each field adds field_j · ξ_j / day with a pattern of its own: the noise of the surface layers over land is
        not the noise of the free troposphere over the sea, and no amplitude of the state says so.

        The correlation structure of the patterns (§62.22, weakness 17). ``n_c`` sets the horizontal scale: the
        power exp(−2n(n+1)/(n_c(n_c+1))) is a Gaussian correlation of length a·2/√(n_c(n_c+1)) (n_c = 8: 1500 km,
        25: 500 km). ``rho_v`` is the correlation of a pattern between adjacent layers, an AR(1) chain over the
        layers (1 = the same pattern in all layers, the SPPT assumption and the behaviour before). The one-day
        residual itself is correlated over 460–760 km and 0.1–0.8 between adjacent layers, by regime, so the
        regimes' fields can carry their own: ``fields_n_c``, ``fields_rho_v`` (lists of J, or the keys "n_c",
        "rho_v" of the fields' file).

        One length is one Gaussian spectrum, and the residual's spectrum is wider than any (weakness 18: with the
        length of the mesh-neighbour correlation the pattern had 14 % of its variance at degrees 1–5 where the
        residual has 24 %, and did less in the core than the 1500 km pattern). ``spectrum`` gives the patterns the
        power per degree that was measured (a list from degree 0 on; the degrees it does not name get none), and
        ``fields_spectrum`` (J lists, or the key "spectrum" of the fields' file) one per field of a regime. Where
        given they replace ``n_c``."""
        extra = [(G.parse(G.from_text(b)), float(amp)) for b, amp in (extra or [])]
        if isinstance(fields, str):
            fields = torch.load(fields, weights_only=False)
        if isinstance(fields, dict):
            fields_n_c = fields.get("n_c") if fields_n_c is None else fields_n_c
            fields_rho_v = fields.get("rho_v") if fields_rho_v is None else fields_rho_v
            fields_spectrum = fields.get("spectrum") if fields_spectrum is None else fields_spectrum
            fields = fields["fields"]
        if fields is not None:
            fields = torch.as_tensor(fields).double()
            fields = fields[None] if fields.dim() == 2 else fields
            if fields.shape[0] == 0:
                fields = None
        if alpha_om == 0.0 and alpha_rest == 0.0 and not extra and backscatter == 0.0 and fields is None:
            self.noise, self._xi = None, None
            return
        n = self.nm[:, 0].double()

        def weight(nc):
            return torch.exp(-n * (n + 1) / (float(nc) * (float(nc) + 1.0))).masked_fill(n == 0, 0.0)

        def weight_of(power):
            """The weights with which a pattern has the power ``power[n]`` at degree n: a coefficient of unit
            variance gives the field the variance ⟨|Y_k|²⟩ (twice over for m > 0, which stands for ±m)."""
            p = torch.as_tensor(power, dtype=torch.float64).clamp_min(0.0)
            pi, deg = self.target.pi, self.nm[:, 0].long()
            unit = ((pi.tr_y_re.double().square() + pi.tr_y_im.double().square()) * self.area).sum(-1)  # [K]
            per_degree = torch.zeros(int(deg.max()) + 1, dtype=torch.float64).index_add_(0, deg, unit)
            want = torch.where(deg < len(p), p[deg.clamp_max(len(p) - 1)], torch.zeros_like(unit))
            return (want / per_degree[deg].clamp_min(1e-30)).sqrt().masked_fill(deg == 0, 0.0)

        w = weight(n_c) if spectrum is None else weight_of(spectrum)
        J = 0 if fields is None else fields.shape[0]
        if fields is not None and fields_spectrum is not None:
            assert len(fields_spectrum) == J, "one spectrum per field"
            w_f = torch.stack([weight_of(p) for p in fields_spectrum])  # [J, K]
        elif fields is None or fields_n_c is None:
            w_f = None
        else:
            assert len(fields_n_c) == J, "one n_c per field"
            w_f = torch.stack([weight(c) for c in fields_n_c])  # [J, K]
        if fields is None or fields_rho_v is None:
            rv_f = None
        else:
            assert len(fields_rho_v) == J, "one rho_v per field"
            rv_f = torch.as_tensor(fields_rho_v, dtype=torch.float64).clamp(0.0, 1.0)
        self.noise = {"alpha_om": float(alpha_om), "alpha_rest": float(alpha_rest), "members": int(members),
                      "tau_days": float(tau_days), "n_c": float(n_c), "clip": float(clip), "w": w, "seed": int(seed),
                      "extra": extra, "keep_sign": bool(keep_sign), "backscatter": float(backscatter),
                      "cap_k_day": float(cap_k_day), "fields": fields, "rho_v": min(max(float(rho_v), 0.0), 1.0),
                      "w_fields": w_f, "rho_v_fields": rv_f, "spectrum": spectrum is not None}
        dev = self.area.device  # the patterns' weights and fields where the world is (design.md §64)
        self.noise = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in self.noise.items()}
        self.noise_gen = torch.Generator().manual_seed(int(seed))  # CPU: the draws are moved (ncore.stochastic.rng)
        self._xi = None

    def _pattern(self, batch: int) -> torch.Tensor:
        """Smooth patterns [batch, 2 + J, 1 or L, V] (the equation's two parts and the J further amplitudes) without
        an area mean, centred over the members of an initial state and of unit variance on the average of those
        members (one factor per initial state keeps them centred). With a vertical correlation below one (``rho_v``,
        ``fields_rho_v``) or a scale of their own for the fields, the patterns have the layers' axis: an AR(1) chain
        over the layers, each pattern with its own horizontal weight."""
        pi, nz = self.target.pi, self.noise
        dt, n = pi.tr_y_re.dtype, 2 + len(nz["extra"]) + (1 if nz.get("backscatter") else 0)
        J = 0 if nz.get("fields") is None else nz["fields"].shape[0]
        n += J  # the regimes' fields come last
        M = nz["members"] if nz["members"] > 1 and batch % nz["members"] == 0 else 1
        rv, w_f, rv_f = nz.get("rho_v", 1.0), nz.get("w_fields"), nz.get("rho_v_fields")
        if rv >= 1.0 and w_f is None and rv_f is None:  # one pattern for all layers (the draw as it was before)
            dev = pi.tr_y_re.device  # drawn where the generator is, then moved (ncore.stochastic.rng)
            zr = rng.randn(batch, n, self.nm.shape[0], generator=self.noise_gen, dtype=torch.float64, device=dev) * nz["w"].to(dev)
            zi = rng.randn(batch, n, self.nm.shape[0], generator=self.noise_gen, dtype=torch.float64, device=dev) * nz["w"].to(dev)
            x = (zr.to(dt) @ pi.tr_y_re - zi.to(dt) @ pi.tr_y_im).double()  # [batch, n, V]
            x = x - (x * self.area).sum(-1, keepdim=True)
            x = x.view(batch // M, M, n, -1)
            if M > 1:
                x = x - x.mean(1, keepdim=True)
            var = (x.square() * self.area).sum(-1, keepdim=True).mean(1, keepdim=True)
            return (x / var.sqrt().clamp_min(1e-30)).view(batch, n, 1, -1)
        L = self.vb.shape[0]
        W = nz["w"][None].repeat(n, 1)  # [n, K]: the horizontal weight of every pattern
        rho = torch.full((n,), float(rv), dtype=torch.float64)
        if J and w_f is not None:
            W[n - J:] = w_f
        if J and rv_f is not None:
            rho[n - J:] = rv_f
        shape = (batch, n, L, self.nm.shape[0])
        dev = pi.tr_y_re.device
        W, rho = W.to(dev), rho.to(dev)
        zr = rng.randn(shape, generator=self.noise_gen, dtype=torch.float64, device=dev) * W[None, :, None, :]
        zi = rng.randn(shape, generator=self.noise_gen, dtype=torch.float64, device=dev) * W[None, :, None, :]
        e = (zr.to(dt) @ pi.tr_y_re - zi.to(dt) @ pi.tr_y_im).double()  # [batch, n, L, V], independent by layer
        e = e - (e * self.area).sum(-1, keepdim=True)
        r, q = rho[None, :, None], (1 - rho * rho).sqrt()[None, :, None]
        x = [e[:, :, 0]]
        for k in range(1, L):  # ξ_k = ρ ξ_{k−1} + √(1 − ρ²) η_k: the same variance in every layer
            x.append(r * x[-1] + q * e[:, :, k])
        x = torch.stack(x, 2).view(batch // M, M, n, L, -1)
        if M > 1:
            x = x - x.mean(1, keepdim=True)
        var = (x.square() * self.area).sum(-1, keepdim=True).mean((1, 3), keepdim=True)
        return (x / var.sqrt().clamp_min(1e-30)).view(batch, n, L, -1)

    def advance_noise(self, batch: int, days: float = 1.0, restart: bool = False):
        """The patterns one step of ``days`` on (``restart``: a new draw from the stationary chain)."""
        if self.noise is None:
            return
        new = self._pattern(batch)
        if restart or self._xi is None or self._xi.shape[0] != batch:
            self._xi = new
        else:
            rho = float(torch.exp(torch.tensor(-days / self.noise["tau_days"])))
            self._xi = rho * self._xi + (1 - rho * rho) ** 0.5 * new

    def _factors(self, like: torch.Tensor):
        """(1 + α_Γ ξ_Γ, 1 + α₀ ξ₀) for the batch of ``like``, or (None, None) without noise or outside a run of
        members (e.g. the one deterministic forecast of a warm start)."""
        if self.noise is None or self._xi is None or self._xi.shape[0] != like.shape[0]:
            return None, None
        xi = self._xi.clamp(-self.noise["clip"], self.noise["clip"]).to(like.dtype)
        f_om, f_rest = 1 + self.noise["alpha_om"] * xi[:, 0], 1 + self.noise["alpha_rest"] * xi[:, 1]
        if self.noise["keep_sign"]:  # as SPPT: the perturbed tendency keeps the sign of the equation's, 0 … 2 times
            f_om, f_rest = f_om.clamp(0.0, 2.0), f_rest.clamp(0.0, 2.0)
        return f_om, f_rest

    def extra_noise(self, f: dict, like: torch.Tensor):
        """Σ_j amp_j g_j(x) ξ_j / day [B, L, V] of the further amplitudes, plus the backscatter partner of the
        equation's own tendency ``like`` (a_b √(max(−T′·G, 0) · day) ξ_b / day), or None."""
        nz = self.noise
        if nz is None or self._xi is None or self._xi.shape[0] != like.shape[0]:
            return None
        if not nz["extra"] and not nz.get("backscatter") and nz.get("fields") is None:
            return None
        xi = self._xi.clamp(-nz["clip"], nz["clip"]).to(like.dtype)
        none = torch.zeros(0, dtype=torch.float64)
        # |g_j|: only the size of an amplitude is fitted, and a signed g·ξ would be a drift of random sign (with
        # g = ∇²T′ a diffusion that turns into an anti-diffusion whenever ξ < 0)
        out = sum((amp / 86400.0) * (G.evaluate(node, f, none) * torch.ones_like(f["T"])).abs().to(like.dtype)
                  * xi[:, 2 + j] for j, (node, amp) in enumerate(nz["extra"]))
        if nz.get("backscatter"):
            removed = (-(f["Ta"].to(like.dtype) * like.detach())).clamp_min(0.0)  # K²/s
            out = out + nz["backscatter"] * (removed / 86400.0).sqrt() * xi[:, 2 + len(nz["extra"])]
        if nz.get("fields") is not None:
            j0 = 2 + len(nz["extra"]) + (1 if nz.get("backscatter") else 0)
            fl = nz["fields"].to(like.dtype) / 86400.0  # [J, L, V]
            out = out + (fl[None] * xi[:, j0:j0 + fl.shape[0]]).sum(1)  # ξ: [B, J, 1, V]
        cap = nz.get("cap_k_day", 5.0) / 86400.0  # no noise tendency beyond a few one-day errors per day
        return out.clamp(-cap, cap)

    def parts(self) -> torch.Tensor:
        """[K, D + 1]: a one (the part every term shares) and the term's descriptor."""
        return torch.cat([torch.ones_like(self.desc[:, :1]), self.desc], 1)

    def responses(self) -> torch.Tensor:
        """cond = "comp": U [Kh, D + 1, 2L], the spectral response (log modulus and phase per layer) of the shared
        part and of every entry of the descriptor."""
        return self.h_net(self.feats).view(self.feats.shape[0], self.desc.shape[1] + 1, 2 * self.L)

    def transfer(self):
        """(h⁽ᵏ⁾ − 1) as real and imaginary parts [K, L, Kh]; ℓ = 0 untouched; |h| ≤ 1 from degree ``cap_n`` up (the
        learned integral structure may damp but never amplify a small-scale forcing, §59.10)."""
        K, Kh = self.desc.shape[0], self.feats.shape[0]
        if self.cond == "comp":
            out = torch.einsum("kd,hdl->klh", self.parts(), self.responses())
        else:
            x = torch.cat([self.feats[None].expand(K, Kh, -1), self.desc[:, None].expand(K, Kh, -1)], -1)
            out = self.h_net(x).permute(0, 2, 1)  # [K, 2L, Kh]
        loga, phi = out[:, :self.L], out[:, self.L:]
        if self.center:
            loga = loga - loga[..., self.nm[:, 0] > 0].mean(-1, keepdim=True)
        if self.cap_n > 0:
            loga = torch.where((self.nm[:, 0] >= self.cap_n)[None, None, :], loga.clamp(max=0.0), loga)
        mod = loga.exp()
        n0 = (self.nm[:, 0] == 0)[None, None, :]
        return (mod * torch.cos(phi) - 1).masked_fill(n0, 0.0), (mod * torch.sin(phi)).masked_fill(n0, 0.0)

    @torch.no_grad()
    def project(self):
        """θ back onto the admissible side of every sign-constrained term (the basis functions are non-negative, so
        the sign of θ is the sign of the profile)."""
        s = self.sign[:, None]
        th = self.theta
        th.copy_(torch.where(s > 0, th.clamp_min(0.0), torch.where(s < 0, th.clamp_max(0.0), th)))

    def bound(self, g_om: torch.Tensor, f: dict) -> torch.Tensor:
        """The ω-proportional terms' summed tendency [B, L, V] held between −β₋Γ⁺·ω/p and +β₊Γ⁺·ω/p,
        Γ⁺ = max(κT − ∂T/∂ln p, 0): whatever the coefficients and the transfer do, the static stability the flow
        feels stays inside [(1 − β₋)Γ, (1 + β₊)Γ]. The bound acts on what enters the tendency, after the transfer: a
        bound before it was not enough (the transfer raised the large scales by 1.2 and one of twelve three-day
        forecasts blew up on its third day, §62.10)."""
        w = f["omega_p"].to(g_om.dtype)
        gam = (KAPPA * f["T"] - f["Tz"]).clamp_min(0.0).to(g_om.dtype)
        a, b = -self.gamma_clamp[0] * gam * w, self.gamma_clamp[1] * gam * w
        out = torch.maximum(torch.minimum(g_om, torch.maximum(a, b)), torch.minimum(a, b))
        self.clamped = float((out.detach() != g_om.detach()).double().mean())
        return out

    def features(self, ctx: dict, doy) -> dict:
        """The world's features as the terms see them. ``q_cap``: q ≤ q_sat(T, p). A term that heats with the water
        vapour (q·ω/p lowers the static stability of moist rising air) stands for condensation, and only vapour up to
        saturation can condense; the equation has no moisture sink, so vapour above saturation is fuel that is never
        used up. Over the Tibetan plateau in July the core's state carries 2–2.5 times the saturation value, the
        stability of that column sat at its lower bound and its ascent ran away on the third day (§62.12)."""
        f = self.target.features(ctx, doy)
        if self.q_cap and "q" in f:
            f = {**f, "q": torch.minimum(f["q"], q_saturation(f["T"], f["p"]).to(f["q"].dtype))}
        return f

    def terms(self, ctx: dict, doy, f: dict | None = None, factor: bool = False) -> torch.Tensor:
        """c_k g_k(x) [B, K, L, V] before the transfer and the bound. ``factor``: for the terms f·ω/p only c_k f_k
        (K, the change of the static stability), ω/p left out."""
        f = self.features(ctx, doy) if f is None else f
        none = torch.zeros(0, dtype=torch.float64)
        f1 = {**f, "omega_p": torch.ones_like(f["omega_p"])} if factor else f
        g = torch.stack([G.evaluate(n, f1 if bool(self.om[k]) else f, none) * torch.ones_like(f["T"])
                         for k, n in enumerate(self.nodes)], 1)
        return self.coef().to(g.dtype)[None, :, :, None] * g

    def integrate_terms(self, t: torch.Tensor) -> torch.Tensor:
        """Each term through its own transfer: [B, K, L, V] → [B, K, L, V]."""
        if self.cond == "none":
            return t
        pi = self.target.pi
        td = t.to(pi.tr_w_re.dtype)
        cr, ci = td @ pi.tr_w_re, td @ pi.tr_w_im  # [B, K, L, Kh]
        re, im = self.transfer()
        ar, ai = re * cr - im * ci, re * ci + im * cr
        return t + (ar @ pi.tr_y_re - ai @ pi.tr_y_im).to(t.dtype)

    def tendency(self, ctx: dict, doy) -> torch.Tensor:
        f = self.features(ctx, doy)
        has_om = bool(self.om.any())
        factor = has_om and self.om_mode == "factor"
        t = self.integrate_terms(self.terms(ctx, doy, f, factor))
        r_om, r_rest = self._factors(t)  # the equation's noise structure (§62.15): None in a deterministic world
        if not has_om:
            g = t.sum(1) if r_rest is None else r_rest * t.sum(1)
        elif factor:  # the transferred change of the static stability, bounded, times the local ω/p
            d_gam = t[:, self.om].sum(1)
            if r_om is not None:
                d_gam = r_om * d_gam
            if self.gamma_clamp is not None:
                gam = (KAPPA * f["T"] - f["Tz"]).clamp_min(0.0).to(d_gam.dtype)
                held = torch.maximum(torch.minimum(d_gam, self.gamma_clamp[1] * gam), -self.gamma_clamp[0] * gam)
                self.clamped = float((held.detach() != d_gam.detach()).double().mean())
                d_gam = held
            rest = t[:, ~self.om].sum(1)
            if self.acc is not None:  # the day's mean of the two parts, for the fit of the noise structure
                with torch.no_grad():
                    part = (d_gam * f["omega_p"].to(d_gam.dtype)).detach()
                    self.acc["om"] = self.acc.get("om", 0.0) + part
                    self.acc["rest"] = self.acc.get("rest", 0.0) + rest.detach()
                    self.acc["n"] = self.acc.get("n", 0) + 1
            g = (rest if r_rest is None else r_rest * rest) + d_gam * f["omega_p"].to(d_gam.dtype)
        elif self.gamma_clamp is not None:
            g = t[:, ~self.om].sum(1) + self.bound(t[:, self.om].sum(1), f)
        else:
            g = t.sum(1)
        if self.neutral is not None:
            ta, w = f["Ta"].to(g.dtype), self.area.to(g.dtype)
            ta = ta - (ta * w).sum(-1, keepdim=True)
            if self.gate_names:
                from ncore.discovery.regimes import GATE_SETS, damping_rate, gate_products

                sets = tuple(gs for gs in GATE_SETS if set(gs) <= set(self.gate_names))
                basis = gate_products({k: f[k] for k in self.gate_names}, sets).to(g.dtype)
                d = damping_rate(g, ta, w, basis)  # [B, L, V]
            else:
                d = -(g * ta * w).sum(-1, keepdim=True) / (ta * ta * w).sum(-1, keepdim=True).clamp_min(1e-12)
            if self.neutral == "damping":
                d = d.clamp_min(0.0)
            self.damping = d.detach()
            g = g + d * ta
            if self.acc is not None and "rest" in self.acc:  # the realised non-ω part carries the correction
                self.acc["rest"] = self.acc["rest"] + (d * ta).detach()
        ex = self.extra_noise(f, g)
        if ex is not None:
            g = g + ex
        if self.zero_mean:
            g = g - (g * self.area.to(g.dtype)).sum(-1, keepdim=True)
        return g

    def export(self) -> dict:
        return {"bodies": self.bodies, "cond": self.cond, "cap_n": self.cap_n, "term_scale": self.term_scale,
                "t_scale": self.t_scale, "desc": self.desc, "state": self.state_dict(), "center": self.center,
                "zero_mean": self.zero_mean, "gamma_clamp": self.gamma_clamp, "sign": self.sign.tolist(), "om_mode": self.om_mode,
                "q_cap": self.q_cap, "neutral": self.neutral,
                "vbasis": self.vb.shape[1], "hidden": self.h_net[0].out_features if self.cond != "none" else 0}

    @classmethod
    def load(cls, target, d: dict) -> "EquationIntegral":
        eq = cls(target, d["bodies"], d["term_scale"], d["t_scale"], cond=d["cond"], hidden=d["hidden"] or 32,
                 cap_n=d["cap_n"], embed=d["desc"], vbasis=d.get("vbasis", 0), center=d.get("center", False),
                 zero_mean=d.get("zero_mean", False), gamma_clamp=d.get("gamma_clamp"), sign=d.get("sign"), om_mode=d.get("om_mode", "product"),
                 q_cap=d.get("q_cap", False))
        st = {k: v for k, v in d["state"].items() if k not in ("area", "om", "sign")}
        if "a" in st:  # runs saved before the vertical basis: one value per layer
            st["theta"] = st.pop("a")
        eq.load_state_dict(st, strict=False)
        eq.neutral = d.get("neutral")
        return eq


class Attached:
    """The equation in the core's temperature equation: κTω/p + G(x). ``in_balance``: whether G also acts while the
    initial state is put on the slow manifold (NNMI); off by default, so that every world starts from the same state
    and the truth's balance does not depend on the parameters being trained."""

    def __init__(self, target, eq: EquationIntegral | None, in_balance: bool = False, extra=None):
        self.target, self.eq, self.in_balance, self.extra = target, eq, in_balance, extra
        self.doy = None
        self.balancing = False
        self.last_g = None  # the equation's tendency of the last sub-step (K/s): what the reservoir books (§62.18)
        self.core, self.model = target.core, target.model
        self._saved = (self.core.adiabatic_mode, self.core.adiabatic_fn, self.model.balance)
        balance = self.model.balance

        def balanced(*a, **k):
            self.balancing = True
            try:
                return balance(*a, **k)
            finally:
                self.balancing = False

        object.__setattr__(self.model, "balance", balanced)
        self.core.adiabatic_mode, self.core.adiabatic_fn = "candidate", self.fn

    def fn(self, ctx: dict) -> torch.Tensor:
        out = KAPPA * ctx["T"] * ctx["omega_p"]
        if self.balancing and not self.in_balance:
            return out
        if self.extra is not None:
            out = out + self.extra(ctx, self.doy).to(out.dtype)
        if self.eq is not None:
            g = self.eq.tendency(ctx, self.doy).to(out.dtype)
            self.last_g = g.detach()
            out = out + g
        return out

    def feed_reservoir(self, c_eq: float = 1.0):
        """Book the available potential energy the equation removes into the world's Itô reservoir (§62.18): the
        equation's damping becomes a loss that the noise returns, like the ∇⁴ diffusion's."""
        ex = getattr(self.model, "exchange", None)
        if ex is None:
            raise ValueError("this world has no Itô energy exchange")
        ex.c_eq, ex.eq_source = float(c_eq), (lambda: self.last_g)

    def detach(self):
        ex = getattr(self.model, "exchange", None)
        if ex is not None:
            ex.c_eq, ex.eq_source = 0.0, None
        self.core.adiabatic_mode, self.core.adiabatic_fn = self._saved[:2]
        object.__setattr__(self.model, "balance", self._saved[2])


@torch.no_grad()
def term_scales(target, bodies: list[str], dates: list[str], pooled: bool = True):
    """rms of every body [K, L] and of the Π field's temperature forcing [L] (K/s) on the balanced states of
    ``dates``. ``pooled``: one value for the whole column (repeated over the layers), so that a coefficient of order
    one means the same physical size in every layer; per layer (False, the first version) the coefficient that "order
    one" stands for grows without bound where a term is small (−Tz·ω/p at the two top layers: 4.6 and 2.9 times the
    vertical advection itself), which is what blew the first joint runs up (§62.7)."""
    s, doy, _, _ = target.states(dates)
    f = target.context(s, doy)
    none = torch.zeros(0, dtype=torch.float64)
    one = torch.ones_like(f["T"])  # a body made of gates alone (a static offset) is a field of the surface only
    g = torch.stack([G.evaluate(G.parse(G.from_text(b)), f, none) * one for b in bodies], 1).double()  # [B, K, L, V]
    fT = target.forcing_T(s, doy).double()
    if pooled:
        L = g.shape[2]
        ts = g.square().mean((0, 2, 3)).sqrt().clamp_min(1e-300)[:, None].expand(-1, L).clone()
        return ts, fT.square().mean().sqrt().expand(L).clone()
    return g.square().mean((0, 3)).sqrt().clamp_min(1e-300), fT.square().mean((0, 2)).sqrt()
