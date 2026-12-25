"""Forecast front end: run the Riemannian core, the hybrids and climatology from a daily-mean ERA5 state, and blend
them with the Kalman graph's BLUE weights (design.md §12, §19).

    from ncore.forecast import Forecaster, KalmanBlend
    fc = Forecaster("data/era5_5p625_daily", {"v3": "docs/results/hybrid_v3_daily_checkpoint.pt", "core": "core",
                                              "clim": "clim"})
    x0, t0 = fc.initial_state("2018-07-01")
    worlds = fc.run(x0, t0, days=10)                      # {name: [N, D, C, H, W]}
    kg = KalmanBlend.load("docs/results/kalman_graph_v2/kalman_blend.pt")
    best = kg(worlds)                                     # [N, D, C, H, W]

World specs: ``"core"`` = the pure σ core with the physics of §14–18 (``CORE_E2``), ``"core+sp"`` / ``"core+sp+mid"``
= the same with the structure-preserving discretisation of §20 (no mass fixer; implicit midpoint), ``"core5"`` /
``"core5x4"`` = core v5 of §22.7 (+ the Π field; 4 members per initial state), ``"core6x4"`` = core v6 of
§22.10 (+ the Itô exchange), ``"core6kx4"`` = core v6 with the Kähler metric part of its Π law (§28, no neural
network), ``"core6cx4"`` = core v6 + the commutator neural operator of the heat flow (§23.4), ``"core6mx4"`` = that
+ the state-dependent condensation of §24.4, ``"core71x4"`` / ``"core8x4"`` = cores v7.1 and v8 (§25, §27),
``"corer"`` = the pure core of §33.8 (transport correction, continuous mesh, two-manifold input) and ``"core6rx4"`` =
core v6 refitted on it, ``"corel"`` / ``"corel17"`` / ``"corer17"`` = that pure core with the long-range conditions
of §34 (absorbing layer under the lid and surface coupling at every latitude; the same on 17 layers; 17 layers alone;
the 17-layer worlds with the dry convective adjustment), ``"core6l17x4"`` = core v6 refitted on corel17 (§34.9),
``"cored"`` / ``"coredl"`` = the pure core with both manifolds carrying variables (wind on the rhombi, §38; without and
with the long-range conditions), ``"core6dx4"`` = core v6 refitted on cored (§41), ``"core6dkx4"`` = that with the lowest-layer kick fixed (§42),
``"core6dox4"`` = that with the orographic drag and Π·Itô refitted on it (§49–50),
``"core:{JSON}"`` = the
pure core with other RiemannianGCM kwargs, a ``*.pt`` path = a hybrid checkpoint (its own model_kw), ``"clim"`` = the
day-of-year climatology of the climatology years. Channels C = u, v, t, z, q × 13 levels, then sp (``CHANNELS``).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re

import numpy as np
import torch

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance
from ncore.data.era5 import ERA5Pairs
from ncore.hybrid import ManifoldPhysics
from ncore.model.riemann_gcm import RiemannianGCM
from ncore.stochastic.panel import EARLIER

VARS = ("u", "v", "t", "z", "q")
# the pure core of design.md §18.2 (E2): surface drag and momentum mixing, Casimir dissipation, Noether mass fixer,
# Newtonian relaxation to the day-of-year climatology of T (open thermodynamic port)
CORE_E2 = {"casimir_tau_s": 3600, "zeta_hyper_scale": 0.5, "conservation": ["mass"],
           "column_physics": {"bl_scalars": False, "convection": False, "condensation": False, "radiation": False,
                              "newtonian": True, "newtonian_ref": "climatology"}}


# the Itô energy exchange of design.md §21 (kwargs of ncore.stochastic.exchange.ItoEnergyExchange)
# the reservoir starts empty: an analysis carries no sub-grid debt, the noise grows as the core starts to lose energy
EXCHANGE_ITO = {"tau_b_h": 24.0, "band": [6, 24], "init": "zero"}
# the Π field's law fitted on 2015–2017 by scripts/pi_field_fit.py (design.md §22)
PI_TABLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results", "pifield",
                         "pi_field.pt")
# amplitude of its random force that closes the core's one-day kinetic-energy deficit (fit.json: energy_closing_noise)
PI_NOISE = 1.32


def core_v5(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v5 (design.md §22.7): the E2 core, structure-preserving, with its Π field
    (flow form, energy-closing random force)."""
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[],
              pi_field={"tables": PI_TABLES, "evolution": "flow", "noise": PI_NOISE, "members": int(members)})
    return kw


# core v6 (design.md §22.10): the Itô exchange gives back the numerical ∇⁴ loss first, and the Π field's law is refitted
# on what the Itô ensemble leaves (its random force = residual covariance − the members' own spread)
PI_TABLES_V6 = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6.pt")
PI_NOISE_V6 = 1.4762


def core_v6(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6: structure-preserving dynamics + Itô energy exchange + Π field."""
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[],
              energy_exchange={**EXCHANGE_ITO, "members": int(members)},
              pi_field={"tables": PI_TABLES_V6, "evolution": "flow", "noise": PI_NOISE_V6, "members": int(members)})
    return kw


# the core of design.md §33.6–33.8 (same equations, no fitted table, no neural network): the transport correction of the
# hexagonal dual (c = 1/(4√3)), one continuous integration on the mesh (no daily grid round trip), face-spectral output
# and the two-manifold input (winds read as a 1-form on the rhombi of the triangulation and its dual, Stokes on the cells)
CORE_R = {"transport_correction": 0.1443, "continuous_mesh": True, "output_remap": "face", "input_remap": "face"}
# core v6 on it (§33.8). The analysed small scales are now in the initial state, so the ∇⁴ terms remove more than the
# one-day forecast lacks: the Itô exchange returns the fraction of the loss at which its ensemble's covariance does not
# exceed the one-day residual at any degree (2015–2017: 1/3.66), and the Π field's random force closes the rest
EXCHANGE_ITO_R = {**EXCHANGE_ITO, "c_visc": 0.27, "c_ape": 0.27}
PI_TABLES_V6R = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6r.pt")
PI_NOISE_V6R = 1.156


def core_r() -> dict:
    """RiemannianGCM kwargs of the pure core of design.md §33.8 (structure-preserving, two-manifold input)."""
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[], **CORE_R)
    return kw


# the long-range conditions of design.md §34 on that core. Attached at the two vertical boundaries of the manifold: an
# absorbing layer under the lid (k_T += (σ_t − σ)/σ_t / 5 days above σ_t = 0.15; the lid at σ = 0 reflects the planetary
# waves) and the thermal coupling to the surface state at every latitude (cos^p φ with p = 0 instead of 4). Divided:
# SIGMA_17 splits the four layers between 75 and 275 hPa (jet and tropopause) in two. The layers below 887.5 hPa
# cannot be split at 90-minute sub-steps (vertical advection over the high terrain) and a split top layer has no data
# above 50 hPa to start from (a day-1 adjustment), so those stay. On the 17 layers the statically unstable layer
# pairs of the equatorial upper troposphere grow until a column blows up (1 of 48 dates of 2018), so the 17-layer
# worlds always carry the dry convective adjustment (on 13 layers it leaves the forecast as it is).
LONG_RANGE_COLUMN = {"hs_lat_power": 0.0, "top_relax_days": 5.0}
SIGMA_17 = [0.0, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.35, 0.45, 0.55, 0.65, 0.775, 0.8875, 0.955, 1.0]


def core_l(layers: int = 13, conditions: bool = True) -> dict:
    """RiemannianGCM kwargs of the pure core of §33.8 with the long-range conditions of design.md §34: ``conditions``
    = the absorbing layer under the lid and the surface coupling at every latitude; ``layers`` = 13 or 17 (the layers
    between 75 and 275 hPa split in two, with the dry convective adjustment that keeps them stable)."""
    if layers not in (13, 17):
        raise ValueError(f"layers must be 13 or 17, got {layers}")
    kw = core_r()
    if conditions:
        kw["column_physics"] = {**kw["column_physics"], **LONG_RANGE_COLUMN}
    if layers == 17:
        kw["sigma_boundaries"] = list(SIGMA_17)
        kw["column_physics"] = {**kw["column_physics"], "dry_adjustment": True}
    return kw


# both manifolds carry variables (design.md §38): the wind on the 7,680 rhombi, T, q, pₛ on A's cells, the vorticity on
# B's vertices (TRiSK C-grid under the σ layers); fourth-order edge values of T, q and of the potential vorticity
DUAL_VARIABLES = {"scalar_order": 4, "pv_order": 4}


def core_d(conditions: bool = False) -> dict:
    """RiemannianGCM kwargs of the pure core of §33.8 with both manifolds carrying variables (design.md §38) instead of
    every variable at A's vertices; ``conditions``: the long-range conditions of §34 (absorbing layer, surface coupling)."""
    kw = core_l(13, conditions=True) if conditions else core_r()
    kw.pop("transport_correction")
    kw["dual_variables"] = dict(DUAL_VARIABLES)
    return kw


def core_v6r(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 on the core of §33.8: dynamics + Itô exchange + Π field refitted on it."""
    kw = core_r()
    kw.update(energy_exchange={**EXCHANGE_ITO_R, "members": int(members)},
              pi_field={"tables": PI_TABLES_V6R, "evolution": "flow", "noise": PI_NOISE_V6R, "members": int(members)})
    return kw


# core v6 refitted on the dual core (design.md §41): Π reads and writes the vertex view of the rhombus wind, the Itô
# exchange takes the ∇⁴ loss on the rhombi and kicks them. 2015–2017 with all of the loss returned (c = 1): the Itô
# ensemble's covariance stays below the one-day residual at every degree (largest share 0.86 at n = 24; the vertex
# core reached 3.66), so the fraction rule of §33.8 keeps c = 1, and the Π field's random force closes the rest (0.61)
EXCHANGE_ITO_D = {**EXCHANGE_ITO, "c_visc": 1.0, "c_ape": 1.0}
PI_TABLES_V6D = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6d.pt")
PI_NOISE_V6D = 0.61


def core_v6d(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 on the dual core (``core_d``, design.md §41). Its winter jets, pushed by the
    Itô kicks and the Π field's random force, can pass the stability limit of the 90-minute step on the rhombi
    (~120 m/s): steps with a wind above ~98 m/s are split (``cfl_max`` = 1.2, §41.4)."""
    kw = core_d()
    kw["dual_variables"]["cfl_max"] = 1.2
    kw.update(energy_exchange={**EXCHANGE_ITO_D, "members": int(members)},
              pi_field={"tables": PI_TABLES_V6D, "evolution": "flow", "noise": PI_NOISE_V6D, "members": int(members)})
    return kw



# core v6d with the lowest-layer kick fixed (design.md §42): the Lorenz γ of the Itô exchange from each column's own
# temperature profile (the global reference profile put the lowest layer at its floor and over-counted the polar
# surface APE 2–3×), and each column's reservoir given back to its layers by their mass; Π refitted on 2015–2017 with
# that exchange by the same rule as §41 (c = 1 kept)
PI_TABLES_V6DK = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6dk.pt")
PI_NOISE_V6DK = 0.693


def core_v6dk(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6d with the kick fix of design.md §42 (``stability="local"``,
    ``release_profile="mass"``) and its own Π tables."""
    kw = core_v6d(members)
    kw["energy_exchange"] = {**kw["energy_exchange"], "stability": "local", "release_profile": "mass"}
    kw["pi_field"] = {**kw["pi_field"], "tables": PI_TABLES_V6DK, "noise": PI_NOISE_V6DK}
    return kw


# core v6dk with the orographic drag of design.md §49 (blocking + gravity waves, both ×2) and Π·Itô refitted on that core
# (§50): the same collection (2015–2017, every other day in pairs, 549 days × 4 members) and fraction rule (Itô's share
# of the one-day residual ≤ 0.69 at every degree → c = 1); the random force closes the larger one-day KE deficit
OROGRAPHIC_DRAG = {"oro_blocking": 2.0, "oro_gwd": 2.0}
PI_TABLES_V6DO = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6do.pt")
PI_NOISE_V6DO = 0.8601


def core_v6do(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6dk with the orographic drag (design.md §49) and its own Π tables (§50)."""
    kw = core_v6dk(members)
    kw["column_physics"] = {**kw["column_physics"], **OROGRAPHIC_DRAG}
    kw["pi_field"] = {**kw["pi_field"], "tables": PI_TABLES_V6DO, "noise": PI_NOISE_V6DO}
    return kw

# core v6 refitted on corel17 (design.md §34.9): the same collection, fit and fraction rule as §33.8 on the 17-layer
# core with the long-range conditions (2015–2017: the Itô ensemble's covariance at full strength reaches 3.49 times the
# one-day residual at n = 24 → c = 0.28; the Π field's random force closes the rest)
EXCHANGE_ITO_L17 = {**EXCHANGE_ITO, "c_visc": 0.28, "c_ape": 0.28}
PI_TABLES_V6L17 = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6l17.pt")
PI_NOISE_V6L17 = 1.1643


def core_v6l17(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 on corel17 (§34): dynamics + long-range conditions on 17 layers + Itô exchange
    + Π field refitted on it."""
    kw = core_l(17, conditions=True)
    kw.update(energy_exchange={**EXCHANGE_ITO_L17, "members": int(members)},
              pi_field={"tables": PI_TABLES_V6L17, "evolution": "flow", "noise": PI_NOISE_V6L17,
                        "members": int(members)})
    return kw


# core v6 with the Kähler metric part of the Π law (design.md §28): the law of pi_field_v6k.pt also reads the core's
# own change of every sub-step and scales it at once (x ← x + K c + E ∂_λc). Only the Hermitian part is used, made
# a positive metric (metric="kahler": M(m) = 1 + K̃ + i m Ẽ with eigenvalues of 1 + K̃ inside [½, 2] and M(m) ≥ ¼ for
# every wavenumber): the scaled core then conserves the deformed energy ⟨x̃, M⁻¹x̃⟩, reverses no direction of its own
# change and makes nothing new. No neural network.
PI_TABLES_V6K = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v6k.pt")


def core_v6k(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 with the Kähler metric part of the Π law (design.md §28)."""
    kw = core_v6(members)
    kw["pi_field"] = {"tables": PI_TABLES_V6K, "evolution": "flow", "noise": PI_NOISE_V6, "metric": "kahler",
                      "members": int(members)}
    return kw


# the commutator neural operator of design.md §23.4 (horizontal J(ψ*, T) + ∇·(K∇T) and vertical exchange of heat),
# fitted on core v6's one-day temperature residuals of 2015–2016 by scripts/commutator_fit.py
COMMUTATOR = os.path.join(os.path.dirname(PI_TABLES), "..", "heat", "commutator_v.pt")


def core_v6c(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 + the commutator neural operator of the heat flow (design.md §23.4)."""
    kw = core_v6(members)
    kw["commutator"] = {"weights": os.path.normpath(COMMUTATOR), "gain": 1.0}
    return kw


# state-dependent condensation of design.md §24 (moist ascent, sub-grid cloudy fraction from RH_c 0.3; the planetary
# n < 6 part of its heating is left to the Newtonian relaxation, whose climatological T already holds the mean latent
# heating), with surface evaporation and sensible heat switched on to close the water budget
CONDENSATION = {"scheme": "ascent", "rh_crit": 0.3, "gain": 1.0, "heat_min_degree": 6}


# core v7 (design.md §25): one owner per arrow of the dynamics' system diagram. Latent heating belongs to the condensation
# alone (the relaxation gives back only the model's own seasonal mean of it on n ≤ 12: residual closure), one eddy flow
# of the commutator carries T and q (moist enthalpy), and the Π law is refitted on the one-day residuals this core
# leaves (the statistical closure owns only what the physical operators do not)
CONDENSATION_V7 = {"scheme": "ascent", "rh_crit": 0.3, "gain": 1.0, "heat_clim": "model", "heat_clim_max_degree": 12}
PI_TABLES_V7 = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v7.pt")


def pi_noise_v7() -> float:
    """Amplitude of the v7 law's random force that closes the core's one-day kinetic-energy deficit (fit_v7.json)."""
    return float(json.load(open(os.path.join(os.path.dirname(PI_TABLES), "fit_v7.json")))["energy_closing_noise"])


def closure_lead_factors() -> list[float]:
    """Per-lead scale of the residual closure (design.md §25.7): f(L) = (h(L) + h̄ − h(1)) / h̄ with h(L) the model's own
    column condensation heating on forecast day L (training years) and h̄ the pooled mean the table holds. Day 1 is the
    closure the Π law was fitted against (f = 1); later days keep the same gap between closure and condensation."""
    j = json.load(open(os.path.join(os.path.dirname(os.path.dirname(PI_TABLES)), "moist", "heating_clim_model.json")))
    h = [float(v) for _, v in sorted(j["column_heating_W_m2_by_lead"].items(), key=lambda kv: int(kv[0]))]
    hbar = sum(h) / len(h)
    return [round((x + hbar - h[0]) / hbar, 4) for x in h]


def core_v71(members: int = 1) -> dict:
    """core v7 with the lead-dependent residual closure (design.md §25.7)."""
    kw = core_v7(members)
    kw["condensation"]["heat_clim_lead"] = closure_lead_factors()
    return kw


def core_v7(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v7 (design.md §25)."""
    kw = core_v6c(members)
    kw["commutator"]["carry_q"] = True
    kw["column_physics"]["bl_scalars"] = True
    kw["condensation"] = dict(CONDENSATION_V7)
    kw["pi_field"] = {"tables": PI_TABLES_V7, "evolution": "flow", "noise": pi_noise_v7(), "members": int(members)}
    return kw


# core v8 (design.md §27): the operators of v7.1, and the Π law in its Lagrangian form on all five fields (ζ, δ, T, q,
# ln pₛ): ½(ẋ − F)ᵀQ⁻¹(ẋ − F), F = J(t) + B_n[x′, ∂_λx′], read in the moist total-energy metric as conversion (Ω),
# generation/dissipation (Γ) and the work of the external (solar) field J, refitted on the residuals of those operators
PI_TABLES_V8 = os.path.join(os.path.dirname(PI_TABLES), "pi_field_v8.pt")


def pi_noise_v8() -> float:
    """Amplitude of the v8 law's random force that closes the core's one-day kinetic-energy deficit (fit_v8.json)."""
    return float(json.load(open(os.path.join(os.path.dirname(PI_TABLES), "fit_v8.json")))["energy_closing_noise"])


def core_v8(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v8 (design.md §27)."""
    kw = core_v71(members)
    kw["pi_field"] = {"tables": PI_TABLES_V8, "evolution": "flow", "noise": pi_noise_v8(), "members": int(members)}
    return kw


def core_v6m(members: int = 1) -> dict:
    """RiemannianGCM kwargs of core v6 + commutator + state-dependent condensation (design.md §24.4)."""
    kw = core_v6c(members)
    kw["column_physics"]["bl_scalars"] = True
    kw["condensation"] = dict(CONDENSATION)
    return kw


def to_arr(x: dict) -> torch.Tensor:
    """dict of [B, L, H, W] (+ sp [B, H, W]) → [B, C, H, W], C = 5 L + 1."""
    return torch.cat([x[v] for v in VARS] + [x["sp"][:, None]], 1)


def from_arr(a: torch.Tensor, L: int) -> dict:
    out = {v: a[:, i * L:(i + 1) * L] for i, v in enumerate(VARS)}
    out["sp"] = a[:, 5 * L]
    return out


def day_of_year(t: float) -> int:
    """0-based day of year of a unix time (UTC), capped at 364 (the climatology has 365 days)."""
    return min(dt.datetime.fromtimestamp(float(t), dt.timezone.utc).timetuple().tm_yday - 1, 364)


def six_hours_before(starts: str) -> str:
    """The directory of the analyses six hours before those of ``starts``: …/era5_5p625_18utc_calm → …/era5_5p625_12utc_calm."""
    root, name = os.path.split(os.path.normpath(starts))
    hour = re.search(r"(\d\d)utc", name)
    if hour is None or int(hour[1]) < 6:
        raise ValueError(f"panel 1 reads the six hours before the start: the hour of {starts} is not in its name, or is before 06 UTC")
    return os.path.join(root, name.replace(hour[0], f"{int(hour[1]) - 6:02d}utc"))


class Forecaster:
    """Builds the worlds once and runs them free from daily-mean initial states (one step = one day)."""

    def __init__(self, data: str, worlds: dict[str, str], clim_years=None, substeps: int = 16, device=None,
                 starts: str | None = None):
        """``data``: the daily means (climate, truth and, by default, the initial states). ``starts`` (or NCORE_STARTS
        in the environment): another daily data set for the initial states and the days before them, e.g. the last
        analysis of every day (data/era5_5p625_18utc, for worlds with ``day_means``; design.md §65.30)."""
        if clim_years is None:  # 2015–2017 unless NCORE_CLIM_YEARS names a longer record (the + version)
            clim_years = [int(y) for y in os.environ.get("NCORE_CLIM_YEARS", "2015 2016 2017").replace(",", " ").split()]
        self.data, self.clim_years = data, list(clim_years)
        self.starts = starts or os.environ.get("NCORE_STARTS") or data
        self._tides = None
        self.six = os.environ.get("NCORE_SIX")  # 6-hourly analyses: yesterday's four, for the past of the random force
        st = np.load(os.path.join(data, "static.npz"))
        self.lat, self.lon, self.levels = st["lat"], st["lon"], [int(p) for p in st["levels"]]
        self.orog, self.lsm = st["geopotential_at_surface"], st["land_sea_mask"]
        self.L = len(self.levels)
        self.cosz = tuple(float(h) for h in range(0, 24, 6))
        self.q_max = np.max([np.load(os.path.join(data, str(y), "q.npy"), mmap_mode="r").max(axis=(0, 2, 3))
                             for y in self.clim_years], axis=0)
        self.t_ref = np.load(os.path.join(data, str(self.clim_years[0]), "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
        self.substeps = substeps
        self._clim = None
        self.specs = dict(worlds)
        self.models = {n: self._build_world(s) for n, s in worlds.items() if s != "clim"}
        # a panel 1 that reads the six hours before the start (design.md §65.63) finds them in the analyses of that hour beside the starts
        reads = any(getattr(getattr(m, "end_panel", None), "reads_earlier", False) for m in self.models.values())
        self.before = six_hours_before(self.starts) if reads else None
        # design.md §64: the worlds are built on the CPU (their operators come from numpy and scipy) and then moved;
        # NCORE_DEVICE=cuda puts every world of every script on the GPU. Outputs come back to the CPU in ``run``.
        self.device = torch.device(device or os.environ.get("NCORE_DEVICE", "cpu"))
        self.host_only = device == "cpu"  # asked for the host by name (a fit): not a device world
        if self.device.type != "cpu":  # built there already
            for m in self.models.values():
                m.to(self.device)

    # ------------------------------------------------------------------ worlds
    def _build(self, physics=None, meta=None, **kw):
        meta = meta or {}
        # the + version (design.md §63) names a finer mesh once for every script that builds a world: the mesh level,
        # the degree of the grid → mesh fit and the sub-steps of a day, unless the world's own spec gives them
        for env, key in (("NCORE_MESH_LEVEL", "mesh_level"), ("NCORE_REMAP_NMAX", "remap_nmax"),
                         ("NCORE_SUBSTEPS", "n_substeps")):
            if os.environ.get(env) and key not in kw:
                kw[key] = int(os.environ[env])
        col = kw.pop("column_physics", None)
        if "conservation" in kw:
            kw["conservation"] = tuple(kw["conservation"])
        if col and col.get("newtonian") and col.get("newtonian_ref") == "climatology":
            kw["t_clim"] = self.climatology_of("t")
            if col.get("clim_below_ground", "era5") == "surface":
                kw["t_clim"] = self.surface_climatology_t(kw["t_clim"])
        return RiemannianGCM(
            self.levels, self.lat, self.lon, step_hours=24.0,
            n_substeps=int(kw.pop("n_substeps", meta.get("substeps", self.substeps))),
            t_ref=np.array(meta["t_ref"]) if "t_ref" in meta else self.t_ref, physics=physics, vertical="sigma",
            orography=self.orog, initialization=meta.get("initialization", "nnmi"),
            vertical_scheme=meta.get("vertical_scheme", "sb81"), saturation_adjustment=physics is not None,
            q_max=self.q_max if physics is not None else None, column_physics=col,
            lsm=self.lsm if col is not None else None, **kw).eval()

    def _build_world(self, spec: str):
        if spec == "core":
            return self._build(**json.loads(json.dumps(CORE_E2)))
        if spec == "core5" or (spec.startswith("core5x") and spec[6:].isdigit()):
            # core v5 (design.md §22.7): structure-preserving dynamics + Π field, dx = [Dyn(x) + Π(x, t)] dt;
            # core5xM: M adjacent members per initial state (centred random forces)
            members = int(spec[6:]) if spec != "core5" else 1
            return self._build(**core_v5(members))
        if spec == "core8" or (spec.startswith("core8x") and spec[6:].isdigit()):
            # core v8: v7.1's operators + the Lagrangian Π law on ζ, δ, T, q, ln pₛ (design.md §27)
            return self._build(**core_v8(int(spec[6:]) if spec != "core8" else 1))
        if spec == "core71" or (spec.startswith("core71x") and spec[7:].isdigit()):
            # core v7.1 (design.md §25.7): v7 with the residual closure following the lead
            return self._build(**core_v71(int(spec[7:]) if spec != "core71" else 1))
        if spec == "core7" or (spec.startswith("core7x") and spec[6:].isdigit()):
            # core v7 (design.md §25): one owner per arrow; core7xM: M members per initial state
            return self._build(**core_v7(int(spec[6:]) if spec != "core7" else 1))
        if spec == "corer":  # the pure core of design.md §33.8 (transport correction, continuous mesh, two manifolds)
            return self._build(**core_r())
        if spec in ("cored", "coredl"):
            # both manifolds carry variables (design.md §38); coredl with the long-range conditions of §34
            return self._build(**core_d(conditions=spec == "coredl"))
        if spec in ("corel", "corel17", "corer17"):
            # that core with the long-range conditions of design.md §34: corel = absorbing layer under the lid + surface
            # coupling at every latitude; corel17 = the same on 17 layers; corer17 = the 17 layers alone (the 17-layer
            # worlds with the dry convective adjustment)
            return self._build(**core_l(17 if spec.endswith("17") else 13, conditions=spec.startswith("corel")))
        if spec == "core6l17" or (spec.startswith("core6l17x") and spec[9:].isdigit()):
            # core v6 refitted on corel17 (design.md §34.9); core6l17xM: M members per initial state
            return self._build(**core_v6l17(int(spec[9:]) if spec != "core6l17" else 1))
        if spec == "core6do" or (spec.startswith("core6dox") and spec[8:].isdigit()):
            # core v6dk with the orographic drag and Π·Itô refitted on it (design.md §49–50); core6doxM: M members
            return self._build(**core_v6do(int(spec[8:]) if spec != "core6do" else 1))
        if spec == "core6dk" or (spec.startswith("core6dkx") and spec[8:].isdigit()):
            # core v6d with the lowest-layer kick fixed and Π refitted (design.md §42); core6dkxM: M members
            return self._build(**core_v6dk(int(spec[8:]) if spec != "core6dk" else 1))
        if spec == "core6d" or (spec.startswith("core6dx") and spec[7:].isdigit()):
            # core v6 on the dual core (design.md §41); core6dxM: M members per initial state
            return self._build(**core_v6d(int(spec[7:]) if spec != "core6d" else 1))
        if spec == "core6r" or (spec.startswith("core6rx") and spec[7:].isdigit()):
            # core v6 on that core (design.md §33.8); core6rxM: M members per initial state
            return self._build(**core_v6r(int(spec[7:]) if spec != "core6r" else 1))
        if spec == "core6k" or (spec.startswith("core6kx") and spec[7:].isdigit()):
            # core v6 with the Kähler metric part of the Π law (design.md §28); core6kxM: M members
            return self._build(**core_v6k(int(spec[7:]) if spec != "core6k" else 1))
        if spec == "core6m" or (spec.startswith("core6mx") and spec[7:].isdigit()):
            # core v6 + commutator + state-dependent condensation (design.md §24.4); core6mxM: M members
            return self._build(**core_v6m(int(spec[7:]) if spec != "core6m" else 1))
        if spec == "core6c" or (spec.startswith("core6cx") and spec[7:].isdigit()):
            # core v6 + commutator neural operator of the heat flow (design.md §23.4); core6cxM: M members
            return self._build(**core_v6c(int(spec[7:]) if spec != "core6c" else 1))
        if spec == "core6" or (spec.startswith("core6x") and spec[6:].isdigit()):
            # core v6 (design.md §22.10): dynamics + Itô exchange + Π field; core6xM: M members per initial state
            return self._build(**core_v6(int(spec[6:]) if spec != "core6" else 1))
        if spec.startswith("core+"):  # E2 with the structure-preserving discretisation (design.md §20)
            kw = json.loads(json.dumps(CORE_E2))
            flags = set(spec.split("+")[1:])
            members = 1
            for fl in list(flags):  # +itoM: the batch holds M adjacent members per initial state, centred increments
                if fl.startswith("ito") and fl[3:].isdigit():
                    members = int(fl[3:])
                    flags = (flags - {fl}) | {"ito"}
            pi_members = 1
            for fl in list(flags):  # +piM: M adjacent members per initial state, centred random forces of the Π field
                if fl.startswith("pi") and fl[2:].isdigit():
                    pi_members = int(fl[2:])
                    flags = (flags - {fl}) | {"pi"}
            if not flags <= {"sp", "mid", "ito", "bs", "pi", "pidet"} or {"ito", "bs"} <= flags or {"pi", "pidet"} <= flags:
                raise ValueError(f"unknown core flags in {spec!r}: use core+sp, +mid, +ito, +itoM or +bs, +pi, +piM or +pidet")
            kw.update(structure_preserving=True, conservation=[])  # mass is conserved without a fixer
            if "mid" in flags:
                kw["time_scheme"] = "midpoint"
            if "ito" in flags:  # Itô energy exchange (design.md §21): ∇⁴ loss → reservoir → dW → generation
                kw["energy_exchange"] = {**EXCHANGE_ITO, "members": members}
            if "bs" in flags:  # the same energy given back without noise (deterministic backscatter)
                kw["energy_exchange"] = {**EXCHANGE_ITO, "coherent": 1.0}
            if "pi" in flags:  # Π field (design.md §22): creation–annihilation law of the past residuals, flow form
                kw["pi_field"] = {"tables": PI_TABLES, "evolution": "flow", "noise": PI_NOISE, "members": pi_members}
            if "pidet" in flags:  # its deterministic part alone (source and annihilation, no random force)
                kw["pi_field"] = {"tables": PI_TABLES, "evolution": "flow", "noise": 0.0}
            return self._build(**kw)
        if spec.startswith("core:"):
            return self._build(**json.loads(spec[5:]))
        spec, _, extra = spec.partition("|")  # "checkpoint.pt|{JSON}": the hybrid with further RiemannianGCM kwargs
        ck = torch.load(spec, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        if meta.get("step_hours") != 24.0:
            raise ValueError(f"{spec}: forecasts run on daily steps, the checkpoint has {meta.get('step_hours')} h")
        phys = ManifoldPhysics(self.L, hidden=meta["hidden"], input_clip=meta.get("input_clip") or None)
        m = self._build(phys, meta, **{**dict(meta.get("model_kw") or {}), **(json.loads(extra) if extra else {})})
        statics = np.stack([(self.orog - self.orog.mean()) / self.orog.std(), self.lsm])
        phys.set_statics(m.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        return m

    def climatology_of(self, v: str) -> np.ndarray:
        """Day-of-year mean of the climatology years, ±15-day running mean (365, ...): as scripts/evaluate.py."""
        xs = [np.load(os.path.join(self.data, str(y), f"{v}.npy"), mmap_mode="r") for y in self.clim_years]

        def smooth(sel) -> np.ndarray:
            m = np.asarray(xs[0][sel], dtype=np.float64)
            for x in xs[1:]:
                m = m + np.asarray(x[sel], dtype=np.float64)
            m = m / len(xs)
            pad = np.concatenate([m[-15:], m, m[:15]])
            cs = np.cumsum(pad, 0)
            return ((cs[30:] - np.concatenate([np.zeros_like(cs[:1]), cs[:-31]])) / 31)[:365].astype(np.float32)

        if xs[0].ndim == 3:
            return smooth(np.s_[:365])
        # one level at a time: the same numbers, and a 1.5° field does not need several GB of float64 at once
        return np.stack([smooth(np.s_[:365, k]) for k in range(xs[0].shape[1])], 1)

    def surface_climatology_t(self, t_clim: np.ndarray) -> np.ndarray:
        """The climatological T [365, Lp, H, W] with the pressure levels below the climatological surface pressure
        replaced (``ColumnOptions.clim_below_ground="surface"``, design.md §49): linear in ln p from the lowest level
        above the ground to the climatological 2 m temperature at the climatological surface pressure, and that
        temperature below it."""
        ps, t2 = self.climatology_of("sp"), self.climatology_of("t2m")  # [365, H, W]
        lnp = np.log(np.asarray(self.levels, dtype=np.float64) * 100.0)  # ascending
        out = np.array(t_clim, dtype=np.float64)
        lnps = np.log(ps.astype(np.float64))
        below = lnp[None, :, None, None] >= lnps[:, None]  # [365, Lp, H, W]
        # the lowest level above the ground (pressure levels ascend, so the last one with p < ps)
        k_a = (~below).sum(1) - 1  # [365, H, W]
        k_a = np.clip(k_a, 0, len(lnp) - 1)
        t_a = np.take_along_axis(out, k_a[:, None], 1)[:, 0]
        lp_a = lnp[k_a]
        frac = np.clip((lnp[None, :, None, None] - lp_a[:, None]) / np.maximum(lnps - lp_a, 1e-6)[:, None], 0, 1)
        rep = t_a[:, None] + frac * (t2[:, None] - t_a[:, None])
        out = np.where(below, rep, out)
        return out.astype(np.float32)

    def climatology(self, times) -> torch.Tensor:
        """[N, C, H, W] climatology at the given valid times (unix s)."""
        if self._clim is None:
            self._clim = torch.cat([torch.tensor(self.climatology_of(v)).reshape(365, -1, len(self.lat), len(self.lon))
                                    for v in (*VARS, "sp")], 1)
        return self._clim[[day_of_year(t) for t in times]]

    # ------------------------------------------------------------------ states
    def initial_state(self, dates) -> tuple[dict, torch.Tensor]:
        """ERA5 states of the given dates ('YYYY-MM-DD', one or a list) from the directory of the starts (daily means
        unless ``starts`` names another); with ``earlier`` [N, 5 L + 2, H, W] if panel 1 of a world reads it (``_earlier``)."""
        dates = [dates] if isinstance(dates, str) else list(dates)
        xs, ts = [], []
        for d in dates:
            day = dt.datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
            ds = ERA5Pairs(self.starts, [day.year], horizon=0, extra=("sp", "t2m"))
            i = (day - dt.datetime(day.year, 1, 1, tzinfo=dt.timezone.utc)).days
            s = ds[i]
            xs.append({v: s[v][0] for v in (*VARS, "sp", "t2m")})
            if self.before is not None:
                xs[-1]["earlier"] = self._earlier(xs[-1], day.year, i)
            ts.append(float(s["time"][0]))
        x0 = {v: torch.stack([x[v] for x in xs]) for v in xs[0]}
        return x0, torch.tensor(ts, dtype=torch.float64)

    def _earlier(self, now: dict, year: int, i: int) -> torch.Tensor:
        """How the analysis has changed in the six hours before the start ``now``, day ``i`` of ``year``: [5 L + 1, H, W] of ``panel.EARLIER`` in their
        own units, and a map that is 1. All 0 for a day without an analysis of that hour: panel 1 then does without it."""
        out, p = torch.zeros(5 * self.L + 2, len(self.lat), len(self.lon)), os.path.join(self.before, str(year))
        if os.path.exists(os.path.join(p, "sp.npy")):
            was = {v: torch.from_numpy(np.array(np.load(os.path.join(p, f"{v}.npy"), mmap_mode="r")[i])) for v in EARLIER}
            out[:-1], out[-1] = torch.cat([(now[v] - was[v]).reshape(-1, *out.shape[1:]) for v in EARLIER]), 1.0
        return out

    def truth(self, t0: torch.Tensor, days: int) -> np.ndarray | None:
        """ERA5 at the valid times [N, D, C, H, W], or None when the data directory does not reach them."""
        out = []
        for t in t0.tolist():
            seq = []
            for k in range(1, days + 1):
                day = dt.datetime.fromtimestamp(t + 86400 * k, dt.timezone.utc)
                p = os.path.join(self.data, str(day.year), "t.npy")
                if not os.path.exists(p):
                    return None
                ds = ERA5Pairs(self.data, [day.year], horizon=0, extra=("sp",))
                j = (day - dt.datetime(day.year, 1, 1, tzinfo=dt.timezone.utc)).days
                if j >= len(ds):
                    return None
                s = ds[j]
                seq.append(to_arr({v: s[v] for v in (*VARS, "sp")}).numpy()[0])
            out.append(np.stack(seq))
        return np.stack(out)

    @staticmethod
    def _draws(m) -> bool:
        """Does the world's Π field carry a random force (its own, or the operator's of the day)?"""
        return m.pi.noise > 0 or getattr(m, "operator", None) is not None

    def members_of(self, name: str) -> int:
        """Members per initial state of a world: M of its centred random forces (Π field, Itô exchange), else 1."""
        m = self.models.get(name)
        if m is None:
            return 1
        ks = [int(getattr(m.pi, "members", 1)) if getattr(m, "pi", None) is not None and self._draws(m) else 1,
              int(getattr(m.exchange, "members", 1)) if getattr(m, "exchange", None) is not None else 1]
        return max(ks)

    def _packed_past(self, m, t0: torch.Tensor, back: int):
        """The packed analyses of the day ``back`` days before every start [N, P, V] (as the Π law of ``m`` reads
        them) and which of them exist in the data directory."""
        dates = [dt.datetime.fromtimestamp(t - 86400.0 * back, dt.timezone.utc).strftime("%Y-%m-%d") for t in t0.tolist()]
        ok = [os.path.exists(os.path.join(self.starts, d[:4], "t.npy")) for d in dates]
        sel = [k for k, h in enumerate(ok) if h]
        if not sel:
            return None, ok, None, None
        try:
            xp, tp = self.initial_state([dates[k] for k in sel])
        except (OSError, IndexError, KeyError, ValueError):
            return None, [False] * len(dates), None, None
        return m.pi.pack_state(m.balance(m.encode(xp))), ok, xp, tp

    @torch.no_grad()
    def pi_warm_start(self, x0: dict, t0: torch.Tensor, ensemble: bool = False, members: int | None = None,
                      random_force: bool = True) -> list[str]:
        """Give the Π field of every world that has one (flow form) its past. Returns the names of the worlds that
        were started warm; call it before ``run`` (with the same ``ensemble``, or ``members`` = how often the caller
        repeats every initial state).

        * the random force (design.md §22.3; worlds with noise, unless ``random_force`` is off): what the
          deterministic part of the law leaves unexplained of yesterday's one-day forecast;
        * the conjugate momentum Π (design.md §28; laws with the regressors v, dv): the leaky integral of the past
          tendency, from the analyses of the three days before the start;
        * what the day before needed (design.md §65.32; worlds with an annihilation at the day's end): the analysis less the
          core's own forecast of it, for the annihilation, panel 1 and the operator.

        They need the days before each initial date in the data directory; a date without them starts cold."""
        from ncore.stochastic.pifield import past_momentum
        models = {n: m for n, m in self.models.items()
                  if getattr(m, "pi", None) is not None and m.pi.evolution == "flow"
                  and ((self._draws(m) and random_force) or m.pi.momentum or getattr(m, "restarts", False))}
        started = []
        doy0 = torch.tensor([day_of_year(t) for t in t0.tolist()])
        for name, m in models.items():
            if any(mm is m for nn, mm in models.items() if nn in started):
                started.append(name)
                continue
            M = int(members) if members is not None else (self.members_of(name) if ensemble else 1)
            pi = m.pi
            if getattr(m, "restarts", False):
                if self._last_day(m, x0, t0, M):
                    started.append(name)
                continue
            x_now = pi.pack_state(m.encode(x0))
            past = {}
            if pi.momentum or (self._draws(m) and random_force):
                for b in range(1, 5 if pi.momentum else 2):
                    past[b] = self._packed_past(m, t0, b)

            def momentum_at(back: int, rows: list):
                """Π at the start of the day ``back`` days before the initial dates, for the rows whose three days
                before it exist (zero elsewhere)."""
                hist0 = pi.pack_state(m.balance(m.encode(x0))) if back == 0 else None
                v = torch.zeros_like(x_now)
                have = [all(past[b][1][k] for b in range(back + 1, back + 4)) and (back == 0 or past[back][1][k])
                        for k in range(len(rows))]
                idx = [k for k in rows if have[k]]
                if not idx:
                    return v, idx

                def rows_of(b):  # the rows idx of the packed states of day −b (stored for the available dates only)
                    if b == 0:
                        return hist0[idx]
                    avail = [k for k, h in enumerate(past[b][1]) if h]
                    return past[b][0][[avail.index(k) for k in idx]]

                hist = [rows_of(b) for b in range(back, back + 4)]
                v[idx] = past_momentum(hist, pi.xbar, (doy0[idx] - back) % 365, pi.tau_p).to(v)
                return v, idx

            warm = False
            if self._draws(m) and random_force and past[1][0] is not None:
                sel = [k for k, h in enumerate(past[1][1]) if h]
                xp, tp = past[1][2], past[1][3]
                keep = (pi.noise, pi.ledger_every, m.exchange)
                pi.noise, pi.ledger_every, m.exchange = 0.0, 0, None  # yesterday's deterministic one-day forecast
                op = getattr(pi, "flow_op", None)
                if op is not None:  # the operator's innovation is the random force of its degrees: off as well, or
                    op.silent = True  # the residual would hold a random draw that every member then shares (§65.27)
                day_op = getattr(m, "operator", None)
                quiet = [q for q in (getattr(m, "inferred", None), day_op) if q is not None]
                for q in quiet:  # the inferred heating keeps its mean (it is part of the law); neither draws anything
                    q.silent = True
                pi.reset()
                if pi.momentum:
                    v1, _ = momentum_at(1, list(range(len(t0))))
                    pi.momentum_start(v1[sel])
                try:
                    yp = m(xp, {"time": tp, "cosz_offsets_h": self.cosz})
                finally:
                    pi.noise, pi.ledger_every, m.exchange = keep
                    if op is not None:
                        op.silent = False
                    for q in quiet:
                        q.silent = False
                if getattr(pi, "response", None) is not None and getattr(m, "day_means", 0) == 4 and self.six:
                    y = self._yesterdays_force(m, tp, x_now[sel], M)  # [n·M, P, V], a draw for every member
                    pi.reset()
                    full = torch.zeros(len(t0) * M, *y.shape[1:], dtype=x_now.dtype)
                    full[[k * M + j for k in sel for j in range(M)]] = y.to(full)
                    if day_op is not None:
                        day_op.begin(self._board(day_op, t0), full, self._board(day_op, t0, 1))
                    else:
                        pi.warm_start(full)
                else:
                    y = torch.zeros_like(x_now)
                    # continuous_mesh worlds read yesterday's forecast on the mesh itself (as the next day would)
                    fy = m._last[1] if getattr(m, "continuous_mesh", False) and m._last is not None else m.encode(yp)
                    y[sel] = x_now[sel] - pi.pack_state(fy)
                    pi.reset()
                    pi.warm_start(y.repeat_interleave(M, 0))
                warm = True
            if pi.momentum:
                v0, idx = momentum_at(0, list(range(len(t0))))
                pi.momentum_start(v0.repeat_interleave(M, 0))
                warm = warm or bool(idx)
            if warm:
                started.append(name)
        return started

    def _last_day(self, m, x0: dict, t0: torch.Tensor, members: int) -> bool:
        """The past of a world with an annihilation at the day's end (design.md §65.32): the core's own forecast of the start
        from the analysis a day earlier, and what it needed to be right (its yearly cycle apart), ``m.yesterday``
        [n · members, P, V]; zero for a start without a day before. The operator gets its first board. Is any start warm?"""
        op, law = getattr(m, "operator", None), m.pi.annihilation
        now = law.pack(m.encode(x0), torch.tensor([day_of_year(t - 86400) for t in t0.tolist()]))  # in the units of the day before
        need, m.yesterday = torch.zeros_like(now), None
        _, ok, xp, tp = self._packed_past(m, t0, 1)
        sel = [k for k, h in enumerate(ok) if h]
        if sel:
            m.pi.reset()
            keep = (m.pi.noise, m.pi.ledger_every, m.exchange)
            m.pi.noise, m.pi.ledger_every, m.exchange = 0.0, 0, None  # nothing random in that forecast
            if op is not None:
                op.silent = True
            try:
                m(xp, {"time": tp, "cosz_offsets_h": self.cosz})
            finally:
                m.pi.noise, m.pi.ledger_every, m.exchange = keep
                if op is not None:
                    op.silent = False
            doy = torch.tensor([day_of_year(t) for t in tp.tolist()])
            need[sel] = now[sel] - m.handed[-1] - law.yearly(len(m.handed) - 1, doy)
        m.yesterday = need.repeat_interleave(members, 0)
        m.pi.reset()
        if op is not None and op.lived is not None:
            op.first = self._lived(m, x0, t0, members) if members > 1 else None
        if op is not None:
            op.begin(self._board(op, t0), None, self._board(op, t0, 1))
        return bool(sel)

    def _lived(self, m, x0: dict, t0: torch.Tensor, members: int) -> torch.Tensor | None:
        """What lives between the members when a forecast of ``x0`` has gone through its first day (design.md §65.32 (12)): what
        the creation of that day's end is partly made of. A forecast begins with one state, so nothing lives in it yet. The
        members are therefore bred on the days before: from the analysis of every morning they go on with what they differed by
        the evening before, brought back to the size of what one day creates (Toth & Kalnay 1997), and the operator creates
        at the end of every day; the last day, the forecast's own first one, goes without. None if a day before is missing."""
        op, need, breed = m.operator, m.yesterday, int(m.operator.breed)
        past = [self._packed_past(m, t0, b) for b in range(1, breed + 1)]
        op.first = None
        if not all(all(p[1]) for p in past):
            return None
        keep = (m.pi.noise, m.pi.ledger_every, m.exchange)
        m.pi.noise, m.pi.ledger_every, m.exchange = 0.0, 0, None
        ahead = None
        try:
            for b in range(breed, -1, -1):
                x, t = (x0, t0) if b == 0 else past[b - 1][2:]
                x = {k: v.repeat_interleave(members, 0) for k, v in x.items()}
                before = need if b == 0 else torch.zeros_like(need)
                if ahead is not None:
                    x = {k: v + ahead[0][k].to(v) if k in ahead[0] else v for k, v in x.items()}
                    x["q"] = x["q"].clamp_min(0)
                    before = before + ahead[1]
                m._last, m.yesterday, op.silent = None, before, b == 0
                op.begin(self._board(op, t) if b else None, None, None)
                m(x, {"time": t.repeat_interleave(members), "cosz_offsets_h": self.cosz})
                op.first = op.departures(m.grown)
                if b:
                    power = lambda v: op.departures(v).double().square().view(len(t), members, v.shape[1], -1).mean((1, 3))  # noqa: E731, B023
                    end = m.handed[-1] + m.needed
                    f = (power(m.created[:, :end.shape[1]]) / power(end)).nanmedian(1).values.nan_to_num().sqrt().repeat_interleave(members)
                    at = lambda v: op.departures(v) * f.view(-1, *[1] * (v.dim() - 1)).to(v)  # noqa: E731, B023
                    ahead = ({k: at(v) for k, v in m._last[2].items() if k != "t2m"}, at(m.needed))
        finally:
            m.pi.noise, m.pi.ledger_every, m.exchange = keep
            op.silent, m.yesterday, m._last = False, need, None
        m.pi.reset()
        return op.first

    @staticmethod
    def _board(op, t0: torch.Tensor, back: int = 0):
        """The board of the refined analysis at the starts (18 UTC of the days ``t0``) or ``back`` days earlier: ln(1 + depth)
        of the deepest high and low of the 1.5° field per cell and row (``scripts/topo/refined_board.py``), [n, 12, lat, lon], and for an
        operator whose board is a chain where in their cells they lie, [n, 36, lat, lon]; None without one, and when the days before a start are not there."""
        if op.board_dir is None:
            return None
        root = op.board_dir if os.path.isabs(op.board_dir) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), op.board_dir)
        out, placed = [], op.refined is not None and op.refined.placed
        for t in t0.tolist():
            d = dt.datetime.fromtimestamp(t, dt.timezone.utc) - dt.timedelta(days=back)
            path = os.path.join(root, f"{d.year}.npy")
            if back and not os.path.exists(path):
                return None
            n = (d.timetuple().tm_yday - 1) * 4 + 3
            x = np.load(path, mmap_mode="r")[n][:, :2]
            out.append(np.log1p(np.abs(np.asarray(x, np.float32))).reshape(-1, *x.shape[-2:]))
            if placed:  # 254 to a cell
                out[-1] = np.concatenate([out[-1], np.load(path[:-4] + ".place.npy", mmap_mode="r")[n].reshape(-1, *x.shape[-2:]).astype(np.float32) / 254])
        return torch.from_numpy(np.stack(out))

    def _yesterdays_force(self, m, tp: torch.Tensor, now: torch.Tensor, members: int) -> torch.Tensor:
        """The force that made yesterday's errors (design.md §65.30): the deterministic forecast that has just run from
        the days ``tp`` is compared with the four analyses of its day (the last one is ``now``, the packed start), and
        the core's response is inverted for the source that explains the four errors of what the core hands out (its own
        state with what the balance took from the start put back). For one member the answer itself, for more a draw
        each from its posterior, centred on it. [n · members, P, V], per day."""
        from ncore.data.hours import calm, snapshots, tides
        pi, r = m.pi, m.pi.response
        if self._tides is None:
            self._tides = tides(self.starts)
        day0 = [dt.datetime.fromtimestamp(t, dt.timezone.utc).replace(tzinfo=None, hour=0, minute=0) for t in tp.tolist()]
        e = []
        for k, h in enumerate((6, 12, 18)):
            when = [d + dt.timedelta(hours=18 + h) for d in day0]
            x = calm(snapshots(self.six, when), when, self._tides[when[0].hour])
            e.append(pi.pack_state(m.encode(x)) - pi.pack_state(m.passed[k]))
        e.append(now - pi.pack_state(m.passed[3]))
        start = pi.pack_state(m.began[0])
        doy = torch.tensor([day_of_year(t) for t in tp.tolist()])
        return r.force(torch.stack(e, 1) - (start - pi.pack_state(m.began[1]))[:, None], doy, members, pi.generator, 0.5 * (start + now)[:, pi.rows["zeta"]])

    # ------------------------------------------------------------------ run
    @torch.no_grad()
    def run(self, x0: dict, t0: torch.Tensor, days: int = 10, log=None, ensemble: bool = False, keep=None) -> dict[str, np.ndarray]:
        """Free runs of every world, {name: [N, D, C, H, W]} in physical units. A sample that blows up goes on as
        climatology (its count is in ``self.failed``). ``ensemble``: a world with M members per initial state
        (``members_of``) runs every initial state M times and returns the ensemble mean; the members are kept in
        ``self.members_out[name]`` [N, M, D, C, H, W]. Without it the batch is taken as it is (the caller has
        already repeated the initial states). ``keep``: a ``resume.Going`` that writes the run down every few days; if its
        file is there, the run goes on from it."""
        N = t0.shape[0]
        times = torch.stack([t0 + 86400.0 * k for k in range(days + 1)], 1)  # [N, D+1]
        out = {n: np.zeros((N, days, 5 * self.L + 1, len(self.lat), len(self.lon)), np.float32) for n in self.specs}
        M = {n: self.members_of(n) if ensemble else 1 for n in self.models}
        mem = {n: np.zeros((N * M[n], days, 5 * self.L + 1, len(self.lat), len(self.lon)), np.float32)
               for n in self.models if M[n] > 1}
        st = {n: {k: v.repeat_interleave(M[n], 0) for k, v in x0.items()} for n in self.models}
        self.failed = {n: 0 for n in self.models}
        for m in self.models.values():  # the sub-grid reservoir of the Itô exchange is state: start it afresh
            if getattr(m, "exchange", None) is not None:
                m.exchange.reset()
            if getattr(m, "pi", None) is not None:
                m.pi.reset()
            if getattr(m, "condensation", None) is not None:  # lead of the residual closure
                m.condensation.lead = 0
        been = None if keep is None else keep.back()
        if been is not None:
            st, self.failed, out, mem = (been[k] for k in ("st", "failed", "out", "mem"))
        for k in range(1 if been is None else been["k"] + 1, days + 1):
            cl = self.climatology(times[:, k].tolist())
            for n, m in self.models.items():
                r = M[n]
                f = {"time": times[:, k - 1].repeat_interleave(r, 0), "cosz_offsets_h": self.cosz}
                y = m(st[n], f)
                y.setdefault("sp", x0["sp"].repeat_interleave(r, 0).to(y["t"].device))
                arr = to_arr(y)
                bad = ~torch.isfinite(arr).flatten(1).all(1)
                if bad.any():
                    self.failed[n] += int(bad.sum())
                    arr[bad] = cl.repeat_interleave(r, 0).to(arr)[bad]
                    y = {**from_arr(arr, self.L), "t2m": x0["t2m"].repeat_interleave(r, 0).to(arr.device)}
                a_host = arr.cpu()
                if r > 1:
                    mem[n][:, k - 1] = a_host.numpy()
                    out[n][:, k - 1] = a_host.reshape(N, r, *a_host.shape[1:]).mean(1).numpy()
                else:
                    out[n][:, k - 1] = a_host.numpy()
                st[n] = y
            for n, s in self.specs.items():
                if s == "clim":
                    out[n][:, k - 1] = cl.numpy()
            if log:
                log(f"day {k}/{days}")
            if keep is not None:
                keep.day(k, days, st=st, failed=self.failed, out=out, mem=mem)
        self.members_out = {n: a.reshape(N, M[n], *a.shape[1:]) for n, a in mem.items()}
        return out


class KalmanBlend:
    """BLUE weights of the Kalman graph's free blend: per lead d, spherical-harmonic band j of the V levels, channel c,
    and world k (``S [D, J, C, K]``), fitted on a fit year's free runs (ncore.assimilation.kalman_graph)."""

    def __init__(self, S: torch.Tensor, names: list[str], lat: np.ndarray, vnet: int = 3, specs: dict | None = None,
                 info: dict | None = None):
        self.S, self.names, self.lat, self.vnet = S.float(), list(names), np.asarray(lat), vnet
        self.specs, self.info = dict(specs or {}), dict(info or {})
        self.levels = WorldLevels(torch.tensor(np.sin(np.deg2rad(self.lat))), torch.tensor(np.cos(np.deg2rad(self.lat))),
                                  vnet)

    @classmethod
    def fit(cls, worlds: dict[str, np.ndarray], truth: np.ndarray, lat, vnet: int = 3, ridge: float = 0.05,
            specs: dict | None = None, info: dict | None = None) -> "KalmanBlend":
        names = list(worlds)
        w = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)[:, None]
        w = w / w.mean()
        levels = WorldLevels(torch.tensor(np.sin(np.deg2rad(lat))), torch.tensor(np.cos(np.deg2rad(lat))), vnet)
        P = error_covariance([torch.tensor(np.asarray(worlds[n])) for n in names], torch.tensor(np.asarray(truth)),
                             levels, w, chunk=1)
        return cls(blue_weights(P, ridge), names, lat, vnet, specs, {**(info or {}), "ridge": ridge})

    def save(self, path: str):
        torch.save({"S": self.S, "names": self.names, "lat": self.lat, "vnet": self.vnet, "specs": self.specs,
                    "info": self.info}, path)

    @classmethod
    def load(cls, path: str) -> "KalmanBlend":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["S"], d["names"], d["lat"], d["vnet"], d.get("specs"), d.get("info"))

    def __call__(self, worlds: dict[str, np.ndarray]) -> np.ndarray:
        """Blend of the worlds (same names as the fit) [N, D, C, H, W]; D ≤ the fitted leads."""
        missing = [n for n in self.names if n not in worlds]
        if missing:
            raise KeyError(f"the blend needs the worlds {missing}")
        N, D = worlds[self.names[0]].shape[:2]
        if D > self.S.shape[0]:
            raise ValueError(f"the weights cover {self.S.shape[0]} days, the forecast has {D}")
        S = self.S[:D]
        return np.concatenate([blend([torch.tensor(np.asarray(worlds[n][i:i + 2])) for n in self.names], S,
                                     self.levels).numpy() for i in range(0, N, 2)])


def rmse(pred: np.ndarray, truth: np.ndarray, lat) -> np.ndarray:
    """Latitude-weighted RMSE [D, C] of [N, D, C, H, W] fields."""
    w = np.cos(np.deg2rad(np.asarray(lat)))[:, None]
    w = w / w.mean()
    return np.sqrt(((np.asarray(pred) - truth) ** 2 * w).mean(axis=(0, -2, -1)))
