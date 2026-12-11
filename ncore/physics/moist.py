"""State-dependent condensation: the phase change q → T as a coupling of the σ core (design.md §24).

The research note "N-core: Moist Thermodynamic–Dynamic Coupling" (2026-12-11) asks for the phase operator

    G_phase(x) = (0, 0, L C / c_p, −C, 0),      x = (ζ, δ, T, q, pₛ),

with C the condensation rate, applied as an implicit saturation adjustment (the latent heat of the condensed vapour
raises q_s, so the adjusted state solves q* − Δq = q_s(T* + L Δq/c_p, p)), conserving c_p T + L q at fixed pressure
in every column. At 5.6° the grid-box mean is almost never saturated where it rains (§16–17: grid-scale condensation
alone changed nothing; the condensation happens in saturated sub-grid updrafts), so the bound is a critical relative
humidity, as in Sundqvist-type large-scale schemes:

    C = [q − RH_c q_s(T, p)]₊ / τ_c        where the air rises (ω < 0),

solved implicitly (``saturation_adjustment`` towards RH_c q_s, a fraction 1 − exp(−Δt/τ_c) of it per sub-step). The
condensate falls out at once (no cloud water, no re-evaporation), so the column loses L⁻¹ times the heat it gains as
water. The air must be rising: the heating then follows the core's own vertical motion, which is the state dependence
that closes the loop ω → T → ω (rising air cools, saturates, the released heat keeps it rising).

The second closure, ``scheme="ascent"``, is the one used in §24: at 5.6° the daily-mean air that rises is rarely
above 85 % relative humidity at mid levels (ERA5 2018: 0.6 % of rising points at 500 hPa), so a relaxation towards
RH_c q_s releases almost no latent heat where it matters for ω. Instead the cloudy fraction a(RH) of a rising box
condenses at the moist-adiabatic rate,

    C = min(g a(RH), 1) (−ω) (∂q_s/∂p)_θe,   a = clip((RH − RH_c)/(1 − RH_c), 0, 1),
    (∂q_s/∂p)_θe = ∂q_s/∂T · (dT/dp)_m + ∂q_s/∂p,   (c_p + L ∂q_s/∂T)(dT/dp)_m = R T/p − L ∂q_s/∂p,

with saturation over water above 0 °C, over ice below −20 °C and a linear blend between (as in the IFS), and any
supersaturation removed by the implicit adjustment. The heating L C/c_p then cancels the share L(∂q_s/∂p)_θe/(c_p S_p)
of the adiabatic cooling of saturated ascent: the reduced effective static stability of moist eddies (O'Gorman 2011),
here as a heating Q(x) of the state and not as a change of σ (the note's warning against counting it twice).

For the causal analysis (scripts/omega_causal.py, Pearl 2009 §4.5) the module can record the increments it applies
("record") and apply recorded increments instead of its own ("replay"): this holds the mediator (condensation) at the
value it takes in another run, which is how the natural direct and indirect effects of a temperature intervention are
computed in a simulator.
"""
from __future__ import annotations

import math

import torch

from ncore.dynamics.moisture import EPSILON, LATENT_HEAT, saturation_adjustment
from ncore.dynamics.primitive import CP_DRY, GRAVITY, R_DRY


def q_sat_mixed(t: torch.Tensor, p: torch.Tensor):
    """Saturation specific humidity over water (T ≥ 0 °C), ice (T ≤ −20 °C) and a linear blend between (IFS), and its
    temperature derivative; Tetens' formulas (Pa)."""
    def tetens(a, b):
        es = 610.78 * torch.exp(a * (t - 273.16) / (t - b))
        return es, es * a * (273.16 - b) / (t - b) ** 2
    ew, dew = tetens(17.27, 35.86)
    ei, dei = tetens(21.875, 7.66)
    w = ((t - 253.16) / 20.0).clamp(0.0, 1.0)
    es, des = w * ew + (1 - w) * ei, w * dew + (1 - w) * dei
    den = (p - (1 - EPSILON) * es).clamp_min(1.0)
    qs = EPSILON * es / den
    dqs = EPSILON * des * p / den**2
    return qs, dqs


class CondensationField:
    def __init__(self, core, rh_crit: float = 0.85, tau_h: float = 3.0, ascent_only: bool = True,
                 top_hpa: float = 100.0, gain: float = 1.0, scheme: str = "relax", omega_sd: str | None = None,
                 omega_sd_scale: float = 1.0, mesh_lat=None, heat_min_degree: int = 0, heat_clim: str | None = None,
                 heat_clim_max_degree: int | None = None, heat_clim_lead: list | None = None):
        """``rh_crit``: relative humidity at which the grid box starts to condense (sub-grid saturation);
        ``tau_h``: condensation time scale; ``ascent_only``: condense only where ω < 0; levels above ``top_hpa`` are
        left alone; ``gain`` scales the increments (0: off, with the same bookkeeping)."""
        self.rh_crit, self.tau, self.ascent_only = float(rh_crit), float(tau_h) * 3600.0, bool(ascent_only)
        self.top = float(top_hpa) * 100.0
        self.gain = float(gain)
        if scheme not in ("relax", "ascent"):
            raise ValueError(f"scheme {scheme!r}: relax or ascent")
        self.scheme = scheme
        # unresolved (sub-daily) vertical velocity: the daily-mean ω of a 5.6° box hides rising and sinking spells of
        # about its own size (ERA5 2017: sd 0.095 Pa/s at 500 hPa, 30–60°). The cloudy fraction condenses at the
        # expected rising rate E[(−ω)₊] of ω ~ N(ω̄, s²), s(p, φ) from ERA5 (``omega_sd``: npz with sd [levels, lat])
        self.omega_sd = None
        if omega_sd is not None:
            import numpy as np
            z = np.load(omega_sd)
            lat_deg = np.rad2deg(np.asarray(mesh_lat, dtype=float))
            sig_p = core.sigma.double().cpu().numpy() * 1000.0  # hPa at pₛ = 1000 hPa
            by_lat = np.stack([np.interp(lat_deg, z["lat"], z["sd"][k]) for k in range(len(z["lev"]))])  # [13, V]
            tab = np.stack([[np.interp(pk, z["lev"], by_lat[:, v]) for v in range(by_lat.shape[1])] for pk in sig_p])
            # × omega_sd_scale: the box's spatial sub-grid spread on top of the sub-daily one (one number, fitted to
            # ERA5's mid-latitude large-scale precipitation)
            self.omega_sd = float(omega_sd_scale) * torch.as_tensor(tab, dtype=core.sigma.dtype)  # [L, V]
        # planetary-scale latent heating (degrees n < heat_min_degree) is already inside the climatological reference
        # of the Newtonian relaxation: T_clim is the balance of all mean heating, latent heating included. Adding it a
        # second time drives a spurious planetary circulation (6-IC trial: KE850 n1–5 ×2 by day 10), so only the
        # n ≥ heat_min_degree part of the heating is added; the moisture sink stays whole (precipitation leaves).
        self.lo_fwd = self.lo_inv = None
        if int(heat_min_degree) > 0:
            from ncore.stochastic.pifield import degrees
            deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
            keep = deg < int(heat_min_degree)
            self.lo_fwd = core.hm_fwd[:, keep].clone()
            self.lo_inv = core.hm_inv[keep, :].clone()
        # seasonal mean of this scheme's own heating, diagnosed on ERA5 states (scripts/condensation_clim.py): with
        # ``heat_clim`` only the departure Q(x) − Q̄(season) heats the column. The Newtonian relaxation towards the
        # climatological temperature already holds the mean latent heating (T_clim is the balance of all mean heating),
        # so the mean is not added twice; the moisture sink stays whole.
        #
        # Residual closure (design.md §25, Research Note 02): instead of cutting the planetary heating state by state,
        # the relaxation gives up only the part it was standing in for, its conditional mean,
        #     F_clim^res = F_clim − E[P_clim F_c | season],      F_heat = F_c(x) + F_clim^res,
        # with the mean taken from the model's own forecasts of the training years (scripts/condensation_clim.py
        # --world) and P_clim the projection on degrees n ≤ ``heat_clim_max_degree`` (None: all). The state-dependent
        # heating stays whole at every scale, and condensation keeps m = c_p T + L q exactly.
        self.clim, self.doy = None, None
        if heat_clim is not None:
            import numpy as np
            z = np.load(heat_clim)
            coef = torch.as_tensor(z["coef"], dtype=torch.float64)  # [5, L, V] K/s: 1, cos, sin, cos 2, sin 2
            if heat_clim_max_degree is not None:
                from ncore.stochastic.pifield import degrees
                deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
                keep = deg <= int(heat_clim_max_degree)
                coef = (coef @ core.hm_fwd[:, keep].double()) @ core.hm_inv[keep, :].double()
            self.clim = coef.to(core.sigma.dtype)
        # The model's own mean heating depends on the lead: day 1 condenses less (43 W/m² in the training years) than
        # the pooled mean the table holds (58). ``heat_clim_lead`` scales the closure per forecast day (index lead − 1,
        # the last value held), so it follows E[P_clim F_c | season, lead]. ``lead`` counts the days since the
        # forecast started: the driver sets ``lead = 0`` at the start (Forecaster.run does); without factors it is unused.
        self.lead_factor = None if heat_clim_lead is None else [float(v) for v in heat_clim_lead]
        self.lead = 0
        # with ``collect`` the module sums the heating rate of its own scheme (before the cut and the closure) per
        # column and level, for the conditional mean of the residual closure
        self.collect = False
        self.full_sum, self.full_n = None, 0
        self.mode = "free"  # "free" | "record" | "replay"
        self.tape: list = []
        self.k = 0
        self.last_rate = None  # heating of the last sub-step, K/s [B, L, V] (the F_Q of the ω equation)
        self._sum: dict = {}
        self._n = 0
        self.precip_field = None  # Σ over sub-steps of the batch-mean precipitation rate (mm/day) [V]
        self.dsigma = core.dsigma

    # ------------------------------------------------------------------ increments
    def increments(self, core, s, dt: float):
        """(ΔT, Δq) of one sub-step of length dt."""
        if self.scheme == "ascent":
            return self._ascent(core, s, dt)
        p = core.pressure(s)
        q = s.q.clamp_min(0)
        # q_s(T, p/RH_c) = RH_c ε e_s/(p − (1 − ε) RH_c e_s) ≈ RH_c q_s(T, p): adjust towards RH_c q_s
        q1, _ = saturation_adjustment(q, s.temp, p / self.rh_crit)
        dq = (q1 - q) * (1.0 - math.exp(-dt / self.tau))  # ≤ 0
        mask = p > self.top
        if self.ascent_only:
            psi, chi = core.streamfunctions(s)
            omega_p = core.vertical(s, psi, chi)[2]
            mask = mask & (omega_p < 0)
        dq = torch.where(mask, dq, torch.zeros_like(dq)) * self.gain
        dT = -(LATENT_HEAT / CP_DRY) * dq
        return dT, dq

    def _ascent(self, core, s, dt: float):
        p = core.pressure(s)
        t, q = s.temp, s.q.clamp_min(0)
        qs, dqs_dt = q_sat_mixed(t, p)
        rh = q / qs
        a = ((rh - self.rh_crit) / (1.0 - self.rh_crit)).clamp(0.0, 1.0)
        psi, chi = core.streamfunctions(s)
        omega = core.vertical(s, psi, chi)[2] * p
        lc = LATENT_HEAT / CP_DRY
        dqs_dp = -qs / p
        dTdp_m = (R_DRY * t / p / CP_DRY - lc * dqs_dp) / (1.0 + lc * dqs_dt)
        dqs_dp_m = (dqs_dt * dTdp_m + dqs_dp).clamp_min(0.0)  # q_s falls with height along the moist adiabat
        if self.omega_sd is not None:
            sd = self.omega_sd.to(omega.dtype).clamp_min(1e-6)
            m = -omega / sd
            # E[(−ω)₊] = s (m Φ(m) + φ(m)); written without torch.distributions so a
            # member that has gone NaN is reported as failed, not raised as an error.
            cdf = 0.5 * (1.0 + torch.erf(m * 0.7071067811865476))
            pdf = torch.exp(-0.5 * m * m) * 0.3989422804014327
            rise = sd * (m * cdf + pdf)
        else:
            rise = (-omega).clamp_min(0.0)
        # the condensing (cloudy, rising) fraction of the box is at most 1: g a ≤ 1, so the latent heat never exceeds the
        # moist-adiabatic share of the adiabatic cooling (effective static stability stays positive; with g a > 1 a
        # saturated column heats faster than it cools by rising and runs away, as a 10-day trial with g = 2 did)
        rate = (self.gain * a).clamp(max=1.0) * rise * dqs_dp_m  # kg/kg/s condensed
        dq = -(rate * dt).clamp(max=0.5 * q)  # never more than half the vapour in a sub-step
        # and the supersaturation left (implicit adjustment to q_s at the warmed temperature)
        q1, _ = saturation_adjustment(q + dq, t - lc * dq, p)
        dq = dq + (q1 - (q + dq))
        dq = torch.where(p > self.top, dq, torch.zeros_like(dq))
        return -lc * dq, dq

    def __call__(self, core, s, dt: float):
        if self.mode == "replay":
            dT, dq = self.tape[self.k]
            self.k += 1
        else:
            dT, dq = self.increments(core, s, dt)
            if self.collect:
                r = (dT / dt).detach().double()
                self.full_sum = r if self.full_sum is None else self.full_sum + r
                self.full_n += 1
            dT_full = dT
            if self.clim is not None and self.doy is not None:
                dT = dT - self.clim_rate(self.doy).to(dT.dtype) * (dt * self.lead_scale())
            if self.lo_fwd is not None:
                dT = dT - (dT @ self.lo_fwd.to(dT.dtype)) @ self.lo_inv.to(dT.dtype)
            if self.mode == "record":
                self.tape.append((dT.detach().clone(), dq.detach().clone()))
        self.last_rate = dT / dt
        ps = torch.exp(s.lnps)
        if self.mode != "replay":
            # moist enthalpy the module makes, c_p ΔT + L Δq per column (W/m²): zero for the scheme itself; the cut and
            # the residual closure show here as what the relaxation's share takes out
            dm = ((CP_DRY * dT + LATENT_HEAT * dq) * self.dsigma[:, None]).sum(-2) * ps / GRAVITY / dt
            self._note("m_made_W_m2", dm.mean().item())
            self._note("closure_W_m2", ((CP_DRY * (dT - dT_full) * self.dsigma[:, None]).sum(-2) * ps / GRAVITY
                                        / dt).mean().item())
        # precipitation kg/m²/s = −Σ Δq pₛ Δσ / (g dt); column heating W/m² = c_p Σ ΔT pₛ Δσ / (g dt)
        col = (dq * self.dsigma[:, None]).sum(-2) * ps / GRAVITY
        pr = (-col / dt * 86400.0).detach()
        self._note("precip_mm_day", pr.mean().item())
        self.precip_field = pr.mean(0) if self.precip_field is None else self.precip_field + pr.mean(0)
        self._note("heating_rms_K_day", (dT / dt * 86400.0).square().mean().sqrt().item())
        q_new = (s.q + dq).clamp_min(0) if self.mode == "replay" else s.q + dq
        return type(s)(s.zeta, s.div, s.temp + dT, q_new, s.lnps)

    def set_day(self, doy):
        """Called once per forecast day (by RiemannianGCM.forward): the season of the closure, and one more day of lead."""
        self.doy = None if doy is None else torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        self.lead += 1

    def lead_scale(self) -> float:
        if self.lead_factor is None:
            return 1.0
        return self.lead_factor[min(max(self.lead, 1), len(self.lead_factor)) - 1]

    def clim_rate(self, doy):
        """Seasonal mean heating (K/s) [B, L, V] on day(s) of year ``doy`` [B]."""
        w = 2 * math.pi * torch.as_tensor(doy, dtype=torch.float64).reshape(-1) / 365.25
        basis = torch.stack([torch.ones_like(w), torch.cos(w), torch.sin(w), torch.cos(2 * w), torch.sin(2 * w)], -1)
        return torch.einsum("bh,hlv->blv", basis.to(self.clim.dtype), self.clim)

    # ------------------------------------------------------------------ ledger
    def start(self, mode: str = "free", tape=None):
        self.mode, self.k = mode, 0
        self.tape = list(tape) if (mode == "replay" and tape is not None) else []

    def _note(self, k, v):
        self._sum[k] = self._sum.get(k, 0.0) + v
        if k == "precip_mm_day":
            self._n += 1

    def ledger(self):
        n = max(self._n, 1)
        return {k: v / n for k, v in self._sum.items()}

    def reset(self):
        self._sum, self._n, self.precip_field = {}, 0, None
