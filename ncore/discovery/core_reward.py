"""The core as the environment of the edit model's reinforcement (design.md §63.8).

A written term is put into the temperature equation of the dual core with the coefficient profile of its offline fit,
the core runs ``days`` from a few start days of the fit years, and the reward is what the term does to that forecast:

    reward = mean over the scored fields of (E₀ − E) / E₀  −  λ · mean of max(0, A₀ − A)

E: the area-weighted squared error against ERA5 (E₀ without the term), A: the forecast anomaly's standard deviation
over the truth's (A₀ without the term). The second part is the guard of §62.17–62.19: a squared error alone rewards a
term that calms the flow, so activity lost against the core without the term costs as much as error gained. A run
that blows up is worth −1: the term has the right units and is still not integrable, which the offline score cannot
see.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.discovery import grammar as G
from ncore.discovery import periods
from ncore.discovery.eq_integral import Attached, EquationIntegral, split_terms
from ncore.discovery.pi_target import PiTarget
from ncore.dynamics.sigma_dual import BlowUp
from ncore.model.riemann_gcm import day_of_year


class CoreReward:
    def __init__(self, data: str, n_dates: int = 4, days: int = 1, bare: bool = True, lam: float = 1.0,
                 fields=(("t", 850), ("t", 500), ("z", 500)), log=print):
        self.P = PiTarget(data)
        P, fc = self.P, self.P.fc
        self.days, self.lam, self.log = int(days), float(lam), log
        dates = periods.dates_over([periods.fit_years()[-1]], n_dates + 2)[1:-1]
        self.x0, self.t0 = fc.initial_state(dates)
        self.truth = fc.truth(self.t0, self.days)
        self.clim = torch.stack([fc.climatology((self.t0 + 86400.0 * k).tolist()) for k in range(1, self.days + 1)], 1).numpy()
        # the sizes that make a coefficient of order one (as eq_select.py), on states of the same year
        s, doy, _, _ = P.states([f"{periods.fit_years()[-1]}-{m:02d}-15" for m in (1, 7)])
        self.ctx = P.context(s, doy)
        self.t_scale = P.forcing_T(s, doy).double().square().mean().sqrt()
        if bare:  # the equation-first order: the term is judged in the core alone, before any Π field
            P.core.pi = None
        L, lev = fc.L, list(fc.levels)
        self.chan = [("uvtzq".index(v) * L + lev.index(p)) for v, p in fields]
        self.w = np.cos(np.deg2rad(fc.lat))[None, :, None]
        self.base = self._score(None)
        log(f"core reward: {len(dates)} start days × {self.days} d, base error {np.round(self.base[0], 4).tolist()}, "
            f"activity {np.round(self.base[1], 3).tolist()}")

    def _score(self, att):
        fc = self.P.fc
        with torch.no_grad():
            if att is None:
                out = fc.run(self.x0, self.t0, self.days)["r0"]
            else:  # the day of year of the equation's variables moves with the lead (as eq_core.py)
                def step_log(msg):
                    att.doy = day_of_year(self.t0 + 86400.0 * int(msg.split()[1].split("/")[0]))

                att.doy = day_of_year(self.t0)
                out = fc.run(self.x0, self.t0, self.days, log=step_log)["r0"]
        if fc.failed["r0"]:
            return None
        o, t, c = (a[:, -1][:, self.chan] for a in (out, self.truth, self.clim))  # [N, F, H, W] at the last day
        err = ((o - t) ** 2 * self.w).sum((0, 2, 3)) / ((t - c) ** 2 * self.w).sum((0, 2, 3))
        act = np.sqrt(((o - c) ** 2 * self.w).sum((0, 2, 3)) / ((t - c) ** 2 * self.w).sum((0, 2, 3)))
        return err, act

    def __call__(self, expr: str, coef) -> float | None:
        """Reward of ``expr`` = Mul(c or cz, body) with its fitted coefficient(s); None when the expression is not one
        term with one coefficient (the caller keeps its offline reward)."""
        node = G.parse(G.from_text(expr))
        coef = torch.as_tensor(coef, dtype=torch.float64).flatten()
        L = self.P.fc.L
        try:
            terms = split_terms(node) if node.tok == "Mul" else []
        except ValueError:
            terms = []
        if len(terms) != 1 or coef.numel() not in (1, L):
            return None
        body = G.to_text(terms[0])
        P = self.P
        none = torch.zeros(0, dtype=torch.float64)
        g = (G.evaluate(terms[0], self.ctx, none) * torch.ones_like(self.ctx["T"])).double()
        ts = g.square().mean().sqrt().clamp_min(1e-300).expand(1, L).clone()
        eq = EquationIntegral(P, [body], ts, self.t_scale.expand(L).clone(), cond="none")
        eq.set_coef(coef.expand(L).clone()[None])
        att = Attached(P, eq)
        try:
            sc = self._score(att)
        except (BlowUp, FloatingPointError) as e:  # the integration, not the code: any other error is raised
            self.log(f"core reward: {body}: {type(e).__name__}: {str(e)[:80]}")
            sc = None
        finally:
            att.detach()
        if sc is None:
            return -1.0
        gain = float(((self.base[0] - sc[0]) / self.base[0]).mean())
        lost = float(np.maximum(0.0, self.base[1] - sc[1]).mean())
        return gain - self.lam * lost
