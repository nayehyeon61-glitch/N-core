"""Fit the Π field (design.md §22): the creation–annihilation law of the core from its past one-day residuals.

    python scripts/pi_field_fit.py collect --data data/era5_5p625_daily --out runs/pifield
    python scripts/pi_field_fit.py fit --out runs/pifield --tables docs/results/pifield/pi_field.pt

``collect`` runs the structure-preserving E2 core one day from every ``--stride``-th day of the training years and
keeps, on the σ mesh, the balanced initial state x = (ζ, T, ln pₛ), the forecast and the residual
d = analysis − forecast.
``fit`` estimates

    d = J(season, vertex) + B_n [x′, ∂_λ x′] + y ,   y ~ N(0, Q_n)        x′ = x − x̄(season, vertex)

per total wavenumber n (``ncore.stochastic.pifield``) in two forms: "day" with x = the first state of the day (the
one-day transition law) and "flow" with x = the mean state of the day ½(x₀ + forecast) (its generator, applied to
the current state at every sub-step), each with the day-to-day correlation of its random force. First on the years
before the last one, scored on the last year (out-of-sample explained variance, choice of the ridge), then on all
years for the tables that ``RiemannianGCM(pi_field={"tables": ...})`` reads. ``fit.json`` holds the scores, the
one-day energy deficit of the core per degree band and what each part of the law supplies.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ncore.dynamics.primitive import GRAVITY  # noqa: E402
from ncore.forecast import CORE_E2, Forecaster  # noqa: E402
from ncore.stochastic.kahler import P_REF, T_REF  # noqa: E402,F401
from ncore.stochastic.kahler import energy_weights as _energy_weights  # noqa: E402
from ncore.stochastic.pifield import (FIELDS, PiField, day_mean_momentum, degrees, fit_operator, mode_degrees, fit_seasonal,  # noqa: E402
                                      layout, past_momentum, season_basis)
from ncore.device import save_host  # noqa: E402

KST = dt.timezone(dt.timedelta(hours=9))


def log(msg):
    print(f"[{dt.datetime.now(KST).strftime('%H:%M:%S KST')}] {msg}", flush=True)


def core_spec() -> str:
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[])
    return "core:" + json.dumps(kw)


# ---------------------------------------------------------------------------------------------- collect
@torch.no_grad()
def collect(a):
    os.makedirs(a.out, exist_ok=True)
    world = a.world or core_spec()
    orients = json.load(open(a.orientations)) if a.orientations else None
    if orients is None:
        fc = Forecaster(a.data, {"base": world})
        models = [fc.models["base"]]
    else:
        # design.md §51: the days are shared out over several orientations of the mesh (points of SO(3)/I), batch by
        # batch, so that the law is fitted on the group average of the residuals and not on one mesh's imprint. The
        # samples are read at the vertices of the default orientation (the first one, which must be the identity)
        if not world.startswith("core:") or np.abs(np.asarray(orients[0], dtype=float)).max() > 0:
            raise ValueError("--orientations needs a core:{JSON} world and the identity as its first orientation")
        kw = json.loads(world[5:])
        fc = Forecaster(a.data, {f"o{k}": "core:" + json.dumps({**kw, "mesh_orientation": rv}) for k, rv in
                                 enumerate(orients)})
        models = [fc.models[f"o{k}"] for k in range(len(orients))]
    model = models[0]
    from ncore.manifold.symmetry import interpolation_weights

    x0_ = np.asarray(model.core.ops.mesh.xyz)
    maps = [None] + [tuple(torch.as_tensor(w) for w in interpolation_weights(np.asarray(m.core.ops.mesh.xyz),
                                                                             m.core.ops.mesh.faces, x0_))
                     for m in models[1:]]
    to_default = lambda v, k: v if maps[k] is None else (v[..., maps[k][0]] * maps[k][1].to(v)).sum(-1)  # noqa: E731
    days = []
    for y in a.years:
        n = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
        # --paired: pairs of consecutive days every 2·stride days (the same number of samples as --stride, and the
        # day-to-day correlation of the random force can still be measured)
        idx = [i for i in range(n) if i % (2 * a.stride) < 2] if a.paired and a.stride > 1 else range(0, n, a.stride)
        days += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in idx]
    last = dt.date(a.years[-1], 12, 31)
    days = [d for d in days if d < last]  # the day after the last one belongs to the test year
    if a.limit:
        days = days[:a.limit]
    path = os.path.join(a.out, "samples.pt")
    fields = tuple(a.fields.split(","))
    done = torch.load(path, weights_only=False) if os.path.exists(path) else {"dates": [], "X": [], "D": [], "F": [], "t": []}
    if tuple(done.setdefault("fields", list(fields))) != fields:
        raise ValueError(f"{path} holds the fields {done['fields']}, not {fields}")
    # the dual core (design.md §41): the law reads and writes the vertex view of the rhombus wind
    view = getattr(model.core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, fields)  # noqa: E731
    M = a.members
    if M > 1:  # an ensemble world (Itô exchange): residuals against the ensemble mean, member deviations kept in modes
        done.setdefault("E", [])
        done["members"] = M
        deg = degrees(model.core.hm_mu, float(model.core.ops.mesh.radius))
        fwd = model.core.hm_fwd[:, deg <= a.n_max]
    # continuous_mesh worlds (design.md §32): the next day continues from the mesh state itself, not from the grid
    cont = bool(getattr(model, "continuous_mesh", False))
    have = set(done["dates"])
    todo = [d for d in days if d.isoformat() not in have]
    log(f"{len(days)} initial days, {len(todo)} to run")
    t_start = time.time()
    for i0 in range(0, len(todo), a.batch):
        dd = todo[i0:i0 + a.batch]
        ko = (i0 // a.batch) % len(models)
        model = models[ko]
        view = getattr(model.core, "vertex_view", None)
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
        if getattr(model, "condensation", None) is not None:  # one-day forecasts: lead 1 for the residual closure
            model.condensation.lead = 0
        if M > 1:
            if getattr(model, "exchange", None) is not None:
                model.exchange.reset()
                model.exchange.generator = torch.Generator().manual_seed(a.seed * 100003 + i0)
            xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}
            ym = model(xm, {"time": t0.repeat_interleave(M, 0), "cosz_offsets_h": fc.cosz})
            Fm = pack(model._last[1] if cont else model.encode(ym))
            Fm = to_default(Fm, ko).view(len(dd), M, -1, fwd.shape[0])  # [n, M, P, V]
            F = Fm.mean(1)
            E = (Fm - F[:, None]) @ fwd  # [n, M, P, modes]: the members' deviations from their mean
        else:
            y = model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            F = to_default(pack(model._last[1] if cont else model.encode(y)), ko)  # as the next day's step reads it
        s0 = model.balance(model.encode(x0))
        X = to_default(pack(s0), ko)
        D = to_default(pack(model.encode(x1)), ko) - F
        ok = torch.isfinite(D).flatten(1).all(1)
        done["dates"] += [d.isoformat() for d, k in zip(dd, ok.tolist()) if k]
        done["X"].append(X[ok].float())
        done["D"].append(D[ok].float())
        done["F"].append(F[ok].float())
        done["t"].append(t0[ok])
        if len(models) > 1:
            done.setdefault("orientation", []).extend([ko] * int(ok.sum()))
        if M > 1:
            done["E"].append(E[ok].float())
        log(f"{i0 + len(dd)}/{len(todo)} ({time.time() - t_start:.0f} s), failed {int((~ok).sum())}, "
            f"rms d: ζ500 {float(D[ok][:, 6].square().mean().sqrt()):.2e} lnps {float(D[ok][:, -1].square().mean().sqrt()):.2e}")
        if (i0 // a.batch) % 4 == 3 or i0 + a.batch >= len(todo):
            save_host(done, path + ".tmp")
            os.replace(path + ".tmp", path)
    log("collected")


# ---------------------------------------------------------------------------------------------- fit
def day_of_year(t) -> torch.Tensor:
    out = []
    for v in torch.as_tensor(t, dtype=torch.float64).tolist():
        d = dt.datetime.fromtimestamp(v + 43200, tz=dt.timezone.utc)
        out.append(min(d.timetuple().tm_yday - 1, 364))
    return torch.tensor(out)


def seasonal(coef, doy):
    return torch.einsum("ns,s...->n...", season_basis(doy).to(coef), coef)


class Law:
    """The pieces of the fit on one set of samples (the mesh quantities come from the core)."""

    def __init__(self, core, n_max: int, fields=FIELDS, degree_map: str = "eigen"):
        self.core, self.n_max = core, n_max
        self.L = core.sigma.shape[0]
        self.fields = tuple(fields)
        self.rows = layout(self.fields, self.L)
        self.P = self.rows["lnps"].stop
        self.degree_map = degree_map
        deg = mode_degrees(core, degree_map)  # design.md §56: "harmonic" = the true degree of each mode
        sel = deg <= n_max
        self.deg = deg[sel]
        self.fwd, self.inv = core.hm_fwd[:, sel].double(), core.hm_inv[sel].double()
        self.lam = (float(core.ops.mesh.radius) ** 2) * core.ops.unit_xyz[:, 2]
        self.area = float(core.ops.mass.sum())

    def truncate(self, f, keep_mean):
        """f [..., P, V] projected on the modes n ≤ n_max; the n = 0 mode only where ``keep_mean`` [P] is set."""
        c = f.double() @ self.fwd
        c[..., self.deg == 0] *= keep_mean.to(c)[:, None]
        return (c @ self.inv).to(f.dtype)

    def rotate(self, x):
        return torch.cat([self.core.ops.jacobian(x[i:i + 64], self.lam) for i in range(0, len(x), 64)])

    def mean_fields(self, X, D, doy):
        keep = torch.zeros(self.P)
        for f in ("temp", "q"):  # the global mean exists for T and q only: ∫ζ dA = ∫δ dA = 0, and the law makes no mass
            if f in self.rows:
                keep[self.rows[f]] = 1
        return fit_seasonal(X, doy), self.truncate(fit_seasonal(D, doy), keep)

    def anomalies(self, X, D, doy, xbar, src, rotation, v=None, c=None):
        """Regressors [T, R, V] and targets of the law. ``rotation``: False/True (x′ alone or with ∂_λx′) or the
        tuple of regressor kinds (x, dx, ddx, v, dv, c, dc; ``v`` [T, P, V] is the conjugate momentum and ``c`` the
        anomaly of the core's own one-day change, design.md §28)."""
        kinds = rotation if isinstance(rotation, (tuple, list)) else (("x", "dx") if rotation else ("x",))
        xa = X - seasonal(xbar, doy)
        da = D - seasonal(src, doy)
        return self.pieces(xa, kinds, v, c), da

    def pieces(self, xa, kinds, v=None, c=None):
        out = {"x": xa}
        ones = torch.ones(self.P)
        for k in kinds[1:]:
            if k == "dx":
                out[k] = self.rotate(xa)
            elif k == "ddx":  # the rotation of the truncated rotation, as the model takes it (PiField.regressors)
                out[k] = self.rotate(self.truncate(out["dx"], ones))
            elif k == "v":
                out[k] = v
            elif k == "dv":
                out[k] = self.rotate(self.truncate(v, ones))
            elif k == "c":
                out[k] = c
            elif k == "dc":
                out[k] = self.rotate(self.truncate(c, ones))
            else:
                raise ValueError(f"unknown regressor {k!r}")
        return torch.cat([out[k] for k in kinds], 1) if len(kinds) > 1 else xa

    def momentum(self, X, F, lags, doy, xbar, tau):
        """The conjugate momentum of the flow form: its mean over the day of the one-day forecast X → F, started
        from the analyses of the days before (``lags`` {j: packed states of day d − j})."""
        v0 = past_momentum([X] + [lags[j] for j in sorted(lags)], xbar, doy, tau)
        return day_mean_momentum(v0, F - X, tau).to(X.dtype)

    def scales(self, reg, da):
        w = (self.core.ops.mass / self.core.ops.mass.sum()).to(reg)
        return ((reg.double() ** 2 * w).sum(-1).mean(0)).sqrt(), ((da.double() ** 2 * w).sum(-1).mean(0)).sqrt()

    def modes(self, f, scale):
        return torch.cat([(f[i:i + 128].double() / scale[:, None]) @ self.fwd for i in range(0, len(f), 128)]).float()


def explained(law, B, xh, dh, groups):
    """Out-of-sample explained fraction 1 − |d − B x|²/|d|² per group of components and per degree band."""
    pred = torch.zeros_like(dh)
    for n in range(1, law.n_max + 1):
        sel = law.deg == n
        pred[:, :, sel] = torch.einsum("pr,trm->tpm", B[n].float(), xh[:, :, sel])
    err, tot = ((dh - pred) ** 2).sum(0).double(), (dh**2).sum(0).double()  # [P, M]
    out = {}
    for g, rows in groups.items():
        out[g] = {"all": round(float(1 - err[rows].sum() / tot[rows].sum()), 4)}
        for b, (lo, hi) in {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25+": (25, 99)}.items():
            ms = (law.deg >= lo) & (law.deg <= hi)
            if bool(ms.any()):
                out[g][b] = round(float(1 - err[rows][:, ms].sum() / tot[rows][:, ms].sum()), 4)
    return out


BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25+": (25, 99)}


def lag1_per_degree(law, y, t):
    """Correlation of the random force between consecutive days, pooled over components and modes of a degree."""
    nxt = (t[1:] - t[:-1] - 86400.0).abs() < 1
    out = torch.zeros(law.n_max + 1, dtype=torch.float64)
    for n in range(1, law.n_max + 1):
        sel = law.deg == n
        a, b = y[1:][nxt][:, :, sel].double(), y[:-1][nxt][:, :, sel].double()
        out[n] = (a * b).sum() / ((a**2).sum() * (b**2).sum()).sqrt()
    return out


def residual(law, B, xh, dh):
    y = dh.clone()
    for n in range(1, law.n_max + 1):
        sel = law.deg == n
        y[:, :, sel] -= torch.einsum("pr,trm->tpm", B[n].float(), xh[:, :, sel])
    y[:, :, law.deg == 0] = 0
    return y


def growth(law, B, sx, sd, kinds=None):
    """Largest real part of the eigenvalues of the law in physical units on the state, B_x + i m B_∂λ − m² B_∂λ²
    for the zonal wavenumbers m ≤ n of each degree (per day): > 0 is stimulated creation that feeds on itself.
    (The momentum blocks are driven by the core's tendency, not by the law: they close no loop of their own.)"""
    P = law.P
    kinds = kinds or (("x", "dx") if B.shape[-1] == 2 * P else ("x",))
    blk = lambda n, k: ((B[n][:, kinds.index(k) * P:(kinds.index(k) + 1) * P]  # noqa: E731
                         * (sd[:, None] / sx[None, kinds.index(k) * P:(kinds.index(k) + 1) * P])).to(torch.complex128))
    best = (-1e9, 0, 0)
    for n in range(1, law.n_max + 1):
        for m in range(0, n + 1):
            G = blk(n, "x")
            if "dx" in kinds:
                G = G + 1j * m * blk(n, "dx")
            if "ddx" in kinds:
                G = G - m * m * blk(n, "ddx")
            ev = torch.linalg.eigvals(G)
            if float(ev.real.max()) > best[0]:
                best = (float(ev.real.max()), n, m)
    return {"max_real_per_day": round(best[0], 4), "n": best[1], "m": best[2]}


RESERVOIR = {"zeta": "KE_rot", "div": "KE_div", "temp": "APE", "q": "LE", "lnps": "PS"}


def energy_weights(law, n: int) -> torch.Tensor:
    """[P]: the moist total-energy metric on the mode coefficients of degree n (``ncore.stochastic.kahler``)."""
    return _energy_weights(law.core, law.rows, n)


def conversion_structure(law, B, Q, sx, sd, xh, xbar, src):
    """The law in the energy metric (design.md §27): Lagrangian ½(ẋ − F)ᵀQ⁻¹(ẋ − F), F = J + B[x′, ∂_λx′].

    For each band, the rate (W/m²) at which the state-dependent part moves anomaly energy into reservoir i
    (KE_rot, KE_div, APE, LE, PS) out of the regressors of reservoir j: b_ij = E Σ_{a∈i, c∈j} W_a B_ac x_a r_c, its
    antisymmetric part (b − bᵀ)/2 = conversion (energy moved between reservoirs, none made: the Ω of
    F = (Ω − Γ)∂H/∂x) and its symmetric part = generation (+) or dissipation (−) (the Γ). Also the spontaneous
    creation of the random force ½ Σ W_a Q_aa per reservoir (noise amplitude 1) and the work of the source J on the
    seasonal mean state, ⟨x̄, W J⟩ (n ≥ 1: differential heating that maintains the mean gradients, the external field)."""
    res = list(dict.fromkeys(RESERVOIR[f] for f in law.fields))
    ridx = {r: i for i, r in enumerate(res)}
    of_row = torch.tensor([ridx[RESERVOIR[f]] for f, r in law.rows.items() for _ in range(r.stop - r.start)])
    P, R = law.P, B.shape[-1]
    of_col = of_row.repeat(R // P)  # every regressor block has the layout of the state
    nres = len(res)
    bands = {**BANDS, "total": (1, 99)}
    out = {b: {"budget": torch.zeros(nres, nres, dtype=torch.float64), "noise": torch.zeros(nres, dtype=torch.float64),
               "mean_work": torch.zeros(nres, dtype=torch.float64)} for b in bands}
    day = 86400.0
    doy = torch.arange(0, 365, 15)
    xb = seasonal(xbar, doy).double() @ law.fwd  # [K, P, M]
    jb = seasonal(src, doy).double() @ law.fwd
    for n in range(1, law.n_max + 1):
        sel = law.deg == n
        if not bool(sel.any()):
            continue
        W = energy_weights(law, n)
        r = xh[:, :, sel].double() * sx[None, :, None]  # physical regressors [T, R, m]
        Cxr = torch.einsum("tam,tcm->ac", r[:, :P], r) / r.shape[0]  # [P, R], summed over the modes of degree n
        Bp = sd[:, None] * B[n].double() / sx[None, :]  # per day
        contrib = W[:, None] * Bp * Cxr / law.area / day  # W/m²
        blk = torch.zeros(nres, nres, dtype=torch.float64)
        blk.index_put_((of_row[:, None].expand(P, R), of_col[None, :].expand(P, R)), contrib, accumulate=True)
        qn = 0.5 * W * Q[n].diagonal().double() * sd**2 * int(sel.sum()) / law.area / day
        nz = torch.zeros(nres, dtype=torch.float64).index_add_(0, of_row, qn)
        mw = (W[None, :, None] * xb[:, :, sel] * jb[:, :, sel]).sum(-1).mean(0) / law.area / day
        mwr = torch.zeros(nres, dtype=torch.float64).index_add_(0, of_row, mw)
        for b, (lo, hi) in bands.items():
            if lo <= n <= hi:
                out[b]["budget"] += blk
                out[b]["noise"] += nz
                out[b]["mean_work"] += mwr
    rep = {"reservoirs": res, "units": "W/m²; budget[i][j] = energy into reservoir i from the regressors of reservoir j"}
    for b, v in out.items():
        bud = v["budget"]
        rep[b] = {"budget": [[round(float(x), 5) for x in row] for row in bud],
                  "conversion": [[round(float(x), 5) for x in row] for row in (bud - bud.T) / 2],
                  "into": {r: round(float(bud[i].sum()), 5) for r, i in ridx.items()},
                  "via_conversion": {r: round(float(((bud - bud.T) / 2)[i].sum()), 5) for r, i in ridx.items()},
                  "via_generation": {r: round(float(((bud + bud.T) / 2)[i].sum()), 5) for r, i in ridx.items()},
                  "noise_creation": {r: round(float(v["noise"][i]), 5) for r, i in ridx.items()},
                  "source_work_on_mean": {r: round(float(v["mean_work"][i]), 5) for r, i in ridx.items()}}
    return rep


def past_states(a, dates, fields, n_back: int = 3) -> dict:
    """{j: packed states [T, P, V] of the day d − j} for the sample dates (cached in OUT/lags.pt): the analyses as
    the collection read them (encoded and balanced by the world of the samples)."""
    path = os.path.join(a.out, "lags.pt")
    if os.path.exists(path):
        lg = torch.load(path, weights_only=False)
        if lg.get("dates") == list(dates) and set(lg["lags"]) >= set(range(1, n_back + 1)):
            return {j: lg["lags"][j] for j in range(1, n_back + 1)}
    wpath = os.path.join(a.out, "world_collect.txt")
    world = a.world or (open(wpath).read().strip() if os.path.exists(wpath) else core_spec())
    fc = Forecaster(a.data, {"base": world}, device="cpu")  # part of the fit (a regression on the host; §64)
    model = fc.models["base"]
    lags = {}
    for j in range(1, n_back + 1):
        out = []
        for i in range(0, len(dates), 32):
            dd = [(dt.date.fromisoformat(d) - dt.timedelta(days=j)).isoformat() for d in dates[i:i + 32]]
            x0, _ = fc.initial_state(dd)
            st = model.balance(model.encode(x0))
            st = model.core.vertex_view(st) if hasattr(model.core, "vertex_view") else st
            out.append(PiField.pack(st, fields).float())
        lags[j] = torch.cat(out)
        log(f"analyses of day d − {j}: {tuple(lags[j].shape)}")
    save_host({"dates": list(dates), "lags": lags}, path)
    return lags


def fit(a):
    smp = torch.load(os.path.join(a.out, "samples.pt"), weights_only=False)
    X, D, F, t = torch.cat(smp["X"]), torch.cat(smp["D"]), torch.cat(smp["F"]), torch.cat(smp["t"])
    if a.every > 1:  # a thinned fit (tests): every k-th sample
        X, D, F, t = X[::a.every], D[::a.every], F[::a.every], t[::a.every]
        smp["dates"] = smp["dates"][::a.every]
        smp.pop("E", None)
    doy = day_of_year(t)
    year = torch.tensor([int(d[:4]) for d in smp["dates"]])
    log(f"{len(X)} samples, years {sorted(set(year.tolist()))}")
    wpath = os.path.join(a.out, "world_collect.txt")  # the samples' world: its layers set the components (17 → 35)
    world = a.world or (open(wpath).read().strip() if os.path.exists(wpath) else core_spec())
    # the fit is a regression on stored samples: it stays on the host whatever NCORE_DEVICE is (design.md §64)
    fc = Forecaster(a.data, {"base": world}, device="cpu")
    core = fc.models["base"].core
    fields = tuple(smp.get("fields", FIELDS))
    law = Law(core, a.n_max, fields, a.degree_map)
    L, P = law.L, law.P
    groups = dict(law.rows)
    report = {"samples": len(X), "n_max": a.n_max, "components": P, "fields": list(fields)}
    # the state each form is regressed on: the first state of the day, or the mean state of the day
    states = {"day": X, "flow": (X + F) / 2}

    # ---- out-of-sample: every piece from the years before the last, scored on the last
    tr, te = year < year.max(), year == year.max()
    if not bool(tr.any()):  # one year only: the last third of the samples is the test set
        te = torch.arange(len(year)) >= 2 * len(year) // 3
        tr = ~te
    w = (core.ops.mass / core.ops.mass.sum()).double()
    _, src = law.mean_fields(X[tr], D[tr], doy[tr])
    d_te = D[te].double()
    res_src = d_te - seasonal(src, doy[te]).double()
    report["source_explained_test"] = {g: round(float(1 - (res_src[:, r] ** 2 * w).sum() / (d_te[:, r] ** 2 * w).sum()), 4)
                                       for g, r in groups.items()}
    log(f"source alone, test year: {report['source_explained_test']}")
    del d_te, res_src
    report["operator_explained_test"] = {}
    chosen = {}
    # the regressor sets compared (default: x′ alone and with its rotation ∂_λx′; --sets adds ∂_λ²x′ and the conjugate
    # momentum Π with its rotation, design.md §28) and, for the sets with Π, its lifetimes
    sets = [tuple(v.split(",")) for v in (a.sets or ["x", "x,dx"])]
    if a.rotation is not None:
        sets = [("x", "dx") if a.rotation else ("x",)]
    uses_v = lambda kinds: "v" in kinds or "dv" in kinds  # noqa: E731
    uses_c = lambda kinds: "c" in kinds or "dc" in kinds  # noqa: E731
    # the core's own one-day change as an anomaly about its seasonal mean (its drift): the regressor of the metric part
    change = lambda rows: (F - X) - seasonal(fit_seasonal((F - X)[rows], doy[rows]), doy)  # noqa: E731
    lags = None
    if any(uses_v(k) for k in sets):
        lags = past_states(a, smp["dates"], fields)
        if a.every > 1:
            raise ValueError("--every with the conjugate momentum is not supported (the lags follow the samples)")
    for form, S in states.items():
        best = None
        xbar, _ = law.mean_fields(S[tr], D[tr], doy[tr])
        # the momentum lives during the day: the flow form only. The day form is offered the same sets without it
        cand = sets if form == "flow" else list(dict.fromkeys(
            tuple(k for k in ks if k not in ("v", "dv", "c", "dc")) for ks in sets))
        for kinds in cand:
            cc = change(tr) if uses_c(kinds) else None
            for tau in (a.tau_p if uses_v(kinds) else [None]):
                v = law.momentum(X, F, lags, doy, xbar, tau) if tau is not None else None
                sub = lambda z, rows: None if z is None else z[rows]  # noqa: E731
                reg, da = law.anomalies(S[tr], D[tr], doy[tr], xbar, src, kinds, sub(v, tr), sub(cc, tr))
                sx, sd = law.scales(reg, da)
                xh, dh = law.modes(reg, sx), law.modes(da, sd)
                reg_te, da_te = law.anomalies(S[te], D[te], doy[te], xbar, src, kinds, sub(v, te), sub(cc, te))
                xh_te, dh_te = law.modes(reg_te, sx), law.modes(da_te, sd)
                del reg, da, reg_te, da_te, v
                for ridge in a.ridges:
                    B, Q, r2 = fit_operator(xh, dh, law.deg, a.n_max, ridge)
                    ex = explained(law, B, xh_te, dh_te, groups)
                    score = float(np.mean([ex[g]["all"] for g in groups]))
                    old_key = kinds in (("x",), ("x", "dx"))  # the keys of the earlier reports
                    key = (f"{form},rotation={int(len(kinds) > 1)},ridge={ridge}" if old_key else
                           f"{form},{'+'.join(kinds)}" + (f",tau={tau}" if tau is not None else "") + f",ridge={ridge}")
                    report["operator_explained_test"][key] = {**ex, "train_r2": {g: round(float(r2[1:, r].mean()), 4)
                                                                                 for g, r in groups.items()}}
                    log(f"{key}: test {({g: ex[g]['all'] for g in groups})} train "
                        f"{report['operator_explained_test'][key]['train_r2']}")
                    if best is None or score > best[0]:
                        best = (score, kinds, ridge, tau)
                del xh, dh, xh_te, dh_te
        chosen[form] = {"regressors": list(best[1]), "rotation": "dx" in best[1], "tau_p": best[3],
                        "ridge": best[2] if a.ridge is None else a.ridge, "test_score": round(best[0], 4)}
    report["chosen"] = chosen
    log(f"chosen: {chosen}")

    # ---- the laws from all years
    xbar0, src = law.mean_fields(X, D, doy)
    tables = {"n_max": a.n_max, "degree_map": a.degree_map, "xbar": xbar0.float(), "src": src.float(), "years": sorted(set(year.tolist())),
              "core": core_spec(), "fields": list(fields)}
    # an ensemble world (core v6: the Itô exchange makes its own spread): covariance of the members about their mean
    # per degree, physical units [n_max+1, P, P]. The Π field's random force then has to supply only the rest:
    # Var(analysis − mean of M) = model error + C/M, and a member's spread is C + Q_Π, so Q_Π = Q − (1 + 1/M) C
    C_ens, Mm = None, int(smp.get("members", 1))
    if "E" in smp and Mm > 1:
        C_ens = torch.zeros(a.n_max + 1, P, P, dtype=torch.float64)
        cnt = torch.zeros(a.n_max + 1, dtype=torch.float64)
        for Eb in smp["E"]:
            Eb = Eb.double()[..., :len(law.deg)]  # [n, M, P, modes]; modes sorted by degree (a fit with fewer degrees)
            for n in range(1, a.n_max + 1):
                sel = law.deg == n
                e = Eb[..., sel].permute(0, 1, 3, 2).reshape(-1, P)
                C_ens[n] += e.T @ e
                cnt[n] += Eb.shape[0] * (Mm - 1) * int(sel.sum())
        C_ens[1:] /= cnt[1:, None, None]
        report["ensemble_members"] = Mm
        if a.ens_scale != 1.0:  # the world will run with its noise energy scaled by this factor (design.md §33.8): at one
            C_ens *= a.ens_scale  # day the members' deviations are linear in the noise amplitude, so C scales with it
            report["ensemble_scale"] = a.ens_scale
    keep = {}
    for form, S in states.items():
        kinds, ridge, tau = tuple(chosen[form]["regressors"]), chosen[form]["ridge"], chosen[form]["tau_p"]
        rotation = "dx" in kinds
        # one seasonal mean for both forms: the forecast reads the anomaly of its current state from ``xbar``
        v = law.momentum(X, F, lags, doy, xbar0, tau) if tau is not None else None
        cc = None
        if uses_c(kinds):  # the metric part: the model reads the anomaly of its own change about this drift
            tables["drift"] = fit_seasonal(F - X, doy).float()
            cc = (F - X) - seasonal(tables["drift"].to(X), doy)
        reg, da = law.anomalies(S, D, doy, xbar0, src, kinds, v, cc)
        del v, cc
        sx, sd = law.scales(reg, da)
        xh, dh = law.modes(reg, sx), law.modes(da, sd)
        del reg, da
        B, Q, r2 = fit_operator(xh, dh, law.deg, a.n_max, ridge)
        y = residual(law, B, xh, dh)
        lag1 = lag1_per_degree(law, y, t)
        tables[form] = {"B": B, "Q": Q, "sx": sx, "sd": sd, "lag1": lag1, "rotation": rotation, "ridge": ridge,
                        "regressors": list(kinds), "tau_p": tau}
        if C_ens is not None:
            Cf = C_ens / torch.outer(sd, sd)[None]  # in the units of the fit
            Qp = torch.zeros_like(Q)
            share = []
            for n in range(1, a.n_max + 1):
                ev, U = torch.linalg.eigh(Q[n] - (1 + 1 / Mm) * Cf[n])
                Qp[n] = (U * ev.clamp_min(0.02 * float(ev.clamp_min(0).mean()) if bool((ev > 0).any()) else 0.0)) @ U.T
                share.append(round(float(((1 + 1 / Mm) * Cf[n]).trace() / Q[n].trace()), 4))
            tables[form].update(Q=Qp, Q_residual=Q, C_ensemble=Cf)
            report[f"{form}_ensemble_share_of_residual"] = share  # per degree 1 … n_max
            Q = Qp
        report[form] = {
            "train_r2": {g: [round(float(v), 4) for v in r2[:, r].mean(1)] for g, r in groups.items()},
            "lag1": [round(float(v), 4) for v in lag1],
            "growth": growth(law, B, sx, sd, kinds),
        }
        log(f"{form}: growth {report[form]['growth']}, lag-1 of the random force n=1,5,10,20,{a.n_max}: "
            f"{[round(float(lag1[n]), 3) for n in (1, 5, 10, 20, a.n_max) if n <= a.n_max]}")
        keep[form] = (B, Q, sx, sd, xh)
        del dh, y
    os.makedirs(os.path.dirname(os.path.abspath(a.tables)), exist_ok=True)
    save_host(tables, a.tables)
    log(f"tables → {a.tables} ({os.path.getsize(a.tables) / 1e6:.1f} MB)")

    # ---- the one-day deficit of the core and what each part of the law supplies (the day form), per degree band:
    #   E(x_f + d) − E(x_f), E the kinetic energy ½ψζ of the layers (W/m²) or the temperature variance (K²/day),
    #   added in the order source J, state-dependent part B x, random force y: the last is split into E(y) (what an
    #   independent draw supplies: spontaneous creation) and the cross term with the forecast (not representable)
    B, Q, sx, sd, xh = keep["day"]
    ps_bar = float(torch.exp(xbar0[0, -1].double()) @ w)
    dm = core.dsigma.double() * ps_bar / GRAVITY  # kg/m² per layer
    a2 = float(core.ops.mesh.radius) ** 2
    nz = law.deg > 0
    wk = torch.zeros(len(law.deg), dtype=torch.float64)
    wk[nz] = a2 / (law.deg[nz].double() * (law.deg[nz].double() + 1)) / 2
    Wk = dm[:, None] * wk[None, :] / law.area / 86400.0  # ζ coefficient² → W/m² [L, M]
    Wt = core.dsigma.double()[:, None] * torch.ones(len(law.deg), dtype=torch.float64)[None, :] / law.area  # T² → K²/day
    Wq = Wt * 1e6  # q² → (g/kg)²/day
    kin = [law.rows[f] for f in ("zeta", "div") if f in law.rows]
    parts = [("kinetic", kin, Wk), ("temp", [law.rows["temp"]], Wt)] + ([("q", [law.rows["q"]], Wq)] if "q" in law.rows else [])
    acc = {m: {k: torch.zeros(len(law.deg), dtype=torch.float64)
               for k in ("deficit", "source", "state", "y2", "level", "spread", "y2_pi")} for m, _, _ in parts}
    if C_ens is not None:  # per sample: what the members' spread holds (a member's energy above that of the mean) and
        for n in range(1, a.n_max + 1):  # what the Π field's own random force supplies, Σ_l C_ll W_lk over the modes k
            sel = law.deg == n
            for m, rl, W in parts:
                qp = Q[n].diagonal() * sd**2
                for rows in rl:
                    acc[m]["spread"][sel] += len(X) * (C_ens[n].diagonal()[rows, None] * W[:, sel]).sum(0)
                    acc[m]["y2_pi"][sel] += len(X) * (qp[rows, None] * W[:, sel]).sum(0)
    for i in range(0, len(X), 128):
        sl = slice(i, i + 128)
        fh = F[sl].double() @ law.fwd
        dh_p = D[sl].double() @ law.fwd
        jh = seasonal(src, doy[sl]).double() @ law.fwd
        bx = torch.zeros_like(dh_p)
        for n in range(1, a.n_max + 1):
            sel = law.deg == n
            bx[:, :, sel] = torch.einsum("pr,trm->tpm", B[n], xh[sl][:, :, sel].double()) * sd[None, :, None]
        yh = dh_p - jh - bx
        for m, rl, W in parts:
            e = lambda c: sum(((c[:, rows] ** 2) * W[None]).sum((0, 1)) for rows in rl)  # noqa: E731
            acc[m]["level"] += e(fh)
            acc[m]["deficit"] += e(fh + dh_p) - e(fh)
            acc[m]["source"] += e(fh + jh) - e(fh)
            acc[m]["state"] += e(fh + jh + bx) - e(fh + jh)
            acc[m]["y2"] += e(yh)
    for m, unit in [("kinetic", "wm2"), ("temp", "k2_day")] + ([("q", "g2kg2_day")] if "q" in law.rows else []):
        out = {}
        for b, (lo, hi) in {**BANDS, "total": (1, 99)}.items():
            ms = (law.deg >= lo) & (law.deg <= hi)
            v = {k: float(acc[m][k][ms].sum()) / len(X) for k in acc[m]}
            out[b] = {"deficit": round(v["deficit"], 5), "source": round(v["source"], 5), "state": round(v["state"], 5),
                      "spontaneous": round(v["y2"], 5),
                      "cross": round(v["deficit"] - v["source"] - v["state"] - v["y2"], 5),
                      "level": round(v["level"] * (86400.0 if m == "kinetic" else 1.0), 3)}
            if C_ens is not None:  # the deficit of a member (= of the mean − the spread) and the Π field's supply
                out[b].update(ensemble_spread=round(v["spread"], 5), deficit_member=round(v["deficit"] - v["spread"], 5),
                              spontaneous_pi=round(v["y2_pi"], 5))
        report[f"{m}_{unit}"] = out
    report["level_units"] = {"kinetic": "J/m² of the forecast in the band", "temp": "K² (σ-mean variance)",
                             "q": "(g/kg)² (σ-mean variance)"}
    # the random force scaled so that creation supplies the cross term too: then source + state part + creation equals
    # the measured one-day kinetic-energy deficit of the core (``PiField(noise=...)``, design.md §22.6)
    kt = report["kinetic_wm2"]["total"]
    report["energy_closing_noise"] = round(math.sqrt(max(kt["spontaneous"] + kt["cross"], 0.0) / kt["spontaneous"]), 4)
    if C_ens is not None:  # with an ensemble world the Π field closes only what a member still lacks
        need = kt["deficit_member"] - kt["source"] - kt["state"]
        report["energy_closing_noise"] = round(math.sqrt(max(need, 0.0) / max(kt["spontaneous_pi"], 1e-12)), 4)
    # Onsager check (day form, physical units): kinetic matrix γ_n = −B_n C_n (ẋ = −γ X, X = C⁻¹x): the share of its
    # antisymmetric part (non-dissipative: rotation, waves) and the share of damping in its symmetric part
    ons = []
    for n in range(1, a.n_max + 1):
        sel = law.deg == n
        Xn = xh[:, :P, sel].double().permute(0, 2, 1).reshape(-1, P)
        C = Xn.T @ Xn / Xn.shape[0]
        g = -(B[n][:, :P] * (sd[:, None] / sx[None, :P])) @ (C * sx[:P, None] * sx[None, :P])
        sc = torch.sqrt(torch.outer(g.diagonal().abs(), g.diagonal().abs())).clamp_min(1e-300)
        gs, ga = (g + g.T) / 2 / sc, (g - g.T) / 2 / sc
        ev = torch.linalg.eigvalsh(gs)
        ons.append({"n": n, "antisym_share": round(float(ga.norm() ** 2 / (ga.norm() ** 2 + gs.norm() ** 2)), 4),
                    "damping_share": round(float(ev.clamp_min(0).sum() / ev.abs().sum()), 4)})
    report["onsager"] = ons
    for form in keep:
        B_, Q_, sx_, sd_, xh_ = keep[form]
        report[f"conversion_{form}"] = conversion_structure(law, B_, Q_, sx_, sd_, xh_, xbar0, src)
        cv = report[f"conversion_{form}"]["total"]
        log(f"{form} law, all bands (W/m²): into {cv['into']}, by conversion {cv['via_conversion']}, "
            f"by generation {cv['via_generation']}, source work on the mean {cv['source_work_on_mean']}")
    json.dump(report, open(a.report or os.path.join(a.out, "fit.json"), "w"), indent=1)
    log(f"kinetic (W/m²): {report['kinetic_wm2']}")
    log(f"temperature variance (K²/day): {report['temp_k2_day']['total']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    c.add_argument("--out", required=True)
    c.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017])
    c.add_argument("--stride", type=int, default=1)
    c.add_argument("--batch", type=int, default=24)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--paired", action="store_true", help="with --stride k: pairs of consecutive days every 2k days")
    c.add_argument("--members", type=int, default=1, help="members per initial day (a world with noise)")
    c.add_argument("--n-max", type=int, default=30, help="degrees kept for the member deviations")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--world", default=None, help="forecast world spec instead of the pure core (e.g. a hybrid checkpoint)")
    c.add_argument("--orientations", default=None,
                   help="JSON list of mesh rotation vectors (the first = [0, 0, 0]): batches cycle over them (§51)")
    c.add_argument("--fields", default=",".join(FIELDS),
                   help="state components of the law, layered fields then lnps (all: zeta,div,temp,q,lnps)")
    f = sub.add_parser("fit")
    f.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    f.add_argument("--out", required=True)
    f.add_argument("--tables", required=True)
    f.add_argument("--n-max", type=int, default=30)
    f.add_argument("--degree-map", default="eigen", choices=("eigen", "harmonic"),
                   help="degree of each mode: from its eigenvalue, or the true spherical-harmonic degree (§56)")
    f.add_argument("--every", type=int, default=1, help="use every k-th sample only (a quick test)")
    f.add_argument("--ridges", type=float, nargs="+", default=[0.01, 0.05, 0.2, 1.0])
    f.add_argument("--ridge", type=float, default=None, help="override the ridge chosen on the test year")
    f.add_argument("--rotation", type=int, default=None, help="override: 1/0 with/without the ∂_λ regressors")
    f.add_argument("--sets", nargs="+", default=None, metavar="KINDS",
                   help="regressor sets to compare on the test year, each a comma list of x, dx (∂_λx′), ddx (∂_λ²x′), "
                        "c, dc (the core's own one-day change and its rotation: the metric part, flow form only), "
                        "v (the conjugate momentum Π), dv (∂_λΠ); default: x and x,dx (design.md §28)")
    f.add_argument("--tau-p", nargs="+", type=float, default=[0.5], help="lifetimes of Π (days) to compare")
    f.add_argument("--report", default=None, help="where the report goes (default OUT/fit.json)")
    f.add_argument("--ens-scale", type=float, default=1.0,
                   help="scale the members' covariance (the world's noise energy will be scaled by this factor)")
    f.add_argument("--world", default=None, help="the world of the samples (for the analyses of the days before); "
                                                  "default OUT/world_collect.txt")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    {"collect": collect, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
