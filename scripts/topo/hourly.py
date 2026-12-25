"""The first day in hours: the day's integral cut into short steps from 6-hourly states (design.md §65.30).

감자 (2026-12-24 00:14, 00:18 KST): the error of the first day is large, so do not integrate a whole day at once but in
units of hours, and bring in data assimilation for the physical situation (Evensen, *Data Assimilation: The Ensemble
Kalman Filter*, 2nd ed. 2009, ch. 12: the state augmented with a time-correlated model error, both updated by the
observations, eq. 12.21).

What the core did until now: it starts from the DAILY MEAN of day d (00, 06, 12, 18 UTC, centred at 09 UTC), makes one
step of 24 h (16 sub-steps of 90 min) and is compared with the daily mean of day d + 1. The data inside the day are
6-hourly, so the same information allows a start from the last analysis of the day (18 UTC) and the mean of the four
states the forecast passes through at 00, 06, 12, 18 UTC of day d + 1.

modes
  starts write the snapshots of one UTC hour of every day (``--hour``, 18: the last analysis of a day) as a daily data
         set, the starts of the worlds that average the states a day passes through (``day_means`` of the model)
  grow   errors of forecasts by 6-hour steps from snapshots and of the daily mean they give, beside the daily-mean start
  shock  how the error grows hour by hour from an analysis, split into the part every start repeats (the core moving to
         its own balance) and the rest, for the initialisations of ``--inits``
  cycle  an assimilation run over the hours before the start: the core is pulled to the 6-hourly analyses (nudging), so
         it arrives in its own balance and shows how much it had to be corrected (the model error q of eq. 12.21);
         the forecast starts from there and keeps q as a forcing
  steps  the core's error of every single 6-hour step of a year from the analyses (what an assimilation cycle calls the
         innovation), in the Π field's modes: residual and start state [step, row, mode], grid errors of the scored fields
  memory what fixes those errors: the hour of the day and the season, the errors of the steps before (the augmented
         state of an assimilation: a model error with a memory), the state itself
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
VARS6 = ("u", "v", "t", "q", "z", "sp", "t2m")
#: the start of a forecast of day d + 1: hours after 00 UTC of day d of the start and of the four states whose mean is
#: the forecast; "12" is the protocol of the WeatherBench 2 models in design.md §52.1, "18" uses exactly the data the
#: daily mean of day d is made of
STARTS = {"day": None, "12": 12, "18": 18}


def snapshots(root: str, when: list[dt.datetime]):
    """The 6-hourly ERA5 states at the UTC times ``when``: {variable: [B, (levels,) lat, lon]}."""
    import torch
    out = {v: [] for v in VARS6}
    for t in when:
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        for v in VARS6:
            out[v].append(np.array(np.load(os.path.join(root, str(t.year), f"{v}.npy"), mmap_mode="r")[i]))
    return {v: torch.from_numpy(np.stack(x)) for v, x in out.items()}


def fields(fc):
    """name → (variable, level index) of the scored fields."""
    lev = [int(x) for x in fc.levels]
    return {"z500": ("z", lev.index(500)), "t850": ("t", lev.index(850)), "t500": ("t", lev.index(500)),
            "u250": ("u", lev.index(250)), "u850": ("u", lev.index(850)), "q700": ("q", lev.index(700)), "sp": ("sp", None)}


def square_error(y, x, pick, lat):
    """Area-mean squared error [B] of one scored field."""
    import torch
    v, k = pick
    e = (y[v] - x[v].to(y[v])).double().cpu()
    e = (e if k is None else e[:, k]).square().mean(-1)
    w = torch.cos(torch.deg2rad(torch.as_tensor(np.asarray(lat, float))))
    return ((e * w).sum(-1) / w.sum()).numpy()


def setup(a):
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm
    fc, pi, js = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=os.path.join(ROOT, a.daily)))
    m = fc.models["w"]
    pi.noise, pi.ledger_every, m.exchange = 0.0, 0, None  # the law alone, as the warm start runs it
    return fc, pi, m


class Steps:
    """The model made to run in steps of ``hours`` with sub-steps of ``minutes``; the law on or off."""

    def __init__(self, m, hours: float, minutes: float, law: bool):
        self.m, self.new = m, (hours * 3600.0, max(1, round(hours * 60.0 / minutes)), m.core.pi if law else None)

    def __enter__(self):
        m = self.m
        self.old = (m.step_seconds, m.n_substeps, m.core.pi)
        m.step_seconds, m.n_substeps, m.core.pi = self.new
        return m

    def __exit__(self, *_):
        self.m.step_seconds, self.m.n_substeps, self.m.core.pi = self.old


def run_hours(m, pi, fc, x, start: list[dt.datetime], n: int, hours: float = 6.0, mesh=None):
    """``n`` steps of ``hours`` from the state ``x`` at the times ``start``: the list of the grid states. ``mesh``: the
    model's own state at the start; the forecast is then x + (the change of the model from ``mesh``)."""
    import torch
    t0 = torch.tensor([t.replace(tzinfo=dt.timezone.utc).timestamp() for t in start], dtype=torch.float64)
    pi.reset()
    m._last = None if mesh is None else (x, mesh)
    out, state = [], x
    for j in range(n):
        # the season of a daily record is read at its middle (``day_of_year`` adds 12 h): the step's middle here
        state = m(state, {"time": t0 + 3600.0 * hours * (j + 0.5) - 43200.0, "cosz_offsets_h": fc.cosz})
        out.append(state)
    return out


class Nudge:
    """``RiemannianGCM.physics`` of an assimilation run: the state is pulled to the analyses, interpolated in time
    between the 6-hourly ones, at the rate 1/``tau`` (hours). What it adds per second, averaged from ``keep_from``
    hours on, is the model's error as a tendency."""

    def __init__(self, goals, step: float, tau: float, keep_from: float):
        self.goals, self.step, self.tau, self.keep_from = goals, step, tau, keep_from
        self.t, self.sum, self.n = 0.0, None, 0

    def __call__(self, s, model, forcings):
        mid = self.t + 0.5 * self.step
        i = min(int(mid // 6), len(self.goals) - 2)
        w = mid / 6 - i
        add = s.map(lambda a, g0, g1: ((1 - w) * g0 + w * g1 - a) / (3600.0 * self.tau), self.goals[i], self.goals[i + 1])
        if self.t >= self.keep_from - 1e-6:
            self.sum = add if self.sum is None else self.sum + add
            self.n += 1
        self.t += self.step
        return add

    def error(self):
        return self.sum.map(lambda a: a / self.n)


class Keep:
    """``RiemannianGCM.physics`` of a forecast that keeps the assimilation's model error: q e^{−t/τ} (``tau`` hours; 0:
    no decay), held over every step."""

    def __init__(self, q, step: float, tau: float, gain: float = 1.0, wind: float = 1.0):
        self.q, self.step, self.tau, self.gain, self.t = q, step, tau, gain, 0.0
        if wind != 1.0:
            self.q = type(q)(wind * q.u, q.temp, q.q, q.lnps)

    def __call__(self, s, model, forcings):
        f = self.gain * (1.0 if self.tau <= 0 else float(np.exp(-(self.t + 0.5 * self.step) / self.tau)))
        self.t += self.step
        return self.q.map(lambda a: f * a)


def cycle(a):
    """Forecasts of the daily means of day d + 1 … d + ``--days`` from 18 UTC of every ``--every``-th day d, for the
    ``--starts`` (start:forcing:law|pure). start "cold[hours]": the analysis, balanced (hours: the longest period of the
    gravity waves the balance takes in, 12 without a number); "calm": the analysis without the standing part of its hour
    (``starts --calm``); "cycled": where the assimilation run of ``--spin`` hours arrived. forcing "0": none; "q[hours][-u]": the model error the last 24 h of that run asked for, decaying with that
    time (no number: kept as it is), "-u" without its wind part."""
    import torch
    fc, pi, m = setup(a)
    six, pick = os.path.join(ROOT, a.six), fields(fc)
    first = dt.datetime(a.year, 1, 1)
    days = [first + dt.timedelta(days=i) for i in range(3 + a.offset, 364 - a.days, a.every)]
    runs = [r.split(":") for r in a.starts.split(",")]
    names = [":".join(r) for r in runs]
    E = {n: {g: [] for g in pick} for n in names}
    cutoff = m.init_cutoff_h
    still = None
    if any(r[0] == "calm" for r in runs):
        still = copy.copy(fc)
        still.starts = os.path.join(ROOT, "data/era5_5p625_18utc_calm")
    t0 = time.time()
    with torch.no_grad():
        for i0 in range(0, len(days), a.batch):
            ds = days[i0:i0 + a.batch]
            at = lambda h: [d + dt.timedelta(hours=h) for d in ds]  # noqa: E731, B023
            goal = [fc.initial_state([(d + dt.timedelta(days=k)).date().isoformat() for d in ds])[0] for k in range(1, a.days + 1)]
            xs = [snapshots(six, at(18 - a.spin + 6 * j)) for j in range(a.spin // 6 + 1)]
            enc = [m.encode(x) for x in xs]
            calm = still.initial_state([d.date().isoformat() for d in ds])[0] if still is not None else None
            came = {}
            for law in {r[2] for r in runs if r[0] == "cycled" or r[1] != "0"}:
                with Steps(m, a.minutes / 60, a.minutes, law == "law"):
                    m.physics = Nudge(enc, a.minutes / 60, a.tau, a.spin - 24)
                    run_hours(m, pi, fc, xs[0], at(18 - a.spin), round(a.spin * 60 / a.minutes), a.minutes / 60)
                    came[law] = (m._last[1], m.physics.error())
            for (start, force, law), name in zip(runs, names):
                m.physics = None
                if force != "0":
                    m.physics = Keep(came[law][1], 6.0, float(force[1:].replace("-u", "") or 0), a.gain, 0.0 if force.endswith("-u") else 1.0)
                m.init_cutoff_h = float(start[4:]) if start.startswith("cold") and start[4:] else cutoff
                with Steps(m, 6.0, a.minutes, law == "law"):
                    ys = run_hours(m, pi, fc, calm if start == "calm" else xs[-1], at(18), 4 * a.days, mesh=came[law][0] if start == "cycled" else None)
                m.init_cutoff_h = cutoff
                for g, p in pick.items():
                    E[name][g].append(np.stack([square_error({p[0]: torch.stack([y[p[0]] for y in ys[4 * k:4 * k + 4]]).mean(0)}, goal[k], p, fc.lat)
                                                for k in range(a.days)], 1))
            m.physics = None
            print(f"{min(i0 + a.batch, len(days))}/{len(days)} days ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    np.savez(os.path.join(ROOT, a.out, f"cycle_{a.year}{'_' + a.tag if a.tag else ''}.npz"), dates=np.array([d.date().isoformat() for d in days]),
             runs=np.array(names), fields=np.array(list(pick)), err=np.array([[np.concatenate(E[n][g]) for g in pick] for n in names]),
             arg=json.dumps(vars(a)))
    cycle_score(a)


def cycle_score(a):
    """rmse of the daily means by day for every run of ``--tag T1,T2,…`` (pieces of one experiment read together) with
    the ratio to the first run and a paired bootstrap over the dates."""
    zs = [np.load(os.path.join(ROOT, a.out, f"cycle_{a.year}{'_' + t if t else ''}.npz")) for t in a.tag.split(",")]
    names, flds = list(zs[0]["runs"]), list(zs[0]["fields"])
    err = np.concatenate([z["err"] for z in zs], 2)  # [run, field, date, day]
    n = err.shape[2]
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    print(f"{n} dates; rmse of the daily means by day (ratio to {names[0]}; * = the 95 % interval leaves 1)")
    for j, g in enumerate(flds):
        for i, nm in enumerate(names):
            cells = []
            for k in range(err.shape[3]):
                x, y = err[i, j, :, k], err[0, j, :, k]
                lo, hi = np.percentile(np.sqrt(x[idx].mean(1) / y[idx].mean(1)), [2.5, 97.5])
                cells.append(f"{np.sqrt(x.mean()):9.4g} {np.sqrt(x.mean() / y.mean()):.3f}{'*' if lo > 1 or hi < 1 else ' '}")
            print(f"  {g:5s} {nm:18s}" + " ".join(cells))


def tide_season(n):
    """[n, 5]: what the standing tide of an hour is written in, day by day from 1 January: its mean, its annual and its half-annual cycle."""
    w = 2 * np.pi * np.arange(n) / 365.25
    return np.stack([np.ones(n), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1)


def streamed(workers: int = 8):
    """A function (year, variable) → [T, (levels,) lat, lon]: the 6-hourly states of a year straight from the public archive."""
    from ncore.data import wb2_download as wb
    meta, names = wb._meta(), {short: name for name, short in {**wb.LEVEL_VARS, **wb.SURFACE_VARS}.items()}
    span = functools.lru_cache(None)(lambda y: wb._time_index(meta, y))
    return lambda y, v: wb._fetch_range(names[v], meta, *span(y), workers)


def starts(a):
    """``data/era5_5p625_<hour>utc``: the states of ``--hour`` UTC of every day of ``--years``, one record a day.
    ``--calm``: without what that hour of the day differs by from the daily mean in every year (mean, annual and
    half-annual cycle of the difference over ``--tide-years``, or the one that ``--tide-from`` DIR keeps): the core has
    no sun that moves, so the tides and the afternoon's warmth of the analysis would run off as waves; the forecasts are
    verified as means of the day. ``--six archive`` with ``--tide-from``: the 6-hourly states are read straight from the
    public archive, a variable of a year at a time, and only the starts touch the disk."""
    out = os.path.join(ROOT, a.out if a.out != "runs/topo/hourly" else f"data/era5_5p625_{a.hour:02d}utc" + ("_calm" if a.calm else ""))
    six = os.path.join(ROOT, a.six)
    record = streamed() if a.six == "archive" else lambda y, v: np.load(os.path.join(six, str(y), f"{v}.npy"), mmap_mode="r")

    os.makedirs(out, exist_ok=True)
    kept = {}  # variable → [4 hours, 5, (levels,) lat, lon]
    for v in VARS6:
        if a.calm and a.tide_from:
            kept[v] = np.stack([np.load(os.path.join(ROOT, a.tide_from, f"tide_{6 * j:02d}.npz"))[v] for j in range(4)])
        elif a.calm:
            xx, xy = 0.0, 0.0
            for y in a.tide_years:
                r = record(y, v)
                n = len(r) // 4
                d = np.stack([(q := r[4 * i:4 * i + 4].astype(np.float64)) - q.mean(0) for i in range(n)])
                S = tide_season(n)
                xx, xy = xx + S.T @ S, xy + np.stack([np.tensordot(S.T, d[:, j], 1) for j in range(4)])
            kept[v] = np.stack([np.tensordot(np.linalg.inv(xx), q, 1) for q in xy]).astype(np.float32)
        for y in a.years:
            os.makedirs(os.path.join(out, str(y)), exist_ok=True)
            x = np.asarray(record(y, v)[a.hour // 6::4])
            if a.calm:
                x = x - np.tensordot(tide_season(len(x)), kept[v][a.hour // 6], 1).astype(np.float32)
                x = x.clip(0) if v == "q" else x
            np.save(os.path.join(out, str(y), f"{v}.npy"), x)
        print(v, "DONE", flush=True)
    np.savez(os.path.join(out, "static.npz"), **np.load(os.path.join(os.path.join(ROOT, a.tide_from) if a.six == "archive" else six, "static.npz")))
    if a.calm:
        for j in range(4):
            np.savez(os.path.join(out, f"tide_{6 * j:02d}.npz"), **{v: c[j] for v, c in kept.items()})
    json.dump({"step_hours": 24, "definition": f"{a.hour} UTC snapshot" + (" without the standing part of that hour" if a.calm else ""),
               "source": a.six}, open(os.path.join(out, "meta.json"), "w"))


def grow(a):
    """Every ``--every``-th day of the year, for the starts, sub-steps and laws of ``--runs`` (start:minutes:law|pure):
    squared errors of the snapshots every 6 h and of the daily mean of the next day."""
    import torch
    fc, pi, m = setup(a)
    six = os.path.join(ROOT, a.six)
    first = dt.datetime(a.year, 1, 1)
    days = [first + dt.timedelta(days=i) for i in range(1 + a.offset, 364, a.every)]
    runs = [r.split(":") for r in a.runs.split(",")]
    pick = fields(fc)
    names = [":".join(r) for r in runs]
    E = {n: {g: [] for g in pick} for n in names}  # daily mean
    S = {n: {g: [] for g in pick} for n in names}  # snapshots by lead [date][lead]
    t0 = time.time()
    with torch.no_grad():
        for i0 in range(0, len(days), a.batch):
            ds = days[i0:i0 + a.batch]
            iso = lambda k: [(d + dt.timedelta(days=k)).date().isoformat() for d in ds]  # noqa: E731
            goal = fc.initial_state(iso(1))[0]
            mean0 = fc.initial_state(iso(0))[0]
            for (start, minutes, law), name in zip(runs, names):
                h = STARTS[start]
                if h is None:
                    with Steps(m, 24.0, float(minutes), law == "law"):
                        y = run_hours(m, pi, fc, mean0, [d + dt.timedelta(hours=9) for d in ds], 1, 24.0)[0]
                    snaps = None
                else:
                    t = [d + dt.timedelta(hours=h) for d in ds]
                    n = (24 - h) // 6 + 3  # 00 UTC of the next day and three more: up to its 18 UTC
                    with Steps(m, 6.0, float(minutes), law == "law"):
                        ys = run_hours(m, pi, fc, snapshots(six, t), t, n)
                    y = {v: torch.stack([s[v] for s in ys[-4:]]).mean(0) for v in ys[0]}
                    snaps = [(ys[j], snapshots(six, [q + dt.timedelta(hours=6 * (j + 1)) for q in t])) for j in range(n)]
                for g, p in pick.items():
                    E[name][g].append(square_error(y, goal, p, fc.lat))
                    if snaps is not None:
                        S[name][g].append(np.stack([square_error(f, x, p, fc.lat) for f, x in snaps], 1))
            print(f"{min(i0 + a.batch, len(days))}/{len(days)} days ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    f = os.path.join(ROOT, a.out, f"grow_{a.year}{'_' + a.tag if a.tag else ''}")
    np.savez(f + ".npz", dates=np.array([d.date().isoformat() for d in days]), runs=np.array(names),
             fields=np.array(list(pick)), mean=np.array([[np.concatenate(E[n][g]) for g in pick] for n in names]),
             **{f"snap {n}": np.stack([np.concatenate(S[n][g]) for g in pick]) for n in names if S[n]["z500"]})
    grow_score(a)


def grow_score(a):
    f = os.path.join(ROOT, a.out, f"grow_{a.year}{'_' + a.tag if a.tag else ''}.npz")
    z = np.load(f)
    names, flds = list(z["runs"]), list(z["fields"])
    n = z["mean"].shape[2]
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    base = z["mean"][0]
    print(f"{n} dates; rmse of the daily mean of day d + 1 (ratio to {names[0]}; * = the 95 % interval leaves 1)")
    print("  " + " " * 14 + "  ".join(f"{g:>14s}" for g in flds))
    for i, nm in enumerate(names):
        cells = []
        for j in range(len(flds)):
            x, y = z["mean"][i, j], base[j]
            bs = np.sqrt(x[idx].mean(1) / y[idx].mean(1))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f"{np.sqrt(x.mean()):8.4g} {np.sqrt(x.mean() / y.mean()):.3f}{'*' if lo > 1 or hi < 1 else ' '}")
        print(f"  {nm:14s}" + "  ".join(cells))
    print("rmse of the snapshots by lead (6, 12, … h)")
    for nm in names:
        if f"snap {nm}" in z:
            s = np.sqrt(z[f"snap {nm}"].mean(1))
            for j, g in enumerate(flds):
                print(f"  {nm:14s} {g:5s} " + " ".join(f"{x:8.4g}" for x in s[j]))


#: initialisation of a start: (the model's ``initialization``, its ``init_diabatic``)
INITS = {"nnmi": ("nnmi", None), "none": ("none", None), "diabatic": ("nnmi", "column")}


def shock(a):
    """Forecasts of ``--hours`` from the analyses of every ``--every``-th day, the start hour going round 00, 06, 12,
    18 UTC (so what the hours of the day do differently averages out of the mean over the starts), for every
    init[:law] of ``--inits``. Written: the error fields [start, lead, field, lat, lon] of every variant."""
    import torch
    fc, pi, m = setup(a)
    six, pick = os.path.join(ROOT, a.six), fields(fc)
    first = dt.datetime(a.year, 1, 1)
    start = [first + dt.timedelta(days=int(d), hours=6 * (i % 4)) for i, d in enumerate(range(1 + a.offset, 362, a.every))]
    n = int(a.hours // 6)
    names = a.inits.split(",")
    out = {v: np.zeros((len(start), n, len(pick), len(fc.lat), len(fc.lon)), np.float32) for v in names}
    keep = (m.initialization, m.init_diabatic)
    t0 = time.time()
    with torch.no_grad():
        for i0 in range(0, len(start), a.batch):
            t = start[i0:i0 + a.batch]
            x = snapshots(six, t)
            truth = [snapshots(six, [q + dt.timedelta(hours=6 * (j + 1)) for q in t]) for j in range(n)]
            for v in names:
                init, _, law = v.partition(":")
                m.initialization, m.init_diabatic = INITS[init]
                with Steps(m, 6.0, a.minutes, law == "law"):
                    ys = run_hours(m, pi, fc, x, t, n)
                for j in range(n):
                    for k, (f, lev) in enumerate(pick.values()):
                        e = truth[j][f] - ys[j][f].to(truth[j][f])
                        out[v][i0:i0 + len(t), j, k] = (e if lev is None else e[:, lev]).float().numpy()
            print(f"{min(i0 + a.batch, len(start))}/{len(start)} starts ({time.time() - t0:.0f} s)", flush=True)
    m.initialization, m.init_diabatic = keep
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    np.savez(os.path.join(ROOT, a.out, f"shock_{a.year}{'_' + a.tag if a.tag else ''}.npz"), start=np.array([s.isoformat() for s in start]),
             fields=np.array(list(pick)), lat=np.asarray(fc.lat, float), **out)
    shock_score(a)


def shock_score(a):
    """Per field and lead: rmse, and the rms of what every start repeats (the product of the means of two halves of
    the starts, so chance does not count as repeated)."""
    z = np.load(os.path.join(ROOT, a.out, f"shock_{a.year}{'_' + a.tag if a.tag else ''}.npz"))
    w = np.cos(np.deg2rad(z["lat"]))[:, None]
    w = w / w.mean()
    names = [k for k in z.files if k not in ("start", "fields", "lat")]
    n = len(z["start"])
    half = (np.arange(n) // 4) % 2  # whole rounds of the four start hours in either half
    print(f"{n} starts; leads 6, 12, … h: rmse | rms of the part every start repeats")
    for j, g in enumerate(z["fields"]):
        for v in names:
            e = z[v][:, :, j].astype(float)
            total = np.sqrt((e**2 * w).mean((0, 2, 3)))
            both = (e[half == 0].mean(0) * e[half == 1].mean(0) * w).mean((1, 2))
            print(f"  {g:5s} {v:13s} " + " ".join(f"{q:8.4g}" for q in total) + " | " + " ".join(f"{q:8.4g}" for q in np.sign(both) * np.sqrt(np.abs(both))))


def steps(a):
    """The error of one 6-hour step from every 6-hourly analysis of ``--year`` (the pure core unless ``--law``), in
    pieces ``--part i/n`` that can run side by side: r = analysis − forecast on the mesh, projected on the Π field's
    modes, with the analysis the step started from. A forecast system that cycles sees these as its innovations: the
    model's error over a window short enough to be nearly a tendency."""
    import torch
    fc, pi, m = setup(a)
    six = os.path.join(ROOT, a.six)
    n = np.load(os.path.join(six, str(a.year), "t.npy"), mmap_mode="r").shape[0] - 1
    part, parts = (int(x) for x in a.part.split("/"))
    lo, hi = n * part // parts, n * (part + 1) // parts
    if a.limit:
        hi = min(hi, lo + a.limit)
    first = dt.datetime(a.year, 1, 1)
    out = os.path.join(ROOT, a.out, f"steps_{a.year}{'_law' if a.law else ''}")
    os.makedirs(out, exist_ok=True)
    M, pick = pi.fwd.shape[1], fields(fc)
    shape = (hi - lo, pi.P, M)
    R = np.lib.format.open_memmap(os.path.join(out, f"r.{part}.npy"), "w+", np.float32, shape)
    X = np.lib.format.open_memmap(os.path.join(out, f"x.{part}.npy"), "w+", np.float32, shape)
    G = np.lib.format.open_memmap(os.path.join(out, f"g.{part}.npy"), "w+", np.float32, (hi - lo, len(pick), len(fc.lat), len(fc.lon)))
    t0 = time.time()
    with torch.no_grad(), Steps(m, 6.0, a.minutes, a.law):
        for i0 in range(lo, hi, a.batch):
            k = min(a.batch, hi - i0)
            when = [first + dt.timedelta(hours=6 * (i0 + j)) for j in range(k + 1)]
            x = snapshots(six, when)
            now = {v: z[:k] for v, z in x.items()}
            y = run_hours(m, pi, fc, now, when[:k], 1)[0]
            end = m._last[1]
            enc = pi.pack_state(m.encode(x)).to(pi.fwd.dtype) @ pi.fwd
            s = slice(i0 - lo, i0 - lo + k)
            R[s] = (enc[1:] - pi.pack_state(end).to(pi.fwd.dtype) @ pi.fwd).float().numpy()
            X[s] = enc[:k].float().numpy()
            for j, (v, lev) in enumerate(pick.values()):
                e = (x[v][1:] - y[v].to(x[v])).float()
                G[s, j] = (e if lev is None else e[:, lev]).numpy()
            if (i0 - lo) // a.batch % 20 == 0:
                print(f"{i0 + k - lo}/{hi - lo} steps ({time.time() - t0:.0f} s)", flush=True)
    for z in (R, X, G):
        z.flush()
    # the basis the coefficients are in: another run's basis may be rotated within a degree, so every piece keeps its own
    torch.save({"fwd": pi.fwd, "inv": pi.inv, "deg": pi.deg, "rows": pi.rows, "fields": list(pick), "hm": pi.hm},
               os.path.join(out, f"basis.{part}.pt"))
    print("steps DONE", flush=True)


BANDS = ((1, 5), (6, 12), (13, 20), (21, 30))


def load_steps(a, year: int, names=("r", "x")):
    """The pieces of ``steps`` in the basis of the first one: ({name: [step, row, mode]}, basis)."""
    import torch
    d = os.path.join(ROOT, a.out, f"steps_{year}{'_law' if a.law else ''}")
    parts = sorted(int(f.split(".")[1]) for f in os.listdir(d) if f.startswith("r."))
    bases = [torch.load(os.path.join(d, f"basis.{k}.pt"), weights_only=False) for k in parts]
    out = {n: [] for n in names}
    for k, b in zip(parts, bases):
        turn = None if k == parts[0] else (b["inv"].double() @ bases[0]["fwd"].double()).float()
        for n in names:
            c = torch.from_numpy(np.load(os.path.join(d, f"{n}.{k}.npy")))
            out[n].append(c if turn is None else torch.einsum("trm,mk->trk", c, turn))
    return {n: torch.cat(v) for n, v in out.items()}, bases[0]


def clock(n: int):
    """Regressors of a 6-hourly record that starts on 1 January 00 UTC: every UTC hour's own mean and annual cycle."""
    import torch
    t = torch.arange(n)
    phase = 2 * np.pi * (t / 4.0) / 365.25
    s = torch.stack([torch.ones(n), torch.cos(phase), torch.sin(phase)], 1)
    h = torch.nn.functional.one_hot(t % 4, 4).float()
    return (h[:, :, None] * s[:, None, :]).reshape(n, 12)


def groups(rows):
    """Row groups of the scores: the thirds of the layers of every field."""
    import torch
    out = {}
    for f, r in rows.items():
        r = torch.arange(10**4)[r]
        if len(r) == 1:
            out[f] = r
        else:
            out.update({f"{f} {k}": q for k, q in zip(("top", "mid", "low"), torch.tensor_split(r, 3))})
    return out


def memory(a):
    """Shares of the energy of the 6-hour errors that is fixed (a) by the hour of the day and the season, (b) by the
    errors of the ``--lags`` steps before it with one factor per row, degree and lag, (c) by the state the step starts
    from (one matrix per degree over the rows, for the state and its rotation about the axis when the modes allow it).
    Fitted on one half of the record (alternating blocks of ten days), scored on the other, both ways."""
    import torch
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    d, b = load_steps(a, a.year)
    r, x, deg = d["r"], d["x"], b["deg"].long()
    n = r.shape[0]
    fold = (torch.arange(n) // 40) % 2
    C = clock(n)
    grp = groups(b["rows"])
    lags = list(range(1, a.lags + 1))
    keep = torch.arange(max(lags), n)
    res = {}

    def share(e, y):  # 1 − energy left / energy, per group and band
        return {g: [1 - float((e[:, q][..., (deg >= lo) & (deg <= hi)] ** 2).sum() / (y[:, q][..., (deg >= lo) & (deg <= hi)] ** 2).sum())
                    for lo, hi in BANDS] for g, q in grp.items()}

    def solve(Z, Y, ridge):  # least squares [k, k] \\ [k, m] with a relative ridge
        A = Z.T @ Z
        return torch.linalg.solve(A + ridge * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype), Z.T @ Y)

    clean = {}
    for nm, y in (("r", r), ("x", x)):  # anomalies from the clock's part, cross-fitted
        e = torch.empty_like(y)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            e[te] = y[te] - (C[te] @ solve(C[tr].double(), y[tr].reshape(int(tr.sum()), -1).double(), 0.0).float()).view(-1, *y.shape[1:])
        clean[nm] = e
    res["clock"] = share(clean["r"][keep], r[keep])
    ra, xa = clean["r"], clean["x"]
    res["autocorrelation"] = {g: [[float((ra[lag:, q][..., s] * ra[:-lag, q][..., s]).sum() / (ra[lag:, q][..., s].norm() * ra[:-lag, q][..., s].norm()))
                                   for lag in range(1, 9)] for s in [(deg >= lo) & (deg <= hi) for lo, hi in BANDS]] for g, q in grp.items()}
    # (b) per row and degree: r(t) on r(t − k); (c) per degree: r(t) on all rows of x(t)
    left = {"memory": ra.clone(), "state": ra.clone(), "both": ra.clone()}
    for f in (0, 1):
        tr, te = keep[fold[keep] != f], keep[fold[keep] == f]
        for l in range(0, int(deg.max()) + 1):
            s = torch.nonzero(deg == l)[:, 0]
            past = lambda t, p: torch.stack([ra[t - k][:, p][:, s].reshape(-1) for k in lags], 1).double()  # noqa: E731, B023
            state = lambda t: xa[t][:, :, s].permute(0, 2, 1).reshape(-1, xa.shape[1]).double()  # noqa: E731, B023
            Xtr, Xte = state(tr), state(te)
            sd = Xtr.std(0).clamp_min(1e-30)
            Xtr, Xte = Xtr / sd, Xte / sd
            for p in range(r.shape[1]):
                ytr, shape = ra[tr][:, p][:, s].reshape(-1, 1).double(), (len(te), len(s))
                Pt, Pe = past(tr, p), past(te, p)
                ps = Pt.std(0).clamp_min(1e-30)
                Pt, Pe = Pt / ps, Pe / ps
                for nm, Zt, Ze in (("memory", Pt, Pe), ("state", Xtr, Xte), ("both", torch.cat([Pt, Xtr], 1), torch.cat([Pe, Xte], 1))):
                    left[nm][te[:, None], p, s[None, :]] -= (Ze @ solve(Zt, ytr, 1e-3)).view(shape).float()
    for nm in left:
        res[nm] = share(left[nm][keep], ra[keep])
    print(f"{n} steps of {a.year}; energy of the 6-hour errors fixed by …, bands " + ", ".join(f"n{lo}–{hi}" for lo, hi in BANDS))
    for g in grp:
        print(f"  {g:9s} hour+season " + " ".join(f"{v:5.2f}" for v in res["clock"][g]) + " | then errors before " + " ".join(f"{v:5.2f}" for v in res["memory"][g])
              + " | state " + " ".join(f"{v:5.2f}" for v in res["state"][g]) + " | both " + " ".join(f"{v:5.2f}" for v in res["both"][g]))
    print("autocorrelation of the errors at 6, 12, … 48 h (without the hour's mean)")
    for g in grp:
        for (lo, hi), v in zip(BANDS, res["autocorrelation"][g]):
            print(f"  {g:9s} n{lo}–{hi}: " + " ".join(f"{c:+.2f}" for c in v))
    json.dump(res, open(os.path.join(ROOT, a.out, f"memory_{a.year}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["starts", "grow", "grow-score", "shock", "shock-score", "cycle", "cycle-score", "steps", "memory"])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016, 2017, 2018, 2019], help="starts")
    ap.add_argument("--hour", type=int, default=18, choices=[0, 6, 12, 18], help="starts: the UTC hour")
    ap.add_argument("--calm", action="store_true", help="starts: take out what that hour differs by from the daily mean in every year")
    ap.add_argument("--tide-years", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--tide-from", default="", help="starts --calm: the standing parts kept in this directory of starts, in place of --tide-years")
    ap.add_argument("--daily", default="data/era5_5p625_daily")
    ap.add_argument("--six", default="data/era5_5p625_6h")
    ap.add_argument("--world", default="runs/topo/subgrid/world.arg")
    ap.add_argument("--out", default="runs/topo/hourly")
    ap.add_argument("--runs", default="day:90:law,12:90:law,18:90:law,18:90:pure,18:30:pure", help="grow: start "
                    "(day, 12, 18) : minutes of a sub-step : law or pure (the core without the Π field)")
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--hours", type=float, default=48.0, help="shock: the length of the forecasts")
    ap.add_argument("--inits", default="nnmi,none,diabatic,nnmi:law", help="shock: init[:law] (INITS)")
    ap.add_argument("--starts", default="cold:0:pure,cold:q:pure,cycled:0:pure,cycled:q:pure", help="cycle: start:forcing:law")
    ap.add_argument("--spin", type=int, default=36, help="cycle: hours of the assimilation run (its last 24 give q)")
    ap.add_argument("--tau", type=float, default=6.0, help="cycle: hours of the pull to the analyses")
    ap.add_argument("--gain", type=float, default=1.0, help="cycle: factor of the kept model error")
    ap.add_argument("--days", type=int, default=2, help="cycle: days of the forecasts")
    ap.add_argument("--part", default="0/1", help="steps: piece i of n of the year")
    ap.add_argument("--limit", type=int, default=0, help="steps: at most this many (a trial)")
    ap.add_argument("--minutes", type=float, default=90.0, help="steps: the core's sub-step")
    ap.add_argument("--lags", type=int, default=4, help="memory: how many steps back")
    ap.add_argument("--law", action="store_true", help="steps: with the daily Π law instead of the pure core")
    a = ap.parse_args()
    {"starts": starts, "grow": grow, "grow-score": grow_score,
     "cycle": cycle, "cycle-score": cycle_score, "shock": shock, "shock-score": shock_score, "steps": steps, "memory": memory}[a.mode](a)


if __name__ == "__main__":
    main()
