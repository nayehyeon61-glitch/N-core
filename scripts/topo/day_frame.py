"""The Π field's tables in the frame of the last analysis (design.md §65.30)

A day of the model starts from the last analysis of a day (18 UTC, without the standing part of that hour:
``hourly.py starts --calm``) and is verified by the mean of the four analyses of the next day, 00, 06, 12, 18 UTC
(``day_means`` = 4 of the model). What the law, its source and its memory have to supply is read here from one-day
forecasts of the deterministic world (law, source, relaxation; no random force, no Itô exchange).

  collect   for the starts of ``--years``: the error (analysis − forecast) after 6, 12, 18, 24 h on the modes
            [days, 4, P, M], what the balance took from the start, the anomaly of the start [x′, ∂_λx′], the error of
            the water vapour on the layers after 24 h, and the error of the mean of the day on the grid. ``--push S``:
            every forecast carries a constant source of its own, random, S times the size of the one-day residual of its
            component and degree. In parts (``--part i/n``) that resume.
  response  the change of the error by the push, regressed per degree on the pushes: R_n (6k h), what a constant source f
            (per day) and its products (``KINDS``) leave in every component after 6k h (``moving_response.py``: the
            same with the source carried by the day's wind)
  compare   the errors of a changed world on the same days: rmse of the mean of the day with its interval
  vapour    the specific humidity of the same days as rows (``annihilation.Vapour``: in units of the size of its anomalies at
            the place and season), on the modes: starts, analyses and errors after 6, 12, 18, 24 h; ``--units`` first, once

The modes of one degree span a degenerate eigenspace, and a process with another number of threads computes another
basis of it: every part keeps its own (``inv``, ``fwd``) and ``load`` maps the parts to the first one's.

    NCORE_THREADS=1 NCORE_STENCIL=csr python scripts/topo/day_frame.py collect --part 0/4 --out runs/topo/frame/it0
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import residual_memory as rm  # noqa: E402

ROOT = rm.ROOT
HOURS = (6, 12, 18, 24)
FIELDS = {"z500": ("z", 500), "t850": ("t", 850), "t500": ("t", 500), "u250": ("u", 250), "u850": ("u", 850), "q700": ("q", 700),
          "sp": ("sp", None)}


def standing_hours(a):
    """What every hour of the day differs by from the daily mean in every year, {hour: {variable: [5, …]}}."""
    return {h: dict(np.load(os.path.join(ROOT, a.starts, f"tide_{h:02d}.npz"))) for h in (0, 6, 12, 18)}


def calm(x, times, tide):
    """The analyses ``x`` of ``times`` (one hour of the day) without that hour's standing part."""
    import torch
    w = 2 * np.pi * np.array([t.timetuple().tm_yday - 1 for t in times]) / 365.25
    S = np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1).astype(np.float32)
    y = {v: x[v] - torch.tensor(np.tensordot(S, tide[v], 1), dtype=x[v].dtype) for v in x}
    y["q"] = y["q"].clamp_min(0)
    return y


def world(a):
    """The deterministic world of ``--world`` with the mean of the day as its output."""
    os.environ["NCORE_STARTS"] = os.path.join(ROOT, a.starts)
    fc, pi, js = rm.world(a)
    m = fc.models["w"]
    m.day_means = 4
    pi.noise, pi.ledger_every, m.exchange = 0.0, 0, None
    return fc, pi, m


def start_days(a):
    days = []
    for y in a.years:
        n = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
        days += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(a.offset, n, a.stride)]
    last = dt.date(max(a.years), 12, 31)
    days = [d for d in days if d < last]
    i, n = (int(v) for v in a.part.split("/"))
    return days[len(days) * i // n:len(days) * (i + 1) // n]


def collect(a):
    import torch
    import hourly as hr
    from ncore.forecast import day_of_year
    fc, pi, m = world(a)
    tides, six = standing_hours(a), os.path.join(ROOT, a.six)
    days = start_days(a)
    out = os.path.join(ROOT, a.out, "p" + a.part.split("/")[0])
    os.makedirs(out, exist_ok=True)
    P, M, L, V = pi.P, pi.inv.shape[0], fc.L, pi.inv.shape[1]
    view = lambda s: pi.view(s) if pi.view is not None and not hasattr(s, "zeta") else s  # noqa: E731
    kinds = [i for i, k in enumerate(pi.kinds) if k in ("x", "dx")]
    shapes = {"err": (len(days), 4, P, M), "balance": (len(days), P, M), "start": (len(days), len(kinds), P, M), "err_q": (len(days), L, V),
              "err_grid": (len(days), len(FIELDS), len(fc.lat), len(fc.lon))}
    law = None
    if a.vapour_units:  # what ``truth`` and ``vapour`` add to a collection, in the same pass
        from ncore.stochastic.annihilation import Vapour
        law = Vapour(np.load(os.path.join(ROOT, a.vapour_units))["variance"], pi)
        n = law.variance.shape[1]
        shapes.update(truth=(len(days), 4, P, M), q_start=(len(days), n, M), q_truth=(len(days), 4, n, M), q_err=(len(days), 4, n, M))
    if a.compact:
        del shapes["err_q"]
        shapes.update(start=(len(days), 1, P, M), d_start=(len(days), L, M), d_balance=(len(days), L, M), d_truth=(len(days), 4, L, M), d_err=(len(days), 4, L, M))
    if a.push:
        shapes["push"] = (len(days), P, M)
        ref = np.load(os.path.join(ROOT, a.push_size), allow_pickle=True)
        size = torch.tensor(np.stack([np.sqrt((ref["y"][:, :, ref["deg"] == n].astype(np.float64) ** 2).mean((0, 2)))
                                      for n in range(int(ref["deg"].max()) + 1)], 1), dtype=torch.float32)  # [P, n]
        size[:, 0] = 0
    state = os.path.join(out, "state.json")
    done = json.load(open(state))["done"] if os.path.exists(state) else 0
    half = lambda k: a.compact and k != "err_grid"  # noqa: E731
    A = {k: np.lib.format.open_memmap(os.path.join(out, f"{k}.npy"), mode="r+" if done else "w+", dtype=np.float16 if half(k) else np.float32, shape=s)
         for k, s in shapes.items()}
    units = os.path.join(out, "units.npz")
    unit = dict(np.load(units)) if a.compact and done else {}

    def put(k, days, x):
        x = x.float().numpy()
        if half(k):
            if k not in unit:
                unit[k] = np.maximum(np.sqrt((x.astype(np.float64) ** 2).mean(tuple(i for i in range(x.ndim) if i != x.ndim - 2))), 1e-30).astype(np.float32)
            x = x / unit[k][:, None]
        A[k][days] = x

    basis = os.path.join(out, "basis.npz")
    if done and np.abs(np.load(basis)["inv"] - pi.inv.numpy()).max() > 1e-6 * float(pi.inv.abs().max()):
        raise SystemExit("another mode basis than in the first run of this part (another number of threads?)")
    np.savez(basis, inv=pi.inv.numpy(), fwd=pi.fwd.numpy(), deg=pi.deg.numpy(), dates=np.array([d.isoformat() for d in days]),
             rows=json.dumps({f: [r.start, r.stop] for f, r in pi.rows.items()}), levels=np.array(fc.levels), arg=json.dumps(vars(a)))
    levels = list(fc.levels)
    t_run = time.time()
    with torch.no_grad():
        for i0 in range(done, len(days), a.batch):
            ds = days[i0:i0 + a.batch]
            now = slice(i0, i0 + len(ds))
            x0, t0 = fc.initial_state([d.isoformat() for d in ds])
            pi.reset()
            pi._warm = None
            m._last = None
            if a.push:
                f = torch.stack([torch.randn(P, M, generator=torch.Generator().manual_seed(a.seed + d.toordinal())) for d in ds]) * size[:, pi.deg]
                pi.push = f @ pi.inv
                put("push", now, f)
            y = m(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            mean = {v: 0.0 for v in ("z", "t", "u", "q", "sp")}
            doy = torch.tensor([day_of_year(t) for t in t0.tolist()])
            humid = lambda s: law.pack(view(s).q, doy).to(pi.fwd)  # noqa: E731
            div = lambda s: view(s).div @ pi.fwd.to(view(s).div)  # noqa: E731
            for k, h in enumerate(HOURS):
                times = [dt.datetime(d.year, d.month, d.day, a.hour) + dt.timedelta(hours=h) for d in ds]
                x = calm(hr.snapshots(six, times), times, tides[times[0].hour])
                enc = m.encode(x)
                put("err", (now, k), (pi.pack_state(enc) - pi.pack_state(m.passed[k])) @ pi.fwd)
                if law is not None:
                    o = humid(enc)
                    put("truth", (now, k), (pi.pack_state(enc) - pi.seasonal(pi.xbar, doy)) @ pi.fwd)
                    put("q_truth", (now, k), o @ pi.fwd)
                    put("q_err", (now, k), (o - humid(m.passed[k])) @ pi.fwd)
                if a.compact:
                    put("d_truth", (now, k), div(enc))
                    put("d_err", (now, k), div(enc) - div(m.passed[k]))
                mean = {v: mean[v] + x[v] / 4 for v in mean}
            if "err_q" in A:
                put("err_q", now, view(enc).q - view(m.passed[3]).q)
            for j, (v, lev) in enumerate(FIELDS.values()):
                e = mean[v] - y[v]
                put("err_grid", (now, j), e if lev is None else e[:, levels.index(lev)])
            enc, set_out = m.began
            if a.compact:
                put("d_start", now, div(enc))
                put("d_balance", now, div(enc) - div(set_out))
            if law is not None:
                put("q_start", now, humid(enc) @ pi.fwd)
            put("balance", now, (pi.pack_state(enc) - pi.pack_state(set_out)) @ pi.fwd)
            r = pi.regressors(m, pi.pack_state(enc) - pi.seasonal(pi.xbar, doy))
            put("start", now, r.view(len(ds), len(pi.kinds), P, -1)[:, kinds[:A["start"].shape[1]]])
            for v in A.values():
                v.flush()
            if a.compact and not done:
                np.savez(units, **unit)
            json.dump({"done": i0 + len(ds)}, open(state + ".tmp", "w"))
            os.replace(state + ".tmp", state)
            print(f"{i0 + len(ds)}/{len(days)} days ({time.time() - t_run:.0f} s)", flush=True)
    score(a, [out])


def parts(out):
    d = os.path.join(ROOT, out)
    return [os.path.join(d, p) for p in sorted(os.listdir(d), key=lambda p: int(p[1:]) if p[1:].isdigit() else -1)
            if p.startswith("p") and os.path.exists(os.path.join(d, p, "basis.npz"))]


def stored(p, name):
    """The array ``name`` of the part ``p`` of a collection, on disk, and the unit its rows are kept in ([P, 1]; 1.0 where they are
    kept as they are)."""
    f, u = os.path.join(p, "units.npz"), 1.0
    if os.path.exists(f):
        with np.load(f) as z:
            u = z[name][:, None] if name in z.files else 1.0
    return np.load(os.path.join(p, f"{name}.npy"), mmap_mode="r"), u


def load(out, names=("err",), dtype=np.float32, handed=False, take=lambda x: x, days=None):
    """The collection ``out`` (all its parts in order): {name: array, "dates", "deg", "inv", "fwd", "rows", "levels"};
    mode coefficients in the basis of the first part. "err" is the error of the core's own state; with ``handed`` that of
    the state the core hands out (the analysis plus the change of its own state), which does not hold what the balance
    took from the start. ``take``: what of an array is wanted, e.g. one hour; ``days``: the numbers of the days that are, in order."""
    ps = parts(out)
    bs = [np.load(os.path.join(p, "basis.npz"), allow_pickle=True) for p in ps]
    done = [json.load(open(os.path.join(p, "state.json")))["done"] for p in ps]
    if days is None:
        want = [slice(0, d) for d in done]
    else:
        first = np.cumsum([0] + done)
        want = [np.asarray([d - lo for d in days if lo <= d < hi], int) for lo, hi in zip(first, first[1:])]
        done = [len(w) for w in want]
    b0, at = bs[0], np.cumsum([0] + done)
    got = {}
    for n in names:
        for k, (p, b) in enumerate(zip(ps, bs)):
            f, unit = stored(p, n)
            f = take(f)
            if k == 0:
                got[n] = np.empty((at[-1], *f.shape[1:]), dtype)
            x = got[n][at[k]:at[k + 1]]
            x[:] = f[want[k]]
            if np.ndim(unit):
                x *= unit
            if n == "err" and handed:
                taken, unit = stored(p, "balance")
                taken = taken[want[k]] * np.float32(unit)
                x -= taken if x.ndim == taken.ndim else taken[:, None]
            if n not in ("err_q", "err_grid") and np.abs(b["inv"] - b0["inv"]).max() > 1e-6 * np.abs(b0["inv"]).max():
                turn = (b["inv"] @ b0["fwd"]).astype(dtype)
                for i in range(0, len(x), 32):
                    x[i:i + 32] = x[i:i + 32] @ turn
    return {**got, "dates": np.concatenate([b["dates"][w] for b, w in zip(bs, want)]), "deg": b0["deg"], "inv": b0["inv"], "fwd": b0["fwd"],
            "rows": json.loads(str(b0["rows"])), "levels": list(b0["levels"]), "world": json.loads(str(b0["arg"]))["world"]}


def rows_of(out, name, hour=None, vapour=False, handed=True, days=None):
    """[T, P, M] of the collection ``out``: its "start", or the "truth" or "err" after HOURS[``hour``] hours; with
    ``vapour`` the rows of the humidity after those of the Π field, and "rows" that names them: (array, rows); of the ``days`` alone, if given."""
    take = (lambda v: v[:, 0]) if name == "start" else (lambda v: v[:, hour])
    z = load(out, (name,), handed=handed and name == "err", take=take, days=days)
    x, rows = z[name], dict(z["rows"])
    if vapour:
        q = load(out, (f"q_{name}",), take=(lambda v: v) if name == "start" else take, days=days)[f"q_{name}"]
        rows["q"] = [x.shape[1], x.shape[1] + q.shape[1]]
        x = np.concatenate([x, q], 1)
    return x, rows


def yearly(x, S, train=None):
    """What repeats every year in x [T, …]: the fit [3, …] on the season S [T, 3] over the days ``train``, taken off x in
    place on all days."""
    T = len(x)
    f = x.reshape(T, -1)
    on = np.arange(T) if train is None else np.where(train)[0]
    b = sum(S[i].T @ f[i].astype(np.float64) for i in np.array_split(on, max(1, len(on) // 64)))
    C = np.linalg.solve(S[on].T @ S[on], b)
    for i in range(0, T, 64):
        f[i:i + 64] -= (S[i:i + 64] @ C).astype(x.dtype)
    return C.reshape(3, *x.shape[1:])


def score(a, dirs=None):
    """rmse of the mean of the day on the grid over the collection, and the share of its square that repeats every
    year (mean and annual cycle)."""
    dirs = dirs or parts(a.out)
    e, dates = [], []
    for p in dirs:
        done = json.load(open(os.path.join(p, "state.json")))["done"]
        e.append(np.load(os.path.join(p, "err_grid.npy"), mmap_mode="r")[:done].astype(np.float64))
        dates += list(np.load(os.path.join(p, "basis.npz"), allow_pickle=True)["dates"][:done])
    e = np.concatenate(e)
    H = e.shape[-2]
    w = np.cos(np.deg2rad(np.linspace(-90 + 90 / H, 90 - 90 / H, H)))
    w = w / w.sum() / e.shape[-1]
    S = rm.season([dt.date.fromisoformat(str(d)).timetuple().tm_yday - 1 for d in dates])
    fit = np.tensordot(S, np.tensordot(np.linalg.pinv(S), e, 1), 1)
    print(f"{len(e)} days ({dates[0]} … {dates[-1]}); the mean of the day: " + " | ".join(
        f"{g} {np.sqrt((e[:, j] ** 2 * w[:, None]).sum((-2, -1)).mean()):.4g} (standing {(fit[:, j] ** 2 * w[:, None]).sum() / (e[:, j] ** 2 * w[:, None]).sum():.2f})"
        for j, g in enumerate(FIELDS)))


KINDS = ("f", "df", "mf", "mdf", "mmf", "mmdf")  # f, ∂_λf, μf, μ∂_λf, μ²f, μ²∂_λf with μ = sin φ


def read(f, ops, kinds=KINDS):
    """What the response and the law read of the coefficients f [..., P, M] → [..., len(kinds)·P, M]. A force on the
    mass leaves a wind whose sign is that of the Coriolis parameter, so the blocks with μ are needed; they couple the
    neighbouring degrees."""
    mu1, mu2, rot = ops
    d = f @ rot
    got = {"f": f, "df": d}
    for k, g, o in (("mf", f, mu1), ("mdf", d, mu1), ("mmf", f, mu2), ("mmdf", d, mu2)):
        if k in kinds:
            got[k] = g @ o
    return np.concatenate([got[k] for k in kinds], -2)


def ridge(F, Y, lam):
    G = F.T @ F
    return np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), F.T @ Y).T


def operators(z):
    import latitude_law as ll
    return tuple(o.astype(np.float32) for o in ll.operators(z["inv"].astype(np.float64)))


def response(a):
    """R_n: the change of the error by the push of the same day, after 6, 12, 18, 24 h, regressed on what ``read``
    makes of the push, per degree of the output. Out of sample first (alternating blocks of days), then on all."""
    zp, z0 = load(a.pushed, ("err", "push")), load(a.out, ("err",))
    where = {str(d): i for i, d in enumerate(z0["dates"])}
    sel = [i for i, d in enumerate(zp["dates"]) if str(d) in where]
    assert np.abs(zp["inv"] - z0["inv"]).max() <= 1e-6 * np.abs(z0["inv"]).max(), "other mode bases"
    D = z0["err"][[where[str(zp["dates"][i])] for i in sel]] - zp["err"][sel]  # [T, 4, P, M]: what the push did
    f, deg, rows = zp["push"][sel], z0["deg"], z0["rows"]
    T, _, P, M = D.shape
    sd = np.sqrt((f**2).mean((0, 2)))  # every component in the units of its push
    f, D = f / sd[:, None], D / sd[:, None]
    ops = operators(z0)
    sets = {"f": ("f",), "f, df": ("f", "df"), "all": KINDS}
    F = read(f, ops)  # [T, 6P, M]
    pick = {s: np.concatenate([np.arange(P) + P * KINDS.index(k) for k in ks]) for s, ks in sets.items()}
    fold = (np.arange(T) // a.block) % 2
    N = int(deg.max())
    err = {s: np.zeros((4, P, N + 1)) for s in sets}
    tot = np.zeros((4, P, N + 1))
    R = np.zeros((N + 1, 4 * P, len(KINDS) * P), np.float32)
    for n in range(1, N + 1):
        s = deg == n
        Yn = D[..., s].transpose(0, 3, 1, 2).reshape(T, -1, 4 * P).astype(np.float64)  # [T, m, 4P]
        Fn = F[..., s].transpose(0, 2, 1).astype(np.float64)
        flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
        for k in (0, 1):
            tr, te = fold == k, fold != k
            tot[..., n] += (Yn[te] ** 2).sum((0, 1)).reshape(4, P)
            for q, ix in pick.items():
                A = ridge(flat(Fn[tr][..., ix]), flat(Yn[tr]), a.ridge)
                err[q][..., n] += ((flat(Yn[te]) - flat(Fn[te][..., ix]) @ A.T) ** 2).sum(0).reshape(4, P)
        R[n] = ridge(flat(Fn), flat(Yn), a.ridge)
    print(f"{T} days | what a constant push of one day left after 6, 12, 18, 24 h: its size (rms, push = 1) | share of it the response explains out of sample: "
          + " / ".join(sets))
    for g, (r0, r1) in rows.items():
        for b, (lo, hi) in rm.BANDS.items():
            c = slice(r0, r1)
            cnt = sum(2 * n + 1 for n in range(lo, hi + 1)) * T * (r1 - r0)
            size = np.sqrt(tot[:, c, lo:hi + 1].sum((1, 2)) / cnt)
            sh = {q: 1 - e[:, c, lo:hi + 1].sum((1, 2)) / tot[:, c, lo:hi + 1].sum((1, 2)) for q, e in err.items()}
            print(f"  {g:5s} {b:7s} " + " ".join(f"{v:.2f}" for v in size) + "  |  " + " | ".join(" / ".join(f"{sh[q][k]:.2f}" for q in sets) for k in range(4)))
    amp = np.stack([np.sqrt((zp["push"][sel][:, :, deg == n].astype(np.float64) ** 2).mean((0, 2))) for n in range(N + 1)], 1)
    np.savez(os.path.join(ROOT, a.out, "response.npz"), R=R, sd=sd, amp=amp, inv=z0["inv"], fwd=z0["fwd"], deg=deg, kinds=np.array(KINDS),
             days=T, rows=json.dumps(rows))


LAW = ("x", "dx", "mx", "mdx", "mmx", "mmdx")  # the same blocks of the state's anomaly, as PiField names them


def balance(a):
    """What the balance takes from every start of the collection ``--out``: the rows of the encoded analysis less those of
    the state the forecast sets out from, on the modes → balance.npy [days, P, M] in every part (``collect`` keeps it
    itself since). The core hands out the analysis it started from plus the change of its own state, so this difference
    is not an error of the forecast, but the errors of the core's state hold it at every hour."""
    import torch
    fc, pi, m = world(a)
    if m.init_diabatic:
        raise SystemExit("a diabatic balance needs the day's forcings: not written")
    k, n = (int(v) for v in a.part.split("/"))
    t0 = time.time()
    for p in parts(a.out)[k::n]:
        b = np.load(os.path.join(p, "basis.npz"), allow_pickle=True)
        dates = [str(d) for d in b["dates"]]
        there = (pi.inv.numpy() @ b["fwd"]).astype(np.float32) if np.abs(b["inv"] - pi.inv.numpy()).max() > 1e-6 * np.abs(b["inv"]).max() else None
        out = np.zeros((len(dates), pi.P, pi.inv.shape[0]), np.float32)
        with torch.no_grad():
            for i in range(0, len(dates), a.batch):
                x0, _ = fc.initial_state(dates[i:i + a.batch])
                e = m.encode(x0)
                c = ((pi.pack_state(e) - pi.pack_state(m.balance(e))) @ pi.fwd).float().numpy()
                out[i:i + len(c)] = c if there is None else c @ there
        np.save(os.path.join(p, "balance.npy"), out)
        print(f"{p}: {len(dates)} days ({time.time() - t0:.0f} s)", flush=True)


def truth(a):
    """The analyses that the forecasts of the collection ``--out`` are held against after 6, 12, 18 and 24 h, as anomalies
    from the Π field's climate on the modes → truth.npy [days, 4, P, M] in every part (with ``err`` it gives the forecasts)."""
    import torch
    import hourly as hr
    from ncore.forecast import day_of_year
    fc, pi, m = world(a)
    tides, six = standing_hours(a), os.path.join(ROOT, a.six)
    k, n = (int(v) for v in a.part.split("/"))
    t_run = time.time()
    for p in parts(a.out)[k::n]:
        b = np.load(os.path.join(p, "basis.npz"), allow_pickle=True)
        days = [dt.datetime.fromisoformat(str(d)) for d in b["dates"]]
        there = (pi.inv.numpy() @ b["fwd"]).astype(np.float32) if np.abs(b["inv"] - pi.inv.numpy()).max() > 1e-6 * np.abs(b["inv"]).max() else None
        out = np.lib.format.open_memmap(os.path.join(p, "truth.npy"), "w+", np.float32, (len(days), 4, pi.P, pi.inv.shape[0]))
        with torch.no_grad():
            for i in range(0, len(days), a.batch):
                ds = days[i:i + a.batch]
                _, t0 = fc.initial_state([d.date().isoformat() for d in ds])
                mean = pi.seasonal(pi.xbar, torch.tensor([day_of_year(t) for t in t0.tolist()]))
                for j, h in enumerate(HOURS):
                    times = [d + dt.timedelta(hours=18 + h) for d in ds]
                    x = m.encode(calm(hr.snapshots(six, times), times, tides[times[0].hour]))
                    c = ((pi.pack_state(x) - mean) @ pi.fwd).float().numpy()
                    out[i:i + len(ds), j] = c if there is None else c @ there
        out.flush()
        print(f"{p}: {len(days)} days ({time.time() - t_run:.0f} s)", flush=True)


def vapour(a):
    """See the head: q_start [days, L, M], q_truth and q_err [days, 4, L, M] in every part, <out>/vapour.npz the units."""
    import torch
    import hourly as hr
    from ncore.forecast import day_of_year
    from ncore.stochastic.annihilation import Vapour
    from ncore.stochastic.panel import season
    fc, pi, m = world(a)
    units, six, tides = os.path.join(ROOT, a.out, "vapour.npz"), os.path.join(ROOT, a.six), standing_hours(a)
    view = lambda s: pi.view(s) if pi.view is not None and not hasattr(s, "zeta") else s  # noqa: E731
    if a.units:
        days = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.train for i in range(0, 365, a.stride)]
        with torch.no_grad():
            q = torch.cat([view(m.encode(fc.initial_state([d.isoformat() for d in days[i:i + 16]])[0])).q.float() for i in range(0, len(days), 16)]).numpy()
        S = season([d.timetuple().tm_yday - 1 for d in days]).astype(np.float64)
        yearly(q, S)
        q *= q
        np.savez(units, variance=yearly(q, S).astype(np.float32), days=np.array([d.isoformat() for d in days]))
        print(f"{len(days)} days → {units}")
        return
    law = Vapour(np.load(units)["variance"], pi)
    L, M = law.variance.shape[1], pi.inv.shape[0]
    k, n = (int(v) for v in a.part.split("/"))
    t_run = time.time()
    for p in parts(a.out)[k::n]:
        b = np.load(os.path.join(p, "basis.npz"), allow_pickle=True)
        days = [dt.date.fromisoformat(str(d)) for d in b["dates"]]
        there = torch.tensor(pi.inv.numpy() @ b["fwd"]).float() if np.abs(b["inv"] - pi.inv.numpy()).max() > 1e-6 * np.abs(b["inv"]).max() else torch.eye(M)
        state = os.path.join(p, "vapour.json")
        done = json.load(open(state))["done"] if os.path.exists(state) else 0
        A = {v: np.lib.format.open_memmap(os.path.join(p, f"q_{v}.npy"), "r+" if done else "w+", np.float32, (len(days), *s, L, M))
             for v, s in (("start", ()), ("truth", (4,)), ("err", (4,)))}
        with torch.no_grad():
            for i in range(done, len(days), a.batch):
                ds = days[i:i + a.batch]
                x0, t0 = fc.initial_state([d.isoformat() for d in ds])
                doy = torch.tensor([day_of_year(t) for t in t0.tolist()])
                rows = lambda s: law.pack(view(s).q, doy).to(pi.fwd)  # noqa: E731
                pi.reset()
                pi._warm = m._last = None
                m(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
                enc, set_out = m.began
                if (view(enc).q - view(set_out).q).abs().max() > 0:
                    raise SystemExit("the balance took something of the vapour: q_err has to be told of it")
                A["start"][i:i + len(ds)] = ((rows(enc) @ pi.fwd).float() @ there).numpy()
                for j, h in enumerate(HOURS):
                    times = [dt.datetime(d.year, d.month, d.day, a.hour) + dt.timedelta(hours=h) for d in ds]
                    o = rows(m.encode(calm(hr.snapshots(six, times), times, tides[times[0].hour])))
                    A["truth"][i:i + len(ds), j] = ((o @ pi.fwd).float() @ there).numpy()
                    A["err"][i:i + len(ds), j] = (((o - rows(m.passed[j])) @ pi.fwd).float() @ there).numpy()
                for v in A.values():
                    v.flush()
                json.dump({"done": i + len(ds)}, open(state + ".tmp", "w"))
                os.replace(state + ".tmp", state)
                print(f"{p}: {i + len(ds)}/{len(days)} days ({time.time() - t_run:.0f} s)", flush=True)


def shrunk(C, S, u, deg):
    """The coefficients C [3, K, M] of the seasonal fit S [T, 3], each (coefficient, row, degree) reduced by its
    sampling noise 1 − Σ se² / Σ c², se from the rest u [T, K, M] and its day-to-day correlation."""
    lev = np.diag(np.linalg.inv(S.T @ S))
    out = np.zeros_like(C)
    for n in range(int(deg.max()) + 1):
        s = deg == n
        x = u[:, :, s].astype(np.float64)
        var = (x**2).mean(0)
        rho = ((x[1:] * x[:-1]).sum((0, 2)) / (x**2).sum((0, 2)).clip(1e-300)).clip(0, 0.95)
        se2 = lev[:, None, None] * (var * ((1 + rho) / (1 - rho))[:, None])[None]
        out[:, :, s] = C[:, :, s] * (1 - se2.sum(-1) / (C[:, :, s] ** 2).sum(-1).clip(1e-300)).clip(0, 1)[..., None]
    return out


def compare(a):
    """The collection ``--other`` (a changed world) against ``--out`` on their common days: rmse of the mean of the day
    on the grid (paired bootstrap over blocks of days), and per field and band the variance of the error after 6, 12,
    18, 24 h and the share of its yearly part, new over old."""
    def grid(out):
        e, dates = [], []
        for p in parts(out):
            done = json.load(open(os.path.join(p, "state.json")))["done"]
            e.append(np.load(os.path.join(p, "err_grid.npy"), mmap_mode="r")[:done].astype(np.float64))
            dates += list(np.load(os.path.join(p, "basis.npz"), allow_pickle=True)["dates"][:done])
        return np.concatenate(e), [str(d) for d in dates]

    e1, d1 = grid(a.other)
    e0, d0 = grid(a.out)
    where = {d: i for i, d in enumerate(d0)}
    both = [d for d in d1 if d in where]
    e1, e0 = e1[[d1.index(d) for d in both]], e0[[where[d] for d in both]]
    H = e0.shape[-2]
    w = np.cos(np.deg2rad(np.linspace(-90 + 90 / H, 90 - 90 / H, H)))
    w = (w / w.sum() / e0.shape[-1])[:, None]
    s1, s0 = (e1**2 * w).sum((-2, -1)), (e0**2 * w).sum((-2, -1))  # [days, fields]
    idx = np.random.default_rng(0).integers(0, len(both), (2000, len(both)))
    print(f"{len(both)} days ({both[0]} … {both[-1]}); rmse of the mean of the day, old → new (ratio, 95 % interval)")
    S = rm.season([dt.date.fromisoformat(d).timetuple().tm_yday - 1 for d in both])
    for j, g in enumerate(FIELDS):
        q = np.sqrt(s1[idx, j].mean(1) / s0[idx, j].mean(1))
        st = [((np.tensordot(S, np.tensordot(np.linalg.pinv(S), e[:, j], 1), 1) ** 2) * w).sum() / (e[:, j] ** 2 * w).sum() for e in (e0, e1)]
        print(f"  {g:5s} {np.sqrt(s0[:, j].mean()):.4g} → {np.sqrt(s1[:, j].mean()):.4g}  {np.sqrt(s1[:, j].mean() / s0[:, j].mean()):.3f} "
              f"[{np.percentile(q, 2.5):.3f}, {np.percentile(q, 97.5):.3f}] | yearly share {st[0]:.2f} → {st[1]:.2f}")
    z1, z0 = load(a.other, ("err",)), load(a.out, ("err",))
    n1, n0 = {str(d): i for i, d in enumerate(z1["dates"])}, {str(d): i for i, d in enumerate(z0["dates"])}
    y1, y0 = z1["err"][[n1[d] for d in both]].astype(np.float64), z0["err"][[n0[d] for d in both]].astype(np.float64)
    y1 = y1 @ (z1["inv"].astype(np.float64) @ z0["fwd"].astype(np.float64)) if np.abs(z1["inv"] - z0["inv"]).max() > 1e-6 * np.abs(z0["inv"]).max() else y1
    sc = (y0**2).mean((0, 3))  # [4, P]
    deg = z0["deg"]
    print("error variance on the modes, new / old, after 6 12 18 24 h")
    for f, (r0, r1) in z0["rows"].items():
        cells = []
        for b, (lo, hi) in rm.BANDS.items():
            s = (deg >= lo) & (deg <= hi)
            v = [((y[:, k, r0:r1][:, :, s] ** 2) / sc[k, r0:r1][None, :, None]).sum() for y in (y1, y0) for k in range(4)]
            cells.append(f"{b} " + " ".join(f"{v[k] / v[4 + k]:.2f}" for k in range(4)))
        print(f"  {f:5s} " + " | ".join(cells))


def level(a):
    """Does a day of the core keep the variance the atmosphere has? With the forecast f and the analysis o a day later
    (anomalies from their yearly part, e = o − f), var o = var f + var e + 2 cov(f, e). A member is f plus what is created
    at random, whose variance is at most var e: the level holds if annihilation and creation balance, i.e. if e does not
    go with f any more. Prints var f / var o, var e / var o and their sum by row and degree."""
    from ncore.stochastic.panel import season
    z = load(a.out, (), handed=True)
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    at = {d: i for i, d in enumerate(dates)}
    i = np.array([k for k, d in enumerate(dates) if d + dt.timedelta(days=1) in at])
    j = np.array([at[dates[k] + dt.timedelta(days=1)] for k in i])
    e = load(a.out, ("err",), handed=True, take=lambda x: x[:, 3])["err"][i]
    o = load(a.out, ("start",), take=lambda x: x[:, 0])["start"][j]
    S = season([dates[k].timetuple().tm_yday - 1 for k in i]).astype(np.float64)
    for x in (e, o):
        yearly(x, S)
    bands = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
    power = lambda x, y: np.stack([(x[:, r[0]:r[1]][..., s].astype(np.float64) * y[:, r[0]:r[1]][..., s]).sum((0, 2)) for s in sel], 1)  # noqa: E731
    sel = [(z["deg"] >= lo) & (z["deg"] <= hi) for lo, hi in bands.values()]
    print(f"{len(i)} days; variance of the core's one-day forecast | of its error | sum, over ERA5's " + "  ".join(bands))
    out = {}
    for f, r in z["rows"].items():
        oo, ee, oe = power(o, o), power(e, e), power(o, e)
        ff = oo + ee - 2 * oe
        n = r[1] - r[0]
        for part, q in ([("", slice(0, 1))] if n == 1 else [(" top", slice(0, n // 3)), (" mid", slice(n // 3, 2 * n // 3)), (" low", slice(2 * n // 3, n))]):
            v = np.stack([(ff[q] / oo[q]).mean(0), (ee[q] / oo[q]).mean(0)])
            out[f + part] = v.tolist()
            print(f"  {f + part:9s} " + "   ".join(f"{x:.2f} | {y:.2f} | {x + y:.2f}" for x, y in v.T))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["collect", "balance", "score", "response", "compare", "level", "truth", "vapour"])
    ap.add_argument("--units", action="store_true", help="vapour: only the units, from every --stride-th day of --train")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016], help="vapour: the years of the units")
    ap.add_argument("--pushed", default="runs/topo/frame/push", help="response: the collection with --push")
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--other", help="compare: the collection of the changed world")
    ap.add_argument("--block", type=int, default=10, help="days per block of the out-of-sample split (alternating)")
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/subgrid/world.arg"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--hour", type=int, default=18, help="that of --starts (UTC), at which the days begin")
    ap.add_argument("--six", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="runs/topo/frame/it0")
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016, 2017])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--push-size", default="runs/topo/memory_all/residual.npz", help="the residual that gives the pushes their size")
    ap.add_argument("--vapour-units", help="collect: the units of the humidity's rows (vapour --units); keeps what ``truth`` and ``vapour`` add too")
    ap.add_argument("--compact", action="store_true", help="collect: only what the closure of the day is fitted on, in half precision, every row in units of "
                    "its size on the first days (0.7 instead of 1.3 GB a year), and the divergence of the wind as rows beside (d_…)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"collect": collect, "balance": balance, "score": score, "response": response, "compare": compare, "level": level, "truth": truth, "vapour": vapour}[a.mode](a)


if __name__ == "__main__":
    main()
