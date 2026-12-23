"""The Π field's tables in the frame of the last analysis (design.md §65.30)

A day of the model starts from the last analysis of a day (18 UTC, without the standing part of that hour:
``hourly.py starts --calm``) and is verified by the mean of the four analyses of the next day, 00, 06, 12, 18 UTC
(``day_means`` = 4 of the model). What the law, its source and its memory have to supply is read here from one-day
forecasts of the deterministic world (law, source, relaxation; no random force, no Itô exchange).

  collect   for the starts of ``--years``: the error (analysis − forecast) after 6, 12, 18, 24 h on the modes
            [days, 4, P, M], the anomaly of the start [x′, ∂_λx′], the error of the water vapour on the layers after
            24 h, and the error of the mean of the day on the grid. ``--push S``: every forecast carries a constant
            source of its own, random, S times the size of the one-day residual of its component and degree. In parts
            (``--part i/n``) that resume.
  response  the change of the error by the push, regressed per degree on the pushes: R_n (6k h) [4, P, 2P], what a
            constant source f (per day) and its ∂_λf leave in every component after 6k h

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
    shapes = {"err": (len(days), 4, P, M), "start": (len(days), len(kinds), P, M), "err_q": (len(days), L, V),
              "err_grid": (len(days), len(FIELDS), len(fc.lat), len(fc.lon))}
    if a.push:
        shapes["push"] = (len(days), P, M)
        ref = np.load(os.path.join(ROOT, a.push_size), allow_pickle=True)
        size = torch.tensor(np.stack([np.sqrt((ref["y"][:, :, ref["deg"] == n].astype(np.float64) ** 2).mean((0, 2)))
                                      for n in range(int(ref["deg"].max()) + 1)], 1), dtype=torch.float32)  # [P, n]
        size[:, 0] = 0
    state = os.path.join(out, "state.json")
    done = json.load(open(state))["done"] if os.path.exists(state) else 0
    A = {k: np.lib.format.open_memmap(os.path.join(out, f"{k}.npy"), mode="r+" if done else "w+", dtype=np.float32, shape=s)
         for k, s in shapes.items()}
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
            x0, t0 = fc.initial_state([d.isoformat() for d in ds])
            pi.reset()
            pi._warm = None
            m._last = None
            if a.push:
                f = torch.stack([torch.randn(P, M, generator=torch.Generator().manual_seed(a.seed + d.toordinal())) for d in ds]) * size[:, pi.deg]
                pi.push = f @ pi.inv
                A["push"][i0:i0 + len(ds)] = f.numpy()
            y = m(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            mean = {v: 0.0 for v in ("z", "t", "u", "q", "sp")}
            for k, h in enumerate(HOURS):
                times = [dt.datetime(d.year, d.month, d.day, 18) + dt.timedelta(hours=h) for d in ds]
                x = calm(hr.snapshots(six, times), times, tides[times[0].hour])
                enc = m.encode(x)
                A["err"][i0:i0 + len(ds), k] = ((pi.pack_state(enc) - pi.pack_state(m.passed[k])) @ pi.fwd).numpy()
                mean = {v: mean[v] + x[v] / 4 for v in mean}
            A["err_q"][i0:i0 + len(ds)] = (view(enc).q - view(m.passed[3]).q).float().numpy()
            for j, (v, lev) in enumerate(FIELDS.values()):
                e = mean[v] - y[v]
                A["err_grid"][i0:i0 + len(ds), j] = (e if lev is None else e[:, levels.index(lev)]).float().numpy()
            doy = torch.tensor([day_of_year(t) for t in t0.tolist()])
            r = pi.regressors(m, pi.pack_state(m.encode(x0)) - pi.seasonal(pi.xbar, doy))
            A["start"][i0:i0 + len(ds)] = r.view(len(ds), len(pi.kinds), P, -1)[:, kinds].float().numpy()
            for v in A.values():
                v.flush()
            json.dump({"done": i0 + len(ds)}, open(state + ".tmp", "w"))
            os.replace(state + ".tmp", state)
            print(f"{i0 + len(ds)}/{len(days)} days ({time.time() - t_run:.0f} s)", flush=True)
    score(a, [out])


def parts(out):
    d = os.path.join(ROOT, out)
    return [os.path.join(d, p) for p in sorted(os.listdir(d), key=lambda p: int(p[1:]) if p[1:].isdigit() else -1)
            if p.startswith("p") and os.path.exists(os.path.join(d, p, "basis.npz"))]


def load(out, names=("err",), dtype=np.float32):
    """The collection ``out`` (all its parts in order): {name: array, "dates", "deg", "inv", "fwd", "rows", "levels"};
    mode coefficients in the basis of the first part."""
    ps = parts(out)
    b0 = np.load(os.path.join(ps[0], "basis.npz"), allow_pickle=True)
    got = {n: [] for n in names}
    dates = []
    for p in ps:
        b = np.load(os.path.join(p, "basis.npz"), allow_pickle=True)
        done = json.load(open(os.path.join(p, "state.json")))["done"]
        dates += list(b["dates"][:done])
        same = np.abs(b["inv"] - b0["inv"]).max() <= 1e-6 * np.abs(b0["inv"]).max()
        for n in names:
            x = np.load(os.path.join(p, f"{n}.npy"), mmap_mode="r")[:done].astype(dtype)
            if n in ("err", "start", "push") and not same:
                x = (x @ (b["inv"] @ b0["fwd"]).astype(dtype)).astype(dtype)
            got[n].append(x)
    return {**{n: np.concatenate(v) for n, v in got.items()}, "dates": np.array(dates), "deg": b0["deg"], "inv": b0["inv"], "fwd": b0["fwd"],
            "rows": json.loads(str(b0["rows"])), "levels": list(b0["levels"])}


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


class Days:
    """A collection as regressions read it: the errors v [T, 4P, M] in units of their own size, without the part that
    repeats every year; the blocks of the start's anomaly [T, 6P, M]; which days have a yesterday in it."""

    def __init__(self, a, out, train=None):
        z = load(out, ("err", "start"))
        self.deg, self.rows, self.inv, self.fwd = z["deg"], z["rows"], z["inv"], z["fwd"]
        self.dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
        T, _, P, M = z["err"].shape
        self.T, self.P, self.M = T, P, M
        self.train = np.array([d.year in (train or a.train) for d in self.dates])
        self.S = rm.season([d.timetuple().tm_yday - 1 for d in self.dates])
        y = z["err"].reshape(T, 4 * P, M)
        self.ysd = np.sqrt(np.stack([(y[:, i].astype(np.float64) ** 2).mean() for i in range(4 * P)]))  # [4P]
        self.y = y / self.ysd[:, None].astype(np.float32)
        ops = operators(z)
        self.ops = ops
        x, d = z["start"][:, 0], z["start"][:, 1]
        blocks = [x, d, x @ ops[0], d @ ops[0], x @ ops[1], d @ ops[1]]
        self.xsd = np.sqrt(np.array([(b[:, i].astype(np.float64) ** 2).mean() for b in blocks[:2] for i in range(P)]))
        scale = np.concatenate([self.xsd] * 3).astype(np.float32)
        self.X = np.concatenate(blocks, 1) / scale[:, None]
        self.xscale = scale
        order = {d: i for i, d in enumerate(self.dates)}
        self.before = np.array([order.get(d - dt.timedelta(days=1), -1) for d in self.dates])
        self.C = self.standing(np.where(self.train)[0])  # [3, 4P, M]
        self.v = self.y - np.tensordot(self.S.astype(np.float32), self.C.astype(np.float32), 1)

    def standing(self, days, shrink=False):
        C = np.tensordot(np.linalg.pinv(self.S[days]), self.y[days].astype(np.float64), 1)
        return C


def stats(a):
    """What a day's error holds that is known at its start, out of sample (fitted on ``--train``, read on the other
    years): the part that repeats every year, a law on the start's anomaly (without and with the latitude), the
    memory of yesterday's error (its last value, one number per degree as the warm start has it; a matrix; a matrix
    on its four values). Per hour and for the mean of the day."""
    D = Days(a, a.out)
    P, N = D.P, int(D.deg.max())
    ok = D.before >= 0
    tr, te = np.where(D.train & ok)[0], np.where(~D.train & ok)[0]
    last = np.arange(3 * P, 4 * P)
    models = ("standing", "law", "law + latitude", "memory (number)", "law + memory", "law + memory (matrix)", "law + memory (4 times)")
    err = {m: np.zeros((5, P, N + 1)) for m in models}
    tot = np.zeros((5, P, N + 1))

    def five(r):  # squares at the four hours and of the mean of the day, by component: r [T, m, 4P]
        r = (r * D.ysd).reshape(*r.shape[:2], 4, P)
        return np.concatenate([(r**2).sum((0, 1)), (r.mean(2) ** 2).sum((0, 1))[None]])

    for n in range(1, N + 1):
        s = D.deg == n
        g = lambda A, i: A[i][:, :, s].transpose(0, 2, 1).astype(np.float64)  # noqa: E731, B023
        flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
        Vr, Ve, Xr, Xe = g(D.v, tr), g(D.v, te), g(D.X, tr), g(D.X, te)
        Mr, Me = g(D.v, D.before[tr]), g(D.v, D.before[te])
        tot[..., n] = five(g(D.y, te))
        err["standing"][..., n] = five(Ve)
        rho = (Vr[..., last] * Mr[..., last]).sum() / (Mr[..., last] ** 2).sum()
        err["memory (number)"][..., n] = five(Ve - rho * np.tile(Me[..., last], 4) * np.repeat([0.25, 0.5, 0.75, 1.0], P))
        plain = np.arange(2 * P)
        for m, (fr, fe) in {"law": (Xr[..., plain], Xe[..., plain]), "law + latitude": (Xr, Xe),
                            "law + memory (matrix)": (np.concatenate([Xr, Mr[..., last]], -1), np.concatenate([Xe, Me[..., last]], -1)),
                            "law + memory (4 times)": (np.concatenate([Xr, Mr], -1), np.concatenate([Xe, Me], -1))}.items():
            A = ridge(flat(fr), flat(Vr), a.ridge)
            err[m][..., n] = five(Ve - fe @ A.T)
            if m == "law + latitude":  # the memory of what the law leaves, one number per degree
                Rr, Re = Vr - fr @ A.T, Ve - fe @ A.T
                Qr, Qe = Mr[..., last] - (g(D.X, D.before[tr]) @ A.T)[..., last], Me[..., last] - (g(D.X, D.before[te]) @ A.T)[..., last]
                q = (Rr[..., last] * Qr).sum() / (Qr**2).sum()
                err["law + memory"][..., n] = five(Re - q * np.tile(Qe, 4) * np.repeat([0.25, 0.5, 0.75, 1.0], P))
    print(f"{len(tr)} days fitted, {len(te)} read; share of the square of the error explained out of sample after 6 / 24 h / in the mean of the day | "
          + " | ".join(models))
    for g_, (r0, r1) in D.rows.items():
        for b, (lo, hi) in rm.BANDS.items():
            c = slice(r0, r1)
            w = 1 / tot[:, c, lo:hi + 1].sum(-1, keepdims=True)  # every component counts the same
            sh = {m: 1 - (err[m][:, c, lo:hi + 1] * w).sum((1, 2)) / (r1 - r0) for m in models}
            print(f"  {g_:5s} {b:7s} " + " | ".join(f"{sh[m][0]:+.2f} {sh[m][3]:+.2f} {sh[m][4]:+.2f}" for m in models), flush=True)


class Response:
    """The core's day as a linear map: a constant source g [T, P, M] (in units of the push of its component and
    degree) → the error it takes away after 6, 12, 18, 24 h [T, 4P, M] (in units of the error's own size by component,
    hour and degree); its transpose, and the source that explains given errors: argmin |z − R g|² + λ |g|², the
    weak-constraint assimilation of the day's four analyses with a model error that is constant over the day."""

    def __init__(self, path, D):
        import torch
        z = np.load(path)
        assert np.abs(z["inv"] - D.inv).max() <= 1e-6 * np.abs(D.inv).max(), "other mode bases"
        assert tuple(z["kinds"]) == KINDS
        N, P = int(D.deg.max()), D.P
        self.deg, self.P = D.deg, P
        amp = z["amp"]  # [P, N + 1]: the rms of the pushes
        size = np.stack([np.sqrt((D.y[:, :, D.deg == n].astype(np.float64) ** 2).mean((0, 2))) for n in range(N + 1)], 1) * D.ysd[:, None]
        self.amp, self.size = np.where(amp > 0, amp, 1.0), np.where(size > 0, size, 1.0)  # physical units
        A = z["R"].astype(np.float64)  # [N + 1, 4P, 6P] in units of z["sd"] on both sides
        A = A * np.tile(z["sd"], 4)[None, :, None] / np.tile(z["sd"], len(KINDS))[None, None, :]
        A = A / self.size.T[:, :, None]
        self.A = torch.tensor(A[D.deg], dtype=torch.float32)  # [M, 4P, 6P]: physical sources → errors in their units
        self.ops = tuple(torch.tensor(o) for o in D.ops)
        self.a = torch.tensor(self.amp[:, D.deg], dtype=torch.float32)  # [P, M]
        self.on = torch.tensor((D.deg > 0).astype(np.float32))

    def forward(self, g):
        import torch
        mu1, mu2, rot = self.ops
        f = g * self.a * self.on
        d = f @ rot
        F = torch.cat([f, d, f @ mu1, d @ mu1, f @ mu2, d @ mu2], 1)
        return torch.bmm(self.A, F.permute(2, 1, 0)).permute(2, 1, 0)

    def transpose(self, y):
        import torch
        mu1, mu2, rot = self.ops
        G = torch.bmm(self.A.transpose(1, 2), y.permute(2, 1, 0)).permute(2, 1, 0).split(self.P, 1)
        f = G[0] + G[2] @ mu1.T + G[4] @ mu2.T
        d = G[1] + G[3] @ mu1.T + G[5] @ mu2.T
        return (f + d @ rot.T) * self.a * self.on

    def invert(self, z, lam, steps=60, tol=1e-3):
        """z [T, 4P, M] (physical) → the source [T, P, M] (physical, per day)."""
        import torch
        z = torch.tensor(np.asarray(z) / self.size[:, self.deg], dtype=torch.float32)
        b = self.transpose(z)
        g = torch.zeros_like(b)
        r, p = b.clone(), b.clone()
        rr = (r * r).sum((1, 2), keepdim=True)
        r0 = rr.clone()
        for k in range(steps):
            q = self.transpose(self.forward(p)) + lam * p
            alpha = rr / (p * q).sum((1, 2), keepdim=True).clamp_min(1e-30)
            g, r = g + alpha * p, r - alpha * q
            new = (r * r).sum((1, 2), keepdim=True)
            if float((new / r0.clamp_min(1e-30)).max()) < tol**2:
                break
            p, rr = r + new / rr.clamp_min(1e-30) * p, new
        left = z - self.forward(g)
        self.last = {"steps": k + 1, "left": ((left**2).sum((1, 2)) / (z**2).sum((1, 2)).clamp_min(1e-30)).numpy()}
        return (g * self.a * self.on).numpy()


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


def solve(a):
    """Tables for the world of ``--world`` with what its day still misses, put as sources through the inverse of the
    core's response: the part that repeats every year (added to the source after the transfer), a law on the start's
    anomaly (added to the law after the transfer) and the memory of yesterday's four errors (``memory``)."""
    import torch
    D = Days(a, a.out)
    Rs = Response(os.path.join(ROOT, a.response), D)
    P, M, N, deg = D.P, D.M, int(D.deg.max()), D.deg
    ok = D.before >= 0
    tr = np.where(D.train & ok)[0]
    parts_ = a.parts.split("+")
    # what repeats every year
    C = shrunk(D.C, D.S[D.train], D.v[D.train], deg) * D.ysd[None, :, None]
    J = Rs.invert(C, a.lam_source, a.steps)
    print(f"{int(D.train.sum())} days | the yearly part of the error as a source: {Rs.last['steps']} steps, left unexplained (mean, cos, sin) "
          + " ".join(f"{v:.2f}" for v in Rs.last["left"]), flush=True)
    # what the start's anomaly and yesterday's error tell of the rest, per degree
    use = tr[:: max(1, len(tr) // a.sample)]
    zx, zm = np.zeros((len(use), 4 * P, M), np.float32), np.zeros((len(use), 4 * P, M), np.float32)
    g = lambda A, i, s: A[i][:, :, s].transpose(0, 2, 1).astype(np.float64)  # noqa: E731
    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    X6 = np.arange(D.X.shape[1])
    for n in range(1, N + 1):
        s = deg == n
        V, X, Me = g(D.v, tr, s), g(D.X, tr, s), g(D.v, D.before[tr], s)
        F = np.concatenate([X] + ([Me] if "memory" in parts_ else []), -1)
        A = ridge(flat(F), flat(V), a.ridge)
        zx[:, :, s] = (g(D.X, use, s) @ A[:, X6].T).transpose(0, 2, 1)
        if "memory" in parts_:
            zm[:, :, s] = (g(D.v, D.before[use], s) @ A[:, len(X6):].T).transpose(0, 2, 1)
    js = json.loads(open(a.world).read().partition("=")[2])
    tables = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
    inv = torch.tensor(D.inv, dtype=torch.float64)
    dJ = (torch.tensor(J, dtype=torch.float64) @ inv).to(tables["src"].dtype)
    tables["src_after"] = dJ + (tables["src_after"] if tables.get("src_after") is not None else 0)
    how = {"collection": a.out, "response": a.response, "train": a.train, "parts": a.parts, "lam": [a.lam_source, a.lam_law], "ridge": a.ridge}

    def back(z, F, scale, what):
        """The source f that makes the errors z, as a matrix per degree on the regressors F (physical units)."""
        f = np.concatenate([Rs.invert(z[i:i + 64] * D.ysd[:, None].astype(np.float32), a.lam_law, a.steps) for i in range(0, len(z), 64)])
        B = np.zeros((N + 1, P, F.shape[1]))
        left = np.zeros(2)
        fs = np.sqrt((f**2).mean((0, 2)))
        for n in range(1, N + 1):
            s = deg == n
            Y, G = flat(f[:, :, s].transpose(0, 2, 1) / fs).astype(np.float64), flat(F[:, :, s].transpose(0, 2, 1)).astype(np.float64)
            A = ridge(G, Y, 1e-4)
            left += ((Y - G @ A.T) ** 2).sum(), (Y**2).sum()
            B[n] = A * fs[:, None] / scale[None, :]
        print(f"{what}: {len(z)} days, {Rs.last['steps']} steps, left unexplained {Rs.last['left'].mean():.2f} by a constant source, "
              f"{left[0] / left[1]:.3f} of that source by one matrix per degree", flush=True)
        return B

    if "law" in parts_:
        B = back(zx, D.X[use], D.xscale, "the law on the start's anomaly")
        if tables.get("after") is not None:
            assert list(tables["after"]["kinds"]) == list(LAW)
            B = B + np.asarray(tables["after"]["B"], dtype=np.float64)
        tables["after"] = {"kinds": list(LAW), "B": torch.tensor(B), "fit": how}
    if "memory" in parts_:
        A = back(zm, D.v[D.before[use]], D.ysd, "the memory of yesterday's four errors")
        tables["memory"] = {"A": torch.tensor(A), "hours": list(HOURS), "fit": how}
    if "vapour" in parts_:  # the vapour's own standing source, as it is (its response is close to one)
        q = load(a.out, ("err_q",))["err_q"][D.train].astype(np.float64)
        T, L, Vn = q.shape
        yq = (q.reshape(-1, Vn) @ D.fwd.astype(np.float64)).reshape(T, L, M)
        S = D.S[D.train]
        Cq = np.tensordot(np.linalg.pinv(S), yq, 1)
        Cq = shrunk(Cq, S, yq - np.tensordot(S, Cq, 1), deg)
        tables["src_q"] = tables["src_q"] + torch.tensor(Cq @ D.inv.astype(np.float64)).to(tables["src_q"].dtype)
    tables["frame"] = how
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.tables_out)), exist_ok=True)
    torch.save(tables, os.path.join(ROOT, a.tables_out))
    js["pi_field"]["tables"] = a.tables_out
    js["day_means"] = 4
    name = os.path.splitext(os.path.basename(a.spec_out))[0]
    open(os.path.join(ROOT, a.spec_out), "w").write(f"{name}={json.dumps(js)}")
    print(f"tables → {a.tables_out}\nworld → {a.spec_out}")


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["collect", "score", "response", "stats", "solve", "compare"])
    ap.add_argument("--pushed", default="runs/topo/frame/push", help="response: the collection with --push")
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--response", default="runs/topo/frame/it0/response.npz")
    ap.add_argument("--parts", default="source+law+memory+vapour", help="solve: what goes into the new tables")
    ap.add_argument("--lam-source", type=float, default=0.01)
    ap.add_argument("--lam-law", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=60, help="solve: conjugate gradient steps")
    ap.add_argument("--sample", type=int, default=240, help="solve: days whose law and memory are inverted")
    ap.add_argument("--tables-out", default="runs/topo/frame/pi_f1.pt")
    ap.add_argument("--spec-out", default="runs/topo/f1.arg")
    ap.add_argument("--other", help="compare: the collection of the changed world")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016], help="the years the regressions are fitted on")
    ap.add_argument("--block", type=int, default=10, help="days per block of the out-of-sample split (alternating)")
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/subgrid/world.arg"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--six", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="runs/topo/frame/it0")
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016, 2017])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--push-size", default="runs/topo/memory_all/residual.npz", help="the residual that gives the pushes their size")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"collect": collect, "score": score, "response": response, "stats": stats, "solve": solve, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    main()
