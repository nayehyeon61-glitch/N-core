"""What the days of a forecast need beside what a day from an analysis needs (design.md §65.58).

The yearly offset of the annihilation's tables makes a day that sets out from an analysis right in the mean of the years. Part of what the core does in such a
day is to settle from nature's state to its own, and it does that once: of a state that a day of a forecast has ended with it makes less of it, while the offset
goes on giving back what is no longer lost. In the mean of the forecasts of three years the tropics had the right surface pressure after a day and lost 8 Pa in
each that followed.

``run`` lets the world ``--world`` make forecasts of ``--days`` days from every ``--every``-th day of ``--years``, those that its tables are fitted on, and keeps
the states at the days' ends. ``fit`` sets them beside nature's: what the end of the first day has too much, and what every later day adds to that, in the mean
and over the year (its cosine and sine). Only means around the circles of latitude are taken, to degree ``--top``: the rest of a forecast's error is not the same
from day to day. Chance has its part in what so many starts say; the coefficients of a row are shrunk together until that part is gone.

    python scripts/topo/day_offset.py run --world runs/topo/w11.arg --years 2009 2010 --out runs/topo/drift/w11
    python scripts/topo/day_offset.py fit --runs runs/topo/drift/w11 --name w11
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import day_frame as df  # noqa: E402

ROOT = df.ROOT


def legendre(lat, top: int):
    """[top + 1, …]: the Legendre polynomials of the sine of ``lat`` (degrees)."""
    return np.stack([np.polynomial.legendre.legval(np.sin(np.deg2rad(lat)), c) for c in np.eye(top + 1)])


def zonal(lat, fwd, inv, deg, top: int):
    """[top + 1, M], orthonormal: what is the same around a circle of latitude, degree by degree, on the modes ``fwd`` [V, M], ``inv`` [M, V] of the cells at
    ``lat`` (degrees); and how large a Legendre polynomial each is as a field."""
    Z, L = np.zeros((top + 1, fwd.shape[1])), legendre(lat, top)
    for n, row in enumerate(Z):
        c = L[n] @ fwd
        row[deg == n] = c[deg == n] / np.linalg.norm(c[deg == n])
    return Z, ((Z @ inv) * L).sum(1) / (L * L).sum(1)


def starts(a):
    """Every ``--every``-th day of ``--years``, other days in every year."""
    return [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.years for i in range(7 * y % a.every, 364 - a.days, a.every)]


def forecasts(a, days, arg, drift=True):
    """The forecasts of the world ``--world`` from ``days``, ``--batch`` of them at a time: yields (the core, the dates they have set out from, the number of the day) at
    the end of every day. The pairs are left out, they tell the states nothing; with ``drift`` False so is what the days need besides. ``arg``: where the world's
    arguments are kept."""
    import torch
    import residual_memory as rm
    torch.set_flush_denormal(True)
    js = json.loads(open(os.path.join(ROOT, a.world)).read().partition("=")[2])
    for k in ("board", "refined"):
        js["operator"].pop(k, None)
    if not drift:
        js["pi_field"].pop("drift", None)
    js["pi_field"]["members"] = a.members
    with open(arg, "w") as f:
        f.write("w=" + json.dumps(js))
    fc, pi, _ = rm.world(argparse.Namespace(data=a.data, world=arg))
    m = fc.models["w"]
    for i in range(0, len(days), a.batch):
        some = days[i:i + a.batch]
        with torch.no_grad():
            x, t = fc.initial_state([d.isoformat() for d in some])
            pi.generator = torch.Generator().manual_seed(a.seed * 100003 + some[0].toordinal())
            fc.pi_warm_start(x, t, members=a.members, random_force=bool(js.get("warm_start")))
            pi.reset()
            x, t = {k: v.repeat_interleave(a.members, 0) for k, v in x.items()}, t.repeat_interleave(a.members)
        for k in range(a.days):
            with torch.no_grad():
                x = m(x, {"time": t + 86400.0 * k, "cosz_offsets_h": fc.cosz})
            yield m, some, k


def run(a):
    from ito_exchange import states_of
    out, name, days = os.path.join(ROOT, a.out), "-".join(map(str, a.years)), starts(a)
    os.makedirs(out, exist_ok=True)
    kept, t0 = [], time.time()
    for m, some, k in forecasts(a, days, os.path.join(out, f"{name}.arg"), drift=False):
        s = states_of(m)[:, 1]
        kept.append(s.reshape(len(some), a.members, *s.shape[1:]).mean(1).astype(np.float32))
        if k == a.days - 1:
            kept[-a.days:] = [np.stack(kept[-a.days:], 1)]
            print(f"{sum(map(len, kept))} of {len(days)} starts ({time.time() - t0:.0f} s)", flush=True)
    pi = m.pi
    Z, size = zonal(np.asarray(m.mesh.lat, float), pi.fwd.double().numpy(), pi.inv.double().numpy(), np.asarray(pi.deg).astype(int), a.top)
    np.savez(os.path.join(out, f"{name}.npz"), dates=[d.isoformat() for d in days], states=np.concatenate(kept), zonal=Z, size=size)


def shrunk(c, S):
    """The fit [3, P, n] of c [T, P, n] on the season S [T, 3], and what is left of it once chance has been taken off: the mean and the cycle of a row lose the share
    that the errors of their coefficients have in the squares of these, all degrees but the first (the mean over the sphere) together."""
    G = np.linalg.inv(S.T @ S)
    b = np.einsum("st,tpn->spn", G @ S.T, c)
    var = (c - np.einsum("ts,spn->tpn", S, b)).var(0) * len(c) / (len(c) - 3) * np.diag(G)[:, None, None]
    out = np.zeros_like(b)
    for s in ((0,), (1, 2)):
        for n in (slice(0, 1), slice(1, None)):
            q = np.ix_(s, range(b.shape[1]), range(b.shape[2])[n])
            much = (b[q] ** 2).sum((0, 2))
            out[q] = b[q] * np.clip(1 - var[q].sum((0, 2)) / np.maximum(much, 1e-300), 0, None)[None, :, None]
    return b, out, var


def fit(a):
    import torch
    from ncore.stochastic.panel import season
    z = df.load(a.collection, ())
    on = {str(d)[:10]: i for i, d in enumerate(z["dates"])}
    doy = np.array([dt.date.fromisoformat(d).timetuple().tm_yday - 1 for d in on])
    x, rows = df.rows_of(a.collection, "truth", 3, vapour=True)
    df.yearly(x, season(doy).astype(np.float64), np.isin([int(d[:4]) for d in on], a.train))
    files = [np.load(os.path.join(ROOT, a.runs, f)) for f in sorted(os.listdir(os.path.join(ROOT, a.runs))) if f.endswith(".npz")]
    Z, D = files[0]["zonal"], files[0]["states"].shape[1]
    e, days = [], []
    for f in files:
        for d, s in zip(f["dates"], f["states"]):
            at = [on.get((dt.date.fromisoformat(str(d)) + dt.timedelta(days=k)).isoformat()) for k in range(D)]
            if None not in at:
                e.append((s - x[at]).astype(np.float64) @ Z.T)
                days.append(at)
    e, S = np.stack(e), season(doy).astype(np.float64)[np.array(days)]  # [starts, D, P, n], [starts, D, 3]
    step = np.concatenate([e[:, :1], np.diff(e, axis=1)], 1)
    parts = [(step[:, 0], S[:, 0])] + ([(step[:, 1:].reshape(-1, *step.shape[2:]), S[:, 1:].reshape(-1, 3))] if D > 1 else [])
    fits = [shrunk(*p) for p in parts]
    there = legendre([-60, -45, -30, -15, 0, 15, 30, 45, 60], len(Z) - 1) * files[0]["size"][:, None]
    lev = {f"T{p}": rows["temp"][0] + i for i, p in a.levels}
    print(f"{len(e)} starts of {D} days")
    for name, (b, s, v), (c, q) in zip(("the first day", "every later day"), fits, parts):
        half = np.arange(len(c)) % 2 == 0
        got = shrunk(c[half], q[half])[1]
        left, was = ((c[~half] - np.einsum("ts,spn->tpn", q[~half], g)).mean(0) for g in (got, np.zeros_like(got)))
        r = {k: (float((left[r0:r1, 1:] ** 2).sum() / (was[r0:r1, 1:] ** 2).sum())) for k, (r0, r1) in rows.items()}
        print(f"{name} adds, at 60S 45S 30S 15S 0 15N 30N 45N 60N: ln p (1e-5) " + " ".join(f"{u * 1e5:+.1f}" for u in s[0, rows["lnps"][0]] @ there)
              + "".join(f"; {k} (K) " + " ".join(f"{u:+.3f}" for u in s[0, r0] @ there) for k, r0 in lev.items())
              + "; of the square of the mean error left on the starts that it was not fitted on: " + " ".join(f"{k} {u:.2f}" for k, u in r.items()), flush=True)
    out = os.path.join(ROOT, f"runs/topo/day_operator/{a.name}.drift.pt")
    torch.save({"days": torch.tensor(np.stack([-(s @ Z) for _, s, _ in fits])).float(), "runs": a.runs, "starts": len(e), "top": len(Z) - 1}, out)
    print(f"→ {os.path.relpath(out, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "fit"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--world", default=None, help="run: the world's file of arguments")
    ap.add_argument("--years", type=int, nargs="+", default=None)
    ap.add_argument("--every", type=int, default=23)
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", default=None, help="fit: where run has kept the states")
    ap.add_argument("--collection", default="runs/topo/frame/it1")
    ap.add_argument("--train", type=int, nargs="+", default=list(range(2009, 2017)), help="the years that the yearly cycles are fitted on")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    a.levels = ((4, 250), (7, 500), (10, 850))
    {"run": run, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
