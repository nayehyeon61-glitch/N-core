"""What the days of a forecast need beside what a day from an analysis needs (design.md §65.58).

The yearly offset of the annihilation's tables makes a day that sets out from an analysis right in the mean of the years. Part of what the core does in such a
day is to settle from nature's state to its own, and it does that once: of a state that a day of a forecast has ended with it makes less of it, while the offset
goes on giving back what is no longer lost. In the mean of the forecasts of three years the tropics had the right surface pressure after a day and lost 8 Pa in
each that followed.

``run`` lets the world ``--world`` make forecasts of ``--days`` days from every ``--every``-th day of ``--years``, those that its tables are fitted on, and keeps
the states at the days' ends. ``fit`` sets them beside nature's: what the end of the first day has too much, and what every later day adds to that, in the mean
and over the year (its cosine and sine), to degree ``--top``. Chance has its part in what so many starts say, most of it in the small scales: the coefficients are
shrunk until that part is gone (``shrunk``).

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


def zonal(lat, fwd, deg):
    """[N + 1, M]: of every degree the mode, of length 1, that is the same around the circles of latitude, on the modes ``fwd`` [V, M] of the cells at ``lat`` [V] (radians)."""
    Z = np.zeros((int(deg.max()) + 1, fwd.shape[1]))
    for n, row in enumerate(Z):
        c = np.polynomial.legendre.legval(np.sin(lat), np.eye(len(Z))[n]) @ fwd
        row[deg == n] = c[deg == n] / np.linalg.norm(c[deg == n])
    return Z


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
    """The states at the days' ends, the mean over the members. What is done is kept after every batch (``YEARS.part``): the same call goes on from it."""
    from ito_exchange import states_of
    out, name, days = os.path.join(ROOT, a.out), "-".join(map(str, a.years)), starts(a)
    os.makedirs(out, exist_ok=True)
    part, kept, day, t0 = os.path.join(out, f"{name}.part"), [], [], time.time()
    asked = json.dumps([open(os.path.join(ROOT, a.world)).read(), a.years, a.every, a.days, a.members, a.batch, a.seed])
    if os.path.exists(part):
        with np.load(part) as z:
            kept = [z["states"]] if str(z["asked"]) == asked else []
        print(f"goes on after {sum(map(len, kept))} of {len(days)} starts", flush=True)
    for m, some, k in forecasts(a, days[sum(map(len, kept)):], os.path.join(out, f"{name}.arg"), drift=False):
        s = states_of(m)[:, 1]
        day.append(s.reshape(len(some), a.members, *s.shape[1:]).mean(1).astype(np.float32))
        if k == a.days - 1:
            kept, day = [np.concatenate([*kept, np.stack(day, 1)])], []
            print(f"{len(kept[0])} of {len(days)} starts ({time.time() - t0:.0f} s)", flush=True)
            if len(kept[0]) < len(days):
                with open(part + ".new", "wb") as f:
                    np.savez(f, asked=asked, states=kept[0])
                os.replace(part + ".new", part)
    np.savez(os.path.join(out, f"{name}.npz"), dates=[d.isoformat() for d in days], states=kept[0],
             zonal=zonal(np.asarray(m.mesh.lat, float), m.pi.fwd.double().numpy(), np.asarray(m.pi.deg).astype(int)))
    if os.path.exists(part):
        os.remove(part)


def shrunk(c, S, deg, Z, kinds):
    """The fit [3, P, M] of the days c [T, P, M] on the season S [T, 3] without what chance has in it. The coefficients of a kind of rows and of a degree lose, all
    together, the share that their errors have in their squares: those of the mean over the year and of its cycle, those of what is the same around the circles of latitude
    and of the rest, each by themselves."""
    G = np.linalg.inv(S.T @ S)
    b = np.einsum("st,tpm->spm", G @ S.T, c)
    left, out = c - np.einsum("ts,spm->tpm", S, b), np.zeros_like(b)
    for n in range(len(Z)):
        at = np.where(deg == n)[0]
        z = Z[n, at]
        ways = [(lambda v: (v @ z)[..., None], z[None])] + ([(lambda v: v - (v @ z)[..., None] * z, np.eye(len(at)))] if len(at) > 1 else [])
        for take, back in ways:
            x, var = take(b[..., at]), (take(left[..., at]) ** 2).sum((0, 2)) / (len(c) - 3)  # [3, P, ·], [P]
            for s in ([0], [1, 2]):
                for r0, r1 in kinds.values():
                    much = (x[s, r0:r1] ** 2).sum(2) / (var[r0:r1] * np.diag(G)[s][:, None])  # 1 where there is nothing but chance
                    out[np.ix_(s, range(r0, r1), at)] += max(0.0, 1 - 1 / much.mean()) * (x[s, r0:r1] @ back)
    return out


def fit(a):
    import torch
    from ncore.stochastic.panel import season
    z = df.load(a.collection, ())
    on, deg = {str(d)[:10]: i for i, d in enumerate(z["dates"])}, np.asarray(z["deg"]).astype(int)
    doy = np.array([dt.date.fromisoformat(d).timetuple().tm_yday - 1 for d in on])
    x, rows = df.rows_of(a.collection, "truth", 3, vapour=True)
    df.yearly(x, season(doy).astype(np.float64), np.isin([int(d[:4]) for d in on], a.train))
    files = [np.load(os.path.join(ROOT, a.runs, f)) for f in sorted(os.listdir(os.path.join(ROOT, a.runs))) if f.endswith(".npz")]
    few, e, days = np.where(deg <= a.top)[0], [], []
    for f in files:
        Z = f["zonal"][:a.top + 1, few]
        for d, s in zip(f["dates"], f["states"]):
            at = [on.get((dt.date.fromisoformat(str(d)) + dt.timedelta(days=k)).isoformat()) for k in range(len(s))]
            if None not in at:
                e.append((s[..., few] - x[at][..., few]).astype(np.float64))
                days.append(at)
    e, S = np.stack(e), season(doy).astype(np.float64)[np.array(days)]  # [starts, D, P, n], [starts, D, 3]
    step, out = np.concatenate([e[:, :1], np.diff(e, axis=1)], 1), np.zeros((min(2, e.shape[1]), 3, *x.shape[1:]))
    print(f"{len(e)} starts of {e.shape[1]} days")
    for k, name in enumerate(("the first day", "every later day")[:len(out)]):
        c, q = (step[:, 0], S[:, 0]) if k == 0 else (step[:, 1:].reshape(-1, *step.shape[2:]), S[:, 1:].reshape(-1, 3))
        s, half, left, was = shrunk(c, q, deg[few], Z, rows), np.arange(len(c)) % 2 == 0, 0.0, 0.0
        out[k][..., few] = -s
        for h in (half, ~half):
            left = left + (c[~h] - np.einsum("ts,spm->tpm", q[~h], shrunk(c[h], q[h], deg[few], Z, rows))).mean(0) ** 2
            was = was + c[~h].mean(0) ** 2
        size = lambda v, r: float(np.sqrt((v[r[0]:r[1]] ** 2).sum(1).mean()))  # noqa: E731
        print(f"{name}: " + "; ".join(f"{v} {size(s[0], r) / size(x.std(0)[..., few], r):.4f} of nature's spread, along the circles of latitude {size(s[0] - s[0] @ Z.T @ Z, r) / size(s[0], r):.2f} of it, "
                                      f"cycle {size(s[1], r) / size(s[0], r):.2f} {size(s[2], r) / size(s[0], r):.2f}, left of the mean error on the other half of the starts "
                                      f"{left[r[0]:r[1]].sum() / was[r[0]:r[1]].sum():.2f}" for v, r in rows.items()), flush=True)
    path = os.path.join(ROOT, f"runs/topo/day_operator/{a.name}.drift.pt")
    torch.save({"days": torch.tensor(out).float(), "runs": a.runs, "starts": len(e), "top": a.top}, path)
    print(f"→ {os.path.relpath(path, ROOT)}")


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
    {"run": run, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
