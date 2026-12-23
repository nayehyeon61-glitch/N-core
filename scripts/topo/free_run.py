"""Free runs of deterministic worlds over many days, scored against the daily means (design.md §65.30–65.32): the quick look
before an ensemble. The start is what ``NCORE_STARTS`` says (the last analysis of the day), the forecast of day k the mean
of its four states for worlds with ``day_means``, and the truth the daily mean of day d + k.

    python scripts/topo/free_run.py run --worlds runs/topo/f1.arg runs/topo/f2.arg --year 2017 --every 15 --part 0/4 --out runs/topo/free/a
    python scripts/topo/free_run.py score --out runs/topo/free/a --against f1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
FIELDS = {"z500": ("z", 500), "t850": ("t", 850), "t500": ("t", 500), "u250": ("u", 250), "u850": ("u", 850), "q700": ("q", 700), "sp": ("sp", None)}


def run(a):
    import torch
    import residual_memory as rm
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    first = dt.date(a.year, 1, 1)
    days = [first + dt.timedelta(days=i) for i in range(a.offset, 364 - a.days, a.every)]
    k, n = (int(v) for v in a.part.split("/"))
    days = days[len(days) * k // n:len(days) * (k + 1) // n]
    for w in a.worlds:
        name = os.path.splitext(os.path.basename(w))[0]
        fc, pi, _ = rm.world(argparse.Namespace(data=a.data, world=w))
        m = fc.models["w"]
        if not a.random:
            pi.noise, pi.ledger_every, m.exchange = 0.0, 0, None
        levels = [int(x) for x in fc.levels]
        lat = np.asarray(fc.lat, float)
        we = np.cos(np.deg2rad(lat))[:, None] / np.cos(np.deg2rad(lat)).sum() / len(fc.lon)
        err = np.zeros((len(days), a.days, len(FIELDS), len(fc.lat), len(fc.lon)), np.float32)
        t0 = time.time()
        with torch.no_grad():
            for i0 in range(0, len(days), a.batch):
                ds = days[i0:i0 + a.batch]
                x, t = fc.initial_state([d.isoformat() for d in ds])
                pi.reset()
                pi._warm = None
                m._last = None
                if getattr(m, "restarts", False):  # what the day before needed is a part of the start
                    fc.pi_warm_start(x, t, members=1)
                for d in range(a.days):
                    x = m(x, {"time": t + 86400.0 * d, "cosz_offsets_h": fc.cosz})
                    for j, (v, lev) in enumerate(FIELDS.values()):
                        y = x[v] if lev is None else x[v][:, levels.index(lev)]
                        for i, s in enumerate(ds):
                            g = s + dt.timedelta(days=d + 1)
                            r = np.load(os.path.join(fc.data, str(g.year), f"{v}.npy"), mmap_mode="r")[g.timetuple().tm_yday - 1]
                            err[i0 + i, d, j] = y[i].float().numpy() - (r if lev is None else r[levels.index(lev)])
                print(f"{name} {i0 + len(ds)}/{len(days)} ({time.time() - t0:.0f} s); z500 "
                      + " ".join(f"{np.sqrt((err[:i0 + len(ds), d, 0] ** 2 * we).sum((-2, -1)).mean()):.0f}" for d in range(a.days)), flush=True)
        np.savez(os.path.join(out, f"{name}_{a.year}.p{k}.npz"), err=err, days=np.array([d.isoformat() for d in days]), lat=lat, arg=json.dumps(vars(a)))
    print("DONE")


def score(a):
    out = os.path.join(ROOT, a.out)
    files = sorted(f for f in os.listdir(out) if f.endswith(".npz") and f"_{a.year}.p" in f)
    worlds = sorted({f.rsplit(f"_{a.year}.p", 1)[0] for f in files}, key=lambda w: (w != a.against, w))
    E = {}
    for w in worlds:
        z = [np.load(os.path.join(out, f)) for f in files if f.rsplit(f"_{a.year}.p", 1)[0] == w]
        E[w] = dict(zip([str(d) for q in z for d in q["days"]], np.concatenate([q["err"] for q in z])))
        lat = z[0]["lat"]
    both = sorted(set.intersection(*(set(e) for e in E.values())))
    we = np.cos(np.deg2rad(lat))[:, None] / np.cos(np.deg2rad(lat)).sum() / 64
    D = next(iter(E[worlds[0]].values())).shape[0]
    leads = [d for d in (1, 2, 3, 5, 7, 10) if d <= D]
    sq = {w: np.stack([(E[w][d].astype(np.float64) ** 2 * we).sum((-2, -1)) for d in both]) for w in worlds}  # [days, lead, field]
    st = {w: (np.mean([E[w][d] for d in both], 0).astype(np.float64) ** 2 * we).sum((-2, -1)) for w in worlds}
    idx = np.random.default_rng(0).integers(0, len(both), (2000, len(both)))
    print(f"{len(both)} dates of {a.year}; rmse at days {leads}; against {worlds[0]}: ratio (* the 95 % interval of the dates leaves 1 out); mean error's share of the square")
    for j, g in enumerate(FIELDS):
        for w in worlds:
            r = np.sqrt(sq[w][:, :, j].mean(0))
            q = np.sqrt(sq[w][idx][:, :, :, j].mean(1) / sq[worlds[0]][idx][:, :, :, j].mean(1))
            lo, hi = np.percentile(q, [2.5, 97.5], 0)
            print(f"  {g:5s} {w:12s} " + " ".join(f"{r[d - 1]:9.4g}" for d in leads) + ("" if w == worlds[0] else " | " + " ".join(
                f"{r[d - 1] / np.sqrt(sq[worlds[0]][:, d - 1, j].mean()):.3f}{'*' if lo[d - 1] > 1 or hi[d - 1] < 1 else ' '}" for d in leads))
                + " | " + " ".join(f"{st[w][d - 1, j] / r[d - 1] ** 2:.2f}" for d in leads))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "score"])
    ap.add_argument("--worlds", nargs="+", default=[])
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--offset", type=int, default=3)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--random", action="store_true", help="keep the world's random forces (one member)")
    ap.add_argument("--against", default="")
    a = ap.parse_args()
    {"run": run, "score": score}[a.mode](a)


if __name__ == "__main__":
    main()
