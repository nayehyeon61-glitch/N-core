"""Score ensembles assembled from single-member runs (design.md §51): members on several mesh orientations against
members on one orientation with different seeds, paired by initial date.

    python scripts/orientation_ensemble_score.py RESULT.json OUT.json A=a1.npy,a2.npy,... B=b1.npy,... [--vars z500,t850]

Each ``*.npy`` is the ``<variant>.mean.npy`` of a one-member run of scripts/ito_exchange.py [dates, days, channels,
lat, lon]. Per variable and lead: RMSE of the ensemble mean, of the members, the spread, and the fair CRPS (pair term
/ (2M(M − 1)); the members are independent here), each with the paired difference A − B (95 % bootstrap over dates,
dates on which A is better)."""
import datetime as dt
import json
import os
import sys

import numpy as np

D = os.environ.get("NCORE_DATA", "data/era5_5p625_daily")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    vars_ = "z500,t850,u250"
    if "--vars" in sys.argv:
        vars_ = sys.argv[sys.argv.index("--vars") + 1]
        args = [a for a in args if a != vars_]
    dates = json.load(open(args[0]))["meta"]["dates"]
    groups = {g.split("=")[0]: [np.load(f, mmap_mode="r") for f in g.split("=")[1].split(",")] for g in args[2:]}
    st = np.load(f"{D}/static.npz")
    lat, lev = st["lat"], list(st["levels"])
    w = np.cos(np.deg2rad(lat))
    w = (w / w.mean())[:, None]
    doy = [(dt.date.fromisoformat(d) - dt.date(2018, 1, 1)).days for d in dates]
    names = list(groups)
    rng = np.random.default_rng(0)
    out = {"dates": dates, "groups": {k: len(v) for k, v in groups.items()}}
    for var in vars_.split(","):
        v, p = var[0], int(var[1:])
        c = ("u", "v", "t", "z", "q").index(v) * 13 + lev.index(p)
        a18 = np.load(f"{D}/2018/{v}.npy", mmap_mode="r")
        a19 = np.load(f"{D}/2019/{v}.npy", mmap_mode="r") if os.path.exists(f"{D}/2019/{v}.npy") else None
        j = lev.index(p)

        def truth(d):
            return np.asarray(a18[d, j] if d < a18.shape[0] else a19[d - a18.shape[0], j], dtype=np.float64)

        D_ = groups[names[0]][0].shape[1]
        per = {k: {m: np.zeros((len(dates), D_)) for m in ("mean", "member", "spread", "crps")} for k in names}
        for i, d0 in enumerate(doy):
            for ld in range(D_):
                y = truth(d0 + ld + 1)
                for k in names:
                    f = np.stack([np.asarray(g[i, ld, c], dtype=np.float64) for g in groups[k]])  # [M, H, W]
                    M = len(f)
                    per[k]["mean"][i, ld] = ((f.mean(0) - y) ** 2 * w).mean()
                    per[k]["member"][i, ld] = (((f - y) ** 2).mean(0) * w).mean()
                    per[k]["spread"][i, ld] = (f.var(0, ddof=1) * w).mean()
                    pair = np.abs(f[:, None] - f[None]).sum((0, 1)) / (2 * M * (M - 1))
                    per[k]["crps"][i, ld] = ((np.abs(f - y).mean(0) - pair) * w).mean()
        r = {}
        for k in names:
            r[k] = {m: (np.sqrt(x.mean(0)) if m != "crps" else x.mean(0)).round(4).tolist() for m, x in per[k].items()}
        if len(names) == 2:
            A, B = names
            r["paired"] = {}
            for m in ("mean", "member", "crps"):
                rows = []
                for ld in range(D_):
                    x, yb = per[A][m][:, ld], per[B][m][:, ld]
                    f = (lambda s: np.sqrt(s.mean())) if m != "crps" else (lambda s: s.mean())
                    bs = []
                    for _ in range(2000):
                        ii = rng.integers(0, len(x), len(x))
                        bs.append(f(x[ii]) - f(yb[ii]))
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    rows.append([round(float(f(x) - f(yb)), 3), round(float(lo), 3), round(float(hi), 3), int((x < yb).sum())])
                r["paired"][m] = rows
        out[var] = r
        print(var, {k: [round(x) if var.startswith("z") else round(x, 3) for x in r[k]["mean"][::3]] for k in names},
              "paired mean", r.get("paired", {}).get("mean", [])[::3], flush=True)
    json.dump(out, open(args[1], "w"))


if __name__ == "__main__":
    main()
