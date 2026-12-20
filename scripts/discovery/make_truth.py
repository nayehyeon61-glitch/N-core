"""Experiment I truth (design §04): simulated trajectories of the original core (and the hidden-coefficient and
hidden-structure variants) from 48 seasonal ERA5 initial states, saved at 0, 6, 12, 24, 48, 72 h."""
import argparse, datetime as dt, json, os, time
import numpy as np
import torch
from ncore.discovery.harness import Harness
from ncore.dynamics.primitive import KAPPA
from ncore.device import save_host

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--year", type=int, default=2016)
ap.add_argument("--out", default="runs/discovery/truth")
ap.add_argument("--batch", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
os.makedirs(a.out, exist_ok=True)
HOURS = (6, 12, 24, 48, 72)

# 48 dates: per season (DJF, MAM, JJA, SON) 12 dates spread over the season, assigned train/val/test round-robin
# (6/3/3); whole trajectories stay in one split, dates ≥ 4 days apart so 72 h windows do not overlap
seasons = {"DJF": [(a.year, 1, 1), (a.year, 2, 28)], "MAM": [(a.year, 3, 1), (a.year, 5, 31)],
           "JJA": [(a.year, 6, 1), (a.year, 8, 31)], "SON": [(a.year, 9, 1), (a.year, 11, 30)]}
pattern = ["train", "val", "train", "test", "train", "train", "val", "train", "test", "train", "val", "test"]
rows = []
for sname, (d0, d1) in seasons.items():
    t0, t1 = dt.date(*d0), dt.date(*d1)
    n = (t1 - t0).days - 3
    for k, off in enumerate(np.linspace(0, n, 12).astype(int)):
        rows.append({"date": (t0 + dt.timedelta(days=int(off))).isoformat(), "season": sname, "split": pattern[k]})
with open(os.path.join(a.out, "split.csv"), "w") as f:
    f.write("date,season,source,split,input_range,truth_range\n")
    for r in rows:
        f.write(f"{r['date']},{r['season']},ERA5 daily mean (WB2 5.625) -> N-core c3 simulation,{r['split']},"
                f"0h,6-72h\n")

H = Harness(a.data)
# hidden coefficient κ' (not given to any generator) and the hidden structure κ T ω/p [1 + b tanh((T − T0)/T0)]
rng = np.random.default_rng(20261219)
kappa_h = float(rng.uniform(0.2, 0.36))
b_h = float(rng.uniform(0.4, 0.9))
T0 = 273.15
tasks = {
    "original": None,
    "hidden_coef": lambda c: kappa_h * c["T"] * c["omega_p"],
    "hidden_struct": lambda c: KAPPA * c["T"] * c["omega_p"] * (1 + b_h * torch.tanh((c["T"] - T0) / T0)),
}
json.dump({"kappa": KAPPA, "kappa_hidden": kappa_h, "b_hidden": b_h, "T0": T0, "hours": HOURS,
           "world": "c3", "substeps": 16}, open(os.path.join(a.out, "secret.json"), "w"))
dates = [r["date"] for r in rows]
for task, fn in tasks.items():
    t_b = time.time()
    states = {h: [] for h in (0,) + HOURS}
    ctx0 = []
    for i in range(0, len(dates), a.batch):
        dd = dates[i:i + a.batch]
        H.set_mode("original")
        s0, bc = H.initial(dd)
        H.set_mode("original" if fn is None else "candidate", fn)
        out = H.run(s0, bc, HOURS)
        for h, s in zip((0,) + HOURS, [s0] + out):
            states[h].append({k: getattr(s, k).detach().clone() for k in ("u", "temp", "q", "lnps")})
    pack = {h: {k: torch.cat([x[k] for x in v]) for k in v[0]} for h, v in states.items()}
    bad = {h: int((~torch.isfinite(p["temp"])).flatten(1).any(1).sum()) for h, p in pack.items()}
    save_host({"dates": dates, "splits": [r["split"] for r in rows], "states": pack},
               os.path.join(a.out, f"{task}.pt"))
    print(task, f"{time.time() - t_b:.0f} s", "non-finite ICs per hour", bad, flush=True)
