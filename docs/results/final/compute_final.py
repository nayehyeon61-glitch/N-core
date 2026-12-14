"""Fields and numbers for the final-version figures (core6rx4 = v6 on the two-manifold core corer).
One date (2018-01-16): one day of the pure core and of v6 (4 members) -> what each part does in a day.
All 48 dates of the 2018 evaluation (saved ensemble means): same split at day 1, and z500 at days 1/5/10."""
import sys, json, datetime as dt
import numpy as np, torch
sys.path.insert(0, "/home/user/N-core")
from ncore.forecast import Forecaster, to_arr, VARS

torch.manual_seed(11)
DATA = "/home/user/data/era5_5p625_daily"
OUT = "/home/user/finaldoc"
R = json.load(open("/home/user/runs/pifield_v6r/eval2/result.json"))
DATES = R["meta"]["dates"]
DATE = "2018-01-16"; IDX = DATES.index(DATE)
fc = Forecaster(DATA, {"core": "corer", "v6": "core6rx4"})
L = fc.L; lev = fc.levels
Z500 = VARS.index("z") * L + lev.index(500); T850 = VARS.index("t") * L + lev.index(850)
U250 = VARS.index("u") * L + lev.index(250)
lat = fc.lat.astype(np.float64); o = np.argsort(lat)
w = np.cos(np.radians(lat))[:, None] * np.ones((1, len(fc.lon))); w = w / w.sum()

def corr(a, b):
    a = a - (w * a).sum(); b = b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))
def rms(a):
    return float(np.sqrt((w * a * a).sum()))

# ---------------------------------------------------------------- one date, one day, with members
x0, t0 = fc.initial_state(DATE)
fc.pi_warm_start(x0, t0, ensemble=True)
out = fc.run(x0, t0, days=1, ensemble=True)
print("failed", fc.failed)
a0 = to_arr({v: x0[v] for v in (*VARS, "sp")}).numpy()[0]
core1 = out["core"][0, 0]; v6m = out["v6"][0, 0]; mem = fc.members_out["v6"][0, :, 0]
tru = fc.truth(t0, 1)[0, 0]
fields, stats = {}, {"date": DATE}
for name, c in (("z500", Z500), ("t850", T850)):
    dyn = core1[c] - a0[c]; pi = v6m[c] - core1[c]; noise = mem[0, c] - v6m[c]; miss = tru[c] - core1[c]
    spread = mem[:, c].std(0)
    fields.update({f"{name}_x0": a0[c], f"{name}_dyn": dyn, f"{name}_pi": pi, f"{name}_noise": noise,
                   f"{name}_miss": miss, f"{name}_truth": tru[c]})
    stats[name] = {"rms_dyn": rms(dyn), "rms_pi": rms(pi), "rms_noise": rms(noise), "rms_miss": rms(miss),
                   "rms_spread": float(np.sqrt((w * spread ** 2).sum())),
                   "corr_pi_miss": corr(pi, miss), "corr_noise_miss": corr(noise, miss),
                   "rmse_core": rms(core1[c] - tru[c]), "rmse_v6": rms(v6m[c] - tru[c])}
print(json.dumps(stats, indent=1))

# ---------------------------------------------------------------- 48 dates from the saved ensemble means
mv6 = np.load("/home/user/runs/pifield_v6r/eval2/v6r.mean.npy", mmap_mode="r")
mco = np.load("/home/user/runs/pifield_v6r/eval/core.mean.npy", mmap_mode="r")
X0, T0 = fc.initial_state(DATES)
A0 = to_arr({v: X0[v] for v in (*VARS, "sp")}).numpy()
TR = fc.truth(T0, 10)
print("truth", TR.shape, "means", mv6.shape, mco.shape)
s48 = {}
for name, c in (("z500", Z500), ("t850", T850), ("u250", U250)):
    pi = mv6[:, 0, c] - mco[:, 0, c]; miss = TR[:, 0, c] - mco[:, 0, c]; dyn = mco[:, 0, c] - A0[:, c]
    s48[name] = {"corr_pi_miss_d1": [corr(pi[i], miss[i]) for i in range(len(DATES))],
                 "rms_pi_d1": [rms(pi[i]) for i in range(len(DATES))], "rms_miss_d1": [rms(miss[i]) for i in range(len(DATES))],
                 "rms_dyn_d1": [rms(dyn[i]) for i in range(len(DATES))]}
    s48[name]["mean_corr"] = float(np.mean(s48[name]["corr_pi_miss_d1"]))
    s48[name]["n_pos"] = int(np.sum(np.array(s48[name]["corr_pi_miss_d1"]) > 0))
    # how much of the core's day-1 miss the Π + Itô mean removes (1 − |miss − pi|² / |miss|²), mean over dates
    s48[name]["explained_d1"] = float(np.mean([1 - rms(miss[i] - pi[i]) ** 2 / rms(miss[i]) ** 2 for i in range(len(DATES))]))
    print(name, "corr", round(s48[name]["mean_corr"], 3), "pos", s48[name]["n_pos"], "explained", round(s48[name]["explained_d1"], 3),
          "rms pi/miss/dyn", round(np.mean(s48[name]["rms_pi_d1"]), 2), round(np.mean(s48[name]["rms_miss_d1"]), 2),
          round(np.mean(s48[name]["rms_dyn_d1"]), 2))
for d in (1, 5, 10):
    fields[f"z500_truth_d{d}"] = TR[IDX, d - 1, Z500]
    fields[f"z500_v6_d{d}"] = np.asarray(mv6[IDX, d - 1, Z500])
    fields[f"z500_core_d{d}"] = np.asarray(mco[IDX, d - 1, Z500])
    stats[f"z500_d{d}"] = {"rmse_v6": rms(mv6[IDX, d - 1, Z500] - TR[IDX, d - 1, Z500]),
                           "rmse_core": rms(mco[IDX, d - 1, Z500] - TR[IDX, d - 1, Z500]),
                           "acc_v6": None}
fields["z500_x0_all"] = A0[IDX, Z500]
fields["lat"] = lat; fields["lon"] = fc.lon.astype(np.float64)
np.savez(f"{OUT}/fields_final.npz", **fields)
json.dump({"one_date": stats, "dates48": s48}, open(f"{OUT}/numbers_final.json", "w"), indent=1)
print("saved")
