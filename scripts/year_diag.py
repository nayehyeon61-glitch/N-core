"""Where does the core lose skill out of sample? z500/t850 RMSE by region and the mean bias by lead, for mean files of
scripts/ito_exchange.py. usage: year_diag.py RESULT.json MEAN.npy [N_ROWS] [OUT.json]"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/N-core")
from ncore.api import NCore  # noqa: E402

torch.set_num_threads(1)
res, mean = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
m = NCore("climatology", data="/home/user/N-core/data/era5_5p625_daily", threads=1)
dates = json.load(open(res))["meta"]["dates"][:n]
_, t0 = m.fc.initial_state(dates)
fc = np.asarray(np.load(mean, mmap_mode="r")[: len(dates)], dtype=np.float64)
tr = m.fc.truth(t0, fc.shape[1])
tr = np.asarray(tr, dtype=np.float64)
L = len(m.levels)
lat = np.asarray(m.lat)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(m.lon)))
ch = {"z500": 3 * L + m.levels.index(500), "t850": 2 * L + m.levels.index(850)}
regions = {"global": lat > -91, "nh20": lat >= 20, "tropics": abs(lat) < 20, "sh20": lat <= -20}
out = {}
for f, c in ch.items():
    e = fc[:, :, c] - tr[:, :, c]  # [N, D, H, W]
    o = {}
    for r, msk in regions.items():
        ww = w * msk[:, None]
        o[r] = np.sqrt(((ww * e**2).sum((-2, -1)) / ww.sum()).mean(0)).round(2).tolist()
    o["bias_global"] = ((w * e).sum((-2, -1)) / w.sum()).mean(0).round(2).tolist()
    # amplitude of the forecast anomaly field relative to the truth's (zonal-mean removed)
    fa = fc[:, :, c] - fc[:, :, c].mean(-1, keepdims=True)
    ta = tr[:, :, c] - tr[:, :, c].mean(-1, keepdims=True)
    o["eddy_amp_ratio"] = (np.sqrt((w * fa**2).sum((-2, -1))) / np.sqrt((w * ta**2).sum((-2, -1)))).mean(0).round(3).tolist()
    out[f] = o
for f, o in out.items():
    for k, v in o.items():
        print(f"{f:5s} {k:15s}", " ".join(f"{x:7.1f}" if f == "z500" and "amp" not in k else f"{x:7.2f}" for x in v))
if len(sys.argv) > 4:
    json.dump({"dates": dates, **out}, open(sys.argv[4], "w"), indent=1)
