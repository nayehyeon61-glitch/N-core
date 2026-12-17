"""Viewer of a scripts/ito_exchange.py ensemble-mean file (mean.npy [N, D, C, H, W]) through ncore.api + ncore.viewer.
usage: make_viewer.py MEAN.npy RESULT.json WORLD OUT.html [BASELINES.json] [SCORES_OUT.json]"""
import json
import sys

import torch

sys.path.insert(0, "/home/user/N-core")
from ncore.api import NCore, _registry  # noqa: E402
from ncore.viewer import write_viewer  # noqa: E402

import numpy as np  # noqa: E402

mean, result, world, out = sys.argv[1:5]
base = json.load(open(sys.argv[5])) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
torch.set_num_threads(1)
m = NCore("climatology", data="/home/user/N-core/data/era5_5p625_daily", threads=1)
w = _registry()[world]
m.world, m.members, m.warm_start = w, w.members, w.warm_start
m.spec = f"registered world {world} (scripts/ito_exchange.py run)"
dates = json.load(open(result))["meta"]["dates"]
_, t0 = m.fc.initial_state(dates)
arr = np.load(mean, mmap_mode="r")
ds = m.to_xarray(np.asarray(arr), t0)
truth = m.truth(ds)
scores = m.score(ds, truth=truth)
if len(sys.argv) > 6:
    json.dump(scores, open(sys.argv[6], "w"), indent=1)
write_viewer(ds, out, truth=truth, scores=scores, baselines=base,
             title=f"N-core {world}: {len(dates)} forecasts of {dates[0][:4]}")
print("wrote", out, {f: [round(x) if f == "z500" else round(x, 2) for x in s["rmse"]] for f, s in scores.items()})
