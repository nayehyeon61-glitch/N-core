"""How much of the residual does each Kähler part of the v6do law explain (energy metric, test year 2017)?
full law vs conversion + annihilation (a GENERIC law: M ⪰ 0, no deterministic creation) vs without the odd part."""
import json, sys
import torch
sys.path.insert(0, "/home/user/N-core")
from ncore.forecast import Forecaster
from ncore.stochastic.kahler import PARTS
from ncore.stochastic.pifield import PiField
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
fc = Forecaster("data/era5_5p625_daily", {"base": m["world"]})
core = fc.models["base"].core
pi = PiField(core, "docs/results/pifield/pi_field_v6do.pt", evolution="flow", noise=1.0)
te = m["year"] == 2017
x, r, d = m["x"][te].double(), m["r"][te].double(), m["d"][te].double()
reg = torch.cat([x, r], 1)
W = pi.hm.double() ** 2
deg = pi.deg.long()
P = pi.P
rows = {"zeta": slice(0, 13), "temp": slice(13, 26), "lnps": slice(26, 27)}
def explained(B):
    mu = torch.einsum("mpr,trm->tpm", B, reg)
    out = {}
    for g, s in rows.items():
        e = ((d - mu)[:, s] ** 2 * W[s]).sum(); t = (d[:, s] ** 2 * W[s]).sum()
        out[g] = round(float(1 - e / t), 4)
    for lo, hi in ((1, 5), (6, 12), (13, 30)):
        k = (deg >= lo) & (deg <= hi)
        e = ((d - mu)[..., k] ** 2 * W[:, k]).sum(); t = (d[..., k] ** 2 * W[:, k]).sum()
        out[f"n{lo}-{hi}"] = round(float(1 - e / t), 4)
    return out
Bp = {p: pi.Bparts[i].double() for i, p in enumerate(PARTS)}
cases = {"full": pi.Bm.double(),
         "conv+ann (GENERIC)": Bp["conversion"] + Bp["annihilation"],
         "conv+ann+stim": Bp["conversion"] + Bp["annihilation"] + Bp["stimulated"],
         "conv+ann+odd": Bp["conversion"] + Bp["annihilation"] + Bp["odd"],
         "conversion only": Bp["conversion"]}
res = {k: explained(v) for k, v in cases.items()}
for k, v in res.items():
    print(f"{k:22s}", v)
json.dump(res, open("/home/user/runs/pinn/port_v6do.json", "w"), indent=1)
