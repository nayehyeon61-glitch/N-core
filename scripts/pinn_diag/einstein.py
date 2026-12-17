"""Energy of each Kähler part of the fitted v6do law per degree (energy metric, per day, sample mean) vs the noise
energy: is the spontaneous part (noise) what annihilation leaves after stimulated creation (Einstein-like balance)?"""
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
x, r, d = m["x"].double(), m["r"].double(), m["d"].double()
reg = torch.cat([x, r], 1)
W = pi.hm.double() ** 2
deg = pi.deg.long(); N = pi.n_max
def per_deg(v):  # [T, M] -> [N+1] sample mean per degree
    return torch.zeros(len(v), N + 1, dtype=torch.float64).index_add_(1, deg, v).mean(0)
out = {}
for i, p in enumerate(PARTS):
    Bp = pi.Bparts[i].double()
    out[p] = per_deg((W * x * torch.einsum("mpr,trm->tpm", Bp, reg)).sum(1))
mu = torch.einsum("mpr,trm->tpm", pi.Bm.double(), reg)
out["noise_half"] = per_deg(0.5 * (W * (d - mu) ** 2).sum(1))  # ½|ε|²: energy the noise adds per day
out["total_law"] = per_deg((W * x * mu).sum(1))
rows = {}
for n in (1, 2, 3, 5, 8, 10, 12, 14, 16, 20, 25, 30):
    rows[n] = {k: round(float(v[n]) / float(out["noise_half"][n]), 3) for k, v in out.items() if k != "noise_half"}
print(json.dumps(rows, indent=0))
tot = {k: round(float(v[1:].sum()) / float(out["noise_half"][1:].sum()), 3) for k, v in out.items()}
print("total (÷ noise)", tot)
json.dump({k: [float(a) for a in v] for k, v in out.items()}, open("/home/user/runs/pinn/einstein_v6do.json", "w"))
