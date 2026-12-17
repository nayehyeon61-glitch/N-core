import sys, torch
sys.path.insert(0, "/home/user/N-core")
from ncore.forecast import Forecaster
from ncore.stochastic.pifield import PiField
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
core = Forecaster("data/era5_5p625_daily", {"base": m["world"]}).models["base"].core
x, r, d = m["x"].double(), m["r"].double(), m["d"].double()
reg = torch.cat([x, r], 1)
for path in sys.argv[1:]:
    pi = PiField(core, path, evolution="flow", noise=1.0)
    W = pi.hm.double() ** 2
    mu = torch.einsum("mpr,trm->tpm", pi.Bm.double(), reg)
    out = []
    for s in (slice(0, 13), slice(13, 26), slice(26, 27)):
        out.append(round(float(1 - ((d - mu)[:, s] ** 2 * W[s]).sum() / (d[:, s] ** 2 * W[s]).sum()), 4))
    print(path.split("/")[-1], "explained zeta/temp/lnps", out, flush=True)
