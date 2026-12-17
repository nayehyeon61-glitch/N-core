"""Per-degree one-day energy ledger in the clim metric (train years): what the core removes from the anomaly,
E|x0|² − E|F|² (x0 = 2z − f), against what the residual supplies: noise tr Q and the law's mean part
E[2 Re⟨f, μ⟩ + |μ|²]; and the law's annihilation 2⟨zᴴ Γ z⟩."""
import sys, json
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
data = pp.Data(m, "clim")
tr = torch.where(data.year < 2017)[0]
init, free = pp.init_from_regression(data, tr)
C = torch.complex128
out = {}
for n in range(1, data.n_max + 1):
    Bx, Br, Q = free[n]
    loss = noise = meanp = ann = obs = 0.0
    for kind, z, d, f, mm in pp._parts(data, n, tr):
        w = 2.0 if kind == "c" else 1.0  # a complex m > 0 coefficient stands for ±m
        im = (1j * mm.to(C))[None, :, None]
        mu = z @ Bx.T.to(C) + (im * z) @ Br.T.to(C)
        x0 = 2 * z - f
        x1 = f + d
        loss += w * float((x0.abs() ** 2 - f.abs() ** 2).sum(-1).mean(0).sum())
        obs += w * float((x1.abs() ** 2 - f.abs() ** 2).sum(-1).mean(0).sum())
        meanp += w * float((2 * (f.conj() * mu).real + mu.abs() ** 2).sum(-1).mean(0).sum())
        noise += w * float((d - mu).abs().pow(2).sum(-1).mean(0).sum())
        for j in range(z.shape[1]):
            H = ((Bx + Bx.T) / 2).to(C) + 1j * float(mm[j]) * ((Br - Br.T) / 2).to(C)
            lam, V = torch.linalg.eigh(H)
            y = z[:, j] @ V.conj()
            ann += w * 2 * float(((y.abs() ** 2) * torch.relu(-lam)).sum(-1).mean())
    out[n] = {"core_loss": round(loss, 2), "supply_needed": round(obs, 2), "noise": round(noise, 2),
              "mean_part": round(meanp, 2), "law_annih": round(ann, 2),
              "noise/core_loss": round(noise / loss, 3) if loss > 0 else None}
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, out[n], flush=True)
tot = {k: round(sum(o[k] for o in out.values()), 1) for k in ("core_loss", "supply_needed", "noise", "mean_part", "law_annih")}
print("total", tot)
json.dump({"by_degree": out, "total": tot}, open("/home/user/runs/pinn/ledger_clim.json", "w"), indent=1)
