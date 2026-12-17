"""Noise amplitude driven by the law's own annihilation: Σ_t = s_t Q_n, s_t = (1 − κ) + κ a_t / ā, a_t = 2 z_tᴴ Γ z_t summed
over the degree (the energy the law removes on day t). κ = 0 is the fixed Q; κ = 1 is a pure 'annihilated energy is
re-created as noise' law. κ fitted per degree on 2015–16, NLL per real dof on 2017 (clim metric)."""
import math, sys, json
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
data = pp.Data(m, "clim")
year = data.year; tr = torch.where(year < 2017)[0]; te = torch.where(year == 2017)[0]
init, free = pp.init_from_regression(data, tr)
P, C = data.P, torch.complex128
tot, out = {}, {}
kap = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0]
for n in range(1, data.n_max + 1):
    Bx, Br, Q = free[n]
    L = torch.linalg.cholesky(Q.to(C) + 1e-10 * torch.eye(P, dtype=C)); ld = 2 * torch.log(torch.diagonal(L).real).sum()
    def prep(idx):
        T = len(idx); a = torch.zeros(T, dtype=torch.float64); items = []
        for kind, z, d, f, mm in pp._parts(data, n, idx):
            w = 2.0 if kind == "c" else 1.0
            im = (1j * mm.to(C))[None, :, None]
            r = d - (z @ Bx.T.to(C) + (im * z) @ Br.T.to(C))
            y = torch.linalg.solve_triangular(L, r.reshape(-1, P).T, upper=False).T.reshape(r.shape)
            items.append((kind, (y.abs() ** 2).sum(-1)))  # [T, k] Mahalanobis under Q
            for j in range(z.shape[1]):
                H = ((Bx + Bx.T) / 2).to(C) + 1j * float(mm[j]) * ((Br - Br.T) / 2).to(C)
                lam, V = torch.linalg.eigh(H)
                a += w * 2 * ((z[:, j] @ V.conj()).abs() ** 2 * torch.relu(-lam)).sum(-1)
        return a, items
    atr, Itr = prep(tr); ate, Ite = prep(te)
    abar = float(atr.mean())
    def nll(k, a, items):
        s = (1 - k) + k * a / abar
        v, c = 0.0, 0
        for kind, maha in items:
            sk = s[:, None]
            if kind == "c":
                v += float((maha / sk + P * torch.log(sk) + ld + P * math.log(math.pi) - 2 * data.logdetT[n]).sum()); c += 2 * P * maha.numel()
            else:
                v += float((0.5 * (maha / sk + P * torch.log(sk) + ld + P * math.log(2 * math.pi)) - data.logdetT[n]).sum()); c += P * maha.numel()
        return v, c
    kb = min(kap, key=lambda k: nll(k, atr, Itr)[0])
    r0, rb, r1 = nll(0.0, ate, Ite), nll(kb, ate, Ite), nll(1.0, ate, Ite)
    out[n] = {"kappa": kb, "fixed": round(r0[0] / r0[1], 4), "best": round(rb[0] / rb[1], 4), "pure": round(r1[0] / r1[1], 4),
              "a_cv": round(float(atr.std() / atr.mean()), 3)}
    for key, r in (("fixed", r0), ("best", rb), ("pure", r1)):
        tot.setdefault(key, [0.0, 0]); tot[key][0] += r[0]; tot[key][1] += r[1]
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, out[n], flush=True)
summary = {k: round(v / c, 4) for k, (v, c) in tot.items()}
print("total", summary)
json.dump({"by_degree": out, "total": summary}, open("/home/user/runs/pinn/ann_gain_clim.json", "w"), indent=1)
