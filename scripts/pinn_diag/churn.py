"""Onsager-style least-churn law: fit d = (B_x + i m B_r) z per degree in the energy metric with a penalty λ on the
Hermitian part sym(B_x) + i m anti(B_r) (the part that annihilates or creates energy), leaving the conversion
(skew-Hermitian) part free. Trace: explained energy on 2017 vs the energy churned by annihilation and stimulated
creation (W/m²). λ = 0 is the free law of §22."""
import json, math, sys
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
data = pp.Data(m, "energy")
year = data.year; tr = torch.where(year < 2017)[0]; te = torch.where(year == 2017)[0]
P = data.P; C = torch.complex128
A, DAY = 5.10064e14, 86400.0
grp = {"zeta": slice(0, 13), "temp": slice(13, 26), "lnps": slice(26, 27)}
idx = torch.arange(P)
def kmat(n):  # commutation on an n×n block in row-major vec
    K = torch.zeros(n * n, n * n, dtype=torch.float64)
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    K[(i * n + j).reshape(-1), (j * n + i).reshape(-1)] = 1
    return K
K = kmat(P); I = torch.eye(P * P, dtype=torch.float64)
lams = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
res = {l: {"err": torch.zeros(3, dtype=torch.float64), "tot": torch.zeros(3, dtype=torch.float64), "ann": 0.0, "stim": 0.0}
       for l in lams}
def stack(idx_s, n):
    rx, rd = [], []
    for kind, z, d, f, mm in pp._parts(data, n, idx_s):
        w = 2.0 if kind == "c" else 1.0
        im = (1j * mm.to(C))[None, :, None]
        rx.append(torch.cat([z, im * z], -1).reshape(-1, 2 * P) * math.sqrt(w)); rd.append(d.reshape(-1, P) * math.sqrt(w))
    X, D = torch.cat(rx), torch.cat(rd)
    return torch.cat([X.real, X.imag]), torch.cat([D.real, D.imag])
for n in range(1, data.n_max + 1):
    Xtr, Dtr = stack(tr, n)
    G = Xtr.T @ Xtr
    sc = float(G.diagonal().mean())
    rhs = (Xtr.T @ Dtr).T.reshape(-1)  # row i of B: G b_i = Xᵀ d_i
    ms = torch.cat([data.mc[n], torch.zeros(1, dtype=torch.float64)])
    c = float((data.mc[n] ** 2).mean()) if data.mc[n].numel() else 1.0
    # penalty on the 2P² vector of B = [B_x | B_r] (row-major over [P, 2P]); map B_x, B_r blocks
    E = torch.zeros(2 * P * P, 2 * P * P, dtype=torch.float64)
    ii, jj = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
    px = (ii * 2 * P + jj).reshape(-1); pr = (ii * 2 * P + P + jj).reshape(-1)
    Sx = 0.5 * (I + K); Sr = 0.5 * (I - K) * c
    E[px[:, None], px[None, :]] = Sx; E[pr[:, None], pr[None, :]] = Sr
    Gb = torch.block_diag(*[G] * P) + 0.01 * sc * torch.eye(2 * P * P, dtype=torch.float64)
    Xte, Dte = stack(te, n)
    for l in lams:
        b = torch.linalg.solve(Gb + l * sc * E, rhs)
        B = b.reshape(P, 2 * P)
        Bx, Br = B[:, :P], B[:, P:]
        R = Dte - Xte @ B.T
        for g, s in enumerate(grp.values()):
            res[l]["err"][g] += float((R[:, s] ** 2).sum()); res[l]["tot"][g] += float((Dte[:, s] ** 2).sum())
        # churn on the test samples (energy metric: power = Re zᴴ H z per day; m > 0 coefficients count twice)
        for kind, z, d, f, mm in pp._parts(data, n, te):
            w = 2.0 if kind == "c" else 1.0
            for j in range(z.shape[1]):
                H = ((Bx + Bx.T) / 2).to(C) + 1j * float(mm[j]) * ((Br - Br.T) / 2).to(C)
                lam, V = torch.linalg.eigh(H)
                y = (z[:, j] @ V.conj()).abs() ** 2  # [T, P]
                res[l]["ann"] += w * float((y * torch.relu(-lam)).sum(-1).mean())
                res[l]["stim"] += w * float((y * torch.relu(lam)).sum(-1).mean())
out = {}
for l in lams:
    r = res[l]
    ex = {g: round(float(1 - r["err"][i] / r["tot"][i]), 4) for i, g in enumerate(grp)}
    ex["all"] = round(float(1 - r["err"].sum() / r["tot"].sum()), 4)
    out[l] = {"explained": ex, "annihilation_wm2": round(r["ann"] / DAY / A, 3), "stimulated_wm2": round(r["stim"] / DAY / A, 3)}
    print(l, out[l], flush=True)
json.dump(out, open("/home/user/runs/pinn/churn_energy.json", "w"), indent=1)
