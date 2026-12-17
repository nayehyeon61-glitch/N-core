"""Loop 5: noise shape in the law's own normal modes (eigenvectors V of the Hermitian part H(m) of the law, per m):
(a) diagV  : V diag(Vᴴ Q V) Vᴴ — the best any 'modes carry independent noise' form can do (shape from data);
(b) power  : V diag(c |λ|^β + s) Vᴴ — one spectral law over damped and growing modes;
(c) two    : damped c_d γ^β + s, growing c_p λ₊^β + s — annihilation bath and creation (port) bath.
Mean = free law (fixed). Test NLL per real dof (2017), clim metric. Also the mean-power balance:
noise energy ½ tr(E Σ) against the energy the law removes (annihilation) per day."""
import math, sys, json
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1); torch.manual_seed(0)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
data = pp.Data(m, "clim")
year = data.year; tr = torch.where(year < 2017)[0]; te = torch.where(year == 2017)[0]
init, free = pp.init_from_regression(data, tr)
P = data.P
C = torch.complex128
out, tot = {}, {}
for n in range(1, data.n_max + 1):
    Bx, Br, Q = free[n]
    Qc = Q.to(C)
    def res(idx):
        o = []
        for kind, z, d, f, mm in pp._parts(data, n, idx):
            im = (1j * mm.to(C))[None, :, None]
            o.append((kind, z, d - (z @ Bx.T.to(C) + (im * z) @ Br.T.to(C)), mm))
        return o
    Rtr, Rte = res(tr), res(te)
    eig = {}
    def E(mm):
        if mm not in eig:
            H = ((Bx + Bx.T) / 2).to(C) + 1j * mm * ((Br - Br.T) / 2).to(C)
            lam, V = torch.linalg.eigh(H)
            dq = torch.einsum("ip,ij,jp->p", V.conj(), Qc, V).real
            eig[mm] = (lam, V, dq)
        return eig[mm]
    def nll(qfun, R, need_grad=False):
        s, c = 0.0, 0
        for kind, z, r, ms in R:
            for j in range(r.shape[1]):
                lam, V, dq = E(float(ms[j]))
                q = qfun(lam, dq)
                y = r[:, j] @ V.conj()  # coefficients in the mode basis: Vᴴ r
                maha = ((y.abs() ** 2) / q).sum(-1); ld = torch.log(q).sum()
                if kind == "c":
                    s = s + (maha + ld + P * math.log(math.pi) - 2 * data.logdetT[n]).sum(); c += 2 * P * r.shape[0]
                else:
                    s = s + (0.5 * (maha + ld + P * math.log(2 * math.pi)) - data.logdetT[n]).sum(); c += P * r.shape[0]
        return s, c
    def full(R):
        s, c = 0.0, 0
        L = torch.linalg.cholesky(Qc + 1e-10 * torch.eye(P, dtype=C)); ld = 2 * torch.log(torch.diagonal(L).real).sum()
        for kind, z, r, ms in R:
            y = torch.linalg.solve_triangular(L, r.reshape(-1, P).T, upper=False).T
            maha = (y.abs() ** 2).sum(-1)
            if kind == "c":
                s += float((maha + ld + P * math.log(math.pi)).sum() - 2 * data.logdetT[n] * maha.numel()); c += 2 * P * maha.numel()
            else:
                s += float((0.5 * (maha + ld + P * math.log(2 * math.pi))).sum() - data.logdetT[n] * maha.numel()); c += P * maha.numel()
        return s, c
    res_n = {"free": full(Rte)}
    res_n["diagV"] = tuple(float(x) if i == 0 else x for i, x in enumerate(nll(lambda lam, dq: dq.clamp_min(1e-12), Rte)))
    # (b) power law and (c) two baths, fitted by Adam on train
    def fit(kind):
        p = {"lc": torch.zeros((), dtype=torch.float64, requires_grad=True),
             "b": torch.tensor(0.5, dtype=torch.float64, requires_grad=True),
             "ls": torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)}
        if kind == "two":
            p["lcp"] = torch.zeros((), dtype=torch.float64, requires_grad=True)
            p["bp"] = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        scale = float(torch.stack([E(float(mm))[0].abs().mean() for _, _, _, ms in Rtr for mm in ms[:3]]).mean())
        def q(lam, dq):
            a = lam.abs() / scale + 1e-12
            if kind == "power":
                return torch.exp(p["lc"]) * a ** p["b"] + torch.exp(p["ls"])
            g = torch.where(lam < 0, a, torch.zeros_like(a)); u = torch.where(lam >= 0, a, torch.zeros_like(a))
            return (torch.exp(p["lc"]) * (g + 1e-12) ** p["b"] * (lam < 0) + torch.exp(p["lcp"]) * (u + 1e-12) ** p["bp"] * (lam >= 0)
                    + torch.exp(p["ls"]))
        opt = torch.optim.Adam(list(p.values()), lr=0.05)
        for it in range(120):
            opt.zero_grad(); v, c = nll(q, Rtr); (v / c).backward(); opt.step()
        with torch.no_grad():
            v, c = nll(q, Rte)
        return (float(v), c), {k: round(float(x), 3) for k, x in p.items()}
    res_n["power"], pw = fit("power")
    res_n["two"], tw = fit("two")
    # mean-power balance (train): noise energy per coefficient-day vs energy removed by annihilation
    En, Ea = 0.0, 0.0
    for kind, z, r, ms in Rtr:
        for j in range(r.shape[1]):
            lam, V, dq = E(float(ms[j]))
            y = z[:, j] @ V.conj()
            g = torch.relu(-lam)
            Ea += float(((y.abs() ** 2) * g).sum(-1).mean())   # ⟨zᴴ Γ z⟩ (metric units, per day)
            En += float(dq.sum()) * 0.5                         # ½ tr Q
    out[n] = {k: round(v / c, 4) for k, (v, c) in res_n.items()}
    out[n].update(power=pw, two=tw, noise_over_annih=round(En / max(Ea, 1e-30), 3))
    for k, (v, c) in res_n.items():
        tot.setdefault(k, [0.0, 0]); tot[k][0] += v; tot[k][1] += c
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, out[n], flush=True)
summary = {k: round(v / c, 4) for k, (v, c) in tot.items()}
print("total", summary)
json.dump({"by_degree": out, "total": summary}, open("/home/user/runs/pinn/shape_clim.json", "w"), indent=1)
