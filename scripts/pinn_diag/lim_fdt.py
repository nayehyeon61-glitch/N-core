"""Discrete-time fluctuation–dissipation (LIM / stationarity) test: a1 = M(m) x0 + noise, with noise covariance
free (Q) or tied to the propagator by stationarity in the climatological metric, Q = I − M Mᴴ (θ-scaled)."""
import math, sys, json
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
year = m["year"]; tr = year < 2017; te = year == 2017
P = int(m["P"]); deg = m["deg"]; nmax = int(m["n_max"])
res = {"by_degree": {}}
tot = {k: [0.0, 0] for k in ("free", "fdt", "fdt_theta", "fdt_theta_m")}
neg_frac = []
for n in range(1, nmax + 1):
    sel = deg == n
    xf = m["x"][:, :P, sel].double().permute(0, 2, 1)
    f = m["f"][:, :, sel].double().permute(0, 2, 1)
    d = m["d"][:, :, sel].double().permute(0, 2, 1)
    x0 = 2 * xf - f           # the initial anomaly (x_flow = ½(x0 + f))
    a1 = f + d                # the analysis anomaly one day later
    C = torch.einsum("tmp,tmq->pq", x0[tr], x0[tr]) / (tr.sum() * x0.shape[1])
    ev, V = torch.linalg.eigh(C)
    T = (V / ev.clamp_min(ev.max() * 1e-6).sqrt()).T
    ldT = float(torch.linalg.slogdet(T)[1])
    Up, mp, U0 = pp.complex_basis(m["Dn"][n].double())
    proj = lambda a, U: torch.einsum("kj,tkp->tjp", U.conj(), (a @ T.T).to(U.dtype))
    parts = [("c", proj(x0, Up), proj(a1, Up), mp)]
    if U0.shape[1] > 0:
        parts.append(("0", proj(x0, U0.to(torch.complex128)), proj(a1, U0.to(torch.complex128)), torch.zeros(U0.shape[1], dtype=torch.float64)))
    # regression a1 = (Mx + i m Mr) x0 on the training years (real Mx, Mr)
    Xs, Ds = [], []
    for kind, z, a, mm in parts:
        w = math.sqrt(2.0 if kind == "c" else 1.0)
        im = (1j * mm.to(torch.complex128))[None, :, None]
        Xs.append(torch.cat([z[tr], im * z[tr]], -1).reshape(-1, 2 * P) * w); Ds.append(a[tr].reshape(-1, P) * w)
    X, D = torch.cat(Xs), torch.cat(Ds)
    Xri, Dri = torch.cat([X.real, X.imag]), torch.cat([D.real, D.imag])
    G = Xri.T @ Xri; G = G + 0.01 * G.diagonal().mean() * torch.eye(2 * P, dtype=torch.float64)
    B = torch.linalg.solve(G, Xri.T @ Dri).T
    Mx, Mr = B[:, :P].to(torch.complex128), B[:, P:].to(torch.complex128)
    num, den = 0.0, 0.0
    for kind, z, a, mm in parts:
        im = (1j * mm.to(torch.complex128))[None, :, None]
        r = (a[tr] - (z[tr] @ Mx.T + (im * z[tr]) @ Mr.T)).reshape(-1, P); w = 2.0 if kind == "c" else 1.0
        num = num + w * (r.conj().T @ r).real; den = den + w * r.shape[0]
    Qf = num / den; Qf = (Qf + Qf.T) / 2
    # fit θ (one per degree) and θ per wavenumber band on the training years for the FDT covariance
    def nll_of(Sfun, idx):
        s, cnt = 0.0, 0
        for kind, z, a, mm in parts:
            im = (1j * mm.to(torch.complex128))[None, :, None]
            r = a[idx] - (z[idx] @ Mx.T + (im * z[idx]) @ Mr.T)
            for j in range(r.shape[1]):
                S = Sfun(float(mm[j]))
                L = torch.linalg.cholesky(S)
                y = torch.linalg.solve_triangular(L, r[:, j].T, upper=False)
                maha = (y.abs() ** 2).sum(0); ld = 2 * torch.log(torch.diagonal(L).real).sum()
                if kind == "c":
                    s += float((maha + ld + P * math.log(math.pi) - 2 * ldT).sum()); cnt += 2 * P * r.shape[0]
                else:
                    s += float((0.5 * (maha + ld + P * math.log(2 * math.pi)) - ldT).sum()); cnt += P * r.shape[0]
        return s, cnt
    I = torch.eye(P, dtype=torch.complex128)
    def Qfdt(mm):
        M = Mx + 1j * mm * Mr
        S = I - M @ M.conj().T
        S = (S + S.conj().T) / 2
        lam, W = torch.linalg.eigh(S)
        return lam, W
    lams = [Qfdt(float(mm))[0] for _, _, _, ms in parts for mm in ms]
    lam_all = torch.cat(lams)
    neg_frac.append(float((lam_all < 0).double().mean()))
    def Sfdt(mm, th=1.0, floor=1e-3):
        lam, W = Qfdt(mm)
        return (W * (th * lam.clamp_min(floor)).to(torch.complex128)) @ W.conj().T
    # θ by a 1-d search on the training years
    best = None
    for th in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]:
        v, c = nll_of(lambda mm: Sfdt(mm, th), tr)
        if best is None or v / c < best[0]:
            best = (v / c, th)
    th = best[1]
    out = {}
    for key, fun in (("free", lambda mm: Qf.to(torch.complex128) + 1e-10 * I), ("fdt", lambda mm: Sfdt(mm, 1.0)),
                     ("fdt_theta", lambda mm: Sfdt(mm, th))):
        v, c = nll_of(fun, te)
        out[key] = round(v / c, 4); tot[key][0] += v; tot[key][1] += c
    res["by_degree"][n] = {**out, "theta": th, "neg_eig_frac": round(neg_frac[-1], 3),
                           "trace_Q_free": round(float(torch.trace(Qf)), 3),
                           "trace_Q_fdt_mean": round(float(torch.stack([l.clamp_min(0).sum() for l in lams]).mean()), 3)}
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, res["by_degree"][n], flush=True)
res["total_test_nll_per_dof"] = {k: round(v[0] / v[1], 4) for k, v in tot.items() if v[1]}
print(res["total_test_nll_per_dof"])
json.dump(res, open("/home/user/runs/pinn/lim_fdt.json", "w"), indent=1)
