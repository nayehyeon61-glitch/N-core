"""Noise structures for the residual of the free mean law (fixed), per degree, in the clim metric:
free Q | GFINN 2θΓ(m) | mode temperatures 2θ V γ^{1−α} Vᴴ | two baths 2θΓ(m) + s²I | two baths with free Q_s."""
import math, sys, json
import torch
sys.path.insert(0, "/home/user/N-core/scripts"); sys.path.insert(0, "/home/user/N-core")
import pinn_pi_fit as pp
torch.set_num_threads(1)
m = torch.load("/home/user/runs/pinn/modes.pt", weights_only=False)
data = pp.Data(m, sys.argv[1] if len(sys.argv) > 1 else "clim")
year = data.year; tr = torch.where(year < 2017)[0]; te = torch.where(year == 2017)[0]
init, free = pp.init_from_regression(data, tr)
P = data.P
I = torch.eye(P, dtype=torch.complex128)
tot = {}
out = {}
for n in range(1, data.n_max + 1):
    Bx, Br, Q = free[n]
    parts_tr, parts_te = pp._parts(data, n, tr), pp._parts(data, n, te)
    def residuals(parts):
        rs = []
        for kind, z, d, f, mm in parts:
            im = (1j * mm.to(torch.complex128))[None, :, None]
            r = d - (z @ Bx.T.to(torch.complex128) + (im * z) @ Br.T.to(torch.complex128))
            rs.append((kind, r, mm))
        return rs
    Rtr, Rte = residuals(parts_tr), residuals(parts_te)
    def eig(mm):
        H = ((Bx + Bx.T) / 2).to(torch.complex128) + 1j * mm * ((Br - Br.T) / 2).to(torch.complex128)
        return torch.linalg.eigh(H)
    eigs = {}
    lam_scale = None
    def gam(mm):
        if mm not in eigs:
            eigs[mm] = eig(mm)
        lam, V = eigs[mm]
        return torch.relu(-lam), V
    allg = torch.cat([gam(float(mm))[0] for _, _, ms in Rtr for mm in ms])
    eps0 = 0.01 * float(allg[allg > 0].mean()) if bool((allg > 0).any()) else 1e-6
    def nll(Sfun, R):
        s, c = 0.0, 0
        for kind, r, ms in R:
            for j in range(r.shape[1]):
                S = Sfun(float(ms[j]))
                L = torch.linalg.cholesky(S)
                y = torch.linalg.solve_triangular(L, r[:, j].T, upper=False)
                maha = (y.abs() ** 2).sum(0); ld = 2 * torch.log(torch.diagonal(L).real).sum()
                if kind == "c":
                    s += float((maha + ld + P * math.log(math.pi) - 2 * data.logdetT[n]).sum()); c += 2 * P * r.shape[0]
                else:
                    s += float((0.5 * (maha + ld + P * math.log(2 * math.pi)) - data.logdetT[n]).sum()); c += P * r.shape[0]
        return s, c
    def S_gfinn(th, mm):
        g, V = gam(mm)
        return (V * (2 * th * (g + eps0)).to(torch.complex128)) @ V.conj().T
    def S_mode(th, al, mm):
        g, V = gam(mm)
        return (V * (2 * th * (g + eps0) ** (1 - al)).to(torch.complex128)) @ V.conj().T
    def S_two(th, s2, mm):
        return S_gfinn(th, mm) + s2 * I
    grid_th = [10 ** k for k in torch.linspace(-3, 3, 25).tolist()]
    res = {}
    v, c = nll(lambda mm: Q.to(torch.complex128) + 1e-10 * I, Rte); res["free"] = (v, c)
    # GFINN: θ
    best = min(((nll(lambda mm, t=t: S_gfinn(t, mm), Rtr)[0], t) for t in grid_th))
    res["gfinn"] = nll(lambda mm: S_gfinn(best[1], mm), Rte)
    # mode temperatures: α ∈ [0, 1], θ re-fit
    bm = None
    for al in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        gm = float(((allg + eps0) ** (1 - al)).mean())
        for t in [x / gm for x in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0)]:
            v = nll(lambda mm: S_mode(t, al, mm), Rtr)[0]
            if bm is None or v < bm[0]:
                bm = (v, t, al)
    res["mode_temp"] = nll(lambda mm: S_mode(bm[1], bm[2], mm), Rte)
    # two baths: 2θΓ + s² I (isotropic spontaneous creation in the metric)
    qs = float(torch.trace(Q)) / P
    b2 = None
    for t in [best[1] * f for f in (0.0, 0.1, 0.3, 0.6, 1.0)]:
        for s2 in [qs * f for f in (0.1, 0.25, 0.5, 0.75, 1.0)]:
            v = nll(lambda mm: S_two(max(t, 1e-30), s2, mm), Rtr)[0]
            if b2 is None or v < b2[0]:
                b2 = (v, t, s2)
    res["two_baths"] = nll(lambda mm: S_two(max(b2[1], 1e-30), b2[2], mm), Rte)
    out[n] = {k: round(v / c, 4) for k, (v, c) in res.items()}
    out[n].update(alpha=bm[2], fdt_share=round(float(b2[1] * 2 * float((allg + eps0).mean()) /
                                                     (b2[1] * 2 * float((allg + eps0).mean()) + b2[2])), 3))
    for k, (v, c) in res.items():
        tot.setdefault(k, [0.0, 0]); tot[k][0] += v; tot[k][1] += c
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, out[n], flush=True)
summary = {k: round(v / c, 4) for k, (v, c) in tot.items()}
print("total", summary)
json.dump({"by_degree": out, "total": summary}, open(f"/home/user/runs/pinn/noise_forms_{sys.argv[1] if len(sys.argv) > 1 else 'clim'}.json", "w"), indent=1)
