"""Loop 5 diagnostics on the residual of the free mean law (clim metric):
(1) largest fluctuation-dissipation share: θ_max with Q − 2θΓ(m) ⪰ 0 for every m of the degree;
(2) alignment of Q with the law's damping directions;
(3) state-dependent (multiplicative) amplitude: Q_t = G_t Q G_t, G_t = diag(exp g_group(features_t)) from a small net."""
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
grp = torch.zeros(P, dtype=torch.long)
for gi, g in enumerate(data.groups.values()):
    grp[torch.as_tensor(g)] = gi
NG = len(data.groups)
print("groups", {k: len(g) for k, g in data.groups.items()})
split, W, Lc, ldQ = {}, {}, {}, {}
for n in range(1, data.n_max + 1):
    Bx, Br, Q = free[n]
    Qc = Q.to(torch.complex128)
    L = torch.linalg.cholesky(Qc + 1e-10 * torch.eye(P, dtype=torch.complex128))
    Lc[n] = L; ldQ[n] = 2 * torch.log(torch.diagonal(L).real).sum()
    Li = torch.linalg.inv(L)
    th_min, trG, align = math.inf, [], []
    allp = pp._parts(data, n, torch.arange(len(year)))
    ms = sorted(set(float(x) for _, _, _, _, mm in allp for x in mm))
    for mm in ms:
        H = ((Bx + Bx.T) / 2).to(torch.complex128) + 1j * mm * ((Br - Br.T) / 2).to(torch.complex128)
        lam, V = torch.linalg.eigh(H)
        g = torch.relu(-lam)
        G = (V * g.to(torch.complex128)) @ V.conj().T
        A = Li @ (2 * G) @ Li.conj().T
        top = float(torch.linalg.eigvalsh((A + A.conj().T) / 2).max())
        if top > 0:
            th_min = min(th_min, 1 / top)
        trG.append(float(g.sum()))
        dq = torch.einsum("ip,ij,jp->p", V.conj(), Qc, V).real
        ok = g > 1e-12
        if ok.sum() > 3:
            a, b = torch.log(dq[ok]), torch.log(g[ok])
            align.append(float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
    share = 2 * th_min * (sum(trG) / len(trG)) / float(torch.trace(Q))
    split[n] = {"theta_max": th_min, "fdt_share": round(share, 4),
                "align_corr": round(sum(align) / max(len(align), 1), 3)}
    # residuals for the gain fit
    def res(idx):
        out = []
        for kind, z, d, f, mm in pp._parts(data, n, idx):
            im = (1j * mm.to(torch.complex128))[None, :, None]
            r = d - (z @ Bx.T.to(torch.complex128) + (im * z) @ Br.T.to(torch.complex128))
            out.append((kind, r))
        return out
    W[n] = (res(tr), res(te))
    if n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30):
        print(n, split[n], flush=True)
shares = [split[n]["fdt_share"] for n in split]
print("fdt share mean", round(sum(shares) / len(shares), 4), "min", min(shares), "max", max(shares), flush=True)

F = data.feat[1].shape[1]
class Gain(torch.nn.Module):
    def __init__(s, hidden):
        super().__init__()
        s.bias = torch.nn.Parameter(torch.zeros(data.n_max + 1, NG, dtype=torch.float64))
        s.net = None
        if hidden:
            s.net = torch.nn.Sequential(torch.nn.Linear(F, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, NG)).double()
            torch.nn.init.zeros_(s.net[-1].weight); torch.nn.init.zeros_(s.net[-1].bias)
    def forward(s, n, feat):
        g = s.bias[n][None].expand(feat.shape[0], NG)
        return g + (s.net(feat) if s.net is not None else 0)

def nll(model, which, idx_all):
    tot, dof = 0.0, 0
    for n in range(1, data.n_max + 1):
        feat = data.feat[n][idx_all]
        g = model(n, feat)[:, grp]  # [T, P] log gain per component
        for kind, r in W[n][which]:
            rs = r / torch.exp(g)[:, None, :].to(torch.complex128)
            y = torch.linalg.solve_triangular(Lc[n], rs.reshape(-1, P).T, upper=False).T.reshape(rs.shape)
            maha = (y.abs() ** 2).sum(-1)  # [T, k]
            ld = ldQ[n] + 2 * g.sum(-1)[:, None]  # log det of G Q G
            k = r.shape[1]
            if kind == "c":
                tot = tot + (maha + ld + P * math.log(math.pi) - 2 * data.logdetT[n]).sum(); dof += 2 * P * r.shape[0] * k
            else:
                tot = tot + (0.5 * (maha + ld + P * math.log(2 * math.pi)) - data.logdetT[n]).sum(); dof += P * r.shape[0] * k
    return tot, dof

out = {"split": split}
for name, hidden in (("fixed", 0), ("degree_bias", 0), ("state_net", 16)):
    model = Gain(hidden)
    if name != "fixed":
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        for it in range(150):
            opt.zero_grad(); v, c = nll(model, 0, tr); (v / c).backward(); opt.step()
    with torch.no_grad():
        vtr, ctr = nll(model, 0, tr); vte, cte = nll(model, 1, te)
    out[name] = {"train": round(float(vtr) / ctr, 4), "test": round(float(vte) / cte, 4)}
    print(name, out[name], flush=True)
    if name == "state_net":
        with torch.no_grad():
            gs = torch.cat([model(n, data.feat[n][te]) for n in range(1, data.n_max + 1)])
        out["state_gain_std_test"] = [round(float(x), 3) for x in gs.std(0)]
        print("gain std over samples (per group)", out["state_gain_std_test"])
json.dump(out, open("/home/user/runs/pinn/split_clim.json", "w"), indent=1)
