"""The Π field and the Itô noise bound in one physics-informed network (design.md §54).

Raissi, Perdikaris & Karniadakis (arXiv:1711.10561) put a network under a known equation and train it on the data and
on the equation's residual. Here the equation is the core's own (it is solved exactly by the core), and what is
learned is the law of what the core misses in a day, written with the structure of a stochastic GENERIC system
(Öttinger; Zhang, Shin & Karniadakis, GFINNs, arXiv:2109.00092): per total wavenumber n, in the coordinates z = T_n x
of a metric G_n = T_nᵀ T_n on the P components of a mode,

    d z = [ A z + R ∂_λz − K z ] dt + σ dW ,      σ σᵀ = 2 θ K                     (one day: dt = 1)

    A = −Aᵀ        conversion (keeps |z|², the metric's quadratic form: no creation, no annihilation)
    R = Rᵀ         conversion along the planet's rotation (∂_λ is antisymmetric: R ∂_λ keeps |z|² as well)
    K = K ≥ 0      annihilation: removes |z|² at the rate 2 zᵀKz
    σσᵀ = 2θK      creation: the noise is the annihilation's own fluctuation (fluctuation–dissipation), θ its
                   temperature. Alone, the law relaxes to the Gaussian N(0, θ G⁻¹): creation and annihilation balance
                   there (Landau & Lifshitz §124: ⟨y yᵀ⟩ = γ + γᵀ). The Itô noise is no longer a second process with its
                   own reservoir: it is the creation face of K.

The loss is the Euler–Maruyama likelihood of the one-day residual d (GFINNs eq. 4.3; Dietrich et al. arXiv:2106.09004):
the residual is split into its mean (the creation/annihilation structure A, R, K) and its Gaussian part (the noise
2θK), both from the same K. The flow form evaluates the law on the mean state of the day ½(x₀ + forecast), the
one-stage implicit Runge–Kutta (midpoint) of Raissi et al. §3. The network: the gains of K, θ and A as functions of the
state's invariants (season, the energy of the degree and of the large and synoptic scales against their climatology),
so that annihilation and temperature can depend on the flow (a saturating cascade, a seasonal bath). The physics term
of the loss asks that the energy the law supplies in expectation (mean, mean², noise) equals the core's one-day energy
deficit in every band.

Two metrics G are compared (``--metric``): "energy" (the moist total energy W_n of design.md §25: equilibrium =
equipartition of energy) and "clim" (the inverse climatological covariance of the anomalies of the degree:
equilibrium = the climatology, Landau's Gaussian weight of §113 with β = C⁻¹).

    python scripts/pinn_pi_fit.py prep --samples runs/pifield_v6do/samples.pt --world runs/pifield_v6do/world.json \
        --out runs/pinn
    python scripts/pinn_pi_fit.py fit --out runs/pinn --metric clim --report runs/pinn/fit_clim.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from ncore.stochastic.kahler import energy_weights  # noqa: E402

KST = dt.timezone(dt.timedelta(hours=9))
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25+": (25, 99)}
DAY = 86400.0


def log(msg):
    print(f"[{dt.datetime.now(KST).strftime('%H:%M:%S KST')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- prep
@torch.no_grad()
def prep(a):
    """Mode-space data of the samples: anomalies of the day-mean state x and its rotation ∂_λx, the residual d (source
    removed) and the forecast anomaly f, per mode [T, P, modes]; energy weights per degree; season and year."""
    from ncore.forecast import Forecaster
    from pi_field_fit import Law, day_of_year

    os.makedirs(a.out, exist_ok=True)
    smp = torch.load(a.samples, weights_only=False)
    X, D, F, t = (torch.cat(smp[k]) for k in ("X", "D", "F", "t"))
    doy = day_of_year(t)
    year = torch.tensor([int(d[:4]) for d in smp["dates"]])
    log(f"{len(X)} samples, years {sorted(set(year.tolist()))}")
    world = "core:" + json.dumps(json.load(open(a.world)))
    fc = Forecaster(a.data, {"base": world})
    core = fc.models["base"].core
    fields = tuple(smp.get("fields", ("zeta", "temp", "lnps")))
    if fields[-1] != "lnps":
        fields = fields + ("lnps",)
    law = Law(core, a.n_max, fields)
    P = law.P
    tr = year < year.max()
    xbar, src = law.mean_fields(X[tr], D[tr], doy[tr])  # seasonal mean state and source from the training years
    S = (X + F) / 2  # the flow form: the law on the mean state of the day
    reg, da = law.anomalies(S, D, doy, xbar, src, ("x", "dx"))
    ones = torch.ones(2 * P)
    xm = law.modes(reg, ones)  # [T, 2P, M]
    dm = law.modes(da, ones[:P])
    del reg, da
    from pi_field_fit import seasonal
    fa = F - seasonal(xbar, doy).to(F)
    fm = law.modes(fa, ones[:P])
    W = torch.zeros(a.n_max + 1, P, dtype=torch.float64)
    for n in range(1, a.n_max + 1):
        W[n] = energy_weights(core, law.rows, n)
    # ∂_λ (the generator of the planet's rotation) within every degree, as the mesh's operators give it:
    # Dn[n][i, j] = mode i of ∂_λ(mode j); its eigenvalues ±i m give the zonal wavenumbers of the degree
    Dn = {}
    for n in range(1, a.n_max + 1):
        sel = law.deg == n
        basis = law.inv[sel].double()  # [k, V]
        rot = law.rotate(basis[:, None, :].float())[:, 0].double()  # [k, V]
        Dn[n] = (rot @ law.fwd[:, sel]).T  # [k, k]: column j = mode coordinates of ∂_λ(mode j)
    out = {"x": xm[:, :P].contiguous(), "r": xm[:, P:].contiguous(), "d": dm, "f": fm, "deg": law.deg.clone(), "W": W,
           "doy": doy, "year": year, "dates": list(smp["dates"]), "n_max": a.n_max, "P": P,
           "rows": {k: [v.start, v.stop] for k, v in law.rows.items()}, "area": law.area,
           "xbar": xbar.float(), "src": src.float(), "fields": list(fields), "world": world, "Dn": Dn}
    torch.save(out, os.path.join(a.out, "modes.pt"))
    log(f"saved {os.path.join(a.out, 'modes.pt')}: x {tuple(xm.shape)}, d {tuple(dm.shape)}")


# ---------------------------------------------------------------------------------------------- the law
def features(E, Ebar, doy, n: int, n_max: int, Eb_low, Eb_syn):
    """The invariants the network reads, per sample: season, the degree, log energy of the degree per field group
    against its climatological mean, and of the large (n1–5) and synoptic (n6–12) scales."""
    T = E.shape[0]
    a = 2 * math.pi * doy.double() / 365.25
    cols = [torch.cos(a), torch.sin(a), torch.full((T,), n / n_max, dtype=torch.float64)]
    cols += [torch.log((E[:, g] + 1e-30) / (Ebar[g] + 1e-30)).clamp(-5, 5) for g in range(E.shape[1])]
    cols += [torch.log(Eb_low).clamp(-5, 5), torch.log(Eb_syn).clamp(-5, 5)]
    return torch.stack(cols, 1)


def complex_basis(D: torch.Tensor, tol: float = 0.25):
    """The zonal-wavenumber basis of one degree: ∂_λ (real, antisymmetric up to the mesh's error) = −i H with H = i D
    Hermitian; its eigenvectors U (columns) carry ∂_λ ↦ i m. Returns (U_pos [k, n_pos], m_pos [n_pos] > 0, U_0 [k, n_0]
    real, the m = 0 vectors): the m < 0 coefficients are the conjugates of the m > 0 ones for a real field."""
    Da = (D - D.T) / 2
    H = 1j * Da.to(torch.complex128)
    mu, U = torch.linalg.eigh(H)
    m = -mu  # ∂_λ u = D u = −i H u = −i μ u = i m u
    pos = m > tol
    zero = m.abs() <= tol
    U0 = U[:, zero]
    if U0.shape[1] > 0:  # the m = 0 vectors made real (a real field's zonal mean is real)
        R = torch.cat([U0.real, U0.imag], 1)
        q, _ = torch.linalg.qr(R)
        U0 = q[:, :U0.shape[1]]
    return U[:, pos], m[pos], U0.real.double()


WB2_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


def exergy_factor(m: dict) -> torch.Tensor:
    """[P]: factor from the total-energy norm's temperature weight c_p/T_r (Ehrendorfer et al. 1999) to Lorenz's
    available potential energy c_p γ, γ = κ/max(κT − ∂T/∂ln σ, κT/5) on the US standard atmosphere at the 13 σ = p/p₀
    levels (the stability the Itô reservoir books its APE loss with; cf. Marquet's moist-air exergy norm). 1 elsewhere."""
    from ncore.dynamics.primitive import KAPPA, standard_atmosphere_temperature
    from ncore.stochastic.kahler import T_REF

    lo, hi = m["rows"]["temp"]
    if hi - lo != len(WB2_LEVELS):
        raise ValueError(f"exergy metric expects {len(WB2_LEVELS)} temperature layers, got {hi - lo}")
    p = np.array(WB2_LEVELS, dtype=np.float64) * 100.0
    T = standard_atmosphere_temperature(p)
    dT = np.gradient(T, np.log(p))
    gam = KAPPA / np.maximum(KAPPA * T - dT, 0.2 * KAPPA * T)
    f = torch.ones(int(m["P"]), dtype=torch.float64)
    f[lo:hi] = torch.as_tensor(gam * T_REF)
    return f


class Data:
    """Per-degree complex coefficients in the metric coordinates: ẑ [T, j, P] for the zonal wavenumbers m_j > 0 and the
    real m = 0 coefficients; the law acts on them as G(m) (∂_λ ↦ i m)."""

    def __init__(self, m: dict, metric: str):
        self.n_max, self.P = int(m["n_max"]), int(m["P"])
        self.deg, self.W = m["deg"], m["W"]
        self.doy, self.year = m["doy"], m["year"]
        tr = self.year < self.year.max()
        groups = {k: list(range(*v)) for k, v in m["rows"].items()}
        self.groups = groups
        self.T, self.logdetT, self.Ez = {}, {}, {}
        self.zc, self.dc, self.fc, self.mc = {}, {}, {}, {}  # complex m > 0
        self.z0, self.d0, self.f0 = {}, {}, {}  # real m = 0
        self.U = {}
        E_deg = {}
        for n in range(1, self.n_max + 1):
            sel = self.deg == n
            x = m["x"][:, :, sel].double().permute(0, 2, 1)  # [T, k, P]
            d = m["d"][:, :, sel].double().permute(0, 2, 1)
            f = m["f"][:, :, sel].double().permute(0, 2, 1)
            w = self.W[n]
            if metric == "exergy":  # design.md §55: T weighted by Lorenz's c_p γ (the reservoir's APE) instead of c_p/T_r
                w = w * exergy_factor(m)
            if metric in ("energy", "exergy"):
                T = torch.diag(w.sqrt())
            elif metric == "clim":
                C = torch.einsum("tmp,tmq->pq", x[tr], x[tr]) / (x[tr].shape[0] * x.shape[1])
                ev, V = torch.linalg.eigh(C)
                T = (V / ev.clamp_min(ev.max() * 1e-6).sqrt()).T
            else:
                raise ValueError(metric)
            self.T[n] = T
            self.logdetT[n] = float(torch.linalg.slogdet(T)[1])
            Ti = torch.linalg.inv(T)
            self.Ez[n] = Ti.T @ torch.diag(w) @ Ti  # E = ½ zᵀ Ez z
            Up, mp, U0 = complex_basis(m["Dn"][n].double())
            self.U[n] = (Up, mp, U0)
            zz, dd, ff = x @ T.T, d @ T.T, f @ T.T
            proj = lambda a, U: torch.einsum("kj,tkp->tjp", U.conj(), a.to(U.dtype))  # noqa: E731
            self.zc[n], self.dc[n], self.fc[n], self.mc[n] = proj(zz, Up), proj(dd, Up), proj(ff, Up), mp
            self.z0[n], self.d0[n], self.f0[n] = proj(zz, U0), proj(dd, U0), proj(ff, U0)
            E_deg[n] = torch.stack([0.5 * (w[ix] * x[..., ix] ** 2).sum((-1, -2)) for ix in groups.values()], 1)
        self.E_deg = E_deg
        Ebar = {n: E_deg[n][tr].mean(0) for n in E_deg}
        low = sum(E_deg[n].sum(1) for n in range(1, 6))
        syn = sum(E_deg[n].sum(1) for n in range(6, 13))
        low, syn = low / low[tr].mean(), syn / syn[tr].mean()
        self.feat = {n: features(E_deg[n], Ebar[n], self.doy, n, self.n_max, low, syn) for n in E_deg}


class GenericLaw(nn.Module):
    """Per degree n, in the metric coordinates and on the zonal wavenumber m (∂_λ ↦ i m), from two real matrices
    B_x, B_r (the law of §22 on x′ and ∂_λx′):

        conversion  C(m) = anti(B_x) + i m sym(B_r)            anti-Hermitian: keeps |ẑ|²
        H(m)        = sym(B_x) + i m anti(B_r) = V Λ Vᴴ         Hermitian: what the law creates (Λ > 0) or removes (Λ < 0)
        annihilation Γ(m) = V (max(−Λ, 0) + ε) Vᴴ ≥ 0          ε: background annihilation of every direction
        port        P(m) = V max(Λ, 0) Vᴴ ≥ 0                   stimulated creation (deterministic, from the mean state)
        drift       G(m) = g_A C(m) + P(m) − g_K Γ(m)           (P dropped with ``port`` False: a closed GENERIC law)
        noise       Σ(m) = 2 θ g_θ g_K Γ(m)                     fluctuation–dissipation: the annihilation's own noise

    (g_A, g_K, g_θ) = e^{network(features)} (1 without the network). The Itô noise is the creation face of Γ."""

    def __init__(self, n_max: int, P: int, init: dict | None = None, hidden: int = 32, n_feat: int = 8,
                 net: bool = False, port: bool = True):
        super().__init__()
        self.n_max, self.P, self.port = n_max, P, port
        N = n_max + 1
        self.Bx = nn.Parameter(torch.zeros(N, P, P, dtype=torch.float64))
        self.Br = nn.Parameter(torch.zeros(N, P, P, dtype=torch.float64))
        self.log_eps = nn.Parameter(torch.full((N,), -6.0, dtype=torch.float64))
        self.log_theta = nn.Parameter(torch.zeros(N, dtype=torch.float64))
        if init is not None:
            with torch.no_grad():
                for k in ("Bx", "Br", "log_eps", "log_theta"):
                    getattr(self, k).copy_(init[k])
        self.net = None
        if net:
            self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                     nn.Linear(hidden, 3)).double()
            with torch.no_grad():  # start at gain 1: the linear law
                self.net[-1].weight.zero_()
                self.net[-1].bias.zero_()

    def mats(self, n: int, m: torch.Tensor):
        """Conversion C(m), annihilation Γ(m), port P(m) (or None) [j, P, P] and θ for the wavenumbers m [j]."""
        Bx, Br = self.Bx[n], self.Br[n]
        im = (1j * m.to(torch.complex128))[:, None, None]
        cx = lambda a: a.to(torch.complex128)[None]  # noqa: E731
        conv = cx((Bx - Bx.T) / 2) + im * cx((Br + Br.T) / 2)
        H = cx((Bx + Bx.T) / 2) + im * cx((Br - Br.T) / 2)
        lam, V = torch.linalg.eigh(H)
        eps = torch.exp(self.log_eps[n])
        Vh = V.conj().transpose(-1, -2)
        Gam = (V * (torch.relu(-lam) + eps).to(torch.complex128)[:, None, :]) @ Vh
        port = (V * torch.relu(lam).to(torch.complex128)[:, None, :]) @ Vh if self.port else None
        return conv, Gam, port, torch.exp(self.log_theta[n])

    def gains(self, feat):
        if self.net is None:
            z = torch.zeros(feat.shape[0], dtype=torch.float64)
            return z, z, z
        g = self.net(feat)
        return g[:, 0], g[:, 1], g[:, 2]


def _drift(law, n, m, z, gA, gK):
    conv, Gam, port, th = law.mats(n, m)
    eA = torch.exp(gA).to(torch.complex128)[:, None, None]
    eK = torch.exp(gK).to(torch.complex128)[:, None, None]
    mu = eA * torch.einsum("jpq,tjq->tjp", conv, z) - eK * torch.einsum("jpq,tjq->tjp", Gam, z)
    if port is not None:
        mu = mu + torch.einsum("jpq,tjq->tjp", port, z)
    return mu, Gam, th


def _parts(data, n, idx):
    """(kind, z, d, f, m) for the complex m > 0 coefficients and the real m = 0 ones of degree n."""
    out = []
    if data.zc[n].shape[1] > 0:
        out.append(("c", data.zc[n][idx], data.dc[n][idx], data.fc[n][idx], data.mc[n]))
    if data.z0[n].shape[1] > 0:
        c = lambda a: a.to(torch.complex128)  # noqa: E731
        out.append(("0", c(data.z0[n][idx]), c(data.d0[n][idx]), c(data.f0[n][idx]),
                    torch.zeros(data.z0[n].shape[1], dtype=torch.float64)))
    return out


def nll_terms(law, data, n: int, idx, ledger: bool = False):
    """Negative log-likelihood (nats, summed) of the residual of degree n over the samples idx: circular complex
    Gaussian for m > 0 (each coefficient = two real numbers), real Gaussian for m = 0; ``dof`` = real numbers. With
    ``ledger``: the expected energy the law supplies to the forecast and the observed one-day deficit (J)."""
    gA, gK, gth = law.gains(data.feat[n][idx])
    s = torch.exp(gK + gth)  # Σ_t = s_t · 2θΓ(m)
    out = {"nll": 0.0, "dof": 0, "maha": 0.0}
    led = {"obs": 0.0, "sup": 0.0, "mean_part": 0.0, "noise_part": 0.0, "res_energy": 0.0}
    Ez = data.Ez[n].to(torch.complex128)
    for kind, z, d, f, m in _parts(data, n, idx):
        mu, Gam, th = _drift(law, n, m, z, gA, gK)
        S = 2 * th * Gam  # [j, P, P]
        Lc = torch.linalg.cholesky(S)
        res = d - mu  # [t, j, P]
        y = torch.linalg.solve_triangular(Lc[None].expand(res.shape[0], -1, -1, -1), res[..., None], upper=False)[..., 0]
        maha = (y.abs() ** 2).sum(-1) / s[:, None]  # [t, j]
        logdet = 2 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1).real).sum(-1)[None, :] + law.P * torch.log(s)[:, None]
        if kind == "c":  # circular complex: −log p = ẑᴴΣ⁻¹ẑ + log det Σ + P log π  (2P real numbers)
            nll = maha + logdet + law.P * math.log(math.pi) - 2 * data.logdetT[n]
            dof, mult = 2 * law.P * maha.numel(), 2.0  # mult: the coefficient and its conjugate partner (m < 0)
        else:
            nll = 0.5 * (maha + logdet + law.P * math.log(2 * math.pi)) - data.logdetT[n]
            dof, mult = law.P * maha.numel(), 1.0
        out["nll"] = out["nll"] + nll.sum()
        out["dof"] += dof
        out["maha"] = out["maha"] + maha.sum()
        if ledger:
            q = lambda a, b: (a.conj() * (b @ Ez.T)).sum(-1).real  # noqa: E731   aᴴ Ez b
            led["obs"] = led["obs"] + mult * (q(f, d) + 0.5 * q(d, d)).sum()
            led["mean_part"] = led["mean_part"] + mult * (q(f, mu) + 0.5 * q(mu, mu)).sum()
            led["noise_part"] = led["noise_part"] + mult * 0.5 * torch.einsum("pq,jqp->j", Ez, S).real.sum() * s.sum()
            led["res_energy"] = led["res_energy"] + mult * 0.5 * q(d, d).sum()
    if ledger:
        led["sup"] = led["mean_part"] + led["noise_part"]
        out.update(led)
    return out


def init_from_regression(data: Data, tr: torch.Tensor, ridge: float = 0.01, eps_rel: float = 1e-2):
    """The free least-squares law d̂ = (B_x + i m B_r) ẑ per degree (the regression on x′ and ∂_λx′ of §22) and its
    residual covariance Q; the structured law starts from the same B_x, B_r, with ε = ``eps_rel`` × the mean
    |eigenvalue| of H(m) and θ from the fluctuation–dissipation match Q ≈ 2θΓ(m)."""
    n_max, P = data.n_max, data.P
    out = {k: torch.zeros(n_max + 1, P, P, dtype=torch.float64) for k in ("Bx", "Br")}
    out["log_theta"] = torch.zeros(n_max + 1, dtype=torch.float64)
    out["log_eps"] = torch.full((n_max + 1,), -6.0, dtype=torch.float64)
    free = {}
    for n in range(1, n_max + 1):
        rows_x, rows_d = [], []
        for kind, z, d, f, m in _parts(data, n, tr):
            w = 2.0 if kind == "c" else 1.0
            im = (1j * m.to(torch.complex128))[None, :, None]
            rows_x.append(torch.cat([z, im * z], -1).reshape(-1, 2 * P) * math.sqrt(w))
            rows_d.append(d.reshape(-1, P) * math.sqrt(w))
        Xr, Dr = torch.cat(rows_x), torch.cat(rows_d)
        Xri, Dri = torch.cat([Xr.real, Xr.imag]), torch.cat([Dr.real, Dr.imag])  # real B: stack Re and Im
        G = Xri.T @ Xri
        G = G + ridge * G.diagonal().mean() * torch.eye(2 * P, dtype=torch.float64)
        B = torch.linalg.solve(G, Xri.T @ Dri).T  # [P, 2P]
        Bx, Br = B[:, :P], B[:, P:]
        num, den = 0.0, 0.0
        for kind, z, d, f, m in _parts(data, n, tr):
            im = (1j * m.to(torch.complex128))[None, :, None]
            r = (d - (z @ Bx.T.to(torch.complex128) + (im * z) @ Br.T.to(torch.complex128))).reshape(-1, P)
            w = 2.0 if kind == "c" else 1.0
            num = num + w * (r.conj().T @ r).real
            den = den + w * r.shape[0]
        Q = num / den
        Q = (Q + Q.T) / 2
        free[n] = (Bx, Br, Q)
        out["Bx"][n], out["Br"][n] = Bx, Br
        ms = torch.cat([data.mc[n], torch.zeros(1, dtype=torch.float64)])
        H = (Bx + Bx.T).to(torch.complex128)[None] / 2 + (1j * ms.to(torch.complex128))[:, None, None] * \
            ((Br - Br.T) / 2).to(torch.complex128)[None]
        lam, V = torch.linalg.eigh(H)
        eps = eps_rel * float(lam.abs().mean())
        out["log_eps"][n] = math.log(max(eps, 1e-30))
        Gam = (V * (torch.relu(-lam) + eps).to(torch.complex128)[:, None, :]) @ V.conj().transpose(-1, -2)
        ths = [float(torch.trace(torch.linalg.solve(Gam[j], Q.to(torch.complex128))).real) / (2 * P)
               for j in range(len(ms))]
        out["log_theta"][n] = math.log(max(float(np.mean(ths)), 1e-30))
    return out, free


def explained_terms(data, n, idx, mus):
    """Energy-metric error and total of the mean prediction per component (x coordinates)."""
    Ti = torch.linalg.inv(data.T[n]).to(torch.complex128)
    w = data.W[n]
    err = torch.zeros(data.P, dtype=torch.float64)
    tot = torch.zeros(data.P, dtype=torch.float64)
    for (kind, z, d, f, m), mu in zip(_parts(data, n, idx), mus):
        mult = 2.0 if kind == "c" else 1.0
        err += mult * (w * ((d - mu) @ Ti.T).abs() ** 2).sum((0, 1))
        tot += mult * (w * (d @ Ti.T).abs() ** 2).sum((0, 1))
    return err, tot


def free_scores(data: Data, free: dict, idx: torch.Tensor) -> dict:
    nll, dof = 0.0, 0
    err, tot = torch.zeros(data.P, dtype=torch.float64), torch.zeros(data.P, dtype=torch.float64)
    for n in range(1, data.n_max + 1):
        Bx, Br, Q = free[n]
        Lc = torch.linalg.cholesky(Q + 1e-12 * Q.diagonal().mean() * torch.eye(data.P, dtype=torch.float64))
        Lcc = Lc.to(torch.complex128)
        ld = 2 * float(torch.log(torch.diagonal(Lc)).sum())
        mus = []
        for kind, z, d, f, m in _parts(data, n, idx):
            im = (1j * m.to(torch.complex128))[None, :, None]
            mu = z @ Bx.T.to(torch.complex128) + (im * z) @ Br.T.to(torch.complex128)
            mus.append(mu)
            y = torch.linalg.solve_triangular(Lcc, (d - mu).reshape(-1, data.P).T, upper=False)
            maha = (y.abs() ** 2).sum(0)
            if kind == "c":
                nll += float((maha + ld + data.P * math.log(math.pi) - 2 * data.logdetT[n]).sum())
                dof += 2 * data.P * maha.numel()
            else:
                nll += float((0.5 * (maha + ld + data.P * math.log(2 * math.pi)) - data.logdetT[n]).sum())
                dof += data.P * maha.numel()
        e, t = explained_terms(data, n, idx, mus)
        err, tot = err + e, tot + t
    return {"nll_per_dof": round(nll / dof, 5),
            "explained": {g: round(float(1 - err[ix].sum() / tot[ix].sum()), 4) for g, ix in data.groups.items()}}


def evaluate(law: GenericLaw, data: Data, idx: torch.Tensor, area: float) -> dict:
    with torch.no_grad():
        nll, dof, maha = 0.0, 0, 0.0
        err, tot = torch.zeros(data.P, dtype=torch.float64), torch.zeros(data.P, dtype=torch.float64)
        bands = {b: {"obs": 0.0, "sup": 0.0, "mean": 0.0, "noise": 0.0} for b in BANDS}
        for n in range(1, data.n_max + 1):
            o = nll_terms(law, data, n, idx, ledger=True)
            nll += float(o["nll"])
            dof += o["dof"]
            maha += float(o["maha"])
            gA, gK, _ = law.gains(data.feat[n][idx])
            mus = [_drift(law, n, m, z, gA, gK)[0] for kind, z, d, f, m in _parts(data, n, idx)]
            e, t = explained_terms(data, n, idx, mus)
            err, tot = err + e, tot + t
            k = len(idx) * area * DAY  # J per sample → W/m²
            for b, (lo, hi) in BANDS.items():
                if lo <= n <= hi:
                    bands[b]["obs"] += float(o["obs"]) / k
                    bands[b]["sup"] += float(o["sup"]) / k
                    bands[b]["mean"] += float(o["mean_part"]) / k
                    bands[b]["noise"] += float(o["noise_part"]) / k
        return {"nll_per_dof": round(nll / dof, 5), "mahalanobis_per_dof": round(maha / dof * 2, 4),
                "explained": {g: round(float(1 - err[ix].sum() / tot[ix].sum()), 4) for g, ix in data.groups.items()},
                "energy_wm2": {b: {k: round(v, 5) for k, v in d.items()} for b, d in bands.items()}}


def train(law: GenericLaw, data: Data, tr_idx: torch.Tensor, epochs: int, lr: float, phys: float, area: float,
          params=None, batch: int = 64, seed: int = 0, tag: str = "") -> list:
    opt = torch.optim.Adam(params if params is not None else [p for p in law.parameters() if p.requires_grad], lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g)]
        tot_nll, tot_dof, tot_phys = 0.0, 0, 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss, dof = 0.0, 0
            bo, bs, br = ({b: 0.0 for b in BANDS} for _ in range(3))
            for n in range(1, data.n_max + 1):
                o = nll_terms(law, data, n, idx, ledger=phys > 0)
                loss = loss + o["nll"]
                dof += o["dof"]
                if phys > 0:
                    for b, (lo, hi) in BANDS.items():
                        if lo <= n <= hi:
                            bo[b], bs[b], br[b] = bo[b] + o["obs"], bs[b] + o["sup"], br[b] + float(o["res_energy"])
            loss = loss / dof
            pl = 0.0
            if phys > 0:  # the physics residual: expected supply = observed deficit, per band, relative to the noise
                for b in BANDS:
                    pl = pl + ((bs[b] - bo[b]) / (br[b] + 1e-30)) ** 2
                loss = loss + phys * pl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_nll += float(loss.detach()) * dof
            tot_dof += dof
            tot_phys += float(pl) if phys > 0 else 0.0
        hist.append(round(tot_nll / tot_dof, 6))
        if ep % max(1, epochs // 8) == 0 or ep == epochs - 1:
            log(f"{tag} epoch {ep}: loss {hist[-1]:.5f} (physics {tot_phys:.4f})")
    return hist


def fit(a):
    torch.set_num_threads(a.threads)
    m = torch.load(os.path.join(a.out, "modes.pt"), weights_only=False)
    data = Data(m, a.metric)
    year = data.year
    tr_idx = torch.where(year < year.max())[0]
    te_idx = torch.where(year == year.max())[0]
    log(f"metric {a.metric}: train {len(tr_idx)}, test {len(te_idx)} samples")
    init, free = init_from_regression(data, tr_idx)
    rep = {"metric": a.metric, "port": a.port, "phys": a.phys, "n_max": data.n_max,
           "samples": {"train": len(tr_idx), "test": len(te_idx)},
           "years": {"train": sorted(set(year[tr_idx].tolist())), "test": sorted(set(year[te_idx].tolist()))}}
    rep["free_law"] = {"train": free_scores(data, free, tr_idx), "test": free_scores(data, free, te_idx)}
    log(f"free law: test {rep['free_law']['test']}")
    area = float(m["area"])
    law = GenericLaw(data.n_max, data.P, init, port=a.port)
    rep["fdt_init"] = {"test": evaluate(law, data, te_idx, area)}
    log(f"FDT law at its start: test {rep['fdt_init']['test']}")
    rep["fdt_linear_history"] = train(law, data, tr_idx, a.epochs, a.lr, a.phys, area, tag="linear")
    rep["fdt_linear"] = {"train": evaluate(law, data, tr_idx, area), "test": evaluate(law, data, te_idx, area)}
    log(f"FDT linear: test {rep['fdt_linear']['test']}")
    lin_state = {k: v.detach().clone() for k, v in law.state_dict().items()}
    law_nn = GenericLaw(data.n_max, data.P, None, net=True, hidden=a.hidden, port=a.port)
    law_nn.load_state_dict(lin_state, strict=False)
    base = [law_nn.Bx, law_nn.Br, law_nn.log_eps, law_nn.log_theta]
    params = [{"params": list(law_nn.net.parameters()), "lr": a.lr}, {"params": base, "lr": a.lr * 0.2}]
    rep["pinn_history"] = train(law_nn, data, tr_idx, a.epochs_nn, a.lr, a.phys, area, params=params, tag="pinn")
    rep["pinn"] = {"train": evaluate(law_nn, data, tr_idx, area), "test": evaluate(law_nn, data, te_idx, area)}
    log(f"PINN: test {rep['pinn']['test']}")
    with torch.no_grad():
        dep = {}
        names = ["cos_season", "sin_season", "degree", *[f"logE_{g}" for g in data.groups], "logE_n1-5", "logE_n6-12"]
        for n in (3, 8, 15, 24):
            f = data.feat[n][te_idx]
            gs = dict(zip(("gA", "gK", "gtheta"), law_nn.gains(f)))
            cols = {}
            for j, nm in enumerate(names):
                ok = bool(f[:, j].std() > 0)
                cols[nm] = {k: (round(float(torch.corrcoef(torch.stack([f[:, j], g]))[0, 1]), 3)
                                if ok and bool(g.std() > 0) else 0.0) for k, g in gs.items()}
            dep[str(n)] = {"range": {k: [round(float(g.min()), 3), round(float(g.max()), 3)] for k, g in gs.items()},
                           "corr": cols}
        rep["network_dependence"] = dep
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    json.dump(rep, open(a.report, "w"), indent=1)
    tables = {"metric": a.metric, "port": a.port, "n_max": data.n_max, "P": data.P,
              "T": {n: data.T[n].float() for n in data.T}, "linear": lin_state, "pinn": law_nn.state_dict(),
              "hidden": a.hidden, "xbar": m["xbar"], "src": m["src"], "fields": m["fields"], "world": m["world"]}
    torch.save(tables, a.tables)
    log(f"wrote {a.report}, {a.tables}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--samples", required=True)
    p.add_argument("--world", required=True, help="JSON of the world the samples were collected with")
    p.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    p.add_argument("--out", required=True)
    p.add_argument("--n-max", type=int, default=30)
    f = sub.add_parser("fit")
    f.add_argument("--out", required=True)
    f.add_argument("--metric", default="clim", choices=["clim", "energy"])
    f.add_argument("--epochs", type=int, default=40)
    f.add_argument("--epochs-nn", type=int, default=40)
    f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--phys", type=float, default=0.1, help="weight of the energy-budget residual")
    f.add_argument("--hidden", type=int, default=32)
    f.add_argument("--no-port", dest="port", action="store_false",
                   help="drop the port P(m) (stimulated creation): a closed GENERIC law (annihilation and its noise only)")
    f.add_argument("--threads", type=int, default=1)
    f.add_argument("--report", required=True)
    f.add_argument("--tables", required=True)
    a = ap.parse_args()
    {"prep": prep, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
