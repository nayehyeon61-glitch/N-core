"""The integral PINN (design.md §59): learn the Π law and the one-day integral operator through the core.

A PINN learns a field by penalising the residual of its differential equation. Here the differential structure of the
manifold is exact (d = Stokes, the dual core's operators), and what is learned is its integral: the parameters θ act
on the Π forcing, the core integrates it over the day (the Duhamel integral along its own flow), and the loss is what
the one-day integral leaves against ERA5, ||x₁ − Φ_Π,θ(x₀)||² (normalised per degree and row by the residual of the
core without Π, so that the loss is Σ (1 − explained)). The gradient comes from differentiating the core's day
(PyTorch autograd through the sub-steps).

The parameters carry the groups of §58:
  h_nm(θ) = h⁰_nm · exp(a + iφ)(n, m, parity of n − m) per row: a complex transfer per true harmonic Y_nm, an MLP of
            (n, m) (SO(2) × Z₂ equivariant: depends on |m| and the parity, h_{n,−m} = conj h_nm for a real field),
            applied to the deterministic forcing at every refresh (pi_field.transfer). h⁰: the closed form of
            dt_so2.py; the MLP starts at zero.
  ΔB_n(θ)  = sd ∘ U_n(θ) V_nᵀ ∘ 1/sx: a rank-r change of the Π law per degree (SO(3) equivariant: depends on n only),
            U an MLP of n (starts at zero), V free.
ℓ = 0 vorticity and mass stay exact (the core's Stokes and the zero-mean pressure tendency).

    python -I scripts/ftc/ipinn.py --world WORLD.json --h0 H.pt --sums SUMS.pt --out DIR [--steps 400 --batch 2]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.forecast import Forecaster  # noqa: E402
from ncore.stochastic.pifield import PiField  # noqa: E402
from ncore.device import save_host  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class IntegralPINN(nn.Module):
    def __init__(self, nm: torch.Tensor, h0: torch.Tensor, P: int, R: int, n_max: int, sd, sx, rank: int = 2,
                 hidden: int = 32, mu_rank: int = 0, row_scale=None, freeze_n: int = 0, finv_rank: int = 0,
                 zrow=None, contract_n: int = 0, contract_beta: float = 8.0):
        super().__init__()
        # the + version names wider nets once for every script that builds or loads them (design.md §63)
        hidden = int(os.environ.get("NCORE_IPINN_HIDDEN", hidden))
        self.freeze_n = freeze_n
        # small-scale contraction (design.md §59.10): |h| ≤ 1 by construction at n ≥ contract_n, a smooth min(log|h|, 0)
        self.contract_n, self.contract_beta = contract_n, contract_beta
        self.register_buffer("nm", nm.long())
        self.register_buffer("loga0", h0.abs().clamp_min(1e-6).log().T.contiguous())  # [P, K]
        self.register_buffer("phi0", torch.angle(h0).T.contiguous())
        n, m = nm[:, 0].double(), nm[:, 1].double()
        feats = torch.stack([n / n_max, m / n_max, m / n.clamp_min(1), ((nm[:, 0] - nm[:, 1]) % 2).double(),
                             torch.sqrt(n * (n + 1)) / n_max], -1)
        self.register_buffer("feats", feats)
        self.h_net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 2 * P)).double()
        nn.init.zeros_(self.h_net[-1].weight)
        nn.init.zeros_(self.h_net[-1].bias)
        self.P, self.R, self.rank, self.n_max = P, R, rank, n_max
        nf = torch.stack([torch.arange(n_max + 1).double() / n_max, torch.sqrt(torch.arange(n_max + 1.0) *
                                                                                torch.arange(1.0, n_max + 2)) / n_max], -1)
        self.register_buffer("nfeats", nf)
        self.u_net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, P * rank)).double()
        nn.init.zeros_(self.u_net[-1].weight)
        nn.init.zeros_(self.u_net[-1].bias)
        g = torch.Generator().manual_seed(0)
        self.V = nn.Parameter(0.1 * torch.randn(n_max + 1, R, rank, generator=g, dtype=torch.float64))
        self.register_buffer("sd", torch.as_tensor(sd).double())
        self.register_buffer("sx", torch.as_tensor(sx).double())
        # μ = sin φ coupling (design.md §59): A_nm = U Vᴴ across rows, in rows scaled by row_scale
        self.mu_rank = mu_rank
        self.register_buffer("row_scale", torch.ones(P, dtype=torch.float64) if row_scale is None
                             else torch.as_tensor(row_scale).double())
        self.finv_rank = finv_rank
        self.register_buffer("zrow", torch.ones(P, dtype=torch.float64) if zrow is None else zrow.double())
        if finv_rank > 0:
            self.fi_u_net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                          nn.Tanh(), nn.Linear(hidden, 2 * P * finv_rank)).double()
            nn.init.zeros_(self.fi_u_net[-1].weight)
            nn.init.zeros_(self.fi_u_net[-1].bias)
            self.fi_v_net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.Tanh(),
                                          nn.Linear(hidden, 2 * P * finv_rank)).double()
        if mu_rank > 0:
            self.mu_u_net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                          nn.Tanh(), nn.Linear(hidden, 2 * P * mu_rank)).double()
            nn.init.zeros_(self.mu_u_net[-1].weight)
            nn.init.zeros_(self.mu_u_net[-1].bias)
            self.mu_v_net = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.Tanh(),
                                          nn.Linear(hidden, 2 * P * mu_rank)).double()

    def finv_coupling(self):
        """(U, V) of the balance term (1/f regularised): U only on the vorticity rows (the balanced wind of a mass
        forcing), V reads every row; physical rows like ``mu_coupling``."""
        K = self.feats.shape[0]
        u = self.fi_u_net(self.feats).view(K, 2, self.P, self.finv_rank)
        v = self.fi_v_net(self.feats).view(K, 2, self.P, self.finv_rank)
        n0 = (self.nm[:, 0] <= max(0, self.freeze_n))[:, None, None]
        U = torch.complex(u[:, 0], u[:, 1]).masked_fill(n0, 0) * (self.row_scale * self.zrow)[None, :, None]
        V = torch.complex(v[:, 0], v[:, 1]) / self.row_scale[None, :, None] / self.P
        return U, V

    def mu_coupling(self):
        """(U, V) [K, P, r] complex in physical rows: A = U Vᴴ maps a forcing's coefficients to the μ-multiplied part."""
        K = self.feats.shape[0]
        u = self.mu_u_net(self.feats).view(K, 2, self.P, self.mu_rank)
        v = self.mu_v_net(self.feats).view(K, 2, self.P, self.mu_rank)
        n0 = (self.nm[:, 0] <= max(0, self.freeze_n))[:, None, None]
        U = torch.complex(u[:, 0], u[:, 1]).masked_fill(n0, 0) * self.row_scale[None, :, None]
        V = torch.complex(v[:, 0], v[:, 1]) / self.row_scale[None, :, None] / self.P
        return U, V

    def transfer(self):
        """(h − 1) as [P, K] real and imaginary parts (what PiField.apply_transfer reads)."""
        out = self.h_net(self.feats).T  # [2P, K]
        if self.freeze_n > 0:  # the planetary irreducible bands are held at the start (the group's fixed part)
            out = out.masked_fill((self.nm[:, 0] <= self.freeze_n)[None, :], 0.0)
        loga, phi = self.loga0 + out[:self.P], self.phi0 + out[self.P:]
        if self.contract_n > 0:  # the learned integral structure may damp but never amplify the small-scale forcing
            b = self.contract_beta
            small = (self.nm[:, 0] >= self.contract_n)[None, :]
            loga = torch.where(small, -torch.nn.functional.softplus(-b * loga) / b, loga)
        mod = loga.exp()
        re, im = mod * torch.cos(phi) - 1, mod * torch.sin(phi)
        n0 = (self.nm[:, 0] == 0)[None, :]
        return re.masked_fill(n0, 0.0), im.masked_fill(n0, 0.0)  # ℓ = 0 untouched

    def delta_B(self):
        """ΔBp [N+1, P, R] in the law's physical units (Bp = sd B / sx); none at n = 0."""
        U = self.u_net(self.nfeats).view(-1, self.P, self.rank)
        dB = torch.einsum("npr,nqr->npq", U, self.V) * self.sd[None, :, None] / self.sx[None, None, :]
        dB = torch.cat([torch.zeros_like(dB[:1]), dB[1:]])
        if self.freeze_n > 0:
            dB = torch.cat([torch.zeros_like(dB[:self.freeze_n + 1]), dB[self.freeze_n + 1:]])
        return dB


def install(pi: PiField, net: IntegralPINN, Bm0: torch.Tensor):
    """Put θ into the Π field (plain attributes in place of its buffers, so that the graph reaches θ)."""
    re, im = net.transfer()
    for name, v in (("tr_h_re", re), ("tr_h_im", im)):
        pi._buffers.pop(name, None)
        object.__setattr__(pi, name, v)
    if net.mu_rank > 0:
        U, V = net.mu_coupling()
        for name, v in (("tr_mu_u", U), ("tr_mu_v", V)):
            pi._buffers.pop(name, None)
            object.__setattr__(pi, name, v)
    if net.finv_rank > 0:
        U, V = net.finv_coupling()
        for name, v in (("tr_finv_u", U), ("tr_finv_v", V)):
            pi._buffers.pop(name, None)
            object.__setattr__(pi, name, v)
    pi._buffers.pop("Bm", None)
    object.__setattr__(pi, "Bm", Bm0 + net.delta_B()[pi.deg.long()].to(Bm0.dtype))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--world", required=True)
    p.add_argument("--h0", required=True, help="closed-form SO(2) transfer (dt_so2.py --out)")
    p.add_argument("--sums", required=True, help="dt_transfer.py sums of the law without θ (loss weights)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--val-every", type=int, default=25)
    p.add_argument("--val-days", type=int, default=8)
    p.add_argument("--train-years", type=int, nargs="+", default=[2015, 2016])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-n", type=int, default=0,
                   help="θ leaves the degrees n ≤ this as they start (transfer, law change and μ coupling)")
    p.add_argument("--config", action="store_true", help="M-ConFIG: conflict-free update across the fields")
    p.add_argument("--config-split", type=int, default=0,
                   help="with --config: also split each field at this degree (planetary n ≤ split vs the rest)")
    p.add_argument("--pushforward", type=float, default=0.0,
                   help="share of steps whose loss is on day 2 from the core's own (detached) day 1")
    p.add_argument("--finv-rank", type=int, default=0,
                   help="rank of the balance term (1/f regularised, writes the vorticity rows only; 0: none)")
    p.add_argument("--init-from", default=None,
                   help="start θ from another run's ipinn.pt (the parts that match; new parts start at zero)")
    p.add_argument("--contract-n", type=int, default=0,
                   help="|h| ≤ 1 by construction from this degree up (0: off): a contractive, denoising small-scale "
                        "transfer (long-rollout stability, arXiv:2605.30184)")
    p.add_argument("--mu-rank", type=int, default=0, help="rank of the μ = sin φ row coupling (0: none)")
    p.add_argument("--truth", default="raw", choices=["raw", "balanced"],
                   help="the next day's truth the integral residual is measured against: the encoded ERA5 (raw), or "
                        "that state projected on the core's own slow manifold by the same initialisation (NNMI) the "
                        "forecast starts from (balanced). The raw truth holds a fixed unbalanced part over steep "
                        "terrain that the dynamics radiate away within hours (design.md §59.8)")
    p.add_argument("--metric", default="variance", choices=["variance", "energy"],
                   help="loss measure: 1/variance per mode, or the law's energy metric (hm²)")
    p.add_argument("--field-balance", action="store_true", help="each field (ζ, T, ln pₛ …) weighs the same in the loss")
    p.add_argument("--h0-mode", default="full", choices=["full", "ones", "phase6", "hybrid"],
                   help="start: closed-form h⁰, h = 1, the phase of h⁰ for n ≥ 6 only (|h| = 1), or hybrid "
                   "(n ≤ 5: 1, n 6–12: phase of h⁰, n ≥ 13: h⁰; what the in-core check of 12-17 21:36 KST kept)")
    p.add_argument("--prior", type=float, default=1e-3, help="weight of the local (strong-form) term: θ stays at the "
                   "a priori generator unless the one-day integrals ask otherwise (PINNtegrate's semi-variational idea)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h0f = torch.load(a.h0, weights_only=False)
    kw = json.load(open(a.world))
    kw = {k: v for k, v in kw.items() if k not in ("energy_exchange", "warm_start")}
    kw["pi_field"] = {**kw["pi_field"], "noise": 0.0, "members": 1, "transfer": a.h0}
    fc = Forecaster(a.data, {"w": "core:" + json.dumps(kw)})
    model = fc.models["w"]
    core = model.core
    pi: PiField = core.pi
    tab = torch.load(kw["pi_field"]["tables"], weights_only=False)
    law = tab["flow"]
    Bm0 = pi.Bm.detach().clone()
    sums = torch.load(a.sums, weights_only=False)["acc"]
    sums = {k: v.to(model.device()) if torch.is_tensor(v) else v for k, v in sums.items()}  # §64
    row_scale = (sums["DD"][1:].sum(0) / sums["count"][1:].sum()).clamp_min(1e-300).sqrt()  # rms residual per row [P]
    h0 = torch.as_tensor(h0f["h"]).to(torch.complex128)
    zrow = torch.zeros(pi.P, dtype=torch.float64)
    if "zeta" in pi.rows:
        zrow[torch.arange(pi.P)[pi.rows["zeta"]]] = 1.0
    if a.h0_mode == "ones":
        h0 = torch.ones_like(h0)
    elif a.h0_mode == "phase6":
        h0 = torch.where((h0f["nm"][:, 0] >= 6)[:, None], torch.polar(torch.ones_like(h0.real), h0.angle()),
                         torch.ones_like(h0))
    elif a.h0_mode == "hybrid":
        n_ = h0f["nm"][:, 0][:, None]
        h0 = torch.where(n_ <= 5, torch.ones_like(h0),
                         torch.where(n_ <= 12, torch.polar(torch.ones_like(h0.real), h0.angle()), h0))
    net = IntegralPINN(h0f["nm"], h0, pi.P, Bm0.shape[-1], int(h0f["nm"][:, 0].max()), law["sd"], law["sx"],
                       rank=a.rank, mu_rank=a.mu_rank, row_scale=row_scale, freeze_n=a.freeze_n,
                       finv_rank=a.finv_rank, zrow=zrow, contract_n=a.contract_n)
    net.to(model.device())  # the world's device (NCORE_DEVICE; design.md §64)
    for prm in core.parameters():
        prm.requires_grad_(False)
    view = getattr(core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    deg = pi.deg.long()
    wdeg = (sums["count"][:, None] / sums["DD"].clamp_min(1e-300))  # 1 / (mean |D|² per mode) [N, P]
    wdeg[0] = 0
    wdeg0 = wdeg.clone()
    if a.metric == "energy":
        # the physical measure: the law's energy metric W = hm² (kinetic + available potential + surface pressure
        # energy per mode, design.md §28), the same measure the GENERIC ledger uses; normalised to the same total
        Wm = (pi.hm.double() ** 2).T  # [M, P]
        Wm[deg == 0] = 0
        wdeg = None
    if a.field_balance and wdeg is not None:  # every field the same total weight, whatever its number of rows
        for f, r in pi.rows.items():
            idx = torch.arange(pi.P)[r]
            wdeg[:, idx] *= pi.P / (len(pi.rows) * len(idx))
    if wdeg is not None:
        W = wdeg[deg].T.contiguous()  # [P, M]
    else:
        W = Wm.T.contiguous()
        W = W * ((wdeg0[deg].T.sum()) / W.sum())
    fwd = pi.fwd.double()

    def truth(x, kind=None):  # the packed next-day truth: encoded ERA5, or its slow-manifold projection (§59.8)
        st = model.encode(x)
        if (kind or a.truth) == "balanced":
            st = model.balance(st)
        return pack(st).double()

    def run(x0, t0, grad: bool):
        with torch.set_grad_enabled(grad):
            install(pi, net, Bm0)
            pi.reset()
            model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            return pack(model._last[1])

    rng = random.Random(a.seed)
    train = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.train_years for i in range(364)]
    val = [dt.date(2017, 1, 5) + dt.timedelta(days=int(i * 360 / a.val_days)) for i in range(a.val_days)]
    # the validation days: the residual of the core without Π (once) and with the law of θ = 0
    xv, tv = fc.initial_state([d.isoformat() for d in val])
    xv1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in val])
    with torch.no_grad():
        Tv = truth(xv1)
        Tv_other = truth(xv1, "raw" if a.truth == "balanced" else "balanced")
        core.pi = None
        model(xv, {"time": tv, "cosz_offsets_h": fc.cosz})
        F0v = pack(model._last[1]).double()
        core.pi = pi
    cD = (Tv - F0v) @ fwd
    cD_other = (Tv_other - F0v) @ fwd
    with torch.no_grad():  # the core's own one-day ln pₛ change over terrain without Π (a mass drain, §59.8)
        X0v = truth(xv, "balanced")
        oro = getattr(core, "orography", None)
        if oro is not None and oro.numel() == X0v.shape[-1]:
            hgt = oro.double() / 9.80665
            ch = (F0v - X0v)[:, pi.rows["lnps"]].mean((0, 1))
            for lo, hi in ((0, 200), (200, 1000), (1000, 2500), (2500, 9000)):
                sel = (hgt >= lo) & (hgt < hi)
                log(f"core alone, ln pₛ one-day change over terrain {lo}–{hi} m: {float(ch[sel].mean()):+.2e} "
                    f"({int(sel.sum())} vertices)")
    with torch.no_grad():  # how much of the raw residual is the fixed unbalanced part, per field and band
        for f, r in pi.rows.items():
            for b, (lo, hi) in BANDS.items():
                sel = (deg >= lo) & (deg <= hi)
                raw, bal = (cD, cD_other) if a.truth == "raw" else (cD_other, cD)
                log(f"truth {f} {b}: |balanced residual|²/|raw residual|² = "
                    f"{float(bal[:, r][..., sel].square().sum() / raw[:, r][..., sel].square().sum()):.3f}")

    other_val = {}

    def validate():
        """Realised explained fraction per field and band against the chosen truth; the other truth's in other_val."""
        with torch.no_grad():
            R = run(xv, tv, False).double() - F0v
        cR = R @ fwd
        out = {}
        for key, cDv in (("main", cD), ("other", cD_other)):
            o = {}
            for f, r in pi.rows.items():
                for b, (lo, hi) in BANDS.items():
                    sel = (deg >= lo) & (deg <= hi)
                    DD = cDv[:, r][..., sel].square().sum()
                    o[f"{f} {b}"] = round(float(1 - (cDv[:, r][..., sel] - cR[:, r][..., sel]).square().sum() / DD), 4)
            if key == "main":
                out = o
            else:
                other_val.clear()
                other_val.update(o)
        return out

    if a.init_from and not os.path.exists(os.path.join(a.out, "ipinn.pt")):
        src = torch.load(a.init_from, weights_only=False)["net"]
        own = net.state_dict()
        took = [k for k, v in src.items() if k in own and own[k].shape == v.shape]
        own.update({k: src[k] for k in took})
        net.load_state_dict(own)
        log(f"θ from {a.init_from}: {len(took)} of {len(own)} tensors")
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    mom: dict = {}  # M-ConFIG momenta per group
    groups = {}
    for f, r in pi.rows.items():
        idx = torch.arange(pi.P)[r]
        if a.config_split > 0:
            groups[f + " planetary"] = (idx, (deg <= a.config_split).double())
            groups[f + " rest"] = (idx, (deg > a.config_split).double())
        else:
            groups[f] = (idx, torch.ones_like(deg, dtype=torch.float64))
    hist = []
    ck = os.path.join(a.out, "ipinn.pt")
    step0 = 0
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        step0, hist = st["step"], st["hist"]
        log(f"resumed at step {step0}")
    if step0 == 0:
        # the same days with h = 1 (no transfer, θ's law change 0): what the closed-form h⁰ adds inside the core
        keep = net.loga0.clone(), net.phi0.clone()
        net.loga0.zero_()
        net.phi0.zero_()
        v1 = validate()
        net.loga0.copy_(keep[0])
        net.phi0.copy_(keep[1])
        hist.append({"step": 0, "val_h1": v1})
        log(f"step 0 val h=1 {json.dumps(v1)}")
        v = validate()
        hist.append({"step": 0, "val": v, "val_other_truth": dict(other_val)})
        log(f"step 0 val {json.dumps(v)}")
        log(f"step 0 val ({'raw' if a.truth == 'balanced' else 'balanced'} truth) {json.dumps(other_val)}")
    t_start = time.time()
    for step in range(step0 + 1, a.steps + 1):
        dd = rng.sample(train, a.batch)
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
        with torch.no_grad():
            T1 = truth(x1)
        opt.zero_grad()
        two = a.pushforward > 0 and rng.random() < a.pushforward
        if two:
            # the semigroup Φ₂ = Φ₁∘Φ₁ with the pushforward trick (Brandstetter et al. 2022): the first day without
            # gradient, so that θ learns to act on the core's own state of the day after, not only on an analysis
            with torch.no_grad():
                run(x0, t0, False)
                last = model._last
            x2, _ = fc.initial_state([(d + dt.timedelta(days=2)).isoformat() for d in dd])
            with torch.no_grad():
                T1 = truth(x2)
            with torch.enable_grad():
                install(pi, net, Bm0)
                model._last = last
                model(last[0], {"time": t0 + 86400.0, "cosz_offsets_h": fc.cosz})
                F = pack(model._last[1]).double()
        else:
            F = run(x0, t0, True).double()
        e = (T1 - F) @ fwd  # [B, P, M]
        loss_int = (W[None] * e.square()).sum() / (W.shape[0] * e.shape[0] * (deg > 0).sum())
        out = net.h_net(net.feats)
        loss_prior = out.square().mean() + net.u_net(net.nfeats).square().mean()
        if net.mu_rank > 0:
            loss_prior = loss_prior + net.mu_u_net(net.feats).square().mean()
        if net.finv_rank > 0:
            loss_prior = loss_prior + net.fi_u_net(net.feats).square().mean()
        loss = loss_int + a.prior * loss_prior
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped ({[d.isoformat() for d in dd]})")
            continue
        if a.config:
            # M-ConFIG (Liu, Chu & Thuerey, ICLR 2025): one field's loss per step (cycling), a momentum per field, and the
            # update along the direction that has the same positive cosine with every field's momentum, so that no
            # field (ζ, T, ln pₛ) pays for another
            # groups: the fields, or the fields × {planetary n ≤ n_split, the rest} (the scale split of the SO(3)
            # irreducible bands, so that the few planetary modes are not paid for the many synoptic ones)
            fields = list(groups)
            k = fields[step % len(fields)]
            idx, msk = groups[k]
            lk = (W[idx][None] * (e[:, idx] * msk).square()).sum() / (W.shape[0] * e.shape[0] * (deg > 0).sum())
            params = [q for q in net.parameters() if q.requires_grad]
            gk = torch.autograd.grad(lk + a.prior * loss_prior / len(fields), params, allow_unused=True)
            gk = torch.cat([(g if g is not None else torch.zeros_like(q)).reshape(-1) for g, q in zip(gk, params)])
            mom[k] = gk if mom.get(k) is None else 0.9 * mom[k] + 0.1 * gk
            G = torch.stack([mom[f] for f in fields if mom.get(f) is not None], 1)  # [d, m]
            Un = G / G.norm(dim=0, keepdim=True).clamp_min(1e-30)
            gv = torch.linalg.lstsq(Un.T, torch.ones(Un.shape[1], 1, dtype=Un.dtype)).solution[:, 0]
            gv = gv / gv.norm().clamp_min(1e-30)
            gc = (G.T @ gv).sum() * gv
            off = 0
            for q in params:
                q.grad = gc[off:off + q.numel()].view_as(q).clone()
                off += q.numel()
        else:
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        opt.step()
        with torch.no_grad():  # the training loss per field (to tell a trade between fields from noise)
            per = {}
            for f, r in pi.rows.items():
                ii = torch.arange(pi.P)[r]
                per[f] = round(float((W[ii][None] * e[:, ii].square()).sum() / (e.shape[0] * len(ii) * (deg > 0).sum())
                                     / (pi.P / (len(pi.rows) * len(ii)) if a.field_balance else 1.0)), 4)
        hist.append({"step": step, "loss": float(loss), "loss_int": float(loss_int), "grad_norm": gn, "day2": two,
                     "per_field": per,
                     "days": [d.isoformat() for d in dd]})
        log(f"step {step} loss {float(loss_int):.4f} (+prior {float(loss - loss_int):.2e}) |g| {gn:.3g} "
            f"({time.time() - t_start:.0f} s)")
        if step % a.val_every == 0 or step == a.steps:
            v = validate()
            hist.append({"step": step, "val": v, "val_other_truth": dict(other_val)})
            log(f"step {step} val {json.dumps(v)}")
            log(f"step {step} val ({'raw' if a.truth == 'balanced' else 'balanced'} truth) {json.dumps(other_val)}")
            save_host({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            with torch.no_grad():
                re, im = net.transfer()
                h = torch.complex(re + 1, im).T.contiguous()
                hout = {"nm": net.nm, "h": h, "from": "ipinn", "step": step}
                if net.mu_rank > 0:
                    U, V = net.mu_coupling()
                    hout.update(mu_u=U.detach(), mu_v=V.detach())
                if net.finv_rank > 0:
                    U, V = net.finv_coupling()
                    hout.update(finv_u=U.detach(), finv_v=V.detach())
                save_host(hout, os.path.join(a.out, "h_ipinn.pt"))
                dB = net.delta_B().detach().cpu() * law["sx"].double()[None, None, :] / law["sd"].double()[None, :, None]
                tab2 = {**tab, "flow": {**law, "B": (law["B"].double() + dB[:law["B"].shape[0]].detach().cpu()).to(law["B"].dtype)}}
                save_host(tab2, os.path.join(a.out, "pi_field_ipinn.pt"))
    log("done")


if __name__ == "__main__":
    main()
