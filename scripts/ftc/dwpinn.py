"""The dW-PINN (design.md §59.11): learn the measure of dW through the core's multi-day propagator.

The integral PINN (ipinn.py) learns the deterministic part of the Π forcing through the one-day integral. The random
part was calibrated in closed form from the one-day Itô isometry (dw_isometry.py: E|∫ B dW|² = ∫ BBᵀ dt over one day),
and a world calibrated so undershoots the day-10 ensemble spread (weakness 11, §59.10): the error keeps growing faster
than the spread once the noise has passed through the propagator. Here the isometry is taken through the propagator,
E|∫₀ᵗ Φ(t, s) B dW_s|² = ∫₀ᵗ Φ BBᵀ Φᵀ ds, by learning B itself on K-day forecasts with a strictly proper score:

  θ = (log gain per degree n and row p of the Π random force, an MLP of n (SO(3) equivariant: the noise of a degree
       has no preferred m), and log c, the Itô exchange's strength c_visc = c_ape),
  loss = Σ_k w_k · fair CRPS of the M members against the balanced truth of day k, per mode coefficient, each mode
         normalised by its one-day residual rms (the "centred" pair term: the members' random forces are centred
         over an initial state, which widens their distance by sqrt(M/(M − 1)), design.md §28.8).

A pointwise loss over trajectories shrinks the predictive variance (Brolly 2026, arXiv:2603.28671); a proper score
over trajectories does not (NeuralGCM-ENS: CRPS over rollouts of up to 5 days). The gradient flows through the noise
(reparameterised: y = C(θ) z), the AR(1) memory of the random force and the reservoir of the Itô exchange.

    python -I scripts/ftc/dwpinn.py --world WORLD.json --sums SUMS.pt --out DIR [--days 2 --members 2 --steps 60]
"""
from __future__ import annotations

import argparse
import gc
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

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class NoiseMeasure(nn.Module):
    """log gain [N+1, P] of the Π random force (an MLP of the degree) and log c of the Itô exchange."""

    def __init__(self, n_max: int, P: int, hidden: int = 16):
        super().__init__()
        n = torch.arange(n_max + 1, dtype=torch.float64)
        self.register_buffer("feats", torch.stack([n / n_max, torch.sqrt(n * (n + 1)) / n_max], -1))
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, P)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_c = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def log_gain(self):
        return self.net(self.feats).clamp(-2.0, 2.0)  # [N+1, P], gain within e^±2


class PathMeasure(nn.Module):
    """The measure of the path structure's ξ (design.md §60): per degree (an MLP of the degree alone: isotropic, SO(3)
    equivariant) the log spectrum (within e^±3 of the world's κ and slope) and the logits of the K memory components
    (§60.2, the mix of the time scales path_taus_h); and the nonlinear amplitude g of the memory variables
    (``PathAmplitude``)."""

    def __init__(self, n_max: int, K: int = 1, hidden: int = 16, amp: bool = False, n_feat: int = 8):
        super().__init__()
        from ncore.stochastic.exchange import PathAmplitude
        n = torch.arange(n_max + 1, dtype=torch.float64)
        self.K = K
        self.register_buffer("feats", torch.stack([n / n_max, torch.sqrt(n * (n + 1)) / n_max], -1))
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1 + K)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.amp = PathAmplitude(n_feat=n_feat) if amp else None

    def log_spec(self):
        return 3.0 * torch.tanh(self.net(self.feats)[:, 0] / 3.0)

    def mem_logits(self):
        return None if self.K == 1 else 3.0 * torch.tanh(self.net(self.feats)[:, 1:] / 3.0)


def detached(v):
    """A copy of a carried state with every tensor cut from the graph (dicts, lists, tuples, dataclasses)."""
    import dataclasses
    if torch.is_tensor(v):
        return v.detach()
    if isinstance(v, dict):
        return {k: detached(w) for k, w in v.items()}
    if isinstance(v, tuple) and hasattr(v, "_fields"):
        return type(v)(*[detached(w) for w in v])
    if isinstance(v, (list, tuple)):
        return type(v)(detached(w) for w in v)
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return type(v)(**{f.name: detached(getattr(v, f.name)) for f in dataclasses.fields(v)})
    return v


def detach_module_state(o):
    """Cut the graph of every tensor a module carries between calls (its states, not its parameters)."""
    for k, v in list(vars(o).items()):
        if k in ("_parameters", "_modules"):
            continue
        if k == "_buffers":
            for kk, b in v.items():
                if torch.is_tensor(b) and b.requires_grad:
                    v[kk] = b.detach()
            continue
        if isinstance(v, (torch.Tensor, dict, list, tuple)):
            o.__dict__[k] = detached(v)


def fair_crps(f: torch.Tensor, y: torch.Tensor, centred: bool = True) -> torch.Tensor:
    """f [n, M, ...] members, y [n, ...] truth → CRPS per element [n, ...] (fair; ``centred``: pair term × √((M−1)/M))."""
    M = f.shape[1]
    skill = (f - y[:, None]).abs().mean(1)
    pair = (f[:, :, None] - f[:, None, :]).abs().sum((1, 2)) / (2 * M * (M - 1))
    if centred:
        pair = pair * math.sqrt((M - 1) / M)
    return skill - pair


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--world", required=True, help="a full stochastic world (pi_field with noise, energy_exchange)")
    p.add_argument("--sums", required=True, help="dt_transfer.py sums (the one-day residual rms per degree and row)")
    p.add_argument("--out", required=True)
    p.add_argument("--days", type=int, default=2)
    p.add_argument("--members", type=int, default=2)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-2)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--skip-val0", action="store_true", help="skip the step-0 validation (known from a run with the same start)")
    p.add_argument("--val-days", type=int, default=4)
    p.add_argument("--train-years", type=int, nargs="+", default=[2015, 2016])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--truth", default="balanced", choices=["raw", "balanced"])
    p.add_argument("--cold", action="store_true", help="start the random force cold (the 10-day screens start warm)")
    p.add_argument("--freeze-gain", action="store_true", help="keep the Π random force's gain (learn c and the path)")
    p.add_argument("--no-ito", action="store_true", help="keep the Itô strength fixed (learn the Π gain only)")
    p.add_argument("--dw-init", default=None, help="a dwpinn.py checkpoint to start the noise measure from")
    p.add_argument("--dt-ckpt", default=None, help="an ipinn.py checkpoint: its θ (the deterministic integral structure) "
                   "learns too, dt and dW in one CRPS (the world's pi_field.tables must be the law ipinn started from)")
    p.add_argument("--h0", default=None, help="the closed-form transfer ipinn started from (shapes only; θ overrides)")
    p.add_argument("--dt-lr", type=float, default=3e-4)
    p.add_argument("--contract-n", type=int, default=13)
    p.add_argument("--prior", type=float, default=1e-2, help="weight of ‖log gain‖² + (log c)² (stay near the start)")
    p.add_argument("--path", action="store_true", help="learn the spectrum of the path structure's ξ (the world's "
                   "energy_exchange needs path_kappa > 0, design.md §60)")
    p.add_argument("--path-amp", action="store_true", help="learn the nonlinear amplitude g of the memory variables")
    p.add_argument("--path-feats", type=int, default=8, help="features of g: 8 (memory, Ro, Courant, geometry) or 9 "
                   "(+ log Eady growth rate, design.md §60.6); a --dw-init g with fewer inputs is extended by zero weights")
    p.add_argument("--metric", default="rms", choices=["rms", "energy", "mix", "z500"], help="CRPS weights of the "
                   "modes: 1/rms per degree and row (every mode alike), the energy metric (√hm²: large scales), half "
                   "each, or z500: the CRPS of the linearised 500 hPa geopotential per mode (hydrostatic integral of T "
                   "and ln pₛ, design.md §60.9)")
    p.add_argument("--parcel", action="store_true", help="learn the non-advective flux through the air parcels' "
                   "surfaces (design.md §61: K_s for θ, q across A's edges, ν for B's loops; ParcelFlux of the path "
                   "features, needs --path)")
    p.add_argument("--parcel-lr", type=float, default=0.1, help="learning rate of the parcel flux net (its output is a "
                   "log-odds of K: 0.1 per step = ~10 %% of K per step near the start)")
    p.add_argument("--parcel-kmax", type=float, default=2.0e5, help="the parcel diffusivities' upper bound (m²/s)")
    p.add_argument("--parcel-only", action="store_true", help="learn only the parcel flux: the noise measure (Itô c, Π "
                   "gain) and the path measure stay as --dw-init has them (design.md §61.5)")
    p.add_argument("--parcel-delta-lr", type=float, default=None, help="learning rate of the energy-interval widths "
                   "log_delta (default --parcel-lr); one parameter per layer, so its step is the lr itself")
    p.add_argument("--parcel-replace", action="store_true", help="the parcel flux takes over a learned share of the "
                   "core's fixed ∇⁴ on T and q (design.md §61.6): s = sigmoid(hyper_logit) of it stays")
    p.add_argument("--parcel-biharmonic", action="store_true", help="the parcel flux in the scale-selective form "
                   "−∇(K Δx), K in m⁴/s (design.md §61.7; with --parcel-replace it starts as the removed ∇⁴)")
    p.add_argument("--parcel-moist", action="store_true", help="with --parcel-energy: intervals of the moist energy "
                   "θ_e = θ exp(L q / (c_p T)) in place of θ (design.md §61.4)")
    p.add_argument("--parcel-energy", action="store_true", help="partition the parcels by energy intervals (design.md "
                   "§61.3, Lorenz's available potential energy): q mixes inside one θ interval with K_∥, θ moves only "
                   "across the intervals with K_⊥; the interval width per layer is learned (log_delta)")
    p.add_argument("--accum", type=int, default=1, help="initial states per optimiser step, run one after another and "
                   "their gradients summed (memory of one; the CRPS signal of the measure near its optimum is < 1 %% "
                   "of the loss, one date × 2 members per step is mostly gradient noise: design.md §60.9)")
    p.add_argument("--amp-weight", type=float, default=0.0,
                   help="weight of the spectral amplitude term (z500 metric; design.md §61.8, weakness 22): the mean over "
                   "degrees of ((A_f − A_y)/A_y)², A = √(Σ_m z′²) per degree, per member: a CRPS/MSE loss pays twice for a "
                   "displaced feature and so rewards smoothing (the double penalty, Subich et al. ICML 2025, arXiv:2501.19374); "
                   "this term keeps the amplitude spectrum so the learned mixing cannot buy late-lead skill by blurring")
    p.add_argument("--lead-weight", default="flat", choices=["flat", "linear"], help="weights of the days in the loss: "
                   "flat, or linear in the lead (day k of K: 2k/(K+1), mean 1; the core is judged at day 10, §60.9)")
    p.add_argument("--window", type=int, default=0, help="truncated backpropagation: days per graph window "
                   "(0 = all --days in one graph); the carried states are cut at the window's end")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    M = a.members
    kw = json.load(open(a.world))
    kw = {k: v for k, v in kw.items() if k != "warm_start"}
    kw["pi_field"] = {**kw["pi_field"], "members": M}
    if "energy_exchange" in kw:
        kw["energy_exchange"] = {**kw["energy_exchange"], "members": M}
    fc = Forecaster(a.data, {"w": "core:" + json.dumps(kw)})
    model = fc.models["w"]
    core = model.core
    pi: PiField = core.pi
    ex = model.exchange
    for prm in core.parameters():
        prm.requires_grad_(False)
    c0v = float(ex.c_visc) if ex is not None else 0.0
    c0a = float(ex.c_ape) if ex is not None else 0.0
    Cm0 = pi.Cm.detach().clone()
    deg = pi.deg.long()
    net = NoiseMeasure(int(deg.max()), pi.P)
    if a.dw_init:
        net.load_state_dict(torch.load(a.dw_init, weights_only=False)["net"])
        log(f"noise measure from {a.dw_init}: c × {float(net.log_c.exp()):.3f}, gain mean "
            f"{float(net.log_gain().exp()[1:].mean()):.3f}")
    if a.no_ito or ex is None:
        net.log_c.requires_grad_(False)
    if a.freeze_gain:  # dx's additive Π noise stays as the world has it: dW enters through the path structure (§60.8)
        for prm in net.net.parameters():
            prm.requires_grad_(False)
    pnet = None
    if a.path:
        if ex is None or getattr(ex, "path_kappa", 0.0) <= 0:
            raise SystemExit("--path needs energy_exchange.path_kappa > 0 in the world")
        pnet = PathMeasure(int(ex.path_deg.max()), K=len(ex.path_taus), amp=a.path_amp, n_feat=a.path_feats)
        ls0 = None if ex.path_log_spec is None else ex.path_log_spec.detach().double().clone()
        if a.dw_init:
            st0 = torch.load(a.dw_init, weights_only=False)
            if "pnet" in st0:
                sd = dict(st0["pnet"])
                w0 = sd.get("amp.net.0.weight")
                if w0 is not None and pnet.amp is not None and w0.shape[1] < a.path_feats:  # new inputs start at 0
                    sd["amp.net.0.weight"] = torch.cat([w0, w0.new_zeros(w0.shape[0], a.path_feats - w0.shape[1])], 1)
                pnet.load_state_dict(sd)
        log(f"path structure: κ {ex.path_kappa:.0f} m²/s, degrees {int(ex.path_deg.min())}–{int(ex.path_deg.max())}, "
            f"state {ex.path_state}, memory τ {[round(t / 3600, 1) for t in ex.path_taus]} h, "
            f"nonlinear amplitude {a.path_amp}")
    parcel = None
    if a.parcel:
        from ncore.stochastic.exchange import ParcelFlux
        if pnet is None:
            raise SystemExit("--parcel needs --path (it reads the path's features)")
        parcel = ParcelFlux(n_feat=a.path_feats, k_max=a.parcel_kmax, energy=a.parcel_energy,
                            moist=a.parcel_energy and a.parcel_moist, replace=a.parcel_replace,
                            biharmonic=a.parcel_biharmonic)
        if a.dw_init:
            st0 = torch.load(a.dw_init, weights_only=False)
            if "parcel" in st0 and ("log_delta" in st0["parcel"]) == a.parcel_energy:
                parcel.load_state_dict(st0["parcel"], strict=False)  # a dry net may seed a moist one
                if ("moist" in st0["parcel"]) != hasattr(parcel, "moist"):
                    parcel.dtheta_ref.zero_()  # the interval variable changed: the widths are measured again
        log(f"parcel flux: {'K_∥, K_⊥' if a.parcel_energy else 'K_s'}, ν = {a.parcel_kmax:.0f} · sigmoid(out − 4) m²/s "
            f"(start {a.parcel_kmax / (1 + math.exp(4)):.0f} m²/s)" + (" with energy intervals δ = median |Δθ| × "
            "exp(log_delta) per layer" if a.parcel_energy else ""))
    dnet, Bm0, law, tab = None, None, None, None
    if a.dt_ckpt:  # dt and dW in one network and one loss (design.md §59.11)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ipinn import IntegralPINN, install as dt_install  # noqa: E402
        st = torch.load(a.dt_ckpt, weights_only=False)["net"]
        h0f = torch.load(a.h0, weights_only=False)
        tab = torch.load(kw["pi_field"]["tables"], weights_only=False)
        law = tab["flow"]
        Bm0 = pi.Bm.detach().clone()
        sums0 = torch.load(a.sums, weights_only=False)["acc"]
        row_scale = (sums0["DD"][1:].sum(0) / sums0["count"][1:].sum()).clamp_min(1e-300).sqrt()
        zrow = torch.zeros(pi.P, dtype=torch.float64)
        if "zeta" in pi.rows:
            zrow[torch.arange(pi.P)[pi.rows["zeta"]]] = 1.0
        P = pi.P
        rank = st["V"].shape[-1]
        mu_rank = st["mu_u_net.4.weight"].shape[0] // (2 * P) if "mu_u_net.4.weight" in st else 0
        finv_rank = st["fi_u_net.4.weight"].shape[0] // (2 * P) if "fi_u_net.4.weight" in st else 0
        dnet = IntegralPINN(h0f["nm"], torch.as_tensor(h0f["h"]).to(torch.complex128), P, Bm0.shape[-1],
                            int(h0f["nm"][:, 0].max()), law["sd"], law["sx"], rank=rank, mu_rank=mu_rank,
                            row_scale=row_scale, finv_rank=finv_rank, zrow=zrow, contract_n=a.contract_n)
        dnet.load_state_dict(st)
        log(f"dt θ from {a.dt_ckpt} (rank {rank}, μ rank {mu_rank}, balance rank {finv_rank}, "
            f"contraction from n = {a.contract_n})")

    def install():
        if dnet is not None:
            dt_install(pi, dnet, Bm0)
        g = net.log_gain().exp()  # [N+1, P]
        pi.Cm = (g[deg][:, :, None] * Cm0).to(Cm0.dtype)
        if ex is not None:
            c = net.log_c.exp()
            ex.c_visc, ex.c_ape = c0v * c, c0a * c
        if pnet is not None:
            ex.path_log_spec = pnet.log_spec() if ls0 is None else pnet.log_spec() + ls0[: int(ex.path_deg.max()) + 1]
            ex.path_mem_logits = pnet.mem_logits()
            if pnet.amp is not None:
                ex.set_path_amp(pnet.amp)
        if parcel is not None:
            ex.set_parcel_net(parcel)

    sums = torch.load(a.sums, weights_only=False)["acc"]
    rms = (sums["DD"] / sums["count"][:, None].clamp_min(1)).clamp_min(1e-300).sqrt()  # [N, P]
    wm = (1.0 / rms)[deg].T.contiguous()  # [P, Mmodes]
    wm[:, deg == 0] = 0.0
    for f, r in pi.rows.items():  # every field the same total weight
        idx = torch.arange(pi.P)[r]
        wm[idx] *= pi.P / (len(pi.rows) * len(idx))
    wm = wm / wm.sum()
    zf = None
    if a.metric == "z500":
        # the geopotential measure (design.md §60.9, weakness 17): the energy measure puts 70 % of the loss on n ≥ 13 of
        # ζ and T, where the core's deterministic error is large and CRPS widens the noise to cover it (a proper score
        # rewards spread for an error the mean cannot represent); in the core that noise grows upscale and z500 gets
        # over-dispersed (spread/error 1.1–1.3) with a worse mean. The forecast is judged on z500, so the noise is
        # trained on it: z′ = Σ_r a_r x′_r per mode, z500 − Φₛ = R ∫_{ln σ₅₀₀}^0 T d ln σ with ln σ₅₀₀ = ln 500 hPa − ln pₛ
        # (a_T = R × the layer's ln-σ width above 500 hPa at pₛ = 1000 hPa, a_lnpₛ = R T₅₀₀, T₅₀₀ = 252 K)
        Rd = 287.04
        sig = (core.layer_pressure(torch.full((1, 1), 1e5)) / 1e5).mean(-1).flatten().double()  # [L], top first
        L = sig.numel()
        edge = torch.cat([sig.new_zeros(1), 0.5 * (sig[1:] + sig[:-1]), sig.new_ones(1)]).clamp_min(1e-6).log()
        lo = torch.full_like(sig, math.log(0.5))
        width = (edge[1:].clamp(max=0.0) - torch.maximum(edge[:-1], lo)).clamp_min(0.0)
        zf = torch.zeros(pi.P, dtype=torch.float64)
        tr = torch.arange(pi.P)[pi.rows["temp"]]
        assert tr.numel() == L, (tr.numel(), L)
        zf[tr] = Rd * width
        zf[pi.rows["lnps"]] = Rd * 252.0
        rz = (sums["DD"] * zf[None] ** 2 / sums["count"][:, None].clamp_min(1)).sum(-1).clamp_min(1e-300).sqrt()
        # a mode's weight ∝ its z′ residual rms: CRPS is linear in the amplitude, and the grid-point z500 CRPS is ~ the
        # L2 sum over modes, whose gradient weighs each mode by its own rms (a plain sum of mode CRPS is L1 and hands
        # the loss to the 2n+1 small-amplitude modes of the small scales)
        Rz = rz[deg]
        wz = Rz.clone()
        wz[deg == 0] = 0.0
        R = rms[deg].T.contiguous()
        R[:, deg == 0] = 0.0
        wz = wz * (wm * R).sum() / (wz * Rz).sum()  # the same expected loss as the other measures (the prior's weight)
        cz = wz * Rz / (wz * Rz).sum()
        log(f"loss measure z500: rows a_T (J/kg/K) {[round(float(v), 1) for v in zf[tr]]}, a_lnps {float(zf[-1]):.0f}; "
            f"expected share of n 1–5 / 6–12 / 13–20 / 21–30 "
            f"{[round(float(cz[(deg >= lo_) & (deg <= hi_)].sum()), 3) for lo_, hi_ in BANDS.values()]}")
    if a.metric not in ("rms", "z500"):
        # the energy measure (design.md §60.7): CRPS is linear in the amplitude, so the weight of a mode is the square
        # root of the law's energy metric hm² (kinetic + available potential + surface pressure energy): the large
        # scales carry the energy, as in a point-wise (spatial) CRPS; the per-mode 1/rms weights give every mode the
        # same say, and the 2n+1 modes per degree hand the loss to the small scales. "mix" = half each (the spatial +
        # spectral CRPS of FourCastNet 3, arXiv:2507.12144)
        # weights of different fields have different units: put both measures on the same expected loss Σ w·rms
        # (a CRPS is ~ its residual rms), so that "half each" is half of the loss and the prior keeps its weight
        R = rms[deg].T.contiguous()  # [P, Mmodes]
        R[:, deg == 0] = 0.0
        we = pi.hm.double().clone()  # [P, Mmodes]
        we[:, deg == 0] = 0.0
        we = we * (wm * R).sum() / (we * R).sum()
        wm = we if a.metric == "energy" else 0.5 * (wm + we)
        cw = wm * R / (wm * R).sum()
        log(f"loss measure {a.metric}: expected share of n 1–5 / 6–12 / 13–20 / 21–30 "
            f"{[round(float(cw[:, (deg >= lo) & (deg <= hi)].sum()), 3) for lo, hi in BANDS.values()]}, of the fields "
            f"{ {f: round(float(cw[r].sum()), 3) for f, r in pi.rows.items()} }")
    view = getattr(core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    fwd = pi.fwd.double()

    def truth(x):
        st = model.encode(x)
        if a.truth == "balanced":
            st = model.balance(st)
        return pack(st).double() @ fwd  # [n, P, Mmodes]

    ndeg = int(deg.max()) + 1

    def amp_spectrum(z):
        """z [..., Mmodes] → amplitude per degree √(Σ over the degree's modes z²) [..., ndeg]"""
        e = z.new_zeros(*z.shape[:-1], ndeg).index_add_(-1, deg.to(z.device), z * z)
        return e.clamp_min(1e-30).sqrt()

    def amp_term(fz, yz):
        """the spectral amplitude error (AMSE-like, relative per degree, degree 0 left out): fz [n, M, K], yz [n, K]"""
        Af = amp_spectrum(fz)[..., 1:]
        Ay = amp_spectrum(yz)[..., 1:].clamp_min(1e-12)
        return (((Af - Ay[:, None]) / Ay[:, None]) ** 2).mean()

    def day_loss(f, y):
        """the weighted fair CRPS of one day: members f [n, M, P, Mmodes] against y [n, P, Mmodes]"""
        if zf is not None:
            fz = torch.einsum("nmpk,p->nmk", f, zf.to(f.dtype))
            yz = torch.einsum("npk,p->nk", y, zf.to(y.dtype))
            loss = (wz[None] * fair_crps(fz, yz)).sum(-1).mean()
            if a.amp_weight > 0:
                loss = loss + a.amp_weight * amp_term(fz, yz) * loss.detach()  # λ = its share of the CRPS per unit error
            return loss
        return (wm[None] * fair_crps(f, y)).sum((-2, -1)).mean()

    def forecast(x0, t0, seed: int, grad: bool, T=None, extra=None):
        """K days of M members per initial state → list of mode coefficients [n, M, P, Mmodes] per day. With the
        truths ``T`` (training) the CRPS of each day is taken as it comes and back-propagated at the end of every
        window of ``--window`` days (plus ``extra``, the prior, once); the carried states (the mesh state, the random
        force's memory, the reservoir) are then cut from the graph and θ is installed again: truncated
        backpropagation through time, so K days cost the memory of one window. Returns the per-day CRPS (floats)."""
        n = t0.shape[0]
        xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}
        tm = t0.repeat_interleave(M, 0)
        pi.generator = torch.Generator().manual_seed(seed + 7)
        if ex is not None:
            ex.generator = torch.Generator().manual_seed(seed)
            ex.reset()
        out = []
        if not a.cold:  # the random force starts from yesterday's unexplained residual, as in the 10-day screens
            with torch.no_grad():
                fc.pi_warm_start(x0, t0, members=M, random_force=True)
        win = a.window if (a.window > 0 and T is not None) else a.days
        per_day = []
        with torch.set_grad_enabled(grad):
            install()
            pi.reset()
            model._last = None
            x = xm
            acc = None
            for k in range(a.days):
                x = model(x, {"time": tm + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                c = pack(model._last[1]).double() @ fwd
                f = c.view(n, M, *c.shape[1:])
                if T is None:
                    out.append(f)
                    continue
                crps = day_loss(f, T[k])
                per_day.append(float(crps))
                lw = 2.0 * (k + 1) / (a.days + 1) if a.lead_weight == "linear" else 1.0
                acc = crps * lw / (a.days * a.accum) if acc is None else acc + crps * lw / (a.days * a.accum)
                if (k + 1) % win == 0 or k + 1 == a.days:
                    if extra is not None:
                        acc = acc + extra()
                        extra = None
                    if torch.isfinite(acc):
                        acc.backward()
                    else:
                        log(f"day {k + 1}: window loss not finite, skipped")
                    acc = None
                    if k + 1 < a.days:  # cut the carried states, θ installed again for the next window
                        x = detached(x)
                        model._last = detached(model._last)
                        detach_module_state(pi)
                        if ex is not None:
                            detach_module_state(ex)
                        install()
        return out if T is None else per_day

    def score(out, truths):
        per_day = []
        for k, (f, y) in enumerate(zip(out, truths)):
            per_day.append(day_loss(f, y))
        return per_day

    def band_scores(out, truths):
        """spread/error as a ratio of standard deviations per field and band and day; the members are centred over
        their initial state, so a calibrated ensemble has E (mean error)² = (M − 1)/M · unbiased variance."""
        res = {}
        for k, (f, y) in enumerate(zip(out, truths)):
            err = (f.mean(1) - y).square()  # [n, P, Mm]
            var = f.var(1, unbiased=True)
            for fld, r in pi.rows.items():
                for b, (lo, hi) in BANDS.items():
                    sel = (deg >= lo) & (deg <= hi)
                    e = float(err[:, r][..., sel].sum())
                    s = float(var[:, r][..., sel].sum()) * (M - 1) / M
                    res[f"d{k + 1} {fld} {b}"] = round(math.sqrt(s / max(e, 1e-300)), 3)
        return res

    rng = random.Random(a.seed)
    train = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.train_years for i in range(360)]
    val = [dt.date(2017, 1, 5) + dt.timedelta(days=int(i * 360 / a.val_days)) for i in range(a.val_days)]
    xv, tv = fc.initial_state([d.isoformat() for d in val])
    with torch.no_grad():
        Tv = [truth(fc.initial_state([(d + dt.timedelta(days=k + 1)).isoformat() for d in val])[0])
              for k in range(a.days)]
    groups = [] if a.parcel_only else [{"params": [q for q in net.parameters() if q.requires_grad], "lr": a.lr}]
    if pnet is not None and not a.parcel_only:
        groups.append({"params": list(pnet.parameters()), "lr": a.lr})
    if parcel is not None:
        # the net's step: Adam moves every parameter by ~lr, an output sums 17 of them (16 hidden weights + bias), so the
        # output's log-odds moves up to ~17 lr per step (§61.5); log_delta is one parameter per layer
        groups.append({"params": list(parcel.net.parameters()), "lr": a.parcel_lr})
        if getattr(parcel, "energy", False):
            groups.append({"params": [parcel.log_delta], "lr": a.parcel_delta_lr or a.parcel_lr})
        if hasattr(parcel, "hyper_logit"):
            groups.append({"params": [parcel.hyper_logit], "lr": a.parcel_delta_lr or a.parcel_lr})
    if dnet is not None:
        groups.append({"params": list(dnet.parameters()), "lr": a.dt_lr})
    opt = torch.optim.Adam(groups)
    hist = []
    ck = os.path.join(a.out, "dwpinn.pt")
    step0 = 0
    if os.path.exists(ck):
        s = torch.load(ck, weights_only=False)
        net.load_state_dict(s["net"])
        if dnet is not None and "dnet" in s:
            dnet.load_state_dict(s["dnet"])
        if pnet is not None and "pnet" in s:
            pnet.load_state_dict(s["pnet"])
        if parcel is not None and "parcel" in s:
            parcel.load_state_dict(s["parcel"])
        opt.load_state_dict(s["opt"])
        step0, hist = s["step"] + 1, s["hist"]
        log(f"resumed at step {step0}")

    def validate(step):
        with torch.no_grad():
            out = forecast(xv, tv, 999, False)
            sc = [float(v) for v in score(out, Tv)]
            bs = band_scores(out, Tv)
        g = net.log_gain().exp()
        log(f"step {step} val CRPS per day {[round(v, 5) for v in sc]} c {float(net.log_c.exp()):.3f} "
            f"gain mean {float(g[1:].mean()):.3f} [{float(g[1:].min()):.3f}, {float(g[1:].max()):.3f}]")
        log(f"step {step} val spread/error {json.dumps(bs)}")
        if pnet is not None:
            ml = pnet.mem_logits()
            if ml is not None:
                w = torch.softmax(ml.detach(), -1)
                log(f"step {step} memory weights (τ {[round(t / 3600, 1) for t in ex.path_taus]} h) at n = 1, 10, 20, 30: "
                    f"{[[round(float(v), 2) for v in w[min(i, w.shape[0] - 1)]] for i in (1, 10, 20, 30)]}")
            ls = pnet.log_spec().detach().exp()
            log(f"step {step} path spectrum × (n = 1, 5, 10, 15, 20, 25, 30): "
                f"{[round(float(ls[min(i, ls.shape[0] - 1)]), 3) for i in (1, 5, 10, 15, 20, 25, 30)]}; "
                f"disp km {[round(float(v), 1) for v in (ex.book.get('path_disp_km', torch.zeros(1)) / (a.days * model.n_substeps))[:2]]}")
        if parcel is not None:
            nsub = a.days * model.n_substeps
            log(f"step {step} parcel flux (area means over the run, m²/s): K_s "
                f"{[round(float(v), 0) for v in (ex.book.get('parcel_ks', torch.zeros(1)) / nsub)[:2]]}, ν "
                f"{[round(float(v), 0) for v in (ex.book.get('parcel_nu', torch.zeros(1)) / nsub)[:2]]}; friction to the "
                f"reservoir {[round(float(v) / nsub, 0) for v in ex.book.get('parcel_k', torch.zeros(1))[:2]]} J per sub-step")
            if getattr(parcel, "energy", False):
                log(f"step {step} energy intervals: K_⊥ {[round(float(v), 0) for v in (ex.book.get('parcel_kperp', torch.zeros(1)) / nsub)[:2]]} "
                    f"m²/s, edges inside one interval {[round(float(v), 3) for v in (ex.book.get('parcel_inside', torch.zeros(1)) / nsub)[:2]]}, "
                    f"δ/median {[round(float(v), 2) for v in torch.exp(parcel.log_delta.detach())]}")
            if hasattr(parcel, "hyper_logit"):
                log(f"step {step} share of the core's ∇⁴ on T, q kept: {float(torch.sigmoid(parcel.hyper_logit.detach())):.3f}")
        return sc, bs

    def save(step):
        g = net.log_gain().detach().exp()
        base = torch.load(kw["pi_field"]["noise_gain"], weights_only=False) if kw["pi_field"].get("noise_gain") else None
        g0 = torch.ones_like(g)
        if base is not None:
            b = torch.as_tensor(base["gain"] if isinstance(base, dict) else base).double()
            b = b[:, None].expand(-1, g.shape[1]) if b.dim() == 1 else b
            k = min(b.shape[0], g0.shape[0])
            g0[:k] = b[:k]
        torch.save({"gain": g0 * g, "from": f"dwpinn {a.out} step {step}", "c_factor": float(net.log_c.exp())},
                   os.path.join(a.out, "noise_gain_dwpinn.pt"))
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist,
                    **({"dnet": dnet.state_dict()} if dnet is not None else {}),
                    **({"pnet": pnet.state_dict()} if pnet is not None else {}),
                    **({"parcel": parcel.state_dict()} if parcel is not None else {})}, ck)
        if parcel is not None:
            torch.save({"state": parcel.state_dict(), "k_max": parcel.k_max, "from": f"dwpinn {a.out} step {step}"},
                       os.path.join(a.out, "parcel_dwpinn.pt"))
        if pnet is not None:
            base_ls = None
            if kw["energy_exchange"].get("path_spectrum"):
                base_ls = torch.load(kw["energy_exchange"]["path_spectrum"], weights_only=False)["log_spec"].double()
            ls = pnet.log_spec().detach()
            if base_ls is not None:
                ls = ls + base_ls[: ls.shape[0]]
            ml = pnet.mem_logits()
            torch.save({"log_spec": ls, "kappa": ex.path_kappa, "from": f"dwpinn {a.out} step {step}",
                        "mem_logits": None if ml is None else ml.detach(),
                        "taus_h": [t / 3600 for t in ex.path_taus],
                        "amp_net": None if pnet.amp is None else pnet.amp.state_dict()},
                       os.path.join(a.out, "path_spectrum_dwpinn.pt"))
        if dnet is not None:  # the deterministic tables, as ipinn.py writes them
            with torch.no_grad():
                re, im = dnet.transfer()
                hout = {"nm": dnet.nm, "h": torch.complex(re + 1, im).T.contiguous(), "from": "dwpinn", "step": step}
                if dnet.mu_rank > 0:
                    U, V = dnet.mu_coupling()
                    hout.update(mu_u=U.detach(), mu_v=V.detach())
                if dnet.finv_rank > 0:
                    U, V = dnet.finv_coupling()
                    hout.update(finv_u=U.detach(), finv_v=V.detach())
                torch.save(hout, os.path.join(a.out, "h_dwpinn.pt"))
                dB = dnet.delta_B() * law["sx"].double()[None, None, :] / law["sd"].double()[None, :, None]
                tab2 = {**tab, "flow": {**law, "B": (law["B"].double() + dB[:law["B"].shape[0]]).to(law["B"].dtype)}}
                torch.save(tab2, os.path.join(a.out, "pi_field_dwpinn.pt"))

    if step0 == 0 and not a.skip_val0:
        sc, bs = validate(0)
        hist.append({"step": 0, "val": sc, "bands": bs})
    for step in range(step0, a.steps):
        t_s = time.time()
        opt.zero_grad()

        def prior():
            lp = net.log_gain().square().mean() + net.log_c.square()
            if dnet is not None:  # the deterministic θ stays near where the one-day integral PINN left it
                lp = lp + 0.1 * dnet.h_net(dnet.feats).square().mean()
            if pnet is not None:
                lp = lp + pnet.log_spec().square().mean()
                if pnet.K > 1:
                    lp = lp + 0.1 * pnet.mem_logits().square().mean()
            prior.value = float(lp)
            return a.prior * lp

        per_day = None
        for j in range(a.accum):  # gradients of a.accum draws summed (each loss already divided by a.accum)
            dd = rng.sample(train, a.batch)
            x0, t0 = fc.initial_state([d.isoformat() for d in dd])
            with torch.no_grad():
                T = [truth(fc.initial_state([(d + dt.timedelta(days=k + 1)).isoformat() for d in dd])[0])
                     for k in range(a.days)]
            pd_j = forecast(x0, t0, a.seed * 100003 + step * 7919 + j if a.accum > 1 else a.seed * 100003 + step,
                            True, T=T, extra=prior if j == 0 else None)
            per_day = pd_j if per_day is None else [u + v for u, v in zip(per_day, pd_j)]
            del T
            model._last = None
            gc.collect()
        per_day = [v / a.accum for v in per_day]
        params = [q for g in groups for q in g["params"]]
        if not all(q.grad is None or torch.isfinite(q.grad).all() for q in params):
            log(f"step {step}: gradient not finite, skipped")
            opt.zero_grad()
            continue
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if pnet is not None:
            torch.nn.utils.clip_grad_norm_(pnet.parameters(), 1.0)
        if parcel is not None:
            torch.nn.utils.clip_grad_norm_(parcel.parameters(), 1.0)
        opt.step()
        log(f"step {step} CRPS {[round(float(v), 5) for v in per_day]} prior {getattr(prior, 'value', 0.0):.2e} "
            f"c {float(net.log_c.exp()):.3f} ({time.time() - t_s:.0f} s)")
        # drop every reference to the step's graph (the model and the stochastic states hold its last tensors)
        del per_day
        model._last = None
        pi.reset()
        if ex is not None:
            ex.reset()
        gc.collect()
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            sc, bs = validate(step + 1)
            hist.append({"step": step + 1, "val": sc, "bands": bs})
            save(step + 1)
        elif (step + 1) % 5 == 0:  # the environment may restart: keep θ every few steps
            save(step + 1)
    log("done")


if __name__ == "__main__":
    main()
