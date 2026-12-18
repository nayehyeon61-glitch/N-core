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
    p.add_argument("--data", default="data/era5_5p625_daily")
    p.add_argument("--world", required=True, help="a full stochastic world (pi_field with noise, energy_exchange)")
    p.add_argument("--sums", required=True, help="dt_transfer.py sums (the one-day residual rms per degree and row)")
    p.add_argument("--out", required=True)
    p.add_argument("--days", type=int, default=2)
    p.add_argument("--members", type=int, default=2)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-2)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--val-days", type=int, default=4)
    p.add_argument("--train-years", type=int, nargs="+", default=[2015, 2016])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--truth", default="balanced", choices=["raw", "balanced"])
    p.add_argument("--cold", action="store_true", help="start the random force cold (the 10-day screens start warm)")
    p.add_argument("--no-ito", action="store_true", help="keep the Itô strength fixed (learn the Π gain only)")
    p.add_argument("--dw-init", default=None, help="a dwpinn.py checkpoint to start the noise measure from")
    p.add_argument("--dt-ckpt", default=None, help="an ipinn.py checkpoint: its θ (the deterministic integral structure) "
                   "learns too, dt and dW in one CRPS (the world's pi_field.tables must be the law ipinn started from)")
    p.add_argument("--h0", default=None, help="the closed-form transfer ipinn started from (shapes only; θ overrides)")
    p.add_argument("--dt-lr", type=float, default=3e-4)
    p.add_argument("--contract-n", type=int, default=13)
    p.add_argument("--prior", type=float, default=1e-2, help="weight of ‖log gain‖² + (log c)² (stay near the start)")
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

    sums = torch.load(a.sums, weights_only=False)["acc"]
    rms = (sums["DD"] / sums["count"][:, None].clamp_min(1)).clamp_min(1e-300).sqrt()  # [N, P]
    wm = (1.0 / rms)[deg].T.contiguous()  # [P, Mmodes]
    wm[:, deg == 0] = 0.0
    for f, r in pi.rows.items():  # every field the same total weight
        idx = torch.arange(pi.P)[r]
        wm[idx] *= pi.P / (len(pi.rows) * len(idx))
    wm = wm / wm.sum()
    view = getattr(core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    fwd = pi.fwd.double()

    def truth(x):
        st = model.encode(x)
        if a.truth == "balanced":
            st = model.balance(st)
        return pack(st).double() @ fwd  # [n, P, Mmodes]

    def forecast(x0, t0, seed: int, grad: bool):
        """K days of M members per initial state → list of mode coefficients [n, M, P, Mmodes] per day."""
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
        with torch.set_grad_enabled(grad):
            install()
            pi.reset()
            model._last = None
            x = xm
            for k in range(a.days):
                x = model(x, {"time": tm + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                c = pack(model._last[1]).double() @ fwd
                out.append(c.view(n, M, *c.shape[1:]))
        return out

    def score(out, truths):
        per_day = []
        for k, (f, y) in enumerate(zip(out, truths)):
            cr = fair_crps(f, y)  # [n, P, Mmodes]
            per_day.append((wm[None] * cr).sum((-2, -1)).mean())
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
    groups = [{"params": [q for q in net.parameters() if q.requires_grad], "lr": a.lr}]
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
                    **({"dnet": dnet.state_dict()} if dnet is not None else {})}, ck)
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

    if step0 == 0:
        sc, bs = validate(0)
        hist.append({"step": 0, "val": sc, "bands": bs})
    for step in range(step0, a.steps):
        t_s = time.time()
        dd = rng.sample(train, a.batch)
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        with torch.no_grad():
            T = [truth(fc.initial_state([(d + dt.timedelta(days=k + 1)).isoformat() for d in dd])[0])
                 for k in range(a.days)]
        opt.zero_grad()
        out = forecast(x0, t0, a.seed * 100003 + step, True)
        per_day = score(out, T)
        loss_s = sum(per_day) / len(per_day)
        loss_p = net.log_gain().square().mean() + net.log_c.square()
        if dnet is not None:  # the deterministic θ stays near where the one-day integral PINN left it
            loss_p = loss_p + 0.1 * dnet.h_net(dnet.feats).square().mean()
        loss = loss_s + a.prior * loss_p
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped")
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        log(f"step {step} CRPS {[round(float(v), 5) for v in per_day]} prior {float(loss_p):.2e} "
            f"c {float(net.log_c.exp()):.3f} ({time.time() - t_s:.0f} s)")
        # drop every reference to the step's graph (the model and the stochastic states hold its last tensors)
        del out, per_day, loss, loss_s
        model._last = None
        pi.reset()
        if ex is not None:
            ex.reset()
        gc.collect()
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            sc, bs = validate(step + 1)
            hist.append({"step": step + 1, "val": sc, "bands": bs})
            save(step + 1)
    log("done")


if __name__ == "__main__":
    main()
