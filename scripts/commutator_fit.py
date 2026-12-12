"""Commutator neural operator (ncore/physics/commutator.py, design.md §23.4): collect one-day residuals, then fit.

collect: from ERA5 days of 2015–2017 (every ``--stride`` days) run the world one day and keep the day-mean σ state
         s̄ = ½(s₀ + s₁) and the temperature residual r = T_ERA5(d+1) − T_core(d+1) on the σ levels (both through
         the same p → σ mapping, as the next day's step reads them).
fit:     the physics-informed loss is the residual of the thermodynamic energy equation over the day,
             ‖ r − Δt C(s̄) ‖²_M / ‖ r ‖²_M,       C(T) = J(ψ*, T) + ∇·(K ∇T),
         mass-weighted on the mesh and the σ layers; heat conservation and the sign of the mixing are built into C,
         not penalised. Train on 2015–2016, validate on 2017 (explained share of the residual's variance).

    python scripts/commutator_fit.py collect --world 'core:{...}' --out runs/commutator
    python scripts/commutator_fit.py fit --out runs/commutator --weights docs/results/heat/commutator.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ncore.forecast import Forecaster  # noqa: E402
from ncore.physics.commutator import (N_IN, CommutatorOperator, closure_basis, closure_tendency,  # noqa: E402
                                      features)

DATA = "/home/user/data/era5_5p625_daily"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def collect(a):
    os.makedirs(a.out, exist_ok=True)
    fc = Forecaster(a.data, {"w": a.world})
    model = fc.models["w"]
    core = model.core
    cap = {}
    orig = core.integrate

    def wrapped(s, *args, **kw):
        out = orig(s, *args, **kw)
        cap["s0"], cap["s1"] = s, out
        return out

    core.integrate = wrapped
    days = []
    for y in a.years:
        n = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
        days += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(0, n, a.stride)]
    days = [d for d in days if d < dt.date(a.years[-1], 12, 31)]
    path = os.path.join(a.out, "samples.pt")
    done = torch.load(path, weights_only=False) if os.path.exists(path) else {"dates": [], "S": [], "r": []}
    todo = [d for d in days if d.isoformat() not in set(done["dates"])]
    log(len(days), "days,", len(todo), "to run")
    t0 = time.time()
    for i in range(0, len(todo), a.batch):
        dd = todo[i:i + a.batch]
        x0, ts = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
        if getattr(model, "pi", None) is not None:
            model.pi.reset()
        with torch.no_grad():
            y = model(x0, {"time": ts, "cosz_offsets_h": fc.cosz})
            r = model.encode(x1).temp - model.encode(y).temp
        s0, s1 = cap["s0"], cap["s1"]
        S = torch.cat([0.5 * (s0.zeta + s1.zeta), 0.5 * (s0.div + s1.div), 0.5 * (s0.temp + s1.temp),
                       0.5 * (s0.lnps + s1.lnps)[:, None]], 1).float()  # [n, 3L+1, V]
        ok = torch.isfinite(S).flatten(1).all(1) & torch.isfinite(r).flatten(1).all(1)
        done["dates"] += [d.isoformat() for d, k in zip(dd, ok.tolist()) if k]
        done["S"].append(S[ok])
        done["r"].append(r[ok].float())
        log(f"{i + len(dd)}/{len(todo)} ({time.time() - t0:.0f} s) rms r {float(r[ok].square().mean().sqrt()):.3f} K")
        if (i // a.batch) % 5 == 4 or i + a.batch >= len(todo):
            torch.save(done, path + ".tmp")
            os.replace(path + ".tmp", path)
    log("collected")


class Sigma:
    """A σ state with the fields the closure reads."""

    def __init__(self, zeta, div, temp, lnps):
        self.zeta, self.div, self.temp, self.lnps = zeta, div, temp, lnps
        self.q = torch.zeros_like(temp)


def unpack(S, L):
    return Sigma(S[:, :L], S[:, L:2 * L], S[:, 2 * L:3 * L], S[:, 3 * L])


def fit(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    d = torch.load(os.path.join(a.out, "samples.pt"), weights_only=False)
    S, r = torch.cat(d["S"]), torch.cat(d["r"])
    dates = np.array(d["dates"])
    year = np.array([int(x[:4]) for x in dates])
    tr, va = np.where(year != a.val_year)[0], np.where(year == a.val_year)[0]
    fc = Forecaster(a.data, {"w": a.world})
    core = fc.models["w"].core
    mesh_lat = torch.as_tensor(core.ops.mesh.lat, dtype=torch.float32)
    L = len(core.sigma)
    basis = closure_basis(core, a.n_max)
    # feature normalisation from the training days
    with torch.no_grad():
        F = torch.cat([features(core, unpack(S[tr[i:i + 16]], L), mesh_lat) for i in range(0, len(tr), 16)])
        norm = {"mean": F.mean((0, 2)), "std": F.std((0, 2)).clamp_min(1e-12)}
        del F
    w = (core.ops.mass / core.ops.mass.sum()).float()[None, None, :] * core.dsigma.float()[None, :, None]
    DT = 86400.0

    def loss_of(idx, net):
        x = unpack(S[idx], L)
        c = closure_tendency(net, core, x, basis, mesh_lat, norm)
        res = r[idx] - DT * c
        return (res.square() * w).sum() / (r[idx].square() * w).sum(), c

    net = CommutatorOperator(width=a.width, depth=a.depth, n_max=a.n_max, vertical=a.vertical)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * int(np.ceil(len(tr) / a.batch)))
    hist = []

    def validate():
        net.eval()
        num = den = 0.0
        per_layer_num = torch.zeros(L)
        per_layer_den = torch.zeros(L)
        with torch.no_grad():
            for i in range(0, len(va), 8):
                idx = va[i:i + 8]
                x = unpack(S[idx], L)
                c = closure_tendency(net, core, x, basis, mesh_lat, norm)
                res = r[idx] - DT * c
                num += float((res.square() * w).sum())
                den += float((r[idx].square() * w).sum())
                per_layer_num += (res.square() * w).sum((0, 2))
                per_layer_den += (r[idx].square() * w).sum((0, 2))
        net.train()
        return 1 - num / den, (1 - per_layer_num / per_layer_den).tolist()

    t0 = time.time()
    ev0, _ = validate()
    log(f"start: explained (val {a.val_year}) {ev0:.4f}")
    best = (-1e9, None)
    for ep in range(a.epochs):
        perm = np.random.default_rng(a.seed + ep).permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            lo, _ = loss_of(idx, net)
            opt.zero_grad()
            lo.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(lo) * len(idx)
        ev, evl = validate()
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_explained": ev, "val_explained_by_layer": evl})
        log(f"epoch {ep}: train loss {tot / len(perm):.4f}, val explained {ev:.4f} ({time.time() - t0:.0f} s)")
        if ev > best[0]:
            best = (ev, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    os.makedirs(os.path.dirname(os.path.abspath(a.weights)), exist_ok=True)
    torch.save({"config": {"width": a.width, "depth": a.depth, "n_max": a.n_max, "vertical": a.vertical}, "state": net.state_dict(),
                "norm": {k: v.tolist() for k, v in norm.items()}, "history": hist, "world": a.world,
                "n_train": len(tr), "n_val": len(va)}, a.weights)
    # what the fitted closure does on the validation days: share of transport vs mixing, variance budget
    with torch.no_grad():
        idx = va[:16]
        x = unpack(S[idx], L)
        fwd, inv, deg = basis
        B = len(idx)
        out = net(features(core, x, mesh_lat, norm), fwd, inv, deg).reshape(B, L, -1, core.ops.mass.shape[0])
        src = 1e-6 * out[:, :, 0]
        K = 2e5 * torch.nn.functional.softplus(out[:, :, 1] - 4.0)
        psi = core.ops.inverse_laplacian(src)
        T = x.temp.float()
        jt, mx = core.ops.jacobian(psi, T), core.ops.div_flux(K, T)
        m = core.ops.mass.float()
        summary = {"val_explained": best[0], "val_explained_start": ev0,
                   "rms_transport_K_per_day": float(((jt * 86400) ** 2 * w).sum().sqrt() / np.sqrt(B)),
                   "rms_mixing_K_per_day": float(((mx * 86400) ** 2 * w).sum().sqrt() / np.sqrt(B)),
                   "K_median_m2s": float(K.median()), "K_p90_m2s": float(K.quantile(0.9)),
                   "variance_change_transport": float((T * jt * m).sum() / (T.square() * m).sum() * 86400),
                   "variance_change_mixing": float((T * mx * m).sum() / (T.square() * m).sum() * 86400),
                   "heat_change_rel": float(((jt + mx) * m).sum().abs() / ((jt.abs() + mx.abs()) * m).sum())}
    json.dump({"summary": summary, "history": hist}, open(a.weights.replace(".pt", ".json"), "w"), indent=1)
    log("saved", a.weights, json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--data", default=DATA)
    c.add_argument("--world", required=True)
    c.add_argument("--years", type=int, nargs="*", default=[2015, 2016, 2017])
    c.add_argument("--stride", type=int, default=2)
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", default=DATA)
    f.add_argument("--world", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--weights", required=True)
    f.add_argument("--val-year", type=int, default=2017)
    f.add_argument("--width", type=int, default=24)
    f.add_argument("--depth", type=int, default=3)
    f.add_argument("--n-max", type=int, default=20)
    f.add_argument("--epochs", type=int, default=8)
    f.add_argument("--batch", type=int, default=4)
    f.add_argument("--lr", type=float, default=2e-3)
    f.add_argument("--threads", type=int, default=4)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--vertical", action="store_true", help="also a vertical exchange flux (column heat kept)")
    a = ap.parse_args()
    {"collect": collect, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
