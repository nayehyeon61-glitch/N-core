"""How much can a partition gain, and how much of it needs the state? (design.md §29)

From the stored one-day residuals of the core (scripts/pi_field_fit.py collect) this measures the equidistribution
functional E[ρ] (ncore/manifold/monitor.py; 1 = uniform partition) on a held-out year for

  static      one fixed density, ρ ∝ (time mean of f)^(1/3)
  zonal       the same with a density that depends on latitude only
  monthly     twelve fixed densities
  energy      the static density times (local kinetic energy of the day / its mean)^p: fine where the wind is strong
  front       the same with |∇T|² of the lower layers
  terrain_*   the static density times exp(p · a static field): terrain height, slope, land, coast (--static)
  dz          the density of the virtual third dimension z = α h (terrain height): ρ ∝ √(1 + α²|∇h|²), alone and
              on top of the static density
  yesterday   the density of the day before (needs yesterday's analysis increment)
  operator    a neural operator from the state to the departure of log ρ from the static one, trained on E
  oracle      the density of the day itself: the bound for any monitor of the state
  *_opt       free fields of the operator's own family trained on E (fixed, monthly, the day itself, yesterday's)

    python scripts/partition_monitor.py --samples runs/pifield/samples.pt --out runs/partition/monitor
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.manifold import SphereMesh  # noqa: E402
from ncore.manifold.monitor import MonitorOperator, density, eigenbasis, equidistribution, lowpass  # noqa: E402
from ncore.manifold.operators import ManifoldOperators  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--test-year", type=int, default=2017)
    ap.add_argument("--scale", type=float, default=6.0, help="degree scale of the smoothing of a density")
    ap.add_argument("--ratio", type=float, default=2.4, help="largest max ρ / min ρ a partition is allowed")
    ap.add_argument("--power", type=float, default=1.0 / 3.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--static", default=None, help="npz of static vertex fields (height [m], slope [m/km], land, coast): "
                    "terrain monitors, and further inputs of the operator")
    ap.add_argument("--no-static-inputs", action="store_true", help="with --static: terrain monitors only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    torch.manual_seed(a.seed)
    t_start = time.time()

    def log(msg):
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S KST")
        print(f"[{stamp}] {msg}", flush=True)

    smp = torch.load(a.samples, weights_only=False)
    X, D = torch.cat(smp["X"], 0).float(), torch.cat(smp["D"], 0).float()
    dates = [dt.date.fromisoformat(d) for d in smp["dates"]]
    T, P, V = X.shape
    L = (P - 1) // 2
    mesh = SphereMesh.icosahedral(a.level)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    fwd, inv, deg = eigenbasis(ops)
    fwd, inv = fwd.float(), inv.float()
    w = (ops.mass / ops.mass.sum()).float()
    test = torch.tensor([d.year == a.test_year for d in dates])
    train = ~test
    month = torch.tensor([d.month - 1 for d in dates])
    log(f"{T} days, {int(train.sum())} train, {int(test.sum())} test ({a.test_year}), {V} vertices")

    # f: squared one-day residual, each component in units of its training mean, the three fields weighted alike
    sc = ((D[train] ** 2) * w).sum(-1).mean(0)                           # [P]
    d2 = D**2 / sc[None, :, None]
    f = (d2[:, :L].mean(1) + d2[:, L:2 * L].mean(1) + d2[:, 2 * L]) / 3    # [T, V]
    del d2
    smooth = lambda x: lowpass(x, fwd, inv, deg, a.scale)
    floor = lambda x: x.clamp_min(0.05 * (x * w).sum(-1, keepdim=True))
    logd = lambda x: a.power * torch.log(floor(smooth(x)))
    rho_of = lambda s: density(s, w, a.ratio)
    E = lambda rho, sel: float(equidistribution(f[sel], rho[sel] if rho.dim() == 2 else rho, w))
    res = {"meta": {"days": T, "test_year": a.test_year, "scale": a.scale, "ratio": a.ratio, "power": a.power}, "E": {}}

    def note(name, rho, **extra):
        res["E"][name] = {"train": round(E(rho, train), 4), "test": round(E(rho, test), 4), **extra}
        log(f"{name:10s} E train {res['E'][name]['train']:.3f} test {res['E'][name]['test']:.3f} {extra if extra else ''}")

    f_mean = f[train].mean(0)
    s_static = logd(f_mean)
    note("static", rho_of(s_static))
    lat = torch.as_tensor(mesh.lat).float()
    rings = torch.linspace(-np.pi / 2, np.pi / 2, 33)
    idx = torch.bucketize(lat, rings[1:-1])
    ring_mean = torch.zeros(32).index_add_(0, idx, f_mean * w) / torch.zeros(32).index_add_(0, idx, w)
    note("zonal", rho_of(logd(ring_mean[idx])))
    s_month = torch.stack([logd(f[train & (month == m)].mean(0)) for m in range(12)])
    note("monthly", rho_of(s_month[month]))
    # the bound with no cap and no smoothing, for reference: ⟨f^(1/3)⟩³/⟨f⟩ of the mean and of each day
    res["bound"] = {
        "static_free": round(float(((f_mean ** (1 / 3) * w).sum() ** 3) / (f_mean * w).sum()), 4),
        "day_free_test": round(float((((f[test] ** (1 / 3)) * w).sum(-1) ** 3).sum() / (f[test] * w).sum()), 4),
    }
    note("oracle", rho_of(logd(f)))
    s_yest = torch.cat([s_static[None], logd(f[:-1])], 0)
    note("yesterday", rho_of(s_yest))
    mix = {}
    for g in (0.25, 0.5, 0.75):
        mix[g] = E(rho_of((1 - g) * s_static[None] + g * s_yest), train)
    g = min(mix, key=mix.get)
    note("yest_mix", rho_of((1 - g) * s_static[None] + g * s_yest), weight=g)

    # monitors of the state itself: kinetic energy of the rotational wind and the temperature gradient
    mu = torch.as_tensor(np.maximum(np.linalg.eigvalsh(
        (1 / np.sqrt(ops.mass.numpy()))[:, None] * ops.K_dense.numpy() * (1 / np.sqrt(ops.mass.numpy()))[None, :]), 0)).float()
    inv_mu = torch.where(mu > 1e-20, 1 / mu.clamp_min(1e-20), torch.zeros_like(mu))
    ops32 = ManifoldOperators(mesh, dtype=torch.float32, poisson=False)
    ke, fr = torch.zeros(T, V), torch.zeros(T, V)
    for i in range(0, T, 64):
        z = X[i:i + 64, :L]
        psi = -((z @ fwd) * inv_mu) @ inv
        ke[i:i + 64] = 0.5 * ops32.grad_dot(psi, psi).mean(1)
        tl = X[i:i + 64, L + L // 2:2 * L]
        fr[i:i + 64] = ops32.grad_dot(tl, tl).mean(1)
    for name, m in (("energy", ke), ("front", fr)):
        lm = torch.log(floor(smooth(m)))
        dep = lm - lm[train].mean(0)
        best = min((E(rho_of(s_static[None] + p * dep), train), p) for p in (0.0, 0.1, 0.2, 1 / 3, 0.5, 0.75, 1.0))
        note(name, rho_of(s_static[None] + best[1] * dep), power=round(best[1], 3))
        res["E"][name + "_alone"] = {"test": round(E(rho_of(a.power * lm), test), 4)}
        log(f"{name}_alone (ρ ∝ m^(1/3), no static part) test {res['E'][name + '_alone']['test']:.3f}")

    # static conditions: terrain and surface. A fixed field can only add to the static density what the time mean
    # of f does not already hold, so these are measured on top of it; "dz" is the density a virtual third dimension
    # z = α h gives the embedded surface (area element √(1 + α²|∇h|²)).
    stat = {}
    if a.static:
        z = np.load(a.static)
        for k in z.files:
            v = torch.as_tensor(z[k]).float()
            v = v - (v * w).sum()
            stat[k] = v / ((v**2 * w).sum().sqrt())
        for k, v in stat.items():
            g = smooth(v)
            best = min((E(rho_of(s_static + p_ * g), train), p_) for p_ in (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3))
            note("terrain_" + k, rho_of(s_static + best[1] * g), coefficient=best[1])
        if "slope" in z.files:
            sl = torch.as_tensor(z["slope"]).float()
            sl = sl / (sl**2 * w).sum().sqrt()
            dz = {al: smooth(0.5 * torch.log1p(al**2 * sl**2)) for al in (0.5, 1.0, 2.0, 4.0, 8.0)}
            best = min((E(rho_of(v), train), al) for al, v in dz.items())
            note("dz_alone", rho_of(dz[best[1]]), alpha=best[1])
            best = min((E(rho_of(s_static + v), train), al) for al, v in dz.items())
            note("static_dz", rho_of(s_static + dz[best[1]]), alpha=best[1])

    # the same family the operator works in, with nothing to learn from the state: free fields trained on E.
    # static_opt and monthly_opt say how much of the operator's gain is a better fixed density; oracle_opt is the
    # best the family can do when it is given the day's own f, the ceiling for any monitor of the state.
    def optimise(fbar, steps=300, lr=0.05):
        phi = torch.zeros_like(fbar, requires_grad=True)
        o = torch.optim.Adam([phi], lr=lr)
        to_s = lambda: s_static[None] + np.log(a.ratio) * torch.tanh(lowpass(phi, fwd, inv, deg, a.scale))
        for _ in range(steps):
            loss = equidistribution(fbar, rho_of(to_s()), w)
            o.zero_grad()
            loss.backward()
            o.step()
        return to_s().detach()

    s_static_opt = optimise(f_mean[None])[0]
    note("static_opt", rho_of(s_static_opt))
    s_month_opt = optimise(torch.stack([f[train & (month == m)].mean(0) for m in range(12)]))
    note("monthly_opt", rho_of(s_month_opt[month]))
    s_or = torch.cat([optimise(f[i:i + 128]) for i in range(0, T, 128)])
    note("oracle_opt", rho_of(s_or))
    s_yest_opt = torch.cat([s_static_opt[None], s_or[:-1]], 0)
    note("yest_opt", rho_of(s_yest_opt))

    # neural operator: state → departure of log ρ from the static one, trained on E
    mean, std = X[train].mean((0, 2), keepdim=True), X[train].std((0, 2), keepdim=True)
    extra = [] if a.no_static_inputs else [v.expand(T, 1, V) for v in stat.values()]
    feat = torch.cat([(X - mean) / std, torch.sin(lat).expand(T, 1, V), torch.cos(lat).expand(T, 1, V), *extra], 1)
    res["meta"]["operator_inputs"] = {"state": P, "latitude": 2, "static": [] if a.no_static_inputs else list(stat)}
    sel20 = deg <= 20
    b_fwd, b_inv, b_deg = fwd[:, sel20], inv[sel20], deg[sel20].long()
    tr_idx = torch.nonzero(train)[:, 0]
    n_val = len(tr_idx) // 5
    fit_idx, val_idx = tr_idx[:-n_val], tr_idx[-n_val:]
    net = MonitorOperator(feat.shape[1], a.width, a.depth, 20, a.scale, span=np.log(a.ratio))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def rho_net(ix):
        return rho_of(s_static[None] + net(feat[ix], b_fwd, b_inv, b_deg))

    def e_of(ix):
        with torch.no_grad():
            return float(equidistribution(f[ix], torch.cat([rho_net(ix[i:i + 128]) for i in range(0, len(ix), 128)]), w))

    best, hist = (1e9, None, 0), []
    for ep in range(a.epochs):
        perm = fit_idx[torch.randperm(len(fit_idx))]
        for i in range(0, len(perm), 48):
            ix = perm[i:i + 48]
            loss = equidistribution(f[ix], rho_net(ix), w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ev = e_of(val_idx)
        hist.append(round(ev, 4))
        if ev < best[0]:
            best = (ev, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        if ep % 10 == 0 or ep == a.epochs - 1:
            log(f"epoch {ep:3d} fit {e_of(fit_idx):.3f} val {ev:.3f} (best {best[0]:.3f} at {best[2]})")
        if ep - best[2] > 30:
            break
    net.load_state_dict(best[1])
    te_idx = torch.nonzero(test)[:, 0]
    res["E"]["operator"] = {"fit": round(e_of(fit_idx), 4), "val": round(best[0], 4), "test": round(e_of(te_idx), 4),
                            "epoch": best[2], "parameters": sum(p.numel() for p in net.parameters())}
    log(f"operator   E fit {res['E']['operator']['fit']:.3f} val {best[0]:.3f} test {res['E']['operator']['test']:.3f}")
    # per-day gains on the test year: is the operator's gain over the static partition there on most days?
    with torch.no_grad():
        rs = rho_of(s_static_opt)
        day_static = ((f[te_idx] / rs**2) * w).sum(-1) / (f[te_idx] * w).sum(-1)
        rn = torch.cat([rho_net(te_idx[i:i + 128]) for i in range(0, len(te_idx), 128)])
        day_net = ((f[te_idx] / rn**2) * w).sum(-1) / (f[te_idx] * w).sum(-1)
        ro = rho_of(s_or[te_idx])
        day_or = ((f[te_idx] / ro**2) * w).sum(-1) / (f[te_idx] * w).sum(-1)
    res["per_day_test"] = {"static_mean": round(float(day_static.mean()), 4), "operator_mean": round(float(day_net.mean()), 4),
                           "oracle_mean": round(float(day_or.mean()), 4),
                           "operator_better_days": round(float((day_net < day_static).float().mean()), 3),
                           "corr_logdep_operator_oracle": round(float(np.corrcoef(
                               (torch.log(rn) - torch.log(rs)).flatten().numpy(),
                               (torch.log(ro) - torch.log(rs)).flatten().numpy())[0, 1]), 3)}
    log(json.dumps(res["per_day_test"]))
    torch.save({"state_dict": best[1], "mean": mean, "std": std, "s_static": s_static, "args": vars(a), "val_history": hist},
               os.path.join(a.out, "monitor_operator.pt"))
    np.savez(os.path.join(a.out, "densities.npz"), static=rho_of(s_static).numpy(), f_mean=f_mean.numpy(),
             lat=mesh.lat, lon=mesh.lon, test_dates=np.array([d.isoformat() for d, t in zip(dates, test.tolist()) if t]),
             static_opt=rho_of(s_static_opt).numpy(), operator_test=rn.numpy(), oracle_test=ro.numpy())
    res["seconds"] = round(time.time() - t_start)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    log("monitor-done")


if __name__ == "__main__":
    main()
