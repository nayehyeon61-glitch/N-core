"""Combined experiment: does running the Riemannian core *inside* the 5.625° → 2.8125° downscaling help?

For initial conditions in 2018, 6-hourly steps up to 72 h, compare

  LR/<m>          ERA5 5.625° IC → core on mesh 4 (5.625°)                          [what we had]
  LR/<m>+D        same forecast, then downscaled by D at every lead (post-hoc)       [D ∘ M_LR]
  D/<m>           D(ERA5 5.625°) ensemble IC → core on mesh 5 (2.8125°) → U to 5.625° [M_HR ∘ D, the N-core pipeline]
  bilin/<m>       bilinear(ERA5 5.625°) IC → core on mesh 5 → U                      [is a learned D needed?]
  oracle/<m>      ERA5 2.8125° IC → core on mesh 5 → U                               [upper bound for D]
  D/<m>/inc, bilin/<m>/inc   5.625° only: x_LR(t) + U[x_HR(t+k) − x_HR(t)] (increment upscaling)
  persistence

with <m> ∈ {core (pure dynamics), hybrid (core + learned physics)}. Scores: latitude-weighted RMSE (ensemble
mean) and CRPS against ERA5 at 5.625° and at 2.8125°, RMSE of the fine-scale part x − up(U x) at 2.8125°,
and the high-wavenumber (k > 32) zonal power ratio of the 2.8125° forecasts.

    python -I scripts/coupled_experiment.py --lr-data data/era5_5p625_6h --hr-data data/era5_2p8125_6h \
        --downscaler runs/state_ds --checkpoint docs/results/hybrid_v1_checkpoint.pt --out runs/coupled
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.coupled import CoupledForecaster, coarsen_2x, pack_state, state_channels, unpack_state  # noqa: E402
from ncore.data.era5 import VARS, ERA5Pairs  # noqa: E402
from ncore.downscaling import metrics as M  # noqa: E402
from ncore.downscaling.model import upsample  # noqa: E402
from ncore.downscaling.pipeline import Downscaler  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402

HEADLINE = ["z500", "t850", "u850", "v500", "q700", "t500", "z850"]


def load_physics(ck, L, model, orog, lsm):
    phys = ManifoldPhysics(L, hidden=ck["meta"]["hidden"])
    sd = {k: v for k, v in ck["physics"].items() if k != "statics"}  # statics live on the mesh: rebuilt below
    missing, unexpected = phys.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"initialized", "statics"}, (missing, unexpected)
    statics = np.stack([(orog - orog.mean()) / orog.std(), lsm])
    phys.set_statics(model.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
    return phys


@torch.no_grad()
def recalibrate_inputs(phys, model, ds, n=32):
    """Input normalisation of the learned physics re-estimated on this mesh (finer mesh ⇒ larger ζ, δ variance).
    Output (tendency) scales are kept from training."""
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    S = [model.encode({v: ds[int(i)][v][:1] for v in VARS}) for i in idx]
    for f in ("zeta", "div", "temp", "q", "phib"):
        a = torch.cat([getattr(s, f) for s in S])
        if f == "phib":
            a = a[:, None]
        std = a.std((0, -1)).reshape(-1).clamp_min(1e-12)
        getattr(phys, f"{f}_std").copy_(std)
        if f in ("temp", "q", "phib"):
            getattr(phys, f"{f}_mean").copy_(a.mean((0, -1)).reshape(-1))


class Scores:
    """Accumulates squared errors / CRPS per (experiment, grid, lead, channel)."""

    def __init__(self, steps, C):
        self.steps, self.C = steps, C
        self.d = {}

    def add(self, key, k, value, count):
        if key not in self.d:
            self.d[key] = [np.zeros((self.steps, self.C)), np.zeros(self.steps)]
        self.d[key][0][k - 1] += value
        self.d[key][1][k - 1] += count

    def result(self, root=False):
        out = {}
        for key, (s, c) in self.d.items():
            m = np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], np.nan)
            out[key] = np.sqrt(m) if root else m
        return out


def wsum(a, w):  # [B, C, H, W] -> [C] summed over B, lat-weighted mean over H, W
    return (a * w).mean(dim=(-2, -1)).sum(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-data", required=True)
    ap.add_argument("--hr-data", required=True)
    ap.add_argument("--downscaler", required=True)
    ap.add_argument("--ds-config", default="fm_mu2nu")
    ap.add_argument("--checkpoint", required=True, help="hybrid physics trained on 5.625° / mesh 4")
    ap.add_argument("--checkpoint-hr", default=None,
                    help="hybrid physics fine-tuned on 2.8125° / mesh 5 (default: transfer --checkpoint)")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40, help="6 h steps (40 = 10 days)")
    ap.add_argument("--n-ens", type=int, default=4)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--ic-batch", type=int, default=2)
    ap.add_argument("--posthoc-every", type=int, default=4, help="leads (6 h steps) between post-hoc D samples")
    ap.add_argument("--hr-substeps", type=int, default=12)
    ap.add_argument("--mesh-hr", type=int, default=5)
    ap.add_argument("--stabilize", action="store_true",
                    help="core fixers in every model: dry convective adjustment, q >= 0, upwind boundary vertical advection")
    ap.add_argument("--hr-hyperdiff-tau", type=float, default=0.5,
                    help="grid-scale damping time (h) of the 2.8125° core; 3 h (the 5.625° value) blows up after ~3.5 days")
    ap.add_argument("--models", nargs="+", default=["core", "hybrid"])
    ap.add_argument("--hr-inits", nargs="+", default=["D", "bilin", "oracle"])
    ap.add_argument("--report-only", action="store_true", help="write results.json from partial.pkl and stop")
    ap.add_argument("--skip-lr", action="store_true", help="only the 2.8125° runs (e.g. a second HR physics)")
    ap.add_argument("--tag", default="", help="suffix for experiment names, e.g. '-ft'")
    ap.add_argument("--out", default="runs/coupled")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")

    def P(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    dl = ERA5Pairs(a.lr_data, [a.year], horizon=a.steps)
    dh = ERA5Pairs(a.hr_data, [a.year], horizon=a.steps)
    assert len(dl) == len(dh)
    levels, L = dl.levels, len(dl.levels)
    channels = state_channels(levels)
    C = len(channels)
    ck = torch.load(a.checkpoint, map_location="cpu")
    t_ref = np.array(ck["meta"]["t_ref"])
    nsub = ck["meta"].get("substeps", 6)

    t0 = time.time()
    fix = dict(convective_adjustment=True, clip_q=True, upwind_boundary=True) if a.stabilize else {}
    lr_model = RiemannianGCM(levels, dl.lat, dl.lon, mesh_level=4, n_substeps=nsub, t_ref=t_ref, **fix)
    phys_lr = load_physics(ck, L, lr_model, dl.orog, dl.lsm)
    P(f"LR core (mesh 4) built {time.time() - t0:.0f}s")
    t0 = time.time()
    hr_model = RiemannianGCM(levels, dh.lat, dh.lon, mesh_level=a.mesh_hr, n_substeps=a.hr_substeps, t_ref=t_ref,
                             hyperdiffusion_tau_h=a.hr_hyperdiff_tau, **fix)
    if a.checkpoint_hr:
        phys_hr = load_physics(torch.load(a.checkpoint_hr, map_location="cpu"), L, hr_model, dh.orog, dh.lsm)
    else:
        phys_hr = load_physics(ck, L, hr_model, dh.orog, dh.lsm)
        recalibrate_inputs(phys_hr, hr_model, ERA5Pairs(a.hr_data, [2015], horizon=0))
    P(f"HR core (mesh {a.mesh_hr}, {hr_model.mesh.n_vertices} vertices) built {time.time() - t0:.0f}s")
    phys = {"lr": {"core": None, "hybrid": phys_lr}, "hr": {"core": None, "hybrid": phys_hr}}

    D = Downscaler(a.downscaler, config=a.ds_config)
    assert list(D.channels) == channels, "downscaler must be trained on the core state channels"
    fc = {"D": CoupledForecaster(hr_model, dh.lat, D, "fm"), "bilin": CoupledForecaster(hr_model, dh.lat, None, "bilinear")}

    w_lr, w_hr = M.lat_weights(dl.lat), M.lat_weights(dh.lat)
    lat_hr = dh.lat
    se_lr, se_hr, crps_lr, crps_hr = (Scores(a.steps, C) for _ in range(4))
    se_fine = Scores(a.steps, C)
    hk = Scores(a.steps, C)  # high-k power of forecast (HR)
    hk_truth = Scores(a.steps, C)
    spread_hr = Scores(a.steps, C)
    fine = lambda x: x - upsample(coarsen_2x(x, lat_hr), x.shape[-2:])  # noqa: E731

    def hipow(x):  # [B, C, H, W] -> [C] summed over B
        sp = torch.fft.rfft(x[..., np.abs(lat_hr) < 60, :], dim=-1).abs() ** 2
        return sp[..., 33:].sum(-1).mean(-1).sum(0).numpy()

    def score(name, k, lr_ens, hr_ens, tl, th):
        """lr_ens [B, n, C, 32, 64] / hr_ens [B, n, C, 64, 128] or None; tl, th truth [B, C, ., .]."""
        B = tl.shape[0]
        if lr_ens is not None:
            se_lr.add(name, k, wsum((lr_ens.mean(1) - tl) ** 2, w_lr), B)
            if lr_ens.shape[1] > 1:
                crps_lr.add(name, k, M.crps_ensemble(lr_ens, tl, w_lr).numpy() * B, B)
        if hr_ens is not None:
            se_hr.add(name, k, wsum((hr_ens.mean(1) - th) ** 2, w_hr), B)
            se_fine.add(name, k, wsum((fine(hr_ens.mean(1)) - fine(th)) ** 2, w_hr), B)
            hk.add(name, k, hipow(hr_ens[:, 0]), B)
            hk_truth.add(name, k, hipow(th), B)
            if hr_ens.shape[1] > 1:
                n = hr_ens.shape[1]
                crps_hr.add(name, k, M.crps_ensemble(hr_ens, th, w_hr).numpy() * B, B)
                spread_hr.add(name, k, wsum(hr_ens.var(1) * (n + 1) / n, w_hr), B)

    ics = np.linspace(0, len(dl) - 1, a.n_ics).astype(int)
    T0 = time.time()
    done = 0
    import pickle

    part = os.path.join(a.out, "partial.pkl")
    all_scores = [se_lr, se_hr, crps_lr, crps_hr, se_fine, hk, hk_truth, spread_hr]
    finished = []
    if os.path.exists(part):  # resume: scores are sums over ICs, so finished chunks can be reloaded
        saved = pickle.load(open(part, "rb"))
        for sc, d in zip(all_scores, saved["scores"]):
            sc.d = d
        finished, done = saved["finished"], saved["done"]
        P(f"resumed: {done} ICs already scored")
    for ci_, chunk in enumerate(np.array_split(ics, max(1, len(ics) // a.ic_batch))):
        if ci_ in finished or a.report_only:
            continue
        bl = [dl[int(i)] for i in chunk]
        bh = [dh[int(i)] for i in chunk]
        assert all(torch.equal(x["time"], y["time"]) for x, y in zip(bl, bh))
        seq_l = {v: torch.stack([s[v] for s in bl]) for v in VARS}  # [B, steps+1, L, H, W]
        seq_h = {v: torch.stack([s[v] for s in bh]) for v in VARS}
        times = torch.stack([s["time"] for s in bl])
        B = len(chunk)
        truth_l = [pack_state({v: seq_l[v][:, k] for v in VARS}) for k in range(a.steps + 1)]
        truth_h = [pack_state({v: seq_h[v][:, k] for v in VARS}) for k in range(a.steps + 1)]
        x0_l = {v: seq_l[v][:, 0] for v in VARS}
        x0_h = {v: seq_h[v][:, 0] for v in VARS}
        n = a.n_ens

        # persistence
        for k in range(1, a.steps + 1) if not a.skip_lr else ():
            score("persistence", k, truth_l[0][:, None], truth_h[0][:, None], truth_l[k], truth_h[k])
        # LR core (+ post-hoc downscaling)
        for m in a.models if not a.skip_lr else ():
            lr_model.physics = phys["lr"][m]
            x = x0_l
            with torch.no_grad():
                for k in range(1, a.steps + 1):
                    x = lr_model(x, {"time": times[:, k - 1]})
                    xl = pack_state(x)
                    up = upsample(xl, truth_h[0].shape[-2:])
                    score(f"LR/{m}", k, xl[:, None], up[:, None], truth_l[k], truth_h[k])
                    if k == 1 or k % a.posthoc_every == 0:
                        e = D(xl, n=n, steps=a.ode_steps)
                        score(f"LR/{m}+D", k, None, e, truth_l[k], truth_h[k])
        # HR core inside the downscaling
        inits = {}
        if "D" in a.hr_inits:
            inits["D"] = fc["D"].downscale(x0_l, n=n, ode_steps=a.ode_steps)
        if "bilin" in a.hr_inits:
            inits["bilin"] = fc["bilin"].downscale(x0_l, n=1)
        if "oracle" in a.hr_inits:
            inits["oracle"] = x0_h
        # all initial states of this chunk go through the core as ONE batch (the sparse solves amortise well)
        names = list(inits)
        sizes = [inits[nm]["u"].shape[0] // B for nm in names]
        xi = {v: torch.cat([inits[nm][v] for nm in names]) for v in VARS}
        tt = torch.cat([times.repeat_interleave(nn_, 0) for nn_ in sizes])
        u0_all = pack_state(fc["D"].upscale(xi))

        def split(a_):  # [sum_i B*n_i, C, H, W] → {name: [B, n_i, C, H, W]}
            out, i0 = {}, 0
            for nm, nn_ in zip(names, sizes):
                out[nm] = a_[i0:i0 + B * nn_].view(B, nn_, *a_.shape[1:])
                i0 += B * nn_
            return out

        u0 = split(u0_all)
        for m in a.models:
            hr_model.physics = phys["hr"][m]
            for k, xh, xl in fc["D"].rollout(xi, tt, a.steps):  # rollout = core + U, same for every init
                eh, el = split(pack_state(xh)), split(pack_state(xl))
                for nm in names:
                    score(f"{nm}/{m}{a.tag}", k, el[nm], eh[nm], truth_l[k], truth_h[k])
                    # increment form of (3): x_LR(t) + U[x_HR(t+k) − x_HR(t)] — removes the U∘D round-trip error
                    if nm != "oracle":
                        score(f"{nm}/{m}{a.tag}/inc", k, truth_l[0][:, None] + el[nm] - u0[nm], None,
                              truth_l[k], truth_h[k])
        done += B
        finished.append(ci_)
        pickle.dump({"scores": [sc.d for sc in all_scores], "finished": finished, "done": done}, open(part, "wb"))
        P(f"{done}/{len(ics)} ICs  {time.time() - T0:.0f}s")

    ci = {c: i for i, c in enumerate(channels)}
    res = {"year": a.year, "n_ics": int(done), "n_ens": a.n_ens, "lead_hours": [6 * k for k in range(1, a.steps + 1)],
           "channels": channels, "mesh_hr": a.mesh_hr}
    for nm, sc, root in [("rmse_lr", se_lr, True), ("rmse_hr", se_hr, True), ("crps_lr", crps_lr, False),
                         ("crps_hr", crps_hr, False), ("rmse_fine_hr", se_fine, True), ("spread_hr", spread_hr, True)]:
        res[nm] = {k: [[None if np.isnan(z) else round(float(z), 6) for z in row] for row in v]
                   for k, v in sc.result(root).items()}
    hkr = hk.result()
    hkt = hk_truth.result()
    res["highk_ratio_hr"] = {k: [[None if np.isnan(z) else round(float(z), 4) for z in row]
                                 for row in hkr[k] / hkt[k]] for k in hkr}
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"))
    show = [k for k in (0, 3, 11, 19, 39) if k < a.steps]
    for grid in ("lr", "hr"):
        P(f"== RMSE vs ERA5 {'5.625' if grid == 'lr' else '2.8125'}° (lead " + "/".join(f"{6 * (k + 1)}" for k in show) + " h)")
        r = res[f"rmse_{grid}"]
        for c in HEADLINE:
            P(f"{c}: " + "  ".join(f"{n} " + "/".join("-" if r[n][k][ci[c]] is None else f"{r[n][k][ci[c]]:.3g}" for k in show)
                                   for n in r))


if __name__ == "__main__":
    main()
