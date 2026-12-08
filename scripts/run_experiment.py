"""ERA5 5.625° -> 2.8125° downscaling: regression vs. Gaussian-FM vs. mu->nu FM.

    python scripts/run_experiment.py --data /path/with/era5_{train,test}.npz --out runs/exp1

Stage 1 trains the regression net E(y) once (CorrDiff's UNet). Stage 2 trains
one velocity net per configuration on top of the frozen E(y).
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from ncore.data.era5_wb2 import ERA5Downscaling
from ncore.downscaling import FlowDownscaler
from ncore.downscaling import metrics as M
from ncore.downscaling.pipeline import save_stats

CONFIGS = {
    # name: (source, stagger)
    "fm_gaussian": ("gaussian", 0.0),  # CorrDiff-like: residual from N(0, I)
    "fm_mu2nu": ("ml", 0.0),  # mu_y = N(E(y), sigma_ML^2), linear path
    "fm_mu2nu_spectral": ("ml", 0.5),  # same mu_y, coarse-to-fine path
}


def batches(ds, bs, gen):
    while True:
        idx = torch.randperm(len(ds), generator=gen)
        for i in range(0, len(ds) - bs + 1, bs):
            j = idx[i : i + bs]
            yield ds.hr[j], ds.lr[j], ds.statics.expand(len(j), -1, -1, -1)


def train(model, ds, loss_name, steps, bs, lr, seed, log):
    torch.manual_seed(seed)
    params = model.encoder.parameters() if loss_name == "reg" else model.velocity.parameters()
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    it = batches(ds, bs, torch.Generator().manual_seed(seed))
    t0, run = time.time(), 0.0
    for s in range(1, steps + 1):
        x, y, st = next(it)
        if loss_name == "reg":
            loss = model.regression_loss(x, y, st)
        else:
            model.update_sigma0(x, y, st)
            loss = model.flow_loss(x, y, st)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if s > 1 else loss.item()
        if s % 200 == 0 or s == steps:
            log(f"  [{loss_name}] step {s}/{steps} loss {run:.4f} ({time.time()-t0:.0f}s)")


def evaluate(model, ds, idx, n_ens, steps, kind):
    std = torch.from_numpy(ds.stats["std"])[None]
    mean = torch.from_numpy(ds.stats["mean"])[None]
    phys = lambda a: a * std + mean  # noqa: E731
    w = M.lat_weights(ds.lat_hr)
    truths, ens_all = [], []
    model.eval()
    for i in range(0, len(idx), 8):
        j = idx[i : i + 8]
        x, y = ds.hr[j], ds.lr[j]
        st = ds.statics.expand(len(j), -1, -1, -1)
        with torch.no_grad():
            if kind == "interp":
                e = model.mean(y, st)[1][:, None]
            elif kind == "reg":
                e = model.mean(y, st)[0][:, None]
            else:
                e = model.sample(y, st, steps=steps, n=n_ens).view(len(j), n_ens, *x.shape[1:])
        truths.append(phys(x))
        ens_all.append(e * std[:, None] + mean[:, None])
    truth, ens = torch.cat(truths), torch.cat(ens_all)
    out = {"rmse": M.rmse(ens.mean(1), truth, w).tolist()}
    if ens.shape[1] > 1:
        out["crps"] = M.crps_ensemble(ens, truth, w).tolist()
        out["ssr"] = M.spread_skill(ens, truth, w).tolist()
    else:
        out["crps"] = (M._wmean((ens[:, 0] - truth).abs(), w)).tolist()  # CRPS of a point = MAE
    out["spectrum"] = M.zonal_spectrum(ens[:, 0], ds.lat_hr).tolist()
    out["spectrum_truth"] = M.zonal_spectrum(truth, ds.lat_hr).tolist()
    return out, ens[:4, :4], truth[:4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--reg_steps", type=int, default=3000)
    p.add_argument("--flow_steps", type=int, default=4000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--n_ens", type=int, default=8)
    p.add_argument("--ode_steps", type=int, default=16)
    p.add_argument("--eval_every", type=int, default=8, help="test subsampling stride")
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    tr = ERA5Downscaling(f"{a.data}/era5_train.npz")
    te = ERA5Downscaling(f"{a.data}/era5_test.npz", stats=tr.stats)
    C, ns, hr_shape = tr.hr.shape[1], tr.statics.shape[0], tr.hr.shape[-2:]
    idx = torch.arange(0, len(te), a.eval_every)
    log(f"train {len(tr)}  test {len(te)} (eval on {len(idx)})  channels {tr.channels}")

    # everything the physical-units Downscaler needs to rebuild the run
    d = np.load(f"{a.data}/era5_train.npz")
    save_stats(out / "stats.npz", tr.stats, d["statics"], tr.channels, tr.lat_hr)
    (out / "config.json").write_text(json.dumps({"base": a.base}))

    base = FlowDownscaler(C, ns, hr_shape, base=a.base)
    ck = out / "regression.pt"
    if ck.exists():
        base.encoder.load_state_dict(torch.load(ck))
        log("loaded regression net")
    else:
        log("== stage 1: regression E(y)")
        train(base, tr, "reg", a.reg_steps, a.bs, a.lr, 0, log)
        torch.save(base.encoder.state_dict(), ck)

    results, samples = {}, {}
    for kind in ("interp", "reg"):
        results[kind], samples[kind], truth = evaluate(base, te, idx, 1, 0, kind)
        log(f"{kind}: rmse {np.round(results[kind]['rmse'], 3)}")
    for name in a.configs:
        source, stagger = CONFIGS[name]
        log(f"== stage 2: {name} (source={source}, stagger={stagger})")
        m = FlowDownscaler(C, ns, hr_shape, source, stagger, base=a.base)
        m.encoder.load_state_dict(base.encoder.state_dict())
        if source == "ml":  # initialise sigma0 at the ML estimate, then EMA
            st = tr.statics.expand(512, -1, -1, -1)
            m.update_sigma0(tr.hr[:512], tr.lr[:512], st, beta=1.0)
            log(f"  sigma0 = {m.sigma0.flatten().numpy().round(3)}")
        train(m, tr, "flow", a.flow_steps, a.bs, a.lr, 1, log)
        torch.save(m.state_dict(), out / f"{name}.pt")
        results[name], samples[name], truth = evaluate(m, te, idx, a.n_ens, a.ode_steps, "flow")
        r = results[name]
        log(f"{name}: rmse {np.round(r['rmse'], 3)} crps {np.round(r['crps'], 3)} ssr {np.round(r['ssr'], 2)}")
    results["channels"] = tr.channels
    results["lat"] = tr.lat_hr.tolist()
    tag = "+".join(a.configs) or "baselines"
    (out / f"results_{tag}.json").write_text(json.dumps(results))
    torch.save({"samples": samples, "truth": truth}, out / f"samples_{tag}.pt")


if __name__ == "__main__":
    main()
