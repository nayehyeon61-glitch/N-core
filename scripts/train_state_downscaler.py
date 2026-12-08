"""Stage (1) retrained on the dynamic core's state: u, v, t, z, q on 13 pressure levels (65 channels),
ERA5 5.625° → 2.8125°. Same model as exp1 (CorrDiff regression E(y) + flow matching μ_y=N(E(y),σ_ML²) → ν_y).

    python -m ncore.data.wb2_download --grid 64x32  --out data/era5_5p625_6h
    python -m ncore.data.wb2_download --grid 128x64 --out data/era5_2p8125_6h
    python -I scripts/train_state_downscaler.py --lr-data data/era5_5p625_6h --hr-data data/era5_2p8125_6h \
        --out runs/state_ds

Writes regression.pt, fm_mu2nu.pt, stats.npz, config.json (loadable by ``ncore.downscaling.pipeline.Downscaler``)
and eval_2018.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.coupled.regrid import VARS, state_channels  # noqa: E402  (u, v, t, z, q)
from ncore.downscaling import FlowDownscaler  # noqa: E402
from ncore.downscaling import metrics as M  # noqa: E402
from ncore.downscaling.pipeline import save_stats  # noqa: E402

HEADLINE = ["z500", "t850", "u850", "v500", "q700", "t2m_proxy"]


def load_years(root, years, stride=1):
    """float32 [T, 5L, H, W] (small reads only: use ``stride`` or a single year)."""
    out = []
    for y in years:
        out.append(np.concatenate([np.load(f"{root}/{y}/{v}.npy", mmap_mode="r")[::stride] for v in VARS], axis=1))
    return out


def norm_fp16(root, years, mean, std):
    """Normalised fp16 [T, 5L, H, W], built one (year, variable) at a time to bound peak memory."""
    L = mean.shape[0] // len(VARS)
    out = []
    for y in years:
        parts = []
        for i, v in enumerate(VARS):
            a = np.load(f"{root}/{y}/{v}.npy", mmap_mode="r")
            sl = slice(i * L, (i + 1) * L)
            parts.append(torch.from_numpy(((a - mean[sl]) / std[sl]).astype(np.float16)))
        out.append(torch.cat(parts, 1))
        del parts
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr-data", required=True)
    p.add_argument("--hr-data", required=True)
    p.add_argument("--out", default="runs/state_ds")
    p.add_argument("--train-years", type=int, nargs="+", default=[2015, 2016, 2017])
    p.add_argument("--test-year", type=int, default=2018)
    p.add_argument("--reg-steps", type=int, default=3000)
    p.add_argument("--flow-steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--n-ens", type=int, default=8)
    p.add_argument("--ode-steps", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=8)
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

    st_hr = np.load(f"{a.hr_data}/static.npz")  # layout of ncore.data.wb2_download
    levels = st_hr["levels"]
    channels = state_channels(levels)
    sub = np.concatenate(load_years(a.hr_data, a.train_years, stride=20))
    mean = sub.mean(axis=(0, 2, 3), keepdims=True)[0].astype(np.float32)
    std = sub.std(axis=(0, 2, 3), keepdims=True)[0].astype(np.float32)
    statics = np.stack([st_hr["geopotential_at_surface"], st_hr["land_sea_mask"]]).astype(np.float32)
    stats = {"mean": mean, "std": std, "s_mean": statics.mean(axis=(1, 2), keepdims=True),
             "s_std": statics.std(axis=(1, 2), keepdims=True) + 1e-6}
    save_stats(out / "stats.npz", stats, statics, channels, st_hr["lat"])
    (out / "config.json").write_text(json.dumps({"base": a.base}))
    del sub
    S = torch.from_numpy((statics - stats["s_mean"]) / stats["s_std"]).float()[None]
    C, hr_shape = len(channels), tuple(statics.shape[-2:])
    trained = (out / "regression.pt").exists() and (out / "fm_mu2nu.pt").exists()
    if trained:  # evaluation only: skip loading the training set
        HR = LR = None
    else:
        HR = norm_fp16(a.hr_data, a.train_years, mean, std)
        LR = norm_fp16(a.lr_data, a.train_years, mean, std)
        log(f"train {len(HR)} samples, {C} channels, HR {hr_shape}")

    def batches(seed):
        g = torch.Generator().manual_seed(seed)
        while True:
            idx = torch.randperm(len(HR), generator=g)
            for i in range(0, len(HR) - a.bs + 1, a.bs):
                j = idx[i:i + a.bs]
                yield HR[j].float(), LR[j].float(), S.expand(len(j), -1, -1, -1)

    def train(model, kind, steps, seed):
        torch.manual_seed(seed)
        params = model.encoder.parameters() if kind == "reg" else model.velocity.parameters()
        opt = torch.optim.AdamW(params, lr=a.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
        it, t0, run = batches(seed), time.time(), 0.0
        for s in range(1, steps + 1):
            x, y, st = next(it)
            if kind == "reg":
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
            if s % 100 == 0 or s == steps:
                log(f"  [{kind}] step {s}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)")

    model = FlowDownscaler(C, 2, hr_shape, "ml", 0.0, base=a.base)
    ck = out / "regression.pt"
    if ck.exists():
        model.encoder.load_state_dict(torch.load(ck))
        log("loaded regression net")
    else:
        log("== stage 1: regression E(y)")
        train(model, "reg", a.reg_steps, 0)
        torch.save(model.encoder.state_dict(), ck)
    ck = out / "fm_mu2nu.pt"
    if ck.exists():
        model.load_state_dict(torch.load(ck))
        log("loaded flow net")
    else:
        log("== stage 2: flow matching mu_y=N(E(y), sigma_ML^2) -> nu_y")
        n0 = min(512, len(HR))
        se = 0.0
        with torch.no_grad():  # sigma0 = ML (per-channel RMS) width of the regression error, in chunks
            for i in range(0, n0, 16):
                m, _ = model.mean(LR[i:i + 16].float(), S.expand(len(LR[i:i + 16]), -1, -1, -1))
                se = se + (HR[i:i + 16].float() - m).pow(2).sum(dim=(0, 2, 3), keepdim=True)
            model.sigma0.copy_((se / (n0 * HR.shape[-2] * HR.shape[-1])).sqrt())
        train(model, "flow", a.flow_steps, 1)
        torch.save(model.state_dict(), ck)
    del HR, LR

    # ---------------------------------------------------------------- 2018 evaluation of the downscaler alone
    # (scores accumulated per batch: the full ensemble does not fit in memory for CRPS)
    hr_te = load_years(a.hr_data, [a.test_year])[0]
    lr_te = load_years(a.lr_data, [a.test_year])[0]
    idx = np.arange(0, len(hr_te), a.eval_every)
    w = M.lat_weights(st_hr["lat"])
    sd, mu = torch.from_numpy(std)[None], torch.from_numpy(mean)[None]
    kinds = ("interp", "reg", "fm")
    acc = {k: {"se": 0.0, "crps": 0.0, "var": 0.0, "pow": 0.0} for k in kinds}
    pow_truth, n_tot = 0.0, 0
    keep = np.abs(st_hr["lat"]) < 60

    def hipow(x):  # summed zonal power at k > 32 (scales absent from the 5.625° grid), per channel
        return (torch.fft.rfft(x[..., keep, :], dim=-1).abs() ** 2)[..., 33:].sum(-1).mean(-1).sum(0)

    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(idx), 8):
            j = idx[i:i + 8]
            B = len(j)
            x = torch.from_numpy(np.ascontiguousarray(hr_te[j]))
            y = (torch.from_numpy(np.ascontiguousarray(lr_te[j])) - mu) / sd
            st = S.expand(B, -1, -1, -1)
            m, u = model.mean(y, st)
            e = model.sample(y, st, steps=a.ode_steps, n=a.n_ens).view(B, a.n_ens, C, *hr_shape)
            preds = {"interp": (u * sd + mu)[:, None], "reg": (m * sd + mu)[:, None],
                     "fm": e * sd[:, None] + mu[:, None]}
            for k, v in preds.items():
                acc[k]["se"] += M.rmse(v.mean(1), x, w) ** 2 * B
                acc[k]["pow"] += hipow(v[:, 0])
                if v.shape[1] > 1:
                    acc[k]["crps"] += M.crps_ensemble(v, x, w) * B
                    acc[k]["var"] += M._wmean(v.var(1) * (a.n_ens + 1) / a.n_ens, w) * B
            pow_truth += hipow(x)
            n_tot += B
    log(f"eval sampling {time.time() - t0:.0f}s")
    res = {"channels": channels, "n": int(n_tot), "n_ens": a.n_ens}
    for k in kinds:
        r = {"rmse": (acc[k]["se"] / n_tot).sqrt().tolist(),
             "highk_power_ratio": (acc[k]["pow"] / pow_truth).tolist()}
        if k == "fm":
            r["crps"] = (acc[k]["crps"] / n_tot).tolist()
            r["ssr"] = ((acc[k]["var"] / n_tot).sqrt() / (acc[k]["se"] / n_tot).sqrt()).tolist()
        res[k] = r
    (out / "eval_2018.json").write_text(json.dumps(res))
    ci = {c: i for i, c in enumerate(channels)}
    for c in ("z500", "t850", "u850", "v500", "q700"):
        i = ci[c]
        log(f"{c:6s} " + "  ".join(f"{k}: rmse {res[k]['rmse'][i]:.4g} hk {res[k]['highk_power_ratio'][i]:.2f}"
                                   + (f" crps {res[k]['crps'][i]:.4g} ssr {res[k]['ssr'][i]:.2f}" if k == "fm" else "")
                                   for k in kinds))

if __name__ == "__main__":
    main()
