"""The measure of dW through its one-day integral (design.md §59, Itô isometry).

The random force of a world is meant to make the members' one-day spread match the one-day error of their mean. What
the core realises of the force over the day is E|∫₀ᵀ Φ(T,t) B dW|² = ∫₀ᵀ |Φ(T,t) B|² dt (Itô isometry): the core
filters it as it filters the deterministic forcing (§57). So the noise is learned the way the forcing was: run the
world's own one-day ensemble, compare per degree and row the realised spread S with the error E of the ensemble mean,
and invert. For a calibrated M-member ensemble E = (1 + 1/M) S; the spread grows as the square of the gain while the
response is linear, so the gain that calibrates the day is g = (E / ((1 + 1/M) S))^½ (times the gain already in use).

    python -I scripts/ftc/dw_isometry.py --world runs/ftc/v6do_world.json --out runs/ftc/dw_v6do \
        --years 2017 --stride 8 --offset 3 --members 4

Writes sums.pt (per degree and row: E, S, count; split in two halves for a cross-check), gain.pt ({"gain" [N+1, P]})
and summary.json (per field and band: spread/error ratio and the implied gain).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ncore.forecast import Forecaster  # noqa: E402
from ncore.stochastic.pifield import PiField  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--world", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--years", type=int, nargs="+", default=[2017])
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--offset", type=int, default=3)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--noise-gain", default=None, help="a gain already in use (the result multiplies it)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pi-noise", type=float, default=None, help="override the Π noise (0: the Itô kicks alone)")
    p.add_argument("--no-ito", action="store_true", help="drop the Itô energy exchange (the Π noise alone)")
    p.add_argument("--warm", action="store_true", help="start the Π random force warm (as the 10-day runs do)")
    p.add_argument("--truth", default="raw", choices=["raw", "balanced"],
                   help="the next day's truth: encoded ERA5 (raw) or its projection on the core's slow manifold by "
                        "the forecast's own initialisation (balanced; design.md §59.8)")
    p.add_argument("--independent", action="store_true",
                   help="treat the members as independent (E = (1 + 1/M) S); by default they are centred over their "
                        "initial state, as every world centres its random forces (PiField._z, the exchange's kicks): "
                        "then the mean carries no noise and E = (M − 1)/M · S (design.md §59.11)")
    p.add_argument("--max-gain", type=float, default=2.5)
    p.add_argument("--min-gain", type=float, default=0.4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = json.load(open(a.world))
    M = a.members
    kw["pi_field"] = {**kw["pi_field"], "members": M}
    if a.noise_gain:
        kw["pi_field"]["noise_gain"] = a.noise_gain
    if kw.get("energy_exchange") is not None:
        kw["energy_exchange"] = {**kw["energy_exchange"], "members": M}
    warm = bool(kw.pop("warm_start", False)) or a.warm
    if a.pi_noise is not None:
        kw["pi_field"]["noise"] = a.pi_noise
    if a.no_ito:
        kw.pop("energy_exchange", None)
    fc = Forecaster(a.data, {"w": "core:" + json.dumps(kw)})
    model = fc.models["w"]
    core = model.core
    pi: PiField = core.pi
    view = getattr(core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    fwd = pi.fwd.double()
    deg = pi.deg.long()
    N = int(deg.max()) + 1
    days = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.years for i in range(a.offset, 364, a.stride)]
    if a.limit:
        days = days[:a.limit]
    acc = {k: torch.zeros(2, N, pi.P, dtype=torch.float64) for k in ("E", "S", "D")}
    cnt = torch.zeros(2, N, dtype=torch.float64)
    ones = torch.ones(deg.shape[0], dtype=torch.float64)
    t_start = time.time()
    for i, d in enumerate(days):
        x0, t0 = fc.initial_state([d.isoformat()])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat()])
        xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}
        tm = t0.repeat_interleave(M, 0)
        if model.exchange is not None:
            model.exchange.generator = torch.Generator().manual_seed(a.seed * 100003 + i)
        pi.generator = torch.Generator().manual_seed(a.seed * 100003 + i + 7)
        pi.reset()
        if warm or pi.momentum:
            fc.pi_warm_start(x0, t0, members=M, random_force=warm)
        with torch.no_grad():
            model(xm, {"time": tm, "cosz_offsets_h": fc.cosz})
            X = pack(model._last[1]).double() @ fwd  # [M, P, K]
            st1, st0 = model.encode(x1), model.encode(x0)
            if a.truth == "balanced":  # the same slow-manifold projection the forecast starts from
                st1, st0 = model.balance(st1), model.balance(st0)
            T = pack(st1).double() @ fwd  # [1, P, K]
            X0 = pack(st0).double() @ fwd
        if not torch.isfinite(X).all():
            log(f"{d}: not finite, skipped")
            continue
        mean = X.mean(0)
        h = i % 2
        acc["E"][h].index_add_(0, deg, (T[0] - mean).square().T)
        acc["S"][h].index_add_(0, deg, X.var(0, unbiased=True).T)
        acc["D"][h].index_add_(0, deg, (T[0] - X0[0]).square().T)
        cnt[h].index_add_(0, deg, ones)
        if (i + 1) % 4 == 0 or i + 1 == len(days):
            log(f"{i + 1}/{len(days)} days ({time.time() - t_start:.0f} s)")
            torch.save({"acc": acc, "count": cnt, "days": [x.isoformat() for x in days[:i + 1]], "members": M,
                        "world": a.world, "noise_gain": a.noise_gain}, os.path.join(a.out, "sums.pt"))
    E, S = acc["E"].sum(0), acc["S"].sum(0)
    fM = (1 + 1 / M) if a.independent else (M - 1) / M  # E = fM · S for a calibrated ensemble
    raw = (E / (fM * S.clamp_min(1e-300))).sqrt()
    # a smooth gain over degree (window ±1) so that single modes do not set it
    sm = raw.clone()
    for n in range(1, N):
        lo, hi = max(1, n - 1), min(N - 1, n + 1)
        sm[n] = ((E[lo:hi + 1].sum(0)) / (fM * S[lo:hi + 1].sum(0).clamp_min(1e-300))).sqrt()
    gain = sm.clamp(a.min_gain, a.max_gain)
    gain[0] = 1.0
    if a.noise_gain:
        g0 = torch.load(a.noise_gain, weights_only=False)
        g0 = torch.as_tensor(g0["gain"] if isinstance(g0, dict) else g0).double()
        gain = (gain * g0[:N]).clamp(a.min_gain, a.max_gain)
    torch.save({"gain": gain, "from": "dw_isometry", "members": M, "world": a.world, "days": len(days)},
               os.path.join(a.out, "gain.pt"))
    summ = {}
    for f, r in pi.rows.items():
        for b, (lo, hi) in BANDS.items():
            e = E[lo:hi + 1, r].sum()
            s = S[lo:hi + 1, r].sum()
            halves = [float((acc["S"][hh, lo:hi + 1, r].sum() * fM / acc["E"][hh, lo:hi + 1, r].sum()).sqrt())
                      for hh in range(2)]
            # spread/error as a ratio of standard deviations (before 12-18 this key held the variance ratio with
            # the independent-member factor 1 + 1/M; design.md §59.11)
            summ[f"{f} {b}"] = {"std_ratio": round(float((fM * s / e).sqrt()), 3),
                                "var_ratio": round(float(fM * s / e), 3),
                                "halves": [round(x, 3) for x in halves],
                                "gain": round(float((e / (fM * s)).sqrt()), 3),
                                "error/D": round(float(e / acc["D"][:, lo:hi + 1, r].sum()), 3)}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for k, v in summ.items():
        log(f"{k}: {v}")
    log("done")


if __name__ == "__main__":
    main()
