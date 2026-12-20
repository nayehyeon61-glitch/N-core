"""The same world on the CPU and on the GPU (design.md §64): one or more days of a few start dates, the time of each and
the largest differences of the outputs. Run once on a new machine before the long stages.

    python -I scripts/gpu_check.py --days 1 --dates 2018-01-05 2018-07-05
    python -I scripts/gpu_check.py --world ensemble     # the 780-level ensemble world (Itô exchange + Π noise)

What to expect: differences of the order of float64 rounding grown by one day of a chaotic flow, far below 1e-3 of
each channel's spread ("verdict: OK"); more than that, or NaN on one side only, is a port bug to report with the log.
With noise (``--world ensemble``) the members draw the same numbers on both devices (ncore/stochastic/rng.py), so the
same holds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ncore.discovery.pi_target import IPINN, r0_world  # noqa: E402
from ncore.forecast import Forecaster  # noqa: E402


def world(kind: str) -> dict:
    if kind == "r0":
        return r0_world()
    w = json.load(open(f"{IPINN}/v6do_world_ipinn8cap.json"))  # the 780-level record: Itô exchange + Π noise
    w.pop("warm_start", None)
    w["pi_field"].update(tables=f"{IPINN}/v6do_ipinn8_pi_s200.pt", transfer=f"{IPINN}/v6do_ipinn8cap_h_s200.pt")
    return w


def run(device: str, spec: dict, dates, days: int, data: str, ensemble: bool):
    torch.manual_seed(0)
    t = time.time()
    fc = Forecaster(data, {"w": "core:" + json.dumps(spec)}, device=device)
    built = time.time() - t
    x0, t0 = fc.initial_state(dates)
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    out = fc.run(x0, t0, days, ensemble=ensemble)["w"]  # [N, D, C, H, W]
    if device == "cuda":
        torch.cuda.synchronize()
    return out, built, time.time() - t, fc.failed["w"], fc.channel_names() if hasattr(fc, "channel_names") else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--world", default="r0", choices=["r0", "ensemble"])
    p.add_argument("--dates", nargs="+", default=["2018-01-05", "2018-07-05"])
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--out", default=None, help="JSON report")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: torch.cuda.is_available() is False")
    spec = world(a.world)
    res = {}
    for dev in ("cpu", "cuda"):
        out, built, secs, failed, names = run(dev, spec, a.dates, a.days, a.data, a.world == "ensemble")
        res[dev] = out
        print(f"{dev}: built in {built:.0f} s, {a.days} day(s) × {len(a.dates)} dates in {secs:.1f} s, "
              f"failed {failed}", flush=True)
        if dev == "cuda":
            print(f"cuda peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    c, g = res["cpu"].astype(np.float64), res["cuda"].astype(np.float64)
    only = int((np.isfinite(c) != np.isfinite(g)).sum())
    d = np.where(np.isfinite(c) & np.isfinite(g), np.abs(c - g), 0.0)
    sd = np.nanstd(c, axis=(0, 1, 3, 4)) + 1e-30  # per channel
    rel = d.max(axis=(0, 1, 3, 4)) / sd  # largest difference per channel in units of the channel's spread
    order = np.argsort(rel)[::-1][:8]
    report = {"world": a.world, "dates": a.dates, "days": a.days, "finite_on_one_side_only": only,
              "max_rel_diff": float(rel.max()),
              "worst_channels": [{"channel": int(k), "name": names[k] if names else None,
                                  "max_abs_diff": float(d.max(axis=(0, 1, 3, 4))[k]), "channel_std": float(sd[k]),
                                  "rel": float(rel[k])} for k in order]}
    print(f"NaN on one side only: {only};  largest difference / channel spread: {rel.max():.2e}")
    for w in report["worst_channels"]:
        print(f"  channel {w['channel']:3d} {w['name'] or '':>8s}  max |cpu − cuda| {w['max_abs_diff']:.3e}  "
              f"(spread {w['channel_std']:.3e}, ratio {w['rel']:.2e})")
    print("verdict:", "OK" if only == 0 and rel.max() < 1e-3 else "LOOK AT THIS (report it with the log)")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
