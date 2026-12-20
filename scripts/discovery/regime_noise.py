"""Does the noise need the regimes? (design.md §62.22)

The noise structure of §62.16 is  E[e²] = S²(layer, latitude) · [β₀ + Σ_j β_j g_j(x)² / S²]: a stationary map and
amplitudes g_j of the state. With the gates of §62.21 (Gl land, Gt tropics) an amplitude can act in one regime,
dT = … + Σ_r w_r(x) g_r(x) ∘ dW_r, which is the stochastic side of the regime experts. Before anything is built in the
core this script measures, on the one-day residuals of the world that holds the equation (noise_data.py), whether the
held-out likelihood asks for it:

    stationary          the map alone
    state               + the amplitudes of --base (the best structure found without regimes)
    + regime map        + a factor on the stationary map per gate and layer band (a regime's own stationary noise)
    + gated amplitudes  + every amplitude of --base in the regime of each gate

and screens a wider pool of gated amplitudes one at a time. It also prints the calibration of every structure by
regime: the mean of e² / (modelled variance) on the held-out year, which is one where the noise has the right size.
Gains are milli-nats per point on the held-out year over the stationary map; intervals are a bootstrap over its days.

    python -I scripts/discovery/regime_noise.py --data-file runs/noise/data.pt --out runs/noise/regime_noise.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery.noise_score import TEXTBOOK, NoiseFit  # noqa: E402
from ncore.discovery.regimes import BANDS, HCLASS, band_of_layers, gates_from_static, horizontal_classes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--data", default="data/era5_5p625_daily")
ap.add_argument("--base", nargs="+", default=["Lap(Ta)", "EQ_OM", "Dl(Ta)"])
ap.add_argument("--pool", nargs="+", default=None, help="amplitudes screened with a gate (default: --base and TEXTBOOK)")
ap.add_argument("--tropics", type=float, default=25.0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--world-out", default=None,
                help="prefix: PREFIX_summary.json (the structure for noise_world.py --key REGIME / STATE) and "
                     "PREFIX_fields.pt (the regimes' stationary fields for its --fields)")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 1)))

D = torch.load(a.data_file, weights_only=False)
gates = gates_from_static(D["lat"].double().numpy(), a.data, tropics_deg=a.tropics)
NF = NoiseFit(D, gates=gates)
hcl = torch.as_tensor(horizontal_classes(D["lat"].double().numpy(), a.data, a.tropics))  # [V] in 0..3
sigma = (D["fit"]["p"].double().mean((0, 2)) / D["fit"]["p"].double().mean((0, 2)).max()).numpy()
band = torch.as_tensor(band_of_layers(sigma))  # [L] in 0..2
rng = np.random.default_rng(a.seed)
Nv = NF.z2["val"].shape[0]
idx = rng.integers(0, Nv, (a.boot, Nv))


def ci(x: torch.Tensor) -> tuple[float, float, float]:
    x = x.numpy()
    b = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def calibration(fit: dict | None) -> list[list[float]]:
    """[bands][classes]: mean of e² / variance on the held-out year (1 = the noise has the right size there)."""
    z2 = NF.z2["val"]
    v = NF.variance("val", fit) if fit else torch.full_like(z2, NF._mean(NF.z2["fit"]))
    r = (z2 / v).mean(0)  # [L, V]
    out = []
    for b in range(len(BANDS)):
        row = []
        for h in range(len(HCLASS)):
            m = (hcl == h)
            row.append(float((r[band == b][:, m] * NF.w[m]).sum() / (NF.w[m].sum() * int((band == b).sum()))))
        out.append(row)
    return out


for b in a.base:
    if b not in NF.reg and not NF.add(b):
        raise SystemExit(f"cannot evaluate {b}")
# A regime's own stationary noise, as a factor on the stationary map (the form in which a gate would multiply the Π
# field's random force): variance S² · gate in one layer band. The amplitudes of the state have one β for all layers,
# so the vertical regime has to be a gate here, unlike in the drift, whose coefficients are profiles c(σ).
statics = []
root = NF.S2.sqrt()  # [L, V]
for b, bn in enumerate(BANDS):
    lay = (band == b).double()[:, None]
    for gs in (("Gl",), ("Gt",), ("Gl", "Gt")):
        gate = torch.stack([NF.gates[g] for g in gs]).prod(0)
        name = f"S*{'*'.join(gs)}[{bn}]"
        if NF._store(name, {k: (root * lay * gate.sqrt()).expand_as(NF.z2[k]) for k in NF.sets}):
            statics.append(name)
gated = [n for n in (NF.add_gated(b, g) for b in a.base for g in G.GATES) if n]

structures = [("stationary", []), ("state", list(a.base)), ("+ regime map", a.base + statics),
              ("+ gated amplitudes", a.base + statics + gated)]
fits, gains, rows = {}, {}, []
print(f"held-out days {Nv}; base {a.base}; gates {list(gates)}; gain in milli-nats per point over the stationary map")
prev = None
for name, names in structures:
    f = NF.fit(names) if names else {"names": [], "beta0": NF._mean(NF.z2["fit"]), "beta": []}
    fits[name], gains[name] = f, NF.day_gain(f)
    m, lo, hi = ci(gains[name])
    line = f"  {name:22s} {len(names):2d} amplitudes  gain {m:7.2f} [{lo:6.2f}, {hi:6.2f}]"
    row = {"structure": name, "names": names, "gain": [m, lo, hi], "beta0": f["beta0"], "beta": f["beta"]}
    if prev is not None:
        d = ci(gains[name] - gains[prev])
        line += f"   over the one above {d[0]:+6.2f} [{d[1]:+6.2f}, {d[2]:+6.2f}]"
        row["step"] = list(d)
    print(line)
    rows.append(row)
    prev = name
f = fits["+ gated amplitudes"]
print("  β of the last structure: β₀ %.3f; " % f["beta0"] + ", ".join(f"{n} {b:.3f}" for n, b in zip(f["names"], f["beta"])))

print("\ncalibration by regime on the held-out year: mean of e² / modelled variance (1 = right size)")
cal = {}
for name, _ in structures:
    cal[name] = calibration(fits[name] if name != "stationary" else None)
    print(f"  {name}")
    for b, bn in enumerate(BANDS):
        print(f"    {bn:18s} " + "  ".join(f"{HCLASS[h]} {cal[name][b][h]:.2f}" for h in range(len(HCLASS))))
    x = np.asarray(cal[name])
    print(f"    spread of the 12 ratios (max / min): {x.max() / x.min():.2f}; rms of (ratio − 1): {np.sqrt(((x - 1) ** 2).mean()):.3f}")

pool = a.pool or list(dict.fromkeys([*a.base, *TEXTBOOK]))
start = a.base + statics
g0 = gains["+ regime map"]
screen = []
for b in pool:
    for g in G.GATES:
        n = NF.add_gated(b, g)
        if not n:
            continue
        d = ci(NF.day_gain(NF.fit(start + [n])) - g0)
        screen.append({"amplitude": n, "gain": list(d)})
        if b not in a.base:
            NF.forget(keep=set(start) | set(gated))
screen.sort(key=lambda r: -r["gain"][0])
print("\ngated amplitudes one at a time, added to state + regime map (gain over it):")
for r in screen[:10]:
    print(f"  {r['amplitude']:48s} {r['gain'][0]:+6.2f} [{r['gain'][1]:+6.2f}, {r['gain'][2]:+6.2f}]")

if a.out:
    json.dump({"base": a.base, "structures": rows, "calibration": cal, "bands": list(BANDS), "classes": list(HCLASS),
               "screen": screen}, open(a.out, "w"), indent=1)

if a.world_out:
    # The structure a world can hold: the amplitudes of the grammar (with their gates), the equation's own ω part as
    # it is (its gated form is not an expression of the grammar), and the regimes' stationary fields.
    names = [n for n in a.base + statics + gated if not (n.startswith("Mul(") and "EQ_" in n)]
    fw = NF.fit(names)
    fields, fnames = [], []
    for n, amp in zip(fw["names"], fw["amp"]):
        if n.startswith("S*"):  # std in K per day: amp · √(S² · band · gate)
            fields.append((amp * (NF.reg[n]["fit"][0].double() * NF.reg[n]["norm"] * NF.S2).sqrt()).float())
            fnames.append(n)
    os.makedirs(os.path.dirname(a.world_out) or ".", exist_ok=True)
    torch.save({"fields": torch.stack(fields) if fields else torch.zeros(0), "names": fnames}, a.world_out + "_fields.pt")
    fs = NF.fit(list(a.base))
    json.dump({"runs": {"REGIME": {"structure": fw}, "STATE": {"structure": fs}}}, open(a.world_out + "_summary.json", "w"),
              indent=1)
    rms = [round(float((f.double().square().mean(0) * NF.w).mean().sqrt()), 3) for f in fields]
    print(f"\nworld structure: gain {fw['gain_val']:.2f} milli-nats, β₀ {fw['beta0']:.3f}; regime fields (rms K/day over "
          f"their layers' sphere) " + ", ".join(f"{n} {r}" for n, r in zip(fnames, rms)))
