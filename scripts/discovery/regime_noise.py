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
from ncore.discovery.regimes import (BANDS, HCLASS, band_of_layers, degree_spectrum, gates_from_static,  # noqa: E402
                                     horizontal_classes, mesh_lonlat)
from ncore.device import save_host  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--base", nargs="+", default=["Lap(Ta)", "EQ_OM", "Dl(Ta)"])
ap.add_argument("--pool", nargs="+", default=None, help="amplitudes screened with a gate (default: --base and TEXTBOOK)")
ap.add_argument("--tropics", type=float, default=25.0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--patterns", default="sppt", choices=["sppt", "measured", "spectrum"],
                help="the horizontal structure of the world's noise patterns. sppt: one 1500 km pattern (the best in "
                     "the core so far); measured: the one length of the residual's mesh-neighbour correlation, by "
                     "regime (weakness 17; did less in the core than sppt); spectrum: the residual's own power per "
                     "degree, by layer band (weakness 18)")
ap.add_argument("--rho-v", default="measured", choices=["measured", "one"],
                help="the patterns' correlation between adjacent layers with --patterns measured / spectrum: the "
                     "residual's own, by regime, or one (the same pattern in all layers)")
ap.add_argument("--n-max", type=int, default=30, help="highest degree of the measured spectrum (the patterns hold 30)")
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

# The correlation structure of the residual by regime (weakness 17): how far a one-day error reaches along the mesh
# and through the layers. In the core the pattern with this one length did LESS than the 1500 km pattern (§62.22,
# weakness 18): the mesh-neighbour correlation is one number, a pattern made from it is one Gaussian spectrum, and the
# residual has more of the largest scales than that (degrees 1–5: 24 % of its variance, the pattern 14 %). So the
# residual's power per degree is measured too, and a pattern can take it as it is (--patterns spectrum).
RADIUS = 6371.0


def length_of(rho: float, r: float) -> float:
    """The Gaussian correlation length (km) that gives the correlation ``rho`` at the distance ``r``."""
    return float(r / np.sqrt(-2.0 * np.log(rho))) if 0.0 < rho < 1.0 else float("nan")


def n_c_of(length: float) -> float:
    """The pattern's n_c with that length: power exp(−2n(n+1)/(n_c(n_c+1))) ↔ length 2a/√(n_c(n_c+1))."""
    return float((-1.0 + np.sqrt(1.0 + 16.0 * RADIUS ** 2 / length ** 2)) / 2.0)


corr, spec = None, None
if "lap" in D:
    lap = D["lap"].to_dense() if D["lap"].is_sparse else D["lap"]
    adj = (lap.abs() > 0).numpy()
    np.fill_diagonal(adj, False)
    ei, ej = np.nonzero(np.triu(adj))  # the mesh's edges
    lon, lat_m = mesh_lonlat(adj.shape[0])
    xyz = np.stack([np.cos(lat_m) * np.cos(lon), np.cos(lat_m) * np.sin(lon), np.sin(lat_m)], 1)
    dist = RADIUS * np.arccos(np.clip((xyz[ei] * xyz[ej]).sum(1), -1.0, 1.0))
    z = (D["val"]["e"].double() / NF.S2.sqrt()[None]).numpy()  # [days, L, V] in units of the stationary map
    hc, bd = hcl.numpy(), band.numpy()
    num_h = np.zeros((Nv, len(BANDS), len(HCLASS)))
    den_h, num_v, den_v = np.zeros_like(num_h), np.zeros_like(num_h), np.zeros_like(num_h)
    edge_km = np.zeros((len(BANDS), len(HCLASS)))
    for b in range(len(BANDS)):
        lay = np.nonzero(bd == b)[0]
        for h in range(len(HCLASS)):
            m = (hc[ei] == h) & (hc[ej] == h)
            zi, zj = z[:, lay][:, :, ei[m]], z[:, lay][:, :, ej[m]]
            num_h[:, b, h], den_h[:, b, h] = (zi * zj).sum((1, 2)), 0.5 * (zi ** 2 + zj ** 2).sum((1, 2))
            edge_km[b, h] = dist[m].mean()
            if len(lay) > 1:
                u, v = z[:, lay[:-1]][:, :, hc == h], z[:, lay[1:]][:, :, hc == h]
                num_v[:, b, h], den_v[:, b, h] = (u * v).sum((1, 2)), 0.5 * (u ** 2 + v ** 2).sum((1, 2))

    def pooled(bs, hs):
        """ρ_h with its bootstrap over the days, the mean edge, ρ_v: pooled over the bands ``bs`` and classes ``hs``."""
        sel = np.ix_(range(Nv), bs, hs)
        n, d = num_h[sel].sum((1, 2)), den_h[sel].sum((1, 2))
        w = den_h[sel].sum(0)
        r = float((edge_km[np.ix_(bs, hs)] * w).sum() / w.sum())
        rho = float(n.sum() / d.sum())
        boot = n[idx].sum(1) / d[idx].sum(1)
        dv = den_v[sel].sum()
        rv = float(num_v[sel].sum() / dv) if dv > 0 else float("nan")
        return {"rho_h": rho, "rho_h_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                "edge_km": r, "length_km": length_of(rho, r), "n_c": n_c_of(length_of(rho, r)), "rho_v": rv}

    corr = {"by_regime": [[pooled([b], [h]) for h in range(len(HCLASS))] for b in range(len(BANDS))],
            "all": pooled(list(range(len(BANDS))), list(range(len(HCLASS))))}
    print("\ncorrelation of the residual by regime (held-out year): between mesh neighbours "
          f"({dist.mean():.0f} km), the Gaussian length it means, and between adjacent layers")
    for b, bn in enumerate(BANDS):
        for h, hn in enumerate(HCLASS):
            c = corr["by_regime"][b][h]
            print(f"  {bn:17s} {hn:19s} ρ_h {c['rho_h']:.2f} [{c['rho_h_ci'][0]:.2f}, {c['rho_h_ci'][1]:.2f}]  "
                  f"length {c['length_km']:4.0f} km (n_c {c['n_c']:4.1f})  ρ_v {c['rho_v']:.2f}")
    c = corr["all"]
    print(f"  all: ρ_h {c['rho_h']:.2f}, length {c['length_km']:.0f} km (n_c {c['n_c']:.1f}), ρ_v {c['rho_v']:.2f}; "
          f"the SPPT-like pattern of the world so far: n_c 8 = {2 * RADIUS / np.sqrt(72.0):.0f} km, ρ_v 1")

    # the residual's power per degree, in units of the stationary map, by layer band (and of all layers)
    SPEC_BANDS = ((1, 5), (6, 12), (13, 24), (25, a.n_max))
    spec = {"n_max": a.n_max, "bands": [list(e) for e in SPEC_BANDS],
            "by_band": [degree_spectrum(z[:, np.nonzero(bd == b)[0]], lon, lat_m, a.n_max).tolist()
                        for b in range(len(BANDS))],
            "all": degree_spectrum(z, lon, lat_m, a.n_max).tolist()}

    def shares(p):
        p = np.asarray(p)
        return [float(p[lo:hi + 1].sum()) for lo, hi in SPEC_BANDS] + [float(p[-1])]

    def gauss(nc):  # the shares of a pattern with the one length n_c (4n + 1 real coefficients' worth per degree)
        n = np.arange(a.n_max + 1.0)
        p = np.where(n > 0, (4 * n + 1) * np.exp(-2 * n * (n + 1) / (nc * (nc + 1.0))), 0.0)
        return shares(np.append(p / p.sum(), 0.0))

    head = "  ".join(f"n{lo}–{hi}" for lo, hi in SPEC_BANDS) + f"  n>{a.n_max}"
    print(f"\nshare of the residual's variance by degree (held-out year): {head}")
    for bn, p in zip(list(BANDS) + ["all layers"], spec["by_band"] + [spec["all"]]):
        print(f"  {bn:17s} " + "  ".join(f"{v:5.3f}" for v in shares(p)))
    print(f"  {'pattern n_c 8':17s} " + "  ".join(f"{v:5.3f}" for v in gauss(8.0)))
    print(f"  {'pattern n_c %.1f' % corr['all']['n_c']:17s} " + "  ".join(f"{v:5.3f}" for v in gauss(corr["all"]["n_c"])))
    spec["pattern_sppt"], spec["pattern_measured"] = gauss(8.0), gauss(corr["all"]["n_c"])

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
               "screen": screen, "correlation": corr, "spectrum": spec}, open(a.out, "w"), indent=1)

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
    save = {"fields": torch.stack(fields) if fields else torch.zeros(0), "names": fnames}
    patterns = None
    if a.patterns != "sppt" and corr is not None:
        # every pattern with the scale and the depth of the residual it stands for: a regime's field with its own
        # (the classes its gates open, in its layer band), the amplitudes of the state with the mean of all regimes
        CLS = {("Gl",): [2, 3], ("Gt",): [1, 3], ("Gl", "Gt"): [3]}
        per = []
        for n in fnames:  # "S*Gl*Gt[near the surface]"
            gs, bn = tuple(n[2:n.index("[")].split("*")), n[n.index("[") + 1:-1]
            per.append(pooled([BANDS.index(bn)], CLS[gs]))
        clean = lambda v, d: float(d if not np.isfinite(v) else v)  # noqa: E731
        one = a.rho_v == "one"
        save["n_c"] = [clean(c["n_c"], corr["all"]["n_c"]) for c in per]
        save["rho_v"] = [1.0 if one else min(max(clean(c["rho_v"], corr["all"]["rho_v"]), 0.0), 1.0) for c in per]
        patterns = {"n_c": corr["all"]["n_c"], "rho_v": 1.0 if one else min(max(corr["all"]["rho_v"], 0.0), 1.0)}
        if a.patterns == "spectrum":  # the power per degree of the field's layer band; no power outside the pattern
            cut = lambda p: [0.0] + [float(v) for v in p[1:a.n_max + 1]]  # noqa: E731
            save["spectrum"] = [cut(spec["by_band"][BANDS.index(n[n.index("[") + 1:-1])]) for n in fnames]
            patterns["spectrum"] = cut(spec["all"])
        print("\npatterns of the world (%s, ρ_v %s): amplitudes of the state n_c %.1f, ρ_v %.2f; fields "
              % (a.patterns, a.rho_v, patterns["n_c"], patterns["rho_v"])
              + ", ".join(f"{n} n_c {c:.1f} ρ_v {r:.2f}" for n, c, r in zip(fnames, save["n_c"], save["rho_v"])))
    save_host(save, a.world_out + "_fields.pt")
    fs = NF.fit(list(a.base))
    json.dump({"runs": {"REGIME": {"structure": fw}, "STATE": {"structure": fs}}, "patterns": patterns},
              open(a.world_out + "_summary.json", "w"), indent=1)
    rms = [round(float((f.double().square().mean(0) * NF.w).mean().sqrt()), 3) for f in fields]
    print(f"\nworld structure: gain {fw['gain_val']:.2f} milli-nats, β₀ {fw['beta0']:.3f}; regime fields (rms K/day over "
          f"their layers' sphere) " + ", ".join(f"{n} {r}" for n, r in zip(fnames, rms)))
