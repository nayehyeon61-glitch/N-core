"""Weights of the parts of the Π law's standing source, fitted through the core's own response (design.md §65.22 (12b)).

The standing source (residual_memory.py source) adds the standing part of the in-core one-day residual to the tables'
seasonal source component by component, as if the core answered a source with exactly that change. It does not: a part
is realised only partly, and the core answers with an adjustment elsewhere (the temperature source of the top layers
moves mass and worsens the upper wind; the parts are balanced pairs and cannot be dropped by hand). Here every part g
gets one weight β_g, fitted to forecasts of a year the source was not fitted on:

    parts   tables that hold one part of the added source each, and their worlds
    fit     from short law-world runs of the base world and of every part on the same dates (scripts/ito_exchange.py
            --save-fields): the standing error of the base world (mean and annual cycle over the dates), b, and the
            standing response r_g of part − base.
            With a linear response the standing error of a weighted source is b + Σ β_g r_g; β minimises its square
            summed over fields, leads and latitude bands, each divided by the base world's MSE there (so that the
            tropics, where the errors are small, count as much as the other bands). The means of two halves of the dates
            are multiplied crosswise (b of one half with r of the other, r with r likewise): the chaotic difference of
            two runs is anti-correlated with the error of the same date, and a fit on the same dates would give a part
            without any systematic response the weight 1/2 (the mean of two realisations has the smaller error).
    apply   tables whose source holds the whole added source → the weighted one, src + Σ (β_g − 1) added_g

    python -I scripts/topo/source_weights.py parts --standing S.pt --base B.pt --world runs/topo/lawJ.arg --name lawS
    python -I scripts/topo/source_weights.py fit --runs DIR [DIR ...] --base-world law --name lawS --whole lawJ \
        --fields z500 t850 u250 q700 sp --leads 1 2 3 --out weights.json
    python -I scripts/topo/source_weights.py apply --weights weights.json --standing S.pt --base B.pt --tag w \
        --worlds runs/topo/lawJ.arg runs/topo/cmap2J.arg
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os

import numpy as np

GROUPS = ("ztop:0-5", "zlow:5-13", "ttop:13-18", "tlow:18-26", "lnps:26-27")  # rows of the 27 components (13 ζ, 13 T, ln pₛ)


def groups_of(specs) -> dict:
    out = {}
    for s in specs:
        name, _, rng = s.partition(":")
        lo, _, hi = rng.partition("-")
        out[name] = (int(lo), int(hi))
    return out


def read_world(path: str):
    name, _, js = open(path).read().partition("=")
    return name.strip(), json.loads(js)


def added_source(standing: dict, base: dict):
    """What the standing source added to the seasonal source, [3, 27, V] (mean, cos, sin of the year)."""
    return standing["src"].double() - base["src"].double()


def parts(a) -> None:
    import torch

    st = torch.load(a.standing, map_location="cpu", weights_only=False)
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    add = added_source(st, base)
    _, js = read_world(a.world)
    for g, (lo, hi) in groups_of(a.groups).items():
        t = dict(st)
        src = base["src"].double().clone()
        src[:, lo:hi] += add[:, lo:hi]
        t["src"] = src.to(st["src"].dtype)
        tables = os.path.join(a.out_dir, f"pi_{a.name}_{g}.pt")
        torch.save(t, tables)
        j = copy.deepcopy(js)
        j["pi_field"]["tables"] = tables
        spec = os.path.join(a.spec_dir, f"{a.name}_{g}.arg")
        open(spec, "w").write(f"{a.name}_{g}={json.dumps(j)}")
        print(f"{g:5s} rows {lo}–{hi - 1}: rms of the added source {float(add[:, lo:hi].pow(2).mean().sqrt()):.4g} → {spec}")


def load_runs(dirs, worlds):
    """Member-mean fields [N, D, C, H, W] of the worlds and the truth, from run directories on the same dates."""
    dates, out, truth = None, {}, None
    for d in dirs:
        meta = json.load(open(os.path.join(d, "result.json")))["meta"]
        if dates is not None and meta["dates"] != dates:
            raise SystemExit(f"{d}: other dates than the first run")
        dates = meta["dates"]
        if truth is None:
            truth = np.load(os.path.join(d, "truth.fields.npy")).astype(np.float64)
        for w in worlds:
            p = os.path.join(d, f"{w}.fields.npy")
            if w not in out and os.path.exists(p):
                out[w] = np.load(p).astype(np.float64).mean(1)
    missing = [w for w in worlds if w not in out]
    if missing:
        raise SystemExit(f"no fields of {missing} in {dirs}")
    return dates, out, truth


def fit(a) -> None:
    names = [n for n in groups_of(a.groups)]
    worlds = [a.base_world] + [f"{a.name}_{g}" for g in names] + ([a.whole] if a.whole else [])
    dates, F, truth = load_runs(a.runs, worlds)
    base = F[a.base_world]
    N, D, C, H, W = base.shape
    if C != len(a.fields):
        raise SystemExit(f"{C} saved channels but {len(a.fields)} --fields")
    lat = np.linspace(-90 + 90 / H, 90 - 90 / H, H)[::-1]
    cosl = np.cos(np.deg2rad(lat))
    edges = [0.0] + list(a.bands) + [90.0]
    masks = [(np.abs(lat) >= lo) & (np.abs(lat) < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    wb = np.stack([cosl * m / (cosl * m).mean() for m in masks] + [cosl / cosl.mean()])[:, :, None]  # bands, then the globe
    bnames = [f"{lo:g}-{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])]
    e0 = base - truth
    mse0 = np.stack([(e0**2 * w).mean((0, -2, -1)) for w in wb])  # [B + 1, D, C]
    R = np.stack([F[f"{a.name}_{g}"] - base for g in names])  # [G, N, D, C, H, W]
    G, B = len(names), len(masks)
    leads = [L - 1 for L in a.leads if L <= D]

    def ip(x, y):  # area-weighted product per band (last: the globe), as a share of the base world's MSE there, [B + 1, D, C]
        return np.stack([(x * y * w).mean((-2, -1)) for w in wb]) / mse0

    doy = np.array([dt.date.fromisoformat(str(d)[:10]).timetuple().tm_yday - 1 for d in dates])
    ph = 2 * np.pi * doy / 365.25
    S = np.stack([np.ones(N), np.cos(ph), np.sin(ph)], 1)[:, : 1 if a.mean_only else 3]  # the standing part: mean and annual cycle
    yw = np.array([1.0, 0.5, 0.5])[: S.shape[1]]  # ⟨x, y⟩ over the year of two standing fields = x0 y0 + (x1 y1 + x2 y2) / 2

    def standing(x, idx):  # coefficients [K, ...] of the standing part of x [n, ...] on the dates idx
        return np.tensordot(np.linalg.pinv(S[idx]), x[idx], 1)

    def sp(x, y):  # product of two standing fields [K, D, C, H, W] → [B + 1, D, C]
        return sum(yw[k] * ip(x[k], y[k]) for k in range(len(yw)))

    def normal(ia, ib):
        """Cross-half normal equations per band, lead and field: A [B + 1, D, C, G, G], b [B + 1, D, C, G]."""
        ba, bb = standing(e0, ia), standing(e0, ib)
        ra, rb = [standing(R[g], ia) for g in range(G)], [standing(R[g], ib) for g in range(G)]
        A = np.zeros((B + 1, D, C, G, G))
        b = np.zeros((B + 1, D, C, G))
        for g in range(G):
            b[..., g] = -0.5 * (sp(ba, rb[g]) + sp(bb, ra[g]))
            for h in range(G):
                A[..., g, h] = 0.5 * (sp(ra[g], rb[h]) + sp(rb[g], ra[h]))
        return A, b

    def solve(A, b):  # every band, lead and field counts alike
        As, bs = A[:B][:, leads].sum((0, 1, 2)), b[:B][:, leads].sum((0, 1, 2))
        As = 0.5 * (As + As.T)
        return np.linalg.solve(As + a.ridge * np.diag(np.diag(As)), bs + a.ridge * np.diag(As))  # the ridge pulls to 1

    ia, ib = np.arange(0, N, 2), np.arange(1, N, 2)
    A, b = normal(ia, ib)
    beta = solve(A, b)
    rng = np.random.default_rng(0)
    boot = np.array([solve(*normal(rng.choice(ia, len(ia)), rng.choice(ib, len(ib)))) for _ in range(a.boot)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    As = A[:B][:, leads].sum((0, 1, 2))
    As = 0.5 * (As + As.T)
    bs = b[:B][:, leads].sum((0, 1, 2))
    print(f"{N} dates of {dates[0][:4]}, leads {[L + 1 for L in leads]}, fields {a.fields}, bands {bnames} | Gram eigenvalues "
          f"{np.round(np.linalg.eigvalsh(As), 4).tolist()}")
    print("weights (1 = the source as it is; 90 % interval of a bootstrap over the dates of each half):")
    for g, n in enumerate(names):
        print(f"  {n:5s} {beta[g]:+.2f}  [{lo[g]:+.2f}, {hi[g]:+.2f}]   own response² {As[g, g]:.4f}  alone best {bs[g] / As[g, g]:+.2f}")

    def predicted(bt):  # change of the MSE as a share of the base MSE, [B + 1, D, C]: the systematic part only
        return np.einsum("g,xdcgh,h->xdc", bt, A, bt) - 2 * np.einsum("xdcg,g->xdc", b, bt)

    one = np.ones(G)
    p1, pb = predicted(one), predicted(beta)
    print("predicted change of the MSE by the systematic response, % of the base world's MSE (source as it is → weighted)")
    for x, bn in enumerate(bnames + ["globe"]):
        for c, f in enumerate(a.fields):
            print(f"  {bn:6s} {f:5s} " + " | ".join(f"d{L + 1} {100 * p1[x, L, c]:+5.1f} → {100 * pb[x, L, c]:+5.1f}" for L in range(D)))
    out = {"dates": dates, "leads": [L + 1 for L in leads], "fields": a.fields, "groups": groups_of(a.groups),
           "bands": bnames + ["globe"], "beta": {n: float(beta[g]) for g, n in enumerate(names)},
           "interval": {n: [float(lo[g]), float(hi[g])] for g, n in enumerate(names)},
           "predicted_all_one": p1.tolist(), "predicted": pb.tolist(), "ridge": a.ridge}
    if a.whole:  # is the response linear? the whole source against the sum of its parts, date by date
        rw, rs = F[a.whole] - base, R.sum(0)  # [N, D, C, H, W]
        dot = lambda x, y: (x * y * wb[-1]).mean((0, -2, -1))  # noqa: E731
        cor, rat = dot(rw, rs) / np.sqrt(dot(rw, rw) * dot(rs, rs)), np.sqrt(dot(rs, rs) / dot(rw, rw))
        print("whole source against the sum of the parts (response of every date, globe): pattern correlation / rms ratio")
        for c, f in enumerate(a.fields):
            print(f"  {f:5s} " + " | ".join(f"d{L + 1} {cor[L, c]:.2f} / {rat[L, c]:.2f}" for L in range(D)))
        out["whole"] = {"correlation": cor.tolist(), "rms_ratio": rat.tolist()}
    # what the fit does not see: the measured change of the MSE by a part less its systematic share
    meas = {n: np.stack([((F[f"{a.name}_{n}"] - truth) ** 2 * w).mean((0, -2, -1)) for w in wb]) / mse0 - 1 for n in names}
    if a.whole:
        meas["whole"] = np.stack([((F[a.whole] - truth) ** 2 * w).mean((0, -2, -1)) for w in wb]) / mse0 - 1
    print("measured change of the MSE, % of the base world's (globe; all of it) | of it not in the standing response")
    for n, m in meas.items():
        sysm = p1 if n == "whole" else predicted(np.eye(G)[names.index(n)])
        for c, f in enumerate(a.fields):
            print(f"  {n:5s} {f:5s} " + " | ".join(f"d{L + 1} {100 * m[-1, L, c]:+5.1f} | {100 * (m[-1, L, c] - sysm[-1, L, c]):+5.1f}" for L in range(D)))
    out["measured"] = {n: m.tolist() for n, m in meas.items()}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print("→", a.out)


def apply(a) -> None:
    import torch

    wj = json.load(open(a.weights))
    st = torch.load(a.standing, map_location="cpu", weights_only=False)
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    add = added_source(st, base)
    for path in a.worlds:
        name, js = read_world(path)
        t = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
        src = t["src"].double().clone()
        if float((src - st["src"].double()).abs().max()) > 1e-6 * float(add.abs().max()):
            raise SystemExit(f"{path}: its tables do not hold the whole added source")
        for g, (lo, hi) in wj["groups"].items():
            src[:, lo:hi] += (wj["beta"][g] - 1.0) * add[:, lo:hi]
        t["src"] = src.to(t["src"].dtype)
        t["src_weights"] = {"beta": wj["beta"], "groups": wj["groups"], "weights": a.weights}
        tables = os.path.join(a.out_dir, f"pi_{name}{a.tag}.pt")
        torch.save(t, tables)
        js["pi_field"]["tables"] = tables
        spec = os.path.join(a.spec_dir, f"{name}{a.tag}.arg")
        open(spec, "w").write(f"{name}{a.tag}={json.dumps(js)}")
        print(f"{name} → {spec} ({tables})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("parts", "fit", "apply"))
    ap.add_argument("--standing", help="tables with the whole standing source added")
    ap.add_argument("--base", help="the tables before the standing source was added")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), metavar="NAME:LO-HI", help="rows of the 27 components")
    ap.add_argument("--world", help="parts: the world spec to copy (its tables are replaced)")
    ap.add_argument("--name", default="lawS", help="prefix of the part worlds")
    ap.add_argument("--out-dir", default="runs/topo/memory_all")
    ap.add_argument("--spec-dir", default="runs/topo")
    ap.add_argument("--runs", nargs="+", help="fit: run directories of scripts/ito_exchange.py --save-fields")
    ap.add_argument("--base-world", default="law")
    ap.add_argument("--whole", default=None, help="fit: the world with the whole source, for the linearity check")
    ap.add_argument("--fields", nargs="+", default=["z500", "t850", "u250", "q700", "sp"], help="the saved channels, in order")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--bands", type=float, nargs="*", default=[30.0, 60.0], help="fit: inner edges of the |latitude| bands")
    ap.add_argument("--mean-only", action="store_true", help="fit: the date mean alone, without the annual cycle")
    ap.add_argument("--ridge", type=float, default=0.0, help="fit: pull the weights to 1 (share of the own response²)")
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", default=None, help="fit: the weights as json")
    ap.add_argument("--weights", help="apply: the json of fit")
    ap.add_argument("--worlds", nargs="+", help="apply: world specs whose tables hold the whole added source")
    ap.add_argument("--tag", default="w", help="apply: suffix of the new worlds and tables")
    a = ap.parse_args()
    {"parts": parts, "fit": fit, "apply": apply}[a.mode](a)


if __name__ == "__main__":
    main()
