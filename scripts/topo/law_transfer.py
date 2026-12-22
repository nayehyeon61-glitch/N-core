"""Does the creation–annihilation law belong to the atmosphere or to one core? (design.md §65.17)

The "day" form of the law of a core c (pi_field_fit.py) is the regression of its one-day residual on the state,
d_c = x(t+1) − F_c(x(t)) = J_c + B_c φ(x′) + y_c with φ = (x′, ∂_λx′) the same for every core. So B_c = L − L_c: the
one-day linear law L of ERA5 itself minus that of the core. Laws of several cores exist (docs/results/pifield):

    encode   ERA5 days → balanced mesh states (the regressors, one mesh for all cores) → OUT/era5_states.pt
    compare  1. the parts of each core's law as energy sources of the ERA5 states (W/m²): annihilation, stimulated creation
             2. how alike the increments B_c φ of two cores are, and the share of core b's residual variance explained
                by the law of core a instead of its own (1 − E|d_b − J_a − B_a φ|² / E|d_b|², in the energy metric)
             3. the law L of ERA5 alone, fitted on two separate halves of the years: is it the same law, and what do its
                parts supply; the core's own law is L − B_c

    python -I scripts/topo/law_transfer.py encode  --out runs/topo/law
    python -I scripts/topo/law_transfer.py compare --out runs/topo/law --laws v6 v6r v6d v6do
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.dirname(os.path.abspath(__file__))]
from ncore.stochastic.kahler import kahler_parts  # noqa: E402
from ncore.stochastic.pifield import fit_operator, season_basis  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30), "all": (1, 30)}
FIELDS = {"zeta": slice(0, 13), "temp": slice(13, 26), "lnps": slice(26, 27)}
DAY = 86400.0
TABLES = os.path.join(ROOT, "docs/results/pifield")


def core_model(data):
    from ncore.forecast import CORE_E2, Forecaster
    kw = json.loads(json.dumps(CORE_E2))
    world = json.load(open(os.path.join(ROOT, "docs/results/pifield/world_v6do.json")))
    world.pop("energy_exchange")  # the states are read, not forecast
    kw.update(world)
    fc = Forecaster(data, {"base": "core:" + json.dumps(kw)})
    return fc, fc.models["base"]


@torch.no_grad()
def encode(a):
    from ncore.stochastic.pifield import PiField
    from pi_field_fit import day_of_year
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 1)))
    os.makedirs(a.out, exist_ok=True)
    fc, model = core_model(a.data)
    path = os.path.join(a.out, "era5_states.pt")
    if not os.path.exists(path):
        view = getattr(model.core, "vertex_view", None)
        days = []
        for y in a.years:  # pairs of consecutive days every 2·stride days
            n = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
            days += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(n - 1) if i % (2 * a.stride) < 2]
        X, T = [], []
        for i in range(0, len(days), a.batch):
            x0, t0 = fc.initial_state([d.isoformat() for d in days[i:i + a.batch]])
            s = model.balance(model.encode(x0))
            X.append(PiField.pack(view(s) if view is not None else s).float())
            T.append(t0)
            if i % (10 * a.batch) == 0:
                print(f"{i + a.batch}/{len(days)}", flush=True)
        torch.save({"X": torch.cat(X), "t": torch.cat(T), "days": [d.isoformat() for d in days]}, path)
    d = torch.load(path, weights_only=False)
    bs = Basis(model.core)
    ref = table(a.reference)
    out = {"days": d["days"], "doy": day_of_year(d["t"]), "deg": bs.deg, "h": bs.h, "area": bs.law.area,
           "phi": bs.regressors(d["X"], day_of_year(d["t"]), ref["xbar"]).float(), "J": {}}
    for f in sorted(os.listdir(TABLES)):  # the seasonal source of every law with the same 27 components, in modes
        if f.endswith(".pt") and f.startswith("pi_field"):
            t = table(f[len("pi_field_"):-3] if f != "pi_field.pt" else "")
            if t["src"].shape[1] == bs.P:
                out["J"][f[:-3]] = t["src"].double() @ bs.law.fwd
    torch.save(out, os.path.join(a.out, "modes.pt"))
    print("modes", tuple(out["phi"].shape), list(out["J"]), flush=True)


def table(name):
    f = name if name.endswith(".pt") else os.path.join(TABLES, f"pi_field_{name}.pt" if name else "pi_field.pt")
    return torch.load(f, weights_only=False, map_location="cpu")


class Basis:
    """The modes of the mesh by degree, the energy metric and the regressors of a set of states."""

    def __init__(self, core, n_max=30):
        from pi_field_fit import Law
        self.law = Law(core, n_max)
        self.deg, self.n_max, self.P = self.law.deg, n_max, self.law.P
        from ncore.stochastic.kahler import energy_weights
        self.h = torch.stack([torch.ones(self.P, dtype=torch.float64)]
                             + [energy_weights(core, self.law.rows, n).sqrt() for n in range(1, n_max + 1)])  # [N+1, P]

    def regressors(self, X, doy, xbar):
        """φ = (x′, ∂_λx′) in mode space [T, 2P, M], physical units."""
        from pi_field_fit import seasonal
        xa = X - seasonal(xbar, doy).to(X)
        return self.law.modes(self.law.pieces(xa, ("x", "dx")), torch.ones(2 * self.P)).double()

    def energy(self, c):
        """½ Σ W c² of mode fields [T, P, M] → [T, P, N+1] in J/m²."""
        out = torch.zeros(c.shape[0], self.P, self.n_max + 1, dtype=torch.float64)
        return out.index_add_(2, self.deg, 0.5 * (c * self.h[self.deg].T) ** 2) / self.law.area


def physical(tab):
    """The regression matrices of a table in physical units per day, [N+1, P, 2P], and Q, Q_residual [N+1, P, P]."""
    sx, sd = tab["sx"].double(), tab["sd"].double()
    B = sd[None, :, None] * tab["B"].double() / sx[None, None, :]
    B[0] = 0
    return B, tab["Q"].double() * sd[:, None] * sd[None], tab["Q_residual"].double() * sd[:, None] * sd[None]


def parts_work(B, phi, deg, h, area):
    """W/m² that each Kähler part of the law gives to the anomalies φ, per degree (sum over the 27 components)."""
    P, N = h.shape[1], h.shape[0] - 1
    out = {}
    for n in range(1, N + 1):
        f = phi[:, :, deg == n]
        C = torch.einsum("tam,tcm->ac", f[:, :P], f) / f.shape[0]  # ⟨x φᵀ⟩ summed over the modes of the degree
        for k, K in kahler_parts(B[n], ("x", "dx"), h[n]).items():
            out.setdefault(k, torch.zeros(N + 1, dtype=torch.float64))[n] = (h[n][:, None] ** 2 * K * C).sum() / area / DAY
    out["net"] = sum(out.values())
    return out


def increments(B, phi, deg):
    """B_n φ of every mode, [T, P, M]."""
    out = torch.zeros(phi.shape[0], B.shape[1], phi.shape[2], dtype=torch.float64)
    for n in range(1, B.shape[0]):
        out[:, :, deg == n] = torch.einsum("pr,trm->tpm", B[n], phi[:, :, deg == n])
    return out


def bands_of(v):
    return {b: float(v[lo:hi + 1].sum()) for b, (lo, hi) in BANDS.items()}


def own_law(phi, pairs, deg, area, n_max, ridge):
    """The one-day law of ERA5 itself: x′(t+1) − x′(t) = L_n φ(x′(t)) + noise on the given day pairs, per day."""
    P = phi.shape[1] // 2
    x, d = phi[pairs], phi[pairs + 1][:, :P] - phi[pairs][:, :P]
    sx, sd = (x.square().sum(-1).mean(0) / area).sqrt(), (d.square().sum(-1).mean(0) / area).sqrt()
    B, Q, _ = fit_operator(x / sx[None, :, None], d / sd[None, :, None], deg, n_max, ridge)
    return sd[None, :, None] * B / sx[None, None, :]


def compare(a):
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 1)))
    m = torch.load(os.path.join(a.out, "modes.pt"), weights_only=False)
    phi, deg, h, area = m["phi"].double(), m["deg"], m["h"], m["area"]
    N, P = h.shape[0] - 1, h.shape[1]
    year = np.array([int(x[:4]) for x in m["days"]])
    test = torch.as_tensor(np.flatnonzero(year == a.test_year))
    W = (h[deg].T) ** 2  # [P, M]
    inband = {b: (deg >= lo) & (deg <= hi) for b, (lo, hi) in BANDS.items()}
    rows = {**FIELDS, "energy": slice(0, P)}
    out = {"days": int(len(test)), "parts": {}, "alike": {}, "transfer": {}}

    laws, J, trQ = {}, {}, {}
    S = season_basis(m["doy"][test])
    for c in a.laws:
        B, _, Qr = physical(table(c)["day"])
        laws[c], J[c] = B, torch.einsum("ts,spm->tpm", S, m["J"][f"pi_field_{c}"])
        J[c][:, :, deg == 0] = 0
        trQ[c] = W * torch.stack([Qr[n].diagonal() for n in range(N + 1)])[deg].T  # [P, M] of the unexplained residual
        w = parts_work(B, phi[test], deg, h, area)
        out["parts"][c] = {k: bands_of(v) for k, v in w.items()}
    inc = {c: increments(B, phi[test], deg) for c, B in laws.items()}
    ip = lambda x, y, b, r: float((W[r][:, inband[b]] * (x * y).mean(0)[r][:, inband[b]]).sum())  # noqa: E731

    print("1. work of the parts of the one-day law on the ERA5 states (W/m²)")
    show = ("annihilation", "stimulated", "odd", "net")
    for c, w in out["parts"].items():
        print(f"  {c:6s} " + " | ".join(f"{b}: " + " ".join(f"{w[k][b]:+.2f}" for k in show) for b in BANDS), flush=True)
    print("2. likeness of the corrections of two cores on the same states (correlation in the energy metric)")
    for i, c in enumerate(a.laws):
        for e in a.laws[i + 1:]:
            r = {}
            for what, x in (("state part", inc), ("source J", J)):
                r[what] = {b: ip(x[c], x[e], b, rows["energy"]) / (ip(x[c], x[c], b, rows["energy"])
                                                                 * ip(x[e], x[e], b, rows["energy"])) ** 0.5 for b in BANDS}
                print(f"  {c:6s}{e:6s} {what:10s} " + " ".join(f"{b} {v:+.2f}" for b, v in r[what].items()), flush=True)
            out["alike"][f"{c}-{e}"] = r
    print("3. share of the one-day residual of a core (rows) explained by the law of a core (columns), J + state part")
    for f, r in rows.items():
        for c in a.laws:
            q = float(trQ[c][r][:, inband["all"]].sum())
            tot = ip(J[c] + inc[c], J[c] + inc[c], "all", r) + q
            line = {}
            for e in a.laws:
                line[e] = {"J": 1 - (ip(J[c] + inc[c] - J[e], J[c] + inc[c] - J[e], "all", r) + q) / tot,
                           "J+state": 1 - (ip(J[c] + inc[c] - J[e] - inc[e], J[c] + inc[c] - J[e] - inc[e], "all", r) + q) / tot}
            out["transfer"].setdefault(f, {})[c] = line
            print(f"  {f:6s} {c:6s} " + " | ".join(f"{e} J {v['J']:+.2f} J+state {v['J+state']:+.2f}" for e, v in line.items()),
                  flush=True)

    print("4. the one-day law of ERA5 itself")
    day = [dt.date.fromisoformat(x) for x in m["days"]]
    pairs = torch.as_tensor([i for i in range(len(day) - 1) if (day[i + 1] - day[i]).days == 1 and i % 2 == 0])
    py = year[pairs.numpy()]
    halves = {"2015-16": pairs[torch.as_tensor(py <= 2016)], "2017-18": pairs[torch.as_tensor(py >= 2017)]}
    L = {k: own_law(phi, v, deg, area, N, a.ridge) for k, v in halves.items()}
    L["all"] = own_law(phi, pairs, deg, area, N, a.ridge)
    out["era5"] = {"pairs": {k: len(v) for k, v in halves.items()}, "parts": {}, "explained": {}}
    for k, B in L.items():
        w = parts_work(B, phi[pairs], deg, h, area)
        out["era5"]["parts"][k] = {q: bands_of(v) for q, v in w.items()}
        print(f"  ERA5 {k:8s} " + " | ".join(f"{b}: " + " ".join(f"{bands_of(w[q])[b]:+.2f}" for q in show) for b in BANDS))
    for k, o in (("2015-16", "2017-18"), ("2017-18", "2015-16")):
        x = phi[halves[o]]
        d = phi[halves[o] + 1][:, :P] - x[:, :P]
        p, q = increments(L[k], x, deg), increments(L[o], x, deg)
        r = {b: {"explained": 1 - ip(d - p, d - p, b, rows["energy"]) / ip(d, d, b, rows["energy"]),
                 "alike": ip(p, q, b, rows["energy"]) / (ip(p, p, b, rows["energy"]) * ip(q, q, b, rows["energy"])) ** 0.5}
             for b in BANDS}
        out["era5"]["explained"][f"{k} on {o}"] = r
        print(f"  law of {k} on {o}: " + " | ".join(f"{b} explains {v['explained']:.2f}, like its own law {v['alike']:.2f}"
                                                   for b, v in r.items()), flush=True)
    print("5. the core's own one-day law = ERA5's − Π (W/m²)")
    for c, B in laws.items():
        w = parts_work(L["all"] - B, phi[pairs], deg, h, area)
        out["era5"]["parts"][f"core {c}"] = {q: bands_of(v) for q, v in w.items()}
        print(f"  {c:6s} " + " | ".join(f"{b}: " + " ".join(f"{bands_of(w[q])[b]:+.2f}" for q in show) for b in BANDS), flush=True)
    json.dump(out, open(os.path.join(a.out, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("encode", "compare"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--out", default="runs/topo/law")
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reference", default="v6do", help="the law whose seasonal mean state defines the anomalies")
    ap.add_argument("--test-year", type=int, default=2018)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--laws", nargs="+", default=["v6", "v6r", "v6d", "v6dk", "v6do"])
    args = ap.parse_args()
    {"encode": encode, "compare": compare}[args.what](args)
