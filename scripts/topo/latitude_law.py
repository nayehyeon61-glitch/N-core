"""A Π law that knows the latitude: B_n(μ) = B_n + μ B_n⁽¹⁾ + μ² B_n⁽²⁾ with μ = sin φ (design.md §65.22 (12)).

The law of the tables is one matrix per degree, B_n[x′, ∂_λx′]: the same at all latitudes and in both hemispheres. What
the rotation of the planet couples has the sign of the Coriolis parameter f = 2Ω μ (a low is cyclonic vorticity of one
sign north and of the other south of the equator), so such a law cannot hold it. Here the law also reads the anomaly
multiplied by μ and μ², projected on the modes of the degree: in harmonics, μ Y_nm is a sum of Y_{n±1,m}, so these
blocks couple the neighbouring degrees of the same zonal wavenumber with fixed weights, the first terms of the general
law that commutes with the rotations about the axis only.

    realised  what a corrected law did inside the core: on the days of ``--other`` (the residual of the corrected
            world, a collection of some days of ``--out``) the change of the one-day forecast against the correction the
            fit meant, ΔB_n[x′, ∂_λx′] + the latitude blocks on the anomaly the first forecast carried
    check   out of sample (alternating blocks of days), per degree: how much of the in-core residual of a day, without
            its standing part and together with yesterday's residual (the warm start), is removed by one matrix on the
            anomaly the forecast carries through the day (the mean of its start and end states: what a law evaluated
            along the forecast reads), with and without the latitude blocks; the start and the end state with matrices
            of their own are the bound no law on the evolving state reaches
    fit     the correction of the law on all days → tables with the blocks added, and the world that uses them

    python -I scripts/topo/latitude_law.py check --out runs/topo/memory_15 runs/topo/memory_16 runs/topo/memory_all
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arrival_gain as ag  # noqa: E402
import residual_memory as rm  # noqa: E402

ROOT = rm.ROOT
LAT = ("mx", "mdx", "mmx", "mmdx")  # μ x′, μ ∂_λx′, μ² x′, μ² ∂_λx′: the order of the latitude blocks (PiField ``lat``)


def operators(inv):
    """In the mode basis ``inv`` [M, V], as matrices on coefficient rows (c ↦ c @ A): the multiplication by μ = sin φ,
    by μ², and the rotation ∂_λ = J(·, a² sin φ) of the mesh."""
    import torch
    from ncore.manifold import ManifoldOperators, SphereMesh

    V = inv.shape[1]
    mesh = SphereMesh.icosahedral(int(round(np.log((V - 2) / 10) / np.log(4))))
    assert mesh.n_vertices == V
    ops = ManifoldOperators(mesh)
    fwd = np.linalg.pinv(inv)
    mu = np.asarray(ops.unit_xyz[:, 2], dtype=np.float64)
    rot = ops.jacobian(torch.tensor(inv), float(mesh.radius) ** 2 * ops.unit_xyz[:, 2].double()).numpy() @ fwd
    return (inv * mu) @ fwd, (inv * mu**2) @ fwd, rot


def blocks(a):
    """The collections of ``a.out`` and what the regressions read, each [T, C, M] in the units of the tables' law
    (the anomaly of a component divided by its rms): the start state [x′, ∂_λx′], the forecast's own end state (the
    analysis of the next day minus the residual), and both multiplied by μ and μ²."""
    y, X, end, days, block, inner, deg, rows = ag.load(a.out, a.block)
    inv = np.load(os.path.join(a.out[0], "residual.npz"), allow_pickle=True)["inv"].astype(np.float64)
    mu1, mu2, rot = operators(inv)
    T, P, M = y.shape
    last = np.abs(end).sum((1, 2)) == 0  # the last day of a collection: no analysis of the next day
    xsd = np.sqrt((X**2).mean((0, 3)))[:, :, None]  # [2, P, 1]
    start = (X / xsd[None]).reshape(T, 2 * P, M)
    enddx = np.roll(X[:, 1], -1, 0)
    arr = np.concatenate([(end - y) / xsd[0], (enddx - y @ rot) / xsd[1]], 1) * (deg > 0)
    arr[last] = 0
    del X, end, enddx
    lat = lambda f: np.concatenate([f @ mu1, f @ mu2], 1).astype(np.float32)  # noqa: E731
    out = {"start": start.astype(np.float32), "arrival": arr.astype(np.float32), "lat start": lat(start), "lat arrival": lat(arr)}
    whole = ~last & ~np.concatenate([[True], last[:-1]])  # days with a yesterday and a tomorrow in their collection
    return y, out, days, block, inner, deg, rows, xsd[:, :, 0], whole


SETS = {  # name → (blocks read with a matrix per degree, blocks read with one matrix per band)
    "memory": (("memory",), ()),
    "memory + start": (("memory", "start"), ()),
    "memory + mean": (("memory", "mean"), ()),
    "memory + mean + lat": (("memory", "mean", "lat mean"), ()),
    "memory + mean + lat, μ only": (("memory", "mean", "lat1 mean"), ()),
    "memory + mean + lat by band": (("memory", "mean"), ("lat mean",)),
    "memory + start + arrival": (("memory", "start", "arrival"), ()),
    "memory + start + arrival + lat": (("memory", "start", "arrival", "lat start", "lat arrival"), ()),
}


def ridge(F, Y, lam):
    """Least squares of Y on the columns of F, each column at unit rms, with the ridge ``lam`` relative to that."""
    sc = np.sqrt((F**2).mean(0)) + 1e-30
    G = (F.T @ F) / np.outer(sc, sc) / len(F)
    return np.linalg.solve(G + lam * np.eye(len(G)), (F.T @ Y) / sc[:, None] / len(F)) / sc[:, None]


def check(a):
    yraw, B, days, block, inner, deg, rows, _, _ = blocks(a)
    T, P, M = yraw.shape
    doy = np.array([d.timetuple().tm_yday - 1 for d in days])
    y = yraw / np.sqrt((yraw**2).mean((0, 2)))[:, None]
    S = rm.season(doy)
    names = [k for k in SETS if not a.sets or k in a.sets]
    err, tot = {k: np.zeros((P, M)) for k in ["standing"] + names}, np.zeros((P, M))
    half = B["start"].shape[1]

    def feat(name, v, d, s):  # [days, modes of the degree, columns]
        if name == "memory":
            f = v[d - 1][:, :, s]
        elif name == "mean":
            f = (B["start"][d][:, :, s] + B["arrival"][d][:, :, s]) / 2
        elif name in ("lat mean", "lat1 mean"):
            f = (B["lat start"][d][:, :, s] + B["lat arrival"][d][:, :, s]) / 2
            f = f[:, :half] if name == "lat1 mean" else f
        else:
            f = B[name][d][:, :, s]
        return f.transpose(0, 2, 1).astype(np.float64)

    def design(group, v, d, s):
        F = np.concatenate([feat(w, v, d, s) for w in group], 2)
        return F.reshape(-1, F.shape[-1])

    for fold in (0, 1):
        fit, test = np.where((block % 2 == fold) & inner)[0], np.where((block % 2 != fold) & inner)[0]
        v = y - np.tensordot(S, rm.standing_fit(y, doy, np.where(block % 2 == fold)[0]), 1)
        tot += (y[test] ** 2).sum(0)
        err["standing"] += (v[test] ** 2).sum(0)
        for name in names:
            per_degree, per_band = SETS[name]
            rest = {}
            for n in range(1, int(deg.max()) + 1):
                s = deg == n
                vf, vt = (v[d][:, :, s].transpose(0, 2, 1).reshape(-1, P) for d in (fit, test))
                F = design(per_degree, v, fit, s)
                W = ridge(F, vf, a.ridge)
                rest[n] = (vf - F @ W, vt - design(per_degree, v, test, s) @ W)
            for lo, hi in ([(1, a.n_max)] if not per_band else [b for b in rm.BANDS.values()]):
                ns = [n for n in rest if lo <= n <= hi] if per_band else list(rest)
                if per_band:  # one matrix for the degrees of the band, on what the per-degree part leaves
                    F = np.concatenate([design(per_band, v, fit, deg == n) for n in ns])
                    W = ridge(F, np.concatenate([rest[n][0] for n in ns]), a.ridge)
                    del F
                for n in ns:
                    s = deg == n
                    r = rest[n][1] - (design(per_band, v, test, s) @ W if per_band else 0)
                    err[name][:, s] += (r.reshape(len(test), int(s.sum()), P) ** 2).sum(0).T
            print(f"fold {fold} {name} done", flush=True)
    groups = {"all": list(range(P)), **{k: list(range(r0, r1)) for k, (r0, r1) in rows.items()}}
    out = {}
    print(f"share of a day's in-core residual variance removed out of sample ({T} days; ridge {a.ridge})")
    print("                 " + " | ".join(["standing"] + names))
    for g, comp in groups.items():
        for b, (lo, hi) in rm.BANDS.items():
            sel = (deg >= lo) & (deg <= hi)
            out[f"{g} {b}"] = {k: float(1 - err[k][comp][:, sel].sum() / tot[comp][:, sel].sum()) for k in err}
            print(f"  {g:5s} {b:7s} " + " | ".join(f"{x:+.3f}" for x in out[f"{g} {b}"].values()))
    json.dump(out, open(a.result or os.path.join(a.out[0], "latitude_law_check.json"), "w"), indent=1)


def fit(a):
    """The correction of the law on all days. Per degree n ≤ ``--n-cut`` the residual without its standing part is
    regressed on yesterday's residual (what the warm start of the random force keeps: fitted along so that the law
    does not take it twice, and not written), on the anomaly the forecast carries through the day and, for the part
    "lat", on its latitude blocks. The matrices on the anomaly are added to the tables' law B_n (part "plain"), the
    latitude blocks are written as the law's ``lat`` (physical units, per day); "lat" without "plain" writes the
    blocks of that joint fit acting on their regressors less what a plain law of the degree holds of them (the
    regression of μ x′, μ² x′ on x′ is taken from B_n). One set of tables and one world per ``--variants`` entry
    ``tag:part+part`` and per ``--world``: the world's name with the tag appended."""
    import torch
    yraw, B, days, _, _, deg, rows, xsd, whole = blocks(a)
    T, P, M = yraw.shape
    doy = np.array([d.timetuple().tm_yday - 1 for d in days])
    ysd = np.sqrt((yraw**2).mean((0, 2)))
    y = yraw / ysd[:, None]
    v = y - np.tensordot(rm.season(doy), rm.standing_fit(y, doy, np.arange(T)), 1)
    use = np.where(whole)[0]
    xs = xsd.reshape(-1)  # [2P]: the scales of x′ and of ∂_λx′
    groups = {k: list(range(r0, r1)) for k, (r0, r1) in rows.items()}
    for variant in a.variants:
        tag, _, parts = variant.partition(":")
        parts = parts.split("+")
        if not parts or not set(parts) <= {"plain", "lat"}:
            raise SystemExit(f"a variant is tag:plain, tag:plain+lat or tag:lat, got {variant!r}")
        dB, L = np.zeros((int(deg.max()) + 1, P, 2 * P)), np.zeros((int(deg.max()) + 1, P, 4 * P))
        left = {k: np.zeros((P, M)) for k in ("memory", "law", "all")}
        tot, own, xx = np.zeros((P, M)), np.zeros((P, M)), np.zeros((P, M))
        for n in range(1, a.n_cut + 1):
            s = deg == n
            mem = v[use - 1][:, :, s].transpose(0, 2, 1).reshape(-1, P)
            mean = ((B["start"][use][:, :, s] + B["arrival"][use][:, :, s]) / 2).transpose(0, 2, 1).astype(np.float64)
            F = [mem, mean.reshape(-1, 2 * P)]
            if "lat" in parts:
                F.append(((B["lat start"][use][:, :, s] + B["lat arrival"][use][:, :, s]) / 2).transpose(0, 2, 1)
                         .astype(np.float64).reshape(-1, 4 * P))
            F = np.concatenate(F, 1)
            vf = v[use][:, :, s].transpose(0, 2, 1).reshape(-1, P)
            W = ridge(F, vf, a.ridge)
            if "lat" in parts:
                L[n] = W[3 * P:].T * ysd[:, None] / np.tile(xs, 2)[None, :]
            if "plain" in parts:
                dB[n] = W[P:3 * P].T * ysd[:, None] / xs[None, :]
                law = F[:, P:] @ W[P:]  # what the law's correction alone gives
            else:  # the latitude part alone: its blocks act on what a plain law does not hold of their regressors
                Wp = -ridge(F[:, P:3 * P], F[:, 3 * P:], a.ridge) @ W[3 * P:]  # [2P, P]
                dB[n] = Wp.T * ysd[:, None] / xs[None, :]
                law = F[:, 3 * P:] @ W[3 * P:] + F[:, P:3 * P] @ Wp
            back = lambda r: (r.reshape(len(use), int(s.sum()), P) ** 2).sum(0).T  # noqa: E731
            tot[:, s], left["memory"][:, s] = back(vf), back(vf - mem @ ridge(mem, vf, a.ridge))
            left["law"][:, s], left["all"][:, s] = back(vf - law), back(vf - F @ W)
            # the gain the correction asks of the forecast's own anomaly, component by component (per day; negative:
            # it damps what the forecast carries), in the units of the residual
            xm = mean[:, :, :P].reshape(-1, P) * (xsd[0] / ysd)[None, :]
            own[:, s] = (law * xm).reshape(len(use), int(s.sum()), P).sum(0).T
            xx[:, s] = (xm**2).reshape(len(use), int(s.sum()), P).sum(0).T
        print(f"variant {tag} ({'+'.join(parts)}), {len(use)} days, n ≤ {a.n_cut}: share of the residual variance (without its "
              f"standing part) removed in sample by memory | by the law's correction alone | by both; the gain per day the "
              f"correction asks of the forecast's own anomaly")
        for g, comp in groups.items():
            for b, (lo, hi) in rm.BANDS.items():
                sel = (deg >= lo) & (deg <= min(hi, a.n_cut))
                if sel.any():
                    sh = [1 - left[k][comp][:, sel].sum() / tot[comp][:, sel].sum() for k in left]
                    print(f"  {g:5s} {b:7s} " + " | ".join(f"{x:+.3f}" for x in sh)
                          + f" | {own[comp][:, sel].sum() / xx[comp][:, sel].sum():+.3f}")
        for path in a.world:
            js = json.loads(open(path).read().partition("=")[2])
            tables = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
            law = tables["flow"]
            if list(law.get("regressors", ("x", "dx"))) != ["x", "dx"]:
                raise SystemExit(f"the tables' law reads {law.get('regressors')}, the correction is for x, dx")
            sx, sd = np.asarray(law["sx"], dtype=np.float64), np.asarray(law["sd"], dtype=np.float64)
            k = min(len(dB), law["B"].shape[0])
            law["B"] = torch.as_tensor(law["B"]).clone()
            law["B"][:k] += torch.as_tensor(dB[:k] * sx[None, None, :] / sd[None, :, None]).to(law["B"].dtype)
            if "lat" in parts:
                law["lat"] = {"kinds": list(LAT), "B": torch.as_tensor(L[:k])}
            law["correction"] = {"collections": [os.path.abspath(o) for o in a.out], "days": int(len(use)), "parts": parts,
                                 "n_cut": a.n_cut, "ridge": a.ridge}
            name = os.path.splitext(os.path.basename(path))[0] + tag
            out = os.path.join(a.tables_dir, f"pi_{name}.pt")
            torch.save(tables, out)
            js["pi_field"]["tables"] = out
            spec = os.path.join(os.path.dirname(path), name + ".arg")
            open(spec, "w").write(f"{name}={json.dumps(js)}")
            print(f"tables → {out}\nworld → {spec}")


def realised(a):
    """Per field and band, in each component's own variance: the fraction of the meant correction the forecast's change
    holds (its projection on it), what the forecast changed besides (the rest of the change over the meant correction)
    and the variance of the new residual over the old one."""
    import torch
    yraw, B, days, _, _, deg, rows, xsd, _ = blocks(a)
    z0, z1 = (np.load(os.path.join(d, "residual.npz"), allow_pickle=True) for d in (a.out[0], a.other))
    where = {d.isoformat(): i for i, d in enumerate(days)}
    i0 = np.array([where[str(d)] for d in z1["dates"]])
    y1 = z1["y"].astype(np.float64) @ (z1["inv"].astype(np.float64) @ np.linalg.pinv(z0["inv"].astype(np.float64)))
    xs = xsd.reshape(-1)
    mean = (B["start"][i0] + B["arrival"][i0]).astype(np.float64) / 2 * xs[None, :, None]  # [days, 2P, M], physical
    lat = (B["lat start"][i0] + B["lat arrival"][i0]).astype(np.float64) / 2 * np.tile(xs, 2)[None, :, None]
    old, new = (torch.load(t, map_location="cpu", weights_only=False)["flow"] for t in a.tables)
    phys = lambda law: (np.asarray(law["sd"], dtype=np.float64)[None, :, None] * np.asarray(law["B"], dtype=np.float64)  # noqa: E731
                        / np.asarray(law["sx"], dtype=np.float64)[None, None, :])
    dB = (phys(new) - phys(old))[deg]  # [M, P, 2P]
    meant = np.einsum("mpr,trm->tpm", dB, mean)
    if new.get("lat") is not None:
        meant += np.einsum("mpr,trm->tpm", np.asarray(new["lat"]["B"], dtype=np.float64)[deg], lat)
    change = yraw[i0] - y1  # the new one-day forecast minus the old one
    sc = (yraw**2).mean((0, 2))
    out = {}
    print(f"{len(i0)} days | fraction of the meant correction in the forecast's change | the rest of the change over the "
          f"meant correction (variance) | variance of the residual, new / old")
    for f, (r0, r1) in rows.items():
        for b, (lo, hi) in rm.BANDS.items():
            s = (deg >= lo) & (deg <= hi)
            w = (1 / sc[r0:r1])[None, :, None]
            I, C, D0, D1 = (x[:, r0:r1][:, :, s] for x in (meant, change, yraw[i0], y1))
            if not (I**2).sum() > 0:
                continue
            r = float((C * I * w).sum() / (I**2 * w).sum())
            out[f"{f} {b}"] = {"realised": r, "rest": float(((C - r * I) ** 2 * w).sum() / (I**2 * w).sum()),
                               "variance ratio": float((D1**2 * w).sum() / (D0**2 * w).sum())}
            print(f"  {f:5s} {b:7s} " + " | ".join(f"{v:+.3f}" for v in out[f"{f} {b}"].values()))
    json.dump(out, open(a.result or os.path.join(a.other, "realised.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "fit", "realised"])
    ap.add_argument("--out", nargs="+", default=[os.path.join(ROOT, "runs/topo/memory_all")], help="one or more collections")
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--n-max", type=int, default=30)
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--n-cut", type=int, default=20, help="fit: the degrees the correction is made for (the smaller scales "
                    "ask for a damping of what the forecast carries, a regression to the mean: left to the random force)")
    ap.add_argument("--variants", nargs="+", default=["B:plain", "L:plain+lat"], help="fit: tag:part+part")
    ap.add_argument("--world", nargs="+", default=[os.path.join(ROOT, "runs/topo/lawJ.arg")], help="fit: the worlds to change")
    ap.add_argument("--tables-dir", default=os.path.join(ROOT, "runs/topo/memory_all"))
    ap.add_argument("--other", help="realised: the residual collection of the corrected world")
    ap.add_argument("--tables", nargs=2, metavar=("OLD", "NEW"), help="realised: the tables of the two worlds")
    a = ap.parse_args()
    {"check": check, "fit": fit, "realised": realised}[a.mode](a)


if __name__ == "__main__":
    main()
