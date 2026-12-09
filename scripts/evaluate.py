"""Score persistence, the pure Riemannian core, and the trained hybrid on ERA5 2018 (6-hourly, 5.625°).

    python -I scripts/evaluate.py --data data/era5_5p625_6h --checkpoint runs/hybrid/checkpoint.pt \
        --out runs/hybrid/eval_2018.json

Several hybrids can be compared at once (``--checkpoint a.pt b.pt``); each checkpoint records its vertical
coordinate ("isobaric" v1 or "sigma" v2) and the matching pure core is scored too.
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
from ncore.data.era5 import VARS, ERA5Pairs  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.manifold.spectra import ModalSpectrum  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402

HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("z", 850), ("t", 500)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_6h")
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="eval.json")
    ap.add_argument("--core", nargs="*", default=[], choices=["isobaric", "sigma"],
                    help="extra pure cores to score (besides those matching the checkpoints)")
    ap.add_argument("--core-init", nargs="*", default=["none"], choices=["none", "nnmi"])
    ap.add_argument("--saturation-adjustment", action="store_true",
                    help="condense supersaturated vapour after each hybrid step (ncore.dynamics.moisture)")
    ap.add_argument("--physics-input-clip", type=float, default=None,
                    help="clamp the learned physics' normalised inputs to +-this (keeps long rollouts in range)")
    ap.add_argument("--fixers", nargs="*", default=[], choices=["mass", "dry_mass", "energy"],
                    help="Noether fixers of the σ core for every model (design.md §13)")
    ap.add_argument("--column-physics", nargs="*", default=[], metavar="NAME=JSON",
                    help="extra pure σ cores with textbook column physics (ncore.physics, design.md §14); "
                         "the surface temperature t2m of the initial date is held as a boundary condition")
    ap.add_argument("--sigma-variants", nargs="*", default=[], metavar="NAME=JSON",
                    help="extra pure σ cores with RiemannianGCM options, e.g. "
                         "'cas={\"casimir_tau_s\": 3600, \"zeta_hyper_scale\": 0.5, \"column_physics\": {...}}'")
    ap.add_argument("--spectra-out", default=None,
                    help="also accumulate the Lorenz energy cycle per Laplace–Beltrami degree (K, A, C, transfers) "
                         "of ERA5 and every model on all levels (npz)")
    ap.add_argument("--spectra-leads", type=int, nargs="*", default=None,
                    help="steps at which to accumulate the spectra (default: all; the day-1 residual always)")
    ap.add_argument("--skip-matching-cores", action="store_true",
                    help="score only the hybrids (and the --core list), not the pure cores matching the checkpoints")
    ap.add_argument("--mesh-orientation", default="default", choices=["default", "pole_vertex"],
                    help="pole_vertex: icosahedron vertex on the Earth's axis (keeps C5 ⊂ SO(2); design.md §13)")
    ap.add_argument("--q-max-years", type=int, nargs="*", default=[2015, 2016, 2017],
                    help="years whose per-level maximum of q caps the vapour with --saturation-adjustment")
    ap.add_argument("--substeps", type=int, default=None, help="IMEX sub-steps per model step for pure cores")
    ap.add_argument("--climatology-years", type=int, nargs="*", default=[],
                    help="score a day-of-year climatology from these years (±15-day window)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    variants = [(n, json.loads(js or "{}")) for n, _, js in (v.partition("=") for v in a.sigma_variants)]
    need_t2m = bool(a.column_physics) or any("column_physics" in kw for _, kw in variants)
    ds = ERA5Pairs(a.data, [a.year], horizon=a.steps, extra=("sp", "t2m") if need_t2m else ("sp",))
    ics = np.linspace(0, len(ds) - 1, a.n_ics).astype(int)
    lev = list(ds.levels)
    w = torch.tensor(np.cos(np.deg2rad(ds.lat)), dtype=torch.float32)[:, None]
    w = w / w.mean()
    t_ref_default = np.load(os.path.join(a.data, "2015", "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    statics = np.stack([(ds.orog - ds.orog.mean()) / ds.orog.std(), ds.lsm])

    step_h = ds.step_hours
    cosz_offsets = tuple(float(h) for h in range(0, 24, 6)) if step_h == 24 else (0.0,)
    default_sub = a.substeps or max(6, int(round(step_h / 1.5)))

    def q_max_of(years):  # per-level maximum of q in the given years (the stratospheric cold-trap bound)
        return np.max([np.load(os.path.join(a.data, str(y), "q.npy"), mmap_mode="r").max(axis=(0, 2, 3))
                       for y in years], axis=0)

    def build(vertical, physics=None, meta=None, initialization="none", column=None, **extra):
        meta = meta or {}
        if meta and meta.get("step_hours", 6.0) != step_h:
            raise ValueError(f"checkpoint step {meta.get('step_hours', 6.0)} h ≠ data step {step_h} h")
        # σ checkpoints written before the energy-consistent scheme carry no "vertical_scheme": legacy
        scheme = meta.get("vertical_scheme", "legacy") if meta else "sb81"
        satadj = bool(meta.get("saturation_adjustment", False) or (a.saturation_adjustment and physics is not None))
        return RiemannianGCM(
            ds.levels, ds.lat, ds.lon, step_hours=step_h, n_substeps=meta.get("substeps", default_sub),
            t_ref=np.array(meta["t_ref"]) if "t_ref" in meta else t_ref_default, physics=physics,
            vertical=vertical, orography=ds.orog if vertical == "sigma" else None,
            initialization=meta.get("initialization", initialization), vertical_scheme=scheme,
            saturation_adjustment=satadj, conservation=tuple(a.fixers) if vertical == "sigma" else (),
            q_max=(meta.get("q_max") or q_max_of(a.q_max_years)) if satadj else None,
            mesh_orientation=a.mesh_orientation, column_physics=column, lsm=ds.lsm if column is not None else None,
            **extra,
        ).eval()

    def tag(vert, init):
        fix = "".join(f"+{f}" for f in a.fixers) if vert == "sigma" else ""
        rot = "+c5" if a.mesh_orientation == "pole_vertex" else ""
        return vert + ("+nnmi" if init == "nnmi" else "") + fix + rot

    models = {}
    cks = [(c, torch.load(c, map_location="cpu")) for c in a.checkpoint]
    cores = sorted({(ck["meta"].get("vertical", "isobaric"), ck["meta"].get("initialization", "none"))
                    for _, ck in cks}) or ([] if a.core else [("isobaric", "none")])
    cores = sorted(set(cores) | {(v, i) for v in a.core for i in a.core_init})
    if a.skip_matching_cores:
        cores = sorted({(v, i) for v in a.core for i in a.core_init})
    for vert, init in cores:
        models[f"core_{tag(vert, init)}"] = build(vert, initialization=init)
    for spec in a.column_physics:
        cname, _, js = spec.partition("=")
        for init in a.core_init:
            models[f"core_{tag('sigma', init)}+col:{cname}"] = build("sigma", initialization=init,
                                                                    column=json.loads(js or "{}"))
    for vname, kw in variants:
        kw = dict(kw)
        col = kw.pop("column_physics", None)
        for init in a.core_init:
            models[f"core_{tag('sigma', init)}+v:{vname}"] = build("sigma", initialization=init, column=col, **kw)
    for path, ck in cks:
        meta = ck["meta"]
        vert = meta.get("vertical", "isobaric")
        clip = meta.get("input_clip") or a.physics_input_clip
        phys = ManifoldPhysics(len(lev), hidden=meta["hidden"], input_clip=clip)
        hyb = build(vert, phys, meta)
        phys.set_statics(hyb.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        name = f"hybrid_{tag(vert, meta.get('initialization', 'none'))}" + ("+satadj" if hyb.saturation_adjustment else "") + (
            f"+clip{clip:g}" if clip else "")
        models[name] = hyb

    EVARS_ALL = (*VARS, "sp")
    clim = None
    if a.climatology_years:  # day-of-year mean of the training years, smoothed over ±15 days
        cds = ERA5Pairs(a.data, a.climatology_years, horizon=0, extra=("sp",))
        per_day = round(24 / step_h)
        clim = {}
        for v in EVARS_ALL:
            arrs = [np.asarray(cds.arrays[y][v][: 365 * per_day], dtype=np.float64) for y in a.climatology_years]
            m = np.mean(arrs, 0)
            k = 15 * per_day
            pad = np.concatenate([m[-k:], m, m[:k]])
            cs = np.cumsum(pad, 0)
            sm = (cs[2 * k:] - np.concatenate([np.zeros_like(cs[:1]), cs[: -2 * k - 1]])) / (2 * k + 1)
            clim[v] = torch.tensor(sm[: 365 * per_day], dtype=torch.float32)
    names = ["persistence", *(["climatology"] if clim is not None else []), *models]
    sq = {n: {f"{v}{p}": np.zeros(a.steps) for v, p in HEADLINE} for n in names}
    EVARS = (*VARS, "sp")
    allsq = {n: {v: np.zeros((a.steps, len(lev) if v != "sp" else 1)) for v in EVARS} for n in names}
    spec = None
    if a.spectra_out:  # Lorenz energy cycle per Laplace–Beltrami degree n (design.md §15–16)
        ref = next(iter(models.values()))
        spec = ModalSpectrum(ref.ops)
        p_pa = np.asarray(lev, dtype=np.float64) * 100
        tr = np.asarray(t_ref_default, dtype=np.float64)
        stab = 0.2857 * tr / p_pa - np.gradient(tr, p_pa)  # s = κT̄/p − ∂T̄/∂p
        COMPS = ("K", "Krot", "I", "Z", "A", "C", "M")
        spec_sum = {}

        def add_spectra(name, k, fields):
            u_xyz = ref.remap.vector_to_mesh(fields["u"], fields["v"])
            r = ref.ops.unit_xyz
            u_xyz = u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r
            zeta, div = ref.ops.vort_div(u_xyz)
            temp = ref.remap.scalar_to_mesh(fields["t"])
            en = spec.energetics(ref.ops, zeta, div, temp, p_pa, stab)
            en["Krot"] = spec.rotational(zeta)
            en["Z"] = spec.transfer(ref.ops, zeta)[1]
            acc = spec_sum.setdefault(name, np.zeros((a.steps + 1, len(COMPS), len(lev), spec.n_max + 1)))
            for c, key in enumerate(COMPS):
                acc[k, c] += en[key].sum(0).numpy()

        def mesh_fields(f):
            u_xyz = ref.remap.vector_to_mesh(f["u"], f["v"])
            r = ref.ops.unit_xyz
            zeta, div = ref.ops.vort_div(u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r)
            return zeta.double(), div.double(), ref.remap.scalar_to_mesh(f["t"]).double()

        cA = torch.as_tensor(287.05 / (p_pa * stab))[:, None]
        res_sum = {}

        def add_residual(name, x_0, x_1, y_1):
            """Day-1 missing sources per n (B&S's 2α_n E_n and 2β_n A_n that the model lacks, design.md §16):
            the ERA5-minus-model increment r projected on the mid-day ERA5 state, dK = Σ(ζ̂ r̂_ζ + δ̂ r̂_δ)/λ,
            dA = R/(p s) Σ T̂ r̂_T (W/kg; > 0: the model lacks a source at that scale)."""
            z0_, d0_, t0_ = mesh_fields(x_0)
            z1_, d1_, t1_ = mesh_fields(x_1)
            zy, dy, ty = mesh_fields(y_1)
            zm, dm, tm = (z0_ + z1_) / 2, (d0_ + d1_) / 2, (t0_ + t1_) / 2
            dts = step_h * 3600
            co = spec.coefficients
            gk = spec._bin((co(zm) * co((z1_ - zy) / dts) + co(dm) * co((d1_ - dy) / dts)) * spec._inv_mu)
            ga = spec._bin(co(tm - tm.mean(-1, keepdim=True)) * co((t1_ - ty) / dts)) * cA
            acc = res_sum.setdefault(name, np.zeros((2, len(lev), spec.n_max + 1)))
            acc[0] += gk.sum(0).numpy()
            acc[1] += ga.sum(0).numpy()
    cnt = 0
    t0 = time.time()
    with torch.no_grad():
        for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
            b = [ds[int(i)] for i in chunk]
            seq = {v: torch.stack([s[v] for s in b]) for v in EVARS}
            times = torch.stack([s["time"] for s in b])
            x0 = {v: seq[v][:, 0] for v in EVARS}
            state = {n: x0 for n in models}
            if need_t2m:  # surface temperature of the initial date: a boundary condition of the physics
                t2m0 = torch.stack([s_["t2m"][0] for s_ in b])
                state = {n: ({**x0, "t2m": t2m0} if models[n].column is not None else x0) for n in models}
            if spec is not None and (a.spectra_leads is None or 0 in a.spectra_leads):
                add_spectra("era5", 0, x0)
            for k in range(1, a.steps + 1):
                tgt = {v: seq[v][:, k] for v in EVARS}
                preds = {"persistence": x0}
                if clim is not None:
                    tk = times[:, k].numpy()
                    doy = [min(int((t_ - ds.time_of(0)) // (step_h * 3600)) % (365 * round(24 / step_h)),
                               365 * round(24 / step_h) - 1) for t_ in tk]
                    preds["climatology"] = {v: clim[v][doy] for v in EVARS}
                for n, m in models.items():
                    out = m(state[n], {"time": times[:, k - 1], "cosz_offsets_h": cosz_offsets})
                    out.setdefault("sp", x0["sp"])  # the isobaric core does not predict sp: persistence
                    state[n] = out
                    preds[n] = out
                if spec is not None:
                    full = a.spectra_leads is None or k in a.spectra_leads
                    if full:
                        add_spectra("era5", k, tgt)
                    for n in models:
                        if full:
                            add_spectra(n, k, preds[n])
                        if k == 1:
                            add_residual(n, x0, tgt, preds[n])
                for n in names:
                    for v in EVARS:
                        e = ((preds[n][v] - tgt[v]) ** 2 * w).mean(dim=(-1, -2)).sum(0)  # [L] or scalar
                        allsq[n][v][k - 1] += np.atleast_1d(e.numpy())
            cnt += len(chunk)
            print(f"{cnt}/{len(ics)} ICs  {time.time() - t0:.0f}s", flush=True)
    res = {"year": a.year, "n_ics": int(cnt), "lead_hours": [step_h * (k + 1) for k in range(a.steps)], "rmse": {}}
    for n in names:
        res["rmse"][n] = {}
        for v in EVARS:
            r = np.sqrt(allsq[n][v] / cnt)
            if v == "sp":
                res["rmse"][n]["sp"] = r[:, 0].round(3).tolist()
                continue
            for i, p in enumerate(lev):
                res["rmse"][n][f"{v}{p}"] = r[:, i].round(5).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if spec is not None:  # mean over ICs; [lead 0..steps, component (see "components"), level, n]
        np.savez(a.spectra_out, levels=np.array(lev), lead_hours=step_h * np.arange(a.steps + 1),
                 components=np.array(COMPS), stability=stab,
                 degree=np.arange(spec.n_max + 1), radius=spec.radius,
                 **{f"E_{n}": v / cnt for n, v in spec_sum.items()},
                 **{f"R_{n}": v / cnt for n, v in res_sum.items()})
    lead_idx = [i for i in ((0, 3, 7, 11) if step_h == 6 else (0, 2, 4, 6, 9)) if i < a.steps]
    print("RMSE (lead " + ", ".join(f"{res['lead_hours'][i]}h" for i in lead_idx) + ")")
    for key in [f"{v}{p}" for v, p in HEADLINE] + ["sp"]:
        row = "  ".join(f"{n}: " + "/".join(f"{res['rmse'][n][key][i]:.3g}" for i in lead_idx) for n in names)
        print(f"{key:<6} {row}")
    del sq


if __name__ == "__main__":
    main()
