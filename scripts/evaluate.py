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
from ncore.physics.thermo import local_ape_density, reference_theta  # noqa: E402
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
    ap.add_argument("--hybrid-variants", nargs="*", default=[],
                    help="NAME[@DIR]=JSON: also score every checkpoint (or only the one in directory DIR) with its model_kw "
                         "updated by JSON, without retraining")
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
    ck_metas = [torch.load(c, map_location="cpu")["meta"] for c in a.checkpoint]
    need_t2m = (bool(a.column_physics) or any("column_physics" in kw for _, kw in variants)
                or any("column_physics" in v for v in a.hybrid_variants)
                or any((m.get("model_kw") or {}).get("column_physics") is not None for m in ck_metas))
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

    def t_clim_of(years):  # day-of-year mean T of the training years, ±15-day running mean (the port's T_ref)
        per_day = round(24 / step_h)
        arrs = [np.asarray(np.load(os.path.join(a.data, str(y), "t.npy"), mmap_mode="r")[: 365 * per_day],
                           dtype=np.float32) for y in years]
        m = np.mean(arrs, 0)
        m = m.reshape(365, per_day, *m.shape[1:]).mean(1)  # daily
        k = 15
        pad = np.concatenate([m[-k:], m, m[:k]])
        cs = np.cumsum(pad, 0, dtype=np.float64)
        sm = (cs[2 * k:] - np.concatenate([np.zeros_like(cs[:1]), cs[: -2 * k - 1]])) / (2 * k + 1)
        return sm[:365].astype(np.float32)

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
            saturation_adjustment=satadj,
            conservation=extra.pop("conservation", tuple(a.fixers) if vertical == "sigma" else ()),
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
        if col and col.get("newtonian") and col.get("newtonian_ref") == "climatology":
            kw["t_clim"] = t_clim_of(a.q_max_years)  # training years only (2015–2017 by default)
        for init in a.core_init:
            models[f"core_{tag('sigma', init)}+v:{vname}"] = build("sigma", initialization=init, column=col, **kw)
    hvariants = [("", None)] + [(n, json.loads(js or "{}")) for n, _, js in (v.partition("=") for v in a.hybrid_variants)]
    for (path, ck), (hvname, hkw) in ((c, h) for c in cks for h in hvariants):
        meta = ck["meta"]
        vert = meta.get("vertical", "isobaric")
        clip = meta.get("input_clip") or a.physics_input_clip
        phys = ManifoldPhysics(len(lev), hidden=meta["hidden"], input_clip=clip)
        mkw = dict(meta.get("model_kw") or {})
        ckdir = os.path.basename(os.path.dirname(os.path.abspath(path)))
        if hkw is not None:
            hvname, _, only = hvname.partition("@")  # NAME@DIR: only the checkpoint in directory DIR
            if (only and only != ckdir) or {**mkw, **hkw} == mkw:
                continue
            mkw.update(hkw)
        hcol = mkw.pop("column_physics", None)
        if "conservation" in mkw:  # the checkpoint's own Noether fixers win over --fixers
            mkw["conservation"] = tuple(mkw["conservation"])
        hyb = build(vert, phys, meta, column=hcol, **mkw)
        phys.set_statics(hyb.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        name = f"hybrid_{tag(vert, meta.get('initialization', 'none'))}" + ("+satadj" if hyb.saturation_adjustment else "") + (
            f"+clip{clip:g}" if clip else "") + f"@{ckdir}" + (f"+hv:{hvname}" if hvname else "")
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
    nvalid = {n: np.zeros(a.steps) for n in names}
    # scores on the samples that every model still has finite (fair when some forecasts blow up), and the
    # per-IC z500 squared error for paired comparisons
    allsq_c = {n: {v: np.zeros((a.steps, len(lev) if v != "sp" else 1)) for v in EVARS} for n in names}
    ncommon = np.zeros(a.steps)
    z500_ic = {n: [] for n in names}
    i500 = lev.index(500) if 500 in lev else None
    spec = None
    if a.spectra_out:  # Lorenz energy cycle per Laplace–Beltrami degree n (design.md §15–16)
        ref = next(iter(models.values()))
        spec = ModalSpectrum(ref.ops)
        p_pa = np.asarray(lev, dtype=np.float64) * 100
        tr = np.asarray(t_ref_default, dtype=np.float64)
        stab = 0.2857 * tr / p_pa - np.gradient(tr, p_pa)  # s = κT̄/p − ∂T̄/∂p
        # Ea: local APE density, area mean in the n = 0 slot; W: ω variance (C = −(R/p) a b r decomposition)
        COMPS = ("K", "Krot", "I", "Z", "A", "C", "M", "Ea", "W")
        mass64 = ref.ops.mass.double()

        def local_ape(temp):  # Novak & Tailleux (2018), design.md §17
            t64 = temp.double()
            th = t64 * (1e5 / torch.as_tensor(p_pa))[:, None] ** 0.2857
            ea, y = local_ape_density(t64, p_pa, reference_theta(th, mass64))
            return ea, y

        spec_sum = {}

        spec_cnt = {}

        def finite_rows(*fs):
            ok = torch.ones(fs[0]["u"].shape[0], dtype=torch.bool)
            for f in fs:
                for v in ("u", "v", "t"):
                    ok &= torch.isfinite(f[v]).flatten(1).all(1)
            return ok

        def add_spectra(name, k, fields):
            ok = finite_rows(fields)
            fields = {v: fields[v][ok] for v in ("u", "v", "t")}
            spec_cnt.setdefault(name, np.zeros(a.steps + 1))[k] += int(ok.sum())
            u_xyz = ref.remap.vector_to_mesh(fields["u"], fields["v"])
            r = ref.ops.unit_xyz
            u_xyz = u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r
            zeta, div = ref.ops.vort_div(u_xyz)
            temp = ref.remap.scalar_to_mesh(fields["t"])
            en = spec.energetics(ref.ops, zeta, div, temp, p_pa, stab)
            en["Krot"] = spec.rotational(zeta)
            ea, _ = local_ape(temp)
            en["Ea"] = torch.zeros_like(en["K"])
            en["Ea"][..., 0] = (ea * mass64).sum(-1) / mass64.sum()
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
            ok = finite_rows(x_0, x_1, y_1)
            x_0, x_1, y_1 = ({v: f[v][ok] for v in ("u", "v", "t")} for f in (x_0, x_1, y_1))
            spec_cnt.setdefault("R_" + name, np.zeros(1))[0] += int(ok.sum())
            z0_, d0_, t0_ = mesh_fields(x_0)
            z1_, d1_, t1_ = mesh_fields(x_1)
            zy, dy, ty = mesh_fields(y_1)
            zm, dm, tm = (z0_ + z1_) / 2, (d0_ + d1_) / 2, (t0_ + t1_) / 2
            dts = step_h * 3600
            co = spec.coefficients
            gk = spec._bin((co(zm) * co((z1_ - zy) / dts) + co(dm) * co((d1_ - dy) / dts)) * spec._inv_mu)
            ga = spec._bin(co(tm - tm.mean(-1, keepdim=True)) * co((t1_ - ty) / dts)) * cA
            acc = res_sum.setdefault(name, np.zeros((3, len(lev), spec.n_max + 1)))
            acc[0] += gk.sum(0).numpy()
            acc[1] += ga.sum(0).numpy()
            # local APE generation of the missing heating, Y c_p r_T (Novak & Tailleux eq. 12), area mean in slot 0
            _, y = local_ape(tm)
            acc[2, :, 0] += (((y * 1004.0 * (t1_ - ty) / dts) * mass64).sum(-1) / mass64.sum()).sum(0).numpy()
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
                oks = {}
                for n in names:
                    ok = torch.ones(len(chunk), dtype=torch.bool)  # samples whose forecast is still finite
                    for v in EVARS:
                        ok &= torch.isfinite(preds[n][v]).flatten(1).all(1)
                    oks[n] = ok
                    nvalid[n][k - 1] += int(ok.sum())
                    for v in EVARS:
                        e = ((preds[n][v][ok] - tgt[v][ok]) ** 2 * w).mean(dim=(-1, -2)).sum(0)  # [L] or scalar
                        allsq[n][v][k - 1] += np.atleast_1d(e.numpy())
                    if i500 is not None:
                        z500_ic[n].append(((preds[n]["z"][:, i500] - tgt["z"][:, i500]) ** 2 * w).mean(dim=(-1, -2)))
                okc = torch.stack(list(oks.values())).all(0)
                ncommon[k - 1] += int(okc.sum())
                for n in names:
                    for v in EVARS:
                        e = ((preds[n][v][okc] - tgt[v][okc]) ** 2 * w).mean(dim=(-1, -2)).sum(0)
                        allsq_c[n][v][k - 1] += np.atleast_1d(e.numpy())
            cnt += len(chunk)
            print(f"{cnt}/{len(ics)} ICs  {time.time() - t0:.0f}s", flush=True)
    res = {"year": a.year, "n_ics": int(cnt), "lead_hours": [step_h * (k + 1) for k in range(a.steps)], "rmse": {}}
    res["n_valid"] = {n: nvalid[n].astype(int).tolist() for n in names}  # forecasts still finite at each lead
    for n in names:
        res["rmse"][n] = {}
        for v in EVARS:
            r = np.sqrt(allsq[n][v] / np.maximum(nvalid[n], 1)[:, None])
            if v == "sp":
                res["rmse"][n]["sp"] = r[:, 0].round(3).tolist()
                continue
            for i, p in enumerate(lev):
                res["rmse"][n][f"{v}{p}"] = r[:, i].round(5).tolist()
    res["n_common"] = ncommon.astype(int).tolist()
    res["rmse_common"] = {}
    for n in names:
        res["rmse_common"][n] = {}
        for v in EVARS:
            r = np.sqrt(allsq_c[n][v] / np.maximum(ncommon, 1)[:, None])
            if v == "sp":
                res["rmse_common"][n]["sp"] = r[:, 0].round(3).tolist()
                continue
            for i, p in enumerate(lev):
                res["rmse_common"][n][f"{v}{p}"] = r[:, i].round(5).tolist()
    if i500 is not None:  # [IC, lead] mean-square z500 error (NaN where the forecast blew up)
        res["z500_mse_per_ic"] = {n: torch.stack([torch.cat(z500_ic[n][j::a.steps]) for j in range(a.steps)], -1)
                                  .tolist() for n in names}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if spec is not None:  # mean over ICs; [lead 0..steps, component (see "components"), level, n]
        np.savez(a.spectra_out, levels=np.array(lev), lead_hours=step_h * np.arange(a.steps + 1),
                 components=np.array(COMPS), stability=stab,
                 degree=np.arange(spec.n_max + 1), radius=spec.radius,
                 **{f"E_{n}": v / np.maximum(spec_cnt[n], 1)[:, None, None, None] for n, v in spec_sum.items()},
                 **{f"R_{n}": v / max(spec_cnt["R_" + n][0], 1) for n, v in res_sum.items()})
    lead_idx = [i for i in ((0, 3, 7, 11) if step_h == 6 else (0, 2, 4, 6, 9)) if i < a.steps]
    print("RMSE (lead " + ", ".join(f"{res['lead_hours'][i]}h" for i in lead_idx) + ")")
    for key in [f"{v}{p}" for v, p in HEADLINE] + ["sp"]:
        row = "  ".join(f"{n}: " + "/".join(f"{res['rmse'][n][key][i]:.3g}" for i in lead_idx) for n in names)
        print(f"{key:<6} {row}")
    del sq


if __name__ == "__main__":
    main()
