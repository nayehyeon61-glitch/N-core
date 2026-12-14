"""T → ω causality: interventions on the core (Pearl 2009) and the QG ω equation as the structural reference.

design.md §24. Two parts.

``static``: the structural relation. For daily-mean states (ERA5 with its own ω, or saved forecast members with ω
from continuity) solve the diabatic quasi-geostrophic ω equation on the mesh,

    (σ₀(p) Δ_M + f₀² ∂²/∂p²) ω = F_ζ + F_T + F_Q,
    F_ζ = f ∂/∂p [V_ψ·∇(ζ + f)],   F_T = (R/p) Δ_M [V_ψ·∇T],   F_Q = −(R/p) Δ_M Q₁    (Q₁ in K/s)

(Hoskins et al. 1978; Holton ch. 6; Δ_M the Laplace–Beltrami operator, solved per eigenmode with ω = 0 at p = 0 and
below the lowest level), and regress the actual ω on ω_QG in mid-latitude bands and scale bands. ERA5 says how much of
ω the dry (F_ζ + F_T) and diabatic (F_Q) forcings explain in the real atmosphere; a model whose ω follows its own
QG ω with a smaller slope loses the T → Φ → δ → ω transmission, a model whose ω_QG is small has weak forcing.

``do``: the intervention. From the same initial states run the world with do(T := T + εP) and do(T := T − εP), P a
synoptic (n 6–12) temperature pattern in the free troposphere, and measure the response of ω at 1.5, 6 and 24 h
against the QG response of the same perturbed states (the structural equation evaluated on the intervened system).
With a condensation field in the world the total effect is split into the natural direct effect (condensation held at
the value it takes without the intervention) and the natural indirect effect (no intervention on T, condensation set
to the value it takes with it), Pearl (2009) eqs. 4.11 and 4.14, computed by recording and replaying the mediator.

    python -I scripts/omega_causal.py static --era5 2018 --out runs/omega/era5_2018.json
    python -I scripts/omega_causal.py static --members runs/heat/members/core6.npy --out runs/omega/core6.json
    python -I scripts/omega_causal.py do --world core6det='core:{...}' --out runs/omega/do.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ncore.dynamics.primitive import KAPPA, OMEGA, R_DRY  # noqa: E402
from ncore.forecast import CORE_E2, Forecaster  # noqa: E402
from ncore.stochastic.pifield import degrees  # noqa: E402

DATA = "/home/user/data/era5_5p625_daily"
LEV = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000], float)
F0 = 2 * OMEGA * np.sin(np.deg2rad(45.0))
REGIONS = {"N mid": (30.0, 65.0), "S mid": (-65.0, -30.0)}
SCALES = {"n6-12": (6, 12), "n13-24": (13, 24), "n6-24": (6, 24)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- the QG ω equation on the mesh
class QG:
    """Diabatic QG ω equation on the icosahedral mesh, per Laplace–Beltrami eigenmode and column."""

    def __init__(self, core, mesh_lat_rad, p_pa, p_bot):
        self.core = core
        self.p = torch.as_tensor(p_pa, dtype=torch.float64)
        self.fwd, self.inv = core.hm_fwd.double(), core.hm_inv.double()
        self.mu = core.hm_mu.double()
        self.deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
        lat = torch.as_tensor(np.asarray(mesh_lat_rad), dtype=torch.float64)
        self.lat_deg = torch.rad2deg(lat)
        s = torch.sin(lat)
        # f in the vorticity forcing keeps its sign, bounded away from the equator (QG is evaluated at 30–65°)
        sgn = torch.where(s >= 0, 1.0, -1.0).double()
        self.f_loc = 2 * OMEGA * torch.where(s.abs() < np.sin(np.deg2rad(25.0)), sgn * np.sin(np.deg2rad(25.0)), s)
        self.f_full = core.f.double()
        self.area = core.ops.mass.double()
        L = len(p_pa)
        P = np.concatenate([[0.0], np.asarray(p_pa, float), [float(p_bot)]])
        D2 = np.zeros((L, L))
        for k in range(L):
            hm, hp = P[k + 1] - P[k], P[k + 2] - P[k + 1]
            c = 2.0 / (hm + hp)
            if k > 0:
                D2[k, k - 1] = c / hm
            D2[k, k] = -c * (1 / hm + 1 / hp)
            if k < L - 1:
                D2[k, k + 1] = c / hp
        self.D2 = torch.as_tensor(D2)

    def ddp(self, x):
        """∂x/∂p at the levels (centred, one-sided at the ends), x [..., L, V]."""
        return torch.as_tensor(np.gradient(x.numpy(), self.p.numpy(), axis=-2))

    def sigma0(self, t):
        """σ₀(p) = −(R T̄/p) ∂ ln θ̄/∂p from the mid-latitude area-mean temperature [B, L] (clipped positive)."""
        m = (self.lat_deg.abs() >= 30) & (self.lat_deg.abs() <= 65)
        w = self.area * m
        tb = (t * w).sum(-1) / w.sum()  # [B, L]
        lnth = torch.log(tb) + KAPPA * torch.log(1e5 / self.p)
        dlnth = torch.as_tensor(np.gradient(lnth.numpy(), self.p.numpy(), axis=-1))
        return (-(R_DRY * tb / self.p) * dlnth).clamp_min(1e-8)

    def forcing(self, zeta, temp, q1=None):
        """F_ζ + F_T (dry) and F_Q [B, L, V] from ζ, T (and Q₁ in K/s) on the levels."""
        o = self.core.ops
        zeta, temp = zeta.double(), temp.double()
        psi = o.inverse_laplacian(zeta.float()).double()
        adv_eta = o.jacobian(psi.float(), (zeta + self.f_full).float()).double()  # V_ψ·∇(ζ + f)
        adv_t = o.jacobian(psi.float(), temp.float()).double()  # V_ψ·∇T
        p = self.p[:, None]
        f_dry = self.f_loc * self.ddp(adv_eta) + (R_DRY / p) * o.laplacian(adv_t.float()).double()
        f_q = None if q1 is None else -(R_DRY / p) * o.laplacian(q1.float()).double()
        return f_dry, f_q

    def solve(self, F, sig0):
        """ω [B, L, V] of (σ₀ Δ + f₀² ∂pp) ω = F; σ₀ [B, L]."""
        Fh = torch.einsum("blv,vm->bml", F.double(), self.fwd)  # [B, M, L]
        A = (-self.mu[None, :, None, None] * torch.diag_embed(sig0)[:, None]
             + F0**2 * self.D2[None, None])  # [B, M, L, L]
        wh = torch.linalg.solve(A, Fh.unsqueeze(-1)).squeeze(-1)  # [B, M, L]
        return torch.einsum("bml,mv->blv", wh, self.inv)

    def band(self, x, scale):
        lo, hi = SCALES[scale]
        sel = ((self.deg >= lo) & (self.deg <= hi)).double()
        return torch.einsum("...v,vm,m,mw->...w", x.double(), self.fwd, sel, self.inv)

    def region_weight(self, region):
        lo, hi = REGIONS[region]
        return self.area * ((self.lat_deg >= lo) & (self.lat_deg <= hi))


def stats_pairs(qg, w_true, w_qg, w_parts, levels_mask, out_prefix, acc):
    """Accumulate the sums of the regressions of ω on ω_QG per region and scale band."""
    for reg in REGIONS:
        wr = qg.region_weight(reg)
        for sc in SCALES:
            a = qg.band(w_true, sc)[:, levels_mask]
            for name, b in [("qg", w_qg)] + list(w_parts.items()):
                bb = qg.band(b, sc)[:, levels_mask]
                key = f"{out_prefix}|{reg}|{sc}|{name}"
                s = acc.setdefault(key, np.zeros(3))
                s += [float((a * bb * wr).sum()), float((bb * bb * wr).sum()), float((a * a * wr).sum())]


def summarise_pairs(acc):
    out = {}
    for k, (ab, bb, aa) in acc.items():
        out[k] = {"slope": ab / bb, "corr": ab / np.sqrt(aa * bb), "rms_ratio": np.sqrt(bb / aa),
                  "explained": 1 - (aa - 2 * ab + bb) / aa}
    return out


# --------------------------------------------------------------------------- static: ERA5 and forecast members
def season(d):
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(d.month, "SON")


def mesh_world(data):
    fc = Forecaster(data, {"w": "core:" + json.dumps({**CORE_E2, "structure_preserving": True, "conservation": []})})
    return fc, fc.models["w"]


def to_mesh(model, f):
    """Grid fields of heat_flow.fields → mesh tensors: ζ, T, Q₁, ω, each [N, L, V]."""
    r = model.remap
    u, v = torch.as_tensor(f["u"]).float(), torch.as_tensor(f["v"]).float()
    N, L = u.shape[:2]
    uu = r.vector_to_mesh(u.reshape(N * L, *u.shape[2:]), v.reshape(N * L, *v.shape[2:]))
    rr = model.core.ops.unit_xyz
    zeta, _ = model.core.ops.vort_div(uu - (uu * rr).sum(-1, keepdim=True) * rr)
    sc = lambda x: r.scalar_to_mesh(torch.as_tensor(x).float().reshape(N * L, *x.shape[2:])).reshape(N, L, -1)  # noqa
    return zeta.reshape(N, L, -1), sc(f["t"]), sc(f["q1"]), sc(f["w"])


def run_static(a):
    import heat_flow as hf

    fc, model = mesh_world(a.data)
    qg = QG(model.core, model.mesh.lat, LEV * 100.0, 1037.5e2)
    lv = torch.as_tensor((LEV >= 300) & (LEV <= 850))
    acc = {}
    amp = {}

    # synoptic baroclinic conversion C = −(R/p) Σ ω̂ T̂ over degrees 8–14 (all m), 300–700 hPa, split into ω amplitude a,
    # T amplitude b and their cospectral correlation r (design.md §18.1), per lead pair of the members (label 0: ERA5)
    deg = qg.deg
    sel8 = (deg >= 8) & (deg <= 14)
    fwd8 = qg.fwd[:, sel8]
    lc = (LEV >= 300) & (LEV <= 700)
    conv = {}
    ivs = {}

    def add_conv(w, t, labels):
        wh = torch.einsum("nlv,vm->nlm", w.double(), fwd8)[:, lc]
        th = torch.einsum("nlv,vm->nlm", t.double(), fwd8)[:, lc]
        for lab in np.unique(labels):
            k = torch.as_tensor(labels == lab)
            c = conv.setdefault(int(lab), np.zeros((4, int(lc.sum()))))
            c[0] += (wh[k] ** 2).sum((0, 2)).numpy()
            c[1] += (th[k] ** 2).sum((0, 2)).numpy()
            c[2] += (wh[k] * th[k]).sum((0, 2)).numpy()
            c[3] += int(k.sum())

    def add(x0, x1, w_true_grid=None, labels=None, seasons=None):
        f = hf.fields(x0, x1)
        zeta, t, q1, w_cont = to_mesh(model, f)
        add_conv(w_cont, t, np.zeros(len(x0), int) if labels is None else labels)
        f_dry, f_q = qg.forcing(zeta, t, q1)
        sig0 = qg.sigma0(t.double())
        w_dry = qg.solve(f_dry, sig0)
        w_q = qg.solve(f_q, sig0)
        parts = {"dry": w_dry, "diabatic": w_q}
        stats_pairs(qg, w_cont, w_dry + w_q, parts, lv, "w_cont", acc)
        # ω→Q feedback gain λ (fraction of the adiabatic cooling S_p ω given back by heating Q₁). On closed-loop data
        # the least-squares slope of Q₁ on S_p ω mixes the feedback with the heating that drives ω (and with the ω
        # error that sits in both, Q₁ being a budget residual); the dry QG ω is an instrument (Ljung §7.6, 7G.3):
        # driven by the dynamics, not by today's heating.  λ_IV = −⟨Q₁ z⟩/⟨S_p ω z⟩, z = S_p ω_dry (∂T/∂t = … + S_p ω + Q₁,
        # so λ > 0 when rising air (S_p ω < 0) is heated)
        sp_ = (sig0 * qg.p / R_DRY)[..., None]
        xs, zs, ys = qg.band(sp_ * w_cont, "n6-12")[:, lv], qg.band(sp_ * w_dry, "n6-12")[:, lv], qg.band(q1, "n6-12")[:, lv]
        for reg in REGIONS:
            wr = qg.region_weight(reg)
            g = ivs.setdefault(reg, np.zeros(4))
            g += [float((ys * zs * wr).sum()), float((xs * zs * wr).sum()), float((ys * xs * wr).sum()),
                  float((xs * xs * wr).sum())]
            # environments (Peters, Janzing & Schölkopf §7.1.6): a causal mechanism keeps its parameter when the
            # distribution of its cause changes, so λ is also estimated per season and hemisphere
            for sea in ([] if seasons is None else sorted(set(seasons))):
                k = torch.as_tensor(np.asarray(seasons) == sea)
                g = ivs.setdefault(f"{reg}|{sea}", np.zeros(4))
                g += [float((ys[k] * zs[k] * wr).sum()), float((xs[k] * zs[k] * wr).sum()),
                      float((ys[k] * xs[k] * wr).sum()), float((xs[k] * xs[k] * wr).sum())]
        if w_true_grid is not None:
            # with the analysed ω: Q₁ = Q + S_p (ω − ω_cont), so the continuity-ω error leaves the budget residual
            wt_ = model.remap.scalar_to_mesh(torch.as_tensor(w_true_grid).float().reshape(-1, *w_true_grid.shape[-2:]))
            wt_ = wt_.reshape(w_cont.shape).double()
            xt = qg.band(sp_ * wt_, "n6-12")[:, lv]
            yt = qg.band(q1.double() + sp_ * (w_cont.double() - wt_), "n6-12")[:, lv]
            for reg in REGIONS:
                wr = qg.region_weight(reg)
                g = ivs.setdefault(reg + " (analysed ω)", np.zeros(4))
                g += [float((yt * zs * wr).sum()), float((xt * zs * wr).sum()), float((yt * xt * wr).sum()),
                      float((xt * xt * wr).sum())]
                for sea in ([] if seasons is None else sorted(set(seasons))):
                    k = torch.as_tensor(np.asarray(seasons) == sea)
                    g = ivs.setdefault(f"{reg}|{sea} (analysed ω)", np.zeros(4))
                    g += [float((yt[k] * zs[k] * wr).sum()), float((xt[k] * zs[k] * wr).sum()),
                          float((yt[k] * xt[k] * wr).sum()), float((xt[k] * xt[k] * wr).sum())]
        if w_true_grid is not None:
            wt = model.remap.scalar_to_mesh(torch.as_tensor(w_true_grid).float().reshape(-1, *w_true_grid.shape[-2:]))
            wt = wt.reshape(w_cont.shape)
            stats_pairs(qg, wt, w_dry + w_q, parts, lv, "w_true", acc)
            stats_pairs(qg, wt, w_cont, {}, lv, "w_true_vs_cont", acc)
        for reg in REGIONS:
            wr = qg.region_weight(reg)
            for nm, x in (("w_cont", w_cont), ("w_dry", w_dry), ("w_diabatic", w_q), ("F_T_rms", None)):
                if x is None:
                    continue
                xb = qg.band(x, "n6-12")[:, lv]
                s = amp.setdefault(f"{nm}|{reg}", np.zeros(2))
                s += [float((xb * xb * wr).sum()), float(wr.sum() * xb.shape[0] * xb.shape[1])]

    if a.era5:
        y = a.era5
        arrs = {v: np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r") for v in ("u", "v", "t", "z", "q", "sp")}
        w = np.load(os.path.join(a.data, str(y), "w.npy"), mmap_mode="r")
        days = list(range(0, 364, a.stride))
        for i in range(0, len(days), a.batch):
            dd = days[i:i + a.batch]
            stack = lambda j: np.stack([np.concatenate([arrs[v][d] for v in ("u", "v", "t", "z", "q")]  # noqa: E731
                                                       + [arrs["sp"][d][None]]) for d in j])
            x0, x1 = stack(dd), stack([d + 1 for d in dd])
            wt = 0.5 * (np.stack([w[d] for d in dd]) + np.stack([w[d + 1] for d in dd]))
            add(x0, x1, wt, seasons=[season(dt.date(y, 1, 1) + dt.timedelta(days=d)) for d in dd])
            log(f"era5 {y}: {i + len(dd)}/{len(days)}")
    else:
        mem = np.load(a.members, mmap_mode="r")  # [N, M, D, 66, 32, 64] (heat_flow layout)
        tpath = os.path.join(os.path.dirname(os.path.abspath(a.members)), "times.npy")
        ic_dates = ([dt.datetime.fromtimestamp(float(t), tz=dt.timezone.utc).date() for t in np.load(tpath)]
                    if os.path.exists(tpath) else None)
        for i in range(mem.shape[0]):
            x = np.asarray(mem[i], np.float32)[:, ::a.lead_stride]
            labels = np.tile(np.arange(1, x.shape[1]) * a.lead_stride, x.shape[0])  # lead of the pair's first day
            sea = None if ic_dates is None or len(ic_dates) <= i else [season(ic_dates[i])] * len(labels)
            add(x[:, :-1].reshape(-1, *x.shape[2:]), x[:, 1:].reshape(-1, *x.shape[2:]), labels=labels, seasons=sea)
            log(f"members {os.path.basename(a.members)}: {i + 1}/{mem.shape[0]}")
    p_lc = LEV[lc] * 100.0
    conversion = {}
    for lab, (aa, bb, ab, nn) in sorted(conv.items()):
        n = int(nn[0])
        conversion[str(lab)] = {"a": float(np.sqrt(aa.sum() / n)), "b": float(np.sqrt(bb.sum() / n)),
                                "r": float(ab.sum() / np.sqrt(aa.sum() * bb.sum())),
                                "C": float((-R_DRY / p_lc * ab / n).mean()), "n": n}
    out = {"pairs": summarise_pairs(acc), "rms": {k: float(np.sqrt(s / n)) for k, (s, n) in amp.items()},
           "conversion_n8_14": conversion,
           "feedback_lambda_n6_12": {reg: {"iv": -yz / xz, "ols": -yx / xx} for reg, (yz, xz, yx, xx) in ivs.items()},
           "source": a.era5 or a.members}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    log("saved", a.out)


# --------------------------------------------------------------------------- do: interventions in the core
def capture_core(core, keep):
    """Record the state after the dynamics of every sub-step (1-based indices in ``keep``)."""
    store = {"k": 0, "states": {}}
    names = [n for n in ("step_imex_mass", "step_imex", "step_midpoint") if hasattr(core, n)]
    origs = {n: getattr(core, n) for n in names}

    def wrap(fn):
        def inner(s, *args, **kw):
            out = fn(s, *args, **kw)
            store["k"] += 1
            if store["k"] in keep:
                store["states"][store["k"]] = out
            return out
        return inner

    for n in names:
        setattr(core, n, wrap(origs[n]))
    return store


def run_do(a):
    worlds = dict(w.split("=", 1) for w in a.world)
    fc = Forecaster(a.data, worlds)
    days = np.linspace(0, 354, 48).astype(int)[:: a.ic_stride][: a.n_ics]
    dates = [(dt.date(2018, 1, 1) + dt.timedelta(days=int(d))).isoformat() for d in days]
    pat_dates = [(dt.date(2018, 1, 1) + dt.timedelta(days=int((d + 30) % 360))).isoformat() for d in days]
    x0, ts = fc.initial_state(dates)
    xp, _ = fc.initial_state(pat_dates)
    keep = [1, 4, 16]
    res = {"dates": dates, "eps_K": a.eps, "keep_substeps": keep, "worlds": {}}
    for name, spec in worlds.items():
        model = fc.models[name]
        core = model.core
        qg = QG(core, model.mesh.lat, core.sigma.double().numpy() * 1e5, 1e5)
        sig_np = core.sigma.double().numpy()
        lv = torch.as_tensor((sig_np >= 0.3) & (sig_np <= 0.85))
        # the intervention pattern: synoptic band of another day's temperature eddies, free troposphere, 1 K rms at 30–65°
        with torch.no_grad():
            tp = model.encode(xp).temp.double()
        tp = qg.band(tp, "n6-12")
        wv = torch.zeros(len(sig_np), dtype=torch.float64)
        wv[(sig_np >= 0.3) & (sig_np <= 0.85)] = 1.0
        wv[(sig_np >= 0.2) & (sig_np < 0.3)] = 0.5
        wv[(sig_np > 0.85) & (sig_np <= 0.93)] = 0.5
        mid = (qg.lat_deg.abs() >= 30) & (qg.lat_deg.abs() <= 65)
        w_mid = qg.area * mid
        rms = ((tp[:, lv] ** 2 * w_mid).sum((-1, -2)) / (w_mid.sum() * int(lv.sum()))).sqrt()
        # extratropical taper (QG is the reference there): 0 equatorward of 20° and poleward of 80°, 1 within 30–70°
        al = qg.lat_deg.abs()
        taper = ((al - 20) / 10).clamp(0, 1) * ((80 - al) / 10).clamp(0, 1)
        P = (tp / rms[:, None, None]) * wv[None, :, None] * taper  # [B, L, V], ~1 K rms in the mid-latitude troposphere
        # balanced intervention: the same temperature with its geostrophic (thermal-wind) vorticity, so that the
        # intervention moves the state along the slow manifold (do on potential vorticity, not a gravity-wave kick)
        if a.balanced:
            dphi = R_DRY * torch.einsum("kj,bjv->bkv", core.Hm.double(), P)
            Pz = core.ops.laplacian((dphi / qg.f_loc).float()).double() * taper
        else:
            Pz = torch.zeros_like(P)
        cond = getattr(model, "condensation", None)
        orig_encode = model.encode

        def run(sign, mode="free", tape=None):
            def enc(x):
                s = orig_encode(x)
                return type(s)(s.zeta + (sign * a.eps * Pz).to(s.zeta.dtype), s.div,
                               s.temp + (sign * a.eps * P).to(s.temp.dtype), s.q, s.lnps)
            model.encode = enc
            if getattr(model, "pi", None) is not None:
                model.pi.reset()
            if cond is not None:
                cond.start(mode, tape)
                cond.reset()
            store = capture_core(core, keep)
            try:
                with torch.no_grad():
                    model(x0, {"time": ts, "cosz_offsets_h": fc.cosz})
            finally:
                model.encode = orig_encode
                for n in ("step_imex_mass", "step_imex", "step_midpoint"):
                    if n in core.__dict__:
                        del core.__dict__[n]
            tape_out = list(cond.tape) if (cond is not None and mode == "record") else None
            return store["states"], tape_out

        t0 = time.time()
        runs = {}
        runs["base"], tape0 = run(0.0, "record")
        runs["plus"], tape_p = run(+1.0, "record")
        runs["minus"], tape_m = run(-1.0, "record")
        if cond is not None:
            runs["plus_Zbase"], _ = run(+1.0, "replay", tape0)  # Y(x', Z(x)): direct
            runs["minus_Zbase"], _ = run(-1.0, "replay", tape0)
            runs["base_Zplus"], _ = run(0.0, "replay", tape_p)  # Y(x, Z(x')): indirect
            runs["base_Zminus"], _ = run(0.0, "replay", tape_m)
        log(f"{name}: {len(runs)} runs in {time.time() - t0:.0f} s" + (f", condensation {cond.ledger()}" if cond is not None else ""))

        def omega_of(s):
            psi, chi = core.streamfunctions(s)
            return (core.vertical(s, psi, chi)[2] * core.pressure(s)).double()

        def phi_of(s):
            return core.geopotential(s.temp, s.q).double()

        def ms(x, region="mid", scale="n6-12"):
            xb = qg.band(x, scale)[:, lv]
            w = w_mid if region == "mid" else qg.region_weight(region)
            return float(((xb ** 2) * w).sum() / (w.sum() * xb.shape[0] * xb.shape[1]))

        def proj(x, y, scale="n6-12"):
            xb, yb = qg.band(x, scale)[:, lv], qg.band(y, scale)[:, lv]
            return float((xb * yb * w_mid).sum()), float((yb * yb * w_mid).sum()), float((xb * xb * w_mid).sum())

        out = {}
        for k in keep:
            sp_, sm_, sb_ = runs["plus"][k], runs["minus"][k], runs["base"][k]
            d_w = 0.5 * (omega_of(sp_) - omega_of(sm_)) / a.eps  # per K of the intervention
            d_t = 0.5 * (sp_.temp.double() - sm_.temp.double()) / a.eps
            d_phi = 0.5 * (phi_of(sp_) - phi_of(sm_)) / a.eps
            d_div = 0.5 * (sp_.div.double() - sm_.div.double()) / a.eps
            d_zeta = 0.5 * (sp_.zeta.double() - sm_.zeta.double()) / a.eps
            # the structural (QG) response of the intervened system at the same time
            fp, _ = qg.forcing(sp_.zeta, sp_.temp)
            fm, _ = qg.forcing(sm_.zeta, sm_.temp)
            sig0 = qg.sigma0(sb_.temp.double())
            d_wqg = 0.5 * (qg.solve(fp, sig0) - qg.solve(fm, sig0)) / a.eps
            ab, bb, aa = proj(d_w, d_wqg)
            hours = k * 24.0 / model.n_substeps
            rec = {"hours": hours, "rms_dT": ms(d_t) ** 0.5, "rms_dPhi": ms(d_phi) ** 0.5,
                   "rms_ddiv_1e6": ms(d_div) ** 0.5 * 1e6, "rms_dzeta_1e6": ms(d_zeta) ** 0.5 * 1e6, "rms_domega": ms(d_w) ** 0.5, "rms_domega_qg": ms(d_wqg) ** 0.5,
                   "slope_vs_qg": ab / bb, "corr_vs_qg": ab / np.sqrt(aa * bb),
                   "rms_omega_base": ms(omega_of(sb_)) ** 0.5}
            # the base flow's own ω against its QG ω (structural relation of the unperturbed run)
            fb, _ = qg.forcing(sb_.zeta, sb_.temp)
            ab2, bb2, aa2 = proj(omega_of(sb_), qg.solve(fb, sig0))
            rec.update(base_slope_vs_qg=ab2 / bb2, base_corr_vs_qg=ab2 / np.sqrt(aa2 * bb2))
            if cond is not None:
                d_direct = 0.5 * (omega_of(runs["plus_Zbase"][k]) - omega_of(runs["minus_Zbase"][k])) / a.eps
                d_indirect = 0.5 * (omega_of(runs["base_Zplus"][k]) - omega_of(runs["base_Zminus"][k])) / a.eps
                pd = proj(d_direct, d_w)
                pi_ = proj(d_indirect, d_w)
                rec.update(rms_domega_direct=ms(d_direct) ** 0.5, rms_domega_indirect=ms(d_indirect) ** 0.5,
                           share_direct=pd[0] / pd[1], share_indirect=pi_[0] / pi_[1])
            out[f"{hours:g}h"] = rec
            log(name, f"{hours:g} h", {kk: round(v, 4) if isinstance(v, float) else v for kk, v in rec.items()})
        res["worlds"][name] = {"spec": spec, "response": out}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log("saved", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static")
    s.add_argument("--data", default=DATA)
    s.add_argument("--era5", type=int, default=None, help="a year of ERA5 (needs <data>/<year>/w.npy)")
    s.add_argument("--members", default=None, help="forecast members [N, M, D, 66, 32, 64] (heat_flow layout)")
    s.add_argument("--stride", type=int, default=3, help="ERA5: every n-th day")
    s.add_argument("--lead-stride", type=int, default=1)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--out", required=True)
    d = sub.add_parser("do")
    d.add_argument("--data", default=DATA)
    d.add_argument("--world", nargs="+", required=True, metavar="NAME=SPEC")
    d.add_argument("--n-ics", type=int, default=6)
    d.add_argument("--ic-stride", type=int, default=8)
    d.add_argument("--eps", type=float, default=0.5, help="intervention amplitude, K rms (mid-latitude free troposphere)")
    d.add_argument("--unbalanced", dest="balanced", action="store_false",
                   help="intervene on T alone (no thermal-wind vorticity): a gravity-wave kick")
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", "4")))
    if a.cmd == "static":
        assert (a.era5 is None) != (a.members is None), "give --era5 or --members"
        run_static(a)
    else:
        run_do(a)


if __name__ == "__main__":
    main()
