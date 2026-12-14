"""Weak points of the two-manifold core that the single-manifold core does not have (design.md §35).

The new pure core (``corer``, §33.8) differs from the first core in two places that come from the dual manifold B:
  (1) the transport correction J(ψ, x) → J(ψ, x + cKx), c = 1/(4√3) (§33.6): it is derived for the regular hexagon of
      the dual cell and acts on every transported field (ζ + f, T, q, pₛ);
  (2) the two-manifold input (§33.7): winds read as a 1-form on the 7,680 rhombi, then Stokes/Gauss on the dual cells of
      the 2,562 vertices A (the core still evolves on A).

``mesh``  (no data) — what (1) does to the transport operator on its own:
  a. phase speed of the operator on Y_n^m, n = 2…40 (solid-body rotation), first core vs corrected (local and
     global-constant forms) vs mesh level 5;
  b. the spectrum of the linear transport operator: the first core's is purely imaginary (J is antisymmetric in the
     lumped mass); the corrected one in its local form is not, so some modes grow and some decay;
  c. pointwise error of the operator against the exact −∂ζ/∂λ for n = 6…20, by distance to the 12 pentagons;
  d. the fastest frequency against the explicit SIL3 stability limit on the imaginary axis.
``model DATE …`` (needs data/era5_5p625_daily) — the same two changes on an analysed state, with the core's operators:
  e. size of the correction term J(ψ, cKx) against J(ψ, x) for ζ + f, T, q, pₛ, and the ω/p (hence κTω/p heating)
     it changes over the terrain;
  f. fastest frequency of the corrected transport with the analysed winds of each layer × the 90-min sub-step;
  g. a 3-day free run with and without the correction: negative q made by the corrected transport.

``reference OUT.json DATE`` — the same two questions against a finer reference (numpy, level-4 operators of the core):
  h. barotropic vorticity equation, 10 days from the analysed 500 hPa ζ (harmonics n ≤ 40) with the core's ∇⁴: level 4
     first / corrected (local, global) against level 5 first; per band n 1–5, 6–12, 13–24: kinetic energy and the
     correlation of ψ with the reference;
  i. the pₛ transport J(ψ, pₛ) at σ ≈ 0.83 over the terrain: level 4 first / corrected against the same two harmonic
     fields on level 6 (corrected there), as the κTω/p heating it implies.

Usage: python scripts/dual_weakness.py mesh OUT.json
       python scripts/dual_weakness.py model OUT.json 2018-01-15 2018-07-15
       python scripts/dual_weakness.py reference OUT.json 2018-01-15
       python scripts/dual_weakness.py mismatch OUT.json DATE …   (j: what the input reads that the core on A cannot keep)"""
import os, sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_manifolds import build
from dual_transport import ylm, p1_jacobian, stiffness, symbol
from ncore.manifold.mesh import SphereMesh

C = 1 / (4 * np.sqrt(3))
A_EX = [[1 / 3], [1 / 6, 1 / 2], [1 / 2, -1 / 2, 1]]        # SIL3 explicit tableau (ncore/dynamics/primitive.py)
B_EX = [1 / 2, -1 / 2, 1, 0]


def sil3_amplification(z):
    """Amplification factor of the explicit part of SIL3 for y' = λy, z = λΔt."""
    k = [np.ones_like(z)]
    ys = [np.ones_like(z)]
    for i in range(1, 4):
        y = 1 + sum(A_EX[i - 1][j] * z * ys[j] for j in range(i))
        ys.append(y)
    return 1 + sum(B_EX[j] * z * ys[j] for j in range(4))


def sil3_imag_limit():
    w = np.linspace(0, 4, 40001)
    g = np.abs(sil3_amplification(1j * w))
    bad = np.where(g > 1 + 1e-9)[0]
    return float(w[bad[0]]) if len(bad) else float("inf"), float(g[np.searchsorted(w, 1.0)])


def pentagon_distance(x, m):
    val = np.bincount(m.faces.ravel(), minlength=len(x)) // 1          # faces per vertex = valence
    pent = np.where(val == 5)[0]
    d = np.arccos(np.clip(x @ x[pent].T, -1, 1)).min(1) * 6371.0
    return d, pent


def mesh_part(out):
    m4, x, F, nrm, cc, edges = build(4)
    V = len(x)
    L0, mA = p1_jacobian(x, F, -x[:, 2]); L0 = -L0                      # ∂ζ/∂t = −J(ψ, ζ), ψ = −z
    K = stiffness(mA)
    Sl = sp.identity(V) + C * K                                         # local form (the core's)
    cbar = float(mA.mass.mean()) * C
    Sg = sp.identity(V) + cbar * sp.diags(1 / mA.mass) @ K              # one global constant
    Ll, Lg = L0 @ Sl, L0 @ Sg
    m5 = SphereMesh.icosahedral(5); x5 = m5.xyz / m5.radius
    L5, m5u = p1_jacobian(x5, m5.faces, -x5[:, 2]); L5 = -L5
    res = {"c": C, "vertices": V}
    # a. phase speed n = 2…40
    sch = {"first": (L0, x, mA.mass), "corrected_local": (Ll, x, mA.mass), "corrected_global": (Lg, x, mA.mass),
           "level5": (L5, x5, m5u.mass)}
    res["speed"] = {}
    for n in list(range(2, 41, 2)):
        row = {}
        for k, (L, xyz, w) in sch.items():
            rs = []
            for mm in sorted({max(1, n // 2), n}):
                re, im = ylm(n, mm, xyz); rs.append(symbol(L @ re, re, im, mm, w))
            row[k] = {"speed": float(np.mean([r[0] for r in rs])), "rest": float(np.mean([r[1] for r in rs]))}
        res["speed"][n] = row
        print(f"a n{n:2d} " + "  ".join(f"{k} {v['speed']:.3f}({v['rest']:.3f})" for k, v in row.items()), flush=True)
    # b. spectrum of the linear transport operator (dense), solid-body rotation; growth rate in 1/day for 1 rev/day? we
    # report Re λ / max|Im λ| (dimensionless) and, for a 50 m/s equatorial wind, per day
    scale_day = 50.0 / 6.371e6 * 86400.0                                # angular speed of a 50 m/s equatorial wind, 1/day
    res["spectrum"] = {}
    vecs = {}
    for k, L in (("first", L0), ("corrected_local", Ll), ("corrected_global", Lg)):
        lam, vec = np.linalg.eig(L.toarray())
        re_ = lam.real; wmax = float(np.abs(lam.imag).max())
        i = int(np.argmax(re_))
        res["spectrum"][k] = {"max_re_over_max_im": float(re_.max() / wmax), "min_re_over_max_im": float(re_.min() / wmax),
                              "max_re_per_day_50ms": float(re_.max() * scale_day), "max_im": wmax,
                              "n_growing_1e-6": int((re_ > 1e-6 * wmax).sum()),
                              "re_hist": np.histogram(re_ * scale_day, bins=20)[0].tolist()}
        vecs[k] = (lam, vec)
        print(f"b {k}: max Re/max|Im| {re_.max() / wmax:+.2e}  min {re_.min() / wmax:+.2e}  "
              f"growth at 50 m/s {re_.max() * scale_day:.3f}/day  growing modes {res['spectrum'][k]['n_growing_1e-6']}", flush=True)
    d_pent, pent = pentagon_distance(x, m4)
    lam, vec = vecs["corrected_local"]
    order = np.argsort(-lam.real)[:20]
    loc = []
    for i in order:
        a = np.abs(vec[:, i]) ** 2 * mA.mass; a /= a.sum()
        loc.append({"re_per_day_50ms": float(lam[i].real * scale_day), "im": float(lam[i].imag),
                    "share_within_700km_of_pentagon": float(a[d_pent < 700].sum()),
                    "share_area_within_700km": float(mA.mass[d_pent < 700].sum() / mA.mass.sum()),
                    "peak_lat": float(np.degrees(np.arcsin(x[np.argmax(a), 2]))), "peak_pent_km": float(d_pent[np.argmax(a)])})
    res["growing_modes"] = loc
    print("b growing modes: share near pentagons", [round(r["share_within_700km_of_pentagon"], 2) for r in loc[:8]],
          "area share", round(loc[0]["share_area_within_700km"], 3), flush=True)
    top = order[0]
    res["top_mode_abs"] = (np.abs(vec[:, top]) / np.abs(vec[:, top]).max()).tolist()
    # c. pointwise error by distance to the pentagons, n = 6…20 (all m ≥ 1 of each n, each mode normalised)
    err = {k: np.zeros(V) for k in ("first", "corrected_local")}
    cnt = 0
    for n in range(6, 21, 2):
        for mm in range(1, n + 1):
            re, im = ylm(n, mm, x); tr = mm * im; nt = np.sqrt((mA.mass * tr * tr).sum() / mA.mass.sum())
            for k, L in (("first", L0), ("corrected_local", Ll)):
                e = (L @ re - tr) / nt
                err[k] += e ** 2
            cnt += 1
    bins = [0, 250, 500, 750, 1000, 1500, 2000, 3000, 5000]
    res["error_by_pentagon_km"] = {"bins_km": bins}
    for k in err:
        e = np.sqrt(err[k] / cnt)
        res["error_by_pentagon_km"][k] = [float(np.sqrt((mA.mass * e ** 2)[(d_pent >= a) & (d_pent < b)].sum()
                                                        / mA.mass[(d_pent >= a) & (d_pent < b)].sum()))
                                          for a, b in zip(bins[:-1], bins[1:])]
        res["error_map_" + k] = e.tolist()
        print("c", k, [round(v, 3) for v in res["error_by_pentagon_km"][k]], flush=True)
    area = mA.mass / mA.mass.mean()
    res["cell_area_ratio"] = {"min": float(area.min()), "max": float(area.max())}
    # d. fastest frequency against SIL3's explicit limit
    lim, g1 = sil3_imag_limit()
    res["sil3_imag_limit"] = lim
    res["fastest_rel"] = {k: float(np.abs(vecs[k][0]).max() / np.abs(vecs["first"][0]).max()) for k in vecs}
    print("d SIL3 explicit limit |λΔt| ≤", round(lim, 3), "fastest rel", res["fastest_rel"], flush=True)
    res["xyz"] = x.tolist(); res["pentagons"] = pent.tolist()
    json.dump(res, open(out, "w"))


# ------------------------------------------------------------------------------------------------------------- model
def model_part(out, dates):
    import torch
    from ncore.forecast import Forecaster, core_r
    torch.set_grad_enabled(False)
    kw = core_r(); kw0 = {**kw, "transport_correction": 0.0}
    fc = Forecaster("data/era5_5p625_daily", {"corer": "core:" + json.dumps(kw), "corer_notc": "core:" + json.dumps(kw0)})
    mdl = fc.models["corer"]; core = mdl.core; ops = core.ops
    a = 6.371e6
    M = ops.mass.double() if hasattr(ops, "mass") else None
    lim, _ = sil3_imag_limit()
    res = {"dates": dates, "sil3_imag_limit": lim, "per_date": {}}
    for d in dates:
        x0, t0 = fc.initial_state(d)
        s = mdl.encode(x0)
        psi, chi = core.streamfunctions(s)
        pa = core._pa(psi)
        c = core.transport_correction
        r = {}
        wts = ops.mass
        rms = lambda f: float(torch.sqrt((wts * f.double() ** 2).sum(-1) / wts.sum()).mean())  # noqa: E731
        fields = {"eta": s.zeta + core.f, "temp": s.temp, "q": s.q, "ps": torch.exp(s.lnps - core.ln_p0).unsqueeze(-2).expand_as(s.temp)}
        for name, f in fields.items():
            j0 = ops.jacobian(pa, f); jc = ops.jacobian(pa, c * ops.stiffness(f))
            per_level = (torch.sqrt((wts * jc.double() ** 2).sum(-1)) / torch.sqrt((wts * j0.double() ** 2).sum(-1))).squeeze(0)
            r[name] = {"ratio_rms": rms(jc) / rms(j0), "ratio_by_level": per_level.tolist()}
        # ω/p change from the correction of the pₛ transport (flux form: G = (D(pₛ, χ) + J(ψ, pₛ + cKpₛ))/pₛ)
        ps = torch.exp(s.lnps - core.ln_p0).unsqueeze(-2).expand_as(s.temp)
        dG = ops.jacobian(pa, c * ops.stiffness(ps)) / ps                       # [1, L, V] 1/s
        heat = (0.2857 * s.temp * dG * 86400.0).squeeze(0)                      # κ T Δ(ω/p), K/day (first term of ω/p)
        orog = core.orography.double()
        hi = orog > 9.81 * 1500; lo = orog < 9.81 * 200
        lev = [int(np.argmin(np.abs(core.sigma.numpy() - sg))) for sg in (0.85, 0.5)]
        r["heating_change"] = {}
        for k in lev:
            h = heat[k].double()
            r["heating_change"][f"sigma{float(core.sigma[k]):.3f}"] = {
                "rms_terrain_above_1500m": float(torch.sqrt((h[hi] ** 2).mean())),
                "rms_below_200m": float(torch.sqrt((h[lo] ** 2).mean())),
                "max_abs": float(h.abs().max()),
                "true_term_rms": float(torch.sqrt(((0.2857 * s.temp[0, k] * ops.jacobian(pa, ps)[0, k] / ps[0, k] * 86400) ** 2).mean()))}
        r["heating_map_sigma085"] = heat[lev[0]].tolist()
        # fastest frequency of the corrected transport with the analysed winds, per layer, × Δt = 90 min
        dt = 86400.0 / mdl.n_substeps
        Xyz = (ops.mesh.xyz / ops.mesh.radius) if hasattr(ops, "mesh") else None
        r["fastest"] = {}
        mesh_xyz = mdl.mesh.xyz / mdl.mesh.radius
        mm = mdl.mesh
        for k in range(len(core.sigma)):
            ps_k = psi[0, k].double().numpy() / a ** 2                           # unit-sphere Jacobian ⇒ /a²
            Lk, _ = p1_jacobian(mesh_xyz, mm.faces, ps_k)
            Kk = stiffness(SphereMesh.from_simplicial(mesh_xyz, mm.faces, 1.0))
            l0 = abs(spl.eigs(Lk, k=1, which="LM", return_eigenvectors=False, tol=1e-5, maxiter=50000)[0])
            l1 = abs(spl.eigs(Lk @ (sp.identity(len(mesh_xyz)) + c * Kk), k=1, which="LM", return_eigenvectors=False,
                              tol=1e-5, maxiter=50000)[0])
            r["fastest"][f"{float(core.sigma[k]):.3f}"] = {"first_dt": float(l0 * dt), "corrected_dt": float(l1 * dt)}
        print(d, {k: round(v["ratio_rms"], 3) for k, v in r.items() if isinstance(v, dict) and "ratio_rms" in v}, flush=True)
        print("   heating change", r["heating_change"], flush=True)
        print("   fastest |λ|Δt (first, corrected) by σ:", {k: (round(v["first_dt"], 2), round(v["corrected_dt"], 2))
                                                         for k, v in r["fastest"].items()}, "SIL3 limit", round(lim, 2), flush=True)
        # g. negative q in a 3-day free run, with and without the correction (the integration clamps nothing on the mesh)
        r["negative_q"] = {}
        for name in ("corer", "corer_notc"):
            mdl_ = fc.models[name]; mdl_._last = None
            st = x0
            rows = []
            for day in range(3):
                f = {"time": t0 + 86400.0 * day, "cosz_offsets_h": fc.cosz}
                st = mdl_(st, f)
                q = mdl_._last[1].q[0].double()
                neg = (-q).clamp_min(0)
                rows.append({"share_points_negative": float((q < 0).double().mean()),
                             "negative_mass_over_total": float(((wts * neg).sum() / (wts * q.abs()).sum())),
                             "min_g_per_kg": float(q.min() * 1000)})
            r["negative_q"][name] = rows
        print("   negative q", r["negative_q"], flush=True)
        res["per_date"][d] = r
    res["orography"] = core.orography.tolist()
    res["mesh_xyz"] = (mdl.mesh.xyz / mdl.mesh.radius).tolist()
    res["sigma"] = core.sigma.tolist()
    json.dump(res, open(out, "w"))


# --------------------------------------------------------------------------------------------------------- reference
def real_basis(xyz, nmax):
    cols, deg = [], []
    for n in range(nmax + 1):
        for mm in range(0, n + 1):
            re, im = ylm(n, mm, xyz)
            if mm == 0:
                cols.append(re); deg.append(n)
            else:
                cols += [np.sqrt(2) * re, np.sqrt(2) * im]; deg += [n, n]
    return np.stack(cols, 1), np.array(deg)


def poisson(K, M, a):
    V = K.shape[0]
    lu = spl.splu((K + sp.csr_matrix(np.full((V, V), 1.0 / V)) if V < 4000 else K + sp.csr_matrix(
        (np.full(V, 1.0), (np.zeros(V, int), np.arange(V))), shape=(V, V))).tocsc())

    def solve(z):                                   # Δψ = ζ  ⇔  Kψ = −a² M ζ
        p = lu.solve(-(a * a) * M * (z - (M * z).sum() / M.sum()))
        return p - (M * p).sum() / M.sum()
    return solve


def barotropic(level, z0_coef, B_of, nu, mu1, days, dt, corr, a=6.371e6, omega=7.292e-5):
    m = SphereMesh.icosahedral(level); x = m.xyz / m.radius; F = m.faces
    mu = SphereMesh.from_simplicial(x, F, 1.0); M = mu.mass; K = stiffness(mu); V = len(x)
    B, deg = B_of(x)
    z = B @ z0_coef
    f = 2 * omega * x[:, 2]
    if corr == "local":
        S = sp.identity(V) + C * K
    elif corr == "global":
        S = sp.identity(V) + C * float(M.mean()) * sp.diags(1 / M) @ K
    else:
        S = sp.identity(V)
    lap = lambda q: -(K @ q) / M / (a * a)  # noqa: E731
    solve = poisson(K, M, a)
    Bp = np.linalg.pinv(B[:, deg <= 24]) if V < 4000 else None

    def tend(z):
        psi = solve(z)
        L, _ = p1_jacobian(x, F, psi / (a * a))
        h = lap(z) + mu1 * z
        return -(L @ (S @ (z + f))) - nu * (lap(h) + mu1 * h)
    n_steps = int(round(86400 / dt))
    out = [z.copy()]
    for d in range(days):
        for _ in range(n_steps):
            k1 = tend(z); k2 = tend(z + 0.5 * dt * k1); k3 = tend(z + 0.5 * dt * k2); k4 = tend(z + dt * k3)
            z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(z.copy())
    return np.array(out), x, B, deg, M


def reference_part(out, date):
    import torch
    from ncore.forecast import Forecaster, core_r
    torch.set_grad_enabled(False)
    fc = Forecaster("data/era5_5p625_daily", {"corer": "core:" + json.dumps(core_r())})
    mdl = fc.models["corer"]; core = mdl.core; ops = core.ops; a = float(mdl.mesh.radius)
    x0, t0 = fc.initial_state(date)
    s = mdl.encode(x0)
    psi, chi = core.streamfunctions(s)
    xA = mdl.mesh.xyz / mdl.mesh.radius
    k5 = int(np.argmin(np.abs(core.sigma.numpy() - 0.5))); k8 = int(np.argmin(np.abs(core.sigma.numpy() - 0.83)))
    res = {"date": date, "sigma_500": float(core.sigma[k5]), "sigma_830": float(core.sigma[k8])}
    # h. barotropic test
    BA, degA = real_basis(xA, 40)
    zA = s.zeta[0, k5].double().numpy()
    coef = np.linalg.lstsq(BA, zA, rcond=None)[0]
    res["fit_rel_resid"] = float(np.linalg.norm(BA @ coef - zA) / np.linalg.norm(zA))
    nu = float(core.nu) * float(core.zeta_hyper_scale); mu1 = float(core.mu1)
    B_of = lambda xyz: real_basis(xyz, 40)  # noqa: E731
    runs = {}
    for name, (lev, corr, dt) in {"level5_first": (5, None, 600.0), "first": (4, None, 1200.0),
                                  "corrected_local": (4, "local", 1200.0), "corrected_global": (4, "global", 1200.0)}.items():
        zs, xyz, B, deg, M = barotropic(lev, coef, B_of, nu, mu1, 10, dt, corr, a=a)
        cf = np.linalg.lstsq(B, zs.T, rcond=None)[0].T                 # [days+1, coeffs] harmonic coefficients of ζ
        runs[name] = cf
        print("h", name, "done", flush=True)
    bands = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40)}
    ref = runs["level5_first"]
    res["barotropic"] = {}
    for name, cf in runs.items():
        row = {}
        for b, (lo, hi) in bands.items():
            sel = (degA >= lo) & (degA <= hi); w = 1.0 / (degA[sel] * (degA[sel] + 1.0))   # ψ = −ζ/(n(n+1)) ⇒ KE ∝ |ζ|²/(n(n+1))
            ke = (w * cf[:, sel] ** 2).sum(1); ke_ref = (w * ref[:, sel] ** 2).sum(1)
            corr_ = (w * cf[:, sel] * ref[:, sel]).sum(1) / np.sqrt(ke * ke_ref)
            err = np.sqrt((w * (cf[:, sel] - ref[:, sel]) ** 2).sum(1) / ke_ref[0])
            row[b] = {"ke_over_ref": (ke / ke_ref).tolist(), "corr_with_ref": corr_.tolist(), "err_over_initial": err.tolist()}
        res["barotropic"][name] = row
        print("h", name, {b: (round(v["ke_over_ref"][-1], 2), round(v["corr_with_ref"][5], 2), round(v["corr_with_ref"][-1], 2))
                          for b, v in row.items()}, flush=True)
    # i. pₛ transport over the terrain against level 6
    ps = torch.exp(s.lnps[0] - core.ln_p0).double().numpy() * 1e5
    psi8 = psi[0, k8].double().numpy()
    B30A, d30 = real_basis(xA, 30)
    cps = np.linalg.lstsq(B30A, ps, rcond=None)[0]; cpsi = np.linalg.lstsq(B30A, psi8, rcond=None)[0]
    res["ps_fit_rel_resid"] = float(np.linalg.norm(B30A @ cps - ps) / np.linalg.norm(ps))
    res["psi_fit_rel_resid"] = float(np.linalg.norm(B30A @ cpsi - psi8) / np.linalg.norm(psi8))
    m6 = SphereMesh.icosahedral(6); x6 = m6.xyz / m6.radius
    B6, _ = real_basis(x6, 30)
    mu6 = SphereMesh.from_simplicial(x6, m6.faces, 1.0); K6 = stiffness(mu6)
    ps6, psi6 = B6 @ cps, B6 @ cpsi
    del B6
    L6, _ = p1_jacobian(x6, m6.faces, psi6 / (a * a))
    j6 = L6 @ (ps6 + C * (K6 @ ps6))
    nearest = np.argmax(xA @ x6.T, axis=1)                            # the level-4 vertices are level-6 vertices
    res["nested_max_km"] = float(np.arccos(np.clip((xA * x6[nearest]).sum(1), -1, 1)).max() * 6371)
    jref = j6[nearest]
    psA, psiA = B30A @ cps, B30A @ cpsi                               # the same smooth fields at A
    muA = SphereMesh.from_simplicial(xA, mdl.mesh.faces, 1.0); KA = stiffness(muA)
    LA, _ = p1_jacobian(xA, mdl.mesh.faces, psiA / (a * a))
    j_first = LA @ psA; j_corr = LA @ (psA + C * (KA @ psA))
    T = s.temp[0, k8].double().numpy()
    toK = 0.2857 * T / psA * 86400.0                                   # J(ψ, pₛ)/pₛ → κT(ω/p) part, K/day
    orog = core.orography.double().numpy()
    masks = {"terrain_above_1500m": orog > 9.81 * 1500, "terrain_500_1500m": (orog > 9.81 * 500) & (orog <= 9.81 * 1500),
             "below_200m": orog < 9.81 * 200, "all": np.ones(len(orog), bool)}
    res["ps_transport"] = {}
    for k, msk in masks.items():
        rr = lambda v: float(np.sqrt(((v * toK)[msk] ** 2).mean()))  # noqa: E731
        res["ps_transport"][k] = {"truth_rms_K_day": rr(jref), "err_first": rr(j_first - jref), "err_corrected": rr(j_corr - jref),
                                  "points": int(msk.sum())}
    print("i", res["ps_transport"], "nested", res["nested_max_km"], flush=True)
    res["ps_err_map_first"] = ((j_first - jref) * toK).tolist(); res["ps_err_map_corrected"] = ((j_corr - jref) * toK).tolist()
    res["mesh_xyz"] = xA.tolist(); res["orography"] = orog.tolist()
    json.dump(res, open(out, "w"))


# ---------------------------------------------------------------------------------------------------------- mismatch
def mismatch_part(out, dates, days=3):
    """j. The input reads the winds at the resolution of both manifolds (the rhombi); the core keeps them on A. Per
    degree n ≤ 40 (harmonics fitted at the 2,562 vertices, all σ layers mass-weighted): kinetic energy of the mesh state
    at day 0…``days`` for the two-manifold input and the first input (P1 + mesh curl) against the analysis read by the
    two-manifold input on the same day, and the ∇⁴ loss of kinetic energy at t = 0 (W/m²)."""
    import torch
    from ncore.forecast import Forecaster, core_r
    torch.set_grad_enabled(False)
    kw = core_r(); kw_old = {k: v for k, v in kw.items() if k != "input_remap"}
    fc = Forecaster("data/era5_5p625_daily", {"new": "core:" + json.dumps(kw), "old_input": "core:" + json.dumps(kw_old)})
    mdl = fc.models["new"]; core = mdl.core; a = float(mdl.mesh.radius)
    xA = mdl.mesh.xyz / mdl.mesh.radius
    B, deg = real_basis(xA, 40); P = np.linalg.pinv(B)
    w_lev = (np.diff(np.asarray(core.sigma_boundaries)) if hasattr(core, "sigma_boundaries") else core.dsigma.numpy()) * 1e5 / 9.81

    def ke_per_degree(s):
        psi, _ = core.streamfunctions(s)
        z = s.zeta[0].double().numpy(); cz = z @ P.T                        # [L, coeffs]
        e = (cz ** 2) * (a * a) / np.maximum(deg * (deg + 1.0), 1)[None]      # ½|u|² = ½ a²|ζ_nm|²/(n(n+1)) per unit-sphere
        e = 0.5 * e / (4 * np.pi)                                              # area mean
        return np.array([(w_lev[:, None] * e[:, deg == n]).sum() for n in range(41)])

    def loss_per_degree(s):
        psi, _ = core.streamfunctions(s)
        fz = core.hyper_forcing(s)[0][0].double().numpy(); ps_ = psi[0].double().numpy()
        cp, cf = ps_ @ P.T, fz @ P.T
        r = -(cp * cf) / (4 * np.pi)                                            # dKE/dt = −⟨ψ, ∂ζ/∂t⟩
        return -np.array([(w_lev[:, None] * r[:, deg == n]).sum() for n in range(41)])   # loss > 0
    res = {"dates": dates, "days": days, "ke": {"new": [], "old_input": [], "analysis": []}, "loss0": {"new": [], "old_input": []}}
    for d in dates:
        x0, t0 = fc.initial_state(d)
        rows = {"new": [], "old_input": [], "analysis": []}
        for name in ("new", "old_input"):
            m = fc.models[name]; m._last = None
            s0 = m.balance(m.encode(x0), None)
            rows[name].append(ke_per_degree(s0).tolist())
            res["loss0"][name].append(loss_per_degree(s0).tolist())
            st = x0
            for k in range(days):
                st = m(st, {"time": t0 + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                rows[name].append(ke_per_degree(m._last[1]).tolist())
        day0 = dt_date = d
        import datetime as _dt
        for k in range(days + 1):
            dk = (_dt.datetime.strptime(d, "%Y-%m-%d") + _dt.timedelta(days=k)).strftime("%Y-%m-%d")
            xk, _ = fc.initial_state(dk)
            rows["analysis"].append(ke_per_degree(mdl.balance(mdl.encode(xk), None)).tolist())
        for k in rows:
            res["ke"][k].append(rows[k])
        print(d, "loss0 W/m² n13-40 new/old", round(sum(res["loss0"]["new"][-1][13:]), 3), round(sum(res["loss0"]["old_input"][-1][13:]), 3),
              "| KE n13-24 day0..: new", [round(sum(r[13:25]) / sum(rows["analysis"][i][13:25]), 2) for i, r in enumerate(rows["new"])],
              "old", [round(sum(r[13:25]) / sum(rows["analysis"][i][13:25]), 2) for i, r in enumerate(rows["old_input"])], flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    if sys.argv[1] == "mesh":
        mesh_part(sys.argv[2])
    elif sys.argv[1] == "mismatch":
        mismatch_part(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "reference":
        reference_part(sys.argv[2], sys.argv[3])
    else:
        model_part(sys.argv[2], sys.argv[3:])
