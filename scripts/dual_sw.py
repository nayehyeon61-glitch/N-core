"""Both manifolds carry variables (design.md §37): one-layer tests of the TRiSK C-grid on A and B against the present
vertex arrangement (ζ, δ, h at A's vertices), same mesh.

  python scripts/dual_sw.py OUT.json w2 [LEVEL]        Williamson et al. (1992) case 2: steady zonal flow, 5 days
  python scripts/dual_sw.py OUT.json w6 [LEVEL]        case 6: Rossby–Haurwitz wave 4, 14 days (energy, enstrophy)
  python scripts/dual_sw.py OUT.json era5 DATE LEVEL MODEL [NU [DAYS]]   NU = none | own | vertex (∇⁴ τ = 3 h)
        the 500 hPa analysis (winds and Φ/g as the layer depth, harmonics n ≤ 30), MODEL = trisk | vertex; saves the
        vorticity and depth fitted with harmonics n ≤ 40 every day, and energy, enstrophy, mass
  python scripts/dual_sw.py OUT.json compare RUN.json … — bands against the runs whose file name has _L6"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.dynamics.dual_sw import G, OMEGA, TriskSW, VertexSW, rk4  # noqa: E402
from ncore.manifold.mesh import SphereMesh  # noqa: E402

A = 6.371e6
DT = {4: 450.0, 5: 225.0, 6: 112.5}


def gauss_on_arcs(p, q, n=4):
    """Gauss–Legendre points [E, n, 3] and weights [n] (sum 1) on the great-circle arcs p → q (unit vectors)."""
    t, w = np.polynomial.legendre.leggauss(n)
    t, w = 0.5 * (t + 1), 0.5 * w
    om = np.arccos(np.clip(np.einsum("ei,ei->e", p, q), -1, 1))[:, None, None]
    s = (np.sin((1 - t)[None, :, None] * om) * p[:, None] + np.sin(t[None, :, None] * om) * q[:, None]) / np.sin(om)
    return s, w


def edge_normal_velocity(model, vel_fn):
    """u_e = (1/dc)∫ u·n_e ds along the A edge (4 Gauss points): the 1-form on A's edges per length."""
    d = model.d
    pts, w = gauss_on_arcs(d.x[d.i1], d.x[d.i2])
    vel = vel_fn(pts.reshape(-1, 3)).reshape(pts.shape)  # [E, n, 3]
    # the direction of the arc at each point (unit tangent i1 → i2)
    tan = np.cross(np.cross(d.x[d.i1], d.x[d.i2])[:, None, :], pts)
    tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
    return (np.einsum("eni,eni->en", vel, tan) * w).sum(1)


def williamson2(level, days=5):
    u0 = 2 * np.pi * A / (12 * 86400)
    gh0 = 2.94e4
    mesh = SphereMesh.icosahedral(level, radius=A)
    out = {}
    vel = lambda r: u0 * np.cross(np.array([0, 0, 1.0]), r)  # noqa: E731
    hfun = lambda z: (gh0 - (A * OMEGA * u0 + 0.5 * u0 * u0) * z * z) / G  # noqa: E731
    dt, steps = DT[level], int(round(days * 86400 / DT[level]))
    # TRiSK
    m = TriskSW(mesh)
    y0 = [hfun(m.d.x[:, 2]), edge_normal_velocity(m, vel)]
    y, e0, t0 = y0, m.energy(y0), time.time()
    for _ in range(steps):
        y = rk4(m.tendency, y, dt)
    w = m.d.area_cell
    out["trisk"] = {"h_l2": float(np.sqrt((w * (y[0] - y0[0]) ** 2).sum() / (w * y0[0] ** 2).sum())),
                    "h_linf": float(np.abs(y[0] - y0[0]).max() / np.abs(y0[0]).max()),
                    "u_l2": float(np.linalg.norm(y[1] - y0[1]) / np.linalg.norm(y0[1])),
                    "energy_rel": m.energy(y) / e0 - 1, "mass_rel": m.mass(y) / m.mass(y0) - 1, "seconds": time.time() - t0}
    # vertex (present arrangement)
    mv = VertexSW(mesh)
    z = mesh.xyz[:, 2] / A
    y0 = [2 * u0 / A * z, np.zeros_like(z), hfun(z)]
    y, e0, t0 = y0, mv.energy(y0), time.time()
    for _ in range(steps):
        y = rk4(mv.tendency, y, dt)
    w = mv.M
    out["vertex"] = {"h_l2": float(np.sqrt((w * (y[2] - y0[2]) ** 2).sum() / (w * y0[2] ** 2).sum())),
                     "h_linf": float(np.abs(y[2] - y0[2]).max() / np.abs(y0[2]).max()),
                     "zeta_l2": float(np.linalg.norm(y[0] - y0[0]) / np.linalg.norm(y0[0])),
                     "energy_rel": mv.energy(y) / e0 - 1, "mass_rel": mv.mass(y) / mv.mass(y0) - 1, "seconds": time.time() - t0}
    for k, v in out.items():
        print("w2 level", level, k, {a: f"{b:.3e}" for a, b in v.items()}, flush=True)
    return out


def rh_wave(level, days=14, every=1):
    om = K = 7.848e-6
    R, h0 = 4, 8000.0

    def fields(r):
        lat, lon = np.arcsin(np.clip(r[..., 2], -1, 1)), np.arctan2(r[..., 1], r[..., 0])
        c, s = np.cos(lat), np.sin(lat)
        u = A * om * c + A * K * c ** (R - 1) * (R * s * s - c * c) * np.cos(R * lon)
        v = -A * K * R * c ** (R - 1) * s * np.sin(R * lon)
        Af = om / 2 * (2 * OMEGA + om) * c ** 2 + K * K / 4 * c ** (2 * R) * ((R + 1) * c ** 2 + (2 * R * R - R - 2) - 2 * R * R / np.maximum(c ** 2, 1e-30))
        Bf = 2 * (OMEGA + om) * K / ((R + 1) * (R + 2)) * c ** R * ((R * R + 2 * R + 2) - (R + 1) ** 2 * c ** 2)
        Cf = K * K / 4 * c ** (2 * R) * ((R + 1) * c ** 2 - (R + 2))
        h = h0 + A * A * (Af + Bf * np.cos(R * lon) + Cf * np.cos(2 * R * lon)) / G
        zeta = 2 * om * s - K * s * c ** R * (R * R + 3 * R + 2) * np.cos(R * lon)
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        north = np.stack([-s * np.cos(lon), -s * np.sin(lon), c], -1)
        return u[..., None] * east + v[..., None] * north, h, zeta
    mesh = SphereMesh.icosahedral(level, radius=A)
    dt, spd = DT[level], int(round(86400 / DT[level]))
    out = {}
    m = TriskSW(mesh)
    y = [fields(m.d.x)[1], edge_normal_velocity(m, lambda r: fields(r)[0])]
    rows = {"energy": [m.energy(y)], "enstrophy": [m.potential_enstrophy(y)], "mass": [m.mass(y)]}
    t0 = time.time()
    for _ in range(days):
        for _ in range(spd):
            y = rk4(m.tendency, y, dt)
        for k, f in (("energy", m.energy), ("enstrophy", m.potential_enstrophy), ("mass", m.mass)):
            rows[k].append(f(y))
    out["trisk"] = {k: (np.array(v) / v[0] - 1).tolist() for k, v in rows.items()}
    out["trisk"]["seconds"] = time.time() - t0
    out["trisk"]["h_final_cells"] = y[0].tolist()
    mv = VertexSW(mesh)
    r = mesh.xyz / A
    _, hv, zv = fields(r)
    y = [zv, np.zeros_like(zv), hv]
    rows = {"energy": [mv.energy(y)], "enstrophy": [mv.potential_enstrophy(y)], "mass": [mv.mass(y)]}
    t0 = time.time()
    for _ in range(days):
        for _ in range(spd):
            y = rk4(mv.tendency, y, dt)
        for k, f in (("energy", mv.energy), ("enstrophy", mv.potential_enstrophy), ("mass", mv.mass)):
            rows[k].append(f(y))
    out["vertex"] = {k: (np.array(v) / v[0] - 1).tolist() for k, v in rows.items()}
    out["vertex"]["seconds"] = time.time() - t0
    out["vertex"]["h_final_vertices"] = y[2].tolist()
    for k in ("trisk", "vertex"):
        print("w6 level", level, k, "day 14: energy", f"{out[k]['energy'][-1]:+.2e}", "enstrophy", f"{out[k]['enstrophy'][-1]:+.2e}",
              "mass", f"{out[k]['mass'][-1]:+.1e}", "seconds", round(out[k]["seconds"]), flush=True)
    return out


# ----------------------------------------------------------------------------------------------- ERA5 500 hPa
def analysis_coefficients(date, nmax=30, data="data/era5_5p625_daily", level_hpa=500):
    """ψ, χ (degree ≥ 1) and Φ/g harmonic coefficients (n ≤ nmax, ``real_sh`` order) of the analysis on DATE."""
    import datetime as dt
    from ncore.manifold.face_spectral import real_sh
    st = np.load(f"{data}/static.npz")
    lat, lon = np.deg2rad(st["lat"]), np.deg2rad(st["lon"])
    k = list(st["levels"]).index(level_hpa)
    day = (dt.date.fromisoformat(date) - dt.date(int(date[:4]), 1, 1)).days
    u, v, z = (np.asarray(np.load(f"{data}/{date[:4]}/{n}.npy", mmap_mode="r")[day, k], dtype=np.float64).ravel() for n in "uvz")
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    Y, Yl, Yp, deg, _ = real_sh(nmax, np.pi / 2 - la, lo)
    w = np.cos(la)
    ch = np.linalg.solve((Y.T * w) @ Y + 1e-8 * np.eye(len(deg)), (Y.T * w) @ (z / G))
    nz = deg > 0
    c = np.cos(la)[:, None]
    Am = np.block([[-Yp[:, nz] / A, Yl[:, nz] / (A * c)], [Yl[:, nz] / (A * c), Yp[:, nz] / A]])
    w2 = np.concatenate([w, w])
    Gv = (Am.T * w2) @ Am
    cv = np.linalg.solve(Gv + 1e-8 * np.trace(Gv) / len(Gv) * np.eye(len(Gv)), (Am.T * w2) @ np.concatenate([u, v]))
    Kn = int(nz.sum())
    return {"nmax": nmax, "deg": deg, "nz": nz, "psi": cv[:Kn], "chi": cv[Kn:], "h": ch}


def wind_at(coef, r, chunk=20000):
    """Wind vectors [P, 3] of the coefficients at unit vectors r [P, 3] (not exactly at a pole)."""
    from ncore.manifold.face_spectral import real_sh
    out = np.zeros_like(r)
    nz = coef["nz"]
    for s0 in range(0, len(r), chunk):
        q = r[s0:s0 + chunk]
        lat = np.arcsin(np.clip(q[:, 2], -1, 1))
        lon = np.arctan2(q[:, 1], q[:, 0])
        _, Yl, Yp, _, _ = real_sh(coef["nmax"], np.pi / 2 - lat, lon)
        c = np.cos(lat)
        ue = -Yp[:, nz] @ coef["psi"] / A + (Yl[:, nz] @ coef["chi"]) / (A * c)
        vn = (Yl[:, nz] @ coef["psi"]) / (A * c) + Yp[:, nz] @ coef["chi"] / A
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
        out[s0:s0 + chunk] = ue[:, None] * east + vn[:, None] * north
    return out


def scalar_at(coef, r, chunk=20000):
    from ncore.manifold.face_spectral import real_sh
    out = np.zeros(len(r))
    for s0 in range(0, len(r), chunk):
        q = r[s0:s0 + chunk]
        Y, _, _, _, _ = real_sh(coef["nmax"], np.arccos(np.clip(q[:, 2], -1, 1)), np.arctan2(q[:, 1], q[:, 0]))
        out[s0:s0 + chunk] = Y @ coef["h"]
    return out


class Projector:
    """Weighted least squares onto the real harmonics n ≤ 40 (``spectral_cover.real_harmonics`` order) at points r."""

    def __init__(self, r, w, nmax=40, chunk=10000):
        from ncore.manifold.spectral_cover import real_harmonics
        Gm, cols = None, []
        for s0 in range(0, len(r), chunk):
            Y, deg = real_harmonics(r[s0:s0 + chunk], nmax)
            Gm = (Y.T * w[s0:s0 + chunk]) @ Y if Gm is None else Gm + (Y.T * w[s0:s0 + chunk]) @ Y
            cols.append((Y * w[s0:s0 + chunk, None]).T)
        self.P = np.linalg.solve(Gm + 1e-10 * np.trace(Gm) / len(Gm) * np.eye(len(Gm)), np.concatenate(cols, 1))
        self.deg = deg

    def __call__(self, x):
        return self.P @ x


def era5(date, level, model, days=10, nu_mode="none", tau_h=3.0):
    coef = analysis_coefficients(date)
    mesh = SphereMesh.icosahedral(level, radius=A)
    dt, spd = DT[level], int(round(86400 / DT[level]))
    t0 = time.time()
    if model == "trisk":
        m = TriskSW(mesh)
        d = m.d
        pts, w = gauss_on_arcs(d.x[d.i1], d.x[d.i2])
        vel = wind_at(coef, pts.reshape(-1, 3)).reshape(pts.shape)
        tan = np.cross(np.cross(d.x[d.i1], d.x[d.i2])[:, None, :], pts)
        tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
        y = [scalar_at(coef, d.x), (np.einsum("eni,eni->en", vel, tan) * w).sum(1)]
        lam = m.lambda_max()
        pz, ph = Projector(d.cB, d.area_tri), Projector(d.x, d.area_cell)
        vort, depth = (lambda y: d.CURL @ y[1]), (lambda y: y[0])  # noqa: E731
    else:
        m = VertexSW(mesh)
        from ncore.manifold.trisk import DualMesh
        d = DualMesh(mesh)
        # the present input (design.md §33.7): line integrals along B's edges, Stokes and Gauss on its cells / M
        pts, w = gauss_on_arcs(d.cB[d.v1], d.cB[d.v2])
        vel = wind_at(coef, pts.reshape(-1, 3)).reshape(pts.shape)
        tan = np.cross(np.cross(d.cB[d.v1], d.cB[d.v2])[:, None, :], pts)
        tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
        nrm = np.cross(tan, pts)  # = tan × r: toward i2 when tan is along t_e = k × n_e
        sgn = np.sign(np.einsum("ei,ei->e", nrm[:, len(w) // 2], d.n_e))[:, None]
        circ = (np.einsum("eni,eni->en", vel, tan) * w).sum(1) * d.dv
        flux = (np.einsum("eni,eni->en", vel, nrm * sgn[..., None]) * w).sum(1) * d.dv
        zeta, div = np.zeros(d.n_cells), np.zeros(d.n_cells)
        np.add.at(zeta, d.i1, circ); np.add.at(zeta, d.i2, -circ)
        np.add.at(div, d.i1, flux); np.add.at(div, d.i2, -flux)
        y = [zeta / m.M, div / m.M, scalar_at(coef, mesh.xyz / A)]
        lam = m.ops.lambda_max
        pz = ph = Projector(mesh.xyz / A, m.M)
        vort, depth = (lambda y: y[0]), (lambda y: y[2])  # noqa: E731
    nu = {"none": 0.0, "own": 1.0 / (tau_h * 3600 * lam ** 2),
          "vertex": 1.0 / (tau_h * 3600 * VertexSW(SphereMesh.icosahedral(level, radius=A)).ops.lambda_max ** 2) if nu_mode == "vertex" else 0.0}[nu_mode]
    m.nu4 = nu
    rows = {"zeta": [pz(vort(y)).tolist()], "h": [ph(depth(y)).tolist()], "energy": [m.energy(y)],
            "enstrophy": [m.potential_enstrophy(y)], "mass": [m.mass(y)]}
    for k in range(days):
        for _ in range(spd):
            y = rk4(m.tendency, y, dt)
        rows["zeta"].append(pz(vort(y)).tolist()); rows["h"].append(ph(depth(y)).tolist())
        for key, f in (("energy", m.energy), ("enstrophy", m.potential_enstrophy), ("mass", m.mass)):
            rows[key].append(f(y))
        print(f"  {model} L{level} {nu_mode} day {k + 1}: energy {rows['energy'][-1] / rows['energy'][0] - 1:+.2e} "
              f"enstrophy {rows['enstrophy'][-1] / rows['enstrophy'][0] - 1:+.2e}  {time.time() - t0:.0f} s", flush=True)
    rows.update(date=date, level=level, model=model, nu_mode=nu_mode, nu=nu, lambda_max=lam, dt=dt, seconds=time.time() - t0,
                deg=pz.deg.tolist(), dof=int(sum(np.size(a) for a in y)))
    return rows


def compare(runs, refs):
    """Per band of degree: correlation of ζ with each reference and kinetic energy / reference, by day."""
    bands = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40)}
    out = {}
    for name, r in runs.items():
        deg = np.array(r["deg"])
        z = np.array(r["zeta"])
        row = {}
        for rn, ref in refs.items():
            zr = np.array(ref["zeta"])
            for b, (lo, hi) in bands.items():
                sel = (deg >= lo) & (deg <= hi)
                wv = 1.0 / (deg[sel] * (deg[sel] + 1.0))
                ke, ker = (wv * z[:, sel] ** 2).sum(1), (wv * zr[:, sel] ** 2).sum(1)
                row[f"{rn}:{b}"] = {"corr": ((wv * z[:, sel] * zr[:, sel]).sum(1) / np.sqrt(ke * ker)).tolist(),
                                    "ke": (ke / ker).tolist()}
        out[name] = row
        print(name, " | ".join(f"{k} corr d1/3/5/10 " + "/".join(f"{v['corr'][d]:.3f}" for d in (1, 3, 5, 10))
                                + " KE d10 " + f"{v['ke'][10]:.2f}" for k, v in row.items() if "n13-24" in k or "n25-40" in k or "n6-12" in k))
    return out


def main():
    out, mode = sys.argv[1], sys.argv[2]
    res = json.load(open(out)) if os.path.exists(out) else {}
    if mode == "w2":
        res[f"w2_level{sys.argv[3] if len(sys.argv) > 3 else 4}"] = williamson2(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif mode == "w6":
        res[f"w6_level{sys.argv[3] if len(sys.argv) > 3 else 4}"] = rh_wave(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif mode == "era5":
        date, level, model = sys.argv[3], int(sys.argv[4]), sys.argv[5]
        nu_mode = sys.argv[6] if len(sys.argv) > 6 else "none"
        days = int(sys.argv[7]) if len(sys.argv) > 7 else 10
        res = era5(date, level, model, days, nu_mode)
    elif mode == "compare":
        runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sys.argv[3:] if "level6" not in f and "_L6" not in f}
        refs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sys.argv[3:] if "_L6" in f}
        res = compare(runs, refs)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
