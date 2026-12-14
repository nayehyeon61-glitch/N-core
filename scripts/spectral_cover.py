"""The spectral cover over the two manifolds, measured on the mesh (design.md §36).

  first       the core's Jacobian at A's vertices
  corrected   the same with the transport correction c = 1/(4√3) (§33.6)
  cover       harmonics n ≤ N over the mesh: x and dψ handed to B's edges, Stokes on B's cells (``SpectralCover``);
              what the cover does not see goes through the first Jacobian

(1) speed of the transport of Y_n^m by solid-body rotation, n = 2…40, for a 2-form (cell values) and a 0-form (vertex
    values), with 2 and 4 Gauss points per edge;
(2) what is conserved for a general flow (circulation, energy, the square of the transported field);
(3) the spectrum of the linear transport operator: fastest frequency (time step) and growth rate;
(4) the barotropic vorticity equation for 10 days from an analysed 500 hPa vorticity against mesh level 5
    (needs data/era5_5p625_daily; skipped without a date).

(5) the amplitude damping per day of the ∇⁴ by degree, the mesh's and the cover's (``--damping``);
(6) the work done by η k×u (zero exactly) with its four terms on A, mixed, or all on B's edges (``--pair``).

Usage: python scripts/spectral_cover.py OUT.json [DATE [--part4]]   (--part4: (1)–(3) are read from OUT.json)
       python scripts/spectral_cover.py OUT.json --damping | --pair"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore.manifold.mesh import SphereMesh  # noqa: E402
from ncore.manifold.operators import ManifoldOperators  # noqa: E402
from ncore.manifold.spectral_cover import SpectralCover, real_harmonics  # noqa: E402

C = 1 / (4 * np.sqrt(3))
torch.set_grad_enabled(False)
T64 = torch.float64


def col(deg, n, m, part):
    """Column of the real basis: degree n, order m, part 0 = Re (or m = 0), 1 = Im."""
    return n * n + (0 if m == 0 else 2 * m - 1 + part)


def setup(level, n_max, quad):
    mesh = SphereMesh.icosahedral(level, radius=1.0)
    ops = ManifoldOperators(mesh, dtype=T64, poisson=False)
    ops.coboundary_form = True
    cov = SpectralCover(mesh, n_max, quad=quad, dtype=T64) if n_max else None
    return mesh, ops, cov


def speed(tend, true, w):
    r = float((w * tend * true).sum() / (w * true * true).sum())
    return r, float(torch.sqrt((w * (tend - r * true) ** 2).sum() / (w * true * true).sum()))


def damping(out, k=2.0, tau=3 * 3600.0, a=6.371e6):
    """(5) amplitude damping per day of the core's ∇⁴ on ζ (cell values) by degree: the mesh's (Δ + μ₁)², the exact
    one, and the cover's scale-selective form (cover_dissipation = k). Added to OUT.json under "damping"."""
    from types import SimpleNamespace

    from ncore.dynamics.sigma import SigmaPrimitiveEquations

    mesh = SphereMesh.icosahedral(4, radius=a)
    ops = ManifoldOperators(mesh, dtype=T64, poisson=False)
    cov = SpectralCover(mesh, 30, quad=2, dtype=T64)
    nu = 1.0 / (tau * ops.lambda_max ** 2)
    x1 = torch.as_tensor(mesh.xyz, dtype=T64).T / a  # n = 1
    mu1 = float(-(ops.mass * ops.laplacian(x1) * x1).sum() / (ops.mass * x1 * x1).sum())
    kil = lambda y: ops.laplacian(y) + mu1 * y  # noqa: E731
    core = SimpleNamespace(ops=ops, mu1=mu1, cover=cov, cover_dissipation=k)
    rows = {"n": [], "mesh": [], "exact": [], "cover_k": []}
    for n in range(2, 31):
        b = cov.Bc[:, cov.degree == n].T
        rq = lambda f: float((ops.mass * f(b) * b).sum() / (ops.mass * b * b).sum()) * nu * 86400  # noqa: E731
        rows["n"].append(n)
        rows["mesh"].append(rq(lambda y: kil(kil(y))))
        rows["exact"].append(nu * ((n * (n + 1) - mu1 * a * a) / a ** 2) ** 2 * 86400)
        rows["cover_k"].append(rq(lambda y: SigmaPrimitiveEquations._cover_hyper(core, y)))
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["damping"] = {"k": k, "tau_s": tau, "per_day": rows}
    json.dump(res, open(out, "w"))
    for i, n in enumerate(rows["n"]):
        if n in (6, 12, 16, 20, 24, 28, 30):
            print(f"(5) n {n}: mesh ∇⁴ {rows['mesh'][i]:.3f}/day  exact {rows['exact'][i]:.3f}  cover k={k:g} {rows['cover_k'][i]:.4f}")


def pair(out, seeds=4):
    """(6) the term η k×u does no work: −⟨ψ, dζ⟩ − ⟨χ, dδ⟩ = 0 for any η, ψ, χ. Its residual (lumped mass, relative to
    the sum of the absolute values) when the four terms are computed all on A ("mesh"), with only −J(ψ, η) through
    the cover ("mixed", the core of §36.2) and all four on the edges of B ("pair", cover_eta). Random fields of
    degree ≤ 12 and ≤ 24, η with f. Added to OUT.json under "pair"."""
    from types import SimpleNamespace

    from ncore.dynamics.sigma import SigmaPrimitiveEquations

    a, omega = 6.371e6, 7.292e-5
    mesh = SphereMesh.icosahedral(4, radius=a)
    ops = ManifoldOperators(mesh, dtype=T64, poisson=False)
    ops.coboundary_form = True
    cov = SpectralCover(mesh, 30, quad=2, dtype=T64)
    J, D, M = ops.jacobian, ops.div_flux, ops.mass
    f = 2 * omega * torch.as_tensor(mesh.xyz[:, 2] / a, dtype=T64)
    core = SimpleNamespace(cover=cov, ops=ops, _f_hat=cov.hat(f, "point"), cover_poisson=False)
    deg = torch.as_tensor(cov.degree)
    res = {}
    for nmax in (12, 24):
        rows = {"mesh": [], "mixed": [], "pair": []}
        for seed in range(seeds):
            g = torch.Generator().manual_seed(seed)
            amp = lambda: torch.randn(cov.n_coeff, generator=g, dtype=T64) * (deg <= nmax) * (deg >= 1)  # noqa: E731
            zeta = cov.Bc @ (amp() * 1e-5)
            psi, chi = cov.B @ (amp() * 1e6), cov.B @ (amp() * 2e5)
            eta = zeta + f
            sch = {"mesh": (-J(psi, eta) - D(eta, chi), D(eta, psi) + J(eta, chi)),
                   "mixed": (-cov.jacobian(psi, zeta, "cell", J, plus=core._f_hat) - D(eta, chi), D(eta, psi) + J(eta, chi)),
                   "pair": SigmaPrimitiveEquations._eta_pair(core, psi, chi, SimpleNamespace(zeta=zeta, div=zeta * 0))}
            for k, (dz, dd) in sch.items():
                w = -(M * psi * dz).sum() - (M * chi * dd).sum()
                rows[k].append(float(w / ((M * (psi * dz).abs()).sum() + (M * (chi * dd).abs()).sum())))
        res[f"n{nmax}"] = rows
        print(f"(6) work of η k×u, n ≤ {nmax}:", {k: f"{np.mean(np.abs(v)):.1e}" for k, v in rows.items()}, flush=True)
    r = json.load(open(out)) if os.path.exists(out) else {}
    r["pair"] = res
    json.dump(r, open(out, "w"))


def main():
    out = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--pair":
        return pair(out)
    if len(sys.argv) > 2 and sys.argv[2] == "--damping":
        return damping(out)
    date = sys.argv[2] if len(sys.argv) > 2 else None
    res = {}
    if len(sys.argv) > 3 and sys.argv[3] == "--part4":  # (1)–(3) already in OUT
        res = json.load(open(out))
    else:
        mesh, ops, cov = setup(4, 30, 4)
        cov2 = SpectralCover(mesh, 30, quad=2, dtype=T64)
        x = torch.as_tensor(mesh.xyz, dtype=T64)
        V = len(x)
        M = ops.mass
        psi = -x[:, 2]  # solid-body rotation, angular speed 1 eastward: ∂x/∂t = −J(ψ, x) = −∂x/∂λ
        Bv, deg = real_harmonics(mesh.xyz, 40)
        Bv = torch.as_tensor(Bv)
        # cell values of the harmonics up to 40 for the test fields (a cover of its own, only for its Bc)
        cov40 = SpectralCover(mesh, 40, quad=4, dtype=T64)
        res["cover"] = {"n_max": 30, "coefficients": cov.n_coeff, "vertices": V, "edges": cov.n_edges,
                        "cond_point": cov.cond[0], "cond_cell": cov.cond[1], "cell_area_over_mass": cov.cell_area_over_mass}
        print("cover", res["cover"], flush=True)
        J = ops.jacobian
        schemes = {
            "first": lambda p, f, kind: J(p, f),
            "corrected": lambda p, f, kind: J(p, f + C * ops.stiffness(f)),
            "cover": lambda p, f, kind: cov.jacobian(p, f, kind, J),
            "cover_2pt": lambda p, f, kind: cov2.jacobian(p, f, kind, J),
        }
        # (1) speed
        res["speed"] = {}
        for n in range(2, 41, 2):
            row = {}
            for name, fn in schemes.items():
                for kind, basis in (("cell", cov40.Bc), ("point", Bv)):
                    if name in ("first", "corrected") and kind == "cell":
                        continue
                    rs = []
                    for mm in sorted({max(1, n // 2), n}):
                        re, im = basis[:, col(deg, n, mm, 0)], basis[:, col(deg, n, mm, 1)]
                        rs.append(speed(-fn(psi, re, kind), mm * im, M))  # ∂(Re Y)/∂t = −∂λ Re Y = m Im Y
                    row[f"{name}_{kind}"] = {"speed": float(np.mean([r[0] for r in rs])), "rest": float(np.mean([r[1] for r in rs]))}
            res["speed"][n] = row
            print(f"(1) n{n:2d} " + "  ".join(f"{k} {v['speed']:.4f}({v['rest']:.3f})" for k, v in row.items()), flush=True)
        # (2) invariants for a general flow: random ψ (n ≤ 6) with random x of n ≤ 12 and of n ≤ 24
        rng = np.random.default_rng(1)

        def rand(nmax, basis):
            c = torch.as_tensor(rng.standard_normal(basis.shape[1]) * (deg <= nmax) * (deg >= 1))
            return c

        res["invariants"] = {}
        for nx in (12, 24):
            cp, cx = rand(6, Bv), rand(nx, Bv)
            p = Bv @ cp
            row = {}
            for name, fn in schemes.items():
                for kind, basis in (("cell", cov40.Bc), ("point", Bv)):
                    if name in ("first", "corrected") and kind == "cell":
                        continue
                    f = basis @ cx
                    t = fn(p, f, kind)
                    nrm = torch.sqrt((M * t * t).sum())
                    row[f"{name}_{kind}"] = {
                        "circulation": float((M * t).sum() / torch.sqrt(M.sum()) / nrm),
                        "energy": float((M * p * t).sum() / torch.sqrt((M * p * p).sum()) / nrm),
                        "square": float((M * f * t).sum() / torch.sqrt((M * f * f).sum()) / nrm)}
            res["invariants"][f"x_n{nx}"] = row
            for k, v in row.items():
                print(f"(2) x n≤{nx} {k}: " + "  ".join(f"{a} {b:+.1e}" for a, b in v.items()), flush=True)
        # (3) the linear operator of the transport by solid-body rotation, as a dense matrix
        eye = torch.eye(V, dtype=T64)
        res["spectrum"] = {}
        scale_day = 50.0 / 6.371e6 * 86400.0
        for name, kind in (("first", "point"), ("corrected", "point"), ("cover", "cell"), ("cover", "point")):
            fn = schemes[name]
            L = torch.cat([-fn(psi, eye[a:a + 256], kind) for a in range(0, V, 256)]).T.numpy()  # columns = images
            lam = np.linalg.eigvals(L)
            key = f"{name}_{kind}"
            res["spectrum"][key] = {"max_im": float(np.abs(lam.imag).max()), "max_re": float(lam.real.max()),
                                    "min_re": float(lam.real.min()),
                                    "max_re_per_day_50ms": float(lam.real.max() * scale_day),
                                    "n_growing_1e-3_per_day": int((lam.real * scale_day > 1e-3).sum())}
            print(f"(3) {key}: fastest {np.abs(lam.imag).max():.2f}  max Re {lam.real.max():+.2e} "
                  f"({lam.real.max() * scale_day:+.4f}/day at 50 m/s)  min Re {lam.real.min():+.2e}", flush=True)
        f0 = res["spectrum"]["first_point"]["max_im"]
        res["fastest_rel"] = {k: v["max_im"] / f0 for k, v in res["spectrum"].items()}
        print("(3) fastest relative to first:", {k: round(v, 2) for k, v in res["fastest_rel"].items()}, flush=True)
        json.dump(res, open(out, "w"))
    if date is None:
        return
    # (4) barotropic vorticity equation, 10 days, against level 5 (as dual_weakness.py reference, here with the cover)
    from ncore.forecast import Forecaster, core_r
    fc = Forecaster("data/era5_5p625_daily", {"corer": "core:" + json.dumps(core_r())})
    mdl = fc.models["corer"]
    core = mdl.core
    a = float(mdl.mesh.radius)
    x0, _ = fc.initial_state(date)
    s = mdl.encode(x0)
    k5 = int(np.argmin(np.abs(core.sigma.numpy() - 0.5)))
    zA = s.zeta[0, k5].double()
    nu, mu1 = float(core.nu) * float(core.zeta_hyper_scale), float(core.mu1)
    omega = 7.292e-5

    from dual_transport import stiffness
    from dual_weakness import poisson

    def run(level, scheme, days=10, dt=1200.0):
        """Every scheme starts from the same cover function (``coef``, n ≤ 40) in its own reading of the vertex values:
        the two Jacobians at the vertices as 0-forms, the cover as cell values; the analysis uses the same reading."""
        mesh = mdl.mesh if level == 4 else SphereMesh.icosahedral(level, radius=a)
        ops = ManifoldOperators(mesh, dtype=T64, poisson=False)
        ops.coboundary_form = True
        mu = SphereMesh.from_simplicial(mesh.xyz / a, mesh.faces, 1.0)
        solve = poisson(stiffness(mu), mu.mass, a)
        inv = lambda z: torch.as_tensor(solve(z.numpy()))  # noqa: E731
        xs = torch.as_tensor(mesh.xyz / a, dtype=T64)
        f = 2 * omega * xs[:, 2]
        if scheme.startswith("cover"):
            cv = SpectralCover(mesh, 30, quad=4, dtype=T64)
            f_hat = cv.hat(f, "point")
            Bz = c40A.Bc
        else:
            Bz = torch.as_tensor(real_harmonics(mesh.xyz / a, 40)[0])
        z = Bz @ coef
        lap = ops.laplacian

        def tend(z):
            p = inv(z)
            if scheme == "first":
                j = ops.jacobian(p, z + f)
            elif scheme == "corrected":
                e = z + f
                j = ops.jacobian(p, e + C * ops.stiffness(e))
            else:
                if scheme == "cover_poisson":  # ψ of the cover's part from the cover's own Δ⁻¹
                    cv.stream(p, zeta=z)
                j = cv.jacobian(p, z, "cell", ops.jacobian, plus=f_hat)
            h = lap(z) + mu1 * z
            return -j - nu * (lap(h) + mu1 * h)
        outs = [z.clone()]
        for _ in range(days):
            for _ in range(int(round(86400 / dt))):
                k1 = tend(z); k2 = tend(z + 0.5 * dt * k1); k3 = tend(z + 0.5 * dt * k2); k4 = tend(z + dt * k3)
                z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            outs.append(z.clone())
        return torch.linalg.lstsq(Bz, torch.stack(outs).T).solution.T.numpy()  # [days+1, K40] coefficients

    c40A = SpectralCover(mdl.mesh, 40, quad=4, dtype=T64)
    coef = torch.linalg.lstsq(c40A.Bc, zA[:, None]).solution[:, 0]
    res["barotropic_fit_resid"] = float(torch.linalg.norm(c40A.Bc @ coef - zA) / torch.linalg.norm(zA))
    c30A = SpectralCover(mdl.mesh, 30, quad=4, dtype=T64)
    res["zeta0_outside_cover"] = float(torch.linalg.norm(zA - c30A.reconstruct(c30A.hat(zA, "cell"), "cell")) / torch.linalg.norm(zA))
    print("(4) analysed ζ at σ 0.5: outside the n ≤ 40 cell fit", round(res["barotropic_fit_resid"], 4),
          " outside the cover n ≤ 30", round(res["zeta0_outside_cover"], 4), flush=True)
    runs = {}
    for name, (lev, sch, dt) in {"level5_first": (5, "first", 600.0), "first": (4, "first", 1200.0),
                                 "corrected": (4, "corrected", 1200.0), "cover": (4, "cover", 1200.0),
                                 "cover_poisson": (4, "cover_poisson", 1200.0)}.items():
        runs[name] = run(lev, sch, dt=dt)
        print("(4)", name, "done", flush=True)
    bands = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40)}
    d40 = c40A.degree
    ref = runs["level5_first"]
    res["barotropic"] = {}
    for name, cf in runs.items():
        row = {}
        for b, (lo, hi) in bands.items():
            sel = (d40 >= lo) & (d40 <= hi)
            w = 1.0 / (d40[sel] * (d40[sel] + 1.0))
            ke, ker = (w * cf[:, sel] ** 2).sum(1), (w * ref[:, sel] ** 2).sum(1)
            row[b] = {"ke_over_ref": (ke / ker).tolist(),
                      "corr_with_ref": ((w * cf[:, sel] * ref[:, sel]).sum(1) / np.sqrt(ke * ker)).tolist()}
        res["barotropic"][name] = row
        print("(4)", name, {b: (round(v["ke_over_ref"][-1], 2), round(v["corr_with_ref"][5], 3), round(v["corr_with_ref"][-1], 3))
                            for b, v in row.items()}, flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
