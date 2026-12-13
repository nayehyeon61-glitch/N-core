"""Transport on the two staggered manifolds (design.md §33.6): solid-body rotation carries Y_n^m; which scheme moves
the pattern at the right speed?

  A       the core's present Jacobian (ψ and ζ at A's 2,562 vertices)
  hex     ζ on B's faces (one value per A vertex), ψ at B's vertices: flux across a B edge = ψ difference (exact)
  tri     ζ on A's faces (one value per B vertex), ψ at A's vertices: flux across an A edge = ψ difference (exact)
  both    ζ on both manifolds, edge value from the four corners of the rhombus (¼ A pair + ¾ B pair)
  sqrt3   control: the present Jacobian on the union of both node sets (7,682 vertices, one finer triangulation)
  A+lap   control: the present Jacobian on A applied to ζ + Kζ/(4√3) (fourth-order phase speed on the same nodes)
  A5      control: the present Jacobian on mesh level 5 (10,242 vertices)

Measures: (1) the operator's speed on the mode = ⟨tendency, true tendency⟩ / ⟨true, true⟩ and the rest;
(2) the same after integrating two periods (RK4): phase speed, amplitude kept, part outside the mode;
(3) ψ recovered from ζ for the pairings that need a transfer between the manifolds; (4) what each scheme conserves
for a general flow (circulation, energy, enstrophy); (5) the fastest oscillation of each operator (time-step limit).

Usage: python scripts/dual_transport.py [OUT.json]"""
import os, sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from dual_manifolds import build

DEGS = (4, 6, 8, 10, 12, 16, 20, 24)


def ylm(n, m, xyz):
    lat = np.arcsin(np.clip(xyz[:, 2], -1, 1)); lon = np.arctan2(xyz[:, 1], xyz[:, 0])
    Y = sph_harm_y(n, m, np.pi / 2 - lat, lon)
    return Y.real.copy(), Y.imag.copy()          # Re Y, Im Y;  ∂(Re Y)/∂λ = −m Im Y


def p1_jacobian(xyz, faces, psi):
    """Sparse L with (L ζ)_i = J(ψ, ζ)_i of the core: per-face ∫dψ∧dζ shared by the three vertices, / lumped mass."""
    m = SphereMesh.from_simplicial(xyz, faces, 1.0); V = len(xyz)
    f0, f1, f2 = faces.T; a0, a1, a2 = psi[f0], psi[f1], psi[f2]
    # w_T = ½[(a1−a0)(z2−z0) − (a2−a0)(z1−z0)]
    c0 = 0.5 * (-(a1 - a0) + (a2 - a0)); c1 = -0.5 * (a2 - a0); c2 = 0.5 * (a1 - a0)
    rows = np.concatenate([np.repeat(f, 3) for f in (f0, f1, f2)])
    cols = np.concatenate([np.stack([f0, f1, f2], 1).ravel()] * 3)
    vals = np.concatenate([np.stack([c0, c1, c2], 1).ravel()] * 3) / 3
    L = sp.csr_matrix((vals, (rows, cols)), shape=(V, V))
    return sp.diags(1 / m.mass) @ L, m


def stiffness(m):
    f = m.faces; V = m.n_vertices; rows, cols, vals = [], [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        w = 0.5 * m.cot[:, c]
        rows += [f[:, a], f[:, b], f[:, a], f[:, b]]; cols += [f[:, b], f[:, a], f[:, a], f[:, b]]; vals += [-w, -w, w, w]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(V, V))


def staggered(x, F, cc, edges, psiA=None, psiB=None):
    """Finite-volume operators of the two manifolds; default ψ = −z (solid-body rotation, angular speed 1 eastward)."""
    V, NF = len(x), len(F)
    cB = cc / np.linalg.norm(cc, axis=1, keepdims=True)
    ek = np.array(list(edges.keys())); fg = np.array(list(edges.values()))
    i, j, f, g = ek[:, 0], ek[:, 1], fg[:, 0], fg[:, 1]
    mid = 0.5 * (x[i] + x[j])
    le = np.linalg.norm(x[j] - x[i], axis=1)
    ls = np.linalg.norm(cc[f] - mid, axis=1) + np.linalg.norm(cc[g] - mid, axis=1)      # unfolded dual edge
    aA = np.zeros(V); np.add.at(aA, i, 0.25 * le * ls); np.add.at(aA, j, 0.25 * le * ls); aA *= 4 * np.pi / aA.sum()
    aB = 0.5 * np.linalg.norm(np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]), axis=1); aB *= 4 * np.pi / aB.sum()
    psiA = -x[:, 2] if psiA is None else psiA; psiB = -cB[:, 2] if psiB is None else psiB
    # hexagon of vertex i: the B edge f → g runs counter-clockwise around i when s > 0; outward flux = ψ_P − ψ_Q
    s = np.sign(np.einsum("ki,ki->k", np.cross(cB[f] - x[i], cB[g] - x[i]), x[i]))
    Fhex = s * (psiB[f] - psiB[g])                                                      # out of cell i, into cell j
    # triangle f: does the A edge i → j run counter-clockwise around f? outward flux of f = t (ψ_i − ψ_j)
    cen = x[F].mean(1)
    t = np.sign(np.einsum("ki,ki->k", np.cross(x[i] - cen[f], x[j] - cen[f]), cen[f]))
    Ftri = t * (psiA[i] - psiA[j])                                                      # out of triangle f, into g
    K = len(i); k = np.arange(K); half = np.full(K, 0.5)
    PA = sp.csr_matrix((np.concatenate([half, half]), (np.concatenate([k, k]), np.concatenate([i, j]))), shape=(K, V))
    PB = sp.csr_matrix((np.concatenate([half, half]), (np.concatenate([k, k]), np.concatenate([f, g]))), shape=(K, NF))
    DA = sp.csr_matrix((np.concatenate([Fhex, -Fhex]), (np.concatenate([i, j]), np.concatenate([k, k]))), shape=(V, K))
    DB = sp.csr_matrix((np.concatenate([Ftri, -Ftri]), (np.concatenate([f, g]), np.concatenate([k, k]))), shape=(NF, K))
    DA = -sp.diags(1 / aA) @ DA; DB = -sp.diags(1 / aB) @ DB                            # tendency = −(1/A) Σ ζ_e F_out
    return dict(cB=cB, aA=aA, aB=aB, PA=PA, PB=PB, DA=DA, DB=DB, i=i, j=j, f=f, g=g)


def symbol(T, re, im, m, w):
    """tendency T of ζ = Re Y against the truth ∂ζ/∂t = −∂ζ/∂λ = m Im Y."""
    tr = m * im; r = float((w * T * tr).sum() / (w * tr * tr).sum())
    return r, float(np.sqrt((w * (T - r * tr) ** 2).sum() / (w * tr * tr).sum()))


def rk4(L, z, dt, steps):
    for _ in range(steps):
        k1 = L @ z; k2 = L @ (z + 0.5 * dt * k1); k3 = L @ (z + 0.5 * dt * k2); k4 = L @ (z + dt * k3)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def fit_phase(z, re, im, w, m, t):
    """ζ(t) ≈ α Re Y + β Im Y; the truth is cos(mt) Re Y + sin(mt) Im Y."""
    G = np.stack([re, im], 1); c = np.linalg.solve(G.T @ (w[:, None] * G), G.T @ (w * z))
    amp = float(np.hypot(*c)); ph = np.arctan2(c[1], c[0]) % (2 * np.pi)
    turns = round((m * t * 0.85 - ph) / (2 * np.pi))                    # unwrap near the expected (slow) phase
    rest = float(np.sqrt((w * (z - G @ c) ** 2).sum() / (w * re * re).sum()))
    return float((ph + 2 * np.pi * turns) / (m * t)), amp, rest


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "dual_transport.json"
    m4, x, F, nrm, cc, edges = build(4)
    S = staggered(x, F, cc, edges); cB = S["cB"]; V, NF = len(x), len(F)
    LA, mA = p1_jacobian(x, F, -x[:, 2]); LA = -LA                       # ∂ζ/∂t = −J(ψ, ζ)
    KA = stiffness(mA); LAl = LA @ (sp.identity(V) + KA / (4 * np.sqrt(3)))
    # union of both node sets as one triangulation: (v_i, c_f, c_g) and (v_j, c_g, c_f) of every rhombus
    xu = np.concatenate([x, cB]); i, j, f, g = S["i"], S["j"], S["f"], S["g"]
    Fu = np.concatenate([np.stack([i, V + f, V + g], 1), np.stack([j, V + g, V + f], 1)])
    p = xu[Fu]; flip = np.einsum("fi,fi->f", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p.sum(1)) < 0
    Fu[flip] = Fu[flip][:, [0, 2, 1]]
    LU, mU = p1_jacobian(xu, Fu, -xu[:, 2]); LU = -LU
    m5 = SphereMesh.icosahedral(5); x5 = m5.xyz / m5.radius; L5, m5u = p1_jacobian(x5, m5.faces, -x5[:, 2]); L5 = -L5
    Lhex = S["DA"] @ S["PA"]; Ltri = S["DB"] @ S["PB"]
    wA, wB = 0.25, 0.75                                                  # rhombus edge value: isotropic leading error
    Lboth = sp.bmat([[wA * S["DA"] @ S["PA"], wB * S["DA"] @ S["PB"]], [wA * S["DB"] @ S["PA"], wB * S["DB"] @ S["PB"]]]).tocsr()
    wU = np.concatenate([S["aA"], S["aB"]])
    schemes = {"A": (LA, x, mA.mass), "hex": (Lhex, x, S["aA"]), "tri": (Ltri, cB, S["aB"]), "both": (Lboth, xu, wU),
               "sqrt3": (LU, xu, mU.mass), "A+lap": (LAl, x, mA.mass), "A5": (L5, x5, m5u.mass)}
    res = {"nodes": {"A": V, "hex": V, "tri": NF, "both": V + NF, "sqrt3": V + NF, "A+lap": V, "A5": len(x5)},
           "edge_km": {"A": float(6371 * np.linalg.norm(x[i] - x[j], axis=1).mean()),
                       "B": float(6371 * np.linalg.norm(cB[f] - cB[g], axis=1).mean())}, "symbol": {}, "integrate": {}}
    print("nodes", res["nodes"], "edges km", res["edge_km"], flush=True)
    print("(1) operator speed / true (rest)   " + "  ".join(f"{k:>13s}" for k in schemes), flush=True)
    for n in DEGS:
        row = {}
        for name, (L, xyz, w) in schemes.items():
            rs = []
            for mm in sorted({n, max(1, n // 2)}):
                re, im = ylm(n, mm, xyz); rs.append(symbol(L @ re, re, im, mm, w))
            row[name] = {"speed": float(np.mean([r[0] for r in rs])), "rest": float(np.mean([r[1] for r in rs])),
                         "speed_by_m": [r[0] for r in rs]}
        res["symbol"][n] = row
        print(f"n{n:2d}                                 " + "  ".join(f"{row[k]['speed']:.3f} ({row[k]['rest']:.3f})" for k in schemes), flush=True)
    print("(2) two periods, RK4: speed / amplitude kept / part outside the mode", flush=True)
    for n in (8, 12, 16, 20):
        mm = n // 2; t = 4 * np.pi / mm; steps = int(np.ceil(t / 0.004)); row = {}
        for name, (L, xyz, w) in schemes.items():
            re, im = ylm(n, mm, xyz); z = rk4(L, re.copy(), t / steps, steps)
            sp_, amp, rest = fit_phase(z, re, im, w, mm, t); row[name] = {"speed": sp_, "amplitude": amp, "outside": rest}
        res["integrate"][n] = row
        print(f"n{n:2d} m{mm:2d}  " + "  ".join(f"{k} {row[k]['speed']:.3f}/{row[k]['amplitude']:.2f}/{row[k]['outside']:.2f}" for k in schemes), flush=True)
    # (3) ψ from ζ: the pairing needs a transfer between the manifolds
    lu = spl.splu((KA + sp.csr_matrix(np.full((V, V), 1.0 / V))).tocsc()) if V < 4000 else None
    R = sp.csr_matrix((np.repeat(S["aB"] / 3, 3), (F.ravel(), np.repeat(np.arange(NF), 3))), shape=(V, NF))   # ∫φ_i ζ, ζ ∈ P0
    res["inversion"] = {}
    for n in DEGS:
        mm = max(1, n // 2); reA, _ = ylm(n, mm, x); reB, _ = ylm(n, mm, cB); ex = -reA / (n * (n + 1))
        psiAA = lu.solve(-(mA.mass * reA)); psiAA -= (mA.mass * psiAA).sum() / mA.mass.sum()        # ζ at A → ψ at A (core)
        psiBA = lu.solve(-(R @ reB)); psiBA -= (mA.mass * psiBA).sum() / mA.mass.sum()              # ζ at B → ψ at A
        gain = lambda p: float((mA.mass * p * ex).sum() / (mA.mass * ex * ex).sum())  # noqa: E731
        # the part of ζ at B that the transfer cannot see: ζ_B − (interpolation of the vertex average back to B)
        zA = (R @ reB) / mA.mass; back = zA[F].mean(1)
        lost = float(np.sqrt((S["aB"] * (reB - back) ** 2).sum() / (S["aB"] * reB ** 2).sum()))
        res["inversion"][n] = {"psi_gain_zeta_A": gain(psiAA), "psi_gain_zeta_B": gain(psiBA), "zeta_B_unseen": lost}
        print(f"n{n:2d} ψ gain: ζ at A {gain(psiAA):.3f}   ζ at B {gain(psiBA):.3f}   part of ζ_B the vertices do not see {lost:.3f}", flush=True)
    # (4) invariants for a general flow: random smooth ψ (n ≤ 6) and ζ (n ≤ 12), independent
    rng = np.random.default_rng(0)

    def rand_field(xyz, nmax, seed):
        r = np.random.default_rng(seed); z = np.zeros(len(xyz))
        for n in range(1, nmax + 1):
            for mm in range(0, n + 1):
                re, im = ylm(n, mm, xyz); z += r.standard_normal() * re + r.standard_normal() * im
        return z

    psA, psB, psU = (rand_field(q, 6, 1) for q in (x, cB, xu)); zA, zB, zU = (rand_field(q, 12, 2) for q in (x, cB, xu))
    rel = lambda w, a, b: float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))  # noqa: E731
    one = lambda w, T: float((w * T).sum() / np.sqrt(w.sum() * (w * T * T).sum()))  # noqa: E731
    Jg, _ = p1_jacobian(x, F, psA); CA = sp.identity(V) + KA / (4 * np.sqrt(3))
    T = -(Jg @ zA); Tl = -(Jg @ (CA @ zA)); cbar = float(mA.mass.mean() / (4 * np.sqrt(3)))
    Cs = sp.identity(V) + cbar * sp.diags(1 / mA.mass) @ KA; Ts = -(Jg @ (Cs @ zA))       # one global constant: symmetric
    Sg = staggered(x, F, cc, edges, psA, psB); Tt = Sg["DB"] @ (Sg["PB"] @ zB); Th = Sg["DA"] @ (Sg["PA"] @ zA)
    res["invariants"] = {
        "A": {"circulation": one(mA.mass, T), "energy": rel(mA.mass, psA, T), "enstrophy": rel(mA.mass, zA, T)},
        "A+lap": {"circulation": one(mA.mass, Tl), "energy": rel(mA.mass, psA, Tl), "enstrophy": rel(mA.mass, zA, Tl),
                  "modified_enstrophy": rel(mA.mass, CA @ zA, Tl)},
        "A+lap_global": {"circulation": one(mA.mass, Ts), "energy": rel(mA.mass, psA, Ts), "enstrophy": rel(mA.mass, zA, Ts),
                         "modified_enstrophy": rel(mA.mass, Cs @ zA, Ts)},
        "hex": {"circulation": one(S["aA"], Th), "energy_psi_at_A": rel(S["aA"], psA, Th), "enstrophy": rel(S["aA"], zA, Th)},
        "tri": {"circulation": one(S["aB"], Tt), "energy_vertex_mean_psi": rel(S["aB"], psA[F].mean(1), Tt),
                "enstrophy": rel(S["aB"], zB, Tt)}}
    for k, v in res["invariants"].items():
        print("(4)", k, {a: f"{b:+.1e}" for a, b in v.items()}, flush=True)
    # (5) fastest oscillation under solid-body rotation (|λ|max; the explicit time step scales with its inverse)
    res["fastest"] = {}
    for name, (L, xyz, w) in list(schemes.items()) + [("A+lap_global", (LA @ Cs, x, mA.mass))]:
        lam = spl.eigs(L.asfptype() if hasattr(L, "asfptype") else L, k=1, which="LM", return_eigenvectors=False, tol=1e-6, maxiter=20000)
        res["fastest"][name] = float(abs(lam[0]))
    print("(5) fastest |λ| relative to A:", {k: round(v / res["fastest"]["A"], 2) for k, v in res["fastest"].items()}, flush=True)
    # symbol of the global-constant variant
    res["symbol_lap_global"] = {}
    for n in DEGS:
        mm = max(1, n // 2); re, im = ylm(n, mm, x); res["symbol_lap_global"][n] = symbol((LA @ Cs) @ re, re, im, mm, mA.mass)[0]
    print("(1b) A+lap with one global constant:", {n: round(v, 3) for n, v in res["symbol_lap_global"].items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
