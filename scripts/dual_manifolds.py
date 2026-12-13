"""Two staggered manifolds (design.md §33): the icosahedral triangulation A (values at its vertices) and its dual B
(values at A's face circumcentres). Every A edge crosses one B edge; the pair spans a rhombus (kite), and the
rhombi tile the sphere. Tests: (1) per-rhombus interpolation from the four corners (two of A, two of B), the hinge
unfolded; (2) orthogonality of the two edges and the area identity; (3) vorticity of both manifolds from the two
edge circulations by Stokes, against the vertex-averaged operator of the core.

Usage: python scripts/dual_manifolds.py [OUT.json]"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.remap import LatLonRemap
from ncore.manifold.face_spectral import real_sh

LAT = np.linspace(-90 + 2.8125, 90 - 2.8125, 32); LON = np.arange(64) * 5.625
la, lo = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij"); la, lo = la.ravel(), lo.ravel()
pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1); wg = np.cos(la)
NMAX = 24


def sh(xyz):
    lat = np.arcsin(np.clip(xyz[:, 2], -1, 1)); lon = np.arctan2(xyz[:, 1], xyz[:, 0])
    Y, _, _, deg, _ = real_sh(NMAX, np.pi / 2 - lat, lon)
    return Y, deg


def build(level=4):
    m = SphereMesh.icosahedral(level); x = m.xyz / m.radius; F = m.faces
    p0, p1, p2 = x[F[:, 0]], x[F[:, 1]], x[F[:, 2]]
    n = np.cross(p1 - p0, p2 - p0); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign((n * p0).sum(1))[:, None]
    cc = n * (n * p0).sum(1)[:, None]          # circumcentre of a face inscribed in the unit sphere = foot of the normal
    edges = {}                                  # (i, j) → [faces]
    for f, (a, b, c) in enumerate(F):
        for i, j in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(i, j), max(i, j)), []).append(f)
    return m, x, F, n, cc, edges


def unfold(q, f, g, x, n, i, j):
    """Point q of face g's plane, turned about the shared edge (i, j) into face f's plane (the hinge connection)."""
    a = x[i]; t = x[j] - a; t /= np.linalg.norm(t)
    bf = np.cross(n[f], t); bg = np.cross(n[g], t)         # in-plane normals of the edge, f side and g side
    d = q - a
    return a + (d @ t) * t + (d @ bg) * bf                  # same edge coordinate, same distance from the edge


def bary(tri, r):
    a, b, c = tri; T = np.stack([b - a, c - a], 0)
    st = np.linalg.solve(T @ T.T, T @ (r - a)); return np.array([1 - st.sum(), st[0], st[1]])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "dual_manifolds.json"
    m, x, F, n, cc, edges = build(4)
    V, NF, NE = len(x), len(F), len(edges)
    cB = cc / np.linalg.norm(cc, axis=1, keepdims=True)    # B's vertices on the sphere
    res = {"nodes": {"A_vertices": V, "B_vertices": NF, "rhombi": NE}}
    # ---- (2) geometry of the rhombi
    ang, area = [], 0.0
    for (i, j), (f, g) in edges.items():
        cg = unfold(cc[g], f, g, x, n, i, j)
        e, es = x[j] - x[i], cg - cc[f]
        ang.append(np.degrees(np.arccos(abs(e @ es) / np.linalg.norm(e) / np.linalg.norm(es))))
        area += 0.5 * np.linalg.norm(e) * np.linalg.norm(es)
    flat = 0.5 * np.linalg.norm(np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]), axis=1).sum()
    res["geometry"] = {"angle_between_edges_deg_min": float(np.min(ang)), "angle_mean": float(np.mean(ang)),
                       "sum_half_e_estar_over_flat_area": float(area / flat)}
    print("geometry", res["geometry"], flush=True)
    # ---- (1) interpolation per rhombus
    Yg, deg = sh(pts); YA, _ = sh(x); YB, _ = sh(cB)
    W_A = np.zeros((len(pts), V + NF)); W_B = np.zeros_like(W_A)
    cen = x[F].mean(1)
    for k, q in enumerate(pts):
        for f in np.argsort(-(cen @ q))[:8]:
            r = q * ((n[f] @ x[F[f, 0]]) / (q @ n[f])); L = bary(x[F[f]], r)
            if (L >= -1e-10).all():
                break
        a, b, c = (int(v) for v in F[f])
        for i, j in ((a, b), (b, c), (c, a)):               # which third of the face (which rhombus)
            Ls = bary((x[i], x[j], cc[f]), r)
            if (Ls >= -1e-9).all():
                break
        g = [h for h in edges[(min(i, j), max(i, j))] if h != f][0]
        W_A[k, [i, j, V + f]] += Ls                          # split along A's edge: (v_i, v_j, c_f)
        cg = unfold(cc[g], f, g, x, n, i, j)
        for v in (i, j):                                     # split along B's edge: (v, c_f, c_g)
            Lt = bary((x[v], cc[f], cg), r)
            if (Lt >= -1e-9).all():
                W_B[k, [v, V + f, V + g]] += Lt
                break
        else:
            raise RuntimeError("point not in its rhombus")
    Yn = np.concatenate([YA, YB], 0)
    W_p1 = LatLonRemap(m, LAT, LON, dtype=torch.float64).to_grid_T.T.numpy()
    m5 = SphereMesh.icosahedral(5); Y5, _ = sh(m5.xyz / m5.radius)
    W_p1_5 = LatLonRemap(m5, LAT, LON, dtype=torch.float64).to_grid_T.T.numpy()

    def err(Wm, Ynodes, nn):
        s = deg == nn; d = Wm @ Ynodes[:, s] - Yg[:, s]
        return float(np.sqrt((wg[:, None] * d**2).sum() / (wg[:, None] * Yg[:, s]**2).sum()))

    res["interp"] = {}
    for nn in (4, 8, 12, 16, 20, 24):
        r = {"p1_A_only": err(W_p1, YA, nn), "split_along_A_edge": err(W_A, Yn, nn), "split_along_B_edge": err(W_B, Yn, nn),
             "rhombus_mean_of_both": err(0.5 * (W_A + W_B), Yn, nn), "p1_level5": err(W_p1_5, Y5, nn)}
        res["interp"][nn] = r
        print(f"n{nn:2d} P1 A only {r['p1_A_only']:.4f} | A-edge split {r['split_along_A_edge']:.4f}  B-edge split {r['split_along_B_edge']:.4f}"
              f"  rhombus (mean) {r['rhombus_mean_of_both']:.4f} | P1 level 5 {r['p1_level5']:.4f}", flush=True)
    # ---- (3) Stokes on both manifolds from the two edge circulations of every rhombus
    # wind of ψ = Y_n^m: u = k × ∇ψ; circulation along a chord ≈ u(mid)·chord; exact ∫ζ over a cell = ∮u·dl
    a_r = 1.0
    ek = list(edges.keys())
    mid = np.array([x[i] + x[j] for i, j in ek]); mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    lat_m = np.arcsin(mid[:, 2]); lon_m = np.arctan2(mid[:, 1], mid[:, 0])
    Ym, Yl, Yp, dg, _ = real_sh(NMAX, np.pi / 2 - lat_m, lon_m)
    east = np.stack([-np.sin(lon_m), np.cos(lon_m), 0 * lon_m], -1)
    north = np.stack([-np.sin(lat_m) * np.cos(lon_m), -np.sin(lat_m) * np.sin(lon_m), np.cos(lat_m)], -1)
    tA = np.array([x[j] - x[i] for i, j in ek])                                   # A edge chord
    tB = np.array([cB[g] - cB[f] for (f, g) in edges.values()])                   # B edge chord (f → g)
    # u = (−∂ψ/∂φ, ∂ψ/(cosφ ∂λ)) per mode
    cl = np.cos(lat_m)[:, None]
    def circ(tv):
        return (-(Yp) * (east * tv).sum(1)[:, None] + (Yl / cl) * (north * tv).sum(1)[:, None])   # [E, K]
    CA, CB = circ(tA), circ(tB)
    # ζ at B's vertices (A's faces): Stokes around the triangle with A-edge circulations
    eidx = {e: k for k, e in enumerate(ek)}
    areaF = np.zeros(NF); zB = np.zeros((NF, CA.shape[1]))
    for f, (a, b, c) in enumerate(F):
        for i, j in ((a, b), (b, c), (c, a)):
            k = eidx[(min(i, j), max(i, j))]
            zB[f] += CA[k] * (1 if i < j else -1)
        areaF[f] = 0.5 * np.linalg.norm(np.cross(x[b] - x[a], x[c] - x[a]))
    orient = np.sign(np.einsum("fi,fi->f", np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]), x[F[:, 0]]))
    zB = zB * orient[:, None] / areaF[:, None]
    # ζ at A's vertices (B's faces): Stokes around the dual cell with B-edge circulations
    zA = np.zeros((V, CB.shape[1])); areaV = np.zeros(V)
    for k, ((i, j), (f, g)) in enumerate(edges.items()):
        # B edge f → g; it runs counter-clockwise around vertex i when (x_i × (c_g − c_f))·… > 0
        s = np.sign(np.cross(cB[f] - x[i], cB[g] - x[i]) @ x[i])
        zA[i] += s * CB[k]; zA[j] -= s * CB[k]
        ar = 0.25 * np.linalg.norm(x[j] - x[i]) * np.linalg.norm(cc[g] - cc[f])   # half the rhombus to each end
        areaV[i] += ar; areaV[j] += ar
    zA = zA / areaV[:, None]
    lam = dg * (dg + 1) / a_r**2
    res["stokes"] = {}
    for nn in (4, 8, 12, 16, 20, 24):
        s = dg == nn
        exA = -lam[s] * YA[:, s]; exB = -lam[s] * YB[:, s]
        gA = float((zA[:, s] * exA).sum() / (exA**2).sum()); gB = float((zB[:, s] * exB).sum() / (exB**2).sum())
        rA = float(np.sqrt(((zA[:, s] - exA)**2).sum() / (exA**2).sum())); rB = float(np.sqrt(((zB[:, s] - exB)**2).sum() / (exB**2).sum()))
        res["stokes"][nn] = {"gain_A_vertices": gA, "gain_B_vertices": gB, "rel_err_A": rA, "rel_err_B": rB}
        print(f"n{nn:2d} Stokes ζ: gain at A vertices {gA:.3f} (err {rA:.3f}), at B vertices {gB:.3f} (err {rB:.3f})", flush=True)
    print("Σ dual areas / Σ face areas", float(areaV.sum() / areaF.sum()))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
