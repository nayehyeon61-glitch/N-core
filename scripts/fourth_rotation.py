"""The rotation through the fourth direction of the 600-cell (design.md §45).

A rotation of R⁴ has two rates in two orthogonal planes. The Earth's rotation is the plane (x, y); the other plane is
(z, w): the polar axis and the fourth direction along which the 600-cell stacks the shells A, B, rhombi (§43). With
the velocity 1-form ω = ⟨Gx, dx⟩ of a rotation G, dω is a constant 2-form:

    Earth   Ω  in (x, y):  dω = 2Ω  dx∧dy   → inside a shell: 2Ω sin φ dA, the Coriolis term the core has
    fourth  Ω₄ in (w, z):  dω = 2Ω₄ dw∧dz   → nothing inside a shell; on the faces spanned by an A edge and the link to
                                              the same vertex one shell further: 2Ω₄ cos φ, meridional wind ↔ fourth

    python -I scripts/fourth_rotation.py forms --out docs/results/fourth/forms.json
        the two 2-forms on the 600-cell's 720 edges and 1,200 triangles (Stokes, shells, the isoclinic case)
    python -I scripts/fourth_rotation.py jw --ratios 0 0.02 0.1 1 --out docs/results/fourth/jw.json
        Jablonowski–Williamson on the dual core with Ω₄/Ω = ratios: the steady state (the grid's own seed) and the wave
        (the physical instability, JW06's 1 m/s bump)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def plane(p, q):
    """The generator of the rotation that turns axis p towards axis q (ω = x_p dx_q − x_q dx_p, dω = 2 dx_p∧dx_q)."""
    G = np.zeros((4, 4))
    G[q, p], G[p, q] = 1.0, -1.0
    return G


def forms():
    from ncore.manifold.cell600 import Cell600

    c = Cell600()
    X = c.vertices  # [120, 4]: (w, x, y, z)
    th = c.arc
    earth, fourth = plane(1, 2), plane(0, 3)
    out = {"commute": float(np.abs(earth @ fourth - fourth @ earth).max())}
    E, T = c.edges, c.triangles
    chi = c.chi

    def edge_int(G):  # along the great-circle arc a → b: (θ / sin θ) bᵀ G a
        return th / np.sin(th) * np.einsum("ei,ij,ej->e", X[E[:, 1]], G, X[E[:, 0]])

    def circ(G):  # around the triangle (i, j, k), arcs
        f = lambda a, b: th / np.sin(th) * np.einsum("ti,ij,tj->t", X[b], G, X[a])  # noqa: E731
        return f(T[:, 0], T[:, 1]) + f(T[:, 1], T[:, 2]) + f(T[:, 2], T[:, 0])

    def proj_area(p, q):  # signed area of the flat triangle's projection on the plane (p, q)
        a, b, d = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        return 0.5 * ((b - a)[:, p] * (d - a)[:, q] - (b - a)[:, q] * (d - a)[:, p])

    same = (chi[T[:, 0]] == chi[T[:, 1]]) & (chi[T[:, 1]] == chi[T[:, 2]])
    for name, G, (p, q) in (("earth", earth, (1, 2)), ("fourth", fourth, (0, 3))):
        cc = circ(G)
        st = 2 * proj_area(p, q) * th / np.sin(th)
        out[name] = {"stokes_max_error": float(np.abs(cc - st).max()),
                     "in_shell_triangles": int(same.sum()), "cross_shell_triangles": int((~same).sum()),
                     "in_shell_max_circulation": float(np.abs(cc[same]).max()),
                     "cross_shell_max_circulation": float(np.abs(cc[~same]).max()),
                     "in_shell_rms": float(np.sqrt(np.mean(cc[same] ** 2))),
                     "cross_shell_rms": float(np.sqrt(np.mean(cc[~same] ** 2)))}
        ei = edge_int(G)
        sh = chi[E[:, 0]] == chi[E[:, 1]]
        samedir = np.einsum("ei,ei->e", c.direction[E[:, 0]], c.direction[E[:, 1]]) > 0.999
        link = (~sh) & samedir  # the same vertex one shell further
        out[name]["edges"] = {"in_shell": int(sh.sum()), "same_vertex_links": int(link.sum()),
                              "in_shell_rms": float(np.sqrt(np.mean(ei[sh] ** 2))),
                              "same_vertex_link_rms": float(np.sqrt(np.mean(ei[link] ** 2))),
                              "same_vertex_link_max": float(np.abs(ei[link]).max())}
        if name == "fourth":  # the flow along the link is sin(χ_a + …): ∝ sin φ of the vertex
            w0, w1 = X[E[link, 0]], X[E[link, 1]]
            pred = th / np.sin(th) * (w1[:, 3] * w0[:, 0] - w1[:, 0] * w0[:, 3])
            out[name]["edges"]["link_flow_formula_error"] = float(np.abs(ei[link] - pred).max())
            # in-shell fourth circulation of the earth's in-shell triangles = the Coriolis parameter: 2 sin φ × area
    # in a shell the Earth's form is the planetary vorticity: circulation / (spherical area on the shell) = 2 sin φ
    tri = T[same]
    a, b, d = X[tri[:, 0], 1:], X[tri[:, 1], 1:], X[tri[:, 2], 1:]
    flat = 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1)
    nz = np.cross(b - a, d - a)[:, 2] / (2 * flat)
    st = 2 * proj_area(1, 2)[same]
    out["earth"]["in_shell_is_coriolis_max_error"] = float(np.abs(np.abs(st) - 2 * np.abs(nz) * flat).max())
    # the isoclinic case Ω₄ = ±Ω about an axis n: left/right multiplication by exp(θ n); the 600-cell returns to
    # itself after 36° about a 5-fold axis (A), 60° about a 3-fold (B), 90° about a 2-fold (rhombus) axis
    iso = {}
    key = {tuple(np.round(v, 6)) for v in X}
    for label, sh_chi, step in (("5-fold (A)", 36, 36.0), ("3-fold (B)", 60, 60.0), ("2-fold (rhombus)", 90, 90.0)):
        n = c.direction[c.shell(sh_chi)[0]]
        Ge = np.zeros((4, 4))  # rotation about n in the shell: x ↦ n × x
        Ge[1:, 1:] = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        G4 = np.zeros((4, 4))  # the plane (w, n): w towards n
        G4[1:, 0], G4[0, 1:] = n, -n
        res = {}
        for sgn in (1, -1, 0):
            R = expm(np.radians(step) * (Ge + sgn * G4)) if sgn else expm(np.radians(2 * step) * Ge)
            Y = X @ R.T
            res["Ω₄ = +Ω" if sgn == 1 else "Ω₄ = −Ω" if sgn == -1 else "Ω₄ = 0 (2 steps)"] = bool(
                all(tuple(np.round(v, 6) + 0.0) in key for v in np.round(Y, 6)))
        res["commute"] = float(np.abs(Ge @ G4 - G4 @ Ge).max())
        res["square_is_minus_identity"] = float(np.abs((Ge + G4) @ (Ge + G4) + np.eye(4)).max())
        iso[label] = res
    out["isoclinic_maps_600cell_to_itself"] = iso
    return out


def jw(ratios, days_steady, days_wave, gamma_h=None):
    from dual_consistency import jw_steady
    from ncore.forecast import core_d

    specs = {}
    for r in ratios:
        kw = core_d()
        if r:
            kw["dual_variables"]["fourth_rotation"] = float(r)
            if gamma_h:
                kw["dual_variables"]["fourth_gamma"] = 1.0 / (gamma_h * 3600.0)
        specs[f"ratio_{r:g}"] = "core:" + json.dumps(kw)
    res = {"steady": jw_steady(days_steady, names=specs), "wave": jw_steady(days_wave, names=specs, perturb=True)}
    for case in res.values():
        for v in case.values():
            for k in ("final_ps_hpa", "lat", "lon"):
                v.pop(k, None)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forms")
    f.add_argument("--out", required=True)
    j = sub.add_parser("jw")
    j.add_argument("--ratios", type=float, nargs="+", default=[0, 0.02, 0.1, 1])
    j.add_argument("--days-steady", type=int, default=20)
    j.add_argument("--days-wave", type=int, default=12)
    j.add_argument("--gamma-h", type=float, default=None, help="lifetime (hours) of the fourth velocity; none: kept")
    j.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res = forms() if a.cmd == "forms" else jw(a.ratios, a.days_steady, a.days_wave, a.gamma_h)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    if a.cmd == "forms":
        print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
