"""Regimes of the atmosphere for a mixture of experts in the equation (design.md §62.21).

Turbulence near a wall is not one law: the viscous sublayer, the log layer and the outer layer scale differently and
the mixing length grows with the distance from the wall (Pope, Turbulent Flows, §7.1). For the atmosphere the walls
are the land and the sea surface, and the regimes are the layers near the surface, the free troposphere and the upper
layers, over land or sea, in the tropics or outside them. This module holds

* the regimes themselves (``band_of_layers``, ``horizontal_classes``),
* the regression that asks whether the regimes want different TERMS or only different strengths of the same terms
  (``grams``, ``greedy``, ``explained``; used by ``scripts/discovery/regime_budget.py``),
* the feedback text for an LLM that proposes terms for one regime (``regime_feedback``),
* the smooth gates that carry a regime into the equation itself (``gate_fields``, ``gated``, ``GATE_SETS``): a term
  Mul(Gl, g) acts over land, Mul(Gt, g) in the tropics, and with the ungated term and the product of both the four
  horizontal classes are spanned; the layers already have their own coefficient (``cz``). A mixture of experts in the
  equation is then a sparse choice among gated terms: G(x) = Σ_r w_r(x) Σ_k c_k,r(σ) g_k(x), every term with its own
  integral transfer in the core (``EquationIntegral``).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

BANDS = ("near the surface", "free troposphere", "upper layers")
HCLASS = ("sea, extratropics", "sea, tropics", "land, extratropics", "land, tropics")


def band_of_layers(sigma, lower: float = 0.8, upper: float = 0.3) -> np.ndarray:
    """The band of every layer from its σ = p/pₛ: 0 near the surface (σ ≥ lower), 1 the free troposphere, 2 the upper
    layers (σ < upper)."""
    s = np.asarray(sigma, dtype=np.float64)
    return np.where(s >= lower, 0, np.where(s >= upper, 1, 2))


def mesh_lonlat(n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude (radians) of the vertices of the icosahedral mesh with ``n_vertices`` = 10·4^level + 2."""
    from ncore.manifold.mesh import SphereMesh

    level = round(math.log((n_vertices - 2) / 10, 4))
    if 10 * 4**level + 2 != n_vertices:
        raise ValueError(f"{n_vertices} vertices are not an icosahedral mesh")
    m = SphereMesh.icosahedral(level=level)
    return np.asarray(m.lon, dtype=np.float64), np.asarray(m.lat, dtype=np.float64)


def degree_spectrum(x, lon, lat, n_max: int = 30) -> np.ndarray:
    """Share of the mean square of the fields ``x`` [..., V] at every spherical-harmonic degree 0…``n_max`` and, as the
    last entry, at the degrees above (the rest of a least-squares fit of the real harmonics on the vertices).

    The spectrum of a one-day residual is what a noise pattern has to hold (§62.22, weakness 18): one correlation
    length is one Gaussian spectrum, and a residual has more of the largest AND of the smallest scales than that."""
    try:
        from scipy.special import sph_harm_y

        def harm(n, m, colat, lon_):
            return sph_harm_y(n, m, colat, lon_)
    except ImportError:  # scipy before 1.15
        from scipy.special import sph_harm

        def harm(n, m, colat, lon_):
            return sph_harm(m, n, lon_, colat)
    x = np.asarray(x, dtype=np.float64)
    lon, colat = np.asarray(lon, dtype=np.float64), np.pi / 2 - np.asarray(lat, dtype=np.float64)
    cols, deg = [], []
    for n in range(n_max + 1):
        for m in range(n + 1):
            y = harm(n, m, colat, lon)
            cols.append(y.real if m == 0 else np.sqrt(2.0) * y.real)
            deg.append(n)
            if m:
                cols.append(np.sqrt(2.0) * y.imag)
                deg.append(n)
    Y, deg = np.stack(cols, 1), np.asarray(deg)  # [V, K], orthonormal on the sphere up to the factor 4π
    c = x @ np.linalg.pinv(Y).T  # [..., K]
    total = np.square(x).mean(-1).sum()
    power = np.zeros(n_max + 2)
    np.add.at(power, deg, np.square(c).reshape(-1, len(deg)).sum(0) / (4.0 * np.pi))
    power[-1] = np.square(x - c @ Y.T).mean(-1).sum()
    return power / max(total, 1e-300)


def horizontal_classes(lat, data_dir: str, tropics_deg: float = 25.0) -> np.ndarray:
    """The horizontal class of every mesh vertex, an index into ``HCLASS``: land (the nearest cell of the land–sea
    mask in ``data_dir``/static.npz is more than half land) or sea, tropics (|latitude| < ``tropics_deg``) or not.
    ``lat`` [V] (radians) are the vertex latitudes the data were stored with; they must be the standard mesh's."""
    lat = np.asarray(lat, dtype=np.float64)
    lon, mlat = mesh_lonlat(lat.shape[0])
    if float(np.abs(mlat - lat).max()) > 1e-5:
        raise ValueError("the data are not on the standard icosahedral mesh: the vertex longitudes are unknown")
    s = np.load(os.path.join(data_dir, "static.npz"))
    i = np.abs(s["lat"][None, :] - np.degrees(lat)[:, None]).argmin(1)
    dl = (np.degrees(lon)[:, None] - s["lon"][None, :] + 180.0) % 360.0 - 180.0
    j = np.abs(dl).argmin(1)
    land = s["land_sea_mask"][i, j] > 0.5
    trop = np.abs(np.degrees(lat)) < tropics_deg
    return land.astype(np.int64) * 2 + trop.astype(np.int64)


# the gate products of the horizontal classes: none (everywhere), land, tropics, land in the tropics
GATE_SETS = ((), ("Gl",), ("Gt",), ("Gl", "Gt"))


def gated(body: str, gates: tuple[str, ...]) -> str:
    """The term's body with the gates in front: gated("Tz", ("Gl", "Gt")) = "Mul(Gl, Mul(Gt, Tz))"."""
    for g in reversed(gates):
        body = f"Mul({g}, {body})"
    return body


def _bilinear(field: np.ndarray, grid_lat: np.ndarray, grid_lon: np.ndarray, lat_deg: np.ndarray,
              lon_deg: np.ndarray) -> np.ndarray:
    """A [lat, lon] field of a regular grid (degrees, lon periodic, lat ascending or descending) at points."""
    glat = np.asarray(grid_lat, dtype=np.float64)
    f = np.asarray(field, dtype=np.float64)
    if glat[0] > glat[-1]:
        glat, f = glat[::-1], f[::-1]
    dlon = float(grid_lon[1] - grid_lon[0])
    x = ((lon_deg - float(grid_lon[0])) % 360.0) / dlon
    j0 = np.floor(x).astype(np.int64) % f.shape[1]
    j1, tx = (j0 + 1) % f.shape[1], x - np.floor(x)
    y = np.clip(np.interp(lat_deg, glat, np.arange(glat.shape[0])), 0.0, glat.shape[0] - 1.0)  # constant past the last row
    i0 = np.minimum(np.floor(y).astype(np.int64), glat.shape[0] - 2)
    ty = y - i0
    return ((1 - ty) * ((1 - tx) * f[i0, j0] + tx * f[i0, j1]) + ty * ((1 - tx) * f[i0 + 1, j0] + tx * f[i0 + 1, j1]))


def gate_fields(lon, lat, lsm, grid_lat, grid_lon, tropics_deg: float = 25.0, width_deg: float = 5.0) -> dict:
    """The gates on the mesh, {"Gl": [V], "Gt": [V]} (float64, both in [0, 1]): Gl the land fraction (the land–sea
    mask ``lsm`` [lat, lon] of the regular grid, bilinear at the vertices ``lon``, ``lat`` in radians) and Gt =
    ½(1 − tanh((|φ| − tropics)/width)), a smooth step from 1 in the tropics to 0 outside. Smooth on purpose: a term
    switched on and off from one cell to the next would put a kink into the tendency."""
    lat_deg, lon_deg = np.degrees(np.asarray(lat, dtype=np.float64)), np.degrees(np.asarray(lon, dtype=np.float64))
    gl = np.clip(_bilinear(lsm, grid_lat, grid_lon, lat_deg, lon_deg), 0.0, 1.0)
    gt = 0.5 * (1.0 - np.tanh((np.abs(lat_deg) - tropics_deg) / width_deg))
    return {"Gl": torch.as_tensor(gl, dtype=torch.float64), "Gt": torch.as_tensor(gt, dtype=torch.float64)}


def gates_from_static(lat, data_dir: str, **kw) -> dict:
    """``gate_fields`` for data stored on the standard icosahedral mesh (vertex latitudes ``lat`` [V], radians) with the
    land–sea mask of ``data_dir``/static.npz."""
    lat = np.asarray(lat, dtype=np.float64)
    lon, mlat = mesh_lonlat(lat.shape[0])
    if float(np.abs(mlat - lat).max()) > 1e-5:
        raise ValueError("the data are not on the standard icosahedral mesh: the vertex longitudes are unknown")
    s = np.load(os.path.join(data_dir, "static.npz"))
    return gate_fields(lon, lat, s["land_sea_mask"], s["lat"], s["lon"], **kw)


def gate_products(gates: dict, sets=GATE_SETS) -> torch.Tensor:
    """[S, V]: the gate products of ``sets`` (the first, without a gate, is one everywhere)."""
    out = []
    for gs in sets:
        g = torch.ones_like(next(iter(gates.values())), dtype=torch.float64)
        for name in gs:
            g = g * gates[name].double()
        out.append(g)
    return torch.stack(out)


def damping_rate(g: torch.Tensor, ta: torch.Tensor, w: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """The relaxation hidden in a tendency g [..., V]: d(x) = Σ_s d_s b_s(x) with g ≈ −d(x)·T′ in least squares
    (cell weights w, the layer mean of T′ = ``ta`` left out), per sample. ``basis`` [S, V] are the regimes' gate
    products (or the indicators of hard classes); with the one function 1 this is the rate d = −⟨g, T′⟩/⟨T′, T′⟩ of a
    whole layer. A term times a gate is otherwise a way around the rule that a term must not merely rescale the
    anomalies (§62.19): Mul(Gt, Ta) damps the tropics and, after its layer-wide part is removed, amplifies the rest."""
    wn = w / w.sum()
    ta = ta - (ta * wn).sum(-1, keepdim=True)
    B = basis.to(g.dtype) * ta.unsqueeze(-2)  # [..., S, V]
    B = B - (B * wn).sum(-1, keepdim=True)  # the layer mean of a tendency is not part of the fit (as in the loss)
    M = torch.einsum("...sv,...tv,v->...st", B, B, wn)
    r = torch.einsum("...sv,...v,v->...s", B.expand(*torch.broadcast_shapes(B.shape[:-2], g.shape[:-1]), *B.shape[-2:]),
                     g, wn)
    S = basis.shape[0]
    M = M + 1e-12 * M.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp_min(1e-300) * torch.eye(S, dtype=M.dtype)
    c = torch.linalg.solve(M.expand(*r.shape[:-1], S, S), r.unsqueeze(-1)).squeeze(-1)  # g ≈ Σ c_s b_s T′
    return -torch.einsum("...s,sv->...v", c, basis.to(g.dtype))


def neutral_by(g: torch.Tensor, ta: torch.Tensor, w: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """g [..., V] without its layer mean and without its relaxation in every regime (``damping_rate`` over ``basis``
    [S, V]): what is left moves, converts or creates anomalies in each regime but rescales them in none. With the one
    basis function 1 this is ``noise_score.neutral_part``."""
    wn = w / w.sum()
    out = g + damping_rate(g, ta, w, basis) * (ta - (ta * wn).sum(-1, keepdim=True))
    return out - (out * wn).sum(-1, keepdim=True)


def grams_gated(e: torch.Tensor, X: torch.Tensor, ta: torch.Tensor | None, w: torch.Tensor, gates: dict,
                sets=GATE_SETS, scope: str = "regime") -> dict:
    """The normal equations of the gated pool. X [K, D, L, V] are the K terms as evaluated (nothing left out), and the
    pool is every term times every gate product of ``sets``, in the order (term 0 × sets, term 1 × sets, …). The layer
    mean of each gated term is left out and, with ``ta`` [D, L, V] (the anomalies), its relaxation: in every regime
    (``neutral_by`` over the gate products; ``scope`` "layer": only the layer-wide one, which a gated term gets
    around). The projection comes after the gate. A [D, L, 1, Kg, Kg], b [D, L, 1, Kg], ee [D, L, 1], normalised as
    ``grams`` (one horizontal class: the gates are in the terms)."""
    K, Dn, L, V = X.shape
    gp = gate_products(gates, sets)  # [S, V]
    Kg = K * gp.shape[0]
    nb = gp if scope == "regime" else gp[:1]
    A = torch.zeros(Dn, L, 1, Kg, Kg, dtype=torch.float64)
    b = torch.zeros(Dn, L, 1, Kg, dtype=torch.float64)
    ee = torch.zeros(Dn, L, 1, dtype=torch.float64)
    size = torch.zeros(Kg, dtype=torch.float64)  # the mean square of every gated term before the projection
    wn = w.double() / (V * L)
    for layer in range(L):
        x = (X[:, None, :, layer, :].double() * gp[None, :, None, :]).reshape(Kg, Dn, V)
        xc = x - (x * w).mean(-1, keepdim=True)
        size += (xc * xc * wn).sum(-1).mean(-1)
        if ta is None:
            x = x - (x * w).mean(-1, keepdim=True)
        else:
            x = neutral_by(x, ta[None, :, layer, :].double(), w.double(), nb)
        A[:, layer, 0], b[:, layer, 0], ee[:, layer, 0] = _normal(x, e[:, layer, :].double(), wn)
    return {"A": A, "b": b, "ee": ee, "size": size}


def alive(g: dict, size: torch.Tensor | None = None, tol: float = 1e-6) -> list[int]:
    """The terms the projection has left something of: mean square after it above ``tol`` times the one before
    (``size``, default ``g["size"]``). A term that IS a relaxation (Ta, Mul(Gt, Ta)) leaves only rounding, and scaled
    to unit size that rounding would be a relaxation again."""
    size = g["size"] if size is None else size
    after = g["A"].mean(0).sum((0, 1)).diagonal()
    return [i for i in range(after.shape[0]) if float(after[i]) > tol * float(size[i]) > 0]


def keep(g: dict, idx: list[int]) -> dict:
    """The normal equations of the terms ``idx`` only."""
    i = torch.as_tensor(idx)
    return {**g, "A": g["A"][..., i, :][..., :, i], "b": g["b"][..., i]}


def _normal(x: torch.Tensor, el: torch.Tensor, wn: torch.Tensor):
    """x [K, D, V], el [D, V], weights wn [V] → per day ⟨x_i x_j⟩ [D, K, K], ⟨x_i e⟩ [D, K], ⟨e e⟩ [D]."""
    xd = x.permute(1, 0, 2)  # [D, K, V]
    xw = xd * wn
    return torch.bmm(xw, xd.transpose(1, 2)), torch.bmm(xw, el[:, :, None])[:, :, 0], (el * el * wn).sum(-1)


def rescale(fit: dict, val: dict) -> tuple[dict, dict, torch.Tensor]:
    """Both sets of normal equations with every term divided by its root mean square on the fit days (conditioning)."""
    s = fit["A"].mean(0).sum((0, 1)).diagonal().clamp_min(1e-300).sqrt()  # [K]
    out = []
    for g in (fit, val):
        out.append({"A": g["A"] / (s[:, None] * s[None, :]), "b": g["b"] / s, "ee": g["ee"]})
    return out[0], out[1], s


def greedy_blocks(A: torch.Tensor, b: torch.Tensor, groups: list, blocks: list[list[int]], k: int,
                  start: list[int] | None = None) -> list[int]:
    """``greedy`` over blocks of terms that enter together (a term with all its gates): the chosen block indices.
    ``start``: terms (not blocks) that are in from the beginning."""
    pooled, sel = [(Ag, bg) for Ag, bg in _pooled(A, b, groups) if float(Ag.diagonal().sum()) > 0], []
    start = list(start or [])
    for _ in range(min(k, len(blocks))):
        best, arg = -math.inf, None
        for i in range(len(blocks)):
            if i in sel:
                continue
            s = start + [t for j in [*sel, i] for t in blocks[j]]
            g = sum(float(bg[s] @ _solve(Ag[s][:, s], bg[s])) for Ag, bg in pooled)
            if g > best:
                best, arg = g, i
        sel.append(arg)
    return sel


def grams(e: torch.Tensor, X: torch.Tensor, w: torch.Tensor, hcl, scale: torch.Tensor | None = None,
          n_class: int = len(HCLASS)) -> dict:
    """The normal equations of a regression of e [D, L, V] on the terms X [K, D, L, V], kept apart per day, layer and
    horizontal class (``hcl`` [V]): A [D, L, H, K, K] = ⟨x_i x_j⟩, b [D, L, H, K] = ⟨x_i e⟩, ee [D, L, H] = ⟨e e⟩,
    with the cell weights w [V] (mean one) and normalised so that the sum over layers and classes is the mean square
    of a day. Any regression that shares coefficients over a set of (layer, class) cells follows from sums of these.
    ``scale`` [K] divides the terms (their root mean square, for the conditioning)."""
    K, Dn, L, V = X.shape
    hcl = torch.as_tensor(np.asarray(hcl))
    scale = torch.ones(K, dtype=torch.float64) if scale is None else scale.double()
    A = torch.zeros(Dn, L, n_class, K, K, dtype=torch.float64)
    b = torch.zeros(Dn, L, n_class, K, dtype=torch.float64)
    ee = torch.zeros(Dn, L, n_class, dtype=torch.float64)
    for layer in range(L):
        xl = X[:, :, layer, :].double() / scale[:, None, None]  # [K, D, V]
        el = e[:, layer, :].double()  # [D, V]
        for h in range(n_class):
            m = hcl == h
            if not bool(m.any()):
                continue
            A[:, layer, h], b[:, layer, h], ee[:, layer, h] = _normal(xl[:, :, m], el[:, m], w[m].double() / (V * L))
    return {"A": A, "b": b, "ee": ee}


def _solve(A: torch.Tensor, b: torch.Tensor, ridge: float = 1e-9) -> torch.Tensor:
    k = A.shape[-1]
    return torch.linalg.solve(A + ridge * A.diagonal().mean().clamp_min(1e-300) * torch.eye(k, dtype=A.dtype), b)


def _pooled(A: torch.Tensor, b: torch.Tensor, groups: list) -> list:
    """The normal equations of every group of (layer, class) cells that shares its coefficients."""
    return [(sum(A[c] for c in cells), sum(b[c] for c in cells)) for cells in groups]


def greedy(A: torch.Tensor, b: torch.Tensor, groups: list, k: int, start: list[int] | None = None,
           among: list[int] | None = None) -> list[int]:
    """k terms, one at a time, each the one that adds most to the explained mean square of the fit when every group
    of cells in ``groups`` (lists of (layer, class)) has its own coefficients. A [L, H, K, K], b [L, H, K].
    ``start``: terms that are in from the beginning (not counted in k, not returned); ``among``: the candidates."""
    pooled, sel = [(Ag, bg) for Ag, bg in _pooled(A, b, groups) if float(Ag.diagonal().sum()) > 0], []
    start = list(start or [])
    cand = [i for i in (range(A.shape[-1]) if among is None else among) if i not in start]
    for _ in range(min(k, len(cand))):
        best, arg = -math.inf, None
        for i in cand:
            if i in sel:
                continue
            s = [*start, *sel, i]
            g = sum(float(bg[s] @ _solve(Ag[s][:, s], bg[s])) for Ag, bg in pooled)
            if g > best:
                best, arg = g, i
        if arg is None:
            break
        sel.append(arg)
    return sel


def explained(Af: torch.Tensor, bf: torch.Tensor, Av: torch.Tensor, bv: torch.Tensor, groups: list,
              sel: list[int]) -> torch.Tensor:
    """[Dv, L, H]: the mean square the terms ``sel`` explain on every held-out day and cell, 2 cᵀb − cᵀA c, with the
    coefficients c fitted on (Af, bf) per group. Cells outside the groups stay zero."""
    out = torch.zeros(Av.shape[:3], dtype=torch.float64)
    if not sel:
        return out
    for cells, (Ag, bg) in zip(groups, _pooled(Af, bf, groups)):
        if float(Ag.diagonal().sum()) <= 0:
            continue
        c = _solve(Ag[sel][:, sel], bg[sel])
        for cell in cells:
            Avs = Av[(slice(None), *cell)][:, sel][:, :, sel]  # [Dv, k, k]
            out[(slice(None), *cell)] = 2 * (bv[(slice(None), *cell)][:, sel] @ c) - torch.einsum("i,dij,j->d", c, Avs, c)
    return out


def regime_feedback(row: dict, global_terms: list[str]) -> str:
    """What one regime's residual says, as text for an LLM that proposes terms for that regime (``row``: an entry of
    ``regime_budget.py``'s output)."""
    return (f"Regime: {row['regime']} (model layers {row['layers'][0]}-{row['layers'][-1]}). It carries "
            f"{row['residual_share']:.1f}% of the squared one-day temperature residual. The terms of the "
            f"whole-atmosphere equation ({', '.join(global_terms)}) explain {row['S0']:.1f}% of this regime's residual "
            f"with one coefficient per layer and {row['S1']:.1f}% with coefficients of this regime's own; the best "
            f"terms chosen for this regime alone explain {row['S2']:.1f}%: {', '.join(row['terms'])}. "
            "Propose terms for THIS regime: what is special here (friction and heat exchange with the surface near "
            "the ground, moist convection in the tropics, baroclinic waves outside them, radiation aloft) and is "
            "not yet in the list.")
