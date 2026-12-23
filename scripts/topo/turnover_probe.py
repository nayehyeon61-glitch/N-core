"""Do the overlap and the parting of the flow say where small-scale structure is made and ended? (design.md §65.23)

The Π field's creation and annihilation at the small scales (degree bins n ≥ 13) are one matrix B_n and one covariance
Q_n per degree, with a map of gains by latitude and season: the same everywhere along a latitude circle, whatever the
flow does there. The question of this probe is whether the state of the larger flow says more, before anything is built
into the core. Two kinds of places are told apart, both read from the large scales (n ≤ 12) of the start state:

  parting   where the flow pulls neighbouring air apart at an exponential rate: strain beats rotation (Okubo 1970,
            Weiss 1991: W = S² − ζ² > 0), the saddles of the streamfunction (the cols between its lows and highs)
  overlap   where it holds air together: rotation beats strain (W < 0), the inside of the closed contours of a low or
            a high; how deep that structure is, is its persistence (the 0-dimensional persistent homology of ψ′)

Gradients and second derivatives are read from a local quadratic fit of a field over the two rings of neighbours of
every vertex, in the tangent plane (exact for a quadratic at the 12 five-fold vertices too, where the cotangent
Laplacian applied twice is not): with u = −ψ_y, v = ψ_x the strain rate is S² = (ψ_xx − ψ_yy)² + 4ψ_xy², and the
frontogenesis of the temperature by that flow is F = −[T_x T_y (ψ_xx − ψ_yy) + (T_y² − T_x²) ψ_xy] / |∇T|
(Petterssen 1936; positive where the flow squeezes the isotherms together).

  build   the features of the start state and the band fields of every day of the collections of
          ``residual_memory.py collect --state`` (the start state x′, the one-day residual y of the law world)
  fit     out of sample (one year left out in turn), for ζ at σ 0.5 and T at σ 0.83 and the bands n13–20, n21–30:
          level     how well the features say how much small-scale energy the atmosphere holds at a place (ERA5 alone)
          return    how fast that energy returns to the level the features give (ERA5 alone): the turnover rate
          creation  how well they say where the one-day residual of the law world is large (what the Π noise must make)
          gain      where the core has too little or too much amplitude at its own structures after a day

    python scripts/topo/turnover_probe.py build --out runs/topo/turnover
    python -I scripts/topo/turnover_probe.py fit --out runs/topo/turnover
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
A_EARTH = 6.371e6
BANDS = {"n13-20": (13, 20), "n21-30": (21, 30)}
FIELDS = {"zeta500": 7, "temp850": 23}  # rows of the packed state: ζ of the layer σ 0.5, T of the layer σ 0.83
COLLECTIONS = ["runs/topo/memory_15", "runs/topo/memory_16", "runs/topo/memory_all"]
SMOOTH = 8  # the local energy of a band is its square under a heat kernel of this degree (about 2500 km across)


def geometry(a):
    """Vertices, edges, faces and areas of the mesh, the map of the 5.625° grid onto it and one mode basis; built from
    the law world once and kept in ``<out>/geo.npz`` (the collections hold only their own modes)."""
    path = os.path.join(a.out, "geo.npz")
    if not os.path.exists(path):
        import torch
        sys.path.insert(0, os.path.join(ROOT, "scripts/topo"))
        import residual_memory as rm
        fc, pi, _ = rm.world(argparse.Namespace(world=a.world, data=a.data))
        m = fc.models["w"]
        rdt = (m.remap.to_mesh_S if m.remap.sparse else m.remap.to_mesh_T).dtype
        g2m = m.remap.scalar_to_mesh(torch.eye(32 * 64, dtype=rdt).reshape(-1, 32, 64)).double().T
        area = m.core.ops.mass.double()
        os.makedirs(a.out, exist_ok=True)
        np.savez(path, xyz=np.asarray(m.mesh.xyz), lat=np.asarray(m.mesh.lat), lon=np.asarray(m.mesh.lon),
                 edges=np.asarray(m.mesh.edges), faces=np.asarray(m.mesh.faces), sigma=m.core.sigma.cpu().numpy(),
                 area=(area / area.sum()).numpy(), g2m=g2m.numpy().astype(np.float32),
                 fwd=pi.fwd.double().cpu().numpy(), inv=pi.inv.double().cpu().numpy(), deg=pi.deg.cpu().numpy())
    return dict(np.load(path))


class Mesh:
    """The scalar calculus of the probe: gradient and Hessian of a vertex field from a quadratic fit over two rings
    of neighbours (in an orthonormal frame of the tangent plane, unit m⁻¹ and m⁻²), projections onto bins of degrees
    and a heat-kernel smoothing through one mode basis."""

    def __init__(self, g):
        import scipy.sparse as sp
        xyz = g["xyz"] / np.linalg.norm(g["xyz"], axis=1, keepdims=True)
        V = len(xyz)
        self.fwd, self.inv, self.deg = g["fwd"], g["inv"], g["deg"]
        self.area, self.lat, self.lon, self.edges = g["area"], g["lat"], g["lon"], g["edges"]
        self.V = V
        nb = [set() for _ in range(V)]
        for i, j in self.edges.tolist():
            nb[i].add(j)
            nb[j].add(i)
        rows, cols, vals = [], [], [[] for _ in range(5)]
        for v in range(V):
            ring = set(nb[v])
            for w in nb[v]:
                ring |= nb[w]
            ring.discard(v)
            ring = np.array(sorted(ring))
            p = xyz[v]
            e1 = np.cross([0.0, 0.0, 1.0], p)
            e1 = np.cross([1.0, 0.0, 0.0], p) if np.linalg.norm(e1) < 1e-6 else e1
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(p, e1)
            d = xyz[ring] - p
            x, y = d @ e1 * A_EARTH, d @ e2 * A_EARTH  # orthographic = normal coordinates to second order
            P = np.linalg.pinv(np.stack([x, y, 0.5 * x * x, x * y, 0.5 * y * y], 1))  # [5, ring]
            rows += [v] * (len(ring) + 1)
            cols += ring.tolist() + [v]
            for k in range(5):
                vals[k] += P[k].tolist() + [-P[k].sum()]
        self.D = [sp.coo_matrix((np.array(vv), (rows, cols)), shape=(V, V)).tocsr() for vv in vals]

    def jet(self, f):
        """f_x, f_y, f_xx, f_xy, f_yy of [..., V] in the vertex's own tangent frame."""
        F = f.reshape(-1, self.V).T
        return [np.asarray(D @ F).T.reshape(f.shape) for D in self.D]

    def band(self, f, lo, hi):
        m = (self.deg >= lo) & (self.deg <= hi)
        return (f @ self.fwd[:, m]) @ self.inv[m]

    def smooth(self, f, n=SMOOTH):
        w = np.exp(-self.deg * (self.deg + 1.0) / (n * (n + 1.0)))
        return ((f @ self.fwd) * w) @ self.inv

    def inv_lap(self, f, hi=12):
        """Δ⁻¹ of the degrees 1…hi (there the bins of the mesh are the degrees of the sphere)."""
        m = (self.deg >= 1) & (self.deg <= hi)
        n = self.deg[m]
        return ((f @ self.fwd[:, m]) * (-(A_EARTH ** 2) / (n * (n + 1.0)))) @ self.inv[m]

    def flow(self, zeta, temp=None):
        """Of a vorticity field of the large scales: ψ, speed, strain rate S and the Okubo–Weiss index
        (S² − ζ²)/(S² + ζ²) ∈ [−1 (rotation: overlap), +1 (strain: parting)]; with a temperature field also |∇T|
        and the frontogenesis of T by this flow."""
        psi = self.inv_lap(zeta)
        px, py, pxx, pxy, pyy = self.jet(psi)
        S2 = (pxx - pyy) ** 2 + 4 * pxy ** 2
        out = [psi, np.sqrt(px ** 2 + py ** 2), np.sqrt(S2), (S2 - zeta ** 2) / (S2 + zeta ** 2 + 1e-30)]
        if temp is not None:
            tx, ty = self.jet(temp)[:2]
            G = np.sqrt(tx ** 2 + ty ** 2)
            out += [G, -(tx * ty * (pxx - pyy) + (ty ** 2 - tx ** 2) * pxy) / (G + 1e-12)]
        return out


def self_test(M):
    """Solid-body rotation has no strain; ψ = c sinφ cosφ sinλ is a pure deformation 2c/a² at (0°, 0°) (u = −cx/a²,
    v = cy/a²: the air is squeezed along x and drawn out along y), so a temperature gradient along x sharpens at the
    rate c/a² and one along y weakens at the same rate; the trace of the fitted Hessian is the Laplacian."""
    Om = 7.292e-5
    z = 2 * 0.1 * Om * np.sin(M.lat)
    psi, spd, S, ow = M.flow(z[None])
    out = {"solid_body_strain_over_vorticity": float(np.sqrt((S ** 2 * M.area).sum() / (z ** 2 * M.area).sum())),
           "solid_body_strain_max_over_vorticity_max": float(S.max() / np.abs(z).max()),
           "solid_body_speed_equator": float(spd[0][np.abs(M.lat) < 0.05].mean()), "expected_speed": 0.1 * Om * A_EARTH}
    for n in (2, 6, 12):
        m = np.where(M.deg == n)[0][:3]
        Y = M.inv[m]
        j = M.jet(Y)
        lap = j[2] + j[4]
        out[f"laplacian_n{n}_relative_rms_error"] = float(np.sqrt(((lap * A_EARTH ** 2 / (-n * (n + 1)) - Y) ** 2 * M.area).sum()
                                                             / (Y ** 2 * M.area).sum()))
    c = 1e7
    psi2 = c * np.sin(M.lat) * np.cos(M.lat) * np.sin(M.lon)
    z2 = -6 * psi2 / A_EARTH ** 2
    k = int(np.argmin(M.lat ** 2 + M.lon ** 2))
    east = np.cos(M.lat) * np.sin(M.lon)  # x/a and y/a near (0°, 0°)
    north = np.sin(M.lat)
    for name, T in (("squeezed", -east), ("stretched", -north)):
        _, _, S2, ow2, G, F = M.flow(z2[None], T[None] * A_EARTH)
        out[f"deformation_frontogenesis_{name}_over_expected"] = float(F[0, k] / (G[0, k] * c / A_EARTH ** 2))
    out["deformation_strain_at_origin_over_expected"] = float(S2[0, k] / (2 * c / A_EARTH ** 2))
    out["deformation_index_at_origin"] = float(ow2[0, k])
    out["deformation_gradT_over_expected"] = float(G[0, k])
    return out


def ph_fields(M, psi, nb):
    """Of one streamfunction field [V]: the depth of the low and of the high whose closed contours hold a vertex, the
    persistence of the pairs put at their saddles, and a count of the pairs that are about to end or have just begun
    (persistence below the median), put at their saddle and their centre."""
    from ncore.manifold.persistence import basin_persistence, lower_star_pairs
    out = []
    sad, young = np.zeros(M.V), np.zeros(M.V)
    for s in (1.0, -1.0):
        f = s * psi
        out.append(basin_persistence(f, M.edges, nb))
        pr = np.asarray(lower_star_pairs(f, M.edges)).reshape(-1, 2)
        if len(pr):
            p = f[pr[:, 1]] - f[pr[:, 0]]
            np.add.at(sad, pr[:, 1], p)
            lowp = p < np.median(p)
            np.add.at(young, pr[lowp, 1], 1.0)
            np.add.at(young, pr[lowp, 0], 1.0)
    return out[0], out[1], sad, young


def moisture(a, dates, M, g2m):
    """q at 850 hPa and the kinematic ω at 700 hPa (−∫D dp from the top) of ERA5 on the start days, on the mesh."""
    lev = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0]) * 100
    lat = np.deg2rad(-87.1875 + 5.625 * np.arange(32))
    cos = np.cos(lat)[None, None, :, None]
    q8, w7 = [], []
    cache = {}
    for d in dates:
        y, k = d.year, (d - dt.date(d.year, 1, 1)).days
        if y not in cache:
            cache.clear()
            cache[y] = [np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r") for v in "uvq"]
        u, v, q = (np.asarray(x[k], dtype=np.float64)[None] for x in cache[y])  # [1, 13, 32, 64]
        dudl = np.fft.irfft(np.fft.rfft(u, axis=-1) * (1j * np.arange(33)), n=64, axis=-1)
        D = (dudl + np.gradient(v * cos, lat, axis=2)) / (A_EARTH * cos)
        om = -np.concatenate([D[:, :1] * lev[0], np.cumsum(0.5 * (D[:, 1:] + D[:, :-1]) * np.diff(lev)[None, :, None, None], 1)
                              + D[:, :1] * lev[0]], 1)
        q8.append(q[0, 10].reshape(-1) @ g2m.T)
        w7.append(om[0, 9].reshape(-1) @ g2m.T)
    return np.stack(q8), np.stack(w7)


def build(a):
    g = geometry(a)
    M = Mesh(g)
    test = self_test(M)
    print(json.dumps(test, indent=1), flush=True)
    from ncore.manifold.persistence import neighbours
    import torch
    nb = neighbours(M.edges, M.V)
    xbar = torch.load(os.path.join(ROOT, a.tables), map_location="cpu")["xbar"].double().numpy()  # [3, 27, V]
    g2m = g["g2m"].astype(np.float64)
    sgn = np.sign(M.lat + 1e-12)
    for c in a.collections:
        Z = np.load(os.path.join(ROOT, c, "residual.npz"), allow_pickle=True)
        X = np.load(os.path.join(ROOT, c, "state_reg.npy"), mmap_mode="r")
        inv = Z["inv"].astype(np.float64)
        days = [dt.date.fromisoformat(str(d)) for d in Z["dates"]]  # the day the residual belongs to
        start = [d - dt.timedelta(days=1) for d in days]            # the start of that one-day forecast
        doy = np.array([(d - dt.date(d.year, 1, 1)).days + 1 for d in start])
        ang = 2 * np.pi * doy / 365.25
        seas = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)  # [T, 3]
        rows = sorted(set(FIELDS.values()) | {4, 7, 10, 20, 23, 26})
        xv = {r: np.asarray(X[:, 0, r], dtype=np.float64) @ inv for r in rows}  # the anomaly x′ on the vertices [T, V]
        yv = {r: Z["y"][:, r].astype(np.float64) @ inv for r in FIELDS.values()}
        full = lambda r: xv[r] + seas @ xbar[:, r]  # noqa: E731
        feat, names = [], []

        def add(n, f):
            names.append(n)
            feat.append(np.asarray(f, dtype=np.float32))

        psi_anom = None
        TL = M.band(full(23), 0, 12)  # T of the layer σ 0.83, large scales
        for tag, r in (("5", 7), ("8", 10)):  # ζ of the layers σ 0.5 and σ 0.83, large scales of the whole state
            zL = M.band(full(r), 0, 12)
            psi, spd, S, ow, G, F = M.flow(zL, TL)
            add("logS" + tag, np.log(S + 1e-7))
            add("ow" + tag, ow)
            add("cyc" + tag, zL * sgn * 1e5)
            add("spd" + tag, spd)
            if r == 7:
                psi_anom = M.inv_lap(M.band(xv[r], 0, 12))
            else:
                add("logG8", np.log(G + 1e-8))
                add("fronto8", F * 1e10)
        for fn, r in FIELDS.items():  # the energy of the next larger band of the same field: what a cascade draws on
            e = M.smooth(M.band(xv[r], 6, 12) ** 2)
            add("logE612_" + fn, 0.5 * np.log(np.maximum(e, 1e-3 * e.mean())))
        q8, w7 = moisture(a, start, M, g2m)
        add("q850", q8 * 1e3)
        add("w700", w7)
        add("moist_ascent", q8 * 1e3 * np.maximum(-w7, 0.0))
        # the topology of each parameter (large scales of its anomaly): the depth of the low and of the high a vertex
        # lies in, the persistence of the pairs at their saddles, the pairs about to end or just begun
        qs = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)
        q_anom = q8 - qs @ np.linalg.lstsq(qs, q8, rcond=None)[0]
        north = M.lat >= 0
        params = [("psi25", M.inv_lap(M.band(xv[4], 0, 12)), True), ("psi50", psi_anom, True),
                  ("psi83", M.inv_lap(M.band(xv[10], 0, 12)), True), ("t50", M.band(xv[20], 0, 12), False),
                  ("t83", M.band(xv[23], 0, 12), False), ("ps", M.band(xv[26], 0, 12), False),
                  ("q85", M.band(q_anom, 0, 12), False), ("psi50full", M.inv_lap(xv[7], hi=30), True)]
        for pn, f, swap in params:  # ψ low = cyclone in the north, ψ high in the south: named by the rotation
            sd = float(np.sqrt((f ** 2 * M.area).sum(1).mean()))
            ph = np.stack([np.stack(ph_fields(M, x / sd, nb)) for x in f])  # [T, 4, V]
            lo, hi = (np.where(north, ph[:, 0], ph[:, 1]), np.where(north, ph[:, 1], ph[:, 0])) if swap else (ph[:, 0], ph[:, 1])
            add(f"ph_{pn}_low", lo)
            add(f"ph_{pn}_high", hi)
            add(f"ph_{pn}_saddle", M.smooth(ph[:, 2], 12))
            add(f"ph_{pn}_young", M.smooth(ph[:, 3], 12))
        out = {"features": np.stack(feat, 1), "names": np.array(names), "doy": doy, "dates": np.array([str(d) for d in days])}
        for fn, r in FIELDS.items():
            for bn, (lo, hi) in BANDS.items():
                out[f"a_{fn}_{bn}"] = M.band(xv[r], lo, hi).astype(np.float32)  # the band of the start state
                out[f"y_{fn}_{bn}"] = M.band(yv[r], lo, hi).astype(np.float32)  # … of the one-day residual
        name = os.path.basename(c.rstrip("/"))
        np.savez(os.path.join(a.out, f"feat_{name}.npz"), **out)
        print(name, out["features"].shape, "saved", flush=True)
    json.dump(test, open(os.path.join(a.out, "self_test.json"), "w"), indent=1)


COVER_NODES = np.deg2rad([0.0, 30.0, 60.0, 90.0])
STATE = ["logS5", "ow5", "cyc5", "spd5", "logS8", "ow8", "cyc8", "spd8", "logG8", "fronto8", "q850", "w700",
         "moist_ascent"]
TOPO1 = ["ph_psi50_low", "ph_psi50_high", "ph_psi50_saddle", "ph_psi50_young"]  # one parameter: the flow at σ 0.5


def cover(lat, doy):
    """The cover of the creation map: hats over |latitude| times the season in the hemisphere's own phase [T, V, 12]."""
    al = np.abs(lat)
    hats = np.stack([np.interp(al, COVER_NODES, np.eye(4)[k]) for k in range(4)], -1)  # [V, 4]
    ang = 2 * np.pi * np.asarray(doy) / 365.25
    sg = np.sign(lat + 1e-12)
    seas = np.stack([np.ones((len(ang), len(lat))), np.cos(ang)[:, None] * sg, np.sin(ang)[:, None] * sg], -1)  # [T, V, 3]
    return (hats[None, :, :, None] * seas[:, :, None, :]).reshape(len(ang), len(lat), 12)


def nll_fit(X, r, Xt, hidden=0, epochs=5, seed=0):
    """log σ²(X) of a zero-mean Gaussian for the samples r, by maximum likelihood: linear (L-BFGS) or a small MLP
    (Adam); returns the predicted log σ² of the fit and of the test samples."""
    import torch
    torch.manual_seed(seed)
    X, r, Xt = (torch.as_tensor(v, dtype=torch.float32) for v in (X, r, Xt))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Xt = (X - mu) / sd, (Xt - mu) / sd
    r2 = r * r
    b0 = torch.log(r2.mean())
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden),
                                  torch.nn.SiLU(), torch.nn.Linear(hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
        n, bs = len(X), 16384
        for ep in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                k = perm[i:i + bs]
                s = (net(X[k]).squeeze(-1) + b0).clamp(b0 - 8, b0 + 8)
                loss = 0.5 * (s + r2[k] * torch.exp(-s)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        f = lambda Z: torch.cat([(net(Z[i:i + 262144]).squeeze(-1) + b0).clamp(b0 - 8, b0 + 8) for i in range(0, len(Z), 262144)])  # noqa: E731
    else:
        wv = torch.zeros(X.shape[1], requires_grad=True)
        bv = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([wv, bv], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            s = (X @ wv + bv + b0).clamp(b0 - 8, b0 + 8)
            loss = 0.5 * (s + r2 * torch.exp(-s)).mean() + 1e-4 * (wv * wv).sum()
            loss.backward()
            return loss
        opt.step(closure)
        f = lambda Z: (Z @ wv + bv + b0).clamp(b0 - 8, b0 + 8)  # noqa: E731
    with torch.no_grad():
        return f(X).numpy(), f(Xt).numpy()


def score(s_fit, L_fit, s_test, L_test, r_test):
    """Of a predicted log σ² on the left-out year: the share of the variance of the log local energy L it explains
    (after a straight-line calibration on the fit years), and its mean negative log-likelihood."""
    c = np.polyfit(s_fit, L_fit, 1)
    res = L_test - np.polyval(c, s_test)
    return {"r2": float(1 - res.var() / L_test.var()), "nll": float(0.5 * np.mean(s_test + r_test ** 2 * np.exp(-s_test)))}


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    g = geometry(a)
    M = Mesh(g)
    names = [os.path.basename(c.rstrip("/")) for c in a.collections]
    D = [dict(np.load(os.path.join(a.out, f"feat_{n}.npz"), allow_pickle=True)) for n in names]
    fn = [str(x) for x in D[0]["names"]]
    col = lambda d, ks: np.stack([d["features"][:, fn.index(k)] for k in ks], -1)  # noqa: E731  [T, V, k]
    floor = lambda e: np.maximum(e, 1e-3 * e.mean())  # noqa: E731
    out = {"collections": names, "features": fn, "self_test": json.load(open(os.path.join(a.out, "self_test.json")))}
    for field in FIELDS:
        for band in BANDS:
            key = f"{field} {band}"
            if a.only and key != a.only:
                continue
            res = out[key] = {}
            A = [d[f"a_{field}_{band}"].astype(np.float64) for d in D]   # start state [T, V]
            Y = [d[f"y_{field}_{band}"].astype(np.float64) for d in D]   # one-day residual of the law world
            # the days i with a next day: start a_i, truth a_{i+1}, residual y_i, forecast a_{i+1} − y_i
            Tn = [len(x) - 1 for x in A]
            st = [x[:-1] for x in A]
            tr = [x[1:] for x in A]
            rs = [y[:-1] for y in Y]
            fc = [t - r for t, r in zip(tr, rs)]
            E = lambda X: [floor(M.smooth(x * x)) for x in X]  # noqa: E731  local energy
            Es = E(st)
            # the standing part of the residual (its mean and annual cycle at every vertex) is the source's business,
            # not the noise's: it is fitted on the fit years and taken out of every year
            ang = [2 * np.pi * d["doy"][:-1] / 365.25 for d in D]
            sb = [np.stack([np.ones_like(x), np.cos(x), np.sin(x)], 1) for x in ang]

            def without_standing(idx):
                c = np.linalg.lstsq(np.concatenate([sb[i] for i in idx]), np.concatenate([rs[i] for i in idx]), rcond=None)[0]
                return [r - b @ c for r, b in zip(rs, sb)]
            res["standing_share_of_residual"] = float(1 - sum((r * r).sum() for r in without_standing(range(len(D))))
                                                      / sum((r * r).sum() for r in rs))
            cat = lambda X: np.concatenate([x.reshape(-1) for x in X])  # noqa: E731
            res["amplitude_after_a_day"] = float(np.sqrt(sum((f * f).sum() for f in fc) / sum((t * t).sum() for t in tr)))
            res["correlation_forecast_truth"] = float(sum((f * t).sum() for f, t in zip(fc, tr))
                                                      / np.sqrt(sum((f * f).sum() for f in fc) * sum((t * t).sum() for t in tr)))
            res["residual_over_truth_variance"] = float(sum((r * r).sum() for r in rs) / sum((t * t).sum() for t in tr))
            cov = [cover(M.lat, d["doy"][:-1]) for d in D]
            own = [0.5 * np.log(e)[..., None] for e in Es]
            big = [col(d, [f"logE612_{field}"])[:-1] for d in D]
            sta = [col(d, STATE)[:-1] for d in D]
            # the topology of all parameters at the large scales; that of the whole field only for the residual (in
            # the level it would hold the band it is asked about)
            large = [n for n in fn if n.startswith("ph_") and "full" not in n]
            top1 = [col(d, TOPO1)[:-1] for d in D]
            top = [col(d, large)[:-1] for d in D]
            topf = [col(d, [n for n in fn if n.startswith("ph_")])[:-1] for d in D]
            flat = lambda X: [x.reshape(-1, x.shape[-1]) for x in X]  # noqa: E731
            cov, own, big, sta, top1, top, topf = map(flat, (cov, own, big, sta, top1, top, topf))
            folds = []
            for k in range(len(D)):
                tr_i = [i for i in range(len(D)) if i != k]
                fo = {"left_out": names[k]}
                rk = without_standing(tr_i)
                for task, target, Eloc, extra in (("level", st, Es, None), ("creation", rk, E(rk), own)):
                    r_fit, r_test = cat([target[i] for i in tr_i]), target[k].reshape(-1)
                    L_fit, L_test = np.log(cat([Eloc[i] for i in tr_i])), np.log(Eloc[k]).reshape(-1)
                    sub = np.random.default_rng(0).random(len(r_fit)) < a.fit_share  # neighbours say nearly the same
                    # the place: the fit years' mean local energy at the vertex (a map without the season)
                    place = np.log(np.mean([Eloc[i].mean(0) for i in tr_i], 0))
                    pl = lambda i: np.repeat(place[None], Tn[i], 0).reshape(-1, 1)  # noqa: E731
                    tp_ = top if extra is None else topf
                    groups = {"cover": lambda i: [cov[i]],
                              "cover+place": lambda i: [cov[i], pl(i)],
                              "cover+flow": lambda i: [cov[i], sta[i], big[i]],
                              "cover+topology of one": lambda i: [cov[i], top1[i]],
                              "cover+topology": lambda i: [cov[i], tp_[i]],
                              "cover+flow+topology": lambda i: [cov[i], sta[i], big[i], tp_[i]]}
                    if extra is not None:  # the band's own energy at the start: noise in proportion to what is there
                        groups["cover+own"] = lambda i: [cov[i], extra[i]]
                        groups["cover+flow+own"] = lambda i: [cov[i], sta[i], big[i], extra[i]]
                        groups["cover+flow+topology+own"] = lambda i: [cov[i], sta[i], big[i], tp_[i], extra[i]]
                    ft = fo[task] = {}
                    for gn, gf in groups.items():
                        Xf = np.concatenate([np.concatenate(gf(i), 1) for i in tr_i]).astype(np.float32)
                        Xt = np.concatenate(gf(k), 1).astype(np.float32)
                        for kind, hidden in (("linear", 0), ("mlp", 64)):
                            if hidden == 0 and gn not in ("cover", "cover+place", "cover+own", "cover+flow", "cover+flow+topology"):
                                continue
                            if hidden and gn in ("cover", "cover+place", "cover+own"):
                                continue
                            sf, stt = nll_fit(Xf[sub], r_fit[sub], Xt, hidden=hidden)
                            ft[f"{gn} [{kind}]"] = score(sf, L_fit[sub], stt, L_test, r_test)
                            if task == "level" and gn == "cover+flow+topology" and kind == "mlp":
                                lev_test, lev_cal = stt, np.polyfit(sf, L_fit[sub], 1)
                            if task == "level" and gn == "cover" and kind == "linear":
                                cov_test, cov_cal = stt, np.polyfit(sf, L_fit[sub], 1)
                    print(key, names[k], task, {n: round(v["r2"], 3) for n, v in ft.items()}, flush=True)
                # return: how long a departure of the local energy from its level lasts, for the level of the cover and
                # for the level the flow gives (both of the left-out year, the level read on each day's own state)
                Lk = np.log(Es[k])
                for nm, s_, c_ in (("cover", cov_test, cov_cal), ("flow", lev_test, lev_cal)):
                    dev = Lk - np.polyval(c_, s_).reshape(Lk.shape)
                    fo[f"return_{nm}"] = {"departure_sd": float(dev.std()),
                                          "lag1": float(np.corrcoef(dev[:-1].ravel(), dev[1:].ravel())[0, 1]),
                                          "lag2": float(np.corrcoef(dev[:-2].ravel(), dev[2:].ravel())[0, 1])}
                folds.append(fo)
            res["folds"] = folds
            for task in ("level", "creation"):
                res[task] = {n: {m: float(np.mean([f[task][n][m] for f in folds])) for m in ("r2", "nll")}
                             | {"r2_min": float(min(f[task][n]["r2"] for f in folds)),
                                "r2_max": float(max(f[task][n]["r2"] for f in folds))} for n in folds[0][task]}
            for nm in ("return_cover", "return_flow"):
                res[nm] = {m: float(np.mean([f[nm][m] for f in folds])) for m in folds[0][nm]}
            # parting and overlap side by side: classes of the Okubo–Weiss index of the layer σ 0.5 at the start
            ow = np.concatenate([d["features"][:-1, fn.index("ow5")].reshape(-1) for d in D])
            lat = np.concatenate([np.repeat(np.abs(M.lat)[None], n, 0).reshape(-1) for n in Tn])
            ra = without_standing(range(len(D)))
            t_, f_, r_, s_ = cat(tr), cat([t - r for t, r in zip(tr, ra)]), cat(ra), cat(st)
            mid = (lat > np.deg2rad(25)) & (lat < np.deg2rad(70))
            rows = []
            for lo, hi in ((-1.01, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.01)):
                m = mid & (ow > lo) & (ow <= hi)
                beta = float((t_[m] * f_[m]).sum() / (f_[m] ** 2).sum())
                rows.append({"index": [max(lo, -1.0), min(hi, 1.0)], "share_of_samples": float(m.sum() / mid.sum()),
                             "energy_at_start": float((s_[m] ** 2).mean()), "energy_next_day": float((t_[m] ** 2).mean()),
                             "forecast_energy": float((f_[m] ** 2).mean()), "residual_energy": float((r_[m] ** 2).mean()),
                             "beta": beta, "renewed_share": float(((t_[m] - beta * f_[m]) ** 2).mean() / (t_[m] ** 2).mean())})
            res["by_okubo_weiss_midlatitudes"] = rows
            print(key, json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1)[:3000], flush=True)
    name = "turnover.json" if not a.only else "turnover_" + a.only.replace(" ", "_") + ".json"
    json.dump(out, open(os.path.join(a.out, name), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["build", "fit"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/turnover"))
    ap.add_argument("--collections", nargs="+", default=COLLECTIONS)
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/law.arg"))
    ap.add_argument("--tables", default="runs/topo/memory_all/pi_cmap2JMq.pt", help="for the seasonal mean state x̄")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--fit-share", type=float, default=0.3, help="fit: share of the (day, vertex) samples of the fit years")
    ap.add_argument("--only", default=None, help='fit: one field and band, e.g. "zeta500 n13-20" (its own output file)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"build": build, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
