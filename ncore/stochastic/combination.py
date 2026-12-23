"""The combinations of the flow as a cover of the sphere (design.md §65.23).

A combinatorial-complex network on the core's own mesh, after Wachira, Liu, Su, Tong, Wang & Wei 2026
(arXiv:2609.25453): the Hodge components of the data are the channels, messages pass among the 0-cells and among the
2-cells of the complex with attention, and the two branches are fused by a gate. Here the complex is the icosahedral
mesh itself: its vertices are the 0-cells (5 or 6 neighbours over the edges), its triangles the 2-cells (3 neighbours
over the shared edges; their features are pushed forward from their three vertices and pulled back to the vertices
they touch). The channels are what the core carries: on the sphere a wind has no harmonic part, its divergence-free
part is the vorticity of every layer, and the scalars come as they are.

The network gives every vertex a soft membership z in K combinations (a partition of unity that moves with the
weather: the calm interior of an anticyclone, a front, a moist ascent, …) and every combination a factor on the
variance of the noise (``scripts/topo/combo_net.py`` fits it to the one-day residual of the law world).

``CombinationCover`` evaluates the memberships inside the core, from the mode coefficients of the Π field's state:
the cover over which ``ncore.stochastic.attractor.AttractorControl`` measures and controls the level of the
attractor, in place of the fixed hats over latitude.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

A_EARTH = 6.371e6
YEAR_DAYS = 365.25
COVER_NODES = (0.0, 30.0, 60.0, 90.0)
# the channels the cover can build from the Π field's state: name → (field, layer, factor); the layers are those of
# the thirteen-layer core (σ 0.25, 0.5, 0.83)
ANOMALY = {"zeta25": ("zeta", 4, 1e5), "zeta50": ("zeta", 7, 1e5), "zeta83": ("zeta", 10, 1e5), "t50": ("temp", 7, 1.0),
           "t83": ("temp", 10, 1.0), "lnps": ("lnps", 0, 1e2)}
STREAM = {"psi50_whole": ("zeta", 7), "psi83_whole": ("zeta", 10)}
ENERGY = {"zeta500": ("zeta", 7), "temp850": ("temp", 10)}


def tables(g) -> dict:
    """The neighbourhoods of the complex as padded index tables, from ``g`` with "xyz" [V, 3], "edges" [E, 2] and
    "faces" [F, 3]: a vertex and its neighbours [V, 7], a triangle and its neighbours [F, 4], the vertices of a
    triangle [F, 3], the triangles at a vertex [V, 6] (masks for the twelve five-fold vertices)."""
    V, F = len(g["xyz"]), np.asarray(g["faces"])
    nb = [[v] for v in range(V)]
    for i, j in np.asarray(g["edges"]).tolist():
        nb[i].append(j)
        nb[j].append(i)
    vf = [[] for _ in range(V)]
    edge_faces = {}
    for f, tri in enumerate(F.tolist()):
        for k in range(3):
            vf[tri[k]].append(f)
            edge_faces.setdefault(tuple(sorted((tri[k], tri[(k + 1) % 3]))), []).append(f)
    fn = [[f] for f in range(len(F))]
    for fs in edge_faces.values():
        if len(fs) == 2:
            fn[fs[0]].append(fs[1])
            fn[fs[1]].append(fs[0])

    def pad(rows, k):
        idx = np.array([r + [r[0]] * (k - len(r)) for r in rows])
        mask = np.array([[True] * len(r) + [False] * (k - len(r)) for r in rows])
        return torch.as_tensor(idx), torch.as_tensor(mask)
    return {"vnb": pad(nb, 7), "fnb": pad(fn, 4), "fv": torch.as_tensor(F), "vf": pad(vf, 6)}


class CellAttention(nn.Module):
    """An attention step and a feed-forward step among the cells of one rank (eqs. 3.20–3.21 of the paper)."""

    def __init__(self, d: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.scale = d ** -0.5

    def forward(self, x, nb, mask):  # x [B, N, d]; nb, mask [N, k] (first column: the cell itself)
        h = self.n1(x)
        hn = h[:, nb]  # [B, N, k, d]
        att = (self.q(h).unsqueeze(2) * self.k(hn)).sum(-1) * self.scale
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + (att.unsqueeze(-1) * self.v(hn)).sum(2)
        return x + self.ff(self.n2(x))


class ComboNet(nn.Module):
    """Channels on the vertices [B, V, C] → the membership of every vertex in K combinations [B, V, K] and the log
    factor on the variance of every target [B, V, n_out]."""

    def __init__(self, n_in: int, n_out: int, tab: dict, d: int = 32, blocks: int = 2, combos: int = 8):
        super().__init__()
        for k, v in tab.items():
            if isinstance(v, tuple):
                self.register_buffer(k, v[0], persistent=False)
                self.register_buffer(k + "_mask", v[1], persistent=False)
            else:
                self.register_buffer(k, v, persistent=False)
        self.embed = nn.Linear(n_in, d)
        self.b0 = nn.ModuleList([CellAttention(d) for _ in range(blocks)])
        self.push = nn.Linear(2 * d, d)
        self.b2 = nn.ModuleList([CellAttention(d) for _ in range(blocks)])
        self.gate = nn.Linear(2 * d, d)
        self.code = nn.Linear(d, combos)
        self.level = nn.Parameter(0.1 * torch.randn(combos, n_out))

    def forward(self, x):
        h = self.embed(x)
        for b in self.b0:
            h = b(h, self.vnb, self.vnb_mask)
        hv = h[:, self.fv]  # the three vertices of every triangle [B, F, 3, d]
        g = self.push(torch.cat([hv.mean(2), hv.amax(2)], -1))
        for b in self.b2:
            g = b(g, self.fnb, self.fnb_mask)
        gf = g[:, self.vf] * self.vf_mask[..., None]  # the triangles at every vertex [B, V, 6, d]
        gv = gf.sum(2) / self.vf_mask.sum(-1, keepdim=True)
        a = torch.sigmoid(self.gate(torch.cat([h, gv], -1)))
        z = self.code(a * h + (1 - a) * gv).softmax(-1)
        return z, torch.log(z @ torch.exp(self.level))


class CombinationCover(nn.Module):
    """The memberships of every vertex in the combinations of a fitted ``ComboNet``, from the mode coefficients of
    the Π field's anomaly.

    ``file``: what ``combo_net.py fit`` wrote ("state", "mu", "sd", "channels", "args"; a path or the dict); ``g``:
    the mesh ("xyz", "edges", "faces", "lat" in radians); ``fwd`` [V, M], ``inv`` [M, V], ``deg`` [M]: the Π field's
    modes; ``xbar`` [3, P, V]: its seasonal mean state; ``rows``: its rows {field: slice}; ``smooth``: the degree of
    the heat kernel under which a band's square is its local energy."""

    def __init__(self, file, g, fwd, inv, deg, xbar, rows, smooth: int = 8):
        super().__init__()
        d = torch.load(file, map_location="cpu", weights_only=False) if isinstance(file, str) else file
        self.names = [n for n in d["channels"] if n != "cover"]
        self.n_cover = len(d["channels"]) - len(self.names)
        known = set(ANOMALY) | set(STREAM) | {"t83_whole"} | {f"logE_{f}_n{lo}-{hi}" for f in ENERGY for lo, hi in
                                                              ((6, 12), (13, 20), (21, 30))}
        bad = [n for n in self.names if n not in known]
        if bad:
            raise ValueError(f"channels the core's state cannot give: {bad}")
        if self.n_cover not in (0, 12):
            raise ValueError("the cover features must be the twelve of the creation map (or none)")
        for f in ("zeta", "temp"):
            if rows[f].stop - rows[f].start != 13:
                raise ValueError("the channels name the layers of the thirteen-layer core")
        self.rows = rows
        a = d["args"]
        net = ComboNet(len(d["channels"]), d["state"]["level"].shape[1], tables(g), d=int(a["width"]),
                       blocks=int(a["blocks"]), combos=int(a["combos"]))
        net.load_state_dict(d["state"])
        self.net = net.eval().requires_grad_(False)
        self.K = int(a["combos"])
        dt = inv.dtype
        self.register_buffer("mu", torch.as_tensor(np.asarray(d["mu"]), dtype=torch.float32), persistent=False)
        self.register_buffer("sd", torch.as_tensor(np.asarray(d["sd"]), dtype=torch.float32), persistent=False)
        self.fwd, self.inv = fwd, inv
        deg = torch.as_tensor(deg).double()
        band = lambda lo, hi: ((deg >= lo) & (deg <= hi)).to(dt)  # noqa: E731
        self.register_buffer("large", band(0, 12), persistent=False)
        self.register_buffer("bands", torch.stack([band(6, 12), band(13, 20), band(21, 30)]), persistent=False)
        self.register_buffer("heat", torch.exp(-deg * (deg + 1.0) / (smooth * (smooth + 1.0))).to(dt), persistent=False)
        lap = torch.where((deg >= 1) & (deg <= 12), -(A_EARTH**2) / (deg * (deg + 1.0)).clamp_min(1.0), torch.zeros_like(deg))
        self.register_buffer("inv_lap", lap.to(dt), persistent=False)
        self.register_buffer("xbar_m", (torch.as_tensor(xbar).to(dt) @ fwd), persistent=False)  # [3, P, M]
        lat = torch.as_tensor(np.asarray(g["lat"])).double()
        al = torch.rad2deg(lat.abs()).numpy()
        hats = np.stack([np.interp(al, COVER_NODES, np.eye(4)[k]) for k in range(4)], -1)  # [V, 4]
        self.register_buffer("hats", torch.as_tensor(hats, dtype=torch.float32), persistent=False)
        self.register_buffer("sign", torch.sign(lat + 1e-12).float(), persistent=False)

    @classmethod
    def of_field(cls, core, pi, file, **kw):
        """The cover on the mesh of ``core`` with the modes and the mean state of the Π field ``pi``."""
        mesh = core.ops.mesh
        g = {"xyz": np.asarray(mesh.xyz), "edges": np.asarray(mesh.edges), "faces": np.asarray(mesh.faces),
             "lat": np.asarray(mesh.lat)}
        return cls(file, g, pi.fwd, pi.inv, pi.deg, pi.xbar, pi.rows, **kw)

    def channels(self, cx: torch.Tensor, doy) -> torch.Tensor:
        """[B, V, C] (float32, not yet normalised) from the anomaly's mode coefficients [B, P, M] and the 0-based
        days of the year (one per state, or one per initial state with the members next to each other)."""
        B = cx.shape[0]
        d = torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        if len(d) not in (1, B):
            if B % len(d):
                raise ValueError(f"doy of length {len(d)} for a batch of {B}")
            d = d.repeat_interleave(B // len(d))
        ang = 2 * math.pi * d / YEAR_DAYS
        basis = torch.stack([torch.ones_like(ang), torch.cos(ang), torch.sin(ang)], -1).to(cx)  # [B or 1, 3]
        row = lambda f, l: self.rows[f].start + l  # noqa: E731
        out = []
        for n in self.names:
            if n in ANOMALY:
                f, l, s = ANOMALY[n]
                x = s * ((cx[:, row(f, l)] * self.large) @ self.inv)
            elif n in STREAM:
                f, l = STREAM[n]
                whole = cx[:, row(f, l)] + basis @ self.xbar_m[:, row(f, l)]
                x = 1e-7 * ((whole * self.inv_lap) @ self.inv)
            elif n == "t83_whole":
                whole = cx[:, row("temp", 10)] + basis @ self.xbar_m[:, row("temp", 10)]
                x = (((whole * self.large) @ self.inv) - 270.0) / 10.0
            else:  # logE_<field>_n<lo>-<hi>: the local energy of a band
                f, b = n[5:].rsplit("_n", 1)
                bi = [(6, 12), (13, 20), (21, 30)].index(tuple(int(v) for v in b.split("-")))
                xb = (cx[:, row(*ENERGY[f])] * self.bands[bi]) @ self.inv
                e = ((xb.square() @ self.fwd) * self.heat) @ self.inv
                x = 0.5 * torch.log(torch.maximum(e, 1e-3 * e.mean(-1, keepdim=True)))
            out.append(x.float())
        x = torch.stack(out, -1)  # [B, V, C]
        if self.n_cover:
            a1 = (2 * math.pi * (d + 1.0) / YEAR_DAYS).float()  # the fit counted the days of the year from 1
            seas = torch.stack([torch.ones(len(a1), len(self.sign)), torch.cos(a1)[:, None] * self.sign,
                                torch.sin(a1)[:, None] * self.sign], -1)  # [B or 1, V, 3]
            cov = (self.hats[None, :, :, None] * seas[:, :, None, :]).reshape(len(a1), -1, 12)
            x = torch.cat([x, cov.expand(B, -1, -1)], -1)
        return x

    @torch.no_grad()
    def forward(self, cx: torch.Tensor, doy, chunk: int = 16) -> torch.Tensor:
        """z [B, K, V] (the dtype of ``cx``): a partition of unity over the combinations at every vertex."""
        x = (self.channels(cx, doy) - self.mu) / self.sd
        z = torch.cat([self.net(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])
        return z.transpose(1, 2).to(cx.dtype)
