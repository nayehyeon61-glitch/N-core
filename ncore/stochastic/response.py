"""The core's day as a linear map, and its inverse (design.md §65.30).

A constant source f (per day, the 27 rows of the Π field in the mesh's modes) leaves, after 6, 12, 18 and 24 h,

    e_h = Σ_b R_h,b(n) · b(f),        b(f) = f, ∂_λf, μf, μ∂_λf, μ²f, μ²∂_λf        (μ = sin φ)

in the state: one matrix per degree n and block, measured from forecasts with random pushes (``day_frame.py response``).
What a source leaves is carried along by the wind of its day, so the matrices know little of it at small scales (after
24 h 0.45 of the variance of ζ's response at n 13–20). In the moving frame (``moving_response.py``) the blocks read the
source where the day's own flow has brought it, f̄_h = (1/h) ∫₀ʰ S_{h−s} f ds with S_τ the transport over τ by the rotational
wind of the row's layer (``Carrier``: departure points and weights on the mesh), and R_h,b(n) holds what is left: growth,
damping, and what one row makes in the others (0.62).
``DayResponse`` applies R and its transpose and answers the question of a weak-constraint assimilation whose model error
is constant over the day (Trémolet 2006; Evensen 2009, ch. 12): which source g explains the errors e of the day's four
analyses, if sources are drawn from N(0, S(n)) and what a constant source cannot say has the variance N,

    g = argmin  (e − R g)ᵀ N⁻¹ (e − R g) + gᵀ S⁻¹ g,

or a draw from that posterior (perturb and solve: the answer to e less a drawn (g₀, η₀)'s errors, plus g₀), whose
covariance over many days is S and not the smaller one of the answers themselves.
"""
from __future__ import annotations

import math

import numpy as np
import torch

BLOCKS = ("f", "df", "mf", "mdf", "mmf", "mmdf")


def projection(inv) -> np.ndarray:
    """[V, M]: from values on the V cells to the coefficients of the modes ``inv`` [M, V], their pseudo-inverse. On the mesh the modes are nearly
    orthogonal (condition 1.15), so their products with each other are solved for; the singular values take a minute on one thread."""
    inv = np.asarray(inv, np.float64)
    if len(inv) <= inv.shape[1]:
        try:
            fwd = np.linalg.solve(inv @ inv.T, inv).T
            if np.abs(inv @ fwd - np.eye(len(inv))).max() < 1e-9:
                return fwd
        except np.linalg.LinAlgError:  # some modes are combinations of others
            pass
    return np.linalg.pinv(inv)


def mode_operators(inv: np.ndarray, fwd: np.ndarray | None = None):
    """The multiplications by sin φ and sin² φ and the rotation ∂_λ = J(·, a² sin φ) of the mesh in the mode basis
    ``inv`` [M, V], as matrices on coefficient rows (c ↦ c @ op). ``fwd`` [V, M]: the projection (default the pseudo-inverse)."""
    from ncore.manifold import ManifoldOperators, SphereMesh
    inv = np.asarray(inv, np.float64)
    V = inv.shape[1]
    mesh = SphereMesh.icosahedral(int(round(np.log((V - 2) / 10) / np.log(4))))
    if mesh.n_vertices != V:
        raise ValueError(f"no icosahedral mesh has {V} vertices")
    ops = ManifoldOperators(mesh, poisson=False, dense=False)  # the rotation asks for the faces alone
    fwd = projection(inv) if fwd is None else np.asarray(fwd, np.float64)
    mu = np.asarray(ops.unit_xyz[:, 2], dtype=np.float64)
    rot = ops.jacobian(torch.tensor(inv), float(mesh.radius) ** 2 * ops.unit_xyz[:, 2].double()).numpy() @ fwd
    return (inv * mu) @ fwd, (inv * mu**2) @ fwd, rot


class Banded:
    """c [..., M] → c @ op for an operator that couples degrees at most ``reach`` apart, held as one dense block per
    degree (the modes come in order of degree)."""

    def __init__(self, op: np.ndarray, deg: np.ndarray, reach: int):
        if np.any(np.diff(deg) < 0):
            raise ValueError("the modes have to come in order of degree")
        near = np.abs(deg[:, None] - deg[None, :]) <= reach
        self.lost = float(((op * ~near) ** 2).sum() / (op**2).sum())  # what is left out, of the square
        self.blocks = []
        for n in np.unique(deg):
            s, t = np.where(deg == n)[0], np.where(np.abs(deg - n) <= reach)[0]
            s, t = slice(s[0], s[-1] + 1), slice(t[0], t[-1] + 1)
            self.blocks.append((s, t, *(torch.tensor(np.ascontiguousarray(x), dtype=torch.float32) for x in (op[t, s], op[s, t].T))))

    def __call__(self, c):
        out = torch.empty_like(c)
        for s, t, a, _ in self.blocks:
            out[..., s] = c[..., t] @ a
        return out

    def transpose(self, c):
        out = torch.empty_like(c)
        for s, t, _, a in self.blocks:
            out[..., s] = c[..., t] @ a
        return out


class Carrier:
    """Departure points of the mesh's cells for the winds of given vorticity rows, as indices and weights."""

    def __init__(self, inv: np.ndarray, deg: np.ndarray):
        from scipy.spatial import cKDTree

        from ncore.manifold import ManifoldOperators, SphereMesh
        inv, deg = np.asarray(inv, np.float64), np.asarray(deg)
        V = inv.shape[1]
        mesh = SphereMesh.icosahedral(int(round(np.log((V - 2) / 10) / np.log(4))))
        ops = ManifoldOperators(mesh)
        a = float(mesh.radius)
        self.x = np.asarray(ops.unit_xyz.numpy(), np.float64)
        lap = np.where(deg > 0, -(a**2) / np.maximum(deg * (deg + 1.0), 1.0), 0.0)
        psi = torch.tensor(lap[:, None] * inv)  # the streamfunction of every mode of vorticity
        # v · ∇X_i = J(ψ, X_i): the wind's components along the axes, here as angular velocity (1/s), for every mode
        self.wind = np.stack([ops.jacobian(psi, ops.unit_xyz[:, i].double()).numpy() for i in range(3)], 0).astype(np.float32)  # [3, M, V]
        self.tree = cKDTree(self.x)
        f = np.asarray(mesh.faces)
        near = [[] for _ in range(V)]
        for k, t in enumerate(f):
            for v in t:
                near[v].append(k)
        self.near = np.array([n + [n[0]] * (6 - len(n)) for n in near])
        self.faces, self.back = f, np.linalg.inv(self.x[f].transpose(0, 2, 1))

    def weights(self, p: np.ndarray):
        """p [n, 3] on the unit sphere → the corners [n, 3] of the triangle it lies in and their weights."""
        _, i = self.tree.query(p)
        k = self.near[i]  # [n, 6]: the triangles at the nearest cell
        b = np.einsum("nkij,nj->nki", self.back[k], p)
        j = b.min(-1).argmax(1)
        n = np.arange(len(p))
        w = np.clip(b[n, j], 0, None)
        return self.faces[k[n, j]], w / w.sum(-1, keepdims=True)

    def departures(self, zeta: np.ndarray, hours: float):
        """zeta [L, M] coefficients of the layers' vorticity → (corners [L, V, 3], weights [L, V, 3])."""
        dt = 3600.0 * hours
        u = np.einsum("lm,imv->lvi", zeta.astype(np.float32), self.wind).astype(np.float64)
        idx, wt = [], []
        for v in u:
            half = self.x - 0.5 * dt * v
            i, w = self.weights(half / np.linalg.norm(half, axis=1, keepdims=True))
            dep = self.x - dt * (v[i] * w[..., None]).sum(1)
            i, w = self.weights(dep / np.linalg.norm(dep, axis=1, keepdims=True))
            idx.append(i)
            wt.append(w)
        return np.stack(idx).astype(np.int16), np.stack(wt).astype(np.float32)

    def flow(self, zeta: np.ndarray):
        """The flow of a day from the coefficients [L, M] of its vorticity (mean of its first and last state), as
        ``DayResponse`` takes it: corners and weights over three and six hours, [2, L, V, 3] each."""
        (i3, w3), (i6, w6) = self.departures(zeta, 3.0), self.departures(zeta, 6.0)
        return np.stack([i3, i6]), np.stack([w3, w6])


class _Leaves(torch.autograd.Function):
    """``DayResponse.forward`` for a network behind which the loss is taken: the gradient is ``transpose``."""

    @staticmethod
    def forward(ctx, f, response, flow):
        ctx.response, ctx.flow = response, flow
        return response.forward(f, flow)

    @staticmethod
    def backward(ctx, y):
        return ctx.response.transpose(y, ctx.flow), None, None


class DayResponse:
    """``path``: what ``day_frame.py response`` (fixed frame) or ``moving_response.py fit`` (moving frame) keeps.
    Coefficients are physical (per day for sources) everywhere. ``flow`` in every method: the flow of the days for a
    response in the moving frame, (corners, weights) [B, 2, L, V, 3] from ``Carrier.flow``; None in the fixed frame."""

    def __init__(self, path: str, inv: np.ndarray | None = None, ops=None):
        z = np.load(path, allow_pickle=True)
        if tuple(z["kinds"]) != BLOCKS:
            raise ValueError("other blocks than this module reads")
        if inv is not None and np.abs(z["inv"] - inv).max() > 1e-6 * np.abs(inv).max():
            raise ValueError("the response was measured in another mode basis")
        self.deg = np.asarray(z["deg"])
        self.N, self.P, self.M = int(self.deg.max()), z["R"].shape[2] // len(BLOCKS), len(self.deg)
        sd = z["sd"].astype(np.float64)
        A = z["R"].astype(np.float64) * np.tile(sd, 4)[None, :, None] / np.tile(sd, len(BLOCKS))[None, None, :]
        self.A = torch.tensor(A, dtype=torch.float32)  # [N + 1, 4P, 6P]
        self.amp = np.where(z["amp"] > 0, z["amp"], 1.0)  # [P, N + 1]: the size of the pushes it was measured with
        at = [np.where(self.deg == n)[0] for n in range(self.N + 1)]
        self.modes = [slice(i[0], i[-1] + 1) for i in at]
        o = mode_operators(z["inv"]) if ops is None else ops
        self.mu1, self.mu2, self.rot = (Banded(np.asarray(x), self.deg, r) for x, r in zip(o, (1, 2, 0)))
        self.moving = "layers" in z.files
        if self.moving:
            self.lay = torch.tensor(np.where(z["layers"] >= 0)[0])  # the rows that a layer's wind carries
            self.stay = torch.tensor(np.where(z["layers"] < 0)[0])
            self.of = torch.tensor(z["layers"][z["layers"] >= 0])  # and their layers
            self.inv, self.fwd = torch.tensor(z["inv"]).float(), torch.tensor(z["fwd"]).float()
        self.info: dict = {}

    # ---- the source where the day's flow has brought it: [B, P, M] → the same for each of the four hours
    def _corners(self, flow, k):
        i, w = flow
        i, w = torch.as_tensor(i)[:, k][:, self.of].long(), torch.as_tensor(w)[:, k][:, self.of].float()
        return i.flatten(2), w

    @staticmethod
    def _take(x, c):  # [B, p, V] → its value at the departure points
        i, w = c
        return (x.gather(2, i).view(*w.shape) * w).sum(-1)

    @staticmethod
    def _give(y, c):  # the transpose
        i, w = c
        return torch.zeros_like(y).scatter_add_(2, i, (y[..., None] * w).flatten(2))

    def _carried(self, f, flow):
        x = f @ self.inv
        three, six = self._corners(flow, 0), self._corners(flow, 1)
        y = x[:, self.lay]
        gone = 0.25 * y + 0.5 * self._take(y, three) + 0.25 * self._take(y, six)  # the mean over the first six hours
        mean = gone
        out = []
        for k in range(4):
            if k:
                gone = self._take(gone, six)
                mean = (mean * k + gone) / (k + 1)
            z = x.clone()
            z[:, self.lay] = mean
            out.append(z @ self.fwd)
        return out

    def _carried_transpose(self, g, flow):
        three, six = self._corners(flow, 0), self._corners(flow, 1)
        z = [x @ self.fwd.T for x in g]  # [B, P, V] at each hour
        x = sum(z)
        x[:, self.lay] = 0
        back = 0.0
        for k in (3, 2, 1, 0):
            back = back + sum(z[j][:, self.lay] / (j + 1) for j in range(k, 4))
            if k:
                back = self._give(back, six)
        y = 0.25 * back + 0.5 * self._give(back, three) + 0.25 * self._give(back, six)
        x[:, self.lay] = y
        return x @ self.inv.T

    def _blocks(self, f):
        d = self.rot(f)
        return torch.cat([f, d, self.mu1(f), self.mu1(d), self.mu2(f), self.mu2(d)], 1)

    def _blocks_transpose(self, G):
        g = G.split(self.P, 1)
        return g[0] + self.mu1.transpose(g[2]) + self.mu2.transpose(g[4]) + self.rot.transpose(g[1] + self.mu1.transpose(g[3]) + self.mu2.transpose(g[5]))

    def forward(self, f: torch.Tensor, flow=None) -> torch.Tensor:
        """[B, P, M] → what it leaves after 6, 12, 18, 24 h [B, 4P, M]."""
        P = self.P
        out = torch.zeros(f.shape[0], 4 * P, self.M)
        for k, x in enumerate(self._carried(f, flow) if self.moving else [f]):
            F, r = self._blocks(x), slice(k * P, (k + 1) * P) if self.moving else slice(None)
            for n in range(1, self.N + 1):
                s = self.modes[n]
                out[:, r, s] = torch.matmul(self.A[n, r], F[..., s])
        return out

    def leaves(self, f: torch.Tensor, flow=None) -> torch.Tensor:
        """``forward`` with a gradient (sources without a global mean: degree 0 is not theirs)."""
        return _Leaves.apply(f, self, flow)

    def transpose(self, y: torch.Tensor, flow=None) -> torch.Tensor:
        """The transpose of ``forward``: [B, 4P, M] → [B, P, M]."""
        P, g = self.P, []
        for r in [slice(k * P, (k + 1) * P) for k in range(4)] if self.moving else [slice(None)]:
            G = torch.zeros(y.shape[0], len(BLOCKS) * P, self.M)
            for n in range(1, self.N + 1):
                s = self.modes[n]
                G[..., s] = torch.matmul(self.A[n, r].T, y[:, r, s])
            g.append(self._blocks_transpose(G))
        out = self._carried_transpose(g, flow) if self.moving else g[0]
        out[..., self.modes[0]] = 0
        return out

    def shape(self, L: torch.Tensor, h: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        """L(n) h per mode: L [N + 1, p, p], h [B, p, M]."""
        out = torch.zeros_like(h)
        for n in range(1, self.N + 1):
            s = self.modes[n]
            out[..., s] = torch.matmul(L[n].T if transpose else L[n], h[..., s])
        return out

    def errors(self, u: torch.Tensor, flow=None) -> torch.Tensor:
        """The errors after 6, 12, 18, 24 h [B, 4P, M] of a source u [B, P, M], or of a source and an offset
        [B, 2P, M]: an error that is there after six hours and stays, no matter of the core's own state."""
        P = self.P
        y = self.forward(u[:, :P], flow)
        return y if u.shape[1] == P else y + u[:, P:].repeat(1, 4, 1)

    def errors_transpose(self, y: torch.Tensor, rows: int, flow=None) -> torch.Tensor:
        P = self.P
        g = self.transpose(y, flow)
        return g if rows == P else torch.cat([g, y.reshape(len(y), 4, P, -1).sum(1)], 1)

    def invert(self, e, L: torch.Tensor, noise: torch.Tensor, steps: int = 60, tol: float = 1e-3, draw: torch.Generator | None = None, flow=None):
        """The source [B, P, M] that explains the errors e [B, 4P, M], or the source and the offset [B, 2P, M]. ``L``
        [N + 1, P, P] or [N + 1, 2P, 2P]: factors of their covariance L Lᵀ; ``noise`` [4P, N + 1]: the variance N of
        what they do not say. ``draw``: a draw from the posterior instead of its mean, with this generator."""
        e = torch.as_tensor(np.asarray(e), dtype=torch.float32)
        rows = L.shape[-1]
        w = noise.clamp_min(1e-300).rsqrt()[:, torch.as_tensor(self.deg)].float()  # [4P, M]
        w[:, self.modes[0]] = 0
        u0 = None
        if draw is not None:
            u0 = self.shape(L, torch.randn(e.shape[0], rows, self.M, generator=draw))
            e = e - self.errors(u0, flow) - torch.where(w > 0, torch.randn(e.shape, generator=draw) / w.clamp_min(1e-300), torch.zeros(()))
        A = lambda h: w * self.errors(self.shape(L, h), flow)  # noqa: E731
        At = lambda y: self.shape(L, self.errors_transpose(w * y, rows, flow), transpose=True)  # noqa: E731
        z = w * e
        b = At(z)
        h, r, p = torch.zeros_like(b), b.clone(), b.clone()
        dot = lambda x, y: (x * y).sum((1, 2), keepdim=True)  # noqa: E731
        rr = dot(r, r)
        r0 = rr.clamp_min(1e-30)
        for k in range(steps):
            q = At(A(p)) + p
            alpha = rr / dot(p, q).clamp_min(1e-30)
            h, r = h + alpha * p, r - alpha * q
            new = dot(r, r)
            if float((new / r0).max()) < tol**2:
                break
            p, rr = r + new / rr.clamp_min(1e-30) * p, new
        left = z - A(h)
        self.info = {"steps": k + 1, "left": (dot(left, left) / dot(z, z).clamp_min(1e-30)).flatten().numpy(), "size": float(dot(h, h).mean() / (rows * self.M))}
        u = self.shape(L, h)
        return u if u0 is None else u + u0

    def plain(self, size: np.ndarray, lam: float):
        """(L, noise) of the plain penalty λ |g / amp|² + |(e − R g) / size|²: every row and degree by itself."""
        L = torch.diag_embed(torch.tensor(self.amp.T, dtype=torch.float32))
        return L, torch.tensor(lam * np.asarray(size) ** 2)


class PastForce:
    """The random force (and offset) that made a day's four errors, for the past of the operator of the day
    (``Forecaster.pi_warm_start``).

    ``spec``: what ``day_noise.py`` keeps in a world's tables under "response": ``file`` (the response), ``S`` [N + 1, p, p]
    and ``noise`` [4P, N + 1] (the covariances of the force and offset, p = 2P, or of the force alone, p = P, and of what they
    do not say) and ``standing`` [3, 4P, M] (the errors' yearly part, no business of theirs; None for a world without
    one). The response keeps the mode basis it was measured in; fields go in and out."""

    def __init__(self, spec: dict):
        self.R = DayResponse(spec["file"])
        self.L, self.noise, self.steps = cholesky(np.asarray(spec["S"])), torch.as_tensor(spec["noise"]), int(spec.get("steps", 40))
        z = np.load(spec["file"], allow_pickle=True)
        self.inv, self.fwd = torch.tensor(z["inv"]).double(), torch.tensor(z["fwd"]).double()
        self.standing = None if spec.get("standing") is None else torch.as_tensor(spec["standing"]).double()
        self.carrier = Carrier(z["inv"], z["deg"]) if self.R.moving else None

    def force(self, e: torch.Tensor, doy: torch.Tensor, members: int = 1, generator: torch.Generator | None = None, zeta=None) -> torch.Tensor:
        """e [n, 4, P, V] → the force (and offset) [n · members, p, V] per day: the answer, or with members a draw from
        the posterior for each, their mean moved to the answer. ``zeta`` [n, L, V]: the day's vorticity (the mean of its
        first and last state), for a response in the moving frame."""
        n, _, P, V = e.shape
        c = (e.double() @ self.fwd).reshape(n, 4 * P, -1)
        if self.standing is not None:
            ang = 2 * math.pi * doy.double() / 365.25
            c = c - torch.einsum("nk,kpm->npm", torch.stack([torch.ones_like(ang), ang.cos(), ang.sin()], 1), self.standing)
        flow = None
        if self.carrier is not None:
            each = [self.carrier.flow((z.double() @ self.fwd).numpy()) for z in zeta]
            flow = tuple(torch.as_tensor(np.stack(x)) for x in zip(*each))
        u = self.R.invert(c.float(), self.L, self.noise, self.steps, flow=flow)
        if members > 1:
            gen = torch.Generator().manual_seed(int(torch.randint(2**31 - 1, (1,), generator=generator)))
            many = None if flow is None else tuple(x.repeat_interleave(members, 0) for x in flow)
            d = self.R.invert(c.float().repeat_interleave(members, 0), self.L, self.noise, self.steps, draw=gen, flow=many)
            d = d.view(n, members, d.shape[1], -1)
            d = (d - d.mean(1, keepdim=True)) * math.sqrt(members / (members - 1))
            u = (u[:, None] + d).reshape(n * members, d.shape[2], -1)
        return u.double() @ self.inv


def cholesky(S: np.ndarray, eps: float = 1e-6) -> torch.Tensor:
    """Lower factors [n, p, p] of covariances whose rows have different units (0 for the rows that hold nothing)."""
    out = np.zeros_like(S)
    for n, s in enumerate(S):
        sd = np.sqrt(np.clip(np.diag(s), 0, None))
        k = np.where(sd > 0)[0]
        if len(k):
            c = s[np.ix_(k, k)] / (sd[k, None] * sd[None, k])
            out[n][np.ix_(k, k)] = sd[k, None] * np.linalg.cholesky((c + eps * np.eye(len(c))) / (1 + eps))
    return torch.tensor(out, dtype=torch.float32)


def lifetime(lag1: float) -> float:
    """The e-folding time in days of a force whose values a day apart correlate with ``lag1``."""
    return -1.0 / math.log(max(min(lag1, 0.999), 1e-6))
