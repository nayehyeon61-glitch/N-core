"""Persistent homology of a scalar field on the mesh (design.md §65): the births and deaths of its structures.

A field f on the vertices of a simplicial complex has a lower-star filtration: the sub-complex of the simplices whose
vertices all lie below a level a, for a rising. Its 0-dimensional persistent homology is exact and cheap (a union-find
over the edges sorted by their higher end): every local minimum gives birth to a component (a low: its centre value is
the birth) and the component dies where it merges into a deeper one (the saddle on the lowest path out of its basin:
the death; the elder rule). Death − birth = the persistence = how deep the low sits in its surroundings. Highs are
the same for −f. On the sphere the 1-dimensional classes of f are the 0-dimensional ones of −f (Alexander duality), so
lows and highs together are the whole persistent homology of the field.

Every birth and death is the value of f at one vertex, so the diagram is differentiable in f where the order of the
values is locally constant (Brüel-Gabrielsson et al. 2020, arXiv:1905.12200): the pairing is found on the host with
integers, the values are gathered with autograd.

    pairs = lower_star_pairs(f_numpy, edges)          # [(birth vertex, death vertex)], the global minimum left out
    D = diagram(f_torch, edges)                       # [k, 2] (birth, death), differentiable
    sliced_wasserstein(D1, D2)                        # distance of two diagrams (Carrière et al. 2017), no matching

Many fields at once, and the field that moves a pair (design.md §65.24): ``MergeForest`` finds the pairs of a batch
of fields [F, V] with tensor operations alone and keeps the merge tree in its triplet form (minimum, saddle value,
the minimum it merges into; Smirnov & Morozov 2020, "Triplet merge trees"), so that a rate per pair can be turned
into the tendency of the field that changes every pair's persistence at its own rate and nothing else:

    forest = MergeForest(mesh.edges, mesh.n_vertices)
    t = forest.lows(f)            # t.pers, t.birth, t.death, t.field, t.vertex, t.parent: one entry per minimum
    df = t.tendency(rate)         # [F, V]: d(death − birth)/dt = rate · (death − birth) for every pair
"""
from __future__ import annotations

import math

import numpy as np
import torch


def grid_edges(nlat: int, nlon: int) -> np.ndarray:
    """Edges of a triangulated lat–lon grid (vertex = j * nlon + i): zonal (periodic), meridional, one diagonal, and
    the two pole rows closed across the pole (i ↔ i + nlon/2), so the complex is a sphere."""
    j, i = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")
    idx = j * nlon + i
    e = [np.stack([idx, j * nlon + (i + 1) % nlon], -1).reshape(-1, 2)]
    e.append(np.stack([idx[:-1], idx[1:]], -1).reshape(-1, 2))
    e.append(np.stack([idx[:-1], (j[1:] * nlon + (i[1:] + 1) % nlon)], -1).reshape(-1, 2))
    for row in (0, nlat - 1):
        k = np.arange(nlon // 2)
        e.append(np.stack([row * nlon + k, row * nlon + k + nlon // 2], -1))
    e = np.concatenate(e)
    return np.unique(np.sort(e, axis=1), axis=0)


def lower_star_pairs(f: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Birth–death vertex pairs [k, 2] of the 0-dimensional lower-star persistence of ``f`` [V] on the graph
    ``edges`` [E, 2]. The oldest component (global minimum) never dies and is left out; pairs of zero persistence
    are kept out as well."""
    f = np.asarray(f, dtype=np.float64)
    V = f.shape[0]
    order = np.argsort(f, kind="stable")
    rank = np.empty(V, dtype=np.int64)
    rank[order] = np.arange(V)
    hi = np.where(rank[edges[:, 0]] > rank[edges[:, 1]], edges[:, 0], edges[:, 1])
    es = edges[np.argsort(rank[hi], kind="stable")]
    hi = hi[np.argsort(rank[hi], kind="stable")]
    parent = np.arange(V)
    low = np.arange(V)  # the minimum of the component, stored at its root

    def find(a: int) -> int:
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    out = []
    for (a, b), h in zip(es.tolist(), hi.tolist()):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        la, lb = low[ra], low[rb]
        young, old = (la, lb) if rank[la] > rank[lb] else (lb, la)  # the younger component dies (elder rule)
        if young != h:  # a component born at the edge's own higher end has zero persistence
            out.append((young, h))
        parent[ra] = rb
        low[rb] = old
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def diagram(f: torch.Tensor, edges: np.ndarray, sign: float = 1.0, min_persistence: float = 0.0):
    """(D [k, 2], pairs [k, 2]): the diagram of ``sign * f`` [V] (sign −1: highs), sorted by falling persistence.
    D is in the units of ``sign * f`` and differentiable in f."""
    g = sign * f
    pairs = lower_star_pairs(g.detach().cpu().numpy(), edges)
    idx = torch.as_tensor(pairs, device=f.device)
    D = torch.stack([g[idx[:, 0]], g[idx[:, 1]]], -1) if len(pairs) else g.new_zeros(0, 2)
    pers = D[:, 1] - D[:, 0]
    keep = torch.argsort(pers.detach(), descending=True)
    keep = keep[pers.detach()[keep] > min_persistence]
    return D[keep], pairs[keep.cpu().numpy()]


def sliced_wasserstein(D1: torch.Tensor, D2: torch.Tensor, n_dir: int = 16) -> torch.Tensor:
    """Sliced Wasserstein distance of two diagrams (Carrière, Cuturi, Oudot 2017, arXiv:1706.03358): each diagram
    is completed by the diagonal projections of the other, both are projected on ``n_dir`` directions of the
    half-circle and compared sorted (the 1-D optimal transport), so no matching is solved. Differentiable."""
    def diag(D):
        m = D.mean(-1, keepdim=True)
        return torch.cat([m, m], -1)

    A, B = torch.cat([D1, diag(D2)]), torch.cat([D2, diag(D1)])
    if A.shape[0] == 0:
        return D1.sum() * 0 + D2.sum() * 0
    th = (torch.arange(n_dir, dtype=A.dtype, device=A.device) + 0.5) * math.pi / n_dir - math.pi / 2
    w = torch.stack([torch.cos(th), torch.sin(th)])  # [2, n_dir]
    return (torch.sort(A @ w, 0).values - torch.sort(B @ w, 0).values).abs().sum(0).mean()


def total_persistence(D: torch.Tensor, p: float = 1.0) -> torch.Tensor:
    return ((D[:, 1] - D[:, 0]) ** p).sum()


def neighbours(edges: np.ndarray, V: int) -> list:
    nb = [[] for _ in range(V)]
    for a, b in np.asarray(edges).tolist():
        nb[a].append(b)
        nb[b].append(a)
    return nb


def basin_persistence(f: np.ndarray, edges: np.ndarray, nb: list | None = None) -> np.ndarray:
    """A vertex field [V]: the persistence of the low whose closed contours hold the vertex.

    The vertices enter in rising order of f. A vertex with no lower neighbour starts a component (a low); any other
    joins the component of its lowest neighbour and is labelled with that component's living minimum; where it
    joins several components the younger ones die at its value (elder rule). A vertex therefore lies inside the
    last closed contour of its label's low (it entered before that low died), and gets that low's persistence. The
    vertices of the oldest component (the surroundings every low finally merges into) get 0. Highs: pass −f.
    This is the input of the PH gate (design.md §65.4): where a structure is, and how deep it is."""
    f = np.asarray(f, dtype=np.float64)
    V = f.shape[0]
    nb = neighbours(edges, V) if nb is None else nb
    order = np.argsort(f, kind="stable").tolist()
    rank = [0] * V
    for r, v in enumerate(order):
        rank[v] = r
    parent = list(range(V))
    low = list(range(V))
    label = [0] * V
    death = {}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    fl = f.tolist()
    for v in order:
        rv = rank[v]
        below = [w for w in nb[v] if rank[w] < rv]
        if not below:
            label[v] = v
            continue
        w0 = min(below, key=rank.__getitem__)
        r0 = find(w0)
        label[v] = low[r0]
        parent[v] = r0
        for w in below:
            rw, r0 = find(w), find(v)
            if rw == r0:
                continue
            la, lb = low[rw], low[r0]
            young, old = (la, lb) if rank[la] > rank[lb] else (lb, la)
            death[young] = fl[v]
            parent[rw] = r0
            low[r0] = old
    pers = np.zeros(V)
    for m, d in death.items():
        pers[m] = d - fl[m]
    return pers[np.asarray(label)]


class TopoMeasure:
    """The topological part of the integral PINN's loss (design.md §65.3): the persistence diagrams of smooth fields
    read from a packed mesh state [B, P, V] (rows of the Π law), against those of the truth.

    Fields: the streamfunction ψ = ∇⁻² ζ of the chosen vorticity rows (its lows and highs are the cyclones and
    anticyclones; the inverse Laplacian is taken in the law's modes, so it is exact on the mesh) and the temperature
    of the chosen rows. Each field is scaled by the truth's spatial standard deviation, so the loss is in units of
    it and of comparable size for every field.

        topo = TopoMeasure(mesh.edges, fwd, inv, deg, radius, {"psi": zeta_rows, "temp": temp_rows})
        topo.loss(F, T)     # mean sliced Wasserstein distance of the diagrams (lows and highs), differentiable in F
        topo.stats(F, T)    # counts and total persistence against the truth (no gradient)
    """

    def __init__(self, edges: np.ndarray, fwd: torch.Tensor, inv: torch.Tensor, deg: torch.Tensor, radius: float,
                 rows: dict, min_persistence: float = 0.05, n_dir: int = 16):
        self.edges, self.rows, self.min_p, self.n_dir = np.asarray(edges), rows, min_persistence, n_dir
        d = deg.double()
        ilap = torch.where(d > 0, -radius**2 / (d * (d + 1)).clamp_min(1), torch.zeros_like(d))
        self.psi_op = (fwd.double() * ilap[None]) @ inv.double()  # [V, V]: ζ → ψ

    def fields(self, X: torch.Tensor):
        """{name: [B, k, V]} of a packed state."""
        out = {}
        for name, r in self.rows.items():
            x = X[:, r].double()
            out[name] = x @ self.psi_op.to(x.device) if name == "psi" else x
        return out

    def _diagrams(self, f: torch.Tensor, scale: torch.Tensor):
        g = f / scale
        return [diagram(g, self.edges, s, self.min_p)[0] for s in (1.0, -1.0)]

    def loss(self, F: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        fF, fT = self.fields(F), self.fields(T.detach())
        tot, n = F.sum() * 0, 0
        for name in fF:
            B, K, _ = fF[name].shape
            for b in range(B):
                for k in range(K):
                    sc = fT[name][b, k].std()
                    for DF, DT in zip(self._diagrams(fF[name][b, k], sc), self._diagrams(fT[name][b, k], sc)):
                        tot = tot + sliced_wasserstein(DF, DT, self.n_dir)
                        n += 1
        return tot / max(n, 1)

    @torch.no_grad()
    def stats(self, F: torch.Tensor, T: torch.Tensor) -> dict:
        """Per field: number of structures and total persistence of F over those of T, and the mean SW distance."""
        fF, fT = self.fields(F), self.fields(T)
        out = {}
        for name in fF:
            B, K, _ = fF[name].shape
            nF = nT = pF = pT = sw = 0.0
            for b in range(B):
                for k in range(K):
                    sc = fT[name][b, k].std()
                    for DF, DT in zip(self._diagrams(fF[name][b, k], sc), self._diagrams(fT[name][b, k], sc)):
                        nF, nT = nF + len(DF), nT + len(DT)
                        pF, pT = pF + float(total_persistence(DF)), pT + float(total_persistence(DT))
                        sw += float(sliced_wasserstein(DF, DT, self.n_dir))
            out[f"{name} n"] = round(nF / max(nT, 1), 4)
            out[f"{name} pers"] = round(pF / max(pT, 1e-30), 4)
            out[f"{name} sw"] = round(sw / (2 * B * K), 4)
        return out


class Triplets:
    """The merge trees of a batch of fields [F, V] in triplet form: one entry per local minimum of every field (all
    fields in one list, field after field, the minima of a field by rising vertex).

    ``field``, ``vertex``: where the minimum sits; ``birth``: its value; ``death``: the value at which its component
    merges into an older one (the saddle; +inf for the oldest minimum of a field, which never dies); ``pers`` =
    death − birth (0 for the oldest); ``parent``: the entry of the minimum that leads the component it merges into,
    i.e. the pair whose own basin holds this one (the oldest is its own parent). Along the parents both the deaths
    and the persistences rise. ``node`` [F·V]: the entry of the minimum every vertex drains to by steepest descent.
    """

    def __init__(self, f, node, mins, death, parent):
        self.f, self.node, self.death, self.parent = f, node, death, parent
        F, V = f.shape
        self.field = torch.div(mins, V, rounding_mode="floor")
        self.vertex = mins - self.field * V
        self._mins = mins
        self.birth = f.reshape(-1)[mins]
        self.alive = ~torch.isfinite(death)  # the oldest minimum of every field
        self.pers = torch.where(self.alive, torch.zeros_like(self.birth), death - self.birth)

    def __len__(self):
        return self.birth.numel()

    def at_births(self, values: torch.Tensor) -> torch.Tensor:
        """[F, V]: ``values`` (one per entry) at the vertices of the minima, 0 elsewhere."""
        out = torch.zeros(self.f.numel(), dtype=values.dtype, device=values.device)
        out[self._mins] = values
        return out.view(self.f.shape)

    def saddles(self) -> torch.Tensor:
        """The vertex of every pair's saddle: the higher end of the mesh edge at which its component merges into
        the older one (−1 for the oldest minimum of a field). A pair's persistence is f(saddle) − f(minimum), so
        under a small change δ of the field it changes by δ(saddle) − δ(minimum). The saddle is found by its value:
        another vertex of the field with exactly that value may be returned instead."""
        F, V = self.f.shape
        f = self.f.detach().double()  # in single precision the fields' numbers would leave no room for their values
        top = f.abs().amax(1, keepdim=True).clamp_min(1e-300)
        block = 4.0 * torch.arange(F, dtype=f.dtype, device=f.device)
        key, order = (f / top + block.unsqueeze(1)).reshape(-1).sort()
        fin = ~self.alive
        want = torch.where(fin, self.death, self.birth).double() / top[self.field, 0] + block[self.field]
        at = order[torch.searchsorted(key, want).clamp_max(F * V - 1)]
        return torch.where(fin, at - self.field * V, torch.full_like(at, -1))

    def ownership(self):
        """(entry, vertex of the flattened fields, depth): the D_a(v) > 0 of ``tendency``, which is
        −Σ_a rate_a D_a(v). One line per pair a and vertex v of a's component: what a owns of v's depth."""
        fl = self.f.reshape(-1)
        cur = self.node.clone()
        idx = torch.nonzero(self.death[cur] <= fl).squeeze(-1)
        while idx.numel():
            cur[idx] = self.parent[cur[idx]]
            idx = idx[self.death[cur[idx]] <= fl[idx]]
        ok = torch.isfinite(self.death[cur])
        vtx = torch.nonzero(ok).squeeze(-1)
        own = cur[vtx]
        rows, cols, vals = [own], [vtx], [self.death[own] - fl[vtx]]
        while own.numel():  # the parents own the step from one saddle to the next, all over the child's component
            par = self.parent[own]
            keep = (par != own) & torch.isfinite(self.death[par])
            par, own, vtx = par[keep], own[keep], vtx[keep]
            rows.append(par)
            cols.append(vtx)
            vals.append(self.death[par] - self.death[own])
            own = par
        return torch.cat(rows), torch.cat(cols), torch.cat(vals)

    def tendency(self, rate: torch.Tensor) -> torch.Tensor:
        """[F, V]: the tendency of the field under which every pair's persistence changes at its own ``rate`` (one
        per entry, per unit time; positive deepens the low, negative fills it towards its saddle):
        d(death − birth)/dt = rate · (death − birth), exactly, as long as the pairing stays.

        A vertex v below the saddle of a pair a lies in a's component. The pairs that hold v are nested (they are
        the parents of the first one), and the depth of v below the outermost saddle is the sum of what each of
        them owns: D_a(v) = death_a − max(f(v), death of the pair below a on v's chain). The tendency is
        −Σ_a rate_a D_a(v): inside a nested pair's component the owner's share is constant, so the nested pair is
        moved as a whole and keeps its own persistence. The oldest minimum of a field owns nothing."""
        fin = ~self.alive
        dp = self.death[self.parent]
        zero = torch.zeros_like(self.birth)
        acc = torch.where(fin & torch.isfinite(dp), rate[self.parent] * (dp - self.death), zero)  # owed to the parent
        jump = self.parent
        while True:  # the sums along the chains of parents, by doubling
            nxt = jump[jump]
            if torch.equal(nxt, jump):
                break
            acc, jump = acc + acc[jump], nxt
        fl = self.f.reshape(-1)
        cur = self.node.clone()
        idx = torch.nonzero(self.death[cur] <= fl).squeeze(-1)  # vertices above the saddle of their own basin
        while idx.numel():
            cur[idx] = self.parent[cur[idx]]
            idx = idx[self.death[cur[idx]] <= fl[idx]]
        d = self.death[cur]
        ok = torch.isfinite(d)
        own = rate[cur] * (torch.where(ok, d, fl) - fl)
        return (-torch.where(ok, own + acc[cur], torch.zeros_like(own))).view(self.f.shape)


class MergeForest:
    """The 0-dimensional lower-star persistence of many fields on one mesh at once, without a loop over vertices.

    A vertex is a minimum if no neighbour is lower (ties are broken by the vertex number, so a flat field is
    harmless); every other vertex points to its lowest neighbour and pointer jumping gives the minimum it drains to:
    the basins. The persistence of the full graph is that of the graph of the basins, where two basins are joined at
    the lowest mesh edge between them (its height = its higher end). On that graph the elder rule is applied in
    rounds (after Borůvka): in a round every component takes its lowest outgoing edge and dies there if the
    component on the other side has an older minimum. Such a death is exact (the true component of the other side at
    that height holds that older minimum or an even older one), and of two components that share their lowest edge
    the younger always dies, so every round ends some component. A minimum's parent is the first component along
    its merges that outlives it.

    ``lows(f)`` → ``Triplets``; the highs of f are the lows of −f (and a tendency for −f is minus one for f)."""

    def __init__(self, edges: np.ndarray, n_vertices: int):
        e = np.asarray(edges, dtype=np.int64)
        nb = neighbours(e, n_vertices)
        width = max(len(x) for x in nb) + 1
        tab = np.empty((n_vertices, width), dtype=np.int64)
        for v, x in enumerate(nb):
            row = sorted(set(x) | {v})
            tab[v] = row + [v] * (width - len(row))  # the vertex again: never the first of equal values
        self.V = int(n_vertices)
        self.nb = torch.as_tensor(tab)
        self.ea, self.eb = torch.as_tensor(e[:, 0].copy()), torch.as_tensor(e[:, 1].copy())

    @torch.no_grad()
    def lows(self, f: torch.Tensor) -> Triplets:
        if f.dim() != 2 or f.shape[1] != self.V:
            raise ValueError(f"fields of shape {tuple(f.shape)}, expected [F, {self.V}]")
        if not bool(torch.isfinite(f).all()):
            raise ValueError("the fields hold values that are not finite")
        F, V, dev = f.shape[0], self.V, f.device
        nbt, ea, eb = self.nb.to(dev), self.ea.to(dev), self.eb.to(dev)
        first = torch.argmin(f[:, nbt], -1, keepdim=True)  # the first of equal values: the lowest vertex number
        ptr = nbt.unsqueeze(0).expand(F, -1, -1).gather(2, first).squeeze(-1)
        while True:
            nxt = ptr.gather(1, ptr)
            if torch.equal(nxt, ptr):
                break
            ptr = nxt
        mins = torch.nonzero((ptr == torch.arange(V, device=dev)).reshape(-1)).squeeze(-1)
        n = mins.numel()
        entry = torch.zeros(F * V, dtype=torch.long, device=dev)
        entry[mins] = torch.arange(n, device=dev)
        node = entry[(ptr + torch.arange(F, device=dev).unsqueeze(1) * V).reshape(-1)]
        birth = f.reshape(-1)[mins]
        nv = node.view(F, V)
        ca, cb, h = nv[:, ea], nv[:, eb], torch.maximum(f[:, ea], f[:, eb])
        out = ca != cb
        ca, cb, h = ca[out], cb[out], h[out]
        inf = float("inf")
        death = torch.full((n,), inf, dtype=f.dtype, device=dev)
        target = torch.arange(n, device=dev)
        me = torch.arange(n, device=dev)
        rounds = 0
        while ca.numel():
            rounds += 1
            if rounds > n + 1:
                raise RuntimeError("the merge rounds do not end")
            best = torch.full((n,), inf, dtype=f.dtype, device=dev)
            best = best.scatter_reduce(0, ca, h, "amin").scatter_reduce(0, cb, h, "amin")
            sa, sb = h == best[ca], h == best[cb]  # the edge is a lowest outgoing edge of ca, of cb
            src, dst = torch.cat([ca[sa], cb[sb]]), torch.cat([cb[sa], ca[sb]])
            bd = birth[dst]
            oldest = torch.full((n,), inf, dtype=f.dtype, device=dev).scatter_reduce(0, src, bd, "amin")
            tie = bd == oldest[src]
            who = torch.full((n,), n, dtype=torch.long, device=dev).scatter_reduce(0, src[tie], dst[tie], "amin")
            die = (who < n) & ((oldest < birth) | ((oldest == birth) & (who < me)))
            death = torch.where(die, best, death)
            target = torch.where(die, who, target)
            new = torch.where(die, who, me)
            while True:  # several components may die into one another in a round
                nxt = new[new]
                if torch.equal(nxt, new):
                    break
                new = nxt
            ca, cb = new[ca], new[cb]
            out = ca != cb
            ca, cb, h = ca[out], cb[out], h[out]
        self.rounds = rounds
        parent = target.clone()
        fin = torch.isfinite(death)
        while True:  # the first component along the merges that outlives the minimum
            move = fin & (death[parent] <= death)
            if not bool(move.any()):
                break
            parent = torch.where(move, target[parent], parent)
        return Triplets(f, node, mins, death, parent)


def diagram_matching(P: np.ndarray, Q: np.ndarray, power: float = 2.0):
    """Optimal partial matching of two diagrams [n, 2], [m, 2] (birth, death) with the diagonal (the Wasserstein-p
    matching of persistence diagrams). Returns (pairs [(i, j)], died [i of P matched to the diagonal], born [j of Q
    matched to the diagonal], cost = W_p^p). Cost of two points: L∞ distance; of a point to the diagonal: half its
    persistence. This is the topological distance relation of design.md §65.9: a feature of P that goes to the
    diagonal is annihilated, a feature of Q that comes from it is created; a feature that only moved on the sphere
    keeps its (birth, death) and is not an event."""
    from scipy.optimize import linear_sum_assignment
    P, Q = np.asarray(P, float).reshape(-1, 2), np.asarray(Q, float).reshape(-1, 2)
    n, m = len(P), len(Q)
    big = 1e300
    C = np.full((n + m, m + n), big)
    if n and m:
        C[:n, :m] = np.abs(P[:, None, :] - Q[None, :, :]).max(-1) ** power
    C[np.arange(n), m + np.arange(n)] = ((P[:, 1] - P[:, 0]) / 2) ** power
    C[n + np.arange(m), np.arange(m)] = ((Q[:, 1] - Q[:, 0]) / 2) ** power
    C[n:, m:] = 0.0
    r, c = linear_sum_assignment(C)
    pairs, died, born = [], [], []
    for i, j in zip(r.tolist(), c.tolist()):
        if i < n and j < m:
            pairs.append((i, j))
        elif i < n:
            died.append(i)
        elif j < m:
            born.append(j)
    return pairs, died, born, float(C[r, c].sum())


def _components(mask: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Labels [V] of the connected components of the full subcomplex on the vertices where ``mask`` holds (-1 outside)."""
    V = mask.shape[0]
    parent = np.arange(V)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    e = edges[mask[edges[:, 0]] & mask[edges[:, 1]]]
    for a, b in e:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    lab = np.full(V, -1)
    idx = np.where(mask)[0]
    lab[idx] = [find(i) for i in idx]
    return lab


def zigzag_h0(F: np.ndarray, edges: np.ndarray, level: float):
    """H0 zigzag persistence of the sublevel sets X_t = {F[t] ≤ level} of a sequence of fields F [T, V] on a mesh,
    joined by the inclusions X_t ⊂ X_t ∪ X_{t+1} ⊃ X_{t+1} (Carlsson & de Silva 2010).

    The union is the union of subcomplexes (an edge is in it when it is in X_t or in X_{t+1}), so a region of day t and
    a region of day t+1 are the same structure exactly when they are connected inside it: no distance is used. Bars
    follow the elder rule both ways: when regions of day t meet in the union the youngest bars end there ("merge";
    ties go to the deeper minimum), a union component that holds no region of day t+1 ends its bar ("death"), a
    region of day t+1 in a union component without a region of day t starts a bar ("birth"), and when a union component
    holds several regions of day t+1 the surviving bar goes on in the one that overlaps it most (then the deepest) and
    the others start bars ("split").

    Returns a list of bars: dicts with birth, death (last day alive; None if alive at the end), how ("birth"/"split"/
    "start", "merge"/"death"/None), vertex (the minimum of the region at birth) and depth (its value there)."""
    T, V = F.shape
    masks = F <= level
    labs = [_components(masks[t], edges) for t in range(T)]
    bars = []
    alive = {}  # component label of day t → bar index

    def new_bar(t, lab_val, lab, how):
        reg = np.where(lab == lab_val)[0]
        v = int(reg[np.argmin(F[t, reg])])
        bars.append({"birth": t, "death": None, "how": how, "end": None, "vertex": v, "depth": float(F[t, v])})
        return len(bars) - 1

    for c in np.unique(labs[0][labs[0] >= 0]):
        alive[int(c)] = new_bar(0, c, labs[0], "start")
    for t in range(T - 1):
        A, B = labs[t], labs[t + 1]
        lu = _components(masks[t] | masks[t + 1], np.concatenate([
            edges[masks[t][edges[:, 0]] & masks[t][edges[:, 1]]],
            edges[masks[t + 1][edges[:, 0]] & masks[t + 1][edges[:, 1]]]]))
        nxt = {}
        for C in np.unique(lu[lu >= 0]):
            inC = lu == C
            As = [int(a) for a in np.unique(A[inC & (A >= 0)])]
            Bs = [int(b) for b in np.unique(B[inC & (B >= 0)])]
            surv = None
            if As:
                ids = [alive[a] for a in As]
                order = sorted(ids, key=lambda i: (bars[i]["birth"], bars[i]["depth"]))
                surv = order[0]
                for i in order[1:]:
                    bars[i]["death"], bars[i]["end"] = t, "merge"
                if not Bs:
                    bars[surv]["death"], bars[surv]["end"] = t, "death"
                    surv = None
            if not Bs:
                continue
            if surv is None:
                for b in Bs:
                    nxt[b] = new_bar(t + 1, b, B, "birth")
                continue
            regA = np.isin(A, As)
            ov = [((B == b) & regA).sum() for b in Bs]
            dp = [F[t + 1, B == b].min() for b in Bs]
            keep = sorted(range(len(Bs)), key=lambda k: (-ov[k], dp[k]))[0]
            for k, b in enumerate(Bs):
                nxt[b] = surv if k == keep else new_bar(t + 1, b, B, "split")
        alive = nxt
    return bars
