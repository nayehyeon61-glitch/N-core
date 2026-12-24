"""The board goes on along the most likely way from one open chain to the next (design.md §65.46).

What the coarse state of an hour says of the refined board is a chain with real coefficients, p_t = Σ p_t(v, e) [v, e]: how likely the cell v holds a pair of
the depth class e. Six hours later it says p_{t+1}. Between the two lies what the pairs do by themselves, learned from the analyses (``chain.Costs``): the
wind takes them along, they grow or fade, they die, others are born. Of all laws of the pairs that take p_t over into p_{t+1} this one is the nearest to
nature's (in entropy, the optimal transport between two chains whose masses differ, with births and deaths): every pair i goes one way as a whole,

    s_i(v, e) = ω_i(v) G_i(e) E(v, e) / Z_i,    or dies: d_i / Z_i,    Z_i = d_i + Σ_v Σ_e ω_i(v) G_i(e) E(v, e),    born in v: a Poisson law, β_v(e) E(v, e),

and the 0-cochain ln E, what a pair gains by being at v with the depth e, is not learned but solved: E (β + ωᵀF(E)) = λ, where F sums what the pairs of p_t
send there and λ is what p_{t+1} asks for. The right side of E = λ / (β + ωᵀF(E)) grows with E, but less than E does, so the iteration has one limit and
finds it. A board that is drawn so has the probabilities the coarse state gives it, and its pairs live, move and die as nature's do as far as these allow.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from ncore.stochastic.chain import Chain, Costs
from ncore.stochastic.panel import Mirror, UNet

DEPTHS = torch.as_tensor(Costs.DEPTHS, dtype=torch.float32).contiguous()


def at_least(v):
    """[..., Q]: the sums of v from every class on."""
    return v.flip(-1).cumsum(-1).flip(-1)


class Classes:
    """What a cell of a board can be: its pair in one of the classes of ``Costs.DEPTHS``, or without one, by the rank of its depth among nature's at the
    latitude in one of ``PARTS`` equal parts. ``depths`` [K, H, L]: nature's ln(1 + depth) at the ``levels`` [L] of its distribution at every latitude."""

    PARTS = 8

    def __init__(self, depths, levels):
        self.depths, self.levels = (torch.as_tensor(np.asarray(v, np.float32)).contiguous() for v in (depths, levels))
        K, H, _ = self.depths.shape
        e = self._read(self.depths, self.levels, DEPTHS.expand(K, H, -1).contiguous())
        low = e[..., :1] * torch.arange(self.PARTS) / self.PARTS
        self.edges = torch.cat([low, e, torch.ones(K, H, 1)], -1).contiguous()  # [K, H, C + 1]: the ranks where the classes begin
        self.C, self.width = self.edges.shape[-1] - 1, self.edges.diff(dim=-1).clamp_min(1e-6)  # [K, H, C]: how often nature has them

    @staticmethod
    def _read(x, y, v):
        """The curves through the points x [K, H, L] (or [L]), y (the other of the two) at v [K, H, n]."""
        x, y = (q.expand(*v.shape[:2], -1).contiguous() for q in (x, y))
        k = torch.searchsorted(x, v.contiguous()).clamp(1, x.shape[-1] - 1)
        (x0, x1), (y0, y1) = ((q.gather(-1, k - 1), q.gather(-1, k)) for q in (x, y))
        return y0 + (y1 - y0) * ((v - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1)

    def of(self, z, generator=None):
        """[B, K, H, W]: the class of every cell of the boards z [B, K, H, W]; the cells without any pair, which nothing orders, get one by chance."""
        B, K, H, W = z.shape
        v = z.clamp_min(0).permute(1, 2, 0, 3).reshape(K, H, B * W)
        none = v < 0.01  # what is left of a cell without a pair when its season's mean was taken off in half precision
        r = self._read(self.depths, self.levels, v)
        r = torch.where(none, torch.rand(r.shape, generator=generator) * none.float().mean(-1, keepdim=True), r)
        low = (r / self.edges[..., self.PARTS, None] * self.PARTS).long().clamp(0, self.PARTS - 1)
        deep = torch.bucketize(v.contiguous(), DEPTHS, right=True)
        return torch.where(deep > 0, self.PARTS - 1 + deep, low).view(K, H, B, W).permute(2, 0, 1, 3)

    def depth(self, e, u):
        """ln(1 + depth) [B, K, H, W] in the classes e, at the part u (0 … 1) of the ranks of each."""
        B, K, H, W = e.shape
        e, u = (v.permute(1, 2, 0, 3).reshape(K, H, B * W) for v in (e, u))
        r = self.edges.gather(-1, e) * (1 - u) + self.edges.gather(-1, e + 1) * u
        return self._read(self.levels, self.depths, r).view(K, H, B, W).permute(2, 0, 1, 3)


class Word(nn.Module):
    """What a coarse state alone says of the refined board: ``forward(c)`` → how likely every cell is in each of the ``classes`` [B, K, C, H, W], the mean of
    what the network says of the world as it is and of the mirrored one (``panel.Mirror``; ``world``: the "order" and "sign" of the maps that are told, the "kinds"
    of pairs that take each other's places there). Without any knowledge it says how often nature has them at the latitude."""

    def __init__(self, depths, levels, world: dict, width: int = 64, blocks: int = 1, drop: float = 0.0, state=None):
        super().__init__()
        self.classes, self.kinds = Classes(depths, levels), torch.as_tensor(np.asarray(world["kinds"]))
        self.K, self.world = len(self.classes.depths), Mirror(world["sign"], np.ones(1), world["order"])
        self.net = UNet(len(world["order"]) + 6, self.K * self.classes.C, width, blocks, drop)
        self.had = self.classes.width.log().permute(0, 2, 1)[None, ..., None]
        if state is not None:
            self.net.load_state_dict(state)
            self.eval().requires_grad_(False)

    def turned(self, v):
        """Something of every kind and cell [B, K, …, H, W] in the mirrored world."""
        return v[:, self.kinds].flip(-2)

    def ln(self, c, turned: bool = False):
        """ln p [B, K, C, H, W] by the maps ``c``, those of the mirrored world if ``turned``."""
        y = self.net(c)
        return (y.view(len(c), self.K, self.classes.C, *y.shape[2:]) + (self.turned(self.had) if turned else self.had)).log_softmax(2)

    def forward(self, c):
        return 0.5 * (self.ln(c).exp() + self.turned(self.ln(self.world.into(c), True).exp()))


class Bridge:
    """``chain``: with nature's ``costs``. ``solve(p, q, wind)`` → ln E for the way from the open chain p to q; ``step(pairs, lnE, low, …)`` → the boards."""

    ROUNDS, COUNTED = 16, (3, 7, 12)

    way = birth = death = depth = 0.0  # the shares of the pairs that follow the noise of their storm (``_shares``)

    def __init__(self, chain: Chain, K: int = 12):
        c, self.chain, self.K = chain.costs, chain, K
        # the family of every kind and latitude [K, H], 0 cyclones, 1 anticyclones, −1 none: the vorticity's highs and lows by the hemisphere; warm air at 250 hPa
        # and cold air at 500 hPa lie above a cyclone
        north = torch.arange(chain.H) >= chain.H // 2
        self.kin = torch.full((K, chain.H), -1)
        if K == 12:
            for k in range(6):
                self.kin[k] = torch.where(north, k % 2, 1 - k % 2)
            self.kin[6], self.kin[7], self.kin[8], self.kin[9] = 0, 1, 1, 0
        t = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
        self.goes, self.G, self.near, self.wide = t(c.goes), t(c.goes[:, :, None] * c.grows), t(c.near), t(c.wide)
        lat = chain._lat(torch.arange(chain.H).float()).numpy()
        g = c.group(np.repeat(np.arange(K), chain.H), np.tile(lat, K), K).reshape(K, chain.H)
        self.births = t(c.birth[g] * chain.area[None, :, None])  # [K, H, Q]: in a cell, in one step

    def ways(self, pairs):
        """(i, c, w, g): the ways that are open to the carried ``pairs`` (``Chain.carried``): the pair, the cell (counted through all boards and kinds) and how
        likely the wind has taken it there; the group of every pair."""
        b, k, _, y, x, vague = pairs
        H, W, out = self.chain.H, self.chain.W, [(torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0),)]
        g = torch.as_tensor(self.chain.costs.group(k.numpy(), self.chain._lat(y).numpy(), self.K))
        for n, rows, cols in self.chain._cells(y, x):
            w = sum(share[n, None] * self.chain._likely(y[n], x[n], vague[n], rows, cols, self.wide[g[n], l: l + 1]) for l, share in ((0, self.near[g]), (1, 1 - self.near[g])))
            m, s = torch.nonzero(w > 2e-3, as_tuple=True)
            out.append((n[m], ((b[n[m]] * self.K + k[n[m]]) * H + rows[m, s]) * W + cols[m, s] % W, w[m, s]))
        return *(torch.cat(v) for v in zip(*out)), g

    def solve(self, p, q, wind):
        """[B, K, H, W, Q]: ln E that takes the open chain p [B, K, H, W, Q] (how likely a cell has a pair of each class) over into q in the ``wind`` [B, 6, H, W].
        Of the pairs of p nobody knows more than their cells. A cell shows the deepest pair that comes to it, so it has none deeper than e with the chance
        Π (1 − p s) over all that may come: that is counted out at the rounds ``COUNTED``, in between their number is held to its logarithm."""
        (B, K, H, W, Q), N = p.shape, p[..., 0].numel()
        anywhere = torch.zeros(B, 5 * K, H, W)
        anywhere[:, :K], anywhere[:, 3 * K:] = 1.0, 1 / 12
        i, c, w, g = self.ways(self.chain.carried(anywhere, wind, K))
        M = sp.csr_matrix((w.numpy(), (i.numpy(), c.numpy())), shape=(N, N), dtype=np.float32)
        T, own = M.T.tocsr(), [np.where(g.numpy() == n)[0] for n in range(len(self.goes))]
        G, dies = self.G.numpy(), 1 - self.goes.numpy()[g] * np.asarray(M.sum(1))
        p, q = p.reshape(N, Q).numpy(), q.reshape(N, Q)
        ask = -torch.log1p(-at_least(q).clamp(max=0.995))
        ask = (ask - torch.nn.functional.pad(ask[:, 1:], (0, 1))).clamp_min(1e-9).numpy()
        born = self.births[None, :, :, None].expand(B, K, H, W, Q).reshape(N, Q).numpy()
        E, more = np.ones((N, Q), np.float32), 1.0
        for r in range(self.ROUNDS):
            A, F = M @ E, np.empty((N, Q), np.float32)
            for n, m in enumerate(own):
                if len(m):
                    F[m] = (p[m] / (dies[m] + A[m] @ G[n].T)) @ G[n]
            if r in self.COUNTED:
                more = self._counted(torch.from_numpy(E), torch.from_numpy(F), i, c, w).numpy()
            E = (ask / (born + more * (T @ F))).astype(np.float32)
        return torch.from_numpy(E).log().view(B, K, H, W, Q)

    @staticmethod
    def _counted(E, F, i, c, w):
        """[N, Q]: −ln Π (1 − p s) over what may come to a cell, class by class, over Σ p s."""
        one, all_ = torch.zeros_like(E), torch.zeros_like(E)
        for n in torch.arange(len(i)).split(200_000):
            s = w[n, None] * E[c[n]] * F[i[n]]
            one.index_add_(0, c[n], s)
            all_.index_add_(0, c[n], -torch.log1p(-at_least(s).clamp(max=0.98)))
        all_ = all_ - torch.nn.functional.pad(all_[:, 1:], (0, 1))
        return ((all_ + 1e-9) / (one + 1e-9)).clamp(0.3, 3)

    def law(self, pairs, lnE):
        """(i, c, s [n, Q], dies [P], born [N, Q], g [P]): how likely every one of the carried ``pairs`` goes each of its ways, by the depth it has then, or dies; how
        many are born in each cell; the group of every pair."""
        (B, K, H, W, Q), (i, c, w, g) = lnE.shape, self.ways(pairs)
        E, d = lnE.exp().reshape(-1, Q), (torch.bucketize(pairs[2].contiguous(), DEPTHS, right=True) - 1).clamp_min(0)
        s, P = w[:, None] * self.G[g, d][i] * E[c], len(g)
        dies = 1 - self.goes[g, d] * torch.zeros(P).index_add_(0, i, w)
        Z = dies + torch.zeros(P).index_add_(0, i, s.sum(1))
        return i, c, s / Z[i, None], dies / Z, self.births[None, :, :, None].expand(B, K, H, W, Q).reshape(-1, Q) * E, g

    def _shares(self, B, H, W, rand):
        """The noise that the pairs of a storm have in common. ``f(what, cell, follows)`` → a uniform number for each of the ``cell`` (counted through boards and
        kinds): its own, or where it ``follows`` that of all kinds of its family there. Every pair's own law is the same either way."""
        common = {}

        def f(what, cell, follows):
            if what not in common:
                common[what] = rand(B, 2, H, W)
            kin = self.kin[cell // (H * W) % self.K, cell // W % H]
            u, some = rand(len(cell)), torch.nonzero(follows & (kin >= 0))[:, 0]
            u[some] = common[what][cell[some] // (self.K * H * W), kin[some], cell[some] // W % H, cell[some] % W]
            return u
        return f

    def step(self, pairs, lnE, classes: Classes, low, generator=None):
        """The boards [B, 3 K, H, W] six hours later, with the places of their pairs: every pair goes one of its ways or dies, others are born, and a cell shows
        the deepest it has. ``low`` [B, K, H, W, PARTS]: how likely a cell without a pair is in each of the ``classes`` of those."""
        (B, K, H, W, Q), N = lnE.shape, lnE[..., 0].numel()
        i, c, s, dies, born, g = self.law(pairs, lnE)
        rand = lambda *n: torch.rand(*n, generator=generator)  # noqa: E731
        share = self._shares(B, H, W, rand)
        b, k, _, y, x, _ = pairs
        at = ((b * K + k) * H + y.round().long().clamp(0, H - 1)) * W + x.round().long() % W  # where the wind has taken every pair
        go = s.sum(1)
        main = go >= torch.zeros(N).scatter_reduce(0, c, go, "amax")[c]  # two of a kind that want to go to the same cell do not follow the same noise there
        lives = torch.nonzero(share("death", at, rand(len(at)) < self.death) >= dies)[:, 0]
        alive = torch.zeros(len(g), dtype=torch.bool).index_fill_(0, lives, True)[i]
        i, c, s, go, main = (v[alive] for v in (i, c, s, go, main))
        race = go.clamp_min(1e-30).log() - (-share("way", c, (rand(len(g)) < self.way)[i] & main).clamp(1e-7, 1 - 1e-7).log()).log()  # the first of them all is each as often as ``go``
        won = torch.nonzero(race >= torch.full((len(g),), -torch.inf).scatter_reduce(0, i, race, "amax")[i])[:, 0]
        cell, w = c[won], s[won].cumsum(1)
        deep = (share("depth", cell, rand(len(won)) < self.depth)[:, None] * w[:, -1:] > w).sum(1).clamp_max(Q - 1)
        come = torch.full((N,), -1).scatter_reduce(0, cell, deep, "amax")
        here = torch.log1p(-share("birth", torch.arange(N), rand(N) < self.birth)[:, None])  # a Poisson law: none deeper than e with the chance exp −Σ
        new = (here > -at_least(born)).sum(1) - 1
        e = torch.maximum(come, new)
        some = low.reshape(N, -1).cumsum(1)
        none = (rand(N, 1) * some[:, -1:] > some).sum(1).clamp_max(classes.PARTS - 1)
        z = classes.depth(torch.where(e < 0, none, classes.PARTS + e).view(B, K, H, W), rand(B, K, H, W))
        # where they lie: one that has come by the wind's law, one that was born anywhere in its cell
        has = torch.nonzero(e >= 0)[:, 0]
        p = self.chain._free(has)
        at = torch.full((N,), -1)
        at[has] = torch.arange(len(has))
        first = torch.nonzero((deep == e[cell]) & (come[cell] >= new[cell]))[:, 0]
        a, v = i[won][first], cell[first]
        p[at[v]] = self.chain.near_by(pairs, a, v, g[a]) + self.chain._free(v)
        place = torch.zeros(N, 2)
        place[has] = self.chain._places(has, self.chain._drawn(p, rand(len(has))))
        return torch.cat([z, place.view(B, K, H, W, 2).permute(0, 1, 4, 2, 3).reshape(B, 2 * K, H, W)], 1)
