"""The board goes on along the most likely way from one open chain to the next (design.md §65.46).

What the coarse state of an hour says of the refined board is a chain with real coefficients, p_t = Σ p_t(v, e) [v, e]: how likely the cell v holds a pair of
the depth class e. Six hours later it says p_{t+1}. Between the two lies what the pairs do by themselves, learned from the analyses (``chain.Costs``): the
wind takes them along, they grow or fade, they die, others are born. Of all laws of the pairs that take p_t over into p_{t+1} this one is the nearest to
nature's (in entropy, the optimal transport between two chains whose masses differ, with births and deaths): every pair i goes one way as a whole,

    s_i(v, e) = ω_i(v) G_i(e) E(v, e) / Z_i,    or dies: d_i / Z_i,    Z_i = d_i + Σ_v Σ_e ω_i(v) G_i(e) E(v, e),    born in v: a Poisson law, β_v(e) E(v, e),

and the 0-cochain ln E, what a pair gains by being at v with the depth e, is not learned but solved: E (β + ωᵀF(E)) = λ, where F sums what the pairs of p_t
send there and λ is what p_{t+1} asks for. The right side of E = λ / (β + ωᵀF(E)) grows with E, but less than E does, so the iteration has one limit and
finds it. A board that is drawn so has the probabilities the coarse state gives it, and its pairs live, move and die as nature's do as far as these allow.

The open chain is linear and says nothing of what lies together. That is a quadratic form on the chains, φ(c, c) = Σ φ_kl(u − v) c_k(v) c_l(u) (``Couples``): kinds
that make up a storm hold each other, pairs of one kind keep apart. With it a board is drawn as a whole.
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


class Couples:
    """What the pairs of one board hold of each other beyond what the coarse state says of each: inclusion of kinds, exclusion within one. n_k(v) = 1 where the cell
    v has a pair of the kind k that is deep, q_k(v): how likely the open chain says it has. A board is

        Π exp [φ_kl(u − v) n_k(v) n_l(u)]  over its couples,    times  Π exp [n_k(v) (θ_k(q) − Σ ln (1 + q_l(u) (e^φ − 1)))]  over its pairs

    times as likely as the pairs' own laws alone say. The second factor takes off what the couples would give to a single cell in the mean, so that the open chain
    stays what it is and only what is there together changes (the centred autologistic model, but for couples of any strength). ``phi`` [belts, K, K, 3, 7]: for the
    ``BELTS`` of latitude, the kind that gains, the kind it gains by, and where that lies as seen from it: the rows toward the pole, the columns to the east.
    ``theta`` [belts, K, nodes]: at the ``NODES`` of q. The southern hemisphere is the mirrored northern one, where the ``kinds`` take each other's places.

    What holds a deep pair holds a deeper one more. ``levels`` [K, L]: the depth classes from which a pair of each kind is deep, deeper, …; every level of a kind is a
    kind of its own here (K stands for K L above, level after level), but a cell has one of them only: that of its deepest pair.

    θ is learned where the open chain reads true states. Where it reads states that a forecast has made, the kinds' chances lie together in another way and what θ
    takes off is not what the couples give. ``priced``: the number of the pairs is then a constraint and not a guess: the couples shall choose what lies together,
    among as many pairs of every kind, level and belt as go on and are born without them. Of all laws that do so the nearest to theirs is their own times
    exp Σ c n (Csiszár's projection; as the potentials of a Schrödinger bridge with many marginals): one price c for each such number, solved round by round
    (``Bridge.together``) for all the boards that are drawn together."""

    DEEP = ((4,),) * 6 + ((0,),) * 6  # of the vorticity's pairs those that lie eight tenths of the departure's rms deep count, of the temperature's all that are followed
    BELTS, ROWS, COLS, NODES = (25.0, 60.0), 1, 3, (0.0, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0)
    ROUNDS = 4  # how often every pair is drawn anew, given all others
    BACK = 0.25  # how much of what the boards' numbers have strayed from the open chain the price brings back in a step

    def __init__(self, lat, kinds, phi=None, theta=None, levels=None, priced=False):
        belts, self.H, self.levels = np.digitize(np.asarray(lat)[len(lat) // 2:], self.BELTS), len(lat), torch.as_tensor(np.asarray(self.DEEP if levels is None else levels))
        (k, L), kinds = self.levels.shape, torch.as_tensor(np.asarray(kinds))
        K, self.K, self.L, self.kinds = k * L, k, L, torch.cat([kinds + k * n for n in range(L)])
        self.rows = [(int(np.argmax(belts == b)), int(np.argmax(belts == b) + (belts == b).sum())) for b in range(len(self.BELTS) + 1)]  # of a hemisphere, belt by belt
        zero = lambda v, *n: torch.zeros(n) if v is None else torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
        self.level = (torch.arange(len(DEPTHS)) >= self.levels[..., None]).sum(1)  # [K, Q]: 0: not deep, 1 … L
        self.phi = zero(phi, len(self.rows), K, K, 2 * self.ROWS + 1, 2 * self.COLS + 1)
        self.theta, self.nodes, self.priced = zero(theta, len(self.rows), K, len(self.NODES)), torch.tensor(self.NODES), bool(priced)

    @property
    def state(self):
        return {"phi": self.phi.numpy(), "theta": self.theta.numpy(), "kinds": self.kinds[: self.K].numpy(), "levels": self.levels.numpy(), "priced": self.priced}

    def chances(self, p):
        """[B, K L, H, W]: how likely every cell has a pair of each level, of the open chain p [B, K, H, W, Q]."""
        return torch.cat([(p * (self.level == n)[:, None, None]).sum(-1) for n in range(1, self.L + 1)], 1)

    def shown(self, e):
        """[B, K L, H, W]: 1 where a board has a pair of the level; e [B, K, H, W]: the class of the deepest pair of every cell, −1 where there is none."""
        n = torch.where(e >= 0, self.level[torch.arange(self.K)[:, None, None], e.clamp_min(0)], 0)
        return torch.cat([n == m for m in range(1, self.L + 1)], 1).float()

    def cells(self, W: int):
        """[P, n]: the cells of one board, counted through kinds, rows and columns, whose pairs may be drawn at the same time: one kind (in the south the one that
        takes its place there) and cells that do not reach each other (every second row, every fourth column)."""
        H, K = self.H, self.K
        ids = torch.arange(K * H * W).view(1, K, H, W)
        slots = torch.cat([ids, ids[:, self.kinds[:K]].flip(-2)])[:, :, H // 2:].transpose(0, 1)
        at = torch.arange(H // 2)[:, None] % 2 * (self.COLS + 1) + torch.arange(W) % (self.COLS + 1)
        return torch.stack([slots[k][:, at == n].flatten() for k in range(K) for n in range(2 * (self.COLS + 1))])

    def both(self, v):
        """[2B, K, H/2 + 1, W]: the northern hemisphere of the boards v [B, K, H, W] and that of the mirrored ones, with the first row beyond the equator."""
        return torch.cat([v, v[:, self.kinds].flip(-2)])[:, :, self.H // 2 - 1:]

    def back(self, v):
        """[2B, K, H/2, W] → [B, K, H, W]."""
        north, south = v.chunk(2)
        return torch.cat([south[:, self.kinds].flip(-2), north], -2)

    def near(self, v, weight):
        """[2B, K, H/2, W]: the sums over what lies around every cell, v as ``both`` gives it, ``weight`` [belts, K, N, 3, 7]."""
        c = self.COLS
        x = torch.nn.functional.pad(torch.cat([v[..., -c:], v, v[..., :c]], -1), (0, 0, 0, 1))  # nothing beyond the pole
        return torch.cat([torch.nn.functional.conv2d(x[:, :, a: b + 2], w) for (a, b), w in zip(self.rows, weight)], 2)

    def number(self, v):
        """[belts, K]: the sums of v [B, K, H, W] over all boards and the cells of each belt, the south counted as the north it mirrors."""
        x = self.both(v).sum((0, 3))
        return torch.stack([x[:, a + 1: b + 1].sum(1) for a, b in self.rows])

    def everywhere(self, c):
        """[K, H, 1]: what a cell of each row has of c [belts, K]."""
        x = torch.cat([v[:, None].expand(-1, b - a) for (a, b), v in zip(self.rows, c)], 1)[None, :, :, None]
        return self.back(torch.cat([x, x]))[0]

    def share(self, q):
        """[…, nodes]: q as a mean of the two nodes beside it."""
        k = torch.bucketize(q.contiguous(), self.nodes[1:-1], right=True)
        a = ((q - self.nodes[k]) / (self.nodes[k + 1] - self.nodes[k])).clamp(0, 1)
        out = torch.zeros(*q.shape, len(self.nodes))
        return out.scatter_(-1, k[..., None], (1 - a)[..., None]).scatter_(-1, k[..., None] + 1, a[..., None])

    def alone(self, q):
        """[B, K, H, W]: what is taken off a single cell's gain, by the open chain q [B, K, H, W]."""
        x = self.share(self.both(q))
        w = -torch.log1p(self.nodes[1:, None, None, None, None, None] * torch.expm1(self.phi))  # [nodes, belts, K, K, 3, 7]
        got = self.near(x[..., 1:].permute(0, 1, 4, 2, 3).flatten(1, 2), w.permute(1, 2, 3, 0, 4, 5).reshape(len(self.rows), len(self.kinds), -1, *w.shape[-2:]))
        own = torch.cat([torch.einsum("bkyxn,kn->bkyx", x[:, :, a + 1: b + 1], t) for (a, b), t in zip(self.rows, self.theta)], 2)
        return self.back(got + own)

    def gain(self, n):
        """[B, K, H, W]: Σ φ n, what a pair gains in every cell by the deep ones n [B, K, H, W] around it."""
        return self.back(self.near(self.both(n), self.phi))

    def sums(self, n, q):
        """What the couples of the boards n [B, K, H, W] (True: a deep pair) come to beside the open chain q: Σ (n − q) (n' − q') over all couples and what it varies by
        where nothing holds anything [belts, K, K, 3, 7]; Σ (n − q) over the cells and what that varies by [belts, K, nodes]."""
        c, x, v, near = self.COLS, self.both(n - q), self.both(q * (1 - q)), []
        share = self.share(self.both(q))
        wide = lambda f: torch.nn.functional.pad(torch.cat([f[..., -c:], f, f[..., :c]], -1), (0, 0, 0, 1))  # noqa: E731
        around = [wide(f).unfold(2, 2 * self.ROWS + 1, 1).unfold(3, 2 * c + 1, 1) for f in (x, v)]  # [2B, K, H/2, W, 3, 7]
        for a, b in self.rows:
            near.append([torch.einsum("bkyx,blyxrc->klrc", f[:, :, a + 1: b + 1], g[:, :, a:b]) for f, g in zip((x, v), around)]
                        + [torch.einsum("bkyxn,bkyx->kn", share[:, :, a + 1: b + 1], f[:, :, a + 1: b + 1]) for f in (x, v)])
        return [torch.stack(f) for f in zip(*near)]

    def toward(self, nature, drawn, step: float):
        """Moves φ and θ toward where the boards ``drawn`` with them have the ``sums`` of ``nature``: there they are the likeliest for nature's boards (an exponential
        family). Few couples, small steps."""
        self.phi = self.phi + step * ((nature[0] - drawn[0]) / (nature[1] + 6)).clamp(-0.7, 0.7)
        self.phi = (self.phi + self.phi.transpose(1, 2).flip(-1, -2)) / 2  # what one gives is what the other gains
        self.phi[..., self.ROWS, self.COLS] *= 1 - torch.eye(self.K).repeat(self.L, self.L)  # a cell has one pair of a kind
        self.phi = self.phi.clamp(-3, 2)
        self.theta = self.theta - step * (drawn[2] / (drawn[3] + 6)).clamp(-0.5, 0.5)

    def giving(self):
        """[H, K, K, 3, 7]: what a deep one of the kind l in the row j gives to every kind k in the rows j − 1 … j + 1 and the columns − 3 … 3 from its own, [j, l, k]."""
        H, r, belt = self.H, self.ROWS, torch.empty(self.H // 2, dtype=torch.long)
        for n, (a, b) in enumerate(self.rows):
            belt[a:b] = n
        north = self.phi[belt]  # by the row of the one that gains
        south = north[:, self.kinds][:, :, self.kinds].flip(0, -2)
        gains, out = torch.cat([south, north]).flip(-1, -2).transpose(1, 2), torch.zeros(H, *self.phi.shape[1:])
        for n in range(2 * r + 1):
            d = n - r  # nothing beyond the poles
            out[max(0, -d): H - max(0, d), :, :, n] = gains[max(0, d): H + min(0, d), :, :, n]
        return out


class Bridge:
    """``chain``: with nature's ``costs``; ``couples``: what the pairs of one board hold of each other (none: every pair goes its way by itself).
    ``solve(p, q, wind)`` → ln E for the way from the open chain p to q; ``step(pairs, lnE, low, …)`` → the boards."""

    ROUNDS, COUNTED = 16, (3, 7, 12)

    def __init__(self, chain: Chain, K: int = 12, couples: Couples | None = None):
        c, self.chain, self.K, self.couples = chain.costs, chain, K, couples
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

    def together(self, i, c, s, dies, born, q, rand):
        """(way [P], level [P], sprung [N]): which of the ways every pair goes (−1: it dies), of what level (``Couples.levels``; 0: not deep) it is then, and of what
        level the deepest one is that is born in each cell. First every pair by its own ``law``, then, ``Couples.ROUNDS`` times, all of them again given the others and
        what they hold of each other, around the open chain q [B, K L, H, W] (Gibbs' sampler; at the same time only those that do not reach each other). Where the
        couples are ``priced``, every round counts how many cells are to show each level given the others, and moves the price toward where that is what the
        pairs' own laws make of these boards."""
        P, N, A = len(dies), len(born), self.couples
        tally = A is not None and A.priced
        if A is not None:
            (B, S, H, W), K, parts = q.shape, A.K, A.cells(q.shape[-1])
            part = torch.empty(K * H * W, dtype=torch.long)
            part[parts] = torch.arange(len(parts))[:, None]
            p = s.sum(1)
            home = torch.zeros(P, dtype=torch.long)
            top = torch.nonzero(p >= torch.zeros(P).scatter_reduce(0, i, p, "amax")[i])[:, 0]
            home[i[top]] = c[top] % (K * H * W)
            pair = torch.argsort(part[home], stable=True)  # part by part
            ends = torch.bincount(part[home], minlength=len(parts)).cumsum(0).tolist()
        else:
            pair = torch.arange(P)
        rank = torch.empty(P, dtype=torch.long)
        rank[pair] = torch.arange(P)
        row = torch.argsort(rank[i], stable=True)
        c, s, dies = c[row], s[row], dies[pair]
        last = torch.bincount(rank[i], minlength=P).cumsum(0)
        first = last - torch.bincount(rank[i], minlength=P)
        L = int(self.level.max())
        by_level = lambda v, cells: torch.stack([(v * (self.level_in(cells) == n)).sum(1) for n in range(L + 1)], 1)  # noqa: E731
        tall, much = by_level(s, c), by_level(born, torch.arange(N))[:, 1:]
        way, level = torch.full((P,), -1), torch.zeros(P, dtype=torch.long)
        if tally:
            mine, seat = torch.repeat_interleave(torch.arange(P), last - first), torch.arange(A.K * len(A.rows)).view(-1, A.K)  # whose way it is; the belts and kinds
            seat = A.everywhere(seat.repeat(1, L).float())[:K, :, 0].long().flatten()  # [K H]: of every row
            none, slope = torch.zeros(N, L), torch.zeros(A.K * len(A.rows), L, L)  # −ln how likely a cell stays without each level or a deeper one; dn / dc

        def told(cells, chance, of, p):
            """Adds what may come to the ``cells`` (−ln how likely it does not, by level) and how the numbers of the rows ``of`` answer to a price, by the chances p."""
            none.index_add_(0, cells, chance)
            slope.index_add_(0, seat[of // W % (K * H)], torch.diag_embed(p) - p[:, :, None] * p[:, None])

        def shows():
            """[B, K L, H, W]: how likely every cell shows each level, of the round that has been told."""
            v = -torch.expm1(-none)
            return torch.cat((v - torch.nn.functional.pad(v[:, 1:], (0, 1))).view(B, K, H, W, L).unbind(-1), 1)

        def draw(a, b, f):
            """The pairs a … b anew, ``f(cells)`` [n, L + 1]: how much likelier the others make one of each level there."""
            if a == b:
                return
            r0, r1 = int(first[a]), int(last[b - 1])
            t = tall[r0:r1] * (1.0 if f is None else f(c[r0:r1]))
            up = torch.cat([torch.zeros(1, dtype=torch.float64), t.sum(1).double().cumsum(0)])
            lo, hi, d = first[a:b] - r0, last[a:b] - r0, dies[a:b]
            u = rand(b - a).double() * (d + up[hi] - up[lo])
            goes = (u >= d) & (hi > lo)
            take = torch.minimum(torch.maximum(torch.searchsorted(up[1:].contiguous(), up[lo] + u - d), lo), hi - 1).clamp_min(0)
            way[a:b] = torch.where(goes, take + r0, -1)
            if r1 > r0:
                deeper = at_least(t[take])
                level[a:b] = goes * (rand(b - a)[:, None] * deeper[:, :1] < deeper[:, 1:]).sum(1)
            if tally:
                own = t[:, 1:] / (d + up[hi] - up[lo]).float()[mine[r0:r1] - a, None]
                told(c[r0:r1], -torch.log1p(-at_least(own).clamp(max=0.995)), home[pair[a:b]], torch.zeros(b - a, L).index_add_(0, mine[r0:r1] - a, own))

        def spring(cells, f=None):
            """The level of the deepest that is born in each of the ``cells``."""
            rate = much[cells] * (1.0 if f is None else f(cells)[:, 1:])
            if tally:
                told(cells, at_least(rate), cells, rate.clamp(max=1))
            return (rand(len(cells))[:, None] < -torch.expm1(-at_least(rate))).sum(1)

        draw(0, P, None)
        sprung = spring(torch.arange(N))
        if A is not None:
            has = torch.nn.functional.one_hot(sprung, L + 1)  # how many of each level every cell has
            has.index_put_((c[way[level > 0]], level[level > 0]), torch.ones(1, dtype=torch.long), accumulate=True)
            levels = torch.arange(1, L + 1)
            top_of = lambda v: ((has[v, 1:] > 0) * levels).amax(1)  # noqa: E731
            shown = top_of(torch.arange(N))
            seen = torch.cat([(shown == n).float().view(B, K, H, W) for n in range(1, L + 1)], 1)
            gain, gives = (A.alone(q) + A.gain(seen)).reshape(-1).contiguous(), A.giving()
            board, r, w = torch.arange(B)[:, None] * (K * H * W), torch.arange(-A.ROWS, A.ROWS + 1)[:, None], torch.arange(-A.COLS, A.COLS + 1)
            slots = torch.arange(S)[:, None, None] * (H * W)

            def put(cells, of, sign):
                """Pairs of the levels ``of`` come to the ``cells`` or go away: what the cells around gain or lose by it."""
                has.index_put_((cells, of), torch.full((1,), sign), accumulate=True)
                u = cells[shown[cells] != top_of(cells)].unique()
                m, k, j, x = u // (K * H * W), u // (H * W) % K, u // W % H, u % W
                at = (m * (S * H * W))[:, None, None, None] + slots + (j[:, None, None, None] + r).clamp(0, H - 1) * W + (x[:, None, None, None] + w) % W
                for n, one in ((shown[u], -1), (top_of(u), 1)):
                    is_ = n > 0
                    gain.index_add_(0, at[is_].reshape(-1), one * gives[j[is_], k[is_] + (n[is_] - 1) * K].reshape(-1))
                shown[u] = top_of(u)

            def f(v):
                """[n, L + 1]: a second one in a cell adds nothing, a deeper one what it gains more."""
                m, k = v // (K * H * W), v % (K * H * W)
                g = torch.cat([torch.zeros(len(v), 1), gain[(m * (S * H * W) + k)[:, None] + (levels - 1) * (K * H * W)]], 1)
                return torch.where(torch.arange(L + 1) <= shown[v][:, None], 1.0, (g - g.gather(1, shown[v][:, None])).exp())

            def move(cells, a, b, sign):
                sprang, went = cells[sprung[cells] > 0], torch.arange(a, b)[level[a:b] > 0]
                put(torch.cat([sprang, c[way[went]]]), torch.cat([sprung[sprang], level[went]]), sign)

            if tally:
                due = A.number(shows())
                due += A.BACK * (A.number(q) - due)
            for turn in range(A.ROUNDS):
                if tally:
                    none.zero_(), slope.zero_()
                for n, some in enumerate(parts):
                    a, b, here = 0 if n == 0 else ends[n - 1], ends[n], (some + board).reshape(-1)
                    move(here, a, b, -1)
                    draw(a, b, f)
                    sprung[here] = spring(here, f)
                    move(here, a, b, 1)
                if tally and turn < A.ROUNDS - 1:
                    short = (due - A.number(shows())).view(-1, L, A.K).transpose(1, 2).reshape(-1, L)  # [belts K, L]
                    more = torch.cholesky_solve(short[..., None], torch.linalg.cholesky(slope + torch.eye(L)))[..., 0].clamp(-0.7, 0.7)
                    gain += A.everywhere(more.view(-1, A.K, L).transpose(1, 2).reshape(-1, S)).expand(B, S, H, W).reshape(-1)
        back = torch.where(way >= 0, row[way.clamp_min(0)], -1)
        return back[rank], level[rank], sprung

    @property
    def level(self):
        """[K, Q]: the level of every class of every kind (``Couples.levels``); all are deep where nothing holds anything."""
        return torch.ones(self.K, len(DEPTHS), dtype=torch.long) if self.couples is None else self.couples.level

    def level_in(self, cells):
        """[n, Q]: the same for the kinds of the ``cells`` (counted through boards and kinds)."""
        return self.level[cells // (self.chain.H * self.chain.W) % self.K]

    def deep(self, p):
        """[B, K L, H, W]: how likely every cell has a deep pair of each level, of the open chain p [B, K, H, W, Q]."""
        return p.sum(-1) if self.couples is None else self.couples.chances(p)

    def step(self, pairs, lnE, classes: Classes, low, generator=None, q=None):
        """The boards [B, 3 K, H, W] six hours later, with the places of their pairs: every pair goes one of its ways or dies, others are born, and a cell shows
        the deepest it has. ``low`` [B, K, H, W, PARTS]: how likely a cell without a pair is in each of the ``classes`` of those; ``q``: what the open chain
        knows of the ``deep`` ones, for what the pairs hold of each other."""
        (B, K, H, W, Q), N = lnE.shape, lnE[..., 0].numel()
        i, c, s, dies, born, g = self.law(pairs, lnE)
        rand = lambda *n: torch.rand(*n, generator=generator)  # noqa: E731
        way, level, sprung = self.together(i, c, s, dies, born, q, rand)
        won = way[way >= 0]
        cell, w = c[won], torch.where(level[i[won], None] == self.level_in(c[won]), s[won], 0).cumsum(1)
        deep = (rand(len(won), 1) * w[:, -1:] >= w).sum(1).clamp_max(Q - 1)
        come = torch.full((N,), -1).scatter_reduce(0, cell, deep, "amax")
        up = at_least(torch.where(sprung[:, None] == self.level_in(torch.arange(N)), born, 0))  # a Poisson law: none deeper than e with the chance exp −Σ
        some = torch.where(sprung > 0, torch.expm1(-up[:, 0]), 0)  # of the deep ones there is one at least
        new = (torch.log1p(some * rand(N))[:, None] > -up).sum(1) - 1
        flat = torch.log1p(-rand(N))[:, None] > -up
        new = torch.where(sprung > 0, new, flat.sum(1) - 1)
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
