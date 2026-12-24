"""The refined field's pairs as chains in time: which pair goes on as which (design.md §65.45).

감자 (12-24 17:12, 17:15): the combination of the pairs is a topological operation, and the best combination is to be learned in that algebraic form.

The pairs of an analysis at their exact places go with the wind for six hours, φ_# c, and the next analysis has the pairs c′ = φ_# c + ∂m + b − d. Of
all moves m, births b and deaths d the best is wanted, but what a combination costs is not known: it is learned from the combinations themselves.
``learn`` begins with rough costs, finds the best combination of every two analyses in a row (``manifold.combination.best``), takes from all of them how
often a pair goes on, how its depth changes, how far from where the wind has taken it it lies and how many are born, and with these costs begins again,
until the combinations stay (Viterbi training, or hard EM; each round makes the combinations of the analyses likelier). ``laws`` tells what they say of the
life of the pairs, with the chance that two that have nothing to do with each other are taken for one: the pairs are combined with those of 28 days later.

``learn`` knows where the new pairs lie. In a chain of its own the operator knows but their cells, and then the best combination may take a pair that was born
for the one that the wind has brought. How likely that is, ``sure`` learns from where the analyses' pairs lie in truth: near the place where the wind has
taken them, or anywhere in the cell. (Taken for sure, the places of the vorticity's pairs were worse than none: −0.35 nats a pair outside the tropics.)

``open`` goes through the analyses as a forecast's own chain does: from the exact places of one of them on it is told only the cells of the pairs, and
combines each board with what the wind has brought. What such a chain expects of the cells six hours later is what the operator has to learn from; it
knows less of the places than the analyses, and one that has learned from their places alone trusts its own too much.

``bonds`` learns what holds near pairs of different kinds together at their exact places, and what keeps those of one kind apart (``chain.Bonds``): the places on
the analyses' boards are drawn again and again from the law of all pairs together, and what a couple gains at an offset is raised where the analyses have more
couples than were drawn and lowered where they have fewer. That difference is the gradient of the likelihood (stochastic approximation; in molecular modelling
the iterative Boltzmann inversion of Reith, Pütz & Müller-Plathe 2003).

    python scripts/topo/pair_chains.py winds                       # of the true states of a collection (day_frame.py), as the operator has them
    python scripts/topo/pair_chains.py learn --years 2013 … 2016   # → runs/topo/chains/costs.npz (day_board.py fit --exact, chain.Chain)
    python scripts/topo/pair_chains.py sure --years 2013 … 2016    # added to costs.npz
    python scripts/topo/pair_chains.py open --years 2009 … 2017    # → <year>.open.npy (day_board.py fit --open)
    python scripts/topo/pair_chains.py laws --years 2017
    python scripts/topo/pair_chains.py bonds --years 2013 … 2016 --unseen 2017   # → runs/topo/chains/bonds.npz
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "topo")]
from ncore.manifold.combination import best  # noqa: E402
from ncore.stochastic.chain import LEAST, Bonds, Chain, Costs  # noqa: E402
from ncore.stochastic.refined import LEVELS, MOVES, ROWS, Carrier  # noqa: E402

BELT = [f"{a:g}–{b:g}°" for a, b in zip((0, *Costs.BELTS), (*Costs.BELTS, 90))]


def winds(a):
    """The rotational wind at LEVELS of the true states 6, 12, 18 and 24 hours after the starts of a collection, on the coarse grid."""
    import torch
    import day_frame as df
    import day_net as dn
    from day_noise import tables_of
    from ncore.stochastic.panel import season
    z, st = df.load(a.collection, ()), np.load(os.path.join(ROOT, a.starts, "static.npz"))
    lat, lon = st["lat"].astype(float), st["lon"].astype(float)
    zeta = [z["rows"]["zeta"][0] + list(z["levels"]).index(p) for p in LEVELS]
    to_grid = (z["inv"] @ dn.cells_to_grid(*dn.sphere(z["inv"].shape[1]), lat, lon).T).astype(np.float32)
    carrier, dates = Carrier(lat, lon, z["deg"], to_grid), [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    mean = carrier.wind((torch.as_tensor(tables_of(z["world"])[0]["xbar"])[:, zeta].double() @ torch.as_tensor(z["fwd"]).double()).float()).numpy()
    out, k = np.empty((len(dates), 4, 6, len(lat), len(lon)), np.float16), 0
    S = season(np.array([d.timetuple().tm_yday - 1 for d in dates]))
    for p in df.parts(a.collection):
        n, (f, unit) = json.load(open(os.path.join(p, "state.json")))["done"], df.stored(p, "truth")
        unit = np.ones((f.shape[2], 1), np.float32) * unit
        for i in range(0, n, 64):
            x = f[i: min(n, i + 64)][:, :, zeta].astype(np.float32) * unit[zeta]
            u = carrier.wind(torch.from_numpy(x.reshape(-1, *x.shape[2:]))).numpy().reshape(len(x), *out.shape[1:])
            out[k + i: k + i + len(x)] = u + np.tensordot(S[k + i: k + i + len(x)], mean, 1)[:, None]
        k += n
    when = [dt.datetime(d.year, d.month, d.day, 18) + dt.timedelta(hours=6 * (h + 1)) for d in dates for h in range(4)]
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    np.savez(os.path.join(ROOT, a.out, "wind.npz"), wind=out.reshape(-1, *out.shape[2:]), year=np.int16([t.year for t in when]), index=np.int16([(t.timetuple().tm_yday - 1) * 4 + t.hour // 6 for t in when]))
    print(f"winds of {len(when)} times of {a.collection}")


def boards(a, year):
    """(z [T, K, H, W], ln(1 + depth); place [T, 2 K, H, W], in cells) of the analyses of a year."""
    b = np.load(os.path.join(ROOT, a.board, f"{year}.npy"), mmap_mode="r")
    p = np.load(os.path.join(ROOT, a.board, f"{year}.place.npy"), mmap_mode="r")
    T, K = len(b), 2 * len(ROWS)
    return (lambda i: np.log1p(np.asarray(b[i][:, :, :2], np.float32)).reshape(len(i), K, *b.shape[-2:])), (lambda i: p[i].reshape(len(i), 2 * K, *p.shape[-2:]).astype(np.float32) / 254), T


def gathered(a, chain, years, every, later: int = 1):
    """All moves that are possible between the analyses of the ``years`` (every ``every``-th time) and those ``later`` steps later, each pair carried by one step: what
    ``learned`` needs of them."""
    import torch
    w = np.load(os.path.join(ROOT, a.out, "wind.npz"))
    U, when = w["wind"], {(int(y), int(i)): n for n, (y, i) in enumerate(zip(w["year"], w["index"]))}
    got, old, new, n0, n1, steps = [], [], [], 0, 0, 0
    for y in years:
        z, place, T = boards(a, y)
        times = np.array([t for t in range(a.first, T - later, every) if (y, t + 1) in when])
        for i in np.array_split(times, max(1, len(times) // 24)):
            was = torch.from_numpy(np.concatenate([z(i), place(i)], 1))
            now, at = torch.from_numpy(z(i + later)), torch.from_numpy(place(i + later))
            pairs = chain.carried(was, torch.from_numpy(U[[when[y, t + 1] for t in i]].astype(np.float32)))
            e, c, _, dy, dx = chain.edges(pairs, now, at)
            (B, K, H, W), lat = now.shape, chain._lat(pairs[3])
            there = torch.nonzero(now.reshape(-1) > LEAST)[:, 0]
            nth = torch.full((now.numel(),), -1, dtype=torch.long)
            nth[there] = torch.arange(len(there))
            r, j = c // (H * W), c % (K * H * W)
            off = at.view(B, K, 2, H, W).transpose(1, 2).reshape(B, 2, -1)
            north = (dy - off[r // K, 0, j]) * chain.high
            east = (dx - off[r // K, 1, j]) * chain.high * chain.dlon / chain.dlat * chain._cos(pairs[3][e])
            got.append((e.numpy() + n0, nth[c].numpy() + n1, (north**2 + east**2).sqrt().numpy(), east.numpy(), north.numpy()))
            old.append((Costs.group(pairs[1].numpy(), lat.numpy(), K), Costs.depth(pairs[2].numpy()), pairs[2].numpy(), lat.numpy()))
            lats = chain._lat(torch.arange(H).float()).numpy()
            new.append((Costs.group((there // (H * W) % K).numpy(), lats[(there // W % H).numpy()], K), Costs.depth(now.reshape(-1)[there].numpy()), now.reshape(-1)[there].numpy()))
            n0, n1, steps = n0 + len(pairs[0]), n1 + len(there), steps + len(i)
    return [np.concatenate(v) for v in zip(*got)], [np.concatenate(v) for v in zip(*old)], [np.concatenate(v) for v in zip(*new)], steps


def combine(q, moves, old, new):
    """The best combination of all gathered pairs at the costs q: (mate, gain of every move)."""
    i, j, r = moves[:3]
    way = np.exp(-0.5 * (r[:, None] / q.wide[old[0][i]]) ** 2) / (2 * np.pi * (q.wide[old[0][i]] / 1e3) ** 2)
    gain = q.gain(old[0][i], old[1][i], new[1][j], new[0][j], way)
    return best(i, j, gain, len(old[0]), len(new[0])), gain


def learned(q, moves, old, new, mate, steps, area):
    """The costs that the combinations ``mate`` speak for; what few of a class have shown leans on its neighbours in depth."""
    G, Q = q.goes.shape
    i, j, r = moves[:3]
    on = mate[i] == j
    i, j, r = i[on], j[on], r[on]
    count = lambda g, d, w=None: np.bincount(g * Q + d, weights=w, minlength=G * Q).reshape(G, Q).astype(float)  # noqa: E731
    lean = lambda v: v + 0.02 * (np.roll(v, 1, -1) * (np.arange(Q) > 0) + np.roll(v, -1, -1) * (np.arange(Q) < Q - 1))  # noqa: E731
    all_, went = lean(count(old[0], old[1])), lean(count(old[0][i], old[1][i]))
    goes = ((went + 1) / (all_ + 2)).clip(0.02, 0.995)
    grows = np.bincount((old[0][i] * Q + old[1][i]) * Q + new[1][j], minlength=G * Q * Q).reshape(G, Q, Q).astype(float)
    grows = lean(lean(grows).transpose(0, 2, 1)).transpose(0, 2, 1) + 0.05
    born = lean(count(new[0], new[1]) - count(new[0][j], new[1][j]))
    g, w1, w2 = old[0][i], q.wide[old[0][i], 0], q.wide[old[0][i], 1]
    p1, p2 = q.near[g] * np.exp(-0.5 * (r / w1) ** 2) / w1**2, (1 - q.near[g]) * np.exp(-0.5 * (r / w2) ** 2) / w2**2
    p = p1 / (p1 + p2 + 1e-300)
    s = lambda w: np.bincount(g, weights=w, minlength=G) + 1e-3  # noqa: E731
    wide = np.stack([np.sqrt(s(p * r**2) / 2 / s(p)), np.sqrt(s((1 - p) * r**2) / 2 / s(1 - p))], 1)
    return Costs(goes, grows / grows.sum(-1, keepdims=True), (born + 0.5) / steps / area[:, None], wide.clip(30, 400), (s(p) / s(np.ones(len(p)))).clip(0.05, 0.95))


def belts():
    """[G]: the area (10⁶ km²) in which the pairs of a group are born, both hemispheres."""
    edge = np.sin(np.deg2rad([0, *Costs.BELTS, 90]))
    return np.tile(4 * np.pi * 6.371**2 * np.diff(edge), 2 * len(ROWS))


def learn(a):
    co, t0 = np.load(os.path.join(ROOT, a.starts, "static.npz")), time.time()
    q = Costs.first(2 * len(ROWS))
    chain = Chain(co["lat"].astype(float), co["lon"].astype(float), MOVES, costs=q.state())
    moves, old, new, steps = gathered(a, chain, a.years, a.every)
    print(f"{steps} steps of {a.years}: {len(old[0])} pairs, {len(new[0])} after them, {len(moves[0])} possible moves ({time.time() - t0:.0f} s)", flush=True)
    last = None
    for k in range(a.rounds):
        mate, gain = combine(q, moves, old, new)
        on = mate[moves[0]] == moves[1]
        print(f"round {k}: gain {gain[on].sum() / steps:.1f} a step, {np.mean(mate >= 0):.4f} go on, {0.0 if last is None else np.mean(mate != last):.4f} of the pairs combined anew ({time.time() - t0:.0f} s)", flush=True)
        q, last = learned(q, moves, old, new, mate, steps, belts()), mate
    np.savez(os.path.join(ROOT, a.costs), **q.state())
    told(q)


def told(q):
    name = [f"{r} {k}" for r in ROWS for k in ("high", "low")]
    for g in range(len(q.near)):
        print(f"  {name[g // len(BELT)]:10s} {BELT[g % len(BELT)]:7s} goes on by depth " + " ".join(f"{v:.2f}" for v in q.goes[g]) + f"; {q.wide[g, 0]:.0f} km ({q.near[g]:.2f}) and {q.wide[g, 1]:.0f} km"
              f" from where the wind took it; deeper than .5 {4 * q.birth[g, 2:].sum():.2f} are born a day in 10⁶ km²")


def laws(a):
    """How long the pairs live, chance taken off."""
    co, q = np.load(os.path.join(ROOT, a.starts, "static.npz")), np.load(os.path.join(ROOT, a.costs))
    q = Costs(**{k: q[k] for k in q.files})
    chain, on = Chain(co["lat"].astype(float), co["lon"].astype(float), MOVES, costs=q.state()), []
    for later in (1, 113):  # the next analysis; that of the same hour 28 days after it
        moves, old, new, _ = gathered(a, chain, a.years, a.every, later)
        mate = combine(q, moves, old, new)[0]
        deep = old[2] >= np.log1p(a.deep)
        on.append([np.bincount(old[0][deep], weights=w, minlength=len(q.near)) for w in (1.0 * (mate[deep] >= 0), None)])
    seen, chance = (u.reshape(len(ROWS), 2, -1).sum(1) / v.reshape(len(ROWS), 2, -1).sum(1) for u, v in on)
    go = (seen - chance) / (1 - chance)
    print(f"pairs deeper than {a.deep:g} of {a.years}: how many are still there six hours later, by chance alone, in truth; their mean life")
    for r, row in enumerate(ROWS):
        print(f"  {row:6s}" + "; ".join(f"{b} {seen[r, k]:.2f} {chance[r, k]:.2f} {go[r, k]:.2f}, {6 / (1 - go[r, k]):.0f} h" for k, b in enumerate(BELT)))
    return go


def onward(a, chain, years, every, size: int = 4):
    """Of every ``every``-th analysis, a few at a time: its pairs from their exact places after six hours in the wind (``Chain.carried``), the next analysis' board
    [B, K, H, W] and where its pairs lie in their cells, [B K H W, 2]."""
    import torch
    w = np.load(os.path.join(ROOT, a.out, "wind.npz"))
    U, when = w["wind"], {(int(y), int(i)): n for n, (y, i) in enumerate(zip(w["year"], w["index"]))}
    for y in years:
        z, place, T = boards(a, y)
        times = np.array([t for t in range(a.first, T - 1, every) if (y, t + 1) in when])
        for i in np.array_split(times, max(1, len(times) // size)):
            was, now = torch.from_numpy(np.concatenate([z(i), place(i)], 1)), torch.from_numpy(z(i + 1))
            (B, K, H, W), at = now.shape, torch.from_numpy(place(i + 1))
            yield chain.carried(was, torch.from_numpy(U[[when[y, t + 1] for t in i]].astype(np.float32))), now, at.view(B, K, 2, H, W).permute(0, 1, 3, 4, 2).reshape(-1, 2)


def chain_of(a, **more):
    """The chain of the pairs at the costs learned so far."""
    co, fine = np.load(os.path.join(ROOT, a.starts, "static.npz")), np.load(os.path.join(ROOT, a.fine, "static.npz"))
    with np.load(os.path.join(ROOT, a.costs)) as c:
        return Chain(co["lat"].astype(float), co["lon"].astype(float), MOVES, costs=dict(c), fine=(fine["lat"], fine["lon"]), **more)


def sureness(gain, more, g, G, lean: float = 100.0):
    """[G, 2]: a and b of ln q / (1 − q) = a · gain + b that make the places of the pairs [n] likeliest; ``more``: ln of how much likelier the place of each is by
    its way than anywhere in the cell, g: its group. First one law for all; each group's own leans on it with the weight of ``lean`` pairs."""
    import torch
    gain, more, g, first = torch.as_tensor(gain).double(), torch.as_tensor(more).double(), torch.as_tensor(g).long(), torch.tensor([[1.0, 0.0]], dtype=torch.double)
    for by in (torch.zeros_like(g), g):
        base = first[0].clone()
        x = base.expand(int(by.max()) + 1 if by is not g else G, 2).clone().requires_grad_()
        opt = torch.optim.LBFGS([x], max_iter=200, line_search_fn="strong_wolfe")

        def cost():
            opt.zero_grad()
            s = (x[by] * torch.stack([gain, torch.ones_like(gain)], 1)).sum(1)
            c = -(torch.logaddexp(s + more, torch.zeros_like(s)) - torch.nn.functional.softplus(s)).sum() + 0.5 * lean * (x - base).square().sum()
            (c / len(gain)).backward()
            return c / len(gain)
        opt.step(cost)
        first = x.detach()
    return first.numpy()


def sure(a):
    import torch
    chain, t0 = chain_of(a), time.time()

    def seen(years):
        got = []
        for pairs, now, place in onward(a, chain, years, a.every, 8):
            c, goes, gain, g = chain.going(pairs, now)
            here = goes.gather(1, chain.points(c, place[c])[:, None])[:, 0]
            got.append(np.stack([gain.numpy(), (here + torch.isfinite(goes).sum(1).log()).numpy(), g]))
        return np.concatenate(got, 1)

    def told_by(s, more):
        return np.logaddexp(s + more, 0) - np.logaddexp(s, 0)
    gain, more, g = seen(a.years)
    chain.costs.sure = sureness(gain, more, g.astype(int), len(chain.costs.near))
    np.savez(os.path.join(ROOT, a.costs), **chain.costs.state())
    print(f"{len(g)} pairs of {a.years} that go on by the best combination of the cells ({time.time() - t0:.0f} s); ln of how much likelier the true places are than any other in the cell, a pair, in {a.unseen}:")
    gain, more, g = seen(a.unseen)
    s, g = (chain.costs.sure[g.astype(int)] * np.stack([gain, np.ones_like(gain)], 1)).sum(1), g.astype(int)
    for r, row in enumerate(ROWS):
        for b, belt in enumerate(BELT):
            m = (g // (2 * len(BELT)) == r) & (g % len(BELT) == b)
            print(f"  {row:6s}{belt:8s} taken for sure {more[m].mean():6.3f}, as sure as the gain says {told_by(gain, more)[m].mean():.3f}, as learned {told_by(s, more)[m].mean():.3f}; "
                  f"{np.mean(1 / (1 + np.exp(-s[m]))):.2f} of {m.sum()} are the pair that the wind has brought")


def opened(a):
    """<year>.open.npy [T, K, H, W]: what the cells are to expect six hours later, ln(1 + depth), by an ``open`` chain (``chain.Chain``) that has the exact places of
    every ``--again``-th analysis and of all others only the cells; NaN where it would need the year before or a wind that is not there."""
    import torch
    chain, w = chain_of(a, open=True), np.load(os.path.join(ROOT, a.out, "wind.npz"))
    U, when = w["wind"], {(int(y), int(i)): n for n, (y, i) in enumerate(zip(w["year"], w["index"]))}
    for y in a.years:
        (z, place, T), t0 = boards(a, y), time.time()
        out, starts = np.full((T, *z([0]).shape[1:]), np.nan, np.float16), np.arange(0, T, a.again)
        board = torch.from_numpy(np.concatenate([z(starts), place(starts)], 1))
        for _ in range(a.again):
            starts = starts + 1
            on = np.array([t < T and (y, t) in when and np.isfinite(U[when[y, t]]).all() for t in starts])
            starts, board = starts[on], board[torch.as_tensor(on)]
            if not len(starts):
                break
            pairs = chain.carried(board, torch.from_numpy(U[[when[y, t] for t in starts]].astype(np.float32)), out.shape[1])
            out[starts] = chain.onto(pairs, len(starts), out.shape[1]).numpy()
            board = chain.combined(pairs, torch.from_numpy(z(starts)))
        np.save(os.path.join(ROOT, a.out, f"{y}.open.npy"), out)
        print(f"{y}: {np.isfinite(out[:, 0, 0, 0]).sum()} of {T} boards ({time.time() - t0:.0f} s)", flush=True)


def settling(a, chain, years, every):
    """What is to be settled on the analyses' boards, a few at a time: the pairs' cells, ln p of the points in them by the wind alone (``Chain.laws``), the points where
    they lie, and the boards."""
    import torch
    out = []
    for pairs, now, place in onward(a, chain, years, every):
        cell, p = chain.laws(pairs, now)
        out.append((cell, p.half(), chain.points(cell, place[cell]).to(torch.uint8), now.half()))
    return out


def counted(chain, cell, point, z, used=None):
    """[``Bonds.SHAPE``]: how many couples of the pairs lie at each of the offsets of the table (shared between the two hats that an offset lies between)."""
    import torch
    a, c, law, up, km = chain.couples(cell, z, used)
    Q, n = chain.at[1].shape[1], torch.arange(len(a))
    rows, east = (v[n, q] for v, q in zip(chain.offsets(cell, point, a, c, up, km), (point[a] // Q, point[a] % Q)))
    s = (a < c) & (rows.abs() < Bonds.ROWS) & (east.abs() < Bonds.REACH)
    u, shape = east[s] / Bonds.STEP + Bonds.HALF, Bonds.SHAPE(z.shape[1])
    i = u.long()
    at = (law[s] * (2 * Bonds.ROWS + 1) + rows[s] + Bonds.ROWS) * (2 * Bonds.HALF + 1) + i
    size = int(np.prod(shape))
    return (torch.bincount(at, 1 - (u - i), size) + torch.bincount(at + 1, u - i, size)).view(shape).double()


def told_by_bonds(chain, part):
    """[n]: how much likelier, ln, the pairs of a ``part`` (``settling``) are to lie where they do by the bonds and the wind than by the wind alone, each given where
    all others are (the pseudo-likelihood of the places, Besag 1975)."""
    (cell, p, point, z), B = part, chain.bonds
    p, point, z = p.float(), point.long(), z.float()
    a, c, law, up, km = chain.couples(cell, z, B.used)
    both = p.index_add(0, a, Bonds.gain(B.table, law, *chain.offsets(cell, point, a, c, up, km)).flatten(1))
    return (both.log_softmax(1) - p.log_softmax(1)).gather(1, point[:, None])[:, 0]


def bonds(a):
    import torch
    chain, t0 = chain_of(a, sweeps=1), time.time()
    parts, unseen = (settling(a, chain, y, e) for y, e in ((a.years, a.every), (a.unseen, 37)))
    rng, load = torch.Generator().manual_seed(0), lambda part: (part[0], part[1].float(), part[2].long(), part[3].float())
    of, free, at, B = [0] * a.turns, [0] * a.turns, [], sum(len(p[3]) for p in parts)
    for i, part in enumerate(parts):
        cell, p, point, z = load(part)
        at.append(chain._drawn(p, torch.rand(len(cell), generator=rng)))
        of[i % a.turns], free[i % a.turns] = of[i % a.turns] + counted(chain, cell, point, z), free[i % a.turns] + counted(chain, cell, at[-1], z)
    # a law is worth having if what each half of the boards says of it holds for the other half: ln of how much likelier its couples are by it
    holds, halves = 0, [(sum(of[h::2]), sum(free[h::2])) for h in (0, 1)]
    for (n, m), (others, drawn) in (halves, halves[::-1]):
        phi = torch.log((n + a.lean) / (m + a.lean))
        holds = holds + (others * phi - drawn * (phi.exp() - 1)).flatten(4).sum(-1)
    worth, nature, free = holds > a.worth * B, sum(of), sum(free)
    print(f"{B} boards of {a.years}: {sum(len(p[0]) for p in parts)} pairs, {int(nature.sum())} couples; {int(worth.sum())} laws of {worth.numel()} are worth having, "
          f"{holds[worth].sum() / B:.1f} nats a board, all others {holds[~worth].clamp_min(0).sum() / B:.1f} ({time.time() - t0:.0f} s)", flush=True)
    table = (worth[..., None, None] * torch.log((nature + a.lean) / (free + a.lean))).float() * 0.5
    for k in range(a.epochs):
        chain.bonds, drawn, t = Bonds(table), 0, k % a.turns
        for i in range(t, len(parts), a.turns):
            cell, p, _, z = load(parts[i])
            at[i] = chain.settled(cell, p, at[i], z, rng)
            drawn = drawn + counted(chain, cell, at[i], z, worth.flatten())
        off = torch.log((of[t] + a.lean) / (drawn + a.lean))
        rms = float((off**2 * of[t])[worth].sum() / of[t][worth].sum()) ** 0.5
        table = chain.bonds.table.view(table.shape) + (worth[..., None, None] * off * a.rate / (1 + k / a.turns)).float()
        if k % a.turns == a.turns - 1:
            chain.bonds = Bonds(table)
            p, on = torch.cat([told_by_bonds(chain, q) for q in unseen]), torch.cat([(q[1].amax(1, keepdim=True) - q[1] > 1e-2).logical_and(torch.isfinite(q[1])).any(1) for q in unseen])
            print(f"round {(k + 1) // a.turns}: the numbers of couples are off by {rms:.4f} (ln); unseen {a.unseen}: gained by the bonds {p.mean():.4f} nats a pair (born {p[~on].mean():.4f}, gone on {p[on].mean():.4f})"
                  f" ({time.time() - t0:.0f} s)", flush=True)
    np.savez(os.path.join(ROOT, a.bonds), table=Bonds(table).table.view(table.shape).numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["winds", "learn", "sure", "open", "laws", "bonds"])
    ap.add_argument("--collection", default="runs/topo/frame/it1")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--out", default="runs/topo/chains")
    ap.add_argument("--costs", default="runs/topo/chains/costs.npz")
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--every", type=int, default=13, help="every so many-th analysis and the one after it (13: all hours of the day in turn)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--deep", type=float, default=0.8)
    ap.add_argument("--bonds", default="runs/topo/chains/bonds.npz")
    ap.add_argument("--unseen", type=int, nargs="+", default=[2017], help="sure, bonds: the years on which they are tried")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="the refined field")
    ap.add_argument("--again", type=int, default=40, help="open: every so many-th analysis tells its pairs' places (40: a forecast of ten days)")
    ap.add_argument("--worth", type=float, default=0.5, help="bonds: what a law must tell of the couples of boards that it has not seen, nats a board")
    ap.add_argument("--lean", type=float, default=30.0, help="bonds: couples' worth of belief at every offset that there is nothing to gain")
    ap.add_argument("--rate", type=float, default=0.6)
    ap.add_argument("--turns", type=int, default=4, help="bonds: the boards are drawn again in so many turns")
    ap.add_argument("--epochs", type=int, default=40, help="bonds: how many turns")
    a = ap.parse_args()
    {"winds": winds, "learn": learn, "sure": sure, "open": opened, "laws": laws, "bonds": bonds}[a.mode](a)


if __name__ == "__main__":
    main()
