"""The three layers under way: ensembles of the + version, and how they are judged (design.md §65.75).

A member carries its state, what the core lacked the day before, its board and what the word said of it. ``World.day`` takes a batch of
members one day on; ``judge`` leads ensembles from many starts and keeps the scores of every start and lead; ``calibrate`` measures on such
forecasts (of a year that nobody has learnt from) what the days add up to in the mean. A forecast that does not hold (``BlowUp``) keeps its
scores up to that day, and ``table`` says how many did not reach the end."""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from ncore.dynamics.sigma_dual import BlowUp
from ncore.plus.board import CLAT, HOURS, WINDS, Pairs, Ride, Word, shares, shown
from ncore.plus.closure import DAY, Seeds
from ncore.plus.core import CoreDay
from ncore.plus.panels import First, Frame, Operator, Panel
from ncore.plus.sphere import rows_of
from ncore.plus.store import C, H, W, Store, at, group

SCORED = ("z500", "t850", "u250", "q700", "sp", "t2m")
WAYS = ("core", "closure", "mean", "noboard", "full")  # how much of the structure is on


def core_of(root: str, level: int, steps: int | None = None, cache: str | None = None, oro_path: str | None = None) -> CoreDay:
    """The core on the store's ground; its reference temperature is the archive's mean."""
    ground, norm = dict(np.load(os.path.join(root, "fixed.npz"))), np.load(os.path.join(root, "norm.npz"))
    area = np.cos(np.deg2rad(rows_of(H)))
    t_ref = (norm["centre"][group("t")].mean(-1) * area).sum(-1) / area.sum()
    more = {} if oro_path is None else {"oro_path": oro_path}
    return CoreDay(ground, t_ref, level=level, steps=steps, cache=cache or os.path.join(root, "cache"), **more)


def load(module: nn.Module, file: str) -> nn.Module:
    module.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["state"])
    return module.eval().requires_grad_(False)


def size_of(file: str) -> str:
    return torch.load(file, map_location="cpu", weights_only=True, mmap=True)["about"]["size"]


# ---------------------------------------------------------------------- the rides, on many cores
_RIDE = None


def _ready(depths, ranks):
    global _RIDE
    torch.set_num_threads(1)
    _RIDE = Ride(depths, ranks)


def _one(board, had, word, winds, seed):
    t = lambda v: None if v is None else torch.from_numpy(v)[None]  # noqa: E731
    return _RIDE.day(t(board), t(had), t(word), t(winds), torch.Generator().manual_seed(seed))[0].numpy()


class Rides:
    """``Ride.day`` for a batch, member by member with a seed each, so that the boards do not depend on the number of ``workers`` (0: here)."""

    def __init__(self, depths, ranks, workers: int = 0):
        self.pool = cf.ProcessPoolExecutor(workers, mp.get_context("spawn"), _ready, (depths, ranks)) if workers else None
        if not workers:
            global _RIDE
            _RIDE = Ride(depths, ranks)

    def day(self, board, had, word, winds, seeds) -> torch.Tensor:
        parts = [None if v is None else v.numpy() for v in (board, had, word, winds)]
        jobs = [tuple(None if v is None else v[i] for v in parts) + (int(s),) for i, s in enumerate(seeds)]
        if self.pool is not None:
            return torch.from_numpy(np.stack([f.result() for f in [self.pool.submit(_one, *j) for j in jobs]]))
        n = torch.get_num_threads()
        torch.set_num_threads(1)  # as in the pool: sums over more threads round differently, and what is drawn turns on the last digit
        try:
            return torch.from_numpy(np.stack([_one(*j) for j in jobs]))
        finally:
            torch.set_num_threads(n)


# ---------------------------------------------------------------------- the forecast
class Members(NamedTuple):
    k: torch.Tensor  # [B], the time
    x: torch.Tensor
    before: torch.Tensor
    board: torch.Tensor | None = None  # on the CPU, as the rides are
    had: torch.Tensor | None = None
    lead: int = 0


class World(nn.Module):
    """``way``: one of ``WAYS``. ``run``: the directory of the networks. ``level``: how much of what the operator draws is created; ``drift``
    [days, C, H, 1]: what a day adds in the mean, taken off (both from the run's ``tune.pt`` if it is there)."""

    def __init__(self, root: str, run: str, way: str = "full", core: CoreDay | None = None, workers: int = 0, flow_steps: int = 8, **k):
        super().__init__()
        if way not in WAYS:
            raise ValueError(f"{way}: not one of {WAYS}")
        self.way, self.flow_steps, self.level, self.drift = way, flow_steps, 1.0, None
        self.core, self.frame = core if core is not None else core_of(root, **k), Frame(root)
        file = lambda n: os.path.join(run, n)  # noqa: E731
        n = WAYS.index(way)
        if n >= 2:
            bases = sorted(f for f in os.listdir(run) if f.startswith("panel_") and f.endswith(".pt"))
            self.first = First([load(Panel(size_of(file(f))), file(f)) for f in bases])
            self.first.temper.copy_(torch.load(file("temper.pt"), map_location="cpu", weights_only=True))
        if n >= 3:
            self.operator, self.seeds = load(Operator(size_of(file("operator.pt"))), file("operator.pt")), Seeds(self.frame.coefficients, file("seeds.pt"))
            z = np.load(os.path.join(root, "pairs.npz"))
            self.pairs = Pairs(self.frame.sphere, self.frame.climate, z["unit"])
        if way == "full":
            self.rides = Rides(z["depths"], z["ranks"], workers)
            self.word = load(Word(Frame.TOLD + 2 * C, Frame.NUMBERS, size_of(file("word.pt")), torch.as_tensor(z["width"])), file("word.pt"))
            north, east = shares(rows_of(H), 360 / W * np.arange(W))
            self.register_buffer("north", north, persistent=False)
            self.register_buffer("east", east, persistent=False)
        if n >= 2 and os.path.exists(file("tune.pt")):
            t = torch.load(file("tune.pt"), map_location="cpu", weights_only=True)
            self.level, self.drift = float(t["level"]), t["drift"]

    def cells(self, x):
        """[…, 6, 32, 64]: the winds over the cells."""
        return self.north @ x[..., WINDS, :, :] @ self.east.T

    def begin(self, store: Store, ks, members: int) -> Members:
        """``members`` alike from each of the analyses ks: what the core lacked the day before is known at the start."""
        dev, u = self.frame.area.device, self.frame.units
        get = lambda kind, off: torch.from_numpy(store.read(kind, np.asarray(ks) + off)).to(dev)  # noqa: E731
        k, x, before = torch.as_tensor(np.asarray(ks)), u.state(get("state", 0)), u.need(get("need", -DAY))
        rep = lambda v: v.repeat_interleave(members, 0)  # noqa: E731
        board = rep(self.pairs(k, x).cpu()) if self.way == "full" else None
        return Members(rep(k), rep(x), rep(before), board)

    @torch.no_grad()
    def day(self, m: Members, generator: torch.Generator | None = None) -> tuple[Members, list[torch.Tensor], dict]:
        """→ the members a day later, their states at 6, 12, 18 and 24 h, and what was told on the way (for the checks)."""
        F, k, x = self.frame, m.k, m.x
        path = self.core(x, F.climate(k, group("t")), on_the_way=HOURS)
        f, on, board, had = path[-1], {}, m.board, m.had
        new = f.clone()
        if self.way != "core":
            new = f + F.closure.known(k, x, f, m.before)
        if self.way in WAYS[2:]:
            a = new
            mean, v = self.first(F.told(k, x, a, m.before), F.numbers(k))
            rest = mean
            if self.way in WAYS[3:]:
                second, numbers = F.second(k, x, a, m.before, mean, v), F.numbers(k)
                has = torch.full((len(x),), float(self.way == "full"), device=x.device)
                boards = x.new_zeros(len(x), Operator.BOARDS, 36, len(CLAT), 64)
                if self.way == "full":
                    word = self.word(second, numbers).exp()
                    ahead = a + mean * F.unit - f
                    winds = torch.stack([self.cells(x)] + [self.cells(path[h] + (h + 1) / HOURS * ahead) for h in range(HOURS - 1)], 1)
                    seeds = torch.randint(2**31, (len(x),), generator=generator, device=None if generator is None else generator.device).tolist()
                    day = self.rides.day(board, had, word.cpu(), winds.cpu(), seeds)
                    board, had, boards = day[:, -1], word[:, -1].cpu(), day[:, 1::2]
                    on["boards"] = day
                maps, numbers = self.operator.given(second, numbers, boards, has)
                r = self.operator.draw(self.seeds.draw(len(x), generator), maps, numbers, self.flow_steps)
                rest = mean + self.level * (0.5 * v).exp() * r
            new = a + rest * F.unit
        if self.drift is not None and m.lead < len(self.drift):
            new = new - self.drift[m.lead].to(new.device)
        new[:, group("q")] = new[:, group("q")].clamp_min(0)
        if not bool(new.isfinite().all()):
            raise BlowUp(f"what is added on day {m.lead + 1} is not finite")
        need = new - f
        states = [path[h] + (h + 1) / HOURS * need for h in range(HOURS - 1)] + [new]  # what is lacking grows evenly through the day
        return Members(k + DAY, new, need, board, had, m.lead + 1), states, on


# ---------------------------------------------------------------------- the scores
def crps(ens: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """The fair CRPS of the members [M, …]: they are drawn independently of each other."""
    M = len(ens)
    miss = (ens - truth).abs().mean(0)
    if M == 1:
        return miss
    s = ens.sort(0).values
    w = torch.arange(1, M + 1, device=ens.device, dtype=ens.dtype) * 2 - M - 1
    return miss - (s * w.view(-1, *[1] * (s.dim() - 1))).sum(0) / (M * (M - 1))


def judge(world: World, store: Store, starts, members: int = 8, days: int = 10, batch: int = 32, seed: int = 0, log=print) -> dict:
    """Scores by start, lead and variable of ``SCORED``: "rmse2" of the ensemble mean, "crps", "spread2" (their variance, unbiased), "climate2" (the
    season's normal); "daily2", "daily_spread2", "daily_climate2": of z500's daily means on the 5.625° grid (6, 12, 18, 24 h); "bias" [starts,
    days, C, H]: the zonal mean of the ensemble mean − truth; "members". Of the topology, when the members are drawn: "pairs" [starts, days]: the
    CRPS of the boards of their fields, ln(1 + depth) cell by cell; "deep" [starts, days, 12]: how many deep pairs a field has for each of
    nature's (a normal law with nature's power and its rms at every latitude has 1.4: nature gathers the same power in fewer); "shown", "own"
    [starts, days, 12]: the same boards beside those that were drawn for them (``board.shown``); "chance": what the field of another member from
    the same start shows of them. Only what a field shows beyond that is the operator following its board."""
    F, dev = world.frame, world.frame.area.device
    starts, per = np.asarray(starts), max(1, batch // members)
    ch = [at(v) for v in SCORED]
    area = F.area / H
    mean = lambda e: (e * area).sum((-2, -1)) / W  # noqa: E731
    N, V = len(starts), len(ch)
    out = {n: np.full((N, days, V), np.nan) for n in ("rmse2", "crps", "spread2", "climate2")}
    out |= {n: np.full((N, days), np.nan) for n in ("daily2", "daily_spread2", "daily_climate2", "pairs")}
    out |= {n: np.full((N, days, 12), np.nan) for n in ("deep", "shown", "own", "chance")}
    out |= {"bias": np.full((N, days, C, H), np.nan, np.float32), "members": np.array(members)}
    north, east = (v.to(dev) for v in shares(rows_of(H), 360 / W * np.arange(W)))
    coarse = lambda z: north @ z @ east.T  # noqa: E731
    small = torch.as_tensor(np.cos(np.deg2rad(CLAT)), dtype=torch.float32, device=dev)[:, None]
    small = small / small.mean()
    truth_at = lambda ks: F.units.state(torch.from_numpy(store.read("state", ks)).to(dev))  # noqa: E731
    for i in range(0, N, per):
        some = starts[i:i + per]
        g = torch.Generator(dev).manual_seed(seed * 100003 + int(some[0]))
        m, M, S = world.begin(store, some, members), members, len(some)
        for d in range(days):
            try:
                m, states, on = world.day(m, g)
            except BlowUp as e:
                log(f"the forecasts from {some.tolist()} end before day {d + 1}: {e}")
                break
            k = some + DAY * (d + 1)
            truth, ens = truth_at(k), m.x.view(S, M, C, H, W)
            middle, clim = ens.mean(1), F.climate(torch.as_tensor(k))
            at_ = (slice(i, i + S), d)
            out["bias"][at_] = (middle - truth).mean(-1).cpu().numpy()
            out["rmse2"][at_] = mean((middle - truth)[:, ch].square()).cpu().numpy()
            out["climate2"][at_] = mean((clim - truth)[:, ch].square()).cpu().numpy()
            if M > 1:
                out["spread2"][at_] = mean(ens[:, :, ch].var(1)).cpu().numpy()
            out["crps"][at_] = mean(crps(ens[:, :, ch].transpose(0, 1), truth[:, ch])).cpu().numpy()
            z, hours = at("z500"), k[:, None] - DAY + np.arange(1, HOURS + 1)
            fore = torch.stack([s[:, z] for s in states]).mean(0).view(S, M, H, W)
            true = truth_at(hours.ravel())[:, z].view(S, HOURS, H, W).mean(1)
            normal = F.climate(torch.as_tensor(hours.ravel()), [z])[:, 0].view(S, HOURS, H, W).mean(1)
            over = lambda e: (e * small).mean((-2, -1)).cpu().numpy()  # noqa: E731
            out["daily2"][at_], out["daily_climate2"][at_] = over(coarse(fore.mean(1) - true).square()), over(coarse(normal - true).square())
            if M > 1:
                out["daily_spread2"][at_] = over(coarse(fore).var(1))
            if world.way in WAYS[3:]:
                own, nature = world.pairs(m.k, m.x).view(S, M, 36, len(CLAT), 64), world.pairs(torch.as_tensor(k), truth)
                out["pairs"][at_] = (crps(own[:, :, :12].transpose(0, 1), nature[:, :12]) * small).mean((1, 2, 3)).cpu().numpy()
                own, nature = own.cpu(), nature.cpu()
                for s in range(S):
                    out["deep"][i + s, d] = shown(nature[s].expand(M, -1, -1, -1), own[s])[1].numpy()
                    if "boards" in on:
                        asked = on["boards"][s * M:(s + 1) * M, -1]
                        out["shown"][i + s, d], out["own"][i + s, d] = (v.numpy() for v in shown(asked, own[s]))
                        out["chance"][i + s, d] = shown(asked, own[s].roll(1, 0))[0].numpy()
        z = SCORED.index("z500")
        far = lambda v: " ".join(f"{np.sqrt(_mean(v[: i + S, d])):.0f}" for d in range(days))  # noqa: E731
        log(f"starts {i + S}/{N}: z500 rmse {far(out['rmse2'][:, :, z])}; daily, 5.625°: {far(out['daily2'])}")
    return out


def _mean(v) -> float:
    """Over the forecasts that have got there."""
    v = np.asarray(v)[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def table(out: dict, leads=(1, 2, 3, 5, 7, 10)) -> str:
    """The scores as text. "rmse ∞" is the error of the mean of members without end, rmse² − spread² / members: members drawn independently of
    each other leave a part of their noise in the mean, which those of w16 (their noise adds up to nothing on the first day) do not."""
    days, M = out["rmse2"].shape[1], int(out["members"])
    leads = [d for d in leads if d <= days]
    rows = ["day               " + "".join(f"{d:>9d}" for d in leads)]
    if short := int(np.isnan(out["rmse2"][:, -1, 0]).sum()):
        rows.insert(0, f"NOT ALL HOLD: {short} of {len(out['rmse2'])} forecasts end before day {days}")
    root = lambda a, d, *i: float(np.sqrt(_mean(a[(slice(None), d - 1, *i)])))  # noqa: E731
    many = lambda a, s, d, *i: float(np.sqrt(max(root(a, d, *i) ** 2 - root(s, d, *i) ** 2 / M, 0)))  # noqa: E731
    for j, v in enumerate(SCORED):
        rows.append(f"{v:6s} rmse       " + "".join(f"{root(out['rmse2'], d, j):9.4g}" for d in leads))
        rows.append(f"{v:6s} climate    " + "".join(f"{root(out['climate2'], d, j):9.4g}" for d in leads))
        rows.append(f"{v:6s} CRPS       " + "".join(f"{_mean(out['crps'][:, d - 1, j]):9.4g}" for d in leads))
        if M > 1:
            rows.append(f"{v:6s} rmse ∞     " + "".join(f"{many(out['rmse2'], out['spread2'], d, j):9.4g}" for d in leads))
            rows.append(f"{v:6s} spread/err " + "".join(f"{root(out['spread2'], d, j) / root(out['rmse2'], d, j):9.2f}" for d in leads))
    rows.append("z500 daily means, 5.625°: rmse  " + "".join(f"{root(out['daily2'], d):9.4g}" for d in leads))
    if M > 1:
        rows.append("                       rmse ∞   " + "".join(f"{many(out['daily2'], out['daily_spread2'], d):9.4g}" for d in leads))
    rows.append("                       climate  " + "".join(f"{root(out['daily_climate2'], d):9.4g}" for d in leads))
    line = lambda t, a: rows.append(f"{t:30s}" + "".join(f"{_mean(a[:, d - 1]):9.3g}" for d in leads))  # noqa: E731
    if np.isfinite(out["pairs"]).any():
        line("pairs  CRPS", out["pairs"])
        line("       deep ones over nature's", out["deep"])
    if np.isfinite(out["shown"]).any():
        line("       of the drawn, shown", out["shown"])
        line("       by another member", out["chance"])
        line("       deep ones over the drawn", out["own"])
    return "\n".join(rows)


def calibrate(out: dict) -> torch.Tensor:
    """[days, C, H, 1]: what every day adds to the mean error, from the "bias" of ``judge``, drawn to 0 as far as it could be chance."""
    b = out["bias"].astype(np.float64)
    b = b[np.isfinite(b).all((1, 2, 3))]
    n, m = len(b), b.mean(0)
    smooth = lambda v: np.apply_along_axis(lambda q: np.convolve(np.pad(q, 5, mode="edge"), np.ones(11) / 11, mode="valid"), -1, v)  # noqa: E731
    noise, m = smooth(b.var(0, ddof=1) / n), smooth(m)
    m = m * (1 - noise / np.maximum(smooth(m**2), noise + 1e-30)).clip(0)
    step = np.diff(m, axis=0, prepend=0)
    return torch.as_tensor(step[..., None], dtype=torch.float32)
