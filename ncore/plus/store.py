"""ERA5 at 1.5° as the + version keeps it, and what is learnt from it on the way (design.md §65.75).

One time is 67 maps on 120 × 240 points (``CHANNELS``: z, t, u, v, q on 13 pressure levels, the surface pressure, the temperature at
2 m), the archive's 121 rows moved half a row off the poles (``sphere.shift_rows``). On disk

    ROOT/norm.npz            centre [C, H, W] and unit [C]: x = centre + unit · stored
    ROOT/fixed.npz           the ground: surface geopotential, land, the height's spread inside a cell
    ROOT/state/YEAR.npy      float16 [times of the year, C, H, W], every six hours:   5.6 GB a year
    ROOT/need/YEAR.npy       int8, what the core's day from this time lacked (truth 24 h later − core):   2.8 GB a year
    ROOT/board/YEAR.npy      float16 [times, 36, 32, 64], the topology of every state (``board``):   0.2 GB a year
    ROOT/cell/YEAR.npy       uint8 [times, 12, 32, 64], the same as one class per kind and cell
    ROOT/*/YEAR.ok.npy       which times are there (the files are sparse; an interrupted stage goes on where it stopped)
    ROOT/climate.pt          the seasonal cycle of every point for each of the four hours

Times are counted in six-hour steps since 1959-01-01 00 UTC, the archive's own axis: ``k % 4`` is the hour of the day."""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import math
import os
import threading

import numpy as np
import torch
from torch import nn

from ncore.data import wb2_download as wb2
from ncore.plus.sphere import rows_of, shift_rows

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
CHANNELS = [f"{v}{p}" for v in "ztuvq" for p in LEVELS] + ["sp", "t2m"]
C, H, W = len(CHANNELS), 120, 240
KINDS = {"state": (np.float16, (C, H, W)), "need": (np.int8, (C, H, W)), "board": (np.float16, (36, 32, 64)), "cell": (np.uint8, (12, 32, 64))}
START = dt.datetime(1959, 1, 1)
YEAR = 365.2425  # days
WIDEST = 50.0  # the largest need in units that a byte still tells


def at(name: str) -> int:
    return CHANNELS.index(name)


def group(v: str) -> slice:
    """The 13 channels of z, t, u, v or q."""
    return slice(at(f"{v}{LEVELS[0]}"), at(f"{v}{LEVELS[-1]}") + 1)


def first_of(year: int) -> int:
    return (dt.datetime(year, 1, 1) - START).days * 4


def year_of(k: int) -> int:
    return (START + dt.timedelta(hours=6 * int(k))).year


def moment(k) -> str:
    return (START + dt.timedelta(hours=6 * int(k))).strftime("%Y-%m-%d %HZ")


def season(k: torch.Tensor) -> torch.Tensor:
    """The angle of the time in the year (rad)."""
    days = k.double() / 4
    return (2 * math.pi * torch.remainder(days, YEAR) / YEAR).float()


def timestamp(k: torch.Tensor) -> torch.Tensor:
    """Seconds since 1970 of the times (``ncore.physics.daily_insolation``)."""
    return (k.double() / 4 - (dt.datetime(1970, 1, 1) - START).days) * 86400.0


def sunlight(k: torch.Tensor, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """[B, H, W]: the cosine of the sun's zenith angle, 0 at night, at the times k [B]."""
    g = season(k)[:, None, None]
    decl = 0.006918 - 0.399912 * g.cos() + 0.070257 * g.sin() - 0.006758 * (2 * g).cos() + 0.000907 * (2 * g).sin()
    hour = 2 * math.pi * (k % 4)[:, None, None] / 4 + lon[None, None, :] - math.pi
    phi = lat[None, :, None]
    return (phi.sin() * decl.sin() + phi.cos() * decl.cos() * hour.cos()).clamp_min(0)


class Store:
    """The files of one root. ``read`` may be called from many threads."""

    def __init__(self, root: str):
        self.root = root
        self._files, self._lock = {}, threading.Lock()

    def path(self, *names) -> str:
        return os.path.join(self.root, *names)

    # ------------------------------------------------------------------ files of a year
    def create(self, kind: str, year: int) -> None:
        os.makedirs(self.path(kind), exist_ok=True)
        f, T, (dtype, shape) = self.path(kind, f"{year}.npy"), first_of(year + 1) - first_of(year), KINDS[kind]
        if not os.path.exists(f):
            np.lib.format.open_memmap(f, mode="w+", dtype=dtype, shape=(T, *shape)).flush()  # sparse until it is written
            np.save(self.path(kind, f"{year}.ok.npy"), np.zeros(T, bool))

    def ok(self, kind: str, year: int) -> np.ndarray:
        f = self.path(kind, f"{year}.ok.npy")
        return np.load(f) if os.path.exists(f) else np.zeros(first_of(year + 1) - first_of(year), bool)

    def years(self, kind: str) -> list[int]:
        d = self.path(kind)
        return sorted(int(f[:4]) for f in os.listdir(d) if f[4:] == ".npy") if os.path.isdir(d) else []

    def have(self, kind: str, years) -> np.ndarray:
        """The times that are there, in order."""
        return np.concatenate([np.zeros(0, np.int64)] + [first_of(y) + np.nonzero(self.ok(kind, y))[0] for y in sorted(years)])

    def _open(self, kind: str, year: int):
        """(the file as an array to write to, its number to read from)"""
        with self._lock:
            if (kind, year) not in self._files:
                f = self.path(kind, f"{year}.npy")
                self._files[kind, year] = np.load(f, mmap_mode="r+"), os.open(f, os.O_RDONLY)
            return self._files[kind, year]

    def read(self, kind: str, ks, out: np.ndarray | None = None) -> np.ndarray:
        """Every time in one piece: a disk far away is not asked for page after page."""
        out = np.empty((len(ks), *KINDS[kind][1]), KINDS[kind][0]) if out is None else out
        for i, k in enumerate(ks):
            y = year_of(k)
            m, fd = self._open(kind, y)
            if os.preadv(fd, [memoryview(out[i]).cast("B")], m.offset + (int(k) - first_of(y)) * out[i].nbytes) != out[i].nbytes:
                raise OSError(f"{self.path(kind, f'{y}.npy')} is shorter than its year")
        return out

    def write(self, kind: str, ks, x: np.ndarray) -> None:
        for k, v in zip(ks, x, strict=True):
            y = year_of(k)
            self._open(kind, y)[0][int(k) - first_of(y)] = v

    def mark(self, kind: str, ks) -> None:
        """The times are written: only now do they count."""
        with self._lock:
            for y in sorted({year_of(k) for k in ks}):
                self._files[kind, y][0].flush()
                done = self.ok(kind, y)
                done[[int(k) - first_of(y) for k in ks if year_of(k) == y]] = True
                f = self.path(kind, f"{y}.ok.npy")
                np.save(f + ".part.npy", done)
                os.replace(f + ".part.npy", f)


# ---------------------------------------------------------------------- the archive → the store
def fetch(meta: dict, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """One chunk of the archive (eight times) on the 120 rows, in physical units: times, [8, C, H, W] float32."""
    n = meta["geopotential/.zarray"]["chunks"][0]
    k = np.arange(chunk * n, min((chunk + 1) * n, meta["geopotential/.zarray"]["shape"][0]))
    x = np.empty((len(k), C, H + 1, W), np.float32)
    for name, v in {**wb2.LEVEL_VARS, **wb2.SURFACE_VARS}.items():
        x[:, group(v) if v in "ztuvq" else slice(at(v), at(v) + 1)] = \
            wb2._fetch_range(name, meta, k[0], k[-1] + 1, 1).reshape(len(k), -1, H + 1, W)
    x = torch.from_numpy(x)
    y = shift_rows(x)
    winds = slice(group("u").start, group("v").stop)
    y[:, winds] = shift_rows(x[:, winds], vector=True)
    y[:, group("q")] = y[:, group("q")].clamp_min(0)
    return k, y.numpy()


def download(root: str, years, workers: int = 16, days: tuple[int, int] | None = None, sample: int = 24, log=print) -> Store:
    """The years into the store, chunk by chunk, no raw files in between. ``days``: only these days of each year [first, last);
    ``sample``: chunks spread over the years from which the centre and the units are taken, the first time."""
    wb2.STORE = wb2.STORES["1.5"]
    meta, st = wb2._meta(), Store(root)
    os.makedirs(root, exist_ok=True)
    if [int(p) for p in wb2._read_1d("level", meta)] != list(LEVELS):
        raise ValueError("the archive holds other levels")
    n = meta["geopotential/.zarray"]["chunks"][0]
    if not os.path.exists(st.path("fixed.npz")):
        flat = lambda v: shift_rows(torch.from_numpy(np.ascontiguousarray(  # noqa: E731
            np.swapaxes(wb2._decode(wb2._get(f"{wb2.STORE}/{v}/0.0"), meta[f"{v}/.zarray"]), 0, 1)).astype(np.float32))).numpy()
        np.savez(st.path("fixed.npz"), orography=flat("geopotential_at_surface"), land=flat("land_sea_mask").clip(0, 1),
                 spread=flat("standard_deviation_of_orography").clip(0))
    span = lambda y: (first_of(y) + 4 * (days[0] if days else 0), min(first_of(y + 1), first_of(y) + 4 * days[1]) if days else first_of(y + 1))  # noqa: E731
    with cf.ThreadPoolExecutor(workers) as pool:
        if not os.path.exists(st.path("norm.npz")):
            every = [c for y in years for c in range(span(y)[0] // n, (span(y)[1] - 1) // n + 1)]
            pick = [every[int(i)] for i in np.linspace(0, len(every) - 1, min(sample, len(every))).round()]
            count, total, square = 0, np.zeros((C, H, W)), np.zeros((C, H, W))
            for f in cf.as_completed([pool.submit(fetch, meta, c) for c in pick]):
                x = f.result()[1].astype(np.float64)
                count, total, square = count + len(x), total + x.sum(0), square + (x * x).sum(0)
            centre = total / count
            area = np.cos(np.deg2rad(rows_of(H)))
            var = ((square / count - centre**2).mean(-1) * area).sum(-1) / area.sum()
            np.savez(st.path("norm.npz"), centre=centre.astype(np.float32), unit=np.sqrt(var).astype(np.float32))
            log(f"centre and units from {count} times")
        norm = np.load(st.path("norm.npz"))
        centre, unit = norm["centre"], norm["unit"][:, None, None]

        def one(c, k0, k1):
            k, x = fetch(meta, c)
            x = ((x - centre) / unit).astype(np.float16)
            keep = (k >= k0) & (k < k1)
            st.write("state", k[keep], x[keep])
            st.mark("state", k[keep])

        for y in years:
            st.create("state", y)
            k0, k1 = span(y)
            there, first = st.ok("state", y), first_of(y)
            todo = [c for c in range(k0 // n, (k1 - 1) // n + 1) if not there[max(c * n, k0) - first: min((c + 1) * n, k1) - first].all()]
            jobs = [pool.submit(one, c, k0, k1) for c in todo]
            for i, f in enumerate(cf.as_completed(jobs)):
                f.result()
                if (i + 1) % 50 == 0:
                    log(f"{y}: {i + 1} of {len(todo)} chunks")
            log(f"{y}: {int(st.ok('state', y).sum())} times")
    return st


# ---------------------------------------------------------------------- numbers ⇄ fields, on the GPU
class Units(nn.Module):
    """The stored numbers as fields and back: ``state`` (half precision → physical units), ``need`` (bytes → physical units; the byte
    b tells WIDEST-bounded units by sinh, a hundredth of a unit near zero) and ``pack`` (the need's bytes)."""

    def __init__(self, root: str):
        super().__init__()
        norm = np.load(os.path.join(root, "norm.npz"))
        put = lambda n, a: self.register_buffer(n, torch.as_tensor(np.asarray(a), dtype=torch.float32), persistent=False)  # noqa: E731
        put("centre", norm["centre"])
        put("unit", norm["unit"][:, None, None])
        f = os.path.join(root, "need_unit.npy")
        put("need_unit", np.load(f)[:, None, None] if os.path.exists(f) else np.full((C, 1, 1), np.nan))
        self.steps = math.asinh(WIDEST) / 127

    def state(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.addcmul(self.centre, raw.float(), self.unit)

    def need(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.sinh(raw.float() * self.steps) * self.need_unit

    def pack(self, need: torch.Tensor) -> torch.Tensor:
        return (torch.asinh(need / self.need_unit) / self.steps).round().clamp(-127, 127).to(torch.int8)


class Feed:
    """Batches read by threads ahead of the GPU. ``parts``: [(kind, steps after the time)], e.g. ("state", 4) = the state 24 h later;
    yields (times [B] on the CPU, [raw tensors of the parts on ``device``])."""

    def __init__(self, store: Store, parts, batches, device, workers: int = 8, ahead: int = 6):
        self.store, self.parts, self.batches, self.device = store, parts, batches, torch.device(device)
        self.workers, self.ahead = workers, ahead

    def _one(self, pool, ks):
        ks = np.asarray(ks)
        pin = self.device.type == "cuda"
        out, jobs = [], []
        for kind, off in self.parts:
            dtype, shape = KINDS[kind]
            raw = torch.empty((len(ks), *shape), dtype=torch.from_numpy(np.empty(0, dtype)).dtype, pin_memory=pin)
            v = raw.numpy()
            jobs += [pool.submit(self.store.read, kind, ks[i:i + 1] + off, v[i:i + 1]) for i in range(len(ks))]
            out.append(raw)
        return ks, out, jobs

    def __iter__(self):
        with cf.ThreadPoolExecutor(self.workers) as pool:
            line, it = [], iter(self.batches)
            while True:
                while len(line) < self.ahead:
                    ks = next(it, None)
                    if ks is None:
                        break
                    line.append(self._one(pool, ks))
                if not line:
                    return
                ks, out, jobs = line.pop(0)
                for j in jobs:
                    j.result()
                yield torch.as_tensor(ks), [x.to(self.device, non_blocking=True) for x in out]


def in_turn(ks, batch: int):
    ks = np.asarray(ks)
    return [ks[i:i + batch] for i in range(0, len(ks), batch)]


def at_random(ks, batch: int, steps: int, seed: int, start: int = 0):
    """Batches ``start`` … ``steps`` of an endless shuffle of the times: the same whenever a run goes on."""
    ks, per = np.asarray(ks), len(ks) // batch
    if per == 0:
        raise ValueError(f"{len(ks)} times do not fill a batch of {batch}")
    order, turn = None, -1
    for s in range(start, steps):
        if s // per != turn:
            turn = s // per
            order = np.random.default_rng((seed, turn)).permutation(ks)
        yield order[(s % per) * batch: (s % per + 1) * batch]


# ---------------------------------------------------------------------- the seasonal cycle
def year_waves(k: torch.Tensor, waves: int = 2) -> torch.Tensor:
    """[B, 1 + 2 waves]: 1, cos and sin of the year and its halves."""
    g = season(k)[:, None] * torch.arange(1, waves + 1, device=k.device)
    return torch.cat([g.new_ones(len(g), 1), g.cos(), g.sin()], 1)


class Climate(nn.Module):
    """What is normal at every point for the hour and the time of the year; ``fit`` makes it from the store."""

    def __init__(self, file: str):
        super().__init__()
        self.register_buffer("table", torch.load(file, map_location="cpu", weights_only=True).float(), persistent=False)  # [4, waves, C, H, W]

    def forward(self, k: torch.Tensor, channels=slice(None)) -> torch.Tensor:
        """[B, channels, H, W] in physical units."""
        g = year_waves(k.to(self.table.device))
        t = self.table[:, :, channels]
        return torch.stack([torch.einsum("w,wchd->chd", g[i], t[int(h)]) for i, h in enumerate((k % 4).tolist())])

    @staticmethod
    @torch.no_grad()
    def fit(store: Store, units: Units, years, file: str, every_days: int = 3, batch: int = 32, waves: int = 2, device="cpu", workers: int = 8) -> None:
        ks = store.have("state", years)
        ks = ks[(ks // 4) % every_days == 0]
        n = 1 + 2 * waves
        A = torch.zeros(4, n, n, dtype=torch.float64, device=device)
        B = torch.zeros(4, n, C, H, W, device=device)
        for k, (raw,) in Feed(store, [("state", 0)], in_turn(ks, batch), device, workers):
            g = year_waves(k.to(device), waves)
            for h in range(4):
                sel = (k % 4 == h).to(device)
                if bool(sel.any()):
                    A[h] += (g[sel].T @ g[sel]).double()
                    B[h] += torch.einsum("bw,bchd->wchd", g[sel], raw[sel].float())
        # so short a stretch that it does not hold a year (a trial run): the waves are held back by a little ridge
        ridge = 1e-3 * A[:, 0, 0].clamp_min(1)[:, None, None] * torch.eye(n, dtype=torch.float64, device=device)
        ridge[:, 0, 0] = 1e-9
        sol = torch.linalg.solve(A + ridge, B.double().flatten(2)).view_as(B).float()
        sol *= units.unit
        sol[:, 0] += units.centre
        torch.save(sol.cpu(), file)
