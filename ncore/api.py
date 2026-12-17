"""N-core as one object: build a world, forecast, get xarray back, score it (design.md §53).

The shape follows the public cores and model hubs (web survey 2026-12-17):

* NeuralGCM: ``from_checkpoint`` → ``encode`` / ``advance`` / ``decode``, xarray in and out;
* SpeedyWeather.jl: pick a model, initialise, ``run!`` with NetCDF output;
* anemoi-inference: one YAML file (checkpoint, date, lead time, input, output) and a command line;
* Earth2Studio: a prognostic model with its coordinates, a data source and an IO backend;
* WeatherBench2: forecasts as ``(time, prediction_timedelta, level, latitude, longitude)`` with ERA5 names.

    from ncore.api import NCore
    m = NCore("v6do", data="data/era5_5p625_daily")            # a registered world (``NCore.worlds()``)
    ds = m.forecast(["2020-03-01", "2020-03-08"], days=10)      # xarray.Dataset, ensemble mean (+ members)
    table = m.score(ds)                                        # RMSE / ACC against ERA5 by lead day
    ds.to_netcdf("forecast.nc")

    # lower level, as NeuralGCM: one daily-mean state → mesh state → one day → grid
    x0, t0 = m.initial_state("2020-03-01")
    s = m.encode(x0)                                           # the state on the two icosahedral manifolds
    y = m.step(x0, t0)                                         # the grid state one day later

One step is one day: the initial state is the daily mean of the date (00/06/12/18 UTC) and the forecast for lead k is
the daily mean of date + k, on the 64 × 32 grid (5.625°) and 13 pressure levels of the ERA5 data directory.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ERA5 / WeatherBench2 names of the core's variables (CF standard names in the attributes)
VARIABLES = {
    "u": ("u_component_of_wind", "m s-1", "eastward_wind"),
    "v": ("v_component_of_wind", "m s-1", "northward_wind"),
    "t": ("temperature", "K", "air_temperature"),
    "z": ("geopotential", "m2 s-2", "geopotential"),
    "q": ("specific_humidity", "kg kg-1", "specific_humidity"),
}
SURFACE = ("surface_pressure", "Pa", "surface_air_pressure")
SHORT = {"z500": ("z", 500), "t850": ("t", 850), "u250": ("u", 250), "v250": ("v", 250), "u850": ("u", 850),
         "q700": ("q", 700), "t500": ("t", 500), "z850": ("z", 850)}


@dataclass
class World:
    """A registered configuration of the core. ``variant``: RiemannianGCM kwargs on top of the base core (as
    scripts/ito_exchange.py builds them), or ``spec``: a Forecaster world spec. ``members``: ensemble members per
    initial state (centred random forces); ``warm_start``: the Π field's random force starts from yesterday's
    unexplained residual (the §50 evaluation)."""

    name: str
    about: str
    section: str
    variant: dict | None = None
    spec: str | None = None
    members: int = 1
    warm_start: bool = False
    scores: dict = field(default_factory=dict)


def _json(path: str) -> dict:
    return json.load(open(os.path.join(ROOT, path)))


def _v6(world: str, tables: str, noise: float) -> dict:
    v = _json(world)
    v["pi_field"] = {"tables": tables, "evolution": "flow", "noise": noise}
    return v


def _law(tables: str, split: str, **drive) -> dict:
    """design.md §54: the v6do world whose Π random force carries the Itô part (one stochastic law; its reservoir comes
    with it, no kick of its own). ``drive``: more keys of ``noise_drive`` (§55: rbar, closure, reservoir)."""
    v = _json("docs/results/pifield/world_v6do.json")
    v.pop("energy_exchange", None)
    v["pi_field"] = {"tables": tables, "evolution": "flow", "noise": 1.0, "noise_q": "residual",
                     "noise_drive": {"split": split, **drive}}
    return v


def _registry() -> dict[str, World]:
    worlds = [
        World("v6do", "core v6: two icosahedral manifolds + Itô energy exchange + Π field, orographic drag, Π·Itô "
              "refitted on it (best ensemble, no neural network)", "§50",
              variant=_v6("docs/results/pifield/world_v6do.json", "docs/results/pifield/pi_field_v6do.pt", 0.8601),
              members=4, warm_start=True,
              scores={"year": 2018, "z500_ens_mean": {"d1": 144, "d3": 357, "d5": 547, "d7": 682, "d10": 778}}),
        World("v6dh", "core v6 on hybrid σ–p layers, Π·Itô refitted over four mesh orientations", "§51",
              variant=_v6("docs/results/pifield/world_v6dh.json", "docs/results/pifield/pi_field_v6dh.pt", 0.9009),
              members=4, warm_start=True),
        World("v6law", "core v6do with Π and Itô as one stochastic law: the Itô reservoir's release and the law's "
              "annihilation drive the Π random force (under test)", "§54",
              variant=_law("docs/results/pifield/pi_field_v6do.pt", "docs/results/pifield/noise_split_v6do.pt"),
              members=4, warm_start=True),
        World("v6law_ons", "v6law with the least-dissipation (Onsager) refit of the Π law (under test)", "§54",
              variant=_law("docs/results/pifield/pi_field_v6do_onsager.pt",
                           "docs/results/pifield/noise_split_v6do_onsager.pt"),
              members=4, warm_start=True),
        World("v6law_pw", "v6law whose reservoir pays, on every path, the energy its share of the random force injects "
              "(backscatter efficiency 0.17; under test)", "§55",
              variant=_law("docs/results/pifield/pi_field_v6do.pt", "docs/results/pifield/noise_split_v6do.pt",
                           rbar=0.134, reservoir={"ledger": "pathwise", "c_visc": 0.17, "c_ape": 0.17}),
              members=4, warm_start=True),
        World("v6law_full", "v6law closed as one GENERIC ledger: annihilation and the resolved dissipation fill the "
              "reservoir, which pumps the stimulated creation and pays all of the random force (under test)", "§55",
              variant=_law("docs/results/pifield/pi_field_v6do.pt", "docs/results/pifield/noise_split_v6do.pt",
                           rbar=1.95, closure="full"),
              members=4, warm_start=True),
        World("pure", "the pure core: two manifolds on hybrid σ–p layers, orographic drag, boundary-layer heat, "
              "planetary damping (5 d), a mesh vertex on the pole; no Π field, no noise (deterministic)", "§49 (c3)",
              variant=_json("docs/results/d10loop/specs6.json")["c3"], members=1,
              scores={"year": 2018, "z500": {"d10": 816}}),
        World("climatology", "day-of-year ERA5 climatology of the climatology years (±15-day running mean)", "—",
              spec="clim"),
    ]
    return {w.name: w for w in worlds}


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class NCore:
    """One world of the core with its data directory. ``world``: a registered name (``NCore.worlds()``), a
    ``core:{JSON}`` / Forecaster spec, or a path to a JSON file of RiemannianGCM kwargs (a variant)."""

    def __init__(self, world: str = "v6do", data: str = "data/era5_5p625_daily", members: int | None = None,
                 seed: int = 0, threads: int | None = None, warm_start: bool | None = None,
                 clim_years=(2015, 2016, 2017)):
        from ncore.forecast import CORE_E2, Forecaster

        torch.set_num_threads(int(threads or os.environ.get("NCORE_THREADS", 4)))
        torch.set_flush_denormal(True)
        reg = _registry()
        if world in reg:
            w = reg[world]
        elif world.endswith(".json") and os.path.exists(world):
            w = World(os.path.splitext(os.path.basename(world))[0], f"variant {world}", "—", variant=json.load(open(world)))
        else:
            w = World(world, f"spec {world}", "—", spec=world)
        self.world = w
        self.members = int(members if members is not None else w.members)
        self.warm_start = bool(w.warm_start if warm_start is None else warm_start)
        self.seed = int(seed)
        self.data = data
        if w.variant is not None:
            kw = json.loads(json.dumps(CORE_E2))
            kw.update(structure_preserving=True, conservation=[])
            v = json.loads(json.dumps(w.variant))
            v.pop("warm_start", None)
            if "pi_field" in v and float(v["pi_field"].get("noise", 1.0)) > 0:
                v["pi_field"]["members"] = self.members
            if "energy_exchange" in v:
                v["energy_exchange"]["members"] = self.members
            kw.update(v)
            self.spec = "core:" + json.dumps(kw)
        else:
            self.spec = w.spec
        self.fc = Forecaster(data, {w.name: self.spec}, clim_years=clim_years)
        self.model = self.fc.models.get(w.name)
        self.lat, self.lon, self.levels = self.fc.lat, self.fc.lon, list(self.fc.levels)

    # ------------------------------------------------------------------ registry
    @staticmethod
    def worlds() -> dict[str, World]:
        """The registered worlds (name → World)."""
        return _registry()

    # ------------------------------------------------------------------ low level
    def initial_state(self, dates) -> tuple[dict, torch.Tensor]:
        """Daily-mean ERA5 states of the dates from the data directory: ({u, v, t, z, q [N, 13, 32, 64], sp, t2m
        [N, 32, 64]}, unix times [N])."""
        return self.fc.initial_state(dates)

    def inputs_from_xarray(self, ds) -> tuple[dict, torch.Tensor]:
        """An xarray.Dataset with ERA5 / WeatherBench2 names on the core's grid (dims time, level, latitude,
        longitude; latitude south → north) → the core's input dict and unix times. ``2m_temperature`` is optional
        (it is persisted as the lower boundary; absent: the lowest level's temperature)."""
        ds = ds.sortby("latitude")
        if "time" not in ds.dims:
            ds = ds.expand_dims("time")
        x = {}
        for k, (name, _, _) in VARIABLES.items():
            x[k] = torch.as_tensor(ds[name].sel(level=self.levels).transpose("time", "level", "latitude",
                                                                               "longitude").values, dtype=torch.float32)
        x["sp"] = torch.as_tensor(ds[SURFACE[0]].transpose("time", "latitude", "longitude").values, dtype=torch.float32)
        if "2m_temperature" in ds:
            x["t2m"] = torch.as_tensor(ds["2m_temperature"].transpose("time", "latitude", "longitude").values,
                                       dtype=torch.float32)
        else:
            x["t2m"] = x["t"][:, -1].clone()
        t = torch.tensor([(np.datetime64(v, "s") - np.datetime64(0, "s")).astype(np.int64) for v in ds["time"].values],
                         dtype=torch.float64)
        return x, t

    def encode(self, x: dict):
        """Grid state → the core's state on the two manifolds (σ/hybrid layers, wind as a 1-form on the rhombi)."""
        if self.model is None:
            raise ValueError("the climatology world has no model state")
        with torch.no_grad():
            return self.model.balance(self.model.encode(x))

    def step(self, x: dict, t0: torch.Tensor) -> dict:
        """One day of the model from the grid state x at unix times t0 (as the forecast loop runs it)."""
        with torch.no_grad():
            return self.model(x, {"time": t0, "cosz_offsets_h": self.fc.cosz})

    # ------------------------------------------------------------------ forecast
    def forecast(self, dates, days: int = 10, keep_members: bool = False, x0: dict | None = None,
                 t0: torch.Tensor | None = None, log=print):
        """Free forecasts from the daily means of ``dates`` (or from ``x0``, ``t0``) → xarray.Dataset with dims
        (time, prediction_timedelta, [number,] level, latitude, longitude): the ensemble mean of ``members``
        members, and with ``keep_members`` the members themselves (dim ``number``)."""
        import xarray as xr

        from ncore.forecast import from_arr  # noqa: F401  (layout of the channels)

        if x0 is None:
            dates = [dates] if isinstance(dates, str) else list(dates)
            x0, t0 = self.initial_state(dates)
        n, M, name = t0.shape[0], self.members, self.world.name
        t_start = time.time()
        if self.model is None:  # climatology
            out = self.fc.run(x0, t0, days)[name]
            mem = None
        else:
            xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}
            tm = t0.repeat_interleave(M, 0)
            if self.model.exchange is not None:
                self.model.exchange.generator = torch.Generator().manual_seed(self.seed * 100003)
            if self.model.pi is not None:
                self.model.pi.generator = torch.Generator().manual_seed(self.seed * 100003 + 7)
            with torch.no_grad():
                if self.model.pi is not None and (self.warm_start or self.model.pi.momentum):
                    self.fc.pi_warm_start(x0, t0, members=M, random_force=self.warm_start)
                arr = self.fc.run(xm, tm, days, log=(lambda m: log(f"{name}: {m} ({time.time() - t_start:.0f} s)"))
                                  if log else None)[name]
            mem = arr.reshape(n, M, *arr.shape[1:])
            out = mem.mean(1)
        if log:
            log(f"{name}: {n} initial dates × {M} members × {days} days in {time.time() - t_start:.0f} s, "
                f"failed {self.fc.failed.get(name, 0)}")
        return self.to_xarray(out, t0, members=mem if keep_members and M > 1 else None)

    def to_xarray(self, out: np.ndarray, t0: torch.Tensor, members: np.ndarray | None = None):
        """[N, D, C, H, W] (and members [N, M, D, C, H, W]) → xarray.Dataset with ERA5 / WeatherBench2 names."""
        import xarray as xr

        L = len(self.levels)
        N, D = out.shape[:2]
        init = np.array([np.datetime64(int(t), "s") for t in t0.tolist()], dtype="datetime64[ns]")
        lead = np.array([np.timedelta64(k, "D") for k in range(1, D + 1)], dtype="timedelta64[ns]")
        coords = {"time": init, "prediction_timedelta": lead, "level": np.array(self.levels, np.int32),
                  "latitude": np.asarray(self.lat, np.float64), "longitude": np.asarray(self.lon, np.float64)}
        dims3 = ("time", "prediction_timedelta", "level", "latitude", "longitude")
        dims2 = ("time", "prediction_timedelta", "latitude", "longitude")
        data = {}
        for i, (k, (name, units, std)) in enumerate(VARIABLES.items()):
            data[name] = (dims3, out[:, :, i * L:(i + 1) * L], {"units": units, "standard_name": std, "short_name": k})
        data[SURFACE[0]] = (dims2, out[:, :, 5 * L], {"units": SURFACE[1], "standard_name": SURFACE[2],
                                                       "short_name": "sp"})
        if members is not None:
            mc = {"number": np.arange(members.shape[1])}
            for i, (k, (name, units, std)) in enumerate(VARIABLES.items()):
                data[name + "_members"] = (("time", "number", "prediction_timedelta", "level", "latitude", "longitude"),
                                           members[:, :, :, i * L:(i + 1) * L], {"units": units, "standard_name": std})
            data[SURFACE[0] + "_members"] = (("time", "number", "prediction_timedelta", "latitude", "longitude"),
                                             members[:, :, :, 5 * L], {"units": SURFACE[1]})
            coords.update(mc)
        ds = xr.Dataset(data, coords=coords)
        ds = ds.assign_coords(valid_time=(("time", "prediction_timedelta"), init[:, None] + lead[None, :]))
        ds.attrs = {"model": "N-core (Riemannian dynamic core on two staggered icosahedral manifolds)",
                    "world": self.world.name, "world_about": self.world.about, "design_section": self.world.section,
                    "spec": self.spec, "members": self.members, "warm_start": int(self.warm_start), "seed": self.seed,
                    "step": "one day; values are daily means (00/06/12/18 UTC) of the valid date",
                    "commit": git_commit(), "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "conventions": "CF-1.8; WeatherBench2 dimension and variable names"}
        ds["latitude"].attrs, ds["longitude"].attrs = {"units": "degrees_north"}, {"units": "degrees_east"}
        ds["level"].attrs = {"units": "hPa", "long_name": "pressure level"}
        return ds

    # ------------------------------------------------------------------ verification
    def truth(self, ds):
        """ERA5 daily means at the valid times of a forecast Dataset (same layout), or None if the data directory
        does not reach them."""
        t0 = torch.tensor([(v - np.datetime64(0, "s")).astype("timedelta64[s]").astype(np.int64)
                           for v in ds["time"].values], dtype=torch.float64)
        tr = self.fc.truth(t0, ds.sizes["prediction_timedelta"])
        return None if tr is None else self.to_xarray(tr, t0)

    def score(self, ds, fields=("z500", "t850", "u250"), truth=None) -> dict:
        """RMSE (cos-latitude weights) and anomaly correlation (day-of-year climatology of the climatology years)
        by lead day, averaged over the initial dates: {field: {"rmse": [...], "acc": [...]}}."""
        truth = truth if truth is not None else self.truth(ds)
        if truth is None:
            raise ValueError("the data directory does not hold the valid dates")
        w = np.cos(np.deg2rad(np.asarray(self.lat)))[:, None]
        w = w / w.mean()
        out = {}
        for f in fields:
            v, p = SHORT[f]
            name = VARIABLES[v][0]
            fc_ = ds[name].sel(level=p).values.astype(np.float64)  # [N, D, H, W]
            tr = truth[name].sel(level=p).values.astype(np.float64)
            vt = ds["valid_time"].values
            clim = np.stack([np.stack([self._clim(v, p, t) for t in row]) for row in vt])
            rm, acc = [], []
            for k in range(fc_.shape[1]):
                e = fc_[:, k] - tr[:, k]
                rm.append(float(np.sqrt((w * e**2).mean(axis=(-2, -1)).mean())))
                fa, ta = fc_[:, k] - clim[:, k], tr[:, k] - clim[:, k]
                fa = fa - (w * fa).mean(axis=(-2, -1), keepdims=True)
                ta = ta - (w * ta).mean(axis=(-2, -1), keepdims=True)
                num = (w * fa * ta).mean(axis=(-2, -1))
                den = np.sqrt((w * fa**2).mean(axis=(-2, -1)) * (w * ta**2).mean(axis=(-2, -1))) + 1e-30
                acc.append(float((num / den).mean()))
            out[f] = {"rmse": rm, "acc": acc}
        return out

    def _clim(self, v: str, p: int, t) -> np.ndarray:
        if not hasattr(self, "_clim_cache"):
            self._clim_cache = {}
        key = (v, p)
        if key not in self._clim_cache:
            self._clim_cache[key] = self.fc.climatology_of(v)[:, self.levels.index(p)]
        doy = min((np.datetime64(t, "D") - np.datetime64(str(np.datetime64(t, "Y")) + "-01-01")).astype(int), 364)
        return self._clim_cache[key][doy]


# ---------------------------------------------------------------------- run configuration (YAML / JSON)
DEFAULT_CONFIG = {
    "world": "v6do",
    "data": "data/era5_5p625_daily",
    "dates": ["2020-03-01"],
    "lead_days": 10,
    "members": None,
    "warm_start": None,
    "seed": 0,
    "threads": 4,
    "output": {"path": "forecast.nc", "keep_members": False},
    "verify": True,
    "viewer": None,
}


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    """A run configuration: YAML or JSON file on top of ``DEFAULT_CONFIG``, then ``key=value`` overrides (dotted
    keys reach into ``output``; values are read as YAML). ``dates`` may also be {"start", "end", "every_days"}."""
    import yaml

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) if not path.endswith(".json") else json.load(f)
        for k, v in (user or {}).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for o in overrides or []:
        key, _, val = o.partition("=")
        val = yaml.safe_load(val)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown configuration keys {sorted(unknown)}; known: {sorted(DEFAULT_CONFIG)}")
    cfg["dates"] = expand_dates(cfg["dates"])
    return cfg


def expand_dates(d) -> list[str]:
    if isinstance(d, (str, dt.date)):
        return [str(d)]
    if isinstance(d, dict):
        a, b = dt.date.fromisoformat(str(d["start"])), dt.date.fromisoformat(str(d["end"]))
        step = int(d.get("every_days", 1))
        out = []
        while a <= b:
            out.append(a.isoformat())
            a += dt.timedelta(days=step)
        return out
    return [str(x) for x in d]
