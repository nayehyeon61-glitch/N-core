"""NeuralGCM as the host of the edit model's reinforcement (design.md §63.11–63.12).

``DinoReward`` puts a written term into the bare Dinosaur core. Here the same term goes into a trained NeuralGCM
(Dinosaur's core + learned physics, a released checkpoint): a realistic atmosphere that runs for months, with a
stochastic ensemble of its own. The learned physics already holds the heating a term describes, so adding the term
on top would count that heating twice (weakness 15). The term therefore enters where the learned physics hands its
tendency to the core, and by default REPLACES the part of the learned temperature tendency it can represent:

    T_tend  =  T_nn  −  a_l · b            (a_l = ⟨T_nn, b⟩_l / ⟨b, b⟩_l : the learned tendency's own share along b)
                     +  c_l · b            (the written term with the coefficient of its offline fit)

b: the term's body from the model's state (the variables of ``DinoReward._features``), l: the σ layer, ⟨·,·⟩: the
area mean over the layer. A term whose coefficient is the one the learned physics uses leaves the model as it was; a
term the learned physics has no use for (a_l ≈ 0) is simply added. ``mode="add"`` skips the removal.

The rewards are ``DinoReward``'s (one run, the set of equations as one ensemble, the long run): only the start
states and ``run`` differ. Members of an ensemble differ by the model's own random key instead of white noise.

How the term gets in: the checkpoint's gin configuration names the learned physics module of the step
(``….physics_parameterization_module = @…``). A wrapper registered here takes its place and calls it; nothing of
NeuralGCM's code is changed. A new term = a new configuration string = a new compiled model.

Needs: ``neuralgcm`` (with gin-config, dm-haiku), ``dinosaur``, ``gcsfs`` and ``zarr`` for the start states (ERA5 on
37 levels with sea-surface temperature and sea ice, read from the public ARCO store), and the daily ERA5 files of
this repository for the truth and the climatology. NOT RUN in the container this was written in: loading the
checkpoint there was not possible. The first thing to run is ``python -m ncore.discovery.ngcm_reward --checkpoint …``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import os
import pickle
import re
import sys

import numpy as np

from ncore.discovery import periods
from ncore.discovery.dino_reward import FIELDS, DinoReward
from ncore.discovery.regimes import gate_fields

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
CHECKPOINT = "https://storage.googleapis.com/neuralgcm/models/v1_precip/stochastic_evap_2_8_deg.pkl"
_TERMS: dict = {}  # term id → dict(node, prof, mode, zero_mean, host): read when a model with that id is traced
_BINDING = re.compile(r"^(\S+)\.physics_parameterization_module\s*=\s*\\?\s*\n?\s*(@\S+)", re.M)


def _modules():
    for var in ("NCORE_DINOSAUR", "NCORE_NEURALGCM"):
        path = os.environ.get(var, "")
        if path and path not in sys.path:
            sys.path.insert(0, path)
    import gin
    import jax
    import neuralgcm
    from dinosaur import (horizontal_interpolation, primitive_equations, scales, spherical_harmonic,
                          vertical_interpolation, xarray_utils)

    return dict(gin=gin, jax=jax, ngcm=neuralgcm, hi=horizontal_interpolation, pe=primitive_equations, scales=scales,
                sh=spherical_harmonic, vi=vertical_interpolation, xu=xarray_utils)


def _helper(m, data: str, st, coords, physics_specs, ref, window: int) -> DinoReward:
    """A ``DinoReward`` without its runs, bound to ``coords``: the term's variables and the climatology on the
    host's own grid and layers, in the host's own nondimensional units."""
    h = DinoReward.__new__(DinoReward)
    jnp, units = m["jax"].numpy, m["scales"].units
    h.m = {**m, "sigma": None, "ti": None, "filtering": None, "cs": None}
    h.data, h.window, h.fields, h.coords = data, int(window), FIELDS, coords
    h.lev, h.dlat, h.dlon = st["levels"].astype(np.float64), st["lat"], st["lon"]
    hz = coords.horizontal
    h.lon = np.degrees(np.asarray(hz.nodal_axes[0]))
    h.lat = np.degrees(np.arcsin(np.asarray(hz.nodal_axes[1])))
    nd = lambda q: float(physics_specs.nondimensionalize(q))  # noqa: E731
    h.k = {"K": nd(1.0 * units.degK), "s_inv": nd(1.0 / units.second), "Pa": nd(1.0 * units.pascal),
           "m": nd(1.0 * units.meter), "ms": nd(1.0 * units.meter / units.second),
           "gz": nd(1.0 * units.meter**2 / units.second**2), "Ks": nd(1.0 * units.degK / units.second)}
    h.sig = np.asarray(coords.vertical.centers)
    h.dsig = np.asarray(coords.vertical.layer_thickness)
    h.ref = np.asarray(ref, dtype=np.float32).reshape(-1) if ref is not None else None
    h.pc = m["vi"].PressureCoordinates(h.lev * 100.0 * h.k["Pa"])
    h.dzs = np.zeros((len(h.lon), len(h.lat)))  # the climatology's surface pressure is used as analysed
    lon2, lat2 = np.meshgrid(np.radians(h.lon), np.radians(h.lat), indexing="ij")
    gates = gate_fields(lon2.ravel(), lat2.ravel(), st["land_sea_mask"], h.dlat, h.dlon)
    h.gates = {k: jnp.asarray(v.numpy().reshape(lon2.shape)[None], dtype=jnp.float32) for k, v in gates.items()}
    return h


def _register(m):
    """The wrapper of the learned physics, known to gin as ``NcoreEquationPhysics`` (registered once)."""
    gin, jax = m["gin"], m["jax"]
    jnp = jax.numpy
    if getattr(_register, "done", False):
        return
    _register.done = True

    @gin.register
    class NcoreEquationPhysics:  # not a Haiku module: the learned physics keeps the parameter names of the checkpoint
        def __init__(self, coords, dt, physics_specs, aux_features, inner_module=gin.REQUIRED, term_id: str = ""):
            self.inner = inner_module(coords, dt, physics_specs, aux_features)
            self.coords, self.specs, self.aux, self.term_id = coords, physics_specs, aux_features, term_id

        def __call__(self, inputs, memory=None, diagnostics=None, randomness=None, forcing=None):
            tend = self.inner(inputs, memory, diagnostics, randomness, forcing)
            t = _TERMS.get(self.term_id)
            if t is None:
                return tend
            host = t["host"]
            h = host.features_for(self.coords, self.specs, self.aux)
            hz = self.coords.horizontal
            tbar, lnps_bar = host.climatology_at(h, getattr(inputs, "sim_time", None))
            state = m["pe"].State(vorticity=inputs.vorticity, divergence=inputs.divergence,
                                  temperature_variation=inputs.temperature_variation,
                                  log_surface_pressure=inputs.log_surface_pressure,
                                  tracers={"specific_humidity": inputs.tracers["specific_humidity"]})
            f = h._features(state, tbar, lnps_bar)
            L = len(h.sig)
            w = jnp.asarray(np.cos(np.radians(h.lat)), jnp.float32)[None, None, :]
            mean = lambda a: (a * w).sum((1, 2), keepdims=True) / (w.sum() * a.shape[1])  # noqa: E731
            b = h._evaluate(t["node"], f, jnp.ones(L, jnp.float32)) * h.k["Ks"]  # the body, as a tendency per unit c
            prof = jnp.asarray(np.interp(np.linspace(0, 1, L), np.linspace(0, 1, len(t["prof"])), t["prof"]),
                               jnp.float32)[:, None, None]
            if t["zero_mean"]:  # N-core's rule (§62.9): the equation moves heat inside a layer, it does not add any
                b = b - mean(b)
            b = hz.to_nodal(hz.to_modal(b))  # the part the model's grid holds: the share is taken of that
            tn = hz.to_nodal(tend.temperature_variation)
            new = tn + prof * b
            if t["mode"] == "replace":
                a = mean(tn * b) / jnp.maximum(mean(b * b), 1e-30)
                new = new - a * b
            return dataclasses.replace(tend, temperature_variation=hz.to_modal(new)) if dataclasses.is_dataclass(tend) \
                else tend.replace(temperature_variation=hz.to_modal(new))

    _register.cls = NcoreEquationPhysics


class NgcmReward(DinoReward):
    def __init__(self, checkpoint: str, data: str, n_dates: int = 4, days: int = 1, mode: str = "replace",
                 zero_mean: bool = True, lam: float = 1.0, fields=FIELDS, clim_window: int = 15, era5: str = ARCO,
                 cache: str = "runs/ngcm_cache", hour: int = 12, log=print):
        if mode not in ("replace", "add"):
            raise ValueError(mode)
        self.m = m = _modules()
        _register(m)
        jax, ngcm = m["jax"], m["ngcm"]
        self.data, self.days, self.lam, self.log, self.fields = data, int(days), float(lam), log, fields
        self.mode, self.zero_mean, self.era5, self.cache_dir, self.hour = mode, bool(zero_mean), era5, cache, int(hour)
        self.window = int(clim_window)
        self.st = st = np.load(os.path.join(data, "static.npz"))
        self.lev, self.dlat, self.dlon = st["levels"].astype(np.float64), st["lat"], st["lon"]
        # the released checkpoint: a pickled dict of the configuration text, static fields and the weights
        with open(checkpoint, "rb") as fh:
            self.ckpt = pickle.load(fh)
        hit = _BINDING.search(self.ckpt["model_config_str"])
        if hit is None:
            raise RuntimeError("the checkpoint's configuration names no physics_parameterization_module")
        self.step_name, self.inner_name = hit.group(1), hit.group(2)
        self.model = ngcm.PressureLevelModel.from_checkpoint(self.ckpt)
        dc = self.model.data_coords
        hz = dc.horizontal
        self.lon = np.degrees(np.asarray(hz.nodal_axes[0]))
        self.lat = np.degrees(np.arcsin(np.asarray(hz.nodal_axes[1])))
        self.dzs = np.zeros((len(self.lon), len(self.lat)))
        self.plev = [float(p) for p in np.asarray(dc.vertical.centers)]  # hPa
        self.w = np.cos(np.radians(self.lat))[None, None, None, :]
        self.sig = np.zeros(13)  # only its length is read (``term``): the profile stays on N-core's layers
        self._cache, self._helpers, self._n_terms = {}, {}, 0

        year = periods.fit_years()[-1]
        self.dates = [dt.date.fromisoformat(d) for d in periods.dates_over([year], n_dates + 2)[1:-1]]
        self.starts = [self._start(d) for d in self.dates]  # (inputs, forcings, all_forcings) per start day
        t0 = np.array([np.datetime64(f"{d}T{self.hour:02d}") for d in self.dates])
        self.sim_t0 = np.asarray(self.model.datetime64_to_sim_time(t0), dtype=np.float64)
        N = len(self.dates)
        self.x0 = {"i": jax.numpy.arange(N), "key": jax.numpy.zeros(N, dtype=jax.numpy.int32)}
        self.truth = self._truth(self.days)[:, -1]
        self.clim = np.stack([self._targets(self._clim(d + dt.timedelta(days=self.days))) for d in self.dates])
        self.base = self._score(self.run(None)[:, -1])
        if self.base is None:
            raise RuntimeError("NeuralGCM without a term did not finish its run")
        log(f"neuralgcm reward: {os.path.basename(checkpoint)}, mode {mode}, {N} start days × {self.days} d, grid "
            f"{len(self.lon)}×{len(self.lat)}, step {self.step_name} ← {self.inner_name}, base error "
            f"{np.round(self.base[0], 4).tolist()}, activity {np.round(self.base[1], 3).tolist()}")

    # ---- start states: ERA5 on the model's 37 levels with its forcings, regridded as in NeuralGCM's own example
    def _start(self, day: dt.date):
        import xarray

        m, model = self.m, self.model
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, f"start_{day}T{self.hour:02d}_{len(self.lon)}x{len(self.lat)}.nc")
        if not os.path.exists(path):
            full = xarray.open_zarr(self.era5, chunks=None, storage_options=dict(token="anon"))
            when = np.datetime64(f"{day}T{self.hour:02d}")
            ds = (full[model.input_variables + model.forcing_variables]
                  .pipe(m["xu"].selective_temporal_shift, variables=model.forcing_variables, time_shift="24 hours")
                  .sel(time=[when]).compute())
            grid = m["sh"].Grid(latitude_nodes=full.sizes["latitude"], longitude_nodes=full.sizes["longitude"],
                                latitude_spacing=m["xu"].infer_latitude_spacing(full.latitude),
                                longitude_offset=m["xu"].infer_longitude_offset(full.longitude))
            regridder = m["hi"].ConservativeRegridder(grid, model.data_coords.horizontal, skipna=True)
            ds = m["xu"].fill_nan_with_nearest(m["xu"].regrid(ds, regridder))
            ds.to_netcdf(path + ".tmp")
            os.replace(path + ".tmp", path)
            self.log(f"neuralgcm reward: start state {day} read from the ARCO store → {path}")
        ds = xarray.open_dataset(path).load()
        return (model.inputs_from_xarray(ds.isel(time=0)), model.forcings_from_xarray(ds.isel(time=0)),
                model.forcings_from_xarray(ds.head(time=1)))

    # ---- what the wrapper asks for while a model is traced
    def features_for(self, coords, physics_specs, aux_features) -> DinoReward:
        key = tuple(coords.horizontal.nodal_shape) + (len(coords.vertical.centers),)
        if key not in self._helpers:
            ref = aux_features.get(self.m["xu"].REF_TEMP_KEY) if hasattr(aux_features, "get") else None
            if ref is None:
                raise RuntimeError("the model's aux_features hold no reference temperature")
            h = _helper(self.m, self.data, self.st, coords, physics_specs, ref, self.window)
            jnp = self.m["jax"].numpy
            tb, lb = [], []
            for d in self.dates:  # the climatology of each start day on the host's layers (K, ln Pa)
                c = h._clim(d)
                tb.append(np.asarray(h._to_sigma(c, ("t",))["t"], dtype=np.float32))
                lb.append(np.log(c["sp"])[None].astype(np.float32))
            h.tbar, h.lnps_bar = jnp.asarray(np.stack(tb)), jnp.asarray(np.stack(lb))
            self._helpers[key] = h
        return self._helpers[key]

    def climatology_at(self, h: DinoReward, sim_time):
        """The start day a run belongs to, from the model's clock (runs are far shorter than the days between two
        start days); without a clock in the state: the mean over the start days."""
        jnp = self.m["jax"].numpy
        if sim_time is None:
            if not getattr(self, "_warned", False):
                self._warned = True
                self.log("neuralgcm reward: the state carries no sim_time; the terms see the mean climatology")
            return h.tbar.mean(0), h.lnps_bar.mean(0)
        order = np.argsort(self.sim_t0)
        t0 = jnp.asarray(self.sim_t0[order], jnp.float32)
        j = jnp.clip((jnp.asarray(sim_time, jnp.float32) >= t0 - 1e-3).sum() - 1, 0, len(order) - 1)
        i = jnp.asarray(order)[j]
        return h.tbar[i], h.lnps_bar[i]

    # ---- runs
    def _model(self, term):
        if term is None:
            return self.model, None
        self._n_terms += 1
        tid = f"t{self._n_terms}"
        node, prof = term
        _TERMS[tid] = dict(node=node, prof=np.asarray(prof, dtype=np.float64), mode=self.mode,
                           zero_mean=self.zero_mean, host=self)
        cfg = "\n".join([self.ckpt["model_config_str"],
                         f"{self.step_name}.physics_parameterization_module = @NcoreEquationPhysics",
                         f"NcoreEquationPhysics.inner_module = {self.inner_name}",
                         f"NcoreEquationPhysics.term_id = '{tid}'", ""])
        return self.m["ngcm"].PressureLevelModel.from_checkpoint({**self.ckpt, "model_config_str": cfg}), tid

    def _pick(self, out: dict) -> np.ndarray:
        """[D, F, lon, lat] of the scored fields from a trajectory of decoded outputs [D, level, lon, lat]."""
        name = {"t": "temperature", "z": "geopotential", "u": "u_component_of_wind", "v": "v_component_of_wind",
                "q": "specific_humidity"}
        return np.stack([np.asarray(out[name[v]])[:, self.plev.index(float(p))] for v, p in self.fields], 1)

    def run(self, term, x0=None, days: int | None = None, rows=None) -> np.ndarray:
        """As ``DinoReward.run``: ``x0`` = {"i": start day, "key": random key} per run; key 0 is the twin that the
        runs with and without a term share. ``rows`` is not needed (the start day is in ``x0``)."""
        jax = self.m["jax"]
        days = self.days if days is None else int(days)
        x0 = self.x0 if x0 is None else x0
        model, tid = self._model(term)
        out = []
        try:
            for i, key in zip(np.asarray(x0["i"]).ravel().tolist(), np.asarray(x0["key"]).ravel().tolist()):
                inputs, forcings, all_forcings = self.starts[i]
                state = model.encode(inputs, forcings, jax.random.key(int(key)))
                try:
                    _, traj = model.unroll(state, all_forcings, steps=days, timedelta=np.timedelta64(24, "h"))
                    out.append(self._pick(traj))
                except FloatingPointError:
                    out.append(np.full((days, len(self.fields), len(self.lon), len(self.lat)), np.nan, np.float32))
        finally:
            if tid is not None:  # the compiled model of a term is not needed again
                _TERMS.pop(tid, None)
                jax.clear_caches()
        return np.stack(out).astype(np.float32)

    def _perturbed(self, n_members: int, amp: float, seed: int):
        """Member m of the ensemble = the model's own random key seed·1000 + m + 1 (``amp`` is not used: the spread
        is the stochastic physics', not white noise)."""
        jnp = self.m["jax"].numpy
        N = len(self.dates)
        return {"i": jnp.tile(jnp.arange(N)[None], (n_members, 1)),
                "key": jnp.asarray(np.repeat(seed * 1000 + 1 + np.arange(n_members), N).reshape(n_members, N),
                                   dtype=jnp.int32)}


def main():
    ap = argparse.ArgumentParser(description="first check of the NeuralGCM host: the model alone, then a few terms")
    ap.add_argument("--checkpoint", required=True, help=f"a released checkpoint, e.g. {CHECKPOINT}")
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_1p5_daily"))
    ap.add_argument("--n-dates", type=int, default=2)
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--mode", default="replace", choices=("replace", "add"))
    ap.add_argument("--ensemble-days", type=int, default=0, help="also run the three terms as one ensemble")
    ap.add_argument("--long-days", type=int, default=0, help="also the long run of the first term")
    ap.add_argument("--cache", default="runs/ngcm_cache")
    a = ap.parse_args()
    import time

    t = time.time()
    R = NgcmReward(a.checkpoint, a.data, n_dates=a.n_dates, days=a.days, mode=a.mode, cache=a.cache)
    print(f"built and ran the model alone in {time.time() - t:.0f} s", flush=True)
    cands = [("Mul(c, Mul(q, omega_p))", [-300.0]), ("Mul(c, Mul(T, omega_p))", [0.05]), ("Mul(c, Ta)", [-2e-6]),
             ("Mul(c, Exp(T))", [1.0])]
    for expr, c in cands:
        t = time.time()
        print(f"{expr} {c} → {R(expr, c)}  ({time.time() - t:.0f} s)", flush=True)
    if a.ensemble_days:
        r = R.ensemble(cands[:3], days=a.ensemble_days)
        print({k: v for k, v in r.items() if k != "members"}, flush=True)
        for mem in r["members"]:
            print("  ", mem, flush=True)
    if a.long_days:
        print(R.stability(*cands[0], days=a.long_days), flush=True)


if __name__ == "__main__":
    main()
