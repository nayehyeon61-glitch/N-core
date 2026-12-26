"""Itô energy exchange experiment (design.md §21): what the ∇⁴ terms remove → sub-grid reservoir → dW → generation.

Every variant is the structure-preserving E2 core (``core+sp``) with other ``energy_exchange`` kwargs
(``ncore.stochastic.exchange.ItoEnergyExchange``); ``none`` is the core without the exchange. A variant with noise
(coherent < 1) runs ``--members`` members per initial state, all from the same state with their own Wiener paths.
A variant whose JSON has the key ``pi_field`` (and optionally ``energy_exchange``) is read as model kwargs: the Π
field of design.md §22, e.g. pi='{"pi_field": {"tables": "docs/results/pifield/pi_field.pt"}}'.
Such a variant may also carry ``"equation": {"eq": "RUN/eq.pt", "q_cap": true}``: the LLM equation of design.md §62
(its coefficients and its own integral transfer, a run of scripts/discovery/eq_ipinn.py) inside that world's core, so
that the equation is scored in the ensemble world with the Itô exchange and the Π noise on (§62.14). Its partners
of §62.18: ``"noise": {"backscatter": a_b, …}`` returns the temperature variance the equation removes as a noise of
the same place, ``"feed": 1.0`` books the available potential energy it removes into the Itô reservoir (budget fed_eq).

    python scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/ito --n-ics 48 --members 4 \
        --variants base=none bs='{"coherent": 1.0}' ito='{}' mix='{"coherent": 0.5}'

Per variant and lead day (2018, cos-latitude weights):
  rmse_member / rmse_mean   RMSE of the members (mean of their MSE) and of the ensemble mean
  spread, crps              ensemble standard deviation (unbiased) and the fair CRPS (= MAE for one member)
  ke[level][band], tvar     kinetic energy and ½T'² of the members per total-wavenumber band, relative to ERA5
  budget                    the reservoir's ledger in W/m² (fed_visc, fed_ape, fed_drag, expected = Itô term,
                            quadratic = its realisation, realised = with the martingale part, heat) and the pool (J/m²)
  energy                    total energy of the resolved flow and of flow + reservoir relative to day 0 (W/m² mean rate)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ncore.forecast import CORE_E2, VARS, Forecaster, from_arr, to_arr  # noqa: E402
from ncore.manifold.spectra import ModalSpectrum  # noqa: E402
from ncore.stochastic.pifield import PiField  # noqa: E402
from ncore.device import save_host  # noqa: E402
from ncore.resume import Changed, Going, in_pieces  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40)}
HEAD = (("z", 500), ("t", 850), ("u", 250), ("q", 700))
SPEC_LEVELS = (250, 500, 850)


# variant keys that are RiemannianGCM kwargs; a variant with none of them is the kwargs of the Itô exchange alone
MODEL_KEYS = ("pi_field", "energy_exchange", "commutator", "column_physics", "condensation", "heat_field",
              "partition", "partition_nu", "continuous_mesh", "output_remap", "transport_correction", "input_remap",
              "poisson_correction", "sigma_boundaries", "spectral_cover", "cover_poisson", "cover_dissipation", "cover_eta",
              "dual_variables", "reference_state")


def powers_of(m):
    """[B, 3, 2P, N + 1] of the day that the core ``m`` has just handed out (``--save-powers``)."""
    P, deg = m.arrival.shape[1], m.pi.deg.long()
    known = torch.zeros_like(m.created) if m.known is None else m.known
    given = known + m.created if m.returned is None else known + m.created + m.returned
    x = torch.stack([known, m.created, torch.cat([m.arrival + given[:, :P], m.needed], 1)], 1) @ m.pi.fwd
    n = torch.bincount(deg)
    return (x.new_zeros(*x.shape[:-1], len(n)).index_add_(-1, deg, x.square()) / n).float().cpu().numpy()


def states_of(m):
    """[B, 2, P, modes] of the day that the core ``m`` has just handed out (``--save-states``)."""
    P = m.arrival.shape[1]
    before = m.arrival + m.created[:, :P] + (0.0 if m.known is None else m.known[:, :P])
    after = before if m.returned is None else before + m.returned[:, :P]
    return (torch.stack([before, after], 1) @ m.pi.fwd).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--ic-batch", type=int, default=12)
    ap.add_argument("--ic-stride", type=int, default=1, help="keep every k-th of the --n-ics dates (a subset of the same dates)")
    ap.add_argument("--ic-offset", type=int, default=0,
                    help="the first of the --n-ics dates to keep: with --ic-stride k, the offsets 0 … k−1 split a run "
                         "into pieces that scripts/topo/merge_pieces.py puts together again")
    ap.add_argument("--pieces", type=int, nargs="+", metavar="OFFSET",
                    help="these --ic-offset side by side, in processes of one thread that share the memory of the world: OUT.q{OFFSET} and its .log for "
                         "each; a finished piece is not made again")
    ap.add_argument("--dates-of", type=int, default=None, metavar="DAYS",
                    help="take the start dates of a run of this many days (the dates depend on the length: a shorter "
                         "run is paired with a longer one's dates only with this)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", required=True, metavar="NAME=JSON|none")
    ap.add_argument("--core-kw", default=None, help="JSON of extra RiemannianGCM kwargs for every variant")
    ap.add_argument("--verbose", action="store_true", help="log every forecast day")
    ap.add_argument("--hybrid", default=None, help="a hybrid checkpoint: the variants run on it instead of the pure core")
    ap.add_argument("--save-fields", nargs="*", default=[], metavar="CHANNEL",
                    help="keep these channels (z500 t850 …) of every member, NAME.fields.npy [N, M, D, K, H, W], and "
                         "of ERA5, truth.fields.npy [N, D, K, H, W] (the persistence diagrams of design.md §65); of an "
                         "operator that carries a board of persistent pairs that too, NAME.board.npy (§65.32)")
    ap.add_argument("--save-ends", action="store_true",
                    help="keep the channels of --save-fields at the end of every day too, NAME.ends.npy: a core that hands out the "
                         "mean of the day (day_means) has them, and only they can be set beside forecasts for one hour")
    ap.add_argument("--save-rows", action="store_true",
                    help="of a core with an annihilation at the day's end (design.md §65.32): keep that hour of every member on the "
                         "modes, NAME.rows.npy [N, M, D, 3, rows, modes]: what the core says, with what the balance held back from the "
                         "start, that part alone, and what annihilation, panel 1 and creation add")
    ap.add_argument("--save-maps", action="store_true",
                    help="of a core whose refined board goes on in steps of six hours: NAME.maps.npy [N, M, D, 4, 7, H, W], what the states are like, and "
                         "NAME.places.npy [N, M, D, 4, 2 K, H, W], where in their cells the pairs lie (DayOperator.settle), for scripts/topo/downscale.py forecast")
    ap.add_argument("--save-powers", action="store_true",
                    help="of a core that creates at the day's end: NAME.powers.npy [N, M, D, 3, 2 · rows, degrees], the mean square of a mode of every "
                         "degree of what panel 1 knew of the day and of what was created, in the rows of its end and of its mean, and third of the "
                         "day's end itself, its departure from the season, and of all that it needed (scripts/topo/day_level.py)")
    ap.add_argument("--save-states", action="store_true",
                    help="of a core that creates at the day's end: NAME.states.npy [N, M, D, 2, rows, modes], the day's ends as departures from the "
                         "season, before the radial law of the attractor takes something from them and after (scripts/topo/day_radial.py)")
    ap.add_argument("--keep-every", type=int, default=0, metavar="DAYS",
                    help="write a running forecast down after every so many days (NAME.going.pt): started again after an interruption it goes on "
                         "from there, bit for bit")
    ap.add_argument("--no-save-mean", action="store_true",
                    help="do not keep the ensemble mean [N, D, C, H, W] of every variant in OUT/NAME.mean.npy "
                         "(kept by default: a Kalman graph world, design.md §19)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    torch.set_flush_denormal(True)  # a member near its limits can fill the arrays with subnormals and crawl

    def log(msg):
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S KST")
        print(f"[{stamp}] {msg}", flush=True)

    variants, specs = {}, {}
    for v in a.variants:
        name, _, js = v.partition("=")
        kw = json.loads(json.dumps(CORE_E2))
        kw.update(structure_preserving=True, conservation=[])
        if a.core_kw:
            kw.update(json.loads(a.core_kw))
        ex = None if js in ("none", "") else json.loads(js)
        if ex is not None and any(k in ex for k in MODEL_KEYS):  # model kwargs (Π field, commutator, physics)
            pk = ex.get("pi_field")
            if pk is not None and (float(pk.get("noise", 1.0)) > 0 or ex.get("operator") is not None):
                pk.setdefault("members", a.members)  # the members of an initial state get centred random forces
            kw.update({k: v for k, v in ex.items() if k not in ("warm_start", "equation")})
        elif ex is not None:
            kw["energy_exchange"] = ex
        variants[name] = ex
        specs[name] = "core:" + json.dumps(kw)
        if a.hybrid:  # the trained hybrid as it is, plus the variant's kwargs
            add = {} if ex is None else ({k: v for k, v in ex.items() if k != "warm_start"}
                                         if any(k in ex for k in MODEL_KEYS) else {"energy_exchange": ex})
            specs[name] = a.hybrid + ("|" + json.dumps(add) if add else "")
    fc = Forecaster(a.data, specs)
    if a.pieces:
        a.ic_offset, a.out = in_pieces(a.out, a.pieces)
    L, lev = fc.L, list(fc.levels)
    lat = fc.lat
    w = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float64)[:, None]
    w = (w / w.mean()).numpy()
    n_days = 365 - max(a.days, a.dates_of or 0)
    ics = np.linspace(0, n_days - 1, a.n_ics).astype(int)
    dates = [(dt.date(a.year, 1, 1) + dt.timedelta(days=int(i))).isoformat() for i in ics]
    dates = dates[a.ic_offset::a.ic_stride]
    ref = next(iter(fc.models.values()))
    spec = ModalSpectrum(ref.ops)
    deg = spec.degree
    bsel = {b: (deg >= lo) & (deg <= hi) for b, (lo, hi) in BANDS.items()}
    li = [lev.index(p) for p in SPEC_LEVELS]
    ch = {f"{v}{p}": VARS.index(v) * L + lev.index(p) for v, p in HEAD}
    ch["sp"] = 5 * L

    def band_energy(arr):
        """[n, C, H, W] → KE and ½T'² per band at the spectra levels, [n, level, band] each (area means)."""
        x = from_arr(torch.as_tensor(arr).to(ref.device()), L)  # where the world is (NCORE_DEVICE)
        u_xyz = ref.remap.vector_to_mesh(x["u"][:, li], x["v"][:, li])
        r = ref.ops.unit_xyz
        zeta, div = ref.ops.vort_div(u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r)
        k = spec.kinetic(zeta, div).cpu().numpy()  # [n, level, n_max+1]
        t = spec.variance(ref.remap.scalar_to_mesh(x["t"][:, li])).cpu().numpy()
        cnt = np.zeros(spec.n_max + 1)
        # ModalSpectrum bins by degree: sum the bins of each band
        nn = np.arange(spec.n_max + 1)
        sel = {b: (nn >= lo) & (nn <= hi) for b, (lo, hi) in BANDS.items()}
        del cnt
        return (np.stack([k[..., s].sum(-1) for s in sel.values()], -1),
                np.stack([t[..., s].sum(-1) for s in sel.values()], -1))

    D, nb = a.days, len(BANDS)
    res_path = os.path.join(a.out, "result.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res["meta"] = {"year": a.year, "dates": dates, "days": D, "members": a.members, "bands": BANDS,
                   "spectra_levels": list(SPEC_LEVELS), "variants": variants, "core_kw": a.core_kw}
    truth_cache = {}

    def truth_of(i0, t0):
        if i0 not in truth_cache:
            truth_cache[i0] = fc.truth(t0, D)
        return truth_cache[i0]

    for name, ex in variants.items():
        if name in res and res[name].get("done"):
            log(f"{name}: cached")
            continue
        model = fc.models[name]
        xk = None if model.exchange is None else (ex.get("energy_exchange", ex) if "pi_field" in ex else ex)
        noisy = (xk is not None and float(xk.get("coherent", 0.0)) < 1.0) or (model.pi is not None and model.pi.noise > 0) or model.operator is not None
        M = a.members if noisy else 1
        fc_one = Forecaster.__new__(Forecaster)
        fc_one.__dict__.update(fc.__dict__)
        fc_one.models, fc_one.specs = {name: model}, {name: specs[name]}
        att = None
        if ex and ex.get("equation"):  # the LLM equation inside this world's core (design.md §62.14)
            from ncore.discovery.eq_integral import Attached, EquationIntegral
            from ncore.discovery.pi_target import PiTarget
            from ncore.model.riemann_gcm import day_of_year
            q = ex["equation"] if isinstance(ex["equation"], dict) else {"eq": ex["equation"]}
            P = PiTarget.around(fc_one, model)
            eq = EquationIntegral.load(P, torch.load(q["eq"], weights_only=False))
            if "q_cap" in q:  # runs saved before §62.12 have no cap of their own
                eq.q_cap = bool(q["q_cap"])
            if q.get("noise"):  # the equation's own noise structure (§62.15): {"alpha_om": …, "alpha_rest": …, …}
                eq.set_noise(members=M, seed=a.seed, **q["noise"])
            if q.get("neutral"):  # without the equation's pure damping of the anomalies (§62.18)
                eq.neutral = q["neutral"]
            att = Attached(P, eq)
            if q.get("feed"):  # the available energy the equation removes goes to the Itô reservoir (§62.18)
                att.feed_reservoir(float(q["feed"]))
            log(f"{name}: equation {q['eq']} ({len(eq.bodies)} terms, q_cap {eq.q_cap}, noise {q.get('noise')}, "
                f"reservoir feed {q.get('feed', 0)})")
        se_mem = {c: np.zeros((len(dates), D)) for c in ch}  # per IC: mean over members of the weighted MSE
        se_mean = {c: np.zeros((len(dates), D)) for c in ch}
        var = {c: np.zeros((len(dates), D)) for c in ch}
        crps = {c: np.zeros((len(dates), D)) for c in ch}
        # the pair term of the CRPS, kept apart: the members' random forces are centred over an initial state
        # (``PiField._z``), which widens the distance of two members by sqrt(M/(M − 1)) while they respond linearly, so
        # the "fair" CRPS (pair term / (2 M (M − 1)), right for independent members) is too low by
        # (1 − sqrt((M − 1)/M)) × pair there. ``crps_centred`` takes that factor off (design.md §28.8)
        cpair = {c: np.zeros((len(dates), D)) for c in ch}
        ke = np.zeros((len(dates), D, len(li), nb))
        tv = np.zeros((len(dates), D, len(li), nb))
        ke_t = np.zeros((len(dates), D, len(li), nb))
        tv_t = np.zeros((len(dates), D, len(li), nb))
        books, pi_books, failed = [], [], 0
        t_start = time.time()
        # the environment may restart during a long variant: every batch is saved and a rerun goes on after it
        part_path = os.path.join(a.out, f"{name}.partial.pt")
        tag = {"dates": dates, "members": M, "days": D, "ic_batch": a.ic_batch, "seed": a.seed, "spec": specs[name]}
        start = 0
        mean_path = os.path.join(a.out, f"{name}.mean.npy")
        resumable = True
        if a.no_save_mean:
            mean_arr = None
        elif os.path.exists(part_path) and os.path.exists(mean_path):
            mean_arr = np.load(mean_path, mmap_mode="r+")
        else:  # a new mean file: the earlier batches of a partial run are not in it, so start again
            mean_arr = np.lib.format.open_memmap(mean_path, mode="w+", dtype=np.float32,
                                                 shape=(len(dates), D, 5 * L + 1, len(lat), len(fc.lon)))
            resumable = False
        if os.path.exists(part_path) and resumable:
            part = torch.load(part_path, weights_only=False)
            if part["tag"] == tag:
                se_mem, se_mean, var, crps = part["se_mem"], part["se_mean"], part["var"], part["crps"]
                cpair = part.get("crps_pair")  # None: a partial run saved before the pair term was kept
                ke, tv, ke_t, tv_t = part["ke"], part["tv"], part["ke_t"], part["tv_t"]
                books, pi_books, failed, start = part["books"], part["pi_books"], part["failed"], part["next"]
                t_start -= part["seconds"]
                log(f"{name}: resuming at IC {start}")
        changed = Changed(model) if a.keep_every and att is None else None
        for i0 in range(start, len(dates), a.ic_batch):
            dd = dates[i0:i0 + a.ic_batch]
            x0, t0 = fc.initial_state(dd)
            n = len(dd)
            if "earlier" in x0 and not x0["earlier"][:, -1].all():
                log(f"{name}: ICs {i0}+: {int((x0['earlier'][:, -1, 0, 0] == 0).sum())} starts have no analysis six hours before them: panel 1 does without")
            xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}  # members of an IC are adjacent
            tm = t0.repeat_interleave(M, 0)
            if model.exchange is not None:
                model.exchange.generator = torch.Generator().manual_seed(a.seed * 100003 + i0)
            if model.pi is not None:
                model.pi.generator = torch.Generator().manual_seed(a.seed * 100003 + i0 + 7)
            allch = {f"{v}{p}": VARS.index(v) * L + lev.index(p) for v in VARS for p in lev}
            ci = [ch[c] if c in ch else allch[c] for c in a.save_fields]
            ends = [] if a.save_ends and ci and model.day_means else None
            rows = [] if a.save_rows and model.pi is not None and model.pi.annihilation is not None else None
            creates = getattr(model, "operator", None) is not None and model.operator.at_end
            powers, states = [] if a.save_powers and creates else None, [] if a.save_states and creates else None
            going = None if changed is None else Going(os.path.join(a.out, f"{name}.going.pt"), a.keep_every, changed, (tag, i0), {
                k: v for k, v in (("ends", ends), ("rows", rows), ("powers", powers), ("states", states)) if v is not None})
            if going is not None and going.had is not None:
                log(f"{name}: ICs {i0}+ goes on after day {going.had['run']['k']}")
            elif model.pi is not None and (ex.get("warm_start") or model.pi.momentum or model.restarts):
                # the Π field's past (``Forecaster.pi_warm_start``): the random force starts from what the
                # deterministic part of the law left unexplained of yesterday's one-day forecast ("warm_start"), the
                # conjugate momentum of a phase-space law (design.md §28) from the analyses of the days before, an
                # annihilation at the day's end (§65.32) from what the day before needed. A date whose days before are
                # not in the data directory starts cold.
                if att is not None:  # yesterday's deterministic forecast runs on the dates that have a day before
                    past = [dt.datetime.fromtimestamp(t - 86400.0, dt.timezone.utc).strftime("%Y") for t in t0.tolist()]
                    sel = [k for k, y in enumerate(past) if os.path.exists(os.path.join(a.data, y, "t.npy"))]
                    att.doy = day_of_year(t0[sel] - 86400.0)
                    att.eq._xi = None  # that forecast is the deterministic equation
                fc_one.pi_warm_start(x0, t0, members=M, random_force=bool(ex.get("warm_start")))
            t_b = time.time()

            def day_log(m, i0=i0, tm=tm, t_b=t_b, ends=ends, rows=rows, powers=powers, states=states, ci=ci):
                if ends is not None:
                    ends.append(to_arr(model._last[2])[:, ci].cpu().numpy())
                if rows is not None:
                    rows.append((torch.stack([model.handed[-1], model.held, model.needed], 1) @ model.pi.fwd).cpu().numpy())
                if powers is not None:
                    powers.append(powers_of(model))
                if states is not None:
                    states.append(states_of(model))
                if att is not None:  # the day of year of the equation's features moves with the lead
                    att.doy = day_of_year(tm + 86400.0 * int(m.split()[1].split("/")[0]))
                    att.eq.advance_noise(len(tm))  # and its noise patterns go one day on
                if a.verbose:
                    log(f"{name}: ICs {i0}+ {m} ({time.time() - t_b:.0f} s)")

            if att is not None:
                att.doy = day_of_year(tm)
                if att.eq.noise is not None:
                    att.eq.noise_gen = torch.Generator().manual_seed(a.seed * 100003 + i0 + 13)
                    att.eq.advance_noise(len(tm), restart=True)
            carried = model.operator if a.save_fields and model.operator is not None and (model.operator.flow or model.operator.refined) is not None else None
            if carried is not None:
                carried.record, carried.record_hours = [], []
                carried.record_maps, carried.record_places = ([], []) if a.save_maps else (None, None)
            out = fc_one.run(xm, tm, D, log=day_log, keep=going)[name]  # [n·M, D, C, H, W]
            failed += fc_one.failed[name]
            if model.pi is not None and model.pi.book:
                pi_books.append({k: v.cpu().numpy() for k, v in model.pi.book.items() if k != "seconds"})
            if model.pi is not None and getattr(model.pi, "drive", None) is not None and model.pi.drive_log:
                dl = np.array(model.pi.drive_log)  # per sub-step: A/Ā, R/R̄, the mean variance factor (§54)
                log(f"{name}: noise drive A/Abar {dl[:, 0].mean():.3f} R/Rbar {dl[:, 1].mean():.3f} "
                    f"factor {dl[:, 2].mean():.3f} (last day {dl[-len(dl) // max(D, 1):, 2].mean():.3f})")
            tr = truth_of(i0, t0)
            if a.save_fields:
                fp, tp = os.path.join(a.out, f"{name}.fields.npy"), os.path.join(a.out, "truth.fields.npy")
                shp = (len(dates), M, D, len(ci), len(lat), len(fc.lon))
                fa = np.lib.format.open_memmap(fp, mode="r+" if os.path.exists(fp) and i0 > 0 else "w+",
                                               dtype=np.float32, shape=shp)
                fa[i0:i0 + n] = out[:, :, ci].reshape(n, M, D, len(ci), *out.shape[3:])
                ta = np.lib.format.open_memmap(tp, mode="r+" if os.path.exists(tp) else "w+", dtype=np.float32,
                                               shape=(shp[0], *shp[2:]))
                ta[i0:i0 + n] = tr[:, :, ci]
                del fa, ta
            boards = {} if carried is None else dict(board=carried.record, hours=carried.record_hours, maps=carried.record_maps, places=carried.record_places)
            for what, x in (("ends", ends), ("rows", rows), ("powers", powers), ("states", states), *((k, v or None) for k, v in boards.items())):
                if x is not None:  # one array [n·M, …] a day → [N, M, D, …]
                    x = np.stack(x, 1)
                    p = os.path.join(a.out, f"{name}.{what}.npy")
                    f = np.lib.format.open_memmap(p, mode="r+" if os.path.exists(p) and i0 > 0 else "w+", dtype=x.dtype, shape=(len(dates), M, *x.shape[1:]))
                    f[i0:i0 + n] = x.reshape(n, M, *x.shape[1:])
                    del f
            if model.exchange is not None:
                bk = {k: v.reshape(n, M).mean(1) for k, v in model.exchange.budget(model.core, model.encode(
                    {**from_arr(torch.as_tensor(out[:, -1]), L), "t2m": xm["t2m"]})).items()}
                books.append(bk)
            if mean_arr is not None:
                mean_arr[i0:i0 + n] = out.reshape(n, M, *out.shape[1:]).mean(1)
                mean_arr.flush()
            for k in range(D):
                o = out[:, k].reshape(n, M, *out.shape[2:])
                kk, tt = band_energy(out[:, k])
                ke[i0:i0 + n, k] = kk.reshape(n, M, len(li), nb).mean(1)
                tv[i0:i0 + n, k] = tt.reshape(n, M, len(li), nb).mean(1)
                kt, ttt = band_energy(tr[:, k])
                ke_t[i0:i0 + n, k], tv_t[i0:i0 + n, k] = kt, ttt
                for c, ci in ch.items():
                    y = tr[:, k, ci].astype(np.float64)  # [n, H, W]
                    f = o[:, :, ci].astype(np.float64)  # [n, M, H, W]
                    se_mem[c][i0:i0 + n, k] = (((f - y[:, None]) ** 2).mean(1) * w).mean((-2, -1))
                    se_mean[c][i0:i0 + n, k] = ((f.mean(1) - y) ** 2 * w).mean((-2, -1))
                    if M > 1:
                        var[c][i0:i0 + n, k] = (f.var(1, ddof=1) * w).mean((-2, -1))
                        pair = np.abs(f[:, :, None] - f[:, None, :]).sum((1, 2)) / (2 * M * (M - 1))
                    else:
                        pair = 0.0
                    crps[c][i0:i0 + n, k] = ((np.abs(f - y[:, None]).mean(1) - pair) * w).mean((-2, -1))
                    if cpair is not None and M > 1:
                        cpair[c][i0:i0 + n, k] = (pair * w).mean((-2, -1))
            log(f"{name}: ICs {i0 + n}/{len(dates)} ({time.time() - t_start:.0f} s) z500 d{D} member "
                f"{np.sqrt(se_mem['z500'][:i0 + n, -1].mean()):.0f} mean {np.sqrt(se_mean['z500'][:i0 + n, -1].mean()):.0f}")
            save_host({"tag": tag, "se_mem": se_mem, "se_mean": se_mean, "var": var, "crps": crps,
                        "crps_pair": cpair, "ke": ke, "tv": tv,
                        "ke_t": ke_t, "tv_t": tv_t, "books": books, "pi_books": pi_books, "failed": failed,
                        "next": i0 + n, "seconds": time.time() - t_start}, part_path + ".tmp")
            os.replace(part_path + ".tmp", part_path)
            if going is not None:
                going.over()
        r = {"members": M, "failed": failed, "seconds": round(time.time() - t_start),
             "rmse_member": {c: np.sqrt(se_mem[c].mean(0)).round(5).tolist() for c in ch},
             "rmse_mean": {c: np.sqrt(se_mean[c].mean(0)).round(5).tolist() for c in ch},
             "spread": {c: np.sqrt(var[c].mean(0)).round(5).tolist() for c in ch},
             "crps": {c: crps[c].mean(0).round(6).tolist() for c in ch},
             "ke_ratio": {str(p): {b: (ke[:, :, j, bi].mean(0) / ke_t[:, :, j, bi].mean(0)).round(4).tolist()
                                   for bi, b in enumerate(BANDS)} for j, p in enumerate(SPEC_LEVELS)},
             "tvar_ratio": {str(p): {b: (tv[:, :, j, bi].mean(0) / tv_t[:, :, j, bi].mean(0)).round(4).tolist()
                                     for bi, b in enumerate(BANDS)} for j, p in enumerate(SPEC_LEVELS)},
             "z500_mse_member_ic": se_mem["z500"].round(3).tolist(),
             "z500_mse_mean_ic": se_mean["z500"].round(3).tolist(),
             "z500_crps_ic": crps["z500"].round(4).tolist(), "done": True}
        # every verified variable by date [dates, days], for paired comparisons of worlds (six significant digits:
        # the humidity's squared errors are 1e-6). The z500 keys above stay as they were for the older result files.
        sig = lambda x: [[float(f"{v:.6g}") for v in row] for row in np.asarray(x)]  # noqa: E731
        r["mse_member_ic"] = {c: sig(se_mem[c]) for c in ch}
        r["mse_mean_ic"] = {c: sig(se_mean[c]) for c in ch}
        r["crps_ic"] = {c: sig(crps[c]) for c in ch}
        if cpair is not None and M > 1:
            r["crps_pair"] = {c: cpair[c].mean(0).round(6).tolist() for c in ch}
            r["crps_centred"] = {c: (crps[c] + (1 - ((M - 1) / M) ** 0.5) * cpair[c]).mean(0).round(6).tolist()
                                 for c in ch}
            r["z500_crps_centred_ic"] = (crps["z500"] + (1 - ((M - 1) / M) ** 0.5) * cpair["z500"]).round(4).tolist()
        if books:
            sec = D * 86400.0
            counts = ("limited_steps", "transport_skipped_steps")  # only booked by the batches where they occur
            tot = {k: np.concatenate([b[k] for b in books if k in b]) for k in sorted({k for b in books for k in b})}
            r["budget_wm2"] = {k: round(float(v.mean() / sec), 5) for k, v in tot.items()
                               if k not in ("pool", "initial") + counts}
            r["pool_jm2"] = {"initial": round(float(tot["initial"].mean()), 1) if "initial" in tot else 0.0,
                             "final": round(float(tot["pool"].mean()), 1)}
            for c in counts:
                if c in tot:
                    r[c] = float(tot[c].sum() / len(tot["pool"]))
        if pi_books:  # energy the Π field's increments added, W/m² (finite samples only)
            r["pi_wm2"] = {}
            for k in pi_books[0]:
                v = np.concatenate([b[k] for b in pi_books])
                r["pi_wm2"][k] = round(float(np.nanmean(np.where(np.isfinite(v), v, np.nan)) / (D * 86400.0)), 5)
        res[name] = r
        json.dump(res, open(res_path, "w"), indent=1)
        if os.path.exists(part_path):
            os.remove(part_path)
        log(f"{name}: done in {r['seconds']} s, failed {failed}")

    # paired bootstrap of the day-D z500 MSE differences against the first variant
    names = [n for n in variants if n in res]
    base = names[0]
    rng = np.random.default_rng(0)
    cmp = {}
    for n in names[1:]:
        for key in ("z500_mse_member_ic", "z500_mse_mean_ic", "z500_crps_ic"):
            x, y = np.asarray(res[n][key]), np.asarray(res[base][key.replace("mean", "member") if res[base]["members"] == 1
                                                                 else key])
            for d in sorted(d for d in {0, 2, 4, D - 1} if d < D):
                f = np.sqrt if "mse" in key else (lambda v: v)
                idx = rng.integers(0, len(x), (2000, len(x)))
                diff = f(x[idx, d].mean(1)) - f(y[idx, d].mean(1))
                cmp[f"{n}-{base}:{key[5:-3]}:d{d + 1}"] = [round(float(f(x[:, d].mean()) - f(y[:, d].mean())), 3),
                                                           round(float(np.percentile(diff, 2.5)), 3),
                                                           round(float(np.percentile(diff, 97.5)), 3)]
    res["paired_vs_" + base] = cmp
    json.dump(res, open(res_path, "w"), indent=1)
    for n in names:
        r = res[n]
        log(f"{n:>10s} M={r['members']} z500 member {[round(v) for v in r['rmse_member']['z500']][::3]} "
            f"mean {[round(v) for v in r['rmse_mean']['z500']][::3]} spread {[round(v) for v in r['spread']['z500']][::3]}")


if __name__ == "__main__":
    main()
