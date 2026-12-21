"""The integral PINN trained on the core that contains the LLM's equation (design.md §62).

    LLM  →  G(x; c) = Σ_k c_k(σ) g_k(x)   (new terms of the temperature equation, on A's cells)
         →  the dual-icosahedral core with G inside:  ∂T/∂t = advection + κTω/p + S_θ[G] + Π_θ
         →  θ (Π law change, Π transfer, the terms' structure-conditioned transfer) and c learned together from the
            one-day integral residual through the differentiated core.

What this changes against the 12-19 runs (scripts/discovery/exp2_core.py): there the integral PINN was trained on a core
without G, G was fitted outside the core to that PINN's output and then replaced the PINN's temperature law. Here the
equation comes first and the integral structure is learned with it inside:

  --train eq       c and the terms' transfer; the Π tables stay as they are
  --train pi       the Π law and transfer only (the control: the same steps without an equation, or with a fixed one)
  --train eq pi    both
  --cond struct | comp | shared | none   the terms' transfer reads the term's structure through an MLP / is composed
                   from one spectral response per operator and field of the term / is one for all / is absent (h = 1)
  --pi-norm μ      μ ‖Π_T‖² in the loss: the equation takes all it can express and the Π field only the rest, which
                   makes the split unique (APHYNITY, Yin et al. ICLR 2021, arXiv:2010.04456). The trajectory constraint
                   cannot be met exactly on a one-day weather residual, so μ is fixed instead of a growing multiplier.

    python -I scripts/discovery/eq_ipinn.py --formula "Add(Mul(cz, Ta), Mul(cz, Neg(Mul(Tz, omega_p))))" \
        --train eq pi --out runs/eqipinn/j1 [--steps 160 --batch 2]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import random
import shutil
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "ftc"))
from ipinn import BANDS, IntegralPINN, install  # noqa: E402

from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery import periods  # noqa: E402
from ncore.discovery import spectral_loss as SL  # noqa: E402
from ncore.discovery.eq_integral import (Attached, EquationIntegral, split_terms, term_scales,  # noqa: E402
                                         wellposed_sign)
from ncore.dynamics.sigma_dual import BlowUp  # noqa: E402
from ncore.discovery.pi_target import IPINN, PiTarget, r0_world  # noqa: E402
from ncore.model.riemann_gcm import day_of_year  # noqa: E402
from ncore.stochastic.pifield import PiField  # noqa: E402
from ncore.device import save_host  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rss_gb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9


class PiDelta(IntegralPINN):
    """The change of the trained Π field: h = h⁰ exp(a + iφ)(n, m, parity) and a rank-r ΔB_n, both starting at zero.
    |h| ≤ max(|h⁰|, 1) from degree ``hard_cap_n`` up (a hard cap, so that step 0 is the world as it was)."""

    hard_cap_n = 0

    def transfer(self):
        out = self.h_net(self.feats).T
        loga, phi = self.loga0 + out[:self.P], self.phi0 + out[self.P:]
        if self.hard_cap_n > 0:
            small = (self.nm[:, 0] >= self.hard_cap_n)[None, :]
            loga = torch.where(small, torch.minimum(loga, self.loga0.clamp_min(0.0)), loga)
        mod = loga.exp()
        n0 = (self.nm[:, 0] == 0)[None, :]
        return (mod * torch.cos(phi) - 1).masked_fill(n0, 0.0), (mod * torch.sin(phi)).masked_fill(n0, 0.0)


def formula_bodies(a) -> tuple[list[str], list[int]]:
    """The terms and the admissible sign of each coefficient: the one stored with the formula (the stability screen of
    ``eq_select.py``) where there is one, else the well-posedness rule."""
    sign = None
    if a.formula_json:
        path, _, key = a.formula_json.partition(":")
        f = json.load(open(path))["formulas"][key]
        expr, sign = f["expr"], f.get("sign")
    else:
        expr = a.formula
    nodes = split_terms(G.parse(G.from_text(expr))) if expr else []
    return [G.to_text(b) for b in nodes], sign or [wellposed_sign(b) for b in nodes]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--formula", default=None, help="Σ coefficient × body in the nested call form of the grammar")
    p.add_argument("--formula-json", default=None, help="PATH:KEY of an exp2_core result (its formulas[KEY].expr)")
    p.add_argument("--coef-init", default="zero", choices=["zero", "json"],
                   help="zero: the world starts as R0; json: the offline coefficients stored with --formula-json")
    p.add_argument("--train", nargs="+", default=["eq", "pi"], choices=["eq", "coef", "transfer", "pi", "gate"],
                   help="eq: coefficients and the terms' transfer; coef: coefficients only (the transfer network stays "
                        "as it starts, e.g. the one of --hnet-init); transfer: the terms' transfer only (step 1.5, "
                        "§62.14: the equation and its coefficients stay as they start, the integral PINN learns the "
                        "integral structure of that equation); pi: the Π law and transfer")
    p.add_argument("--cond", default="struct", choices=["struct", "comp", "shared", "none"])
    p.add_argument("--embed", default=None, help=".pt with {body text: vector}: replaces the tree descriptor")
    p.add_argument("--net-heating", action="store_true",
                   help="let the equation change a layer's area-mean temperature (off: its layer mean is removed)")
    p.add_argument("--vbasis", type=int, default=0,
                   help="vertical B-splines per term's coefficient profile (0: one free value per layer)")
    p.add_argument("--scale", default="pooled", choices=["pooled", "layer"],
                   help="one scale per term for the whole column (a coefficient of order one is the same physical "
                        "size in every layer) or one per layer (the first version: unstable where a term is small)")
    p.add_argument("--gamma-clamp", type=float, nargs=2, default=[0.75, 1.0], metavar=("LOW", "HIGH"),
                   help="the ω-proportional terms may change the static stability Γ by −LOW·Γ … +HIGH·Γ at most")
    p.add_argument("--no-gamma-clamp", action="store_true")
    p.add_argument("--no-q-cap", action="store_true",
                   help="let the terms see water vapour above saturation (the runs before §62.12)")
    p.add_argument("--split-max", type=int, default=6,
                   help="a step that needs more CFL sub-steps than this is a blow-up: the batch is dropped")
    p.add_argument("--pi-tables", default=f"{IPINN}/v6do_ipinn8_pi_s200.pt")
    p.add_argument("--transfer", default=f"{IPINN}/v6do_ipinn8cap_h_s200.pt")
    p.add_argument("--eq-init", default=None, help="eq.pt of another run (same bodies): start c and the transfer there")
    p.add_argument("--coef-from", default=None,
                   help="eq.pt of another run (same terms and vertical basis): take its coefficient profiles only; "
                        "the transfer starts at one (e.g. the equation fitted in the bare core, then the Π field in)")
    p.add_argument("--hnet-init", default=None,
                   help="eq.pt of a run on ANOTHER equation: take only its transfer network, which then gives this "
                        "equation's terms their transfer from their structure alone (the recognition test)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-coef", type=float, default=1e-2)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--cap-n", type=int, default=13, help="|h| ≤ 1 from this degree up (terms and Π change)")
    p.add_argument("--pi-norm", type=float, default=0.0)
    p.add_argument("--no-pi", action="store_true",
                   help="the bare core: no Π field at all (the equation BEFORE the integral PINN: its coefficients and "
                        "transfer are fitted to the residual of the core alone; continue with --eq-init and the Π "
                        "field back in)")
    p.add_argument("--prior", type=float, default=1e-3)
    p.add_argument("--neutral", action="store_true",
                   help="§62.18: the equation without the part that only shrinks the layer's temperature anomalies "
                        "(−d·T′, d > 0). A squared one-day loss buys a little accuracy by removing much variability "
                        "(the conditional mean); with this the equation cannot be paid for calming the flow, and "
                        "what it learns is what moves, converts or creates the anomalies")
    p.add_argument("--loss", default="mse", choices=["mse", "amse"],
                   help="§62.20. mse: the squared error in the law's energy metric. amse: the adjusted squared error "
                        "of Subich et al. (ICML 2025) on the anomalies from the annual cycle: per row and total "
                        "wavenumber an amplitude part plus a decorrelation part that a smaller forecast amplitude "
                        "does not lower, so nothing is paid for calming scales that have decorrelated (the double "
                        "penalty of the 2–3-day loss). The rollout score that chooses OUT/best is then the same")
    p.add_argument("--topo-gate", default=None, choices=["ph", "state", "both"],
                   help="§65.4: the PH gate of the Π forcing (train it with --train … gate). ph: persistence of the "
                        "low and high that hold the vertex; state: ψ′ alone (the control without topology); both")
    p.add_argument("--gate-init", default=None, help="gate.pt of another run")
    p.add_argument("--lr-gate", type=float, default=1e-2)
    p.add_argument("--topo", type=float, default=0.0,
                   help="§65.3: weight of the topological loss (sliced Wasserstein distance of the persistence "
                        "diagrams of ψ = ∇⁻²ζ and T at --topo-layers against the truth's; in units of the fields' "
                        "standard deviation). The validation always reports the diagrams' statistics.")
    p.add_argument("--topo-layers", type=int, nargs="+", default=[4, 7, 10],
                   help="layer indices (0 = top) whose ψ and T diagrams are compared")
    p.add_argument("--clim-days", type=int, default=0,
                   help="days of the training years from which the annual cycle of the truth is fitted (mean + two "
                        "harmonics per cell and row). 0: none, unless --loss amse (then 120). With a climatology "
                        "every validation also reports the rollout's anomaly amplitude and coherence by band")
    p.add_argument("--pushforward", type=float, default=0.0,
                   help="share of steps whose loss is on a later day of the world's own (detached) rollout: the "
                        "gradient passes the last day only")
    p.add_argument("--push-days", type=int, default=3,
                   help="longest lead of a pushforward step; leads of 2 days in the first half of the steps, up to "
                        "this in the second (the rollout grows with the training, as NeuralGCM's 6 h → 5 d)")
    p.add_argument("--val-roll", type=int, default=3,
                   help="also validate the world's own rollout of this many days (0: off). The state at every "
                        "validation is kept in OUT/s<step>, and OUT/best is the one with the smallest rollout error: "
                        "the one-day loss alone kept falling while the three-day forecasts got worse (§62.10)")
    p.add_argument("--val-every", type=int, default=20)
    p.add_argument("--val-days", type=int, default=8)
    p.add_argument("--train-years", type=int, nargs="+", default=periods.fit_years())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--screen", type=int, default=0,
                   help="no training: the gradient of the one-day integral loss with respect to every term's "
                        "coefficient at c = 0, over this many batches (which terms the integral residual of the "
                        "world asks for; the in-core, integral-form counterpart of an offline fit) → OUT/screen.json")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    torch.manual_seed(a.seed)

    P = PiTarget(a.data, r0_world(a.pi_tables, a.transfer))
    fc, model, core, pi = P.fc, P.model, P.core, P.pi
    for prm in core.parameters():
        prm.requires_grad_(False)
    tab = torch.load(a.pi_tables, weights_only=False)
    trf = torch.load(a.transfer, weights_only=False)
    law = tab["flow"]
    Bm0 = pi.Bm.detach().clone()
    deg = pi.deg.long()
    fwd = pi.fwd.double()
    W = (pi.hm.double() ** 2).clone()  # [P, M]: the law's energy metric (the measure ipinn5/8 were trained in)
    W[:, deg == 0] = 0
    view = getattr(core, "vertex_view", None)
    pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    area = torch.as_tensor(core.ops.mass).double()
    area = area / area.sum()

    # ---- the topological measure (design.md §65.3): births and deaths of the lows and highs on the mesh itself
    from ncore.manifold.persistence import TopoMeasure
    zr, tr_ = pi.rows["zeta"], pi.rows["temp"]
    topo = TopoMeasure(model.mesh.edges, fwd, pi.inv, pi.deg, model.mesh.radius,
                       {"psi": [zr.start + k for k in a.topo_layers], "temp": [tr_.start + k for k in a.topo_layers]})

    # ---- the equation
    bodies, sign = formula_bodies(a)
    core.cfl_split_max = a.split_max
    if a.no_pi and "pi" in a.train:
        raise SystemExit("--no-pi: there is no Π field to train")
    eq = None
    if bodies:
        sample = [f"{a.train_years[-1]}-{m:02d}-15" for m in (1, 3, 5, 7, 9, 11)]
        ts, tT = term_scales(P, bodies, sample, pooled=a.scale == "pooled")
        embed = None
        if a.embed:
            E = torch.load(a.embed, weights_only=False)
            embed = torch.stack([torch.as_tensor(E[b]) for b in bodies])
        eq = EquationIntegral(P, bodies, ts, tT, cond=a.cond, cap_n=a.cap_n, embed=embed, vbasis=a.vbasis,
                              zero_mean=not a.net_heating, sign=sign,
                              gamma_clamp=None if a.no_gamma_clamp else tuple(a.gamma_clamp), q_cap=not a.no_q_cap)
        if a.neutral:
            eq.neutral = "damping"
        if a.coef_init == "json":
            path, _, key = a.formula_json.partition(":")
            eq.set_coef(torch.tensor(json.load(open(path))["formulas"][key]["coef"]))
        if a.eq_init:
            eq.load_state_dict(torch.load(a.eq_init, weights_only=False)["state"])
        if a.coef_from:
            src = torch.load(a.coef_from, weights_only=False)
            if src["bodies"] != bodies:
                raise SystemExit("--coef-from: another equation")
            with torch.no_grad():  # through the physical coefficients, so the scales of the two runs may differ
                th, vb = src["state"]["theta"].double(), src["state"]["vb"].double()
                eq.set_coef((th @ vb.T) * src["t_scale"].double()[None] / src["term_scale"].double())
        if a.hnet_init:
            src = torch.load(a.hnet_init, weights_only=False)["state"]
            eq.h_net.load_state_dict({k[len("h_net."):]: v for k, v in src.items() if k.startswith("h_net.")})
        for k, b in enumerate(bodies):
            log(f"term {k}: {b}  rms {float(ts[k].mean()):.3e}  sign {sign[k]:+d}  "
                f"{'changes the static stability' if bool(eq.om[k]) else ''}")
    # ---- the change of the Π field
    h0 = torch.complex(pi.tr_h_re.double() + 1, pi.tr_h_im.double()).T.contiguous()  # [K, P]
    net = PiDelta(torch.as_tensor(trf["nm"]), h0, pi.P, Bm0.shape[-1], int(torch.as_tensor(trf["nm"])[:, 0].max()),
                  law["sd"], law["sx"], rank=a.rank)
    net.hard_cap_n = a.cap_n
    net.to(model.device())  # the world's device (NCORE_DEVICE; design.md §64)
    params = []
    if "pi" in a.train:
        params.append({"params": list(net.parameters()), "lr": a.lr})
    if eq is not None:
        params += eq.param_groups(a.train, a.lr, a.lr_coef)
    gate = None
    if a.gate_init or a.topo_gate:
        gate = pi.set_topo_gate(core, a.gate_init or {"feats": a.topo_gate})
        gate.to(model.device())
        if "gate" in a.train:
            params.append({"params": list(gate.parameters()), "lr": a.lr_gate})
    if not params:
        raise SystemExit("nothing to train")
    opt = torch.optim.Adam(params)

    def truth(x):
        return pack(model.balance(model.encode(x))).double()

    # ---- validation days: the core alone (no Π, no equation), once
    val = [dt.date(periods.val_year(), 1, 5) + dt.timedelta(days=int(i * 360 / a.val_days)) for i in range(a.val_days)]
    xv, tv = fc.initial_state([d.isoformat() for d in val])
    xv1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in val])
    with torch.no_grad():
        Tv = truth(xv1)
        core.pi = None
        model(xv, {"time": tv, "cosz_offsets_h": fc.cosz})
        F0v = pack(model._last[1]).double()
        core.pi = None if a.no_pi else pi
    cD = (Tv - F0v) @ fwd
    N0 = float((W[None] * cD.square()).sum() / len(val))  # mean residual energy of the core alone per day

    # ---- annual cycle of the truth on the mesh (training years only): what the anomalies are taken from
    clim = None
    if a.loss == "amse" and a.clim_days <= 0:
        a.clim_days = 120
    if a.clim_days > 0:
        per = max(a.clim_days // len(a.train_years), 12)
        cdays = [dt.date(y, 1, 1) + dt.timedelta(days=int((i + 0.5) * 364 / per)) for y in a.train_years
                 for i in range(per)]
        with torch.no_grad():
            Tc = torch.cat([truth(fc.initial_state([d.isoformat() for d in cdays[i:i + 8]])[0])
                            for i in range(0, len(cdays), 8)])
        doy_of = lambda days: torch.tensor([min(d.timetuple().tm_yday - 1, 364) for d in days])  # noqa: E731
        coef_c = SL.harmonic_climatology(Tc, doy_of(cdays))
        del Tc
        clim = lambda days: SL.annual_cycle(coef_c, doy_of(days))  # noqa: E731
        ya = (Tv - clim([d + dt.timedelta(days=1) for d in val])) @ fwd
        log(f"annual cycle from {len(cdays)} days of {a.train_years}: anomaly energy of the validation days "
            f"{float((W[None] * ya.square()).sum() / (len(val) * N0)):.2f} (in units of the core's one-day residual)")
        del ya

    att = Attached(P, eq)
    cap = {}
    forcing0 = pi.forcing

    def forcing(*args, **kw):
        cap["fo"] = forcing0(*args, **kw)
        return cap["fo"]

    object.__setattr__(pi, "forcing", forcing)

    def run(x0, t0, grad: bool):
        with torch.set_grad_enabled(grad):
            install(pi, net, Bm0)
            pi.reset()
            att.doy = day_of_year(t0)
            model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            return pack(model._last[1])

    def pi_norm():
        """‖Π_T‖² of the last refresh in the energy metric, in units of the core's residual energy."""
        if "fo" not in cap:  # the bare core
            return torch.zeros((), dtype=torch.float64)
        r = pi.rows["temp"]
        c = cap["fo"].det[:, r].double() @ fwd
        return (W[r][None] * c.square()).sum() / (c.shape[0] * N0)

    def validate():
        with torch.no_grad():
            Fv = run(xv, tv, False).double()
            cR = (Fv - F0v) @ fwd
            # the global-mean temperature error after the day, rms over the layers (K): ℓ = 0 is not in the loss
            mT = ((Tv - Fv)[:, pi.rows["temp"]] * area).sum(-1).mean(0)
            out = {"loss": round(float((W[None] * (cD - cR).square()).sum() / (len(val) * N0)), 5),
                   "pi_T": round(float(pi_norm()), 5), "T_mean_err": round(float(mT.square().mean().sqrt()), 4)}
            for f, r in pi.rows.items():
                for b, (lo, hi) in BANDS.items():
                    sel = (deg >= lo) & (deg <= hi)
                    DD = cD[:, r][..., sel].square().sum()
                    out[f"{f} {b}"] = round(float(1 - (cD[:, r][..., sel] - cR[:, r][..., sel]).square().sum() / DD), 4)
            out.update({f"topo {k}": v for k, v in topo.stats(Fv, Tv).items()})
        return out

    xvK = None
    if a.val_roll > 1:
        xvK, _ = fc.initial_state([(d + dt.timedelta(days=a.val_roll)).isoformat() for d in val])
        with torch.no_grad():
            TvK = truth(xvK)

    roll_extra = {}

    def validate_rollout():
        """The error energy after ``--val-roll`` days of the world's own rollout from the validation days (in units
        of the core's one-day residual energy); inf when a day blows up."""
        with torch.no_grad():
            install(pi, net, Bm0)
            pi.reset()
            x = xv
            try:
                for k in range(a.val_roll):
                    att.doy = day_of_year(tv + 86400.0 * k)
                    y = model(x, {"time": tv + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                    y.setdefault("sp", xv["sp"])
                    x = y
            except BlowUp:
                return float("inf")
            FK = pack(model._last[1]).double()
            e = (TvK - FK) @ fwd
            v = float((W[None] * e.square()).sum() / (len(val) * N0))
            roll_extra.clear()
            roll_extra.update({f"topo{a.val_roll} {k}": q for k, q in topo.stats(FK, TvK).items()})
            if clim is not None:
                cK = clim([d + dt.timedelta(days=a.val_roll) for d in val])
                xa, ya = (FK - cK) @ fwd, (TvK - cK) @ fwd
                r = pi.rows["temp"]
                for b, q in SL.amplitude_ratio(xa[:, r], ya[:, r], W[r], deg, BANDS).items():
                    roll_extra[f"T amp {b}"], roll_extra[f"T coh {b}"] = q["amp"], q["coh"]
                adj = float(SL.amse(xa, ya, W, deg) / (len(val) * N0))
                if a.loss == "amse":  # the state kept as best is chosen in the measure it was trained in
                    roll_extra[f"roll{a.val_roll}_mse"], v = round(v, 5), adj
                else:
                    roll_extra[f"roll{a.val_roll}_amse"] = round(adj, 5)
            return v if v == v else float("inf")

    def save(step):
        save_host({"net": net.state_dict(), "eq": None if eq is None else eq.state_dict(), "opt": opt.state_dict(),
                    "gate": None if gate is None else gate.net.state_dict(),
                    "step": step, "hist": hist}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        with torch.no_grad():
            re, im = net.transfer()
            save_host({**trf, "h": torch.complex(re + 1, im).T.contiguous(), "from": "eq_ipinn", "step": step},
                       os.path.join(a.out, "h.pt"))
            dB = net.delta_B().detach().cpu() * law["sx"].double()[None, None, :] / law["sd"].double()[None, :, None]
            save_host({**tab, "flow": {**law, "B": (law["B"].double() + dB[:law["B"].shape[0]].detach().cpu()).to(law["B"].dtype)}},
                       os.path.join(a.out, "pi_field.pt"))
            if eq is not None:
                save_host(eq.export(), os.path.join(a.out, "eq.pt"))
            if gate is not None:
                save_host(gate.export(), os.path.join(a.out, "gate.pt"))
        snap = os.path.join(a.out, f"s{step}")
        os.makedirs(snap, exist_ok=True)
        for f in ("h.pt", "pi_field.pt", "eq.pt", "gate.pt"):
            if os.path.exists(os.path.join(a.out, f)):
                shutil.copy(os.path.join(a.out, f), os.path.join(snap, f))
        rolls = [(h["val"][f"roll{a.val_roll}"], h["step"]) for h in hist if "val" in h and f"roll{a.val_roll}" in h["val"]]
        if rolls:  # the state with the smallest rollout error so far
            best = min(rolls)[1]
            dst = os.path.join(a.out, "best")
            os.makedirs(dst, exist_ok=True)
            if os.path.isdir(os.path.join(a.out, f"s{best}")):
                for f in os.listdir(os.path.join(a.out, f"s{best}")):
                    shutil.copy(os.path.join(a.out, f"s{best}", f), os.path.join(dst, f))
                json.dump({"step": best, "rolls": rolls}, open(os.path.join(dst, "best.json"), "w"))

    if a.screen:
        rng = random.Random(a.seed)
        days = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.train_years for i in range(363)]
        g = []
        for b in range(a.screen):
            dd = rng.sample(days, a.batch)
            x0, t0 = fc.initial_state([d.isoformat() for d in dd])
            x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
            with torch.no_grad():
                T1 = truth(x1)
            eq.theta.grad = None
            e = (T1 - run(x0, t0, True).double()) @ fwd
            ((W[None] * e.square()).sum() / (e.shape[0] * N0)).backward()
            g.append(eq.theta.grad.clone())
            log(f"screen batch {b + 1}/{a.screen}")
        g = torch.stack(g)  # [N, K, L]
        mean, sd = g.mean(0), g.std(0) / len(g) ** 0.5
        score = mean.square().sum(1).sqrt()  # the loss change per unit of normalised coefficient, all layers
        tval = (mean / sd.clamp_min(1e-300)).square().mean(1).sqrt()  # rms over layers of mean / standard error
        out = [{"body": bodies[k], "score": float(score[k]), "t": float(tval[k]), "grad": mean[k].tolist()}
               for k in torch.argsort(score, descending=True).tolist()]
        for o in out:
            log(f"screen {o['score']:.3e}  t {o['t']:.2f}  {o['body']}")
        def formula(names):
            expr = f"Mul(cz, {names[-1]})"
            for t in reversed(names[:-1]):
                expr = f"Add(Mul(cz, {t}), {expr})"
            return {"expr": expr}

        ranked = [o["body"] for o in out]  # usable as --formula-json OUT/screen.json:TOP8
        json.dump({"batches": a.screen, "batch": a.batch, "terms": out,
                   "formulas": {f"TOP{k}": formula(ranked[:k]) for k in (2, 4, 6, 8, 12) if k <= len(ranked)}},
                  open(os.path.join(a.out, "screen.json"), "w"), indent=1)
        att.detach()
        return
    hist = []
    ck = os.path.join(a.out, "ckpt.pt")
    step0 = 0
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False)
        net.load_state_dict(st["net"])
        if eq is not None:
            eq.load_state_dict(st["eq"])
        if gate is not None and st.get("gate") is not None:
            gate.net.load_state_dict(st["gate"])
        opt.load_state_dict(st["opt"])
        step0, hist = st["step"], st["hist"]
        log(f"resumed at step {step0}")
    def full_validation():
        v = validate()
        if a.val_roll > 1:
            v[f"roll{a.val_roll}"] = round(validate_rollout(), 5)
            v.update(roll_extra)
        return v

    if step0 == 0:
        v = full_validation()
        hist.append({"step": 0, "val": v})
        log(f"step 0 val {json.dumps(v)}")
        save(0)
    rng = random.Random(a.seed)
    blown = 0
    train = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in a.train_years for i in range(363)]
    def draw(step):
        """The days of a step and the lead (days) its loss is on: the same sequence for every run of a seed."""
        dd = rng.sample(train, a.batch)
        lead = 1
        if a.pushforward > 0:
            u, v = rng.random(), rng.random()
            if u < a.pushforward:
                top = 2 if step <= a.steps // 2 else max(2, a.push_days)
                lead = 2 + int(v * (top - 1))
        return dd, lead

    for i in range(step0):  # a resumed run sees the days an uninterrupted one would
        draw(i + 1)
    t_start = time.time()
    for step in range(step0 + 1, a.steps + 1):
        dd, lead = draw(step)
        two = lead > 1
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=lead)).isoformat() for d in dd])
        with torch.no_grad():
            T1 = truth(x1)
        opt.zero_grad()
        try:
            if two:  # the pushforward trick (Brandstetter et al. 2022): the first days without gradient, the
                # loss on the last one, whose gradient alone is kept
                run(x0, t0, False)
                with torch.no_grad():
                    for k in range(1, lead - 1):
                        att.doy = day_of_year(t0 + 86400.0 * k)
                        model(model._last[0], {"time": t0 + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                last = model._last
                with torch.enable_grad():
                    install(pi, net, Bm0)
                    att.doy = day_of_year(t0 + 86400.0 * (lead - 1))
                    model._last = last
                    model(last[0], {"time": t0 + 86400.0 * (lead - 1), "cosz_offsets_h": fc.cosz})
                    F = pack(model._last[1]).double()
            else:
                F = run(x0, t0, True).double()
        except BlowUp as err:  # the day left the range the scheme integrates: no step from it (and no memory lost)
            blown += 1
            log(f"step {step}: blow-up, batch dropped ({err}; {[d.isoformat() for d in dd]}; {blown} so far)")
            hist.append({"step": step, "blowup": str(err), "days": [d.isoformat() for d in dd]})
            model._last = None
            cap.clear()
            gc.collect()
            if blown > max(3, a.steps // 10):
                log("too many blow-ups: stopped (the last validated state is on disk)")
                break
            continue
        e = (T1 - F) @ fwd
        loss_int = (W[None] * e.square()).sum() / (e.shape[0] * N0)
        mse_int = float(loss_int)
        if a.loss == "amse":
            cL = clim([d + dt.timedelta(days=lead) for d in dd])
            loss_int = SL.amse((F - cL) @ fwd, (T1 - cL) @ fwd, W, deg) / (e.shape[0] * N0)
        pn = pi_norm()
        loss = loss_int + a.pi_norm * pn
        loss_topo = None
        if a.topo > 0:
            loss_topo = topo.loss(F, T1)
            loss = loss + a.topo * loss_topo
        if "pi" in a.train:
            loss = loss + a.prior * (net.h_net(net.feats).square().mean() + net.u_net(net.nfeats).square().mean())
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped ({[d.isoformat() for d in dd]})")
            continue
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_([q for g in params for q in g["params"]], 1.0))
        opt.step()
        rec = {"step": step, "loss": float(loss), "loss_int": float(loss_int), "pi_T": float(pn), "grad_norm": gn,
               "lead": lead, "days": [d.isoformat() for d in dd]}
        if a.loss == "amse":
            rec["mse_int"] = mse_int
        if loss_topo is not None:
            rec["topo"] = float(loss_topo)
        if eq is not None:
            eq.project()
            rec["a_rms"] = [round(float(x), 4) for x in eq.a.detach().square().mean(1).sqrt()]
            rec["clamped"] = round(eq.clamped, 4)
        hist.append(rec)
        log(f"step {step}{f' (day {lead})' if two else ''} loss {float(loss_int):.4f}"
            + (f" (mse {mse_int:.4f})" if a.loss == "amse" else "") + f" Π_T {float(pn):.4f} |g| {gn:.3g}"
            + (f" topo {rec['topo']:.4f}" if "topo" in rec else "")
            + (f" |a| {rec['a_rms']} Γ-bound {100 * eq.clamped:.1f} %" if eq is not None else "")
            + f" ({time.time() - t_start:.0f} s, {rss_gb():.1f} GB)")
        # the day's graph hangs in reference cycles (the model's per-call closures) until the cyclic collector runs:
        # without this the process grew from 5.5 to 14 GB within 20 steps and was killed (12-20)
        del F, e, loss, loss_int, pn
        model._last = None
        cap.clear()
        gc.collect()
        if step % a.val_every == 0 or step == a.steps:
            try:
                v = full_validation()
            except BlowUp as err:
                log(f"step {step}: the validation days blew up ({err}): stopped, the last validated state is on disk")
                break
            hist.append({"step": step, "val": v})
            log(f"step {step} val {json.dumps(v)}")
            save(step)
    att.detach()
    log("done")


if __name__ == "__main__":
    main()
