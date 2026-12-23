"""The operator of the small scales' innovation (design.md §65.27): conditional flow matching on the core's mesh.

감자 (12-23 14:20–14:31): what the resolution smears is held as a probability, the inference channel from the
resolved state to the unresolved one (layer 1); the shape of its noise is set by the flow-matching operator, and
the topology of the pairs is the board it is judged on (layer 2).

``FlowNet`` and ``sample`` are the network and its sampler; ``scripts/topo/flow_noise.py`` trains and tests them
without a core, and its ``export`` writes the one file ``FlowOperator`` reads.

Inside the core the operator works where its statistics were taken: at the end of a forecast day. There a member's
state is the day's forecast f, and the truth given f is, in the degrees ``cut`` … ``top``,

    (1 − β) f + ε,        ε ~ p(ε | f),

the share β of the forecast's own small structure the day takes back (annihilation: the state tie of §65.26, here
as the regression says it, once, on the day's end state) and the innovation the day creates. The operator draws ε
by carrying a draw of the partitioned Gaussian (independent per mode, the rows of a degree with the innovation's
covariance) along the learned flow, given the member's own state. The increment −β f + ε enters as a constant rate
over the last ``window`` sub-steps of the day (an incremental update, Bloom et al. 1996, Mon. Wea. Rev. 124), and
the Π field's own random force is switched off in those degrees: the operator replaces it like for like, both are
the one-day residual of the law's world there. ln pₛ, which the operator does not draw, follows the drawn
innovation by the random force's own covariance (the pressure that goes with such ζ and T, plus its own rest).

What this form does not need is the correction of a continuous force for what the core does to it within the day
(§65.26: the core remakes its small scales within hours): the increment stands in the state when the day ends, as
the residual it was fitted to stood beside the forecast.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ncore.stochastic.combination import tables

T_FEATURES = 4  # sin and cos of πt/2 and of πt


class Block(nn.Module):
    """Attention among a vertex and its neighbours, then a feed-forward step; the flow's time enters every block."""

    def __init__(self, d: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.time = nn.Linear(T_FEATURES, d)
        self.scale = d ** -0.5

    def forward(self, x, tf, nb, mask):  # x [B, V, d]; tf [B, T_FEATURES]; nb, mask [V, 7]
        h = self.n1(x + self.time(tf)[:, None])
        k, v = self.k(h)[:, nb], self.v(h)[:, nb]  # [B, V, 7, d]
        att = (self.q(h).unsqueeze(2) * k).sum(-1) * self.scale
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + (att.unsqueeze(-1) * v).sum(2)
        return x + self.ff(self.n2(x))


class FlowNet(nn.Module):
    """v_θ(x_t, t | c): x [B, V, n_x], t [B], c [B, V, n_c] → [B, V, n_x]. The output layer starts at zero."""

    def __init__(self, n_x: int, n_c: int, tab: dict, n_vertices: int, d: int = 48, blocks: int = 3, place: int = 8):
        super().__init__()
        self.register_buffer("nb", tab["vnb"][0], persistent=False)
        self.register_buffer("mask", tab["vnb"][1], persistent=False)
        self.place = nn.Parameter(torch.zeros(n_vertices, place))
        self.embed = nn.Linear(n_x + n_c + place, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_x)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c):
        th = 0.5 * math.pi * t
        tf = torch.stack([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], -1).to(x)
        h = self.embed(torch.cat([x, c, self.place[None].expand(x.shape[0], -1, -1)], -1))
        for b in self.blocks:
            h = b(h, tf, self.nb, self.mask)
        return self.out(self.norm(h))


@torch.no_grad()
def sample(net, x0, c, steps: int = 8):
    """Carry the base draws x0 [B, V, n_x] along the learned flow (Heun's method)."""
    x, h = x0, 1.0 / steps
    for i in range(steps):
        t0 = torch.full((x.shape[0],), i * h)
        v0 = net(x, t0, c)
        v1 = net(x + h * v0, t0 + h, c)
        x = x + 0.5 * h * (v0 + v1)
    return x


class FlowOperator(nn.Module):
    """The operator inside the core, attached to a Π field of the "flow" form (``PiField(flow_op=…)``).

    ``spec``: the exported file's path, or a dict with ``file`` and

    ``window``    sub-steps at the end of the day over which the increment enters (2)
    ``steps``     steps of the flow per draw (the exported value)
    ``strength``  factor on the drawn innovation ε (1)
    ``tie``       factor on the share β taken back of the forecast's own small scales (1)
    ``lnps``      ln pₛ follows the drawn rows by the random force's covariance: True (or "innovation") follows the
                  innovation ε alone, "increment" the rows' whole increment −β f + ε (the residual's ln pₛ goes with
                  the residual's ζ and T, of which the tie is a part); False leaves the Π field's own random force
                  of ln pₛ as it is in those degrees
    ``common``    True: every member gets its whole draw. False: only what a member's draw holds apart from the
                  mean of the draws of its initial state's members, so the operator shapes the members' differences
                  and leaves their mean alone (the mean of the draws is a forecast of the innovation from the state;
                  put in within hours it harmed the mass field of the ensemble mean, §65.27 (5))
    ``standing``  the share of the residual's standing part (its mean and annual cycle at every vertex) that the
                  world's own source has put into the members by the end of a day (1). The operator's data held the
                  forecast of a world without a source, f = truth − residual, and the operator draws the residual
                  without its standing part; a member of a world whose source realises the share s of that part is
                  f + s × standing, so the condition is the member's anomaly − s × standing
    ``memory``    the Π field's random force keeps, in the operator's degrees, what the members of an initial
                  state share of it: its past (the warm start's residual of yesterday, decaying), which is a forecast
                  of the day's residual and no noise. Only the members' deviations are replaced by the draw (False:
                  the whole random force is off there)
    ``own``       amplitude left of the Π field's own random force (with ``memory``: of the members' deviations) in
                  the operator's degrees through the day (0). What the day-end increment adds reaches the fields
                  the operator does not draw (moisture) only on the next day; a share of the day-long force keeps
                  their spread. ``strength`` is then the innovation's share
    ``mean_draws``  draws per member. 1: the member's one draw is its innovation. More: the innovation is split
                  into what the state fixes (the mean of the member's draws) and the member's random part (its first
                  draw's deviation from that mean, at the conditional variance)
    ``antithetic``  with two draws: the second mirrors the first (base −z); their mean keeps what is even in the
                  base draw and the random part is the odd half (False)
    ``centre``    the members' random parts sum to zero over the members of an initial state, as the Π field's own
                  random force does, so the ensemble mean moves only by what the state fixes (True when split)
    ``days``      the forecast days on which the operator works, from the first; afterwards the Π field's own random
                  force is alone again (None: every day). The operator learned p(ε | f) from forecasts one day from
                  the truth; a member's state drifts away from those with the lead, and what the operator adds every
                  day grows into the large scales' error a week later (§65.27 (8))

    Why the split: a member's innovation is one draw of p(ε | f), and K members' draws do not cancel in their mean
    as the Π field's centred Gaussian force does: the mean would carry a noise of variance var ε / K into the
    scales it draws (measured: the error² of the ensemble mean in the degrees 13–20 up by a tenth, §65.27).
    """

    def __init__(self, core, pi, spec: dict | str):
        super().__init__()
        spec = {"file": spec} if isinstance(spec, str) else dict(spec)
        ck = spec["file"] if isinstance(spec["file"], dict) else torch.load(spec["file"], map_location="cpu",
                                                                             weights_only=False)
        xyz = core.ops.unit_xyz.detach().double().cpu()
        ref = torch.as_tensor(ck["xyz"]).double()
        if xyz.shape != ref.shape or float((xyz - ref).abs().max()) > 1e-6:
            raise ValueError("the operator's places are those of another mesh (or another order of its vertices)")
        rows = torch.as_tensor(ck["rows"]).long()
        R, P = len(rows), pi.P
        deg = pi.deg.detach().cpu().long()
        self.cut, self.top = int(ck["cut"]), int(ck["top"])
        part = (deg >= self.cut) & (deg <= self.top)
        dt = pi.inv.dtype
        self.window = int(spec.get("window", 2))
        if self.window < 1:
            raise ValueError("window must be at least one sub-step")
        self.steps = int(spec.get("steps", ck.get("steps", 8)))
        self.strength, self.tie = float(spec.get("strength", 1.0)), float(spec.get("tie", 1.0))
        self.lnps = bool(spec.get("lnps", True))
        if spec.get("lnps", True) not in (True, False, "innovation", "increment"):
            raise ValueError('lnps must be True, False, "innovation" or "increment"')
        self.lnps_whole = spec.get("lnps", True) == "increment"
        self.common = bool(spec.get("common", True))
        self.standing = float(spec.get("standing", 1.0))
        self.memory = bool(spec.get("memory", False))
        self.own = float(spec.get("own", 0.0))
        self.mean_draws = int(spec.get("mean_draws", 1))
        self.antithetic = bool(spec.get("antithetic", False))
        self.centre = bool(spec.get("centre", self.mean_draws > 1))
        self.days = None if spec.get("days") is None else int(spec["days"])
        if self.days is not None and self.days < 1:
            raise ValueError("days must be at least 1 (or None: every day)")
        self.drawn = 0  # days drawn since the last ``reset``
        if self.mean_draws < 1 or (self.antithetic and self.mean_draws != 2):
            raise ValueError("mean_draws must be at least 1, and 2 with antithetic draws")
        self.members = int(getattr(pi, "members", 1))
        beta = torch.as_tensor(ck["beta"]).double()  # [R, labels]
        chol = torch.as_tensor(ck["chol"]).double()  # [labels, R, R]
        if int(deg.max()) >= beta.shape[1]:
            raise ValueError("the Π field holds degrees the operator's statistics do not")
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("sel", part.nonzero()[:, 0], persistent=False)  # the modes of its degrees
        self.register_buffer("part", part.to(dt), persistent=False)
        self.register_buffer("big", (deg <= int(ck.get("big", 12))).to(dt), persistent=False)
        self.register_buffer("beta", (self.tie * beta[:, deg] * part).to(dt), persistent=False)  # [R, M]
        self.register_buffer("chol", chol[deg[part]].to(dt), persistent=False)  # [m, R, R]
        self.register_buffer("stand", torch.as_tensor(ck["stand"]).to(dt), persistent=False)  # [3, R, V]
        for k in ("s_e", "s_s", "s_l"):
            self.register_buffer(k, torch.as_tensor(ck[k]).float(), persistent=False)  # [R]
        lat = torch.asin(xyz[:, 2].clamp(-1, 1))
        self.register_buffer("geo", torch.stack([lat.sin(), lat.cos(), lat.sin().square()], -1).float(),
                             persistent=False)
        g = {"xyz": ref.numpy(), "edges": ck["edges"], "faces": ck["faces"]}
        self.net = FlowNet(R, 2 * R + 5, tables(g), xyz.shape[0], d=int(ck["width"]), blocks=int(ck["blocks"]))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        for q in self.net.parameters():
            q.requires_grad_(False)
        keep = torch.ones(P, deg.shape[0], dtype=dt)  # what stays of the Π field's own random force
        keep[rows] = 1 - part.to(dt)
        self.lrow = None
        if self.lnps and "lnps" in pi.rows:
            lr = pi.rows["lnps"]
            lrow = int(lr.start if isinstance(lr, slice) else lr)
            if rows.tolist() != list(range(R)) or lrow != R:
                raise ValueError("ln pₛ after the operator's rows needs them to be the state's first rows, in order")
            cm = pi.Cm.detach().cpu().double()[part]  # [m, P, P], lower triangular in the order ζ, T, ln pₛ
            self.register_buffer("c_rr", cm[:, :R, :R].to(dt), persistent=False)
            self.register_buffer("c_lr", cm[:, lrow, :R].to(dt), persistent=False)
            self.register_buffer("c_ll", cm[:, lrow, lrow].to(dt), persistent=False)
            self.lrow = lrow
            keep[lrow] = 1 - part.to(dt)
        self.register_buffer("keep", keep, persistent=False)
        self.silent = False  # the tie alone and no draw: yesterday's deterministic forecast of the warm start
        self._gen = None  # its own stream of random numbers (``stream``), made anew after every ``reset``
        self.last: dict = {}  # of the latest draw: the parts of the increment in the modes (for the ledger, tests)

    def reset(self):
        """A new forecast: the operator's stream and its count of days start again (``PiField.reset`` calls it)."""
        self._gen = None
        self.drawn = 0

    @property
    def active(self) -> bool:
        """Whether the operator works on the forecast day that starts now."""
        return self.days is None or self.drawn < self.days

    def stream(self, pi) -> torch.Generator | None:
        """The operator's own stream of random numbers: seeded from the Π field's generator, so that a forecast
        repeats, but apart from it, so that the random force keeps the numbers it has without the operator and a
        world with the operator stays paired with the same world without. None (the global stream) if the field
        has no generator."""
        g = pi.generator
        if g is None:
            return None
        if self._gen is None:
            self._gen = torch.Generator(device=g.device).manual_seed(g.initial_seed() + 7919)
        return self._gen

    def condition(self, pi, cx: torch.Tensor, doy):
        """(f [B, R, M], c [B, V, 2R + 5]): the members' forecast as the operator's data held it (the anomaly
        without the residual's standing part) and what the network sees of it, as in training."""
        from ncore.stochastic.pifield import season_basis
        B, V = cx.shape[0], self.geo.shape[0]
        sb = season_basis(doy).to(cx)  # [N, 3], N = 1 or B
        f = cx[:, self.rows] - self.standing * (torch.einsum("ns,srv->nrv", sb, self.stand) @ pi.fwd)
        fs, fl = (f * self.part) @ pi.inv, (f * self.big) @ pi.inv  # [B, R, V]
        c = torch.cat([(fs.float() / self.s_s[:, None]).transpose(1, 2), (fl.float() / self.s_l[:, None]).transpose(1, 2),
                       self.geo[None].expand(B, V, 3), sb[:, None, 1:].float().expand(B, V, 2)], -1)
        return f, c

    @torch.no_grad()
    def draw(self, pi, cx: torch.Tensor, doy, z: torch.Tensor | None = None) -> torch.Tensor:
        """The day's increment of the small scales in the Π field's modes [B, P, M], given the members' anomaly
        ``cx`` [B, P, M] at the end of the day: −β f + ε(z | f) on the operator's rows, and the ln pₛ that goes
        with ε. ``z``: the standard normal coefficients [B, P, M] to use (default: the Π field's own, centred over
        the members of an initial state)."""
        B, R = cx.shape[0], len(self.rows)
        f, c = self.condition(pi, cx, doy)
        tie = -self.beta * f
        if self.silent:  # the deterministic part alone; no random number is drawn (``Forecaster.pi_warm_start``)
            out = torch.zeros_like(cx)
            out[:, self.rows] = tie
            if self.lrow is not None and self.lnps_whole:
                zr = torch.linalg.solve_triangular(self.c_rr, tie[..., self.sel].permute(2, 1, 0), upper=False)
                out[:, self.lrow, self.sel] = torch.einsum("mr,mrb->bm", self.c_lr, zr)
            zero = torch.zeros_like(tie)
            self.last = {"f": f, "base": zero, "innovation": zero, "tie": tie, "mean": None, "random": None}
            return out
        self.drawn += 1
        z = pi._z(B, self.stream(pi)) if z is None else z

        def carry(zb):  # base coefficients [B, R, m] → (the base draw, the innovation) in the modes [B, R, M]
            e0 = torch.zeros(B, R, cx.shape[-1], dtype=cx.dtype, device=cx.device)
            e0[..., self.sel] = torch.einsum("mrs,bsm->brm", self.chol, zb)
            x1 = sample(self.net, ((e0 @ pi.inv).float() / self.s_e[:, None]).transpose(1, 2), c, self.steps)
            return e0, ((x1.transpose(1, 2) * self.s_e[:, None]).to(cx.dtype) @ pi.fwd) * self.part

        zb = z[:, self.rows][..., self.sel]
        e0, first = carry(zb)
        mean = rand = None
        if self.mean_draws > 1:  # what the state fixes, and the member's own random part
            J, K = self.mean_draws, self.members
            rest = [carry(-zb)[1]] if self.antithetic else [
                carry(pi._z(B, self.stream(pi))[:, self.rows][..., self.sel])[1] for _ in range(J - 1)]
            mean = (first + sum(rest)) / J
            rand = (first - mean) * (1.0 if self.antithetic else (J / (J - 1)) ** 0.5)
            if self.centre and K > 1 and B % K == 0:
                g = rand.view(B // K, K, *rand.shape[1:])
                rand = ((g - g.mean(1, keepdim=True)) * (K / (K - 1)) ** 0.5).reshape(rand.shape)
            first = mean + rand
        K = self.members
        if not self.common and K > 1 and B % K == 0:  # the members' differences alone (their base draws are centred
            g = first.view(B // K, K, *first.shape[1:])  # and of full variance already: no factor)
            first = (g - g.mean(1, keepdim=True)).reshape(first.shape)
        eps = self.strength * first
        out = torch.zeros_like(cx)
        out[:, self.rows] = tie + eps
        if self.lrow is not None:  # ln pₛ given the rows' innovation (or increment): C_lR C_RR⁻¹ ε + C_ll z_l, per mode
            led = out[:, self.rows] if self.lnps_whole else eps
            zr = torch.linalg.solve_triangular(self.c_rr, led[..., self.sel].permute(2, 1, 0), upper=False)  # [m, R, B]
            out[:, self.lrow, self.sel] = (torch.einsum("mr,mrb->bm", self.c_lr, zr)
                                           + self.strength * self.c_ll * z[:, self.lrow][:, self.sel])
        self.last = {"f": f, "base": e0, "innovation": eps, "tie": tie, "mean": mean, "random": rand}
        return out
