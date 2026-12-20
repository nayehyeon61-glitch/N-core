"""Expression grammar of the equation-discovery experiment: prefix (pre-order AST) token sequences, unit and domain
checks, canonical forms, equivalence up to coefficients, and the PyTorch evaluator on N-core's A cells.

Tokens
  binary   Add Sub Mul Div                  (Div is division; there is no flux divergence on scalars here)
  unary    Neg Exp Log Tanh Sqrt Sq Lap     (Lap = Laplace–Beltrami on A's cells, ``core.lap_cells``)
  leaves   T q omega_p p T0 p0 one c        (c = a free dimensionless coefficient, numbered c1, c2, … in order)

All leaves live on A's cells (scalars), so no grid transfer is needed. Units are exponent vectors over (K, s, Pa, m);
the target G_e(X, c) of the temperature equation has K s⁻¹. ``omega_p`` = ω/p is s⁻¹ (already divided by p).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sympy as sp
import torch

BINARY = ("Add", "Sub", "Mul", "Div")
UNARY = ("Neg", "Exp", "Log", "Tanh", "Sqrt", "Sq", "Lap", "Dl")
LEAVES = ("T", "q", "omega_p", "p", "T0", "p0", "one", "c", "Ta", "D", "cz", "Tz", "Tm", "Z", "Pa")
STATE = ("T", "q", "omega_p", "p", "Ta", "D", "Tz", "Tm", "Z", "Pa")  # the leaves read from the state
VOCAB = BINARY + UNARY + LEAVES
ARITY = {**{t: 2 for t in BINARY}, **{t: 1 for t in UNARY}, **{t: 0 for t in LEAVES}}
# Static gates of the regimes (design.md §62.21): Gl = the land fraction of a cell, Gt = 1 in the tropics and 0 outside
# them (a smooth step). A gate can stand in a term's body, Mul(Gl, ...), is dimensionless and is read from the context
# like a state field. The gates are NOT in LEAVES / VOCAB: the generators (random search, Edit Flow) and the structure
# descriptor of the terms keep their size, and a search for one regime attaches its gate from outside
# (``ncore.discovery.regimes.gated``).
GATES = ("Gl", "Gt")
ARITY.update({t: 0 for t in GATES})
# units over (K, s, Pa, m)
UNIT = {"T": (1, 0, 0, 0), "q": (0, 0, 0, 0), "omega_p": (0, -1, 0, 0), "p": (0, 0, 1, 0), "T0": (1, 0, 0, 0),
        "p0": (0, 0, 1, 0), "one": (0, 0, 0, 0), "c": None, "Ta": (1, 0, 0, 0), "D": (0, -1, 0, 0), "cz": None,
        "Tz": (1, 0, 0, 0), "Tm": (1, 0, 0, 0), "Z": (0, -1, 0, 0), "Pa": (0, 0, 0, 0)}
# c = one free coefficient, cz = one free coefficient per layer (a vertical profile); both carry whatever units the
# term needs (unit None = free), as a rate 1/τ or a diffusivity K would. Inside Exp/Log/Tanh a free coefficient is taken
# to make the argument dimensionless.
FREE = ("c", "cz")
TARGET_UNIT = (1, -1, 0, 0)
CONST = {"T0": 273.15, "p0": 1.0e5, "one": 1.0}
MAX_LEN = 25


@dataclass
class Node:
    tok: str
    kids: tuple = ()


class ParseError(ValueError):
    pass


def parse(tokens: list[str]) -> Node:
    """Pre-order token list → AST (raises ParseError on unknown tokens, missing or extra tokens)."""
    pos = 0

    def rec():
        nonlocal pos
        if pos >= len(tokens):
            raise ParseError("missing operand")
        t = tokens[pos]
        pos += 1
        if t not in ARITY:
            raise ParseError(f"unknown token {t!r}")
        return Node(t, tuple(rec() for _ in range(ARITY[t])))

    if not tokens:
        raise ParseError("empty")
    n = rec()
    if pos != len(tokens):
        raise ParseError("trailing tokens")
    return n


def tokens_of(n: Node) -> list[str]:
    return [n.tok] + [t for k in n.kids for t in tokens_of(k)]


def to_text(n: Node) -> str:
    """Nested call form, e.g. Mul(c, Mul(T, omega_p))."""
    return n.tok if not n.kids else f"{n.tok}({', '.join(to_text(k) for k in n.kids)})"


def from_text(s: str) -> list[str]:
    """Nested call form → pre-order tokens."""
    out, cur = [], ""
    for ch in s:
        if ch in "(),":
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        elif not ch.isspace():
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class UnitError(ValueError):
    pass


def unit(n: Node):
    """Units of the expression, None if a free coefficient sets them; raises UnitError on a clash."""
    if not n.kids:
        return (0, 0, 0, 0) if n.tok in GATES else UNIT[n.tok]
    u = [unit(k) for k in n.kids]
    z = (0, 0, 0, 0)
    t = n.tok
    if t in ("Add", "Sub"):
        if u[0] is None or u[1] is None:
            return u[1] if u[0] is None else u[0]
        if u[0] != u[1]:
            raise UnitError(f"{t} of {u[0]} and {u[1]}")
        return u[0]
    if t in ("Mul", "Div"):
        if u[0] is None or u[1] is None:
            return None
        sgn = 1 if t == "Mul" else -1
        return tuple(a + sgn * b for a, b in zip(*u))
    if t in ("Exp", "Log", "Tanh"):
        if u[0] is not None and u[0] != z:
            raise UnitError(f"{t} of dimensional {u[0]}")
        return z
    if u[0] is None:
        return None
    if t == "Sqrt":
        if any(a % 2 for a in u[0]):
            raise UnitError(f"Sqrt of {u[0]}")
        return tuple(a // 2 for a in u[0])
    if t == "Sq":
        return tuple(2 * a for a in u[0])
    if t == "Lap":
        return u[0][:3] + (u[0][3] - 2,)
    if t in ("Neg", "Dl"):
        return u[0]
    raise UnitError(t)


def n_coef(n: Node, L: int = 1) -> int:
    """Number of coefficient values: 1 per c, L per cz (one per layer)."""
    return sum(1 if t == "c" else L if t == "cz" else 0 for t in tokens_of(n))


def n_ops(n: Node) -> int:
    return sum(1 for t in tokens_of(n) if ARITY[t] > 0)


# ------------------------------------------------------------------ sympy forms
_SYM = {"Ta": sp.Symbol("Ta", real=True), "D": sp.Symbol("D", real=True), "Tz": sp.Symbol("Tz", real=True),
        "Tm": sp.Symbol("Tm", real=True), "Z": sp.Symbol("Z", real=True), "Pa": sp.Symbol("Pa", real=True), "T": sp.Symbol("T", positive=True), "q": sp.Symbol("q", nonnegative=True), "omega_p": sp.Symbol("w", real=True),
        "p": sp.Symbol("p", positive=True), "T0": sp.Float(273.15), "p0": sp.Float(1e5), "one": sp.Integer(1),
        "Gl": sp.Symbol("Gl", nonnegative=True), "Gt": sp.Symbol("Gt", nonnegative=True)}


def to_sympy(n: Node, coefs=None):
    coefs = coefs if coefs is not None else iter(sp.symbols("c1:20", real=True))
    t = n.tok
    if t in FREE:
        return next(coefs)
    if t in _SYM:
        return _SYM[t]
    a = [to_sympy(k, coefs) for k in n.kids]
    f = {"Add": lambda x, y: x + y, "Sub": lambda x, y: x - y, "Mul": lambda x, y: x * y, "Div": lambda x, y: x / y,
         "Neg": lambda x: -x, "Exp": sp.exp, "Log": sp.log, "Tanh": sp.tanh, "Sqrt": sp.sqrt, "Sq": lambda x: x**2,
         "Lap": lambda x: sp.Function("Lap")(x), "Dl": lambda x: sp.Function("Dl")(x)}[t]
    return f(*a)


def canonical(n: Node) -> str:
    """Canonical string up to the names of the coefficients and their constant multiples: the sympy form with each
    coefficient product absorbed (c1·c2 → c, 2c → c) as far as ``sp.simplify`` sees it."""
    e = sp.simplify(sp.expand(to_sympy(n)))
    cs = sorted(e.free_symbols - set(_SYM.values()), key=str)
    # absorb numeric factors and products of coefficients into fresh coefficients, term by term
    terms = sp.Add.make_args(sp.expand(e))
    out = []
    for term in terms:
        coeff, rest = term.as_independent(*[s for s in _SYM.values() if isinstance(s, sp.Symbol)], as_Add=False)
        has_c = bool(coeff.free_symbols & set(cs))
        out.append(("C*" if has_c else f"{float(coeff):.6g}*") + sp.srepr(rest))
    return " + ".join(sorted(out))


# ------------------------------------------------------------------ torch evaluation
def evaluate(n: Node, ctx: dict, coef: torch.Tensor):
    """Value of the expression on the state ``ctx`` (keys T, q, omega_p, p, core) with coefficients ``coef``."""
    L = ctx["T"].shape[-2]
    pos = 0

    def rec(m):
        nonlocal pos
        t = m.tok
        if t == "c":
            pos += 1
            return coef[pos - 1]
        if t == "cz":
            pos += L
            return coef[pos - L:pos][:, None]
        if t in CONST:
            return torch.as_tensor(CONST[t], dtype=ctx["T"].dtype)
        if t in STATE:
            return ctx[t]
        if t in GATES:
            if t not in ctx:
                raise KeyError(f"the context has no gate {t} (ncore.discovery.regimes.gate_fields)")
            return ctx[t]
        a = [rec(k) for k in m.kids]
        if t == "Add":
            return a[0] + a[1]
        if t == "Sub":
            return a[0] - a[1]
        if t == "Mul":
            return a[0] * a[1]
        if t == "Div":
            return a[0] / a[1]
        if t == "Neg":
            return -a[0]
        if t == "Exp":
            return torch.exp(a[0].clamp(max=50.0))
        if t == "Log":
            return torch.log(a[0])
        if t == "Tanh":
            return torch.tanh(a[0])
        if t == "Sqrt":
            return torch.sqrt(a[0])
        if t == "Sq":
            return a[0] * a[0]
        if t == "Lap":
            x = a[0] * torch.ones_like(ctx["T"])
            return ctx["core"].lap_cells(x)
        if t == "Dl":
            return ctx["core"].dlam(a[0] * torch.ones_like(ctx["T"]))
        raise ValueError(t)

    out = rec(n)
    return out * torch.ones_like(ctx["T"]) if out.dim() == 0 else out


def domain_check(n: Node, ctxs: list[dict], coef=None) -> str | None:
    """None if the expression is finite on the sample states with unit coefficients (or ``coef``); else the reason:
    log of a non-positive value, a near-zero denominator, sqrt of a negative value or a non-finite value."""
    k = n_coef(n, ctxs[0]["T"].shape[-2])
    coef = torch.ones(k, dtype=torch.float64) if coef is None else coef

    def walk(m, ctx):
        if m.tok == "Div":
            d = evaluate(m.kids[1], ctx, coef[_offset(n, m.kids[1], ctx):])
            med = d.abs().median()
            if not torch.isfinite(med) or float(d.abs().min()) <= 1e-6 * max(float(med), 1e-300):
                return "near-zero denominator"
        if m.tok == "Log":
            if float(evaluate(m.kids[0], ctx, coef[_offset(n, m.kids[0], ctx):]).min()) <= 0:
                return "log of non-positive"
        if m.tok == "Sqrt":
            if float(evaluate(m.kids[0], ctx, coef[_offset(n, m.kids[0], ctx):]).min()) < 0:
                return "sqrt of negative"
        for c in m.kids:
            r = walk(c, ctx)
            if r:
                return r
        return None

    for ctx in ctxs:
        r = walk(n, ctx)
        if r:
            return r
        if not torch.isfinite(evaluate(n, ctx, coef)).all():
            return "non-finite"
    return None


def _offset(root: Node, sub: Node, ctx: dict) -> int:
    """Index of the first coefficient of ``sub`` in the pre-order numbering of ``root``."""
    cnt = 0
    L = ctx["T"].shape[-2]

    def rec(m):
        nonlocal cnt
        if m is sub:
            return True
        if m.tok in FREE:
            cnt += 1 if m.tok == "c" else L
        return any(rec(k) for k in m.kids)

    rec(root)
    return cnt


def zero_operator(n: Node) -> bool:
    """True when Dl or Lap acts on a subtree without state variables (identically zero; only rounding noise left)."""
    if n.tok in ("Dl", "Lap") and not any(t in STATE for t in tokens_of(n.kids[0])):
        return True
    return any(zero_operator(k) for k in n.kids)


def check(tokens: list[str], ctxs: list[dict] | None = None) -> tuple[Node | None, str | None]:
    """(AST, None) for a valid candidate, else (AST or None, reason)."""
    if len(tokens) > MAX_LEN:
        return None, "too long"
    try:
        n = parse(tokens)
    except ParseError as e:
        return None, f"syntax: {e}"
    try:
        u = unit(n)
    except UnitError as e:
        return n, f"units: {e}"
    if u is not None and u != TARGET_UNIT:
        return n, f"units: result {u} not K/s"
    if zero_operator(n):
        return n, "zero: a derivative of a constant"
    if n_coef(n) == 0:
        return n, "no coefficient"
    if n_coef(n) > 4:
        return n, "too many coefficients"
    if ctxs:
        r = domain_check(n, ctxs)
        if r:
            return n, f"domain: {r}"
    return n, None


def fit_coefficients(n: Node, ctxs: list[dict], target: list[torch.Tensor], weights: list[torch.Tensor] | None = None,
                     iters: int = 200, post=None):
    """Weighted least-squares coefficients of ``n`` to ``target`` on states. Exact (linear solve) when the expression
    is linear in its coefficients (checked numerically), else LBFGS. ``post``: a linear map applied to the prediction
    before comparing (e.g. a band-limiting projection). Returns (coef, SSE / SS of the target)."""
    post = post or (lambda x: x)  # noqa: E731
    L = ctxs[0]["T"].shape[-2]
    k = n_coef(n, L)
    w = weights or [torch.ones_like(t) for t in target]
    ss = sum(float((wi * t**2).sum()) for wi, t in zip(w, target))

    def loss_of(c):
        return sum(((wi * (post(evaluate(n, x, c)) - t) ** 2).sum()) for x, t, wi in zip(ctxs, target, w)) / ss

    with torch.no_grad():
        f0 = [evaluate(n, x, torch.zeros(k, dtype=torch.float64)) for x in ctxs]
        lin = all(float(f.abs().max()) == 0 for f in f0)
        if lin:
            eye = torch.eye(k, dtype=torch.float64)
            basis = [torch.stack([post(evaluate(n, x, eye[i])) for i in range(k)], -1) for x in ctxs]  # [..., k]
            r = torch.randn(k, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
            for x, bx in zip(ctxs[:1], basis[:1]):
                fr = post(evaluate(n, x, r))
                lin = bool(torch.allclose(fr, bx @ r, rtol=1e-6, atol=1e-12 * float(fr.abs().max() + 1e-300)))
        if lin and all(torch.isfinite(bx).all() for bx in basis):
            A = sum((bx * wi[..., None]).reshape(-1, k).T @ bx.reshape(-1, k) for bx, wi in zip(basis, w))
            y = sum((bx * (wi * t)[..., None]).reshape(-1, k).sum(0) for bx, t, wi in zip(basis, target, w))
            c = torch.linalg.lstsq(A + 1e-12 * torch.eye(k, dtype=A.dtype) * A.diagonal().abs().max(), y[:, None]).solution[:, 0]
            v = float(loss_of(c))
            return c, (v if np.isfinite(v) else float("inf"))
    c = torch.ones(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([c], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_of(c)
        if not torch.isfinite(loss):
            loss = torch.tensor(1e6, dtype=torch.float64, requires_grad=True)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:  # noqa: BLE001
        pass
    with torch.no_grad():
        v = float(loss_of(c))
    return c.detach(), (v if np.isfinite(v) else float("inf"))


def linear_basis(n: Node, ctxs: list[dict]):
    """[N, k] columns ∂f/∂c_i (each normalised) if f is linear in its coefficients, else None."""
    L = ctxs[0]["T"].shape[-2]
    k = n_coef(n, L)
    with torch.no_grad():
        if any(float(evaluate(n, x, torch.zeros(k, dtype=torch.float64)).abs().max()) != 0 for x in ctxs):
            return None
        eye = torch.eye(k, dtype=torch.float64)
        B = torch.stack([torch.cat([evaluate(n, x, eye[i]).flatten() for x in ctxs]) for i in range(k)], -1)
        r = torch.linspace(0.3, 1.7, k, dtype=torch.float64)
        f = torch.cat([evaluate(n, x, r).flatten() for x in ctxs])
        if not torch.allclose(f, B @ r, rtol=1e-6, atol=1e-12 * float(f.abs().max() + 1e-300)):
            return None
    nrm = B.norm(dim=0)
    return B[:, nrm > 0] / nrm[nrm > 0]


def equivalent(a: Node, b: Node, ctxs: list[dict], tol: float = 1e-6) -> bool:
    """a ≡ b up to coefficients. Linear in their coefficients: the same span of basis functions (scale-free rank test,
    so a tiny extra term such as q·ω next to T·ω still counts as different). Otherwise each fits the other with free
    coefficients to relative residual < tol."""
    Ba, Bb = linear_basis(a, ctxs), linear_basis(b, ctxs)
    if Ba is not None and Bb is not None:
        def rank(M):
            sv = torch.linalg.svdvals(M)
            return int((sv > 1e-8 * sv[0]).sum()) if len(sv) else 0
        ra, rb = rank(Ba), rank(Bb)
        return ra == rb == rank(torch.cat([Ba, Bb], 1))
    with torch.no_grad():
        L = ctxs[0]["T"].shape[-2]
        # distinct generic coefficients (equal ones can cancel, e.g. c₁ω − c₂ω at c₁ = c₂)
        gen = lambda k: torch.linspace(0.37, 1.91, max(k, 1), dtype=torch.float64)[:k]  # noqa: E731
        ta = [evaluate(a, x, gen(n_coef(a, L))) for x in ctxs]
        tb = [evaluate(b, x, gen(n_coef(b, L))) for x in ctxs]
    _, r1 = fit_coefficients(b, ctxs, ta)
    if not (r1 < tol):
        return False
    _, r2 = fit_coefficients(a, ctxs, tb)
    return r2 < tol and math.isfinite(r2)


def random_expr(rng: np.random.Generator, max_depth: int = 4, p_leaf: float = 0.35) -> list[str]:
    """A random pre-order token sequence (not necessarily valid in units)."""
    def rec(d):
        if d >= max_depth or (d > 0 and rng.random() < p_leaf):
            return [str(rng.choice(LEAVES))]
        if rng.random() < 0.6:
            return [str(rng.choice(BINARY))] + rec(d + 1) + rec(d + 1)
        return [str(rng.choice(UNARY))] + rec(d + 1)
    return rec(0)


_BASE = {"T": (1, 0, 0, 0), "omega_p": (0, -1, 0, 0), "p": (0, 0, 1, 0)}
_LEAF_OF = {}
for _t, _u in UNIT.items():
    if _t != "c":
        _LEAF_OF.setdefault(_u, []).append(_t)


def _leaf_product(rng, u: tuple) -> list[str]:
    """A product / quotient of leaves with units u (K, s, Pa only)."""
    num, den = [], []
    for name, b in (("T", 0), ("omega_p", 1), ("p", 2)):
        e = u[b] if name != "omega_p" else -u[1]
        pick = {"T": ["T", "T0"], "omega_p": ["omega_p"], "p": ["p", "p0"]}[name]
        (num if e > 0 else den).extend(str(rng.choice(pick)) for _ in range(abs(e)))
    if not num:
        num = ["one"]

    def prod(xs):
        return xs if len(xs) == 1 else ["Mul", xs[0]] + prod(xs[1:])
    return prod(num) if not den else ["Div"] + prod(num) + prod(den)


def typed_expr(rng: np.random.Generator, u: tuple, depth: int = 0, max_depth: int = 4) -> list[str]:
    """A random pre-order token sequence with units ``u`` (type-directed; always unit-consistent)."""
    z = (0, 0, 0, 0)
    leaves = _LEAF_OF.get(u, []) + (["c", "c", "one", "q"] if u == z else [])
    if depth >= max_depth or (depth > 0 and leaves and rng.random() < 0.3 + 0.15 * depth):
        if leaves:
            return [str(rng.choice(leaves))]
        return _leaf_product(rng, u)
    opts = ["mul", "mul", "add", "neg", "div", "c", "dl"]  # dl: the zonal rotation keeps the units
    if u == z:
        opts += ["fn", "fn", "ratio"]
    if all(a % 2 == 0 for a in u) and u != z:
        opts.append("sq")
    k = str(rng.choice(opts))
    sub = lambda v: typed_expr(rng, v, depth + 1, max_depth)  # noqa: E731
    if k == "c":
        return ["Mul", "c"] + sub(u)
    if k == "mul":
        b = list(_BASE.values())[int(rng.integers(3))] if rng.random() < 0.8 else z
        return ["Mul"] + sub(b) + sub(tuple(x - y for x, y in zip(u, b)))
    if k == "div":
        b = list(_BASE.values())[int(rng.integers(3))]
        return ["Div"] + sub(tuple(x + y for x, y in zip(u, b))) + sub(b)
    if k == "add":
        return [str(rng.choice(["Add", "Sub"]))] + sub(u) + sub(u)
    if k == "neg":
        return ["Neg"] + sub(u)
    if k == "dl":
        return ["Dl"] + sub(u)
    if k == "sq":
        return ["Sq"] + sub(tuple(x // 2 for x in u))
    if k == "fn":
        return [str(rng.choice(["Exp", "Log", "Tanh"]))] + sub(z)
    b = list(_BASE.values())[int(rng.integers(3))]  # ratio of two quantities of one unit
    return ["Div"] + sub(b) + sub(b)


class LapOp:
    """The A-cell Laplacian and ∂/∂λ as saved matrices (x @ M), standing in for the core in ``ctx["core"]``."""

    def __init__(self, M: torch.Tensor, dlam: torch.Tensor | None = None):
        self.M, self.Dl = M, dlam

    @staticmethod
    def _apply(M, x):
        sh = x.shape
        return torch.sparse.mm(M.t(), x.reshape(-1, sh[-1]).T).T.reshape(sh) if M.is_sparse else x @ M

    def lap_cells(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply(self.M, x)

    def dlam(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply(self.Dl, x)


def numpy_ctx(ctx: dict) -> dict:
    return {k: (v.detach().double() if torch.is_tensor(v) else v) for k, v in ctx.items()}
