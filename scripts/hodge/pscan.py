import json, numpy as np, sys
from scipy.optimize import minimize
r = json.load(open("docs/results/hodge/pfit_l4_K2.json")); T = np.array(r["table"]); n_, x_, gl_, gb_ = T.T
tgt = np.sqrt(gl_ / gb_); xs = np.linspace(0, 1, 401)
def p(c, x): return 1 + sum(ck * x ** (k + 1) for k, ck in enumerate(c))
for nfit in (24, 30):
  for K in (2, 3, 4, 5):
    for pmax in (1.5, 2.0, 3.0):
        sel = n_ <= nfit
        def loss(c):
            rr = (p(c, x_[sel]) - tgt[sel]) / tgt[sel]; pv = p(c, xs)
            return float((rr**2).sum() + 1e3 * ((np.clip(1 - pv, 0, None) ** 2).sum() + (np.clip(pv - pmax, 0, None) ** 2).sum()))
        best = None
        for s in range(6):
            c0 = np.random.default_rng(s).normal(0, 2, K) if s else np.zeros(K)
            b = minimize(loss, c0, method="Nelder-Mead", options={"maxiter": 40000, "xatol": 1e-10, "fatol": 1e-15})
            if best is None or b.fun < best.fun: best = b
        c = best.x; om = p(c, x_) ** 2 * gb_ / gl_
        print(nfit, K, pmax, "max|ω−1| n≤nfit %.4f" % np.abs(om[sel] - 1).max(), "n≤12 %.4f" % np.abs(om[n_ <= 12] - 1).max(),
              "p[0,1] %.3f..%.3f" % (p(c, xs).min(), p(c, xs).max()), np.round(c, 3))
