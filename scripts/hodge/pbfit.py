import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from inst import HodgeSW, gains
from ncore.manifold.mesh import SphereMesh
coef = [1.366, 5.052, -9.361, 2.943]
T = np.array(json.load(open("docs/results/hodge/pfit_l4_K2.json"))["table"]); xn = dict(zip(T[:, 0].astype(int), T[:, 1]))
m = HodgeSW(SphereMesh.icosahedral(4), coef, [])
g = gains(m, ns=range(8, 31, 2))
ns = np.array([n for (c, n) in g if c == "advect"]); a = np.array([g[("advect", n)] for n in ns]); x = np.array([xn[n] for n in ns])
sel = ns <= 26
tgt = 1 / a; xs = np.linspace(0, 1, 401)
def p(c, x): return 1 + sum(ck * x ** (k + 1) for k, ck in enumerate(c))
for K in (1, 2, 3):
    def loss(c):
        r = (p(c, x[sel]) - tgt[sel]) / tgt[sel]; pv = p(c, xs)
        return float((r**2).sum() + 1e3 * ((np.clip(0.3 - pv, 0, None) ** 2).sum() + (np.clip(pv - 1.0, 0, None) ** 2).sum()))
    b = min((minimize(loss, np.random.default_rng(s).normal(0, 1, K) if s else np.zeros(K), method="Nelder-Mead",
                      options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-15}) for s in range(4)), key=lambda r: r.fun)
    print(K, np.round(b.x, 4).tolist(), "fit rel err max %.4f" % np.abs(p(b.x, x[sel]) / tgt[sel] - 1).max(), "p range %.3f..%.3f" % (p(b.x, xs).min(), p(b.x, xs).max()))
