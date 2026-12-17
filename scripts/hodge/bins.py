"""Eigen-bins vs true degree: for each eigenmode of A's Laplacian (the Π field's mode basis), its spectral content in
true spherical-harmonic degree (projection with the cell-area quadrature), level 4."""
import sys, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.trisk import DualMesh
d = DualMesh(SphereMesh.icosahedral(4)); a = d.radius
LA = (d.DIV @ d.GRAD).tocsr()
K = -(sp.diags(d.area_cell) @ LA).toarray(); K = 0.5 * (K + K.T)
sq = np.sqrt(d.area_cell)
mu, U = np.linalg.eigh(K / sq[:, None] / sq[None, :]); mu = np.maximum(mu, 0); mu[0] = 0
modes = U / sq[:, None]          # mode fields on the cells (orthonormal in the area inner product)
nbin = np.round((-1 + np.sqrt(1 + 4 * mu * a * a)) / 2).astype(int)
lat = np.arcsin(np.clip(d.x[:, 2], -1, 1)); lon = np.arctan2(d.x[:, 1], d.x[:, 0])
NT = 49
Y, deg = [], []
for n in range(0, NT + 1):
    for m in range(0, n + 1):
        y = sph_harm_y(n, m, np.pi / 2 - lat, lon) * a  # orthonormal on the sphere of radius a (∫|Y|² dA = 1)
        Y.append(y.real * (np.sqrt(2) if m > 0 else 1)); deg.append(n)
        if m > 0: Y.append(y.imag * np.sqrt(2)); deg.append(n)
Y = np.array(Y).T; deg = np.array(deg)
C = Y.T @ (d.area_cell[:, None] * modes)       # [harmonics, modes]: ∫ Y mode dA
E = np.zeros((NT + 1, modes.shape[1]))
np.add.at(E, deg, C**2)
tot = (d.area_cell[:, None] * modes**2).sum(0)  # = 1
share = E / tot[None]
ntrue = share.argmax(0)
mean_n = (np.arange(NT + 1)[:, None] * share).sum(0) / share.sum(0)
out = {"captured": float(share.sum(0)[nbin <= 30].mean())}
rows = {}
for b in (4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30):
    k = nbin == b
    if k.any():
        rows[b] = {"modes": int(k.sum()), "true_mean": round(float(mean_n[k].mean()), 2),
                   "true_argmax_range": [int(ntrue[k].min()), int(ntrue[k].max())],
                   "share_in_own_bin": round(float(share[np.clip(b, 0, NT), k].mean()), 3)}
        print(b, rows[b], flush=True)
out["bins"] = rows
out["n_modes_bin_le_30"] = int((nbin <= 30).sum())
# a calibrated map n(μ): the true-degree mean of each mode vs its eigenvalue (monotone fit), as a table
order = np.argsort(mu)
out["calib"] = {"mu_a2": (mu[order] * a * a)[::20].round(3).tolist(), "n_true_mean": mean_n[order][::20].round(2).tolist()}
print("modes with bin ≤ 30:", out["n_modes_bin_le_30"], "captured share", out["captured"])
json.dump(out, open("docs/results/hodge/bins.json", "w"), indent=1)
np.savez("docs/results/hodge/bins.npz", mu=mu, nbin=nbin, ntrue=ntrue, mean_n=mean_n, share=share)
