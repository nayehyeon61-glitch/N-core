"""Kalman graph of the noise between possible worlds, and the manifold dW that spreads them.

Ported from graph-tc-learning (branch claude/project-thread-p41pj5, commit a024d69): ``gtc/kalman.py``
(NoiseKalman, innovation_nll), ``gtc/vnet.py`` (WorldLevels: spherical-harmonic levels of a lat-lon field) and
``gtc/blend.py`` (error covariance, BLUE weights, blend). The filter is unchanged; read the docstrings below and
``docs/design.md`` section 12 for how N-core uses it.

Notation of Asch, Bocquet and Nodet, Data Assimilation (2016), sections 3.2.5 (BLUE) and 3.4 (Kalman filter). For
one channel the filter's state is the error vector of the K worlds, e = (w^1 - x^t, ..., w^K - x^t), with covariance
P (K x K). Every day

    forecast   P^f = A P^a A^T + Q        A = diag(a_k) error growth of world k, Q the worlds' model noise
    BLUE       s = (P^f + r I)^-1 1 (non-negative, sum 1),   y = sum_k s_k w^k   the predicted world
    analysis   x^k = w^k + g_k (y - w^k),  P^a = C P^f C^T,  C = (I - G) + G 1 s^T

In N-core the worlds are the deterministic hybrid, the pure Riemannian core, members of the stochastic core
dS = [Dyn + Phys] dt + Sigma dW driven by the Q-Wiener process on the mesh (ncore.stochastic), and climatology.
The dW members are what makes the Itô term do work in a forecast: their spread is the part of Q that the core
itself generates, the BLUE averages it out where it is noise, and the analysis step (the "cover") lets every world
go on from the filtered state. Sigma is calibrated with the same Gaussian likelihood the filter uses for its noise
(``member_nll``): the truth must look like one more member.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseKalman(nn.Module):
    def __init__(self, cores: int, channels: int, p0: float = 0.01, q0: float = 1.0, rho: float = 0.9,
                 floor: float = 1e-3, ridge: float = 0.05, spread: torch.Tensor = None,
                 reads: torch.Tensor = None):
        super().__init__()
        self.K, self.floor, self.ridge = cores, floor, ridge
        inv_softplus = lambda v: math.log(math.expm1(v))  # noqa: E731
        self.p0 = nn.Parameter(torch.full((channels,), inv_softplus(p0)))
        self.growth = nn.Parameter(torch.full((channels, cores), inv_softplus(1.0)))
        lam, U = torch.linalg.eigh(q0 * (rho * torch.ones(cores, cores) + (1 - rho) * torch.eye(cores)))
        self.noise = nn.Parameter(((U * lam.log()) @ U.T).expand(channels, cores, cores).clone())  # log Q
        self.gain = nn.Parameter(torch.zeros(channels, cores))
        # (channels,): variance of the noise mixed into the worlds, relative to their mean error variance
        self.register_buffer("spread", torch.zeros(channels) if spread is None else spread.float(), persistent=False)
        # (K, K) bool: core k reads the world of core l (gtc/corenet.py); None: every core reads every core
        self.register_buffer("reads", reads, persistent=False)

    def weights(self, P: torch.Tensor) -> torch.Tensor:
        """The (ridged, non-negative) BLUE weights s (..., K) of the worlds with error covariance P (..., K, K)."""
        r = self.ridge * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        z = torch.linalg.solve(P + r * torch.eye(self.K, device=P.device), torch.ones_like(P[..., :1]))[..., 0]
        z = z.clamp_min(0.0)
        return z / z.sum(-1, keepdim=True)

    def local_weights(self, P: torch.Tensor) -> torch.Tensor:
        """(..., K, K): row k = the same BLUE weights over the worlds core k reads only, zero for the others."""
        m = self.reads.to(P.dtype)
        eye = torch.eye(self.K, device=P.device)
        Pk = P[..., None, :, :] * (m[:, :, None] * m[:, None, :]) + torch.diag_embed(1 - m)  # unread worlds cut off
        r = self.ridge * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None, None]
        z = torch.linalg.solve(Pk + r * eye, m[..., None])[..., 0].clamp_min(0.0) * m
        return z / z.sum(-1, keepdim=True)

    def schedule(self, steps: int, noise: bool = False):
        """(P^f (steps, C, K, K), s (steps, C, K), coupling C of the worlds (steps, C, K, K), v (steps, C),
        r (steps, C)): r[d] is the variance of the noise mixed into the worlds after the analysis of day d + 1
        (zero unless ``noise``: a forecast without the noise does not count it)."""
        eye = torch.eye(self.K, device=self.p0.device)
        a, g = F.softplus(self.growth), torch.sigmoid(self.gain)[:, :, None]
        Q = torch.linalg.matrix_exp(0.5 * (self.noise + self.noise.mT)) + self.floor * eye
        P = F.softplus(self.p0)[:, None, None] * torch.ones_like(eye)
        Pf, S, Cw, V, R = [], [], [], [], []
        for _ in range(steps):
            P = a[:, :, None] * P * a[:, None, :] + Q
            s = self.weights(P)
            Pf.append(P)
            S.append(s)
            V.append(torch.einsum("ck,ckl,cl->c", s, P, s))
            W = s[:, None, :] if self.reads is None else self.local_weights(P)  # what every core assimilates
            Cw.append((1 - g) * eye + g * W.detach())  # what moves the worlds
            C = (1 - g) * eye + g * W
            P = C @ P @ C.mT
            R.append(self.spread * noise * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1))
            P = P + R[-1][:, None, None] * eye
        return torch.stack(Pf), torch.stack(S), torch.stack(Cw), torch.stack(V), torch.stack(R)


def innovation_nll(Pf: torch.Tensor, err: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood, per world, of the worlds' errors under N(0, P^f).

    Pf (D, C, K, K); err (B, D, K, C, H, W) = (world - truth) in the filter's units; w area weights (H, 1) with
    mean 1. The errors are data here (no gradient to the cores): only the noise model learns from this term."""
    B, D, K, C, H, W = err.shape
    E = torch.einsum("bdkchw,bdlchw->dckl", err * w, err).detach() / (B * H * W)
    chol = torch.linalg.cholesky(Pf)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    trace = torch.diagonal(torch.cholesky_solve(E, chol), dim1=-2, dim2=-1).sum(-1)
    return 0.5 * (logdet + trace).mean() / K


# ---------------------------------------------------------------- levels of the worlds (gtc/vnet.py)

def cell_area(sin_lat: np.ndarray, cos_lat: np.ndarray) -> np.ndarray:
    """(H,) the area of every latitude row's cells: sin(upper edge) - sin(lower edge), the edges halfway to the next
    row and at most the pole. On a grid without the poles (5.625 deg: rows at +-87.1875) this is cos(lat) x a
    constant, the weights of the scores; a grid with the pole rows (1.5 deg, 121 rows) gets a small positive weight
    there instead of cos(90 deg) = 0, which the projections divide by."""
    lat = np.arctan2(sin_lat, cos_lat)
    half = 0.5 * np.median(np.abs(np.diff(lat)))
    return np.sin(np.minimum(lat + half, np.pi / 2)) - np.sin(np.maximum(lat - half, -np.pi / 2))


class WorldLevels(nn.Module):
    """The levels of the V on a latitude-longitude grid with latitudes ``sin_lat``, ``cos_lat`` (H,)."""

    def __init__(self, sin_lat: torch.Tensor, cos_lat: torch.Tensor, levels: int):
        super().__init__()
        mu, c = sin_lat.double().numpy(), cos_lat.double().numpy()
        H = len(mu)
        wgt = cell_area(mu, c)
        wgt = wgt / wgt.sum()
        # 32 latitudes: 10, 5, 2;  121 latitudes (1.5 deg with the poles): 40, 20, 10
        self.T = [((2 * H - 1) // 3) >> j for j in range(1, levels + 1)]
        for j, T in enumerate(self.T):
            # zonal wavenumber m: the harmonics of total wavenumber <= T span cos^m(lat) x polynomials of degree
            # <= T - m in sin(lat); P[m] projects a latitude profile on them, orthogonally under the area weights
            P = np.zeros((T + 1, H, H))
            for m in range(T + 1):
                q = np.linalg.qr(np.sqrt(wgt)[:, None] * c[:, None] ** m * np.polynomial.legendre.legvander(mu, T - m))[0]
                P[m] = (q / np.sqrt(wgt)[:, None]) @ (q * np.sqrt(wgt)[:, None]).T
            self.register_buffer(f"proj{j}", torch.as_tensor(P, dtype=torch.float32), persistent=False)
        self.register_buffer("area", torch.as_tensor(wgt / wgt.mean(), dtype=torch.float32)[:, None], persistent=False)

    def lowpass(self, x: torch.Tensor, j: int) -> torch.Tensor:
        """The world x (..., H, W) at the resolution of reduction j + 1 (total wavenumber <= T[j]), on the grid."""
        P = getattr(self, f"proj{j}")
        X = torch.fft.rfft(x, dim=-1)[..., :P.shape[0]]  # (..., H, T + 1): zonal wavenumbers 0..T
        X = torch.einsum("mij,...jm->...im", P.to(X.dtype), X)
        return torch.fft.irfft(X, n=x.shape[-1], dim=-1)

    def bands(self, x: torch.Tensor) -> torch.Tensor:
        """(..., C, H, W) -> (..., levels + 1, C, H, W): the levels of the V, the grid's detail first, the
        low-resolution world last. They add up to x and are orthogonal in the area-weighted mean square."""
        lo = [x] + [self.lowpass(x, j) for j in range(len(self.T))]
        return torch.stack([a - b for a, b in zip(lo, lo[1:])] + [lo[-1]], -4)

    def noise(self, shape, device=None) -> torch.Tensor:
        """A random low-resolution world (..., H, W): every harmonic of the bottom level with the same variance,
        area-mean variance 1. Without levels: white noise on the grid points."""
        z = torch.randn(*shape, device=device)
        if not self.T:
            return z
        T, (H, W) = self.T[-1], shape[-2:]
        return self.lowpass(z / self.area.sqrt(), len(self.T) - 1) * (H * W / (T + 1) ** 2) ** 0.5


# ---------------------------------------------------------------- blend (gtc/blend.py)

def error_covariance(worlds, truth, levels: WorldLevels, w: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """(L, J, C, K, K): the area-weighted covariance of the errors of K worlds, per lead, V level and channel.
    worlds: K arrays (N, L, C, H, W) (numpy, may be memory maps); truth the same shape; w (H, 1) of mean 1."""
    N, L, C, H, W = truth.shape
    K, J = len(worlds), len(levels.T) + 1
    P = torch.zeros(L, J, C, K, K, dtype=torch.float64)
    for i in range(0, N, chunk):
        tr = torch.from_numpy(np.array(truth[i:i + chunk]))
        b = levels.bands(torch.stack([torch.from_numpy(np.array(f[i:i + chunk])) - tr for f in worlds]))
        P += torch.einsum("kaljchw,qaljchw->ljckq", b * w, b).double()  # b (K, n, L, J, C, H, W)
    return P / (N * H * W)


def blue_weights(P: torch.Tensor, ridge: float = 0.05) -> torch.Tensor:
    """(..., K): the Kalman graph's weights (ridged, non-negative, sum 1) for the error covariance P (..., K, K);
    a channel without error (a forcing) gets equal weights."""
    K = P.shape[-1]
    dead = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1) <= 0
    P = torch.where(dead[..., None, None], torch.eye(K, dtype=P.dtype), P)
    f = NoiseKalman(K, 1, ridge=ridge)
    return f.weights(P)


def blend(worlds, S: torch.Tensor, levels: WorldLevels) -> torch.Tensor:
    """(n, L, C, H, W): sum over the levels j and the worlds k of S[l, j, c, k] x level j of world k.
    worlds: K tensors (n, L, C, H, W); S (L, J, C, K)."""
    b = levels.bands(torch.stack(list(worlds)))  # (K, n, L, J, C, H, W)
    return torch.einsum("ljck,knljchw->nlchw", S.to(b.dtype), b)


def member_nll(members: torch.Tensor, truth: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood of the truth under the dW ensemble, per lead and channel.

    members (M, N, D, C, H, W), truth (N, D, C, H, W), w (H, 1) area weights of mean 1. The ensemble's variance
    sigma^2 (1 + 1/M) is the predictive variance of a new draw around the member mean; the NLL is smallest when it
    equals the squared error of the mean, i.e. when the truth is statistically one more member. Returns
    (nll (D, C), error variance of the mean (D, C), spread variance (D, C)), all area-weighted means."""
    M = members.shape[0]
    mean = members.mean(0)
    err2 = (((mean - truth) ** 2) * w).mean(dim=(0, -2, -1))
    spread2 = ((members.var(0, unbiased=True)) * w).mean(dim=(0, -2, -1)) * (1 + 1 / M)
    nll = 0.5 * (torch.log(spread2) + err2 / spread2)
    return nll, err2, spread2
