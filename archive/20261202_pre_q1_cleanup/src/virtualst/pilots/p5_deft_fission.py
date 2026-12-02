"""DEFT quadrature and count-fission response shrinkage for the P0 probe."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

from functools import lru_cache

import numpy as np

from virtualst.pilots.p4_poststrat_count import validate_folds

CPM = 10_000
FISSION_SEEDS = (4201, 4202, 4203, 4204, 4205)


@lru_cache(maxsize=4)
def quadrature(order):
    """Composite Gauss–Legendre nodes in log u, absorbing the du/u measure."""
    node, weight = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(-44, 4, 25)
    u = np.exp(((edges[:-1] + edges[1:])[:, None] / 2 + node).ravel())
    return (-np.expm1(-u), np.exp(-u) * -np.expm1(-CPM * u),
            np.tile(weight, len(edges) - 1))


def deft_readout(ell, proportion, size, order=8):
    """Expected library-normalized log count and its analytic log-depth derivative.

    Channels are independent NB with fixed sizes. The last channel is other.
    Since the test function vanishes when the library is zero, using max(L, 1)
    gives the same integral as using L on positive-library events only.
    """
    p, phi = np.asarray(proportion, float), np.asarray(size, float)
    if (p.ndim != 1 or phi.shape != p.shape or len(p) < 2 or np.any(p < 0)
            or not np.isclose(p.sum(), 1) or np.any(phi <= 0)):
        raise ValueError("Expected nonnegative proportions summing to one and positive NB sizes")
    ell = np.asarray(ell, dtype=float)
    mean = np.exp(ell[..., None, None]) * p
    shape = (1,) * ell.ndim + (-1, 1)
    q, dq, w = quadrature(order)
    m = mean * q.reshape(shape)
    dm = mean * dq.reshape(shape)
    den = 1 + m / phi
    inv_phi = np.divide(1., phi)
    # Stable Poisson limit when size is infinite.
    log_g = -np.divide(np.log1p(m * inv_phi), inv_phi, out=m.copy(), where=inv_phi > 0)
    d_log_g = -m / den
    z = dm[..., :-1] / den[..., :-1]
    log_ratio = -np.divide(np.log1p(z * inv_phi[:-1]), inv_phi[:-1], out=z.copy(),
                           where=inv_phi[:-1] > 0)
    d_log_ratio = -z / (den[..., :-1] + dm[..., :-1] * inv_phi[:-1])
    pgf = np.exp(log_g.sum(axis=-1))
    gap = -np.expm1(log_ratio)
    derivative = gap * d_log_g.sum(axis=-1)[..., None] - np.exp(log_ratio) * d_log_ratio
    weight = pgf * w
    return ((weight[..., None] * gap).sum(axis=-2),
            (weight[..., None] * derivative).sum(axis=-2))


def full_library_split(counts, library, rng):
    """Thin all supplied channels plus their native-library complement."""
    y, lib = np.asarray(counts), np.asarray(library)
    if y.dtype.kind not in 'iu' or lib.dtype.kind not in 'iu':
        raise ValueError("Fission requires native integer counts and library sizes")
    other = lib - y.sum(axis=1, dtype=np.int64)
    if np.any(other < 0) or np.any(y < 0):
        raise ValueError("Invalid full library for fission")
    a = rng.binomial(y, .5)
    la = a.sum(axis=1) + rng.binomial(other, .5)
    return a, la, y - a, lib - la


def native_panel_splits(counts, panel_columns, seeds):
    """Thin the complete native table before extracting any panel or other channel."""
    row, col = np.nonzero(counts)
    values = counts[row, col]
    inverse = np.full(counts.shape[1], -1, dtype=int)
    inverse[panel_columns] = np.arange(len(panel_columns))
    panel_col = inverse[col]
    panel = panel_col >= 0
    r, c = row[panel], panel_col[panel]
    y = counts[:, panel_columns]
    library = counts.sum(axis=1, dtype=np.int64)
    for seed in seeds:
        half = np.random.default_rng(seed).binomial(values, .5)
        la = np.bincount(row, weights=half, minlength=len(y)).astype(np.int64)
        a = np.zeros(y.shape, dtype=y.dtype)
        a[r, c] = half[panel]
        yield a, la, y - a, library - la


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
                     where=np.asarray(b) > 0)


def fission_moments(left, right):
    """Return the sufficient moments per response after within-slide centering."""
    a, b = center(np.asarray(left, float)), center(np.asarray(right, float))
    return (np.mean((a + b) / 2, axis=0), np.mean(a * b, axis=(0, 1)),
            np.mean((a - b)**2, axis=(0, 1)) / 2)


def latent_scores(prediction, moments):
    """Estimate risk and signal moments for E[half-depth target | intensity]."""
    avg, signal, noise = moments
    p = center(np.asarray(prediction, float))
    pvar = np.mean(p**2, axis=0)
    cross = np.mean(p * avg, axis=0)
    risk = pvar - 2 * cross + signal
    return dict(risk=risk, signal=signal, noise=noise, predicted_variance=pvar, covariance=cross)


def latent_ratios(moments):
    r, s, n, v, c = (moments[k] for k in ('risk', 'signal', 'noise', 'predicted_variance', 'covariance'))
    reliability = divide(s, s + n)
    return dict(feve=1 - divide(r, s), r_disatt=divide(c, np.sqrt(v * np.maximum(s, 0))),
                ceiling=np.sqrt(np.where(s > 0, reliability, np.nan)))


def gd_gains(singular_values, shape, sigma=1.):
    """Known-noise rectangular Gavish–Donoho Frobenius shrinkage in gain form."""
    s = np.asarray(singular_values, dtype=float)
    if sigma < 0:
        raise ValueError("Noise SD must be nonnegative")
    if sigma == 0:
        return np.ones_like(s)
    beta = min(shape) / max(shape)
    y = s / (np.sqrt(max(shape)) * sigma)
    keep = y > 1 + np.sqrt(beta)
    gain = np.zeros_like(y)
    y2 = y[keep]**2
    gain[keep] = np.sqrt(np.maximum((y2 - 1 - beta)**2 - 4 * beta, 0)) / y2
    return gain


def gd_basis(projected, noise):
    """Whiten response noise and obtain the right singular basis for RRR."""
    scale = np.sqrt(np.maximum(noise, 1e-8))
    z = projected / scale
    eig, axis = np.linalg.eigh(z.T @ z)
    axis = axis[:, ::-1]
    s = np.sqrt(np.maximum(eig[::-1], 0))
    return axis / scale[:, None], axis.T * scale, gd_gains(s, z.shape), s


def symmetric_root(gram):
    """Regularize inversion at 1e-7 of the largest covariance eigenvalue."""
    eig, axis = np.linalg.eigh((gram + gram.T) / 2)
    scale = np.sqrt(np.maximum(eig, max(eig[-1] * 1e-7, 1e-12)))
    return (axis * scale) @ axis.T, (axis / scale) @ axis.T


def cw_basis(truth_gram, fitted_gram, truth_fitted):
    """Canonical response coordinates of the C&W-ridge construction."""
    root, whitening = symmetric_root(truth_gram)
    _, fitted_whitening = symmetric_root(fitted_gram)
    cross = whitening @ truth_fitted @ fitted_whitening
    c2, axis = np.linalg.eigh(cross @ cross.T)
    axis = axis[:, ::-1]
    return whitening @ axis, axis.T @ root, np.clip(c2[::-1], 0, 1)


def cw_gains(c2, leverage):
    """Positive-part C&W-GCV weights, with leverage supplied by grouped CV."""
    if not 0 <= leverage < 1:
        raise ValueError("C&W leverage must be in [0, 1)")
    if leverage == 0:
        return np.ones_like(c2)
    return np.maximum((1 - leverage) * (c2 - leverage) /
                      ((1 - leverage)**2 * c2 + leverage**2 * (1 - c2)), 0)


class WithinDesign:
    """Shared standardized Ridge sufficient statistics for all T2 heads."""

    def __init__(self, features, blocks):
        x = np.concatenate(features)
        y = np.concatenate(blocks).astype(np.float32, copy=False)
        n = len(x)
        self.mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = x.std(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.where(sd > 1e-8, sd, 1)
        x -= self.mean
        x /= self.scale
        cov = x.T @ x / n
        cross = x.T @ y / n
        self.truth_gram = (y.T @ y / n).astype(float)
        self.eig, self.axis = np.linalg.eigh(cov)
        self.eig = np.maximum(self.eig, 0)
        self.cross = self.axis.T @ cross
        self.n = n

    def ridge(self, alpha):
        return self.axis @ (self.cross / (self.eig[:, None] + alpha)) / self.scale[:, None]

    def gd(self, noise):
        valid = self.eig > self.eig[-1] * 1e-6
        projected = self.cross[valid] * np.sqrt(self.n / self.eig[valid, None])
        return gd_basis(projected, noise)

    def cw(self, alpha):
        b = self.cross / (self.eig[:, None] + alpha)
        return cw_basis(self.truth_gram, b.T @ (b * self.eig[:, None]), self.cross.T @ b)

    def cgl(self, means, response, weights, multiplier, alpha):
        """Low-rank slide-mean update of the multiscale shared CGL coefficients."""
        xm, ym = weights @ means, weights @ response
        w = np.sqrt(weights[:, None] / multiplier)
        p = w * (means - xm) / self.scale
        r = w * (response - ym)
        eig = self.eig + alpha / multiplier
        q = p @ self.axis
        coef0 = self.cross / eig[:, None]
        v = q.T / eig[:, None]
        beta = self.axis @ (coef0 + v @ np.linalg.solve(np.eye(len(q)) + q @ v, r - q @ coef0))
        beta /= self.scale[:, None]
        return beta, ym - xm @ beta
