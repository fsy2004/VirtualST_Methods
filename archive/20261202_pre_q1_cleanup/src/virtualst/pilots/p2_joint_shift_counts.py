"""Positive disk-integrated H&E fields and paired native-count distributions."""

from functools import lru_cache

import numpy as np
from scipy import linalg, sparse, special
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

PITCH_UM = 200.0
RADIUS = 0.25  # 50 micrometres, in pitch units
SIGMA = 0.50
PADDING = 3
ANGLES = np.arange(8) * np.pi / 4
SHIFTS = RADIUS * np.vstack(([0, 0], np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))))
FULL = "ParadigmII_SharedShift_SharedGamma"
GEOMETRIC = "IndependentShift_SharedMarginal"
ARMS = ("IndependentPoisson", "FixedReg_IndependentNB", GEOMETRIC,
        "FixedReg_SharedGamma", "SignedLowRank_PoissonLognormal", FULL)


def adjacent_pairs(grid):
    """Deterministic maximum matching of cardinally adjacent printed spots."""
    grid = np.asarray(grid, dtype=int)
    order = np.lexsort((grid[:, 1], grid[:, 0]))
    left = order[grid[order].sum(axis=1) % 2 == 0]
    right = order[grid[order].sum(axis=1) % 2 == 1]
    lookup = {tuple(grid[i]): j for j, i in enumerate(right)}
    edges = [(j, lookup[(x + dx, y + dy)]) for j, (x, y) in enumerate(grid[left])
             for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0)) if (x + dx, y + dy) in lookup]
    row, col = np.asarray(edges, dtype=int).reshape(-1, 2).T
    graph = sparse.csr_matrix((np.ones(len(edges)), (row, col)), shape=(len(left), len(right)))
    mate = sparse.csgraph.maximum_bipartite_matching(graph, perm_type="column")
    keep = mate >= 0
    return np.column_stack((left[keep], right[mate[keep]]))


def disk_kernels(offset, shifts):
    """Exact normalized disk integrals of Gaussian translates and nominal derivatives."""
    normalizer = (1 + 2 * np.exp(-np.arange(1, 13)**2 / (2 * SIGMA**2)).sum() + 1e-12)**2
    factor = 2 * SIGMA**2 / (RADIUS**2 * normalizer)
    distance = np.linalg.norm(offset[..., None, :] + shifts, axis=-1)
    disk = factor * special.chndtr((RADIUS / SIGMA)**2, 2, (distance / SIGMA)**2)
    r = np.linalg.norm(offset, axis=-1)
    boundary = (-factor * RADIUS / SIGMA**2 * np.exp(-0.5 * ((r - RADIUS) / SIGMA)**2)
                * special.i1e(RADIUS * r / SIGMA**2))
    gradient = (boundary / np.where(r > 0, r, 1))[..., None] * offset
    return disk, gradient


@lru_cache(maxsize=96)
def lattice_kernel(shape):
    offset = np.stack(np.meshgrid(*(np.arange(1 - n, n) for n in shape), indexing="ij"), -1)
    return np.concatenate(disk_kernels(offset, SHIFTS), axis=-1)[..., None, :]


class Footprints:
    """Finite Gaussian lattice of nearest-anchor H&E continuations plus a constant."""

    def __init__(self, grid):
        grid = grid - grid.min(axis=0) + PADDING
        shape = tuple(grid.max(axis=0) + PADDING + 1)
        self.grid = tuple(grid.T)
        self.convolution_rows = tuple((grid + np.asarray(shape) - 1).T)
        mesh = np.indices(shape).reshape(len(shape), -1).T
        # Stable nearest-anchor ties, independent of incoming assay row order.
        order = np.lexsort((grid[:, 1], grid[:, 0]))
        self.fill = order[cKDTree(grid[order]).query(mesh)[1]].reshape(shape)
        self.kernel = lattice_kernel(shape)

    def integrate(self, nodes, slide_mean):
        base = nodes.mean(axis=0)
        perturbation = (nodes[self.fill] - base)[..., None]
        fields = fftconvolve(perturbation, self.kernel, axes=(0, 1))[self.convolution_rows]
        fields[..., :len(SHIFTS)] += base[None, :, None]
        fields *= (slide_mean / fields[..., 0].mean(axis=0))[None, :, None]
        return fields[..., :len(SHIFTS)], fields[..., len(SHIFTS):] / PITCH_UM


def ridge(x, y, weight, penalty):
    """Standardized weighted ridge for a mean-square loss with an intercept."""
    center = weight @ x
    y_mean = weight @ y
    centered = x - center
    scale = np.maximum(np.sqrt(weight @ centered**2), 1e-8)
    z = centered / scale * np.sqrt(weight[:, None])
    gram = z.T @ z
    gram.flat[::len(scale) + 1] += penalty
    coef = linalg.solve(gram, z.T @ ((y - y_mean) * np.sqrt(weight[:, None])), assume_a="pos")
    slope = coef / scale[:, None]
    return slope, y_mean - center @ slope


def shift_prior(noncentral_mass):
    return np.r_[1 - noncentral_mass, np.full(len(SHIFTS) - 1, noncentral_mass / (len(SHIFTS) - 1))]


def gamma_terms(mass, ylogm, total, factorial, kappa):
    return (special.gammaln(kappa + total) - special.gammaln(kappa) - factorial + ylogm
            - total * np.log(kappa + mass) - kappa * np.log1p(mass / kappa))


def log_weights(pi):
    return np.log(pi, out=np.full_like(pi, -np.inf), where=pi > 0)


class PairCounts:
    """Sufficient statistics of counts and positive rates, ordered pair/spot/gene/shift."""

    def __init__(self, y, m):
        self.y, self.m = y, m
        self.n = y.sum(axis=2)
        self.mass = m.sum(axis=2)
        self.ylogm = np.einsum("psg,psgk->psk", y, np.log(m))
        self.factorial = special.gammaln(y + 1).sum(axis=2)

    def shared(self, kappa, pi):
        ll = gamma_terms(self.mass.sum(axis=1), self.ylogm.sum(axis=1), self.n.sum(axis=1)[:, None],
                         self.factorial.sum(axis=1)[:, None], kappa)
        return special.logsumexp(ll + log_weights(pi), axis=-1)

    def independent_shift(self, kappa, pi):
        lp = log_weights(pi)
        ll = gamma_terms(self.mass[:, 0, :, None] + self.mass[:, 1, None, :],
                         self.ylogm[:, 0, :, None] + self.ylogm[:, 1, None, :],
                         self.n.sum(axis=1)[:, None, None], self.factorial.sum(axis=1)[:, None, None], kappa)
        return special.logsumexp(ll + lp[:, None] + lp[None, :], axis=(-2, -1))

    def scores(self, kappa, pi, pln):
        return np.column_stack((
            (self.ylogm[..., 0] - self.mass[..., 0] - self.factorial).sum(axis=1),
            gamma_terms(self.mass[..., 0], self.ylogm[..., 0], self.n, self.factorial, kappa).sum(axis=1),
            self.independent_shift(kappa, pi), self.shared(kappa, np.eye(1, len(pi))[0]),
            pln_log_prob(self.n, self.mass[..., 0], *pln)
            + (self.ylogm[..., 0] - self.n * np.log(self.mass[..., 0]) - self.factorial).sum(axis=1),
            self.shared(kappa, pi)))


def zero_probabilities(mass, kappa, pi, pln):
    """All arms' marginal and merged zero probabilities, shape (pair, 6, 3)."""
    native = mass[..., 0]
    zero = lambda m: np.exp(-kappa * np.log1p(m / kappa))
    poisson = np.exp(-native)
    nb = zero(native)
    single = zero(mass) @ pi
    merged = zero(mass.sum(axis=1)) @ pi
    cross = mass[:, 0, :, None] + mass[:, 1, None, :]
    independent_merged = np.einsum("pij,i,j->p", zero(cross), pi, pi)
    signed_single = np.exp(pln_single_zero(native, pln[0]))
    signed_joint = np.exp(pln_log_prob(np.zeros_like(native), native, *pln))
    return np.stack((np.column_stack((poisson, poisson.prod(axis=1))),
                     np.column_stack((nb, nb.prod(axis=1))),
                     np.column_stack((single, independent_merged)),
                     np.column_stack((nb, zero(native.sum(axis=1)))),
                     np.column_stack((signed_single, signed_joint)),
                     np.column_stack((single, merged))), axis=1)


def covariance_terms(m, kappa, pi):
    """Mean and exact brightness and shift covariance for two scalar counts."""
    mu = m @ pi
    brightness = (m[:, 0] * m[:, 1]) @ pi / kappa
    centered = m - mu[..., None]
    shift = (centered[:, 0] * centered[:, 1]) @ pi
    return mu, brightness, shift


@lru_cache(maxsize=4)
def quadrature(order):
    x, w = special.roots_hermitenorm(order)
    return x, np.log(w / np.sqrt(2 * np.pi))


def pln_log_prob(n, mass, sigma, rho, order=15):
    """Bivariate Poisson-lognormal core using mode-adaptive Gaussian quadrature.

    Conditional on both spot totals, allocation across genes is multinomial.
    This core omits only the spot-total log-factorials.
    """
    rho = np.broadcast_to(rho, len(n))
    if len(n) > 2048:
        return np.concatenate([pln_log_prob(n[i:i+2048], mass[i:i+2048], sigma, rho[i:i+2048], order)
                               for i in range(0, len(n), 2048)])
    base = mass * np.exp(-0.5 * sigma**2)
    p = 1 / (sigma**2 * (1 - rho**2))
    q = -rho * p
    u, v = np.log((n + 0.5) / (base + 0.5)).T
    a, b = base.T
    y, z = n.T
    for _ in range(30):
        ra, rb = a * np.exp(u), b * np.exp(v)
        h, j = p + ra, p + rb
        gu, gv = y - ra - p*u - q*v, z - rb - p*v - q*u
        du, dv = (j*gu - q*gv) / (h*j - q*q), (h*gv - q*gu) / (h*j - q*q)
        size = np.maximum(abs(du), abs(dv))
        if size.max() < 1e-8:
            break
        scale = np.maximum(1, size)
        u, v = u + du/scale, v + dv/scale
    else:
        raise ArithmeticError("Poisson-lognormal mode did not converge")
    l00 = np.sqrt(h)
    l10 = q / l00
    l11 = np.sqrt(j - l10**2)
    x, w = quadrature(order)
    sv = v[:, None, None] + x[None, None, :] / l11[:, None, None]
    su = u[:, None, None] + (x[None, :, None] - l10[:, None, None] * (sv - v[:, None, None])) / l00[:, None, None]
    exponent = (y[:, None, None]*su + z[:, None, None]*sv
                - a[:, None, None]*np.exp(su) - b[:, None, None]*np.exp(sv)
                - 0.5*p[:, None, None]*(su**2 + sv**2) - q[:, None, None]*su*sv)
    weights = w + 0.5*x**2
    return (special.logsumexp(exponent + weights[None, :, None] + weights[None, None, :], axis=(1, 2))
            - np.log(l00*l11) - np.log(sigma**2) - 0.5*np.log1p(-rho**2)
            + np.einsum("ps,ps->p", n, np.log(base)))


def pln_single_zero(m, sigma, order=15):
    base = m * np.exp(-0.5 * sigma**2)
    mode = -special.lambertw(sigma**2 * base).real
    hessian = (1 - mode) / sigma**2
    x, w = quadrature(order)
    eta = mode[..., None] + x / np.sqrt(hessian[..., None])
    values = -base[..., None] * np.exp(eta) - 0.5*(eta / sigma)**2
    return special.logsumexp(values + w + 0.5*x**2, axis=-1) - np.log(sigma * np.sqrt(hessian))
