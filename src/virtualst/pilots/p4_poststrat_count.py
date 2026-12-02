"""P4 morphology, poststratification, and finite full-library count laws."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
import ctypes
import os
import subprocess

import numpy as np

SEED = 42
BOOT_SEED = 1729
BOOT_DRAWS = 10_000
EXTERNAL = ("A1", "B1", "C1", "D1")
CPM = 10_000
SIGNS = np.array([-1., 1.])
_NATIVE_PGF = None


def validate_cohorts(training, external):
    """Apply the source overlap check before any fitting."""
    if tuple(s.name for s in external) != EXTERNAL or len({s.patient for s in external}) != 4:
        raise ValueError("HER2ST must comprise four distinct patients in A1/B1/C1/D1 order")
    patients = {s.patient.removeprefix("BC") for s in training}
    for slide in external:
        a = slide.audit
        if (slide.patient.removeprefix("BC") in patients or a["stnet_same_donor_images"]
                or a["stnet_identical_image"]):
            raise ValueError(f"{slide.name}: overlap with STNet")
    if len({s.audit["encoder_weight_sha256"] for s in [*training, *external]}) != 1:
        raise ValueError("Kaiko encoder identities differ")


def validate_folds(folds, patients, inner=None):
    seen = set()
    patients = set(patients)
    for f, (train, test) in enumerate(folds):
        t, v = set(train), set(test)
        if not t or not v or t & v or seen & v or t | v != patients:
            raise ValueError(f"Patient partition leakage or missing patients in fold {f + 1}")
        if inner is not None:
            validate_folds(inner[f], t)
        seen |= v
    if seen != patients:
        raise ValueError("Patient validation coverage is incomplete")


def cardinal_pairs(grid):
    """Hopcroft–Karp with the verified SciPy CSR traversal order used by P2."""
    grid = np.asarray(grid, dtype=int)
    order = np.lexsort((grid[:, 1], grid[:, 0]))
    left = order[grid[order].sum(axis=1) % 2 == 0]
    right = order[grid[order].sum(axis=1) % 2 == 1]
    lookup = {tuple(grid[i]): j for j, i in enumerate(right)}
    neighbors = [sorted(lookup[(x+dx, y+dy)] for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0))
                        if (x+dx, y+dy) in lookup) for x, y in grid[left]]
    pa = [-1]*len(left)
    pb = [-1]*len(right)
    infinity = len(left)+1
    while True:
        dist = [0 if k < 0 else infinity for k in pa]
        queue = deque(u for u, v in enumerate(pa) if v < 0)
        shortest = infinity
        while queue:
            u = queue.popleft()
            if dist[u] < shortest:
                for v in neighbors[u]:
                    follow = pb[v]
                    if follow < 0:
                        shortest = dist[u]+1
                    elif dist[follow] == infinity:
                        dist[follow] = dist[u]+1
                        queue.append(follow)
        if shortest == infinity:
            break

        for root in range(len(left)):
            if pa[root] >= 0:
                continue
            stack, predecessor = [root], {}
            joined = False
            while stack and not joined:
                u = stack.pop()
                for v in neighbors[u]:
                    follow = pb[v]
                    if follow >= 0 and dist[follow] == dist[u]+1:
                        predecessor[follow] = u
                        stack.append(follow)
                    elif follow < 0 and dist[u]+1 == shortest:
                        joined = True
                        while True:
                            previous = pa[u]
                            pa[u], pb[v], dist[u] = v, u, infinity
                            if u == root:
                                break
                            u, v = predecessor[u], previous
                        break
    pa = np.asarray(pa, dtype=int)
    keep = pa >= 0
    return np.column_stack((left[keep], right[pa[keep]]))


def poisson_difference_bounds(count, library):
    """Last–Penrose alternating estimators evaluated at the observed Poisson counts."""
    y = np.asarray(count, dtype=np.float64)
    o = np.asarray(library, dtype=np.float64).reshape(y.shape[0], *([1] * (y.ndim - 1))) - y
    if np.any(y < 0) or np.any(o < 0):
        raise ValueError("The gene count must be between zero and the full library")
    f = {(a, b): np.log1p(CPM * np.maximum(y - a, 0) / np.maximum(y + o - a - b, 1))
         for a in range(5) for b in range(5 - a)}
    total = np.zeros_like(y)
    for order in range(1, 5):
        term = np.zeros_like(y)
        for a in range(order + 1):
            b = order - a
            delta = sum((-1)**(i + j) * comb(a, i) * comb(b, j) * f[i, j]
                        for i in range(a + 1) for j in range(b + 1))
            weight = np.ones_like(y)
            for j in range(a):
                weight *= np.maximum(y - j, 0) / (j + 1)
            for j in range(b):
                weight *= np.maximum(o - j, 0) / (j + 1)
            term += weight * delta**2
        total += (-1)**(order + 1) * term
        if order == 3:
            upper = total.copy()
    return total, upper


def bootstrap(values, statistic=None, seed=BOOT_SEED, draws=BOOT_DRAWS):
    values = np.asarray(values, dtype=np.float64)
    sample = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    estimate = values[sample].mean(axis=1)
    if statistic is not None:
        estimate = statistic(estimate)
    return np.quantile(estimate, [.025, .975], axis=0)


def simplex_projection(x):
    z = np.sort(x)[::-1]
    level = (np.cumsum(z) - 1) / np.arange(1, len(z) + 1)
    return np.maximum(x - level[np.count_nonzero(z > level) - 1], 0)


def convex_reference(bank, truth, tolerance=2e-7, iterations=4000):
    """Projected accelerated QP and feasible tangent-plane lower bound in MSE units."""
    residual = np.asarray(bank, dtype=np.float64) - truth
    gram = residual @ residual.T / residual.shape[1]
    step = 1 / max(2 * np.linalg.eigvalsh(gram)[-1], 1e-15)
    x = z = np.full(len(gram), 1 / len(gram))
    for i in range(iterations):
        update = simplex_projection(z - 2 * step * (gram @ z))
        rhs = gram @ update
        mse = update @ rhs
        lower = max(0., 2 * rhs.min() - mse)
        if mse - lower <= tolerance:
            break
        z, x = update + i / (i + 3) * (update - x), update
    return float(mse), float(mse - lower)


def svec(matrix):
    matrix = np.asarray(matrix)
    i, j = np.triu_indices(matrix.shape[-1])
    return matrix[..., i, j] * np.where(i == j, 1., np.sqrt(2.))


def log_spd(covariance, regularization=1e-3):
    x = np.asarray(covariance, dtype=np.float64)
    size = x.shape[-1]
    trace = np.trace(x, axis1=-2, axis2=-1)
    x = (x + x.swapaxes(-2, -1)) * .5 + (regularization / size * trace)[..., None, None] * np.eye(size)
    eig, axes = np.linalg.eigh(x)
    if np.any(eig <= 0):
        raise ValueError("Covariance is singular after trace-scaled regularization")
    return (axes * np.log(eig)[..., None, :]) @ axes.swapaxes(-2, -1)


def slide_weights(patients):
    _, ids, size = np.unique(patients, return_inverse=True, return_counts=True)
    w = 1 / size[ids]
    return w / w.sum()


def squared_distance(x, centers):
    return np.maximum(np.einsum("ij,ij->i", x, x)[:, None]
                      + np.einsum("ij,ij->i", centers, centers) - 2 * x @ centers.T, 0)


def assign(x, centers, tau):
    logits = squared_distance(x, centers)
    e = np.exp(-(logits - logits.min(axis=1, keepdims=True)) / (2 * tau**2))
    return e / e.sum(axis=1, keepdims=True)


def morphology_clusters(x, weights, k, seed=SEED, iterations=50):
    """Weighted k-means++ and weighted Lloyd updates."""
    x = np.asarray(x, dtype=np.float64)
    p = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    rng = np.random.default_rng(seed)
    centers = [x[rng.choice(len(x), p=p)]]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, k):
        nearest = np.minimum(nearest, squared_distance(x, np.asarray(centers[-1:]))[:, 0])
        mass = p * nearest
        if mass.sum() == 0:
            raise ValueError("Too few distinct morphology vectors")
        centers.append(x[rng.choice(len(x), p=mass / mass.sum())])
    centers = np.stack(centers)
    old = None
    for _ in range(iterations):
        d = squared_distance(x, centers)
        labels = d.argmin(axis=1)
        if np.array_equal(labels, old):
            break
        membership = (labels[:, None] == np.arange(k)) * p[:, None]
        mass = membership.sum(axis=0)
        centers = membership.T @ x / np.where(mass, mass, 1)[:, None]
        empty = mass == 0
        centers[empty] = x[np.argsort(p * d.min(axis=1))[-1:-1-empty.sum():-1]]
        old = labels
    tau = np.sqrt(np.median(squared_distance(x, centers).min(axis=1)))
    if tau <= 0:
        raise ValueError("Zero soft-assignment bandwidth")
    return centers, tau


def eco_dictionary(pi, center, alpha, B, C, v):
    """Slide-by-stratum expression dictionary, with a shared gene program basis B."""
    program = (np.asarray(pi) - center) @ C.T
    return alpha + (program[..., None, :] * v) @ B.T


def poststratify(q, dictionary):
    pi = q.mean(axis=0)
    return q @ dictionary, pi @ dictionary, (q - pi) @ dictionary


def within_design(q, local, strata_inverse=None):
    """Remove slide-mean and stratum fixed effects from the local design."""
    centered = local - local.mean(axis=0)
    strata = q - q.mean(axis=0)
    inverse = np.linalg.pinv(strata, rcond=1e-8) if strata_inverse is None else strata_inverse
    residual = centered - strata @ (inverse @ centered)
    return residual - residual.mean(axis=0)


def matched_design(q, center):
    pi = q.mean(axis=0)
    return np.concatenate((q, np.broadcast_to(pi, q.shape),
                           (q[:, :, None] * (pi - center)).reshape(len(q), -1)), axis=1)


@lru_cache(maxsize=8)
def integration_nodes(order=16):
    """Composite Gauss–Legendre in log(u); absolute tails below 10^-14 for ordinary counts."""
    breaks = np.array([-55., -48., -40., -32., -26., -20., -16., -12., -8., -4., 0., 4., 5.])
    x, w = np.polynomial.legendre.leggauss(order)
    half = np.diff(breaks) / 2
    mid = (breaks[1:] + breaks[:-1]) / 2
    return np.exp((mid[:, None] + half[:, None] * x).ravel()), (half[:, None] * w).ravel()


def nb_readouts(mu, phi, panel=None, order=16, chunk=96, scales=("log1p_cpm", "log1p_raw", "zero")):
    """Return the deterministic NB PGF readouts, integrating over all library channels."""
    mu = np.asarray(mu, dtype=np.float64)
    phi = np.broadcast_to(phi, (mu.shape[-1],)).astype(np.float64)
    if (mu < 0).any() or (phi <= 0).any():
        raise ValueError("Invalid NB mean or dispersion")
    shape = mu.shape
    mu = mu.reshape(-1, len(phi))
    panel = len(phi) if panel is None else panel
    if _NATIVE_PGF is not None:
        return {s: x.reshape(*shape[:-1], panel)
                for s, x in _NATIVE_PGF.readouts(mu, phi, panel, order, scales).items()}
    u, w = integration_nodes(order)
    a = -np.expm1(-u)
    difference = np.exp(-u) * -np.expm1(-CPM * u)
    out = {s: np.empty((len(mu), panel)) for s in scales}
    for start in range(0, len(mu), chunk):
        block = slice(start, start + chunk)
        ratio = mu[block, None, :] / phi
        if "zero" in out:
            out["zero"][block] = np.exp(-phi[:panel] * np.log1p(ratio[:, 0, :panel]))
        if "log1p_cpm" in out or "log1p_raw" in out:
            shift = ratio * a[None, :, None]
            pgf = -phi * np.log1p(shift)
            if "log1p_cpm" in out:
                lp = -phi[:panel] * np.log1p(
                    ratio[..., :panel] * difference[None, :, None] / (1 + shift[..., :panel]))
                integrand = np.exp(pgf.sum(axis=-1))[..., None] * -np.expm1(lp)
                out["log1p_cpm"][block] = np.einsum("nug,u->ng", integrand, w)
            if "log1p_raw" in out:
                out["log1p_raw"][block] = np.einsum("nug,u->ng", -np.expm1(pgf[..., :panel]), w * np.exp(-u))
    return {s: x.reshape(*shape[:-1], panel) for s, x in out.items()}


def signed_multipliers(depth, gamma):
    """States ordered by depth then sign, each with marginal mass 1/4."""
    if not 0 <= depth < 1:
        raise ValueError("Symmetric depth deviation must be in [0, 1)")
    return ((1 + depth * SIGNS[:, None, None])
            * (1 + np.tanh(gamma)[None, None, :] * SIGNS[None, :, None])).reshape(4, -1)


def pair_state_weights(rho, independent=False):
    r = np.asarray(rho, dtype=np.float64)[..., None, None]
    if np.any(np.abs(r) > 1):
        raise ValueError("Binary correlation is outside [-1, 1]")
    if independent:
        return np.broadcast_to(np.full((4, 4), 1 / 16), (*r.shape[:-2], 4, 4))
    signs = np.tile(SIGNS, 2)
    depth = np.repeat(SIGNS, 2)
    return (1 + r * signs[:, None] * signs) * (depth[:, None] == depth) / 8


def logsumexp(x, axis):
    peak = np.max(x, axis=axis, keepdims=True)
    shift = np.where(np.isfinite(peak), peak, 0)
    with np.errstate(divide="ignore"):
        return np.squeeze(shift, axis=axis) + np.log(np.exp(x - shift).sum(axis=axis))


def pair_log_prob(single_state_ll, rho, independent=False):
    """Two spots' log-likelihoods already marginalized over their own strata."""
    w = pair_state_weights(rho, independent)
    with np.errstate(divide="ignore"):
        likelihood = single_state_ll[..., 0, :, None] + single_state_ll[..., 1, None, :] + np.log(w)
    return logsumexp(logsumexp(likelihood, -1), -1)


@dataclass
class CountLaw:
    """The same finite NB mixture supplies all univariate and pair readouts."""

    phi: np.ndarray
    depth: float
    gamma: np.ndarray
    coupling: np.ndarray

    def states(self, base):
        return np.asarray(base)[..., None, :] * signed_multipliers(self.depth, self.gamma)

    def probabilities(self, covariates):
        return .98 * np.tanh(self.coupling[0] + np.asarray(covariates) @ self.coupling[1:])

    def read(self, base, q, panel, order=16):
        """base is (stratum, channel) or (spot, stratum, channel)."""
        out = {}
        base = np.asarray(base)
        if _NATIVE_PGF is not None:
            generated = nb_readouts(self.states(base), self.phi, panel, order)
            out = {k: mean_native(v.mean(axis=-2), q) for k, v in generated.items()}
            out["raw"] = mean_native(base[..., :panel], q)
            return out
        for k in range(q.shape[1]):
            block = base[..., k, :]
            read = nb_readouts(self.states(block), self.phi, panel, order)
            read = {s: x.mean(axis=-2) for s, x in read.items()}
            read["raw"] = block[..., :panel]
            for scale, x in read.items():
                out.setdefault(scale, np.zeros((len(q), panel)))
                out[scale] += q[:, k, None] * x
        return out

    def single_ll(self, y, base, q, columns):
        y = np.asarray(y)[..., None, None, :]
        mu = self.states(base)[..., columns]
        phi = self.phi[columns]
        logp = nb_log_prob(y, mu, phi)
        return logsumexp(logp.sum(axis=-1) + np.log(q)[..., None], -2)


def correlations(truth, pred):
    """Column-wise centered Pearson correlation and R²."""
    y = truth - truth.mean(axis=0)
    p = pred - pred.mean(axis=0)
    denom = np.sqrt(np.sum(y*y, axis=0) * np.sum(p*p, axis=0))
    denom = np.where((np.ptp(truth, axis=0) > 0) & (np.ptp(pred, axis=0) > 0), denom, 0)
    r = np.divide(np.sum(y*p, axis=0), denom, out=np.full(y.shape[1], np.nan), where=denom > 0)
    total = np.sum(y*y, axis=0)
    r2 = 1 - np.divide(np.sum((truth-pred)**2, axis=0), total,
                       out=np.full(y.shape[1], np.nan), where=total > 0)
    return r, r2


def weighted_pca(mean_rows, covariance_rows, weights, dimensions):
    center = np.asarray(weights) @ np.stack(mean_rows)
    covariance = sum(w * m for w, m in zip(weights, covariance_rows)) - np.outer(center, center)
    try:
        from scipy.linalg import eigh
    except ImportError:
        values, axes = np.linalg.eigh(covariance)
        axes = axes[:, -dimensions:]
    else:
        values, axes = eigh(covariance, subset_by_index=(len(center) - dimensions, len(center) - 1))
    axes = axes[:, ::-1].copy()
    axes *= np.where(axes[np.abs(axes).argmax(axis=0), np.arange(axes.shape[1])] < 0, -1, 1)
    return center.astype(np.float32), axes.astype(np.float32)


def moments(x):
    x = np.asarray(x)
    return x.mean(axis=0, dtype=np.float64), (x.T @ x).astype(np.float64) / len(x)


def standardize(blocks, train, weighted=None):
    if weighted is None:
        weighted = np.array([len(blocks[i]) for i in train], dtype=float)
        weighted /= weighted.sum()
    center = weighted @ np.stack([blocks[i].mean(axis=0, dtype=np.float64) for i in train])
    var = sum(w * np.mean((blocks[i] - center)**2, axis=0) for i, w in zip(train, weighted))
    scale = np.where(var > 1e-14, np.sqrt(var), 1)
    return [((a - center) / scale).astype(np.float32) for a in blocks]


def ecological_design(q, center):
    return (q[:, :, None] * (q.mean(axis=0) - center)).reshape(len(q), -1)


class EcoFit:
    """Weighted least squares with CP-factorized stratum × ecology × gene coefficients."""

    def __init__(self, q, y, weights, center):
        self.k = q[0].shape[1]
        self.center = center
        ecology = np.stack([a.mean(axis=0)-center for a in q])
        self.ecology_scale = np.maximum(np.sqrt(np.asarray(weights) @ (ecology**2)), 1e-8)
        self.mean = sum(w * a.mean(axis=0) for a, w in zip(y, weights))
        self.scale = np.sqrt(sum(w * np.square(a - self.mean).mean(axis=0) for a, w in zip(y, weights)))
        self.scale = np.maximum(self.scale, 1e-6)
        qmat, xmat, response = [], [], []
        for a, b, w in zip(q, y, weights):
            s = np.sqrt(w / len(a))
            qmat.append(s * a)
            standardized = (a.mean(axis=0)-center)/self.ecology_scale
            xmat.append(s * (self.k*a[:, :, None]*standardized).reshape(len(a), -1))
            response.append(s * (b - self.mean) / self.scale)
        qmat, xmat, response = map(np.concatenate, (qmat, xmat, response))
        k = self.k
        self.qcov = qmat.T @ qmat + 1e-5 * (np.eye(k) - 1 / k)
        self.qrhs = qmat.T @ response
        self.cross = qmat.T @ xmat
        self.alpha = np.linalg.solve(self.qcov, self.qrhs)
        self.alpha_x = np.linalg.solve(self.qcov, self.cross)
        self.gram = xmat.T @ xmat - self.cross.T @ self.alpha_x
        self.rhs = xmat.T @ response - self.cross.T @ self.alpha
        coefficient = np.linalg.solve(self.gram + 1e-6 * np.eye(len(self.rhs)), self.rhs)
        _, _, self.init = np.linalg.svd(coefficient, full_matrices=False)
        self.coefficient = coefficient

    def fit(self, rank, penalty, iterations=24):
        k, g = self.k, self.mean.size
        if rank == 0:
            return EcoModel(self.center, self.alpha * self.scale + self.mean,
                            np.empty((g, 0)), np.empty((0, k)), np.empty((k, 0)))
        coeff = self.coefficient @ self.init[:rank].T
        v, c = [], []
        for j in range(rank):
            u, s, vt = np.linalg.svd(coeff[:, j].reshape(k, k), full_matrices=False)
            v.append(u[:, 0] * np.sqrt(s[0]))
            c.append(vt[0] * np.sqrt(s[0]))
        v, c = np.stack(v, axis=1), np.stack(c, axis=0)
        reg = np.eye(k * rank) * penalty
        h = self.gram.reshape(k, k, k, k)
        rhs = self.rhs.reshape(k, k, g)
        for _ in range(iterations):
            mix = (v[:, None, :] * c.T).reshape(k*k, rank)
            b = np.linalg.solve(mix.T @ self.gram @ mix + penalty * np.eye(rank), mix.T @ self.rhs)
            inner = b @ b.T
            target = rhs @ b.T
            hv = np.einsum("abde,rb,se,rs->ards", h, c, c, inner, optimize=True)
            bv = np.einsum("abr,rb->ar", target, c, optimize=True)
            v = np.linalg.solve(hv.reshape(k*rank, k*rank) + reg, bv.ravel()).reshape(k, rank)
            hc = np.einsum("abde,ar,ds,rs->bres", h, v, v, inner, optimize=True)
            bc = np.einsum("abr,ar->br", target, v, optimize=True)
            c = np.linalg.solve(hc.reshape(k*rank, k*rank) + reg, bc.ravel()).reshape(k, rank).T
        mix = (v[:, None, :] * c.T).reshape(k*k, rank)
        b = np.linalg.solve(mix.T @ self.gram @ mix + penalty * np.eye(rank), mix.T @ self.rhs)
        alpha = self.alpha - self.alpha_x @ mix @ b
        return EcoModel(self.center, alpha * self.scale + self.mean, b.T * self.scale[:, None],
                        c/self.ecology_scale, v*self.k)


@dataclass
class EcoModel:
    center: np.ndarray
    alpha: np.ndarray
    B: np.ndarray
    C: np.ndarray
    v: np.ndarray

    def dictionary(self, q):
        return eco_dictionary(q.mean(axis=0), self.center, self.alpha, self.B, self.C, self.v)

    def predict(self, q, local=None, residual=None):
        estimate = q @ self.dictionary(q)
        if residual is not None:
            estimate += local @ residual
        return estimate


class WeightedRidge:
    """Standardized weighted ridge, supporting different penalties by feature group."""

    def __init__(self, x, y, weights, intercept=True):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.asarray(weights) / np.sum(weights)
        self.mean = w @ x if intercept else np.zeros(x.shape[1])
        self.ymean = w @ y if intercept else np.zeros(y.shape[1])
        centered = x - self.mean
        scale = np.sqrt(w @ (centered**2))
        self.scale = np.where(scale > 1e-8, scale, 1)
        self.x = centered / self.scale * np.sqrt(w[:, None])
        self.y = (y - self.ymean) * np.sqrt(w[:, None])
        self._eigen = None

    def path(self, penalties):
        if self._eigen is None:
            dual = len(self.x) < self.x.shape[1]
            g = self.x @ self.x.T if dual else self.x.T @ self.x
            rhs = self.y if dual else self.x.T @ self.y
            eig, axes = np.linalg.eigh(g)
            self._eigen = dual, np.maximum(eig, 0), axes, axes.T @ rhs
        dual, eig, axes, projected = self._eigen
        for alpha in penalties:
            beta = axes @ (projected / (eig[:, None] + alpha))
            if dual:
                beta = self.x.T @ beta
            yield self._head(beta)

    def grouped(self, penalty):
        width = self.x.shape[1]
        return self._head(np.linalg.solve(self.x.T @ self.x + np.diag(np.broadcast_to(penalty, width)),
                                          self.x.T @ self.y))

    def _head(self, beta):
        beta = beta / self.scale[:, None]
        return beta, self.ymean - self.mean @ beta


def gammaln(x):
    try:
        from scipy.special import gammaln as evaluate
    except ImportError:
        # Positive-domain Lanczos approximation, including small positive NB sizes.
        x = np.asarray(x, dtype=np.float64)
        z = x - 1
        coefficients = (676.5203681218851, -1259.1392167224028, 771.3234287776531,
                        -176.6150291621406, 12.507343278686905, -.1385710952657201,
                        9.984369578019572e-6, 1.5056327351493116e-7)
        series = .99999999999980993
        for j, c in enumerate(coefficients, 1):
            series = series + c / (z + j)
        t = z + 7.5
        return .5 * np.log(2 * np.pi) + (z + .5) * np.log(t) - t + np.log(series)
    return evaluate(x)


def nb_log_prob(y, mu, phi):
    log1p = np.log1p(mu / phi)
    log_rate = np.full(np.broadcast_shapes(np.shape(mu), np.shape(phi)), -np.inf)
    np.log(mu / phi, out=log_rate, where=mu > 0)
    product = np.zeros(np.broadcast_shapes(np.shape(y), log_rate.shape))
    np.multiply(y, log_rate, out=product, where=y != 0)
    return gammaln(y + phi) - gammaln(phi) - gammaln(y + 1) - (y + phi) * log1p + product


def poisson_log_prob(y, mu):
    answer = np.zeros(np.broadcast_shapes(np.shape(y), np.shape(mu)))
    np.multiply(y, np.log(np.maximum(mu, np.finfo(float).tiny)), out=answer, where=y != 0)
    return answer - mu - gammaln(y + 1)


def fit_nb_dispersion(y, mu, weights):
    """Profile one dispersion per channel at frozen native mean vectors."""
    y, mu = np.asarray(y, dtype=int), np.asarray(mu, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    weight /= weight.sum()
    lo, hi = np.full(y.shape[1], np.log(.03)), np.full(y.shape[1], np.log(1e4))
    survival = [np.cumsum(np.bincount(g, weights=weight)[::-1])[::-1][1:] for g in y.T]
    support = [np.arange(len(h)) for h in survival]

    def derivative(logphi):
        phi = np.exp(logphi)
        term = np.array([np.sum(h / (p + j)) for h, p, j in zip(survival, phi, support)])
        return term + weight @ ((mu-y)/(mu+phi) - np.log1p(mu/phi))

    for _ in range(28):
        mid = (lo + hi) / 2
        positive = derivative(mid) > 0
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return np.exp((lo+hi)/2)


@lru_cache(maxsize=4)
def hermite(order):
    x, w = np.polynomial.hermite.hermgauss(order)
    return x, w / np.sqrt(np.pi)


def pln_zero(mu, sigma, order=30):
    x, w = hermite(order)
    scale = np.exp(np.sqrt(2) * sigma * x - .5 * sigma**2)
    return np.einsum("...gh,h->...g", np.exp(-np.asarray(mu)[..., None] * scale), w)


def pln_log_prob(total, mean, sigma, order=20):
    """Adaptive univariate Hermite integration for a shared spot lognormal effect."""
    total, mean = np.asarray(total, dtype=float), np.asarray(mean, dtype=float)
    center = np.log(np.maximum(total, 1) / np.maximum(mean, 1e-12)) + sigma**2/2
    ic = 1 / sigma**2
    for _ in range(24):
        m = mean * np.exp(center - sigma**2/2)
        step = (total - m - center * ic) / (m + ic)
        center += np.clip(step, -1, 1)
        if np.max(np.abs(step)) < 1e-11:
            break
    sd = 1 / np.sqrt(mean * np.exp(center - sigma**2/2) + ic)
    x, w = hermite(order)
    z = center[:, None] + np.sqrt(2) * sd[:, None] * x
    lp = poisson_log_prob(total[:, None], mean[:, None] * np.exp(z - sigma**2/2))
    return logsumexp(lp - .5 * (z/sigma)**2 + x*x + np.log(w), 1) + np.log(sd / sigma)


def fit_pln_sigma(y, mu, w):
    def loss(x):
        return -np.dot(w, pln_log_prob(y, mu, np.exp(x), 15))
    lo, hi = np.log(.03), np.log(2.)
    for _ in range(22):
        a, b = (2*lo + hi)/3, (lo + 2*hi)/3
        if loss(a) <= loss(b):
            hi = b
        else:
            lo = a
    return np.exp((lo + hi)/2)


def nb_total_log_prob(y, mu, phi, chunk=48):
    """Extract sum-NB coefficients from a saddlepoint-tilted Fourier integral.

    Trapezoid inversion aliases probabilities at multiples of the grid size.
    Choose its size with two tilted Chernoff bounds, and omit frequencies once
    a monotone characteristic-function envelope is below the same tolerance.
    """
    mu = np.asarray(mu, dtype=float)
    phi = np.broadcast_to(phi, mu.shape)
    y = np.asarray(y, dtype=np.int64)
    out = -np.sum(phi * np.log1p(mu/phi), axis=1)
    have = np.flatnonzero(y > 0)
    if np.any((mu[have] <= 0).all(axis=1)):
        raise ValueError("Positive total outside the support of the count law")
    for start in range(0, len(have), chunk):
        ids = have[start:start+chunk]
        n, f = y[ids], phi[ids]
        q = mu[ids] / (mu[ids] + f)
        low, high = np.zeros(len(ids)), 1 / q.max(axis=1)
        for _ in range(42):
            r = (low + high) / 2
            u = q * r[:, None]
            depth = (f*u/(1-u)).sum(axis=1)
            low, high = np.where(depth <= n, r, low), np.where(depth <= n, high, r)
        r = (low + high) / 2
        u = q * r[:, None]
        a = u/(1-u)
        sd = np.sqrt((f*a*(1+a)).sum(axis=1))
        shape = a*(1+a)
        log_norm = (f * (np.log1p(-q) - np.log1p(-u))).sum(axis=1)
        log_eps = np.log(2e-15)
        offset = np.sqrt(-2*log_eps)/sd
        upper_step = np.minimum(offset, -.85*np.log(u.max(axis=1)))
        log_m_upper = -(f * np.log1p(-a*np.expm1(upper_step[:, None]))).sum(axis=1)
        log_m_lower = -(f * np.log1p(-a*np.expm1(-offset[:, None]))).sum(axis=1)
        upper = (log_m_upper-log_eps)/upper_step
        lower = np.maximum((log_eps-log_m_lower)/offset, 0)
        gap = np.maximum(upper-n, n-lower)
        size = np.exp2(np.ceil(np.log2(gap+2))).astype(np.int64)
        cutoff = np.minimum(np.pi, 12/sd)
        for _ in range(14):
            envelope = -.5 * np.sum(f*np.log1p(4 * shape * np.sin(cutoff[:, None] / 2)**2), axis=1)
            grow = (envelope > log_eps) & (cutoff < np.pi)
            if not grow.any():
                break
            cutoff[grow] = np.minimum(np.pi, 1.6 * cutoff[grow])
        used = np.minimum(np.ceil(cutoff*size/(2*np.pi)).astype(int), size//2)
        coeff = np.empty(len(ids))
        for m in np.unique(size):
            subset = np.flatnonzero(size == m)
            # Stratum spectra are evaluated together only up to their certified cutoff.
            frequency_count = int(used[subset].max())
            steps = np.arange(1, frequency_count + 1)
            theta = (2*np.pi/m)*steps
            sine, gap = np.sin(theta)[None, :, None], 2*np.sin(theta[None, :, None]/2)**2
            weight = np.where(steps == m//2, 1, 2)
            block = max(1, 1_600_000 // max(1, frequency_count*mu.shape[1]))
            for begin in range(0, len(subset), block):
                j = subset[begin:begin+block]
                magnitude = -.5 * np.sum(f[j, None] * np.log1p(2*shape[j, None]*gap), axis=-1)
                angle = np.sum(f[j, None]*np.arctan2(a[j, None]*sine, 1+a[j, None]*gap), axis=-1)
                integrand = np.exp(magnitude)*np.cos(angle-n[j, None]*theta)
                terms = (integrand * (steps <= used[j, None])) @ weight
                coeff[j] = (1+terms)/m
        if np.any(coeff <= 0):
            raise ArithmeticError("Failed to resolve the positive tilted total-count coefficient")
        out[ids] = log_norm - n*np.log(r) + np.log(coeff)
    return out


@dataclass
class FittedCount:
    dictionary: EcoModel
    beta: np.ndarray | None
    law: CountLaw
    covariate_center: np.ndarray
    covariate_scale: np.ndarray

    def base(self, q, local):
        m = np.exp(np.clip(self.dictionary.dictionary(q), -10., 12.))
        if self.beta is None:
            return m
        delta = np.clip(local @ self.beta, -3, 3)
        scale = np.exp(delta)
        return m[None, ...] * scale[:, None, :] / (q.T @ scale / q.sum(axis=0)[:, None])

    def correlation(self, raw, pairs, cosine):
        h = pair_covariates(raw, pairs, cosine)
        return self.law.probabilities((h - self.covariate_center) / self.covariate_scale)


def pair_covariates(raw, pairs, cosine):
    depth = np.log(np.maximum(raw.sum(axis=-1), 1e-12))
    return np.column_stack((cosine, np.abs(depth[pairs[:, 0]] - depth[pairs[:, 1]])))


def mean_native(base, q):
    return np.einsum("nk,nkg->ng", q, base) if base.ndim == 3 else q @ base


def torch_cpm(torch, mu, phi, order):
    """Differentiable exact-integrand quadrature with broadcasting over conditions."""
    u, w = (torch.as_tensor(a, dtype=mu.dtype, device=mu.device) for a in integration_nodes(order))
    a = -torch.expm1(-u[:, None])
    d = torch.exp(-u[:, None]) * -torch.expm1(-CPM * u[:, None])
    ratio = (mu / phi).unsqueeze(-2)
    shift = ratio*a
    logpgf = -(phi*torch.log1p(shift)).sum(dim=-1)
    delta = -phi[:-1] * torch.log1p(ratio[..., :-1]*d/(1 + shift[..., :-1]))
    out = (torch.exp(logpgf)[..., None] * -torch.expm1(delta) * w[:, None]).sum(dim=-2)
    return out


def fit_count_law(torch, data, center, rank, penalty, fe_penalty, seed, epochs=16):
    """Optimize pair NLL per channel plus CPM MSE by patient-weighted Adam."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    patients = [s["patient"] for s in data]
    w = slide_weights(patients)
    q = [s["q"] for s in data]
    y = [s["counts"] for s in data]
    ecological_fit = EcoFit(q, [np.log1p(a) for a in y], w, center)
    ecology_scale = ecological_fit.ecology_scale
    ecok = ecological_fit.k
    eco = ecological_fit.fit(rank, penalty)
    mean = [np.exp(eco.dictionary(a)) for a in q]
    correction = sum(a*b.mean(axis=0) for a, b in zip(w, y)) / sum(
        a*(b @ m).mean(axis=0) for a, b, m in zip(w, q, mean))
    alpha = eco.alpha + np.log(np.maximum(correction, 1e-8))
    mean = [m * correction for m in mean]
    raw = [a @ b for a, b in zip(q, mean)]
    pair_h = [pair_covariates(x, s["pairs"], s["cosine"]) for s, x in zip(data, raw)]
    h_center = sum(a*b.mean(axis=0) for a, b in zip(w, pair_h))
    h_scale = np.maximum(np.sqrt(sum(a*((b-h_center)**2).mean(axis=0) for a, b in zip(w, pair_h))), 1e-6)
    sw = np.concatenate([np.full(len(a), b/len(a)) for a, b in zip(y, w)])
    init_phi = fit_nb_dispersion(np.concatenate(y), np.concatenate(raw), sw)
    gamma = eco.B[:, 0].copy()
    gamma = .12 * gamma / max(np.std(gamma), 1e-6)
    gamma[-1] = 0
    params = {
        "alpha": alpha, "B": eco.B, "C": eco.C * ecology_scale, "v": eco.v / ecok, "logphi": np.log(init_phi),
        "depth": -.5, "gamma": np.clip(gamma, -.4, .4), "coupling": np.array([.15, 0., 0.]),
    }
    if fe_penalty is not None:
        params["beta"] = np.zeros((data[0]["local"].shape[1], y[0].shape[1]))
    params = {k: torch.nn.Parameter(tf(v)) for k, v in params.items()}
    optimizer = torch.optim.Adam(params.values(), lr=.012)
    signs = tf(SIGNS)
    same_depth = torch.eye(2, device=device)[:, None, :, None].expand(2, 2, 2, 2).reshape(4, 4)
    sign_product = signs.tile(2)[:, None] * signs.tile(2)[None, :]
    prepared = []
    for s in data:
        n = s["counts"]
        pair_count = n[s["pairs"]]
        fac = gammaln(pair_count + 1)
        prepared.append({**s, "q": tf(s["q"]), "logq": tf(np.log(s["q"])), "local": tf(s["local"]),
                         "context": tf((s["q"].mean(axis=0) - center)/ecology_scale),
                         "pair": torch.as_tensor(s["pairs"], device=device),
                         "count": tf(pair_count), "fac": tf(fac), "cos": tf(s["cosine"]),
                         "target": tf(np.log1p(CPM*n[:, :-1]/np.maximum(n.sum(axis=1, keepdims=True), 1)))})
    group_scale = tf(np.repeat([1., 1., 2., .5, 1.], [32, 32, 16, 32, 32]))[:, None]
    h_center_t, h_scale_t = tf(h_center), tf(h_scale)
    trace = []
    for epoch in range(epochs):
        schedule = [(i, batch) for i, s in enumerate(data)
                    for batch in np.array_split(rng.permutation(len(s["pairs"])),
                                                max(1, int(np.ceil(len(s["pairs"])/96))))]
        losses = []
        for j in rng.permutation(len(schedule)):
            i, edges = schedule[j]
            s = prepared[i]
            cells = s["pair"][edges]
            alpha, B, C, v = (params[k] for k in ("alpha", "B", "C", "v"))
            rate = (alpha + (ecok*v*(C @ s["context"])) @ B.T).clamp(-10., 12.).exp()
            q = s["q"]
            if "beta" in params:
                delta = (s["local"] @ params["beta"]).clamp(-3., 3.).exp()
                factor = q.T @ delta / q.sum(dim=0)[:, None]
                base = rate * delta[:, None, :] / factor
                edge_base = base[cells]
                native = (q[..., None] * base).sum(dim=1)
            else:
                base, edge_base, native = rate, rate, q @ rate
            phi = params["logphi"].clamp(-3.5, 8.5).exp()
            depth = .95 * torch.sigmoid(params["depth"])
            modifier = ((1 + depth * signs[:, None, None]) *
                        (1 + torch.tanh(params["gamma"])[None, None, :] *
                         signs[None, :, None])).reshape(4, -1)
            mu = edge_base[..., None, :] * modifier
            obs = s["count"][edges, :, None, None, :]
            fact = s["fac"][edges, :, None, None, :]
            ll = (torch.lgamma(obs + phi) - torch.lgamma(phi) - fact
                  - (obs+phi)*torch.log1p(mu/phi) + obs*(torch.log(mu)-torch.log(phi)))
            single = torch.logsumexp(ll.sum(dim=-1) + s["logq"][cells][..., None], dim=-2)
            total = native.sum(dim=-1).log()
            h = torch.stack((s["cos"][edges], (total[cells[:, 0]] - total[cells[:, 1]]).abs()), dim=-1)
            rho = .98 * torch.tanh(params["coupling"][0]+((h-h_center_t)/h_scale_t) @ params["coupling"][1:])
            mass = (1 + rho[:, None, None] * sign_product) * same_depth / 8
            pair = single[:, 0, :, None] + single[:, 1, None, :] + torch.log(mass.clamp_min(1e-30))
            mean_nll = -torch.logsumexp(pair.flatten(start_dim=1), dim=-1).mean() / (2*phi.numel())
            take = rng.choice(len(s["counts"]), min(len(s["counts"]), 6 if "beta" in params else 48), replace=False)
            cpm_base = base[take] if "beta" in params else base
            cpm_state = cpm_base[..., None, :] * modifier
            cpm_strata = torch_cpm(torch, cpm_state, phi, 10).mean(dim=-2)
            cpm = (q[take, :, None] * cpm_strata).sum(dim=1)
            mean_cpm = (cpm-s["target"][take]).square().mean()
            l2 = penalty * sum(params[k].square().mean() for k in ("B", "C", "v"))
            if fe_penalty is not None:
                l2 = l2 + fe_penalty * (group_scale * params["beta"].square()).mean()
            factor = w[i] * len(data) / max(1, int(np.ceil(len(data[i]["pairs"])/96)))
            loss = factor*(mean_cpm + mean_nll + l2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=10)
            optimizer.step()
            losses.append((mean_nll.detach(), mean_cpm.detach(), factor))
        ll, cpm, weight = zip(*losses)
        w_step = np.asarray(weight)/sum(weight)
        summary = dict(epoch=epoch+1, pair_nll_per_channel=float(w_step @ torch.stack(ll).cpu().numpy()),
                       cpm_mse=float(w_step @ torch.stack(cpm).cpu().numpy()))
        if not np.isfinite(list(summary.values())).all():
            raise ArithmeticError("Nonfinite full-library optimization")
        trace.append(summary)
        if epoch in (0, epochs//2, epochs-1):
            print(f"  count epoch {epoch+1}/{epochs}, NLL={summary['pair_nll_per_channel']:.6f}, "
                  f"CPM MSE={summary['cpm_mse']:.6f}", flush=True)
    v = {k: p.detach().cpu().numpy().astype(float) for k, p in params.items()}
    law = CountLaw(np.exp(np.clip(v["logphi"], -3.5, 8.5)),
                   .95/(1+np.exp(-v["depth"])), v["gamma"], v["coupling"])
    return FittedCount(EcoModel(center, v["alpha"], v["B"], v["C"]/ecology_scale, v["v"]*ecok),
                       v.get("beta"), law, h_center, h_scale), trace


def count_readout(model, base, q, torch=None, order=16):
    if torch is None or not torch.cuda.is_available():
        return model.law.read(base, q, len(model.law.phi)-1, order)
    state = model.law.states(base)
    shape, channels = state.shape[:-1], state.shape[-1]
    state = state.reshape(-1, channels)
    dtype = torch.float64
    phi = torch.as_tensor(model.law.phi, dtype=dtype, device="cuda")
    u, w = (torch.as_tensor(x, dtype=dtype, device="cuda") for x in integration_nodes(order))
    a, diff = -torch.expm1(-u), torch.exp(-u) * -torch.expm1(-CPM*u)
    groups = defaultdict(list)
    with torch.no_grad():
        for i in range(0, len(state), 96):
            mu = torch.as_tensor(state[i:i+96], dtype=dtype, device="cuda")
            ratio = mu[:, None, :] / phi
            shift = ratio * a[None, :, None]
            logpgf = -phi * torch.log1p(shift)
            change = -phi[:-1] * torch.log1p(ratio[..., :-1]*diff[None, :, None]/(1+shift[..., :-1]))
            cpm = torch.einsum("nug,u->ng", torch.exp(logpgf.sum(dim=-1))[..., None]*-torch.expm1(change), w)
            raw = torch.einsum("nug,u->ng", -torch.expm1(logpgf[..., :-1]), w*torch.exp(-u))
            zero = torch.exp(-phi[:-1] * torch.log1p(ratio[:, 0, :-1]))
            for k, x in (("log1p_cpm", cpm), ("log1p_raw", raw), ("zero", zero)):
                groups[k].append(x.cpu().numpy())
    out = {}
    for key, blocks in groups.items():
        strata = np.concatenate(blocks).reshape(*shape, channels-1).mean(axis=-2)
        out[key] = mean_native(strata, q)
    out["raw"] = mean_native(base, q)[:, :-1]
    return out


def regional_moments(law, base, q, pairs, rho, region, projection):
    """Means and variances for linear regional programs and full-library totals."""
    base = np.asarray(base)
    mean = mean_native(base, q)
    gamma = np.tanh(law.gamma)
    signed = (mean * gamma) @ projection
    local_mean = mean @ projection
    mu2 = mean_native(base**2, q) * (1 + law.depth**2) * (1 + gamma**2)
    cond_var = (mean + mu2 / law.phi) @ (projection**2)
    # Conditional projected means include shared depth/sign and spot-local strata.
    state = law.states(base) @ projection
    state2 = (state**2).mean(axis=-2)
    var = cond_var + mean_native(state2, q) - local_mean**2
    n = int(np.max(region)) + 1
    group = np.zeros((n, projection.shape[-1]))
    np.add.at(group, region, local_mean)
    independent = np.zeros_like(group)
    np.add.at(independent, region, var)
    coupled = independent + law.depth**2 * group**2
    np.add.at(coupled, region, -law.depth**2 * local_mean**2)
    same = region[pairs[:, 0]] == region[pairs[:, 1]]
    pair_cov = ((1+law.depth**2)*rho[same, None] * signed[pairs[same, 0]] * signed[pairs[same, 1]])
    np.add.at(coupled, region[pairs[same, 0]], 2 * pair_cov)
    return group, np.maximum(coupled, 1e-10), np.maximum(independent, 1e-10)


def digamma(x):
    """Vectorized positive-domain digamma for integer-count NB gradients."""
    x = np.array(x, copy=True)
    correction = np.zeros_like(x)
    for _ in range(8):
        small = x < 8
        if not small.any():
            break
        correction -= small / x
        x += small
    inv = 1/x
    z = inv**2
    return correction + np.log(x) - .5*inv - z*(1/12 - z*(1/120 - z*(1/252 - z/240)))


def nb_pair_gradient(y, mu, phi, q, rho, factorial=None):
    """Return full-library pair loss and partials in log(mu), log(phi), and rho."""
    if _NATIVE_PGF is not None:
        return _NATIVE_PGF.pair_gradient(y, mu, phi, q, rho, factorial)
    y = np.asarray(y, dtype=mu.dtype)
    phi = np.asarray(phi, dtype=mu.dtype)
    q, rho = np.asarray(q, dtype=mu.dtype), np.asarray(rho, dtype=mu.dtype)
    count = y[:, :, None, None, :]
    if factorial is None:
        factorial = gammaln(count + 1)
    weight = pair_state_weights(rho).astype(mu.dtype)
    log_weight = np.full_like(weight, -np.inf)
    np.log(weight, out=log_weight, where=weight > 0)
    log1p = np.log1p(mu/phi)
    log_const = (gammaln(count+phi) - gammaln(phi) - factorial).astype(mu.dtype)
    ll = np.sum(log_const - (count+phi)*log1p + count*(np.log(mu)-np.log(phi)), axis=-1)
    joint_ks = ll + np.log(q)[..., None]
    single = logsumexp(joint_ks, -2)
    pair = single[:, 0, :, None] + single[:, 1, None, :] + log_weight
    lse = logsumexp(pair.reshape(-1, 16), -1)
    p_pair = np.exp(pair - lse[:, None, None])
    n = np.asarray(2*y.shape[-1]*len(y), dtype=mu.dtype)
    p_state = np.stack((p_pair.sum(axis=-1), p_pair.sum(axis=-2)), axis=1)
    multiplier = (-p_state[:, :, None, :] * np.exp(joint_ks - single[:, :, None, :])/n)[..., None]
    frac = mu/(mu+phi)
    gmu = multiplier * (count-(count+phi)*frac)
    phi_y = digamma(count+phi) - digamma(phi)
    gphi = np.sum(multiplier*phi*(phi_y - log1p + (mu-count)/(mu+phi)), axis=(0, 1, 2, 3))
    sign = SIGNS.astype(mu.dtype).tolist()*2
    sign = np.asarray(sign, dtype=mu.dtype)
    sign_outer = sign[:, None] * sign[None, :]
    grho = -np.sum(p_pair*sign_outer/(1+rho[:, None, None]*sign_outer), axis=(1, 2))/n
    return float(-lse.sum()/n), gmu, gphi, grho


def cpm_mse_gradient(mu, phi, q, target, order=10):
    """Differentiate the full Frullani integrand against the CPM squared loss."""
    if _NATIVE_PGF is not None:
        return _NATIVE_PGF.mse_gradient(mu, phi, q, target, order)
    dtype = mu.dtype
    q, target = np.asarray(q, dtype=dtype), np.asarray(target, dtype=dtype)
    phi = np.asarray(phi, dtype=dtype)
    u, w = (a.astype(dtype) for a in integration_nodes(order))
    a, d = -np.expm1(-u[:, None]), np.exp(-u[:, None]) * -np.expm1(-CPM*u[:, None])
    ratio = (mu/phi)[..., None, :]
    shift = ratio*a
    loga = np.log1p(shift)
    full = np.exp(-(phi*loga).sum(axis=-1))
    gap = ratio[..., :-1]*d/(1+shift[..., :-1])
    logdiff = np.log1p(gap)
    delta = -phi[:-1]*logdiff
    minus = -np.expm1(delta)
    fstate = np.einsum("...ug,u->...g", full[..., None]*minus, w).mean(axis=-2)
    fitted = mean_native(fstate, q)
    error = fitted-target
    upstream = (2/error.size) * error
    if mu.ndim == 3:
        adj = q.T @ upstream
    else:
        adj = q[..., None]*upstream[:, None, :]
    adj = (adj/4)[..., None, None, :]
    ww = full*w
    p_a = shift/(1+shift)
    norm = np.sum(adj*minus, axis=-1) * ww
    grad_mu = np.einsum("...ug,...u->...g", -phi*p_a, norm)
    grad_phi = np.einsum("...ug,...u->...g", phi*(p_a-loga), norm)
    # p_b - p_a, written without subtracting nearby floating-point numbers.
    diff_p = (gap/(1+gap))/(1+shift[..., :-1])
    diff_adj = adj*np.exp(delta)*ww[..., None]
    grad_mu[..., :-1] += np.sum(diff_adj*phi[:-1]*diff_p, axis=-2)
    grad_phi[..., :-1] += np.sum(diff_adj*phi[:-1]*(logdiff-diff_p), axis=-2)
    return float(np.square(error).mean()), grad_mu, grad_phi.reshape(-1, len(phi)).sum(axis=0)


def cpu_count_step(params, sample, edge_ids, spot_ids, ecology_k, c_scale, h_center, h_scale,
                   penalty, fe_penalty):
    q, local = sample["q"], sample["local"]
    alpha, B, C, v = (params[k] for k in ("alpha", "B", "C", "v"))
    x = (q.mean(axis=0) - sample["center"])/c_scale
    c = C @ x
    logbase = alpha + (ecology_k*v*c) @ B.T
    m = np.exp(np.clip(logbase, -10, 12))
    beta = params.get("beta")
    if beta is not None:
        dlog = local @ beta
        u = np.exp(np.clip(dlog, -3, 3))
        norm = q.T @ u
        m = m[None, ...] * u[:, None, :] * q.sum(axis=0)[:, None] / norm
    phi = np.exp(np.clip(params["logphi"], -3.5, 8.5))
    depth = .95/(1+np.exp(-params["depth"]))
    modifiers = signed_multipliers(depth, params["gamma"]).astype(np.float32)
    edges = sample["pairs"][edge_ids]
    n = mean_native(m, q)
    total = n.sum(axis=1)
    total_log = np.log(total)
    diff = total_log[edges[:, 0]]-total_log[edges[:, 1]]
    h = (np.column_stack((sample["cosine"][edge_ids], np.abs(diff)))-h_center)/h_scale
    theta = np.tanh(params["coupling"][0]+h @ params["coupling"][1:])
    rho = .98*theta
    pair_mu = (m[edges] if beta is not None else m)[..., None, :] * modifiers
    if beta is None:
        pair_mu = np.broadcast_to(pair_mu, (len(edges), 2, *pair_mu.shape))
    nll, pair_g, phi_g, grho = nb_pair_gradient(sample["counts"][edges], pair_mu, phi, q[edges], rho,
                                               sample["factorial"][edge_ids, :, None, None, :])
    grad_theta = .98*(1-theta**2)*grho
    library_adjoint = grad_theta*params["coupling"][2]*np.sign(diff)/h_scale[1]
    depth_adjoint = np.zeros(len(n), dtype=np.float32)
    np.add.at(depth_adjoint, edges[:, 0], library_adjoint/total[edges[:, 0]])
    np.add.at(depth_adjoint, edges[:, 1], -library_adjoint/total[edges[:, 1]])
    grad_coupling = np.r_[grad_theta.sum(), h.T @ grad_theta]
    cpm_mu = (m[spot_ids] if beta is not None else m)[..., None, :] * modifiers
    cpm, cpm_g, cpm_phi_g = cpm_mse_gradient(cpm_mu, phi, q[spot_ids], sample["target"][spot_ids])
    state = pair_g.sum(axis=(0, 1, 2)) + cpm_g.reshape(-1, 4, len(phi)).sum(axis=0)
    ss = np.tile(SIGNS, 2)
    dd = np.repeat(SIGNS, 2)
    grad_gamma = ((ss[:, None] - np.tanh(params["gamma"])) * state).sum(axis=0)
    grad_depth = float((dd/(1 + depth*dd)) @ state.sum(axis=1)) * depth * (1-depth/.95)
    if beta is None:
        g_rate = (pair_g.sum(axis=(0, 1, 3)) + cpm_g.sum(axis=-2)
                  + (q.T @ depth_adjoint)[:, None]*m)
    else:
        # Accumulate the direct local response and the implicit per-stratum normalizer.
        g_rate = pair_g.sum(axis=(0, 1, 3)) + cpm_g.sum(axis=(0, 2))
        g_rate += np.einsum("n,nk,nkg->kg", depth_adjoint, q, m, optimize=True)
        local_g = depth_adjoint[:, None]*n
        np.add.at(local_g, edges.ravel(), pair_g.sum(axis=(2, 3)).reshape(-1, len(phi)))
        np.add.at(local_g, spot_ids, cpm_g.sum(axis=(1, 2)))
        local_g -= u * (q @ (g_rate/norm))
        grad_beta = local.T @ (local_g*(np.abs(dlog) < 3))
    g_rate *= (logbase > -10) & (logbase < 12)
    g_co = g_rate @ B
    grad = dict(alpha=g_rate, B=g_rate.T @ (ecology_k*v*c), C=np.outer((g_co*v).sum(axis=0)*ecology_k, x),
                v=g_co*(ecology_k*c), gamma=grad_gamma, depth=np.asarray(grad_depth),
                coupling=grad_coupling, logphi=(phi_g+cpm_phi_g)*((params["logphi"] > -3.5) &
                                                               (params["logphi"] < 8.5)))
    for k in ("B", "C", "v"):
        grad[k] += 2*penalty/params[k].size*params[k]
    if beta is not None:
        scale = np.repeat([1., 1., 2., .5, 1.], [32, 32, 16, 32, 32])[:, None]
        grad["beta"] = grad_beta + (2*fe_penalty/beta.size) * scale * beta
    return nll, cpm, grad


def fit_count_cpu(data, center, rank, penalty, fe_penalty, seed, epochs=16):
    """CPU execution of the same finite-count loss, using analytic gradients."""
    rng = np.random.default_rng(seed)
    w = slide_weights([s["patient"] for s in data])
    q, y = [s["q"] for s in data], [s["counts"] for s in data]
    estimator = EcoFit(q, [np.log1p(a) for a in y], w, center)
    e = estimator.fit(rank, penalty)
    means = [np.exp(e.dictionary(a)) for a in q]
    raw = [a @ b for a, b in zip(q, means)]
    correction = (sum(a*b.mean(axis=0) for a, b in zip(w, y))
                  / sum(a*b.mean(axis=0) for a, b in zip(w, raw)))
    raw = [a*correction for a in raw]
    pair_h = [pair_covariates(a, s["pairs"], s["cosine"]) for a, s in zip(raw, data)]
    h0 = sum(a*b.mean(axis=0) for a, b in zip(w, pair_h))
    hs = np.maximum(np.sqrt(sum(a*((b-h0)**2).mean(axis=0) for a, b in zip(w, pair_h))), 1e-6)
    sw = np.concatenate([np.full(len(a), b/len(a)) for a, b in zip(y, w)])
    phi = fit_nb_dispersion(np.concatenate(y), np.concatenate(raw), sw)
    gamma = e.B[:, 0].copy()
    gamma = .12*gamma/max(np.std(gamma), 1e-6)
    gamma[-1] = 0
    params = dict(alpha=e.alpha+np.log(np.maximum(correction, 1e-8)), B=e.B,
                  C=e.C*estimator.ecology_scale, v=e.v/estimator.k, logphi=np.log(phi),
                  depth=-.5, gamma=np.clip(gamma, -.4, .4), coupling=np.array([.15, 0., 0.]))
    if fe_penalty is not None:
        params["beta"] = np.zeros((data[0]["local"].shape[1], y[0].shape[1]))
    params = {k: np.asarray(a, dtype=np.float32) for k, a in params.items()}
    prepared = []
    for a in data:
        y = a["counts"]
        prepared.append({**a, "q": a["q"].astype(np.float32), "cosine": a["cosine"].astype(np.float32),
                         "local": a["local"].astype(np.float32), "counts": y.astype(np.float32),
                         "center": center.astype(np.float32),
                         "factorial": gammaln(y[a["pairs"]]+1).astype(np.float32),
                         "target": np.log1p(CPM*y[:, :-1]/np.maximum(y.sum(axis=1, keepdims=True), 1)).astype(np.float32)})
    lr, first, second, step = .012, {}, {}, 0
    pair_batch = 192
    for k, val in params.items():
        first[k], second[k] = np.zeros_like(val), np.zeros_like(val)
    history = []
    for epoch in range(epochs):
        queue = [(i, subset) for i, a in enumerate(prepared)
                 for subset in np.array_split(rng.permutation(len(a["pairs"])),
                                             max(1, int(np.ceil(len(a["pairs"])/pair_batch))))]
        report = np.zeros(3)
        for j in rng.permutation(len(queue)):
            i, subset = queue[j]
            a = prepared[i]
            m = min(len(a["q"]), 2 if fe_penalty is not None else 48)
            keep = rng.choice(len(a["q"]), m, replace=False)
            nll, cpm, grad = cpu_count_step(params, a, subset, keep, estimator.k,
                estimator.ecology_scale.astype(np.float32), h0.astype(np.float32), hs.astype(np.float32),
                penalty, fe_penalty)
            f = w[i]*len(data)/max(1, int(np.ceil(len(a["pairs"])/pair_batch)))
            report += f*np.array([nll, cpm, 1.])
            clip = min(f, 10/np.sqrt(sum(np.square(g).sum() for g in grad.values())+1e-20))
            step += 1
            for k, g in grad.items():
                g = np.asarray(clip*g, dtype=np.float32)
                first[k] = .9*first[k]+.1*g
                second[k] = .999*second[k]+.001*g*g
                params[k] -= (lr/(1-.9**step))*first[k]/(np.sqrt(second[k]/(1-.999**step))+1e-8)
        ll, cpm = report[:2]/report[2]
        if not np.isfinite(report).all():
            raise ArithmeticError("Nonfinite analytic-gradient full-library optimization")
        history.append(dict(epoch=epoch+1, pair_nll_per_channel=float(ll), cpm_mse=float(cpm)))
        if epoch in (0, epochs//2, epochs-1):
            print(f"  CPU count epoch {epoch+1}/{epochs}, NLL={ll:.6f}, CPM MSE={cpm:.6f}", flush=True)
    p = {k: v.astype(float) for k, v in params.items()}
    law = CountLaw(np.exp(np.clip(p["logphi"], -3.5, 8.5)), .95/(1+np.exp(-p["depth"])),
                   p["gamma"], p["coupling"])
    fitted = EcoModel(center, p["alpha"], p["B"], p["C"]/estimator.ecology_scale, p["v"]*estimator.k)
    return FittedCount(fitted, p.get("beta"), law, h0, hs), history


_PGF_CPP = r"""
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

// Work is partitioned over independent conditional states. Every state retains
// the same channel and quadrature summation order regardless of thread count.
template<class Work>
void parallel_rows(int n, int threads, Work work) {
    std::vector<std::thread> pool;
    int teams = std::min(n, threads);
    for (int i = 1; i < teams; ++i) {
        pool.emplace_back(work, i*n/teams, (i+1)*n/teams);
    }
    work(0, n/teams);
    for (auto& t : pool) t.join();
}

extern "C" __declspec(dllexport)
void read_pgf(const double* mu, const double* phi, const double* node, int states,
              int genes, int panel, int order, int threads, int mask,
              double* cpm, double* raw, double* zero) {
    parallel_rows(states, threads, [=](int first, int last) {
        std::vector<double> r(genes), lp(genes);
        for (int i = first; i < last; ++i) {
            for (int g = 0; g < genes; ++g) r[g] = mu[i*genes+g] / phi[g];
            if (mask & 4) {
                for (int g = 0; g < panel; ++g)
                    zero[i*panel+g] = std::exp(-phi[g]*std::log1p(r[g]));
            }
            if (!(mask & 3)) continue;
            for (int j = 0; j < order; ++j) {
                const double a = node[4*j], d = node[4*j+1];
                double whole = 0.0;
                int effective = (mask & 1) ? genes : panel;
                for (int g = 0; g < effective; ++g) {
                    lp[g] = -phi[g]*std::log1p(r[g]*a);
                    whole += lp[g];
                }
                if (mask & 1) {
                    const double w = node[4*j+2]*std::exp(whole);
                    for (int g = 0; g < panel; ++g) {
                        const double z = -phi[g]*std::log1p(r[g]*d/(1+r[g]*a));
                        cpm[i*panel+g] -= w*std::expm1(z);
                    }
                }
                if (mask & 2) {
                    const double w = node[4*j+3];
                    for (int g = 0; g < panel; ++g) raw[i*panel+g] -= w*std::expm1(lp[g]);
                }
            }
        }
    });
}

extern "C" __declspec(dllexport)
void grad_pgf(const double* mu, const double* phi, const double* node, const double* upstream,
              int states, int genes, int panel, int order, int threads, double* dmu, double* dphi) {
    parallel_rows(states, threads, [=](int first, int last) {
        std::vector<double> r(genes), lp(genes), pg(genes), direct_mu(panel), direct_phi(panel);
        for (int i = first; i < last; ++i) {
            for (int g = 0; g < genes; ++g) r[g] = mu[i*genes+g] / phi[g];
            for (int j = 0; j < order; ++j) {
                const double a = node[4*j], d = node[4*j+1];
                double whole = 0.0, adjoint = 0.0;
                for (int g = 0; g < genes; ++g) {
                    const double ar = r[g]*a;
                    lp[g] = std::log1p(ar);
                    pg[g] = ar/(1+ar);
                    whole -= phi[g]*lp[g];
                }
                for (int g = 0; g < panel; ++g) {
                    const double gap = r[g]*d/(1+r[g]*a);
                    const double logdiff = std::log1p(gap), delta = -phi[g]*logdiff;
                    const double adj = upstream[i*panel+g], diff_p = gap/((1+gap)*(1+r[g]*a));
                    adjoint -= adj*std::expm1(delta);
                    const double adj_exact = adj*std::exp(delta)*phi[g];
                    direct_mu[g] = adj_exact*diff_p;
                    direct_phi[g] = adj_exact*(logdiff-diff_p);
                }
                const double w = std::exp(whole)*node[4*j+2];
                for (int g = 0; g < genes; ++g) {
                    const double own_mu = g < panel ? direct_mu[g] : 0.0;
                    const double own_phi = g < panel ? direct_phi[g] : 0.0;
                    dmu[i*genes+g] += w*(own_mu - adjoint*phi[g]*pg[g]);
                    dphi[i*genes+g] += w*(own_phi + adjoint*phi[g]*(pg[g]-lp[g]));
                }
            }
        }
    });
}

double psi_positive(double x) {
    double correction = 0.0;
    while (x < 8) {
        correction -= 1/x;
        x += 1;
    }
    const double z = 1/(x*x);
    return correction+std::log(x)-.5/x-z*(1./12-z*(1./120-z*(1./252-z/240)));
}

template<class Real>
void pair_nb(const double* y, const Real* mu, const double* phi, const double* q,
             const double* rho, const double* fact, int count, int k, int g, int threads,
             double* loss, Real* grad_mu, double* grad_phi, double* grad_rho) {
    const double inv = 1.0/(2*g*count);
    parallel_rows(count, threads, [=](int first, int last) {
        std::vector<double> norm(2*g), score(2*g), cond(8*k), base_rate(8*k*g);
        std::vector<double> log1(8*k*g), log_phi(g), psi(g);
        for (int a = 0; a < g; ++a) {
            log_phi[a] = std::lgamma(phi[a]);
            psi[a] = psi_positive(phi[a]);
        }
        for (int j = first; j < last; ++j) {
            double site[2][4], state[2][4] = {}, joint[4][4], best = -INFINITY;
            const Real* means = mu + j*8*k*g;
            const double* obs = y + j*2*g;
            for (int a = 0; a < 2*g; ++a) {
                norm[a] = std::lgamma(obs[a]+phi[a%g])-log_phi[a%g]-fact[j*2*g+a];
                score[a] = psi_positive(obs[a]+phi[a%g])-psi[a%g];
            }
            for (int side = 0; side < 2; ++side) {
                for (int s = 0; s < 4; ++s) {
                    double largest = -INFINITY;
                    for (int b = 0; b < k; ++b) {
                        const int d = (side*k+b)*4+s, row = d*g;
                        double ll = std::log(q[(j*2+side)*k+b]);
                        for (int a = 0; a < g; ++a) {
                            const double ratio = means[row+a]/phi[a];
                            const double z = std::log1p(ratio), n = obs[side*g+a];
                            ll += norm[side*g+a] - (n+phi[a])*z;
                            if (n > 0) ll += n*std::log(ratio);
                            log1[row+a] = z;
                            base_rate[row+a] = ratio/(1+ratio);
                        }
                        cond[d] = ll;
                        largest = std::max(largest, ll);
                    }
                    double mass = 0.0;
                    for (int b = 0; b < k; ++b)
                        mass += std::exp(cond[(side*k+b)*4+s]-largest);
                    site[side][s] = largest + std::log(mass);
                }
            }
            for (int s = 0; s < 4; ++s) {
                for (int t = 0; t < 4; ++t) {
                    const int sign = s%2 == t%2 ? 1 : -1;
                    joint[s][t] = s/2 == t/2 ? site[0][s]+site[1][t]+std::log((1+rho[j]*sign)/8) : -INFINITY;
                    best = std::max(best, joint[s][t]);
                }
            }
            double mass = 0.0, grho = 0.0;
            for (int s = 0; s < 4; ++s) {
                for (int t = 0; t < 4; ++t) {
                    const int sign = s%2 == t%2 ? 1 : -1;
                    const double adj = std::exp(joint[s][t]-best);
                    state[0][s] += adj;
                    state[1][t] += adj;
                    mass += adj;
                    grho += adj*sign/(1+rho[j]*sign);
                }
            }
            loss[j] = -(best+std::log(mass))*inv;
            grad_rho[j] = -grho*inv/mass;
            const double normalizer = -inv/mass;
            for (int side = 0; side < 2; ++side) {
                for (int b = 0; b < k; ++b) {
                    for (int s = 0; s < 4; ++s) {
                        const int d = (side*k+b)*4+s, row = d*g;
                        const double adj = normalizer*state[side][s]*std::exp(cond[d]-site[side][s]);
                        for (int a = 0; a < g; ++a) {
                            const int o = side*g+a;
                            const double n = obs[o], m = means[row+a], size = phi[a];
                            grad_mu[j*8*k*g+row+a] = adj*(n-(n+size)*base_rate[row+a]);
                            grad_phi[j*g+a] += adj*size*(score[o]-log1[row+a]+(m-n)/(m+size));
                        }
                    }
                }
            }
        }
    });
}

#define EXPORT_NB(name, Real) \
extern "C" __declspec(dllexport) \
void name(const double* y, const Real* mu, const double* phi, const double* q, const double* rho, \
          const double* fact, int count, int k, int g, int threads, double* loss, Real* gmu, \
          double* gphi, double* grho) { \
    pair_nb(y, mu, phi, q, rho, fact, count, k, g, threads, loss, gmu, gphi, grho); \
}
EXPORT_NB(pair_nb32, float)
EXPORT_NB(pair_nb64, double)
"""


class NativePGF:
    """Threaded CPU evaluation of the same Frullani integrand and derivatives."""

    def __init__(self, compiler, scratch, threads):
        self.path = Path(scratch).resolve() / f"p4_pgf_{os.getpid()}.dll"
        self.threads = threads
        source = self.path.with_suffix(".cpp")
        Path(scratch).mkdir(exist_ok=True)
        source.write_text(_PGF_CPP, encoding="utf-8")
        self.lib = None
        try:
            binary = Path(compiler)
            env = dict(os.environ, PATH=str(binary.parent) + os.pathsep + os.environ.get("PATH", ""))
            subprocess.run([str(binary), "-B", str(binary.parent) + os.sep, "-std=c++17", "-O3", "-march=native", "-shared",
                            "-static", "-static-libgcc", "-static-libstdc++", str(source), "-o", str(self.path)],
                           check=True, capture_output=True, text=True, env=env)
            self.lib = ctypes.CDLL(str(self.path))
        finally:
            source.unlink(missing_ok=True)
            if self.lib is None:
                self.path.unlink(missing_ok=True)
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        self.lib.read_pgf.argtypes = [ptr]*3 + [integer]*6 + [ptr]*3
        self.lib.grad_pgf.argtypes = [ptr]*4 + [integer]*5 + [ptr]*2
        for name in ("pair_nb32", "pair_nb64"):
            fn = getattr(self.lib, name)
            fn.argtypes = [ptr]*6 + [integer]*4 + [ptr]*4
            fn.restype = None
        self.lib.read_pgf.restype = self.lib.grad_pgf.restype = None

    @staticmethod
    @lru_cache(maxsize=8)
    def nodes(order):
        u, w = integration_nodes(order)
        return np.column_stack((-np.expm1(-u), np.exp(-u)*-np.expm1(-CPM*u), w, w*np.exp(-u)))

    def readouts(self, mu, phi, panel, order, scales):
        mu, phi = np.ascontiguousarray(mu, dtype=np.float64), np.ascontiguousarray(phi, dtype=np.float64)
        nodes = self.nodes(order)
        wanted = ("log1p_cpm", "log1p_raw", "zero")
        arrays = {s: np.zeros((len(mu), panel)) for s in scales}
        mask = sum((1 << j) for j, s in enumerate(wanted) if s in arrays)
        pointers = [arrays[s].ctypes.data if s in arrays else None for s in wanted]
        self.lib.read_pgf(mu.ctypes.data, phi.ctypes.data, nodes.ctypes.data, len(mu), len(phi), panel,
                          len(nodes), self.threads, mask, *pointers)
        return arrays

    def pair_gradient(self, y, mu, phi, q, rho, factorial):
        mu = np.ascontiguousarray(mu)
        y, phi, q, rho = [np.ascontiguousarray(x, dtype=np.float64) for x in (y, phi, q, rho)]
        n, _, k, _, g = mu.shape
        fact = np.ascontiguousarray(gammaln(y+1) if factorial is None else factorial, dtype=np.float64)
        loss, gm, gp, gr = np.zeros(n), np.zeros_like(mu), np.zeros((n, g)), np.zeros(n)
        fn = self.lib.pair_nb32 if mu.dtype == np.float32 else self.lib.pair_nb64
        fn(*(a.ctypes.data for a in (y, mu, phi, q, rho, fact)), n, k, g, self.threads,
           *(a.ctypes.data for a in (loss, gm, gp, gr)))
        return float(loss.sum()), gm, gp.sum(axis=0).astype(mu.dtype), gr.astype(mu.dtype)

    def mse_gradient(self, mu, phi, q, target, order):
        shape, g = mu.shape, mu.shape[-1]
        dtype = mu.dtype
        mu = np.ascontiguousarray(mu.reshape(-1, g), dtype=np.float64)
        phi = np.ascontiguousarray(phi, dtype=np.float64)
        node = self.nodes(order)
        raw = self.readouts(mu, phi, g-1, order, ("log1p_cpm",))["log1p_cpm"]
        fitted = mean_native(raw.reshape(*shape[:-1], g-1).mean(axis=-2), q)
        error = fitted-target
        upstream = 2/error.size*error
        adj = q.T @ upstream if len(shape) == 3 else q[..., None]*upstream[:, None, :]
        adj = np.ascontiguousarray(np.repeat((adj/4)[..., None, :], 4, axis=-2).reshape(-1, g-1))
        dmu, dphi = np.zeros_like(mu), np.zeros_like(mu)
        self.lib.grad_pgf(mu.ctypes.data, phi.ctypes.data, node.ctypes.data, adj.ctypes.data,
                          len(mu), g, g-1, len(node), self.threads, dmu.ctypes.data, dphi.ctypes.data)
        return float(np.square(error).mean()), dmu.reshape(shape).astype(dtype), dphi.sum(axis=0).astype(dtype)

    def close(self):
        import _ctypes
        _ctypes.FreeLibrary(self.lib._handle)
        self.lib = None
        self.path.unlink(missing_ok=True)


def start_native_pgf(compiler, scratch, threads=32):
    global _NATIVE_PGF
    if _NATIVE_PGF is not None:
        raise ValueError("The P4 CPU quadrature kernel is already loaded")
    _NATIVE_PGF = NativePGF(compiler, scratch, threads)


def stop_native_pgf():
    global _NATIVE_PGF
    if _NATIVE_PGF is not None:
        _NATIVE_PGF.close()
        _NATIVE_PGF = None
