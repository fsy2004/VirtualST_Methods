"""Finite native Gaussian-mixture law for the C7 Euclidean lift prototype.

This module evaluates a specified law. It does not fit a predictor, observe a
fine-resolution target, or implement a calibrated N3 report-selection policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr, logsumexp


def _finite_array(value: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional real array")
    return array


def _positive_covariances(value: object, count: int, dimension: int,
                          tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    covariances = _finite_array(value, "covariances", 3)
    if covariances.shape != (count, dimension, dimension):
        raise ValueError("covariances have incompatible shape")
    if not np.allclose(covariances, covariances.transpose(0, 2, 1),
                       rtol=0.0, atol=tolerance):
        raise ValueError("covariances must be symmetric")
    # Do not silently symmetrize or add a variance floor.
    if not np.array_equal(covariances, covariances.transpose(0, 2, 1)):
        raise ValueError("covariances must be exactly symmetric in storage")
    try:
        factors = np.linalg.cholesky(covariances)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariances must be positive definite") from exc
    return covariances, factors


@dataclass(frozen=True)
class NativeGaussianMixture:
    """Mixture on measured native support, with an H&E-only point mean ``mu``.

    ``component_means`` has shape (K,d), ``covariances`` (K,d,d), and
    ``probabilities`` (K,). All covariances are strictly positive definite.
    The direct native constructor is the equality control for a derived lift.
    """

    mu: np.ndarray
    probabilities: np.ndarray
    component_means: np.ndarray
    covariances: np.ndarray
    tolerance: float = 1e-10
    _cholesky: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tolerance = float(self.tolerance)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        mu = _finite_array(self.mu, "mu", 1)
        if mu.size == 0:
            raise ValueError("native dimension must be positive")
        means = _finite_array(self.component_means, "component_means", 2)
        weights = _finite_array(self.probabilities, "probabilities", 1)
        if means.shape[0] == 0 or means.shape[1] != mu.size or weights.shape != (means.shape[0],):
            raise ValueError("mixture means or probabilities have incompatible shape")
        if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=tolerance):
            raise ValueError("probabilities must be nonnegative and normalized")
        covariances, factors = _positive_covariances(
            self.covariances, means.shape[0], mu.size, tolerance)
        for name, array in (("mu", mu), ("probabilities", weights),
                            ("component_means", means), ("covariances", covariances),
                            ("_cholesky", factors)):
            frozen = np.array(array, copy=True)
            frozen.flags.writeable = False
            object.__setattr__(self, name, frozen)
        object.__setattr__(self, "tolerance", tolerance)

    @classmethod
    def from_native_parameters(cls, mu: object, probabilities: object,
                               component_means: object, covariances: object,
                               *, tolerance: float = 1e-10) -> NativeGaussianMixture:
        """Construct the equally informed direct native-mixture control."""
        return cls(mu, probabilities, component_means, covariances, tolerance)

    @property
    def mean(self) -> np.ndarray:
        """Return the (possibly direct-parameterized) mixture mean."""
        return self.probabilities @ self.component_means

    def pushforward(self, row: object) -> tuple[np.ndarray, np.ndarray]:
        """Component means and variances of one physical linear native query."""
        a = _finite_array(row, "query row", 1)
        if a.shape != self.mu.shape:
            raise ValueError("query row has incompatible native dimension")
        means = self.component_means @ a
        variances = np.sum(np.matmul(self._cholesky.transpose(0, 2, 1), a) ** 2,
                           axis=1)
        return means, variances

    def margin_tail_probability(self, row: object, tau: float) -> float:
        """Exact P(|a(Y-mu)| > tau) under this finite normal mixture.

        Uses logarithmic normal CDF/survival tails. A zero query has a
        deterministic zero-variance pushforward and therefore probability 0.
        """
        margin = float(tau)
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("tau must be finite and nonnegative")
        means, variances = self.pushforward(row)
        baseline = float(np.dot(np.asarray(row, dtype=np.float64), self.mu))
        shifted = means - baseline
        tails = np.empty_like(shifted)
        deterministic = variances == 0.0
        tails[deterministic] = (np.abs(shifted[deterministic]) > margin).astype(float)
        if np.any(~deterministic):
            scales = np.sqrt(variances[~deterministic])
            lower = (-margin - shifted[~deterministic]) / scales
            upper = (margin - shifted[~deterministic]) / scales
            tails[~deterministic] = np.exp(log_ndtr(lower)) + np.exp(log_ndtr(-upper))
        return float(np.clip(self.probabilities @ tails, 0.0, 1.0))

    def logpdf(self, observations: object) -> np.ndarray:
        """Stable log density for an (n,d) batch of measured native fields."""
        values = _finite_array(observations, "observations", 2)
        if values.shape[1] != self.mu.size:
            raise ValueError("observations have incompatible native dimension")
        n, dimension = values.shape
        terms = np.full((self.probabilities.size, n), -np.inf)
        for k, weight in enumerate(self.probabilities):
            if weight == 0:
                continue
            whitened = solve_triangular(self._cholesky[k],
                                        (values - self.component_means[k]).T,
                                        lower=True, check_finite=False)
            log_det = 2.0 * np.log(np.diag(self._cholesky[k])).sum()
            terms[k] = (np.log(weight) - 0.5 *
                        (dimension * np.log(2.0 * np.pi) + log_det +
                         np.sum(whitened ** 2, axis=0)))
        return logsumexp(terms, axis=0)


def from_lift(H: object, L0: object, N: object, warps: object, mu: object,
              probabilities: object, gamma: float, omega: object,
              *, tolerance: float = 1e-10) -> NativeGaussianMixture:
    """Compile the C7 lift law without fitting or changing the declared basis.

    H:(d,m), L0:(m,d), N:(m,q), warps:(K,m,m). The Euclidean identities
    H L0=I, H N=0 and N.T N=I are validated to ``tolerance``. ``q=0`` is
    supported. A physical/area-weighted metric needs a separate interface.
    """
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    h = _finite_array(H, "H", 2)
    lift = _finite_array(L0, "L0", 2)
    null = _finite_array(N, "N", 2)
    operators = _finite_array(warps, "warps", 3)
    base = _finite_array(mu, "mu", 1)
    noise = _finite_array(omega, "omega", 2)
    scale = float(gamma)
    d, m = h.shape
    if d == 0 or m == 0 or lift.shape != (m, d) or null.shape[0] != m or \
            operators.shape[0] == 0 or operators.shape[1:] != (m, m) or \
            base.shape != (d,) or noise.shape != (d, d):
        raise ValueError("lift arrays have incompatible or empty shapes")
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("gamma must be finite and nonnegative")
    if not np.allclose(h @ lift, np.eye(d), rtol=0.0, atol=tol):
        raise ValueError("H L0 must equal native identity")
    if not np.allclose(h @ null, 0.0, rtol=0.0, atol=tol):
        raise ValueError("H N must equal zero")
    if not np.allclose(null.T @ null, np.eye(null.shape[1]), rtol=0.0, atol=tol):
        raise ValueError("N columns must be Euclidean orthonormal")
    if not np.array_equal(noise, noise.T):
        raise ValueError("omega must be exactly symmetric in storage")
    try:
        np.linalg.cholesky(noise)
    except np.linalg.LinAlgError as exc:
        raise ValueError("omega must be positive definite") from exc
    weights = _finite_array(probabilities, "probabilities", 1)
    if weights.shape != (operators.shape[0],):
        raise ValueError("one probability is required per warp")
    shifts = np.stack([h @ operator @ lift @ base for operator in operators])
    centered = base + shifts - weights @ shifts
    projected = np.stack([h @ operator @ null for operator in operators])
    covariances = noise + scale ** 2 * np.matmul(projected,
                                                  projected.transpose(0, 2, 1))
    return NativeGaussianMixture(base, weights, centered, covariances, tol)
