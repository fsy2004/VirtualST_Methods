"""Proper mean risk and zero-allowing NB–DM Frullani readouts."""

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dctn
from scipy.linalg import eigh_tridiagonal
import torch
from torch import Tensor


def _poisson_deviance(y: Tensor, mu: Tensor) -> Tensor:
    positive = y > 0
    target = torch.where(positive, y, 1.)
    relative = (mu - y) / target
    close = positive & (relative.abs() < .5)
    r = torch.where(close, relative, 0.)
    series = r.square() * (.5 + r * (-1/3 + r * (.25 + r * (-.2 + r / 6))))
    local = target * torch.where(r.abs() < 1e-4, series, r - torch.log1p(r))
    regular = torch.where(positive & ~close, mu, 1.)
    distant = y * (target.log() - regular.log()) - y + mu
    return torch.where(close, local, distant)


def weighted_poisson_deviance(Y: Tensor, mu: Tensor, a_g: Tensor, slide_weight=1.,
                              *, window_weights: Tensor | None = None) -> Tensor:
    """Mean window risk plus a matched weighted slide-mean risk.

    Y and mu are [window, gene] or [gene] for a single window. Use
    slide_weight=0 for window risk alone. Reduction is the window-weighted
    mean of gene sums; the aggregate uses exactly the same window weights.
    """
    if Y.shape != mu.shape or Y.ndim not in (1, 2) or a_g.shape != Y.shape[-1:]:
        raise ValueError("Counts, means, and gene weights must share the gene axis")
    if not ((a_g > 0).all() and torch.isfinite(a_g).all() and (Y >= 0).all()
            and (mu >= 0).all() and slide_weight >= 0):
        raise ValueError("Require positive gene weights and nonnegative counts and means")
    y, mean = Y.to(mu).reshape(-1, Y.shape[-1]), mu.reshape(-1, mu.shape[-1])
    a_g = a_g.to(mu)
    if window_weights is None:
        omega = mean.new_full((y.shape[0],), 1. / y.shape[0])
    else:
        from .geometry import OrthogonalSlideProjection
        omega = OrthogonalSlideProjection(window_weights).omega_s.to(mean)
        if omega.shape != y.shape[:1]:
            raise ValueError("Window weights must match the scored windows")
    active = omega > 0
    y, mean, omega = y[active], mean[active], omega[active]
    risk = (omega * (_poisson_deviance(y, mean) * a_g).sum(-1)).sum()
    if slide_weight:
        target, prediction = omega @ y, omega @ mean
        risk = risk + slide_weight * (_poisson_deviance(target, prediction) * a_g).sum()
    return risk


def compute_other_genes_weight(a_panel, mean_panel, mean_other):
    """Match the mean-scale panel curvature to the collapsed assay category."""
    if len(a_panel) == 0 or len(a_panel) != len(mean_panel) or not mean_other > 0:
        raise ValueError("Curvature matching needs a nonempty panel and positive other mean")
    return (a_panel * mean_panel).sum() / (len(a_panel) * mean_other)


class NBReadouts(NamedTuple):
    m_raw: float
    m_log_raw: float
    m_log_cpm_pos: float | None
    q_pos: float
    p_zero: float


def _validate(s, p, kappa, alpha, C0):
    if (not all(map(math.isfinite, (s, p, kappa, alpha, C0)))
            or s < 0 or not 0 <= p <= 1 or min(kappa, alpha, C0) <= 0):
        raise ValueError("Invalid NB–DM parameters")


@lru_cache(maxsize=24)
def _gauss_beta(a, b, order):
    """Normalized shifted Jacobi rule via the symmetric three-term recurrence."""
    total = a + b
    j = np.arange(1, order, dtype=np.float64)
    v = 2*j + total - 2
    diagonal = np.r_[a / total, .5 * (1. + (a-b)*(total-2) / (v*(v+2)))]
    off_diagonal = np.empty_like(j)
    off_diagonal[0] = math.sqrt((a/total)*(b/total) / (total+1))
    v, j = v[1:], j[1:]
    off_diagonal[1:] = np.sqrt(
        j*(j+a-1)*(j+b-1)*(j+total-2) / (v*v*(v-1)*(v+1)),
    )
    nodes, eigenvectors = eigh_tridiagonal(diagonal, off_diagonal, lapack_driver="stev")
    weights = eigenvectors[0]**2
    return nodes.clip(0., 1.), weights / weights.sum()


def _normalized_gap(base, increment, ratio, kappa):
    """(base^-k - (base+increment)^-k)/g0, with ratio=increment/g0."""
    relative = increment / base
    if kappa == 3.:
        inverse = 1. / (1. + relative)
        return (ratio / base**4) * inverse * (1. + inverse + inverse**2)
    safe = np.where(relative == 0, 1., relative)
    quotient = -np.expm1(-kappa * np.log1p(relative)) / safe
    return ratio * base**(-kappa-1) * np.where(relative == 0., kappa, quotient)


def _frullani_kernels(x, y, kappa, C0, *, step, begin, end):
    """Normalized F_R and F_C on the V3 log-t trapezoid nodes."""
    t = np.exp(step * np.arange(begin, end+1, dtype=np.float64))[None, :]
    w = np.exp(-t)
    r, c = -np.expm1(-t), -np.expm1(-C0 * t)
    x, y = np.broadcast_arrays(x, y)
    shape = x.shape
    x, y = x.reshape(-1, 1), y.reshape(-1, 1)
    ex, sy = np.exp(x), np.expm1(y)
    if kappa == 3.:
        iy = np.exp(-y)
        ratio = 1. / (iy + iy**2 + iy**3)
    else:
        denom = -np.expm1(-kappa*y)
        ratio = np.divide(sy, denom, out=np.full_like(y, 1./kappa), where=y != 0)
    raw = _normalized_gap(1., r*sy, r*ratio, kappa)
    cpm = _normalized_gap(w + r*ex, w*c*sy, w*c*ratio, kappa)
    return np.stack((
        (step * np.sum(raw*w, axis=-1)).reshape(shape),
        (step * np.sum(cpm, axis=-1)).reshape(shape),
    ), axis=-1)


def _beta_enclosure(evaluate, p, alpha, *, tolerance, evaluation_error):
    """Bracket the three Bernstein functions with Gauss and left Radau.

    Odd derivatives are nonnegative and even derivatives nonpositive for the
    PGF gap and therefore for the log readout integrals. The upper Gaussian
    and lower Radau rules retain this ordering. evaluate(0) is zero.
    """
    if p == 0. or p == 1.:
        value = evaluate(np.array([p]))[0]
        return value, np.broadcast_to(evaluation_error, value.shape).copy(), 0
    a, b = alpha*p, alpha*(1.-p)
    for order in (16, 32, 64, 128, 256, 512, 1024, 2048):
        nodes, weights = _gauss_beta(a, b, order)
        shifted, shifted_weights = _gauss_beta(a+1., b, order-1)
        upper = weights @ evaluate(nodes)
        lower = (p * shifted_weights / shifted) @ evaluate(shifted)
        radius = (upper - lower) * .5 + evaluation_error
        if np.any(radius < 0):
            raise ArithmeticError("Beta quadrature exceeded its evaluation error budget")
        if radius.max() <= tolerance:
            return (upper + lower) * .5, radius, order
    raise ArithmeticError("Beta quadrature did not close the requested error enclosure")


def _readouts(s, p, kappa, x, q, C0, estimate):
    p_zero = math.exp(-kappa*x) if p == 1. else max(0., 1. - float(estimate[2]))
    cpm = math.log1p(C0) if p == 1. else float(estimate[1])
    return NBReadouts(s*p, float(estimate[0]), cpm, q, p_zero)


def _small_depth_readout(s, p, C0):
    # First-order singleton limit. The omitted conditional mass at L>=2
    # is O(s*(1+1/kappa)); its CPM contribution is bounded by log1p(C0).
    return NBReadouts(s*p, (s*p)*math.log(2.), p*math.log1p(C0), s, 1.)


def exact_nb_dm_frullani_oracle(s, p, kappa, alpha, C0=1e4):
    """Evaluate the defining normalized kernels to sub-1e-10 absolute precision."""
    _validate(s, p, kappa, alpha, C0)
    if s == 0.:
        return NBReadouts(0., 0., None, 0., 1.)
    x = math.log1p(s/kappa)
    q = -math.expm1(-kappa*x)
    if s < 1e-14 * min(1., kappa):
        return _small_depth_readout(s, p, C0)
    # The analytic-strip discretization error is negligible at step 1/8.
    # At the left endpoint bound the missing normalized contribution using
    # log1p(C0 Y/L) and E[Y | Y>0]; the right tail decays exponentially in t.
    step = .125
    begin = math.floor((-52. - math.log1p(s) - math.log1p(C0/1e4)) / step)
    end = 32

    def evaluate(u):
        y = np.log1p((s/kappa) * u)
        g0 = -np.expm1(-kappa*y)
        kernels = _frullani_kernels(x, y, kappa, C0, step=step, begin=begin, end=end)
        return np.column_stack((kernels[:, 0]*g0, kernels[:, 1]*(g0/q), g0))

    estimate, _, _ = _beta_enclosure(evaluate, p, alpha, tolerance=6e-11,
                                     evaluation_error=8e-12)
    return _readouts(s, p, kappa, x, q, C0, estimate)


class CertifiedPGFTable:
    """V3 two-kernel Lobatto table for the V4 single-window NB–DM law.

    Overlapping degree-26 tiles blend with a C1 partition of unity. The
    certified shape and CPM scale are kappa=3 and C0=10000. Alpha controls
    runtime Beta quadrature and is independent of the table coefficients.
    """

    blocks = 24
    degree = 26
    outer_error = 2.09e-9
    interpolation_error = 2.05e-8
    rounding_budget = 2.0e-8
    kernel_error = outer_error + interpolation_error + rounding_budget
    beta_tolerance = 2e-6

    def __init__(self, kappa=3., alpha=4., s_max=35768., C0=1e4):
        _validate(s_max, 0., kappa, alpha, C0)
        if kappa != 3. or C0 != 1e4 or not 0. < s_max <= 35768.:
            raise ValueError("The V3 table envelope requires kappa=3, C0=1e4, 0<s_max<=35768")
        self.kappa, self.alpha, self.s_max, self.C0 = kappa, alpha, s_max, C0
        self.x_max = math.log1p(s_max/kappa)
        self.width = self.x_max / self.blocks
        self.overlap = self.width / 8.
        boundaries = np.linspace(0., self.x_max, self.blocks+1)
        self.lower = (boundaries[:-1] - self.overlap).clip(min=0.)
        self.upper = (boundaries[1:] + self.overlap).clip(max=self.x_max)
        cheb = np.cos(np.linspace(0., math.pi, self.degree+1))
        nodes = (self.lower[:, None] + .5*(cheb+1.)*(self.upper-self.lower)[:, None])
        self.coefficients = np.empty((self.blocks, self.blocks, self.degree+1, self.degree+1, 2))
        self._build(nodes)

    def _build(self, nodes):
        steps = dict(step=.25, begin=-160, end=12)
        # Explicit cosine transform independently checks the FFT coefficients.
        count = self.degree+1
        index = np.arange(count)
        angles = (np.outer(index, index) % (2*self.degree)) * (math.pi/self.degree)
        transform = (2./self.degree)*np.cos(angles)
        transform[[0, -1], :] *= .5
        transform[:, [0, -1]] *= .5
        eps = np.finfo(np.float64).eps
        lebesgue = 1.+(2./math.pi)*math.log(count)
        self.max_rounding_envelope = 0.
        for block, x in enumerate(nodes):
            for y_block, y in enumerate(nodes):
                values = _frullani_kernels(x[:, None], y[None, :], self.kappa, self.C0, **steps)
                coeff = dctn(values, type=1, axes=(0, 1)) / self.degree**2
                coeff[[0, -1], :, :] *= .5
                coeff[:, [0, -1], :] *= .5
                replay = transform @ values.transpose(2, 0, 1) @ transform.T
                discrepancy = np.abs(replay - coeff.transpose(2, 0, 1)).sum((1, 2)).max()
                # Conservative FP64 bounds for the positive rational kernel
                # (173 nodes), two length-27 cosine transforms, and recurrence/
                # contraction roundoff. Elementary functions assume <=8 ulps.
                scale = 1.+np.abs(values).max()
                node_error = 768*eps*scale*lebesgue**2
                transform_error = 8*(count+64)*eps*scale*count**2
                coefficient_mass = np.abs(coeff).sum((0, 1)).max()
                evaluation_error = 128*eps*count**2*(1.+coefficient_mass)
                envelope = discrepancy + node_error + transform_error + evaluation_error
                self.max_rounding_envelope = max(self.max_rounding_envelope, float(envelope))
                self.coefficients[block, y_block] = coeff
        if self.max_rounding_envelope > self.rounding_budget:
            raise ArithmeticError("Lobatto tiles exceed the coefficient and rounding budget")

    @property
    def nbytes(self):
        """FP64 coefficients and per-axis block interval arrays."""
        return self.coefficients.nbytes + self.lower.nbytes + self.upper.nbytes

    def _tiles(self, value):
        primary = np.minimum((value/self.width).astype(int), self.blocks-1)
        boundary = np.rint(value/self.width).astype(int).clip(1, self.blocks-1)
        right = .5 + (value - boundary*self.width)/(2*self.overlap)
        alpha = right.clip(0., 1.)
        blend = alpha**2 * (3.-2.*alpha)
        return np.where((right > 0.) & (right < 1.), boundary-1, primary), boundary, blend, right

    def kernels(self, x, y):
        """Interpolate broadcastable physical log-depth and log-gene masses."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if not (np.all(y >= 0.) and np.all(y <= x) and np.all(x <= self.x_max)):
            raise ValueError("Kernel coordinates must be inside 0 <= y <= x <= x_max")
        bx, cx, wx, rx = self._tiles(x.ravel())
        by, cy, wy, ry = self._tiles(y.ravel())
        wx = np.where((rx > 0.) & (rx < 1.), wx, 0.)
        wy = np.where((ry > 0.) & (ry < 1.), wy, 0.)
        result = np.zeros((x.size, 2))
        for rows, x_weights in ((bx, 1.-wx), (cx, wx)):
            for cols, y_weights in ((by, 1.-wy), (cy, wy)):
                weight = x_weights*y_weights
                live = weight > 0
                if not live.any():
                    continue
                i, j = rows[live], cols[live]
                ax = 2*(x.ravel()[live] - self.lower[i])/(self.upper[i] - self.lower[i]) - 1.
                ay = 2*(y.ravel()[live] - self.lower[j])/(self.upper[j] - self.lower[j]) - 1.
                vx, vy = chebvander(ax, self.degree), chebvander(ay, self.degree)
                result[live] += weight[live, None] * np.einsum(
                    "ni,nijr,nj->nr", vx, self.coefficients[i, j], vy, optimize=True,
                )
        return result.reshape(x.shape + (2,))

    def evaluate_with_error(self, s, p):
        """Return readouts, radii (log raw, log CPM+, P(Y=0)), and rule order."""
        _validate(s, p, self.kappa, self.alpha, self.C0)
        if s == 0. or p == 0.:
            q = -math.expm1(-self.kappa*math.log1p(s/self.kappa))
            if 0. < s < 1e-14 * min(1., self.kappa):
                q = s
            return NBReadouts(0., 0., 0. if s > 0. else None, q, 1.), np.zeros(3), 0
        if s > self.s_max:
            exact = exact_nb_dm_frullani_oracle(s, p, self.kappa, self.alpha, self.C0)
            return exact, np.full(3, 1e-10), 0
        x = math.log1p(s/self.kappa)
        q = -math.expm1(-self.kappa*x)
        if s < 1e-14 * min(1., self.kappa):
            radius = (1.+1./self.kappa) * s * math.log1p(self.C0)
            return _small_depth_readout(s, p, self.C0), np.full(3, radius), 0

        def evaluate(u):
            y = np.minimum(np.log1p((s/self.kappa)*u), x)
            g0 = -np.expm1(-self.kappa*y)
            values = self.kernels(x, y)
            return np.column_stack((values[:, 0]*g0, values[:, 1]*(g0/q), g0))

        error = np.array([self.kernel_error*q + 8e-12, self.kernel_error + 8e-12, 8e-12])
        estimate, radius, order = _beta_enclosure(evaluate, p, self.alpha,
                                                  tolerance=self.beta_tolerance,
                                                  evaluation_error=error)
        if p == 1.:
            radius[1:] = 0.
        return _readouts(s, p, self.kappa, x, q, self.C0, estimate), radius, order

    def __call__(self, s, p):
        return self.evaluate_with_error(s, p)[0]

