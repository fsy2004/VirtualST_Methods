"""Eq. 3–4: frozen capture, shared Gamma atoms and bracketed readouts."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import heapq
import math
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.linalg import solve_triangular

from ..v4.geometry import TissueGeometry
from ..v4.transport import _scipy_coo
from .dictionary import FloatArray, StateDictionary, _array

EPS = np.finfo(np.float64).eps

@dataclass(frozen=True)
class Placement:
    contrast: ArrayLike
    nuisance: ArrayLike
    covariance: ArrayLike
    blur_calibrated: bool
    supported: bool
    compartments: dict[str, tuple[sparse.spmatrix | ArrayLike, ...]]
    allocation: dict[str, ArrayLike]  # each [source, compartment, state]

@dataclass(frozen=True)
class Assay:
    size_um: float
    genes: tuple[str, ...]
    capture_classes: dict[str, str]
    native_kernel: dict[str, sparse.spmatrix | ArrayLike] | None = None

class MassTile(NamedTuple):
    sources: np.ndarray
    bins: np.ndarray
    values: FloatArray

@dataclass(frozen=True)
class CaptureOperator:
    n: FloatArray
    genes: tuple[str, ...]
    reference: tuple[sparse.csr_matrix, ...]
    placements: Mapping[str, tuple[tuple[sparse.csr_matrix, ...], FloatArray]]
    snr: tuple[float, ...]
    mode: str

    @property
    def windows(self) -> int:
        return self.reference[0].shape[0]

    def coefficient(self, gene: int, sources: slice, windows: ArrayLike, states: int) -> FloatArray:
        """Eq. 3 capture coefficient [source, window, state], for one gene block."""
        if self.genes[gene] not in self.placements:
            B = self.reference[gene][windows, :][:, sources].toarray().T
            return np.broadcast_to(B[..., None], (*B.shape, states))
        matrices, pi = self.placements[self.genes[gene]]
        if pi.shape[2] != states:
            raise ValueError("Placement states must match dictionary states")
        return sum(B[windows, :][:, sources].toarray().T[..., None] * pi[sources, c, None, :]
                   for c, B in enumerate(matrices))

    def mass_blocks(self, p: ArrayLike, dictionary: StateDictionary, *, source_block: int = 128,
                    gene_block: int = 32, window_block: int = 256) -> Iterator[MassTile]:
        p = _array(p)
        g, j = dictionary.D.shape
        if (dictionary.genes != self.genes or p.shape != (self.n.size, j) or np.any(p < 0)
                or min(source_block, gene_block, window_block) < 1):
            raise ValueError("Capture axes, mass or block sizes are invalid")
        for a0 in range(0, len(p), source_block):
            a = slice(a0, min(a0 + source_block, len(p)))
            weight = p[a] * self.n[a, None]
            for i0 in range(0, self.windows, window_block):
                windows = np.arange(i0, min(i0 + window_block, self.windows))
                for g0 in range(0, g, gene_block):
                    genes = np.arange(g0, min(g0 + gene_block, g))
                    values = [self.coefficient(k, a, windows, j) @
                              (weight * dictionary.D[k])[..., None] for k in genes]
                    yield MassTile(np.arange(a.start, a.stop),
                                   (windows[:, None] * g + genes).ravel(),
                                   np.stack(values, axis=2).reshape(len(weight), -1))

def _probabilities(matrix: sparse.spmatrix | ArrayLike) -> sparse.csr_matrix:
    result = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    if (not np.isfinite(result.data).all() or np.any(result.data < 0)
            or np.any(result.sum(axis=0) > 1 + 16 * EPS)):
        raise ValueError("Native capture probabilities must be nonnegative and sum to at most one")
    result.data.setflags(write=False)
    return result

def _gate(placement: Placement) -> tuple[bool, float]:
    X, N, cov = map(_array, (placement.contrast, placement.nuisance, placement.covariance))
    if (X.ndim != 2 or N.ndim != 2 or len(X) != len(N) or cov.shape != (len(X), len(X))
            or not np.array_equal(cov, cov.T)):
        raise ValueError("Invalid frozen contrast, nuisance or noise axes")
    cholesky = np.linalg.cholesky(cov)
    X, N = (solve_triangular(cholesky, m, lower=True) for m in (X, N))
    left, s, _ = np.linalg.svd(N, full_matrices=False)
    if s.size:
        basis = left[:, s > max(N.shape) * EPS * s[0]]
        Z = (X - basis @ (basis.T @ X)) * 0.20
    else:
        Z = X * 0.20
    singular = np.linalg.svd(Z, compute_uv=False)
    snr = float(singular[-1]) if singular.size and len(singular) == X.shape[1] else 0.
    rank_tol = 0.20 * max(Z.shape) * EPS * np.linalg.norm(X, ord="fro")
    return placement.blur_calibrated and placement.supported and snr >= 3 and snr > rank_tol, snr

def build_capture(geometry: TissueGeometry, placement: Placement | Iterable[Placement] | None,
                  assay: Assay) -> CaptureOperator:
    """Compile frozen mass-only or sequential nuclear/apical placement."""
    n = geometry.n.detach().cpu().double().numpy().copy()
    genes = tuple(assay.genes)
    if not math.isfinite(assay.size_um) or assay.size_um <= 0 or not genes or len(set(genes)) != len(genes):
        raise ValueError("Require positive native size and measured gene categories")
    capt = geometry.A_cap if isinstance(geometry.A_cap, dict) else {"": geometry.A_cap}
    ref = {key: _probabilities(_scipy_coo(value)) for key, value in capt.items()}
    if assay.native_kernel is not None:
        for kernel in assay.native_kernel.values():
            _probabilities(kernel)
    reference = tuple(ref[assay.capture_classes.get(gene, "")] for gene in genes)
    fitted, snr = {}, []
    candidates = (placement,) if isinstance(placement, Placement) else placement or ()
    for candidate in candidates:
        enabled, strength = _gate(candidate) if assay.size_um < 55 else (False, 0.)
        snr.append(strength)
        if not enabled:
            continue
        if set(candidate.compartments) != set(candidate.allocation):
            raise ValueError("Compartment and allocation gene categories must agree")
        for gene, kernels in candidate.compartments.items():
            g = genes.index(gene)
            matrices = tuple(map(_probabilities, kernels))
            pi = _array(candidate.allocation[gene]).copy()
            if (pi.ndim != 3 or pi.shape[:2] != (len(n), len(matrices)) or np.any(pi < 0)
                    or not np.allclose(pi.sum(axis=1), 1., atol=16*EPS, rtol=0)
                    or any(B.shape != reference[g].shape for B in matrices)):
                raise ValueError("Visible compartment fractions must be a source-state simplex")
            pi.setflags(write=False)
            fitted[gene] = matrices, pi
    n.setflags(write=False)
    return CaptureOperator(n, genes, reference, MappingProxyType(fitted), tuple(snr),
                           "placement" if fitted else "mass_only")

@dataclass(frozen=True)
class GammaAtoms:
    omega: sparse.spmatrix | ArrayLike  # [global field atom, source]
    r_c: float
    r_m: float
    rho: float

    def __post_init__(self) -> None:
        omega = sparse.csr_matrix(self.omega, dtype=np.float64, copy=True)
        params = _array([self.r_c, self.r_m, self.rho])
        if (min(params[:2]) <= 0 or not 0 <= self.rho <= 1
                or not np.isfinite(omega.data).all() or np.any(omega.data < 0)
                or not np.allclose(omega.sum(axis=0), 1., rtol=0, atol=16*EPS)):
            raise ValueError("Gamma shapes, mixture fraction or field partition are invalid")
        object.__setattr__(self, "omega", omega)
    def rates(self, sources: FloatArray) -> FloatArray:
        return np.concatenate((self.rho * sources, (1-self.rho) * (self.omega @ sources)), axis=0)

    @property
    def shape(self) -> FloatArray:
        m, a = self.omega.shape
        return np.repeat([self.r_c, self.r_m], [a, m])

Mass = ArrayLike | Iterable[MassTile]

def _totals(mass: Mass, atoms: GammaAtoms, weights: FloatArray) -> FloatArray:
    """Accumulate disjoint source/bin blocks before combining shared field atoms."""
    a, b = atoms.omega.shape[1], weights.shape[0]
    if isinstance(mass, (np.ndarray, list, tuple)) and (
            not isinstance(mass, (list, tuple)) or not len(mass) or not isinstance(mass[0], MassTile)):
        matrix = _array(mass)
        if matrix.shape != (a, b) or np.any(matrix < 0):
            raise ValueError("Mass must be nonnegative with shape [source, native bin]")
        return matrix @ weights
    total = np.zeros((a, weights.shape[1]))
    for sources, bins, values in mass:
        values = _array(values)
        if (values.shape != (len(sources), len(bins)) or np.any(values < 0)
                or np.any((sources < 0) | (sources >= a)) or np.any((bins < 0) | (bins >= b))):
            raise ValueError("Invalid capture tile axes or mass")
        np.add.at(total, sources, values @ weights[bins])
    return total

def _log_factor(x: FloatArray, r: FloatArray) -> FloatArray:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratio = x / r
        ordinary = np.where(ratio < EPS, x, r * np.log1p(ratio))
        return np.where(np.isinf(ratio), r * (np.log(x) - np.log(r) + np.log1p(r/x)), ordinary)

def log_pgf(mass: Mass, atoms: GammaAtoms, z: ArrayLike) -> float:
    z = _array(z)
    if z.ndim != 1 or np.any((z < 0) | (z > 1)):
        raise ValueError("Use one PGF evaluation argument in [0, 1] per native bin")
    source = _totals(mass, atoms, (1-z)[:, None])[:, 0]
    return -float(_log_factor(atoms.rates(source), atoms.shape).sum())

def _windows(n_bins: int, *windows: Iterable[int]) -> FloatArray:
    weight = np.zeros((n_bins, len(windows)))
    for j, bins in enumerate(windows):
        indices = np.asarray(tuple(bins))
        if indices.size and (indices.dtype.kind not in "iu" or np.any((indices < 0) | (indices >= n_bins))):
            raise ValueError("Native bin index out of range")
        weight[indices.astype(np.intp), j] = 1.
    return weight

def window_mean(mass: Mass, atoms: GammaAtoms, window: Iterable[int], n_bins: int) -> float:
    return float(_totals(mass, atoms, _windows(n_bins, window)).sum())

def window_zero_prob(mass: Mass, atoms: GammaAtoms, window: Iterable[int], n_bins: int) -> float:
    return math.exp(log_pgf(mass, atoms, 1 - _windows(n_bins, window)[:, 0]))

def cross_window_covariance(mass: Mass, atoms: GammaAtoms, left: Iterable[int],
                            right: Iterable[int], n_bins: int) -> float:
    left, right = set(left), set(right)
    A, B, common = _totals(mass, atoms, _windows(n_bins, left, right, left & right)).T
    r = np.sqrt(atoms.shape)
    return float(common.sum() + (atoms.rates(A)/r) @ (atoms.rates(B)/r))

def _down(x): return np.maximum(0., np.nextafter(x, -np.inf))

def _up(x): return np.nextafter(x, np.inf)

class _Interval(NamedTuple):
    """Nonnegative FP64 enclosure with outward-rounded arithmetic."""
    lo: FloatArray | float
    hi: FloatArray | float

    def __add__(a, b): return _Interval(_down(a.lo+b.lo), _up(a.hi+b.hi))

    def __mul__(a, b): return _Interval(_down(a.lo*b.lo), _up(a.hi*b.hi))

    def __truediv__(a, b): return _Interval(_down(a.lo/b.hi), _up(a.hi/b.lo))

    def sum(a, axis=-1):
        gamma = (np.shape(a.lo)[axis] + 1)*EPS
        return _Interval(_down(np.sum(a.lo, axis=axis)*(1-gamma)),
                         _up(np.sum(a.hi, axis=axis)/(1-gamma)))

    def log1p(a): return _elementary(np.log1p(a.lo), np.log1p(a.hi))

    def complement(a): return _elementary(-np.expm1(-a.lo), -np.expm1(-a.hi))

    def decay(a): return _elementary(np.exp(-a.hi), np.exp(-a.lo))

def _elementary(lo, hi) -> _Interval:
    # Same elementary-function contract as the V4 FP64 replay envelope.
    return _Interval(_down(lo - 8*np.spacing(lo)), _up(hi + 8*np.spacing(hi)))
def _point(x): return _Interval(x, x)


# Rounded nodes/weights of 3-point Gauss–Legendre and 3-point left Gauss–Radau on [0,1].
_NODES = np.array([.11270166537925831, .5, .8872983346207417, 0., .3550510257216822, .8449489742783178])
_WEIGHTS = np.array([5/18, 4/9, 5/18, 1/9, .5124858261884216, .3764030627004673])

def _integral(y: _Interval, lib: _Interval, r: FloatArray, q: _Interval, tol: float,
              cpm: bool) -> tuple[float, float]:
    mean_upper = y.sum().hi
    C = 10_000. if cpm else 1.
    delta = float(_down((tol / 4) * (q.lo / C) / mean_upper))
    T = 1.
    while _up(_point(T).decay().hi / T) > tol/4:
        T *= 2.
    delta = min(delta, T/2)
    tail = _up(((_point(C) * _point(mean_upper) * _point(delta)) / q).hi
               + _up(_point(T).decay().hi / T))
    if delta <= 0:
        return 0., math.inf

    def bracket(left: float, right: float) -> tuple[float, float]:
        width = _Interval(_down(right-left), _up(right-left))
        t = _point(left) + width * _elementary(_NODES[:, None], _NODES[:, None])
        times = _Interval(t.lo[:, 0], t.hi[:, 0])
        f = t.complement()
        base = lib*f if cpm else _point(0.)
        extra = y*t.decay()*(_point(C)*t).complement() if cpm else y*f
        shift = (_point(r)*(extra/(_point(r)+base)).log1p()).sum()
        logbase = (_point(r)*(base/_point(r)).log1p()).sum() if cpm else times
        factor = logbase.decay()*shift.complement()/(q*times)
        weighted = width * _elementary(_WEIGHTS, _WEIGHTS) * factor
        return float(_point(weighted.lo[:3]).sum().lo), float(_point(weighted.hi[3:]).sum().hi)
    heap = []
    def push(left: float, right: float) -> None:
        lo, hi = bracket(left, right)
        heapq.heappush(heap, (lo-hi, left, right, lo, hi))

    left = delta
    while left < T:
        right = min(2*left, T)
        push(left, right)
        left = right
    for _ in range(8192):
        lo = float(_down(math.fsum(row[3] for row in heap)))
        hi = float(_up(_up(math.fsum(row[4] for row in heap)) + tail))
        if not math.isfinite(hi):
            return 0., math.inf
        if hi-lo <= tol:
            return lo, hi
        _, left, right, _, _ = heapq.heappop(heap)
        mid = left + (right-left)/2
        if not left < mid < right:
            break
        push(left, mid)
        push(mid, right)
    return lo, hi

@dataclass(frozen=True)
class Readouts:
    q: float
    m_raw: float
    p0: float
    log1p_raw: tuple[float, float]
    m_log_cpm_pos: tuple[float, float] | None
    status: str


def readouts(mass: Mass, atoms: GammaAtoms, window: Iterable[int], gene: Iterable[int],
             n_bins: int, tol: float = 1e-6) -> Readouts:
    """Return enclosing intervals for both logs, with structural zero handling."""
    window, gene = set(window), set(gene)
    if not gene <= window or not 0 < tol < 1:
        raise ValueError("Gene bins must be inside the library and tolerance in (0, 1)")
    Y, L = _totals(mass, atoms, _windows(n_bins, gene, window)).T
    y, lib, r = atoms.rates(Y), atoms.rates(L), atoms.shape
    q = float(-np.expm1(-_log_factor(lib, r).sum()))
    # Bound both reductions and Gamma weights, including subnormal products.
    ops = 2*n_bins + 2*len(L) + 8
    allowance = ops*np.nextafter(0., 1.)
    def enclose_rate(x: FloatArray) -> _Interval:
        return _Interval(_down(_down(x*(1-ops*EPS))-allowance),
                         _up(_up(x/(1-ops*EPS))+allowance))
    y_bounds, lib_bounds = enclose_rate(y), enclose_rate(lib)
    q_interval = (_point(r)*(lib_bounds/_point(r)).log1p()).sum().complement()
    raw = _integral(y_bounds, lib_bounds, r, _point(1.), tol, False) if np.any(Y) else (0., 0.)
    cpm = None
    if q > 0.:
        cpm = (0., 0.) if not np.any(Y) else (
            _integral(y_bounds, lib_bounds, r, q_interval, tol, True)
            if q_interval.lo > 0 else (0., math.inf))
    valid = (q > 0 or not np.any(L)) and all(x[1]-x[0] <= tol for x in (raw, cpm) if x is not None)
    status = "certified" if valid else "uncertified"
    return Readouts(q, float(Y.sum()), math.exp(-_log_factor(y, r).sum()), raw, cpm, status)
