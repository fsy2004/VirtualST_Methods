"""Eq. 1: frozen expression states and local information diagnostics."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import null_space
from scipy.optimize import LinearConstraint, linprog, minimize

FloatArray = NDArray[np.float64]


def _array(value: ArrayLike) -> FloatArray:
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Expected finite FP64 inputs")
    return result


@dataclass(frozen=True)
class DictionaryReferences:
    """Frozen training-fold calibration, with baseline in reference RNA units."""

    baseline: ArrayLike                 # [gene, lineage]
    cis: ArrayLike                      # [gene, lineage, cis direction]
    trans: ArrayLike                    # [gene, lineage, trans direction]
    stoichiometry: ArrayLike            # [gene, pool]
    donors: tuple[str, ...]
    source_hashes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DictionarySpec:
    genes: tuple[str, ...]
    lineages: tuple[str, ...]
    state_lineage: ArrayLike            # [state], zero-based
    tumor: ArrayLike                    # [state], indicator
    u: ArrayLike                        # [state, cis direction]
    v: ArrayLike                        # [state, trans direction]
    loads: ArrayLike                    # [state, pool]
    units: str = "reference RNA units"


@dataclass(frozen=True)
class StateDictionary:
    D: FloatArray
    genes: tuple[str, ...]
    lineages: tuple[str, ...]
    state_lineage: NDArray[np.intp]
    tumor: NDArray[np.bool_]
    u: FloatArray
    v: FloatArray
    units: str
    support: NDArray[np.bool_]
    stoichiometry: FloatArray
    loads: FloatArray
    baseline_loads: FloatArray
    donors: tuple[str, ...]
    source_hashes: tuple[str, ...]
    content_sha256: str


def _baseline_loads(baseline: FloatArray, nu: FloatArray) -> FloatArray:
    """Maximize attributable RNA, then minimize the squared pool loads."""
    loads = np.zeros((baseline.shape[1], nu.shape[1]))
    for k, expression in enumerate(baseline.T):
        eligible = ~np.any(nu[expression == 0] > 0, axis=0)
        if not eligible.any():
            continue
        pools = nu[:, eligible]
        mass = pools.sum(axis=0)
        fit = linprog(-mass, A_ub=pools, b_ub=expression, method="highs")
        if not fit.success:
            raise ArithmeticError(f"Baseline pool LP failed: {fit.message}")
        optimum = mass @ fit.x
        if optimum == 0:
            continue
        # Parameterize the optimal face and remove rows already imposed by its
        # total-mass equality, including duplicate saturated stoichiometry rows.
        x0 = fit.x
        basis = null_space(mass[None, :])
        x = x0
        if basis.shape[1]:
            projected = pools @ basis
            variable = np.linalg.norm(projected, axis=1) > (
                32 * np.finfo(float).eps * np.linalg.norm(pools, axis=1))
            reduced = np.vstack((projected[variable], -basis))
            rhs = np.r_[expression[variable] - pools[variable] @ x0, x0]
            linear = basis.T @ x0
            fit_l2 = minimize(
                lambda z: 0.5 * (z @ z) + linear @ z, np.zeros(basis.shape[1]),
                jac=lambda z: z + linear, method="SLSQP",
                constraints=[LinearConstraint(reduced, -np.inf, rhs)],
                options={"ftol": 1e-13},
            )
            if not fit_l2.success:
                raise ArithmeticError(f"Minimum-norm pool allocation failed: {fit_l2.message}")
            x = np.maximum(x0 + basis @ fit_l2.x, 0.)
        tol = 1e-10 * (1 + np.max(expression))
        optimality = linprog(x, A_ub=pools, b_ub=expression, A_eq=mass[None, :],
                             b_eq=[optimum], method="highs")
        if (not optimality.success or abs(mass @ x - optimum) > tol
                or np.max(pools @ x - expression) > tol
                or x @ (x - optimality.x) > 1e-10 * (1 + x @ x)):
            raise ArithmeticError("Minimum-norm pool allocation failed feasibility or optimality")
        loads[k, eligible] = x
    return loads


def build_dictionary(refs: DictionaryReferences, split: Sequence[str],
                     spec: DictionarySpec) -> StateDictionary:
    """Compile calibrated reference arrays and observed joint state coordinates.

    split lists held-out donor IDs. Reference calibration and state selection
    precede this pure array builder.
    """
    if set(refs.donors).intersection(split):
        raise ValueError("Held-out donor in dictionary calibration")
    genes, lineages = tuple(spec.genes), tuple(spec.lineages)
    g, k = len(genes), len(lineages)
    if not g or not k or len(set(genes)) != g or len(set(lineages)) != k:
        raise ValueError("Gene and lineage IDs must be nonempty and unique")
    baseline, C, T, nu = map(_array, (refs.baseline, refs.cis, refs.trans, refs.stoichiometry))
    index, tumor = np.asarray(spec.state_lineage), np.asarray(spec.tumor)
    u, v, loads = map(_array, (spec.u, spec.v, spec.loads))
    j = index.size
    if (not j or index.shape != (j,) or index.dtype.kind not in "iu"
            or np.any((index < 0) | (index >= k))
            or tumor.shape != (j,) or not np.isin(tumor, [0, 1]).all()
            or baseline.shape != (g, k) or nu.ndim != 2 or nu.shape[0] != g
            or loads.shape != (j, nu.shape[1]) or u.ndim != 2 or v.ndim != 2
            or u.shape[0] != j or v.shape[0] != j
            or C.shape != (g, k, u.shape[1]) or T.shape != (g, k, v.shape[1])):
        raise ValueError("Inconsistent dictionary axes")
    if (np.any(baseline < 0) or np.any(loads < 0) or np.any(nu < 0)
            or np.any(nu.sum(axis=0) == 0)):
        raise ValueError("Require nonnegative references, loads and nonempty pools")
    support = baseline[:, index] > 0
    if np.any(((nu > 0).T @ ~support).T & (loads > 0)):
        raise ValueError("A pool containing a structural zero must be closed")
    A0 = _baseline_loads(baseline, nu)
    free = np.maximum(baseline - nu @ A0.T, 0)[:, index]
    log_fold = (np.einsum("gjl,jl->gj", C[:, index], u * tumor[:, None])
                + np.einsum("gjl,jl->gj", T[:, index], v))
    D = np.zeros_like(free)
    positive = free > 0
    D[positive] = np.exp(np.log(free[positive]) + log_fold[positive])
    D += nu @ loads.T
    if not np.isfinite(D).all():
        raise ValueError("State expression exceeds FP64 range")
    arrays = [D, index.astype(np.intp), tumor.astype(bool), u, v, support, nu, loads, A0]
    digest = sha256(json.dumps([genes, lineages, spec.units, refs.donors, refs.source_hashes],
                               ensure_ascii=False).encode("utf-8"))
    for i, value in enumerate(arrays):
        value = arrays[i] = np.array(value, copy=True, order="C")
        digest.update(repr((value.shape, value.dtype.str)).encode("ascii"))
        digest.update(value.tobytes())
        value.setflags(write=False)
    return StateDictionary(arrays[0], genes, lineages, *arrays[1:5], spec.units,
                           *arrays[5:], tuple(refs.donors), tuple(refs.source_hashes),
                           digest.hexdigest())


def decode_blocks(p: ArrayLike, dictionary: StateDictionary, genes: Sequence[str] | None = None,
                  *, block_size: int = 128) -> Iterator[tuple[tuple[str, ...], FloatArray]]:
    """Yield ordered genes and source means [source, genes] for each block."""
    p = _array(p)
    if p.ndim != 2 or p.shape[1] != dictionary.D.shape[1] or np.any(p < 0) or block_size < 1:
        raise ValueError("Require nonnegative source-state mass and positive block size")
    names = dictionary.genes if genes is None else tuple(genes)
    lookup = {gene: i for i, gene in enumerate(dictionary.genes)}
    indices = [lookup[gene] for gene in names]
    for start in range(0, len(names), block_size):
        block = slice(start, start + block_size)
        yield names[block], p @ dictionary.D[indices[block]].T


def purity_dilution(normal: ArrayLike, tumor: ArrayLike, fold: ArrayLike) -> FloatArray:
    """Return the original-scale mixture fold on genes with positive baseline mean."""
    normal, tumor, fold = map(_array, (normal, tumor, fold))
    total = normal + tumor
    if np.any(total <= 0) or any(np.any(x < 0) for x in (normal, tumor, fold)):
        raise ValueError("Purity dilution requires nonnegative terms and positive baseline")
    return 1 + (tumor / total) * (fold - 1)


def effective_information(mean: ArrayLike, signal: ArrayLike, nuisance: ArrayLike,
                          Q: ArrayLike | None = None) -> FloatArray:
    """Poisson-weighted Schur complement after including pool Jacobian Q."""
    mean, signal, nuisance = map(_array, (mean, signal, nuisance))
    if Q is not None:
        nuisance = np.column_stack((nuisance, _array(Q)))
    if mean.ndim != 1 or np.any(mean <= 0):
        raise ValueError("Information requires strictly positive Poisson means")
    if any(x.ndim != 2 or x.shape[0] != mean.size for x in (signal, nuisance)):
        raise ValueError("Jacobian rows must match the mean")
    scale = np.sqrt(mean)[:, None]
    B, N = signal / scale, nuisance / scale
    left, values, _ = np.linalg.svd(N, full_matrices=False)
    if values.size:
        basis = left[:, values > max(N.shape) * np.finfo(float).eps * values[0]]
        B = B - basis @ (basis.T @ B)
    return B.T @ B


@dataclass(frozen=True)
class BoundedResidualMean:
    values: FloatArray


class BoundedResidualComparator:
    """Bounded nonlinear comparator, carrying provenance at the API boundary."""

    def __call__(self, mean: ArrayLike, correction: ArrayLike) -> BoundedResidualMean:
        mean, correction = map(_array, (mean, correction))
        if mean.shape != correction.shape or np.any(mean < 0):
            raise ValueError("Comparator requires nonnegative means and matching corrections")
        result = mean * np.exp(np.log(1.25) * np.tanh(correction))
        result.setflags(write=False)
        return BoundedResidualMean(result)
