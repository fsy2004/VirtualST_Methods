"""Exact Paradigm III contrasts and matched-information CPU prediction."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.spatial import cKDTree


class UnidentifiableContrast(ValueError):
    """The requested constraint right-hand side is outside the row space."""


@dataclass(frozen=True)
class Contrasts:
    c: np.ndarray
    d: np.ndarray
    diagnostics: dict


def solve_contrasts(a, u, b, sigma, target, rtol=1e-11):
    """Solve both exact equality-constrained quadratic programs by whitened SVD.

    Covariance may be a positive diagonal or an SPD matrix. Column scaling
    affects rank detection only. Redundant, consistent constraints are allowed.
    """
    a, u, b, sigma = (np.asarray(x, dtype=np.float64) for x in (a, u, b, sigma))
    matrix = np.column_stack((a, u, b))
    rhs = np.zeros((matrix.shape[1], 2))
    rhs[-1, 0], rhs[target, 1] = 1, 1
    if sigma.ndim == 1:
        if np.any(sigma <= 0):
            raise ValueError("Covariance diagonal must be positive")
        root = np.sqrt(sigma)[:, None]
        whitened = matrix / root
    else:
        root = cholesky(sigma, lower=True)
        whitened = solve_triangular(root, matrix, lower=True)
    scales = np.linalg.norm(whitened, axis=0)
    scaling = np.where(scales > 0, scales, 1)
    left, singular, right = np.linalg.svd(whitened / scaling, full_matrices=False)
    rank = int(np.count_nonzero(singular > rtol * singular[0]))
    left, right = left[:, :rank], right[:rank]
    scaled_rhs = rhs / scaling[:, None]
    missing = scaled_rhs - right.T @ (right @ scaled_rhs)
    if np.any(np.linalg.norm(missing, axis=0) >
              10 * rtol * np.linalg.norm(scaled_rhs, axis=0)):
        raise UnidentifiableContrast(
            f"Inconsistent equality constraints (rank {rank}/{matrix.shape[1]})"
        )
    weights = left @ ((right @ scaled_rhs) / singular[:rank, None])
    coef = (weights / root if sigma.ndim == 1 else
            solve_triangular(root.T, weights, lower=False))
    residual = np.abs(matrix.T @ coef - rhs)
    variances = np.square(weights).sum(axis=0)
    groups = {
        "A": slice(0, a.shape[1]),
        "U": slice(a.shape[1], matrix.shape[1] - 1),
        "b": slice(-1, None),
    }
    diagnostics = {
        "feasible": True,
        "rank": rank,
        "constraints": matrix.shape[1],
        "condition_number": (float(singular[0] / singular[-1])
                             if rank == matrix.shape[1] else None),
        "effective_condition_number": float(singular[0] / singular[rank - 1]),
        "variance": dict(zip(("c", "d"), variances.tolist())),
        "variance_inflation": dict(zip(("c", "d"), (variances * scales[[-1, target]] ** 2).tolist())),
        "feasibility_residual": {
            key: {group: float(residual[rows, col].max(initial=0))
                  for group, rows in groups.items()}
            for col, key in enumerate(("c", "d"))
        },
    }
    return Contrasts(coef[:, 0], coef[:, 1], diagnostics)


def ratio(numerator, denominator, floor=0.0, supported=True):
    """Divide only after aggregating molecular contrasts over reference spots."""
    n, d = np.broadcast_arrays(numerator, denominator)
    keep = (d > floor) & supported & np.isfinite(n) & np.isfinite(d)
    return np.divide(n, d, out=np.full(n.shape, np.nan), where=keep), keep


def disjoint(design, validation):
    if not design or not validation or set(design) & set(validation):
        raise ValueError("Nonempty, disjoint design and validation gene sets required")


def split_program(genes, design_only=()):
    """Deterministically split assay-available genes without expression values."""
    genes = set(genes)
    design_only = genes & set(design_only)
    order = sorted(genes - design_only, key=lambda gene: sha256(gene.encode()).digest())
    design = sorted(design_only | set(order[::2]))
    validation = sorted(order[1::2])
    disjoint(design, validation)
    return design, validation


def patient_weights(patients):
    labels, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    return 1.0 / (len(labels) * counts[inverse])


def patient_mean(x, patients):
    return patient_weights(patients) @ x


def visual_features(embedding, xy, projection):
    """Two equally weighted, unit-length Kaiko views with six-neighbor context."""
    reduced = np.asarray(embedding, dtype=np.float32) @ projection
    if len(xy) > 1:
        idx = cKDTree(xy).query(xy, k=min(7, len(xy)))[1][:, 1:]
        near = reduced[idx].mean(axis=1)
    else:
        near = reduced
    for view in (reduced, near):
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)
    return np.concatenate((reduced, near), axis=1) / np.float32(np.sqrt(2))


def kernel_predict(train, query, labels, patients, bandwidths, block=160):
    """Exact dense RBF sums in bounded batches with equal prior mass per patient."""
    prior = patient_weights(patients).astype(np.float32)
    response = np.column_stack((prior, prior[:, None] * labels)).astype(np.float32)
    norms = np.square(train).sum(axis=1)
    result = {h: np.empty((len(query), response.shape[1])) for h in bandwidths}
    for start in range(0, len(query), block):
        rows = slice(start, start + block)
        q = query[rows]
        distance = q @ train.T
        distance *= -2
        distance += norms
        distance += np.square(q).sum(axis=1)[:, None]
        np.maximum(distance, 0, out=distance)
        for h, out in result.items():
            weights = np.multiply(distance, -0.5 / h**2)
            np.exp(weights, out=weights)
            sums = weights @ response
            out[rows, 0] = sums[:, 0]
            out[rows, 1:] = sums[:, 1:] / np.maximum(sums[:, :1], np.finfo(np.float32).tiny)
    return result


def ridge_path(train, query, y, patients, penalties):
    weights = patient_weights(patients)
    x = train.astype(np.float64)
    center = weights @ x
    x -= center
    scale = np.sqrt(weights @ np.square(x))
    scale = np.where(scale > 1e-8, scale, 1)
    x /= scale
    target_mean = weights @ y
    gram = x.T @ (weights[:, None] * x)
    rhs = x.T @ (weights * (y - target_mean))
    return {penalty: (query - center) / scale @
            solve(gram + penalty * np.eye(len(gram)), rhs, assume_a="pos") + target_mean
            for penalty in penalties}


def paired_indices(composition, subtype, slide_ids, covered):
    """Greedy disjoint native-spot pairs based only on marker composition."""
    result = []
    for slide in np.unique(slide_ids):
        idx = np.flatnonzero((slide_ids == slide) & covered & (composition[:, 0] >= .20))
        if len(idx) < 2:
            continue
        coords = np.column_stack((composition[idx], .25 * subtype[idx]))
        nearest = cKDTree(coords).query_pairs(.15, output_type="ndarray")
        lo, hi = nearest.T
        distances = np.abs(composition[idx[lo]] - composition[idx[hi]])
        accept = ((distances.sum(axis=1) <= .12) & (distances[:, 0] <= .05) &
                  (np.abs(subtype[idx[lo]] - subtype[idx[hi]]) <= .20))
        weights = np.linalg.norm(coords[lo] - coords[hi], axis=1)
        order = np.lexsort((hi, lo, weights))
        used = set()
        for i, j in nearest[order[accept[order]]]:
            if i not in used and j not in used:
                result.append((idx[i], idx[j]))
                used.update((i, j))
    return np.asarray(result, dtype=int).reshape(-1, 2)


def metric(prediction, truth):
    if not len(truth):
        return dict(n=0, rmse=None, mae=None, bias=None, pearson=None)
    err = prediction - truth
    x, y = prediction - prediction.mean(), truth - truth.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return dict(n=len(err), rmse=float(np.sqrt(np.mean(err**2))),
                mae=float(np.mean(np.abs(err))), bias=float(err.mean()),
                pearson=float((x @ y) / norm) if norm else None)


def score_pairs(prediction, truth, pairs):
    i, j = pairs.T
    delta, observed = prediction[j] - prediction[i], truth[j] - truth[i]
    score = metric(delta, observed)
    nonzero = np.abs(observed) > 1e-12
    agreement = np.sign(delta[nonzero]) * np.sign(observed[nonzero])
    score["direction"] = float((1 + agreement.mean()) / 2) if len(agreement) else None
    score["non_tied_truth"] = int(nonzero.sum())
    return score


def macro(rows):
    fields = ("rmse", "mae", "bias", "pearson", "direction")
    return {key: float(np.mean(values)) for key in fields
            if (values := [row[key] for row in rows if row.get(key) is not None])}
