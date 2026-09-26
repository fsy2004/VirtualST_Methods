"""C15-R1 finite native-field relation screen; source construction only.

The selected object is an augmented weighted ridge correction of one frozen R0
spot field. This module has no top-level data access or scientific execution.
The original broader GMRF candidate is deliberately absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from src.c15_nativefield_adapter import (
    DeploymentSection, SupervisedTruth, between_region_variance,
    native_region_means, within_region_variance,
)


LAMBDAS = (0.01, 0.1, 1.0)
FIT_PATIENTS = ("BC24223", "BC24044", "BC23508", "BC23450")
EVALUATION_PATIENTS = ("BC23270", "BC23944", "BC23895", "BC23377", "BC23903")
NATIVE_FITTED_ARMS = ("C15_RELATION", "AFFINE", "LOCAL_SPATIAL", "FULL_NATIVE")
FIXED_ARMS = ("FROZEN_MAIN", "FROZEN_LOCAL", "FROZEN_DIRECTED_SMOOTH",
              "SYMMETRIC_SPATIAL", "IMAGE_CONDUCTANCE")
DIRECT_ARM = "DIRECT_FUNCTIONAL"
IDENTITY_ARM = "CANDIDATE_IDENTITY"


@dataclass(frozen=True)
class SectionPair:
    deployment: DeploymentSection
    truth: SupervisedTruth

    def __post_init__(self) -> None:
        d, t = self.deployment, self.truth
        if ((d.fold, d.patient_id, d.role, d.section_id, d.spot_ids, d.gene_ids) !=
                (t.fold, t.patient_id, t.role, t.section_id, t.spot_ids, t.gene_ids)):
            raise ValueError("native deployment and measured truth identity differ")
        if t.y.shape != d.mu.shape or t.available.shape != (len(d.spot_ids),):
            raise ValueError("native Y/availability shape differs from prediction")


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    sd: np.ndarray
    constant: np.ndarray
    raw_sd: np.ndarray


@dataclass(frozen=True)
class NativeFit:
    arm: str
    ridge: float
    h0: float
    coefficients: np.ndarray   # G x K for small arms, K x G for full arm
    standardizers: tuple[Standardizer, ...]
    fit_patients: tuple[str, ...]


@dataclass(frozen=True)
class DirectFit:
    ridge: float
    h0: float
    coefficients: Mapping[str, np.ndarray]  # family -> G x feature count
    standardizers: Mapping[str, tuple[Standardizer, ...]]
    fit_patients: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    family: str
    question_id: str
    support_mask: int
    support_spots: np.ndarray
    linear_weights: np.ndarray | None  # includes 1/d for G
    h_weights: np.ndarray | None
    distance_pixels: float | None
    union_area_pixels2: float
    union_area_nominal_um2: float


@dataclass(frozen=True)
class SectionBasis:
    deployment: DeploymentSection
    h0: float
    p_sp_mu: np.ndarray
    p_he_mu: np.ndarray
    native_columns: np.ndarray  # N x G x 4, each column in native Y units


def _normalized_embeddings(deployment: DeploymentSection) -> np.ndarray:
    features = np.asarray(deployment.image_embeddings, dtype=np.float64)
    if features.ndim != 2 or features.shape != (len(deployment.spot_ids), 768):
        raise ValueError("frozen H&E embedding shape mismatch")
    norm = np.linalg.norm(features, axis=1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("zero-norm/nonfinite H&E embedding")
    return features / norm[:, None]


def edge_embedding_distances(deployment: DeploymentSection) -> np.ndarray:
    h = _normalized_embeddings(deployment)
    values = []
    # The returned order must stay aligned to graph_edges for P_he conductance.
    for i, j in deployment.graph_edges:
        if not (0 <= i < j < len(h)):
            raise ValueError("invalid symmetric graph edge")
        values.append(float(np.sum((h[i] - h[j]) ** 2)))
    return np.asarray(values, dtype=np.float64)


def lower_weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 1 or w.shape != x.shape or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("nonempty finite weighted-median observations required")
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("positive finite weighted-median mass required")
    order = np.argsort(x, kind="stable")
    cdf = np.cumsum(w[order]) / w.sum()
    return float(x[order[np.searchsorted(cdf, 0.5, side="left")]])


def fit_bandwidth(deployments: Sequence[DeploymentSection]) -> tuple[float, dict]:
    """Lower weighted median of positive undirected edge distances in fit role."""
    by_patient: dict[str, list[tuple[str, np.ndarray]]] = {}
    for d in deployments:
        if d.role != "residual" or d.patient_id not in FIT_PATIENTS:
            raise ValueError("bandwidth requires registered residual patients")
        distances = edge_embedding_distances(d)
        oriented = [(d.spot_ids[i], d.spot_ids[j]) if d.spot_ids[i] < d.spot_ids[j]
                    else (d.spot_ids[j], d.spot_ids[i]) for i, j in d.graph_edges]
        positive = np.asarray([value for _, value in sorted(
            ((ids, value) for ids, value in zip(oriented, distances) if value > 0),
            key=lambda item: item[0])], dtype=np.float64)
        if len(positive):
            by_patient.setdefault(d.patient_id, []).append((d.section_id, positive))
    if not by_patient:
        return 1.0, {"positive_edge_count": 0, "eligible_patients": 0,
                     "eligible_sections": 0, "weighting": [],
                     "edge_orientation": "native_id_order",
                     "fallback": "no_positive_edges", "h0": 1.0}
    values, weights = [], []
    weighting = []
    for patient in sorted(by_patient):
        sections = by_patient[patient]
        for section_id, distances in sorted(sections):
            weight = 1.0 / (len(by_patient) * len(sections) * len(distances))
            values.extend(distances.tolist())
            weights.extend([weight] * len(distances))
            weighting.append({"patient_id": patient, "section_id": section_id,
                              "positive_edge_count": len(distances),
                              "patient_mass": 1.0 / len(by_patient),
                              "section_mass": 1.0 / (len(by_patient) * len(sections)),
                              "positive_edge_mass": weight})
    h0 = max(lower_weighted_median(np.asarray(values), np.asarray(weights)), 1e-8)
    return h0, {"positive_edge_count": len(values),
                "eligible_patients": len(by_patient),
                "eligible_sections": sum(len(x) for x in by_patient.values()),
                "weighting": weighting, "edge_orientation": "native_id_order",
                "fallback": None, "h0": h0}


def smooth_graph(field: np.ndarray, edges: Sequence[tuple[int, int]],
                 *, edge_weights: np.ndarray | None = None) -> np.ndarray:
    """Self plus each symmetric incident neighbor; self conductance is one."""
    y = np.asarray(field, dtype=np.float64)
    if y.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("smoothing needs finite complete native point field")
    e = tuple(edges)
    weights = np.ones(len(e), dtype=np.float64) if edge_weights is None else np.asarray(
        edge_weights, dtype=np.float64)
    if weights.shape != (len(e),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("invalid graph conductance")
    numerator = y.copy()
    denominator = np.ones(len(y), dtype=np.float64)
    for (i, j), weight in zip(e, weights):
        if not (0 <= i < j < len(y)):
            raise ValueError("noncanonical graph edge")
        numerator[i] += weight * y[j]
        numerator[j] += weight * y[i]
        denominator[i] += weight
        denominator[j] += weight
    return numerator / denominator[:, None]


def build_section_basis(deployment: DeploymentSection, h0: float) -> SectionBasis:
    if not math.isfinite(h0) or h0 <= 0:
        raise ValueError("h0 must be positive")
    mu = np.asarray(deployment.mu, dtype=np.float64)
    s = np.asarray(deployment.target_sd_meanfit, dtype=np.float64)
    if mu.shape != (len(deployment.spot_ids), len(s)) or not np.isfinite(mu).all():
        raise ValueError("frozen point field shape mismatch")
    if not np.isfinite(s).all() or np.any(s <= 0):
        raise ValueError("invalid inherited target scale")
    p_sp = smooth_graph(mu, deployment.graph_edges)
    distances = edge_embedding_distances(deployment)
    weights = np.exp(-distances / h0)
    if np.any(weights <= 0):
        # Underflow-to-zero edges have mathematically zero conductance; allow
        # the limiting row-stochastic operator rather than altering bandwidth.
        if np.any(weights < 0) or not np.isfinite(weights).all():
            raise ValueError("invalid image conductance")
    p_he = smooth_graph_allow_zero(mu, deployment.graph_edges, weights)
    columns = np.stack((
        np.broadcast_to(s, mu.shape),
        mu - mu.mean(axis=0, keepdims=True),
        p_sp - mu,
        p_he - p_sp,
    ), axis=2)
    return SectionBasis(deployment, h0, p_sp, p_he, columns)


def smooth_graph_allow_zero(field: np.ndarray, edges: Sequence[tuple[int, int]],
                            edge_weights: np.ndarray) -> np.ndarray:
    y = np.asarray(field, dtype=np.float64)
    w = np.asarray(edge_weights, dtype=np.float64)
    if y.ndim != 2 or w.shape != (len(edges),) or not np.isfinite(y).all() or (
            not np.isfinite(w).all()) or np.any(w < 0):
        raise ValueError("invalid weighted graph")
    numerator = y.copy()
    denominator = np.ones(len(y))
    for (i, j), weight in zip(edges, w):
        if not (0 <= i < j < len(y)):
            raise ValueError("noncanonical graph edge")
        numerator[i] += weight * y[j]
        numerator[j] += weight * y[i]
        denominator[i] += weight
        denominator[j] += weight
    return numerator / denominator[:, None]


def native_design(basis: SectionBasis, arm: str) -> np.ndarray:
    """N x G x K unstandardized small-relation design."""
    if arm == "C15_RELATION":
        width = 4
    elif arm == "LOCAL_SPATIAL":
        width = 3
    elif arm == "AFFINE":
        width = 2
    else:
        raise ValueError("small native relation arm required")
    s = np.asarray(basis.deployment.target_sd_meanfit)
    return basis.native_columns[:, :, :width] / s[None, :, None]


def full_native_design(deployment: DeploymentSection) -> np.ndarray:
    h = _normalized_embeddings(deployment)
    s = np.asarray(deployment.target_sd_meanfit)
    mu = np.asarray(deployment.mu, dtype=np.float64)
    result = np.column_stack((np.ones(len(mu)), h, mu / s[None, :]))
    if result.shape[1] != 777:
        raise ValueError("full native control must have exactly 777 features")
    return result


def fit_standardizer(x: np.ndarray, weights: np.ndarray) -> Standardizer:
    matrix = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or w.shape != (len(matrix),) or matrix.shape[1] < 1:
        raise ValueError("standardizer design/weight shape mismatch")
    if not np.isfinite(matrix).all() or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("nonfinite design or invalid weights")
    if not np.allclose(matrix[:, 0], 1.0, rtol=0, atol=0):
        raise ValueError("unpenalized preprocessing keeps literal intercept one")
    mean = np.zeros(matrix.shape[1])
    sd = np.ones(matrix.shape[1])
    constant = np.zeros(matrix.shape[1], dtype=bool)
    mean[1:] = np.average(matrix[:, 1:], axis=0, weights=w)
    variance = np.average((matrix[:, 1:] - mean[1:]) ** 2, axis=0, weights=w)
    sd[1:] = np.sqrt(np.maximum(variance, 0))
    raw_sd = sd.copy()
    constant[1:] = raw_sd[1:] <= 1e-12
    sd[constant] = 1.0
    return Standardizer(mean, sd, constant, raw_sd)


def apply_standardizer(x: np.ndarray, fit: Standardizer) -> np.ndarray:
    matrix = np.asarray(x, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(fit.mean):
        raise ValueError("standardizer width mismatch")
    out = (matrix - fit.mean) / fit.sd
    out[:, fit.constant] = 0.0
    return out


def weighted_ridge(x: np.ndarray, y: np.ndarray, weights: np.ndarray, ridge: float) -> np.ndarray:
    """All columns, including the intercept, receive the same ridge penalty."""
    design = np.asarray(x, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if target.ndim == 1:
        target = target[:, None]
    if design.ndim != 2 or target.ndim != 2 or len(target) != len(design) or w.shape != (len(design),):
        raise ValueError("ridge design/target/weight shape mismatch")
    if not math.isfinite(ridge) or ridge <= 0 or not np.isfinite(design).all() or (
            not np.isfinite(target).all()) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("nonfinite ridge input")
    gram = design.T @ (w[:, None] * design)
    rhs = design.T @ (w[:, None] * target)
    return np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), rhs)


def ridge_from_gram(gram: np.ndarray, rhs: np.ndarray, ridge: float) -> np.ndarray:
    """Exact positive-ridge normal-equation solve, penalizing the intercept."""
    a = np.asarray(gram, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape[0] != len(a) or
            not np.isfinite(a).all() or not np.isfinite(b).all() or
            not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("invalid ridge Gram/RHS")
    return np.linalg.solve(a + ridge * np.eye(len(a)), b)


def _ridge_grid_from_gram(gram: np.ndarray, rhs: np.ndarray) -> dict[float, np.ndarray]:
    """One Gram eigendecomposition for three lambdas and all gene outputs."""
    values, vectors = np.linalg.eigh(gram)
    projected = vectors.T @ rhs
    return {lam: vectors @ (projected / (values[:, None] + lam)) for lam in LAMBDAS}


def _weighted_centered_product(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or len(a) != len(w) or len(b) != len(w) or w.sum() <= 0:
        raise ValueError("quadratic support mismatch")
    w = w / w.sum()
    return float(w @ (a * b) - (w @ a) * (w @ b))


def direct_linear_features(mu_1d: np.ndarray, basis_n4: np.ndarray,
                           linear_weights_n: np.ndarray, scale: float) -> np.ndarray:
    mu = np.asarray(mu_1d, dtype=np.float64)
    basis = np.asarray(basis_n4, dtype=np.float64)
    w = np.asarray(linear_weights_n, dtype=np.float64)
    if (basis.shape != (len(mu), 4) or w.shape != mu.shape or
            not np.isfinite(mu).all() or not np.isfinite(basis).all() or
            not np.isfinite(w).all() or not math.isfinite(scale) or scale <= 0):
        raise ValueError("invalid direct linear features")
    return np.concatenate(([1.0, float(w @ mu / scale)], w @ basis / scale))


def direct_quadratic_features(mu_1d: np.ndarray, basis_n4: np.ndarray,
                              h_weights_n: np.ndarray, scale: float) -> np.ndarray:
    mu = np.asarray(mu_1d, dtype=np.float64)
    basis = np.asarray(basis_n4, dtype=np.float64)
    w = np.asarray(h_weights_n, dtype=np.float64)
    if (basis.shape != (len(mu), 4) or w.shape != mu.shape or
            not np.isfinite(mu).all() or not np.isfinite(basis).all() or
            not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0 or
            not math.isfinite(scale) or scale <= 0):
        raise ValueError("invalid direct quadratic features")
    result = [1.0]
    result.extend(2 * _weighted_centered_product(mu, basis[:, j], w) / scale
                  for j in range(4))
    result.extend((1 if j == k else 2) *
                  _weighted_centered_product(basis[:, j], basis[:, k], w) / scale
                  for j in range(4) for k in range(j, 4))
    return np.asarray(result, dtype=np.float64)


def native_patient_spot_weights(pairs: Sequence[SectionPair]) -> dict[str, np.ndarray]:
    by_patient: dict[str, list[SectionPair]] = {}
    for item in pairs:
        by_patient.setdefault(item.deployment.patient_id, []).append(item)
    if not by_patient:
        raise ValueError("empty native fit role")
    return {item.deployment.section_id: np.full(
        len(item.deployment.spot_ids),
        1.0 / (len(by_patient) * len(by_patient[item.deployment.patient_id]) *
               len(item.deployment.spot_ids)), dtype=np.float64)
        for item in pairs}


def _validate_fit_pairs(pairs: Sequence[SectionPair], patients: Sequence[str]) -> None:
    expected = set(patients)
    if not pairs or {x.deployment.patient_id for x in pairs} != expected:
        raise ValueError("missing or extra relation-fit patient")
    if len({x.deployment.section_id for x in pairs}) != len(pairs):
        raise ValueError("duplicate native section")
    if any(x.deployment.role != "residual" or x.truth.role != "residual" or
           not np.isfinite(x.truth.y).all() or not np.all(x.truth.available)
           for x in pairs):
        raise ValueError("STOP-INVALID_INPUT: incomplete fit native Y or role")


def choose_lambda(loss_by_lambda: Mapping[float, float]) -> float:
    if set(loss_by_lambda) != set(LAMBDAS) or not all(
            math.isfinite(v) for v in loss_by_lambda.values()):
        raise ValueError("complete finite three-lambda LOPO loss required")
    best = min(loss_by_lambda.values())
    return max(lam for lam in LAMBDAS if loss_by_lambda[lam] <= best + 1e-10)


def questions_for_deployment(deployment: DeploymentSection) -> tuple[Question, ...]:
    """Exactly seven C, two directional G and four within-quadrant H queries."""
    n = len(deployment.spot_ids)
    region = np.asarray(deployment.region_index)
    if region.shape != (n,) or set(np.unique(region)) != {0, 1, 2, 3}:
        raise ValueError("original four-region support required")

    def support(mask: int) -> np.ndarray:
        return np.isin(region, [k for k in range(4) if mask & (1 << k)])

    def mean_weights(mask: int) -> np.ndarray:
        take = support(mask)
        if not take.any():
            raise ValueError("empty original-region union")
        return take.astype(np.float64) / take.sum()

    def question(family: str, name: str, mask: int, linear: np.ndarray | None,
                 h: np.ndarray | None, distance: float | None = None) -> Question:
        area_px = deployment.mask_union_area_pixels2[mask]
        area_um = deployment.mask_union_area_nominal_um2[mask]
        if not all(math.isfinite(v) and v > 0 for v in (area_px, area_um)):
            raise ValueError("invalid physical union cost")
        return Question(family, name, mask, support(mask), linear, h, distance,
                        float(area_px), float(area_um))

    out = [question("C", f"R{k}", 1 << k, mean_weights(1 << k), None)
           for k in range(4)]
    out.extend(question("C", f"R{k}-R0", (1 << k) | 1,
                        mean_weights(1 << k) - mean_weights(1), None)
               for k in range(1, 4))
    xy = np.asarray(deployment.xy_pixels, dtype=np.float64)
    for name, positive_mask, negative_mask in (("GX", 10, 5), ("GY", 12, 3)):
        a, b = support(positive_mask), support(negative_mask)
        distance = float(np.linalg.norm(xy[a].mean(axis=0) - xy[b].mean(axis=0)))
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("nonpositive union-centroid gradient distance")
        out.append(question("G", name, 15,
                            (mean_weights(positive_mask) - mean_weights(negative_mask)) /
                            distance, None, distance))
    out.extend(question("H", f"WITHIN_R{k}", 1 << k, None,
                        mean_weights(1 << k)) for k in range(4))
    return tuple(out)


def question_truth(question: Question, field: np.ndarray) -> np.ndarray:
    """Complete-native-support rule per gene; a missing member gives NaN."""
    y = np.asarray(field, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or len(y) != len(question.support_spots):
        raise ValueError("question/native field shape mismatch")
    result = np.full(y.shape[1], np.nan, dtype=np.float64)
    complete = np.isfinite(y[question.support_spots]).all(axis=0)
    take = question.support_spots
    for g in np.where(complete)[0]:
        if question.family == "H":
            result[g] = _weighted_centered_product(y[take, g], y[take, g],
                                                    question.h_weights[take])
        else:
            result[g] = float(question.linear_weights[take] @ y[take, g])
    return result


def question_cost(question: Question) -> dict:
    return {"support_mask": question.support_mask,
            "native_spot_count": int(question.support_spots.sum()),
            "union_area_pixels2": question.union_area_pixels2,
            "union_area_nominal_um2": question.union_area_nominal_um2,
            "distance_pixels": question.distance_pixels}


def question_scale(question: Question, target_sd: float) -> float:
    if not math.isfinite(target_sd) or target_sd <= 0:
        raise ValueError("invalid frozen target scale")
    if question.family == "C":
        return target_sd
    if question.family == "G":
        if question.distance_pixels is None or question.distance_pixels <= 0:
            raise ValueError("undefined gradient distance")
        return target_sd / question.distance_pixels
    if question.family == "H":
        return target_sd ** 2
    raise ValueError("unknown question family")


def direct_question_features(question: Question, basis: SectionBasis, gene: int) -> np.ndarray:
    d = basis.deployment
    s = d.target_sd_meanfit[gene]
    if question.family == "H":
        return direct_quadratic_features(d.mu[:, gene], basis.native_columns[:, gene, :],
                                          question.h_weights, s ** 2)
    return direct_linear_features(d.mu[:, gene], basis.native_columns[:, gene, :],
                                  question.linear_weights, question_scale(question, s))


def strict_split_quantile(scores: Sequence[float], alpha: float) -> float:
    """Strict error > q, including ncal=0's unavoidable infinite threshold."""
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("invalid risk target")
    x = np.asarray(tuple(scores), dtype=np.float64)
    if np.isnan(x).any():
        raise ValueError("undefined calibration scores")
    index = math.ceil((len(x) + 1) * (1 - alpha))
    if index > len(x):
        return math.inf
    return float(np.sort(x)[index - 1])


def fit_native_grid(pairs: Sequence[SectionPair], arm: str, h0: float) -> dict[float, NativeFit]:
    """Fit a native control at every frozen ridge using fit-role data only."""
    patients = tuple(sorted({p.deployment.patient_id for p in pairs}))
    _validate_fit_pairs(pairs, patients)
    weights = native_patient_spot_weights(pairs)
    if arm == "FULL_NATIVE":
        raw = np.concatenate([full_native_design(p.deployment) for p in pairs])
        target = np.concatenate([(p.truth.y - p.deployment.mu) /
                                 np.asarray(p.deployment.target_sd_meanfit)[None, :]
                                 for p in pairs])
        w = np.concatenate([weights[p.deployment.section_id] for p in pairs])
        standardizer = fit_standardizer(raw, w)
        design = apply_standardizer(raw, standardizer)
        gram = design.T @ (w[:, None] * design)
        rhs = design.T @ (w[:, None] * target)
        solved = _ridge_grid_from_gram(gram, rhs)
        return {lam: NativeFit(arm, lam, h0, beta, (standardizer,), patients)
                for lam, beta in solved.items()}
    if arm not in ("C15_RELATION", "AFFINE", "LOCAL_SPATIAL"):
        raise ValueError("unknown fitted native arm")
    basis = [build_section_basis(p.deployment, h0) for p in pairs]
    coefficients: dict[float, list[np.ndarray]] = {lam: [] for lam in LAMBDAS}
    standards = []
    n_genes = len(pairs[0].deployment.gene_ids)
    w = np.concatenate([weights[p.deployment.section_id] for p in pairs])
    for g in range(n_genes):
        raw = np.concatenate([native_design(b, arm)[:, g, :] for b in basis])
        target = np.concatenate([(p.truth.y[:, g] - p.deployment.mu[:, g]) /
                                 p.deployment.target_sd_meanfit[g] for p in pairs])
        standardizer = fit_standardizer(raw, w)
        standards.append(standardizer)
        design = apply_standardizer(raw, standardizer)
        gram = design.T @ (w[:, None] * design)
        rhs = design.T @ (w * target)
        for lam in LAMBDAS:
            coefficients[lam].append(ridge_from_gram(gram, rhs, lam))
    return {lam: NativeFit(arm, lam, h0, np.vstack(coefficients[lam]),
                           tuple(standards), patients) for lam in LAMBDAS}


def predict_native(fit: NativeFit, deployment: DeploymentSection) -> np.ndarray:
    if fit.arm == "FULL_NATIVE":
        design = apply_standardizer(full_native_design(deployment), fit.standardizers[0])
        correction = design @ fit.coefficients
    else:
        raw = native_design(build_section_basis(deployment, fit.h0), fit.arm)
        correction = np.column_stack([
            apply_standardizer(raw[:, g, :], fit.standardizers[g]) @ fit.coefficients[g]
            for g in range(len(deployment.gene_ids))])
    return np.asarray(deployment.mu) + correction * np.asarray(
        deployment.target_sd_meanfit)[None, :]


def fit_candidate_identity(pairs: Sequence[SectionPair], candidate: NativeFit) -> NativeFit:
    """Independent augmented least-squares algebra check of the candidate."""
    if candidate.arm != "C15_RELATION":
        raise ValueError("identity requires candidate native relation")
    weights = native_patient_spot_weights(pairs)
    bases = [build_section_basis(p.deployment, candidate.h0) for p in pairs]
    coefficients = []
    for g, standardizer in enumerate(candidate.standardizers):
        raw = np.concatenate([native_design(b, "C15_RELATION")[:, g, :] for b in bases])
        design = apply_standardizer(raw, standardizer)
        target = np.concatenate([(p.truth.y[:, g] - p.deployment.mu[:, g]) /
                                 p.deployment.target_sd_meanfit[g] for p in pairs])
        w = np.concatenate([weights[p.deployment.section_id] for p in pairs])
        augmented_x = np.vstack((np.sqrt(w)[:, None] * design,
                                 np.sqrt(candidate.ridge) * np.eye(design.shape[1])))
        augmented_y = np.concatenate((np.sqrt(w) * target,
                                      np.zeros(design.shape[1])))
        coefficients.append(np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0])
    return NativeFit("C15_RELATION", candidate.ridge, candidate.h0,
                     np.vstack(coefficients), candidate.standardizers,
                     candidate.fit_patients)


def _native_patient_mse(fit: NativeFit, held: Sequence[SectionPair]) -> float:
    sections = []
    for pair in held:
        prediction = predict_native(fit, pair.deployment)
        scale = np.asarray(pair.deployment.target_sd_meanfit)
        sections.append(float(np.mean(((prediction - pair.truth.y) / scale[None, :]) ** 2)))
    return float(np.mean(sections))


def fit_direct_grid(pairs: Sequence[SectionPair], h0: float) -> dict[float, DirectFit]:
    patients = tuple(sorted({p.deployment.patient_id for p in pairs}))
    _validate_fit_pairs(pairs, patients)
    bases = {p.deployment.section_id: build_section_basis(p.deployment, h0) for p in pairs}
    questions = {p.deployment.section_id: questions_for_deployment(p.deployment) for p in pairs}
    coeffs: dict[float, dict[str, list[np.ndarray]]] = {
        lam: {family: [] for family in ("C", "G", "H")} for lam in LAMBDAS}
    standards: dict[str, list[Standardizer]] = {f: [] for f in ("C", "G", "H")}
    n_genes = len(pairs[0].deployment.gene_ids)
    section_counts = {patient: sum(p.deployment.patient_id == patient for p in pairs)
                      for patient in patients}
    family_size = {"C": 7, "G": 2, "H": 4}
    for family in ("C", "G", "H"):
        for g in range(n_genes):
            rows, targets, row_weights = [], [], []
            for pair in pairs:
                d = pair.deployment
                for q in questions[d.section_id]:
                    if q.family != family:
                        continue
                    scale = question_scale(q, d.target_sd_meanfit[g])
                    truth = question_truth(q, pair.truth.y[:, g])[0]
                    source = question_truth(q, d.mu[:, g])[0]
                    if not math.isfinite(truth) or not math.isfinite(source):
                        raise ValueError("STOP-INVALID_INPUT: incomplete direct fit truth")
                    rows.append(direct_question_features(q, bases[d.section_id], g))
                    targets.append((truth - source) / scale)
                    row_weights.append(1 / (len(patients) * section_counts[d.patient_id] *
                                            family_size[family]))
            raw = np.asarray(rows, dtype=np.float64)
            target = np.asarray(targets, dtype=np.float64)
            w = np.asarray(row_weights, dtype=np.float64)
            standardizer = fit_standardizer(raw, w)
            standards[family].append(standardizer)
            design = apply_standardizer(raw, standardizer)
            gram = design.T @ (w[:, None] * design)
            rhs = design.T @ (w * target)
            for lam in LAMBDAS:
                coeffs[lam][family].append(ridge_from_gram(gram, rhs, lam))
    return {lam: DirectFit(lam, h0, {family: np.vstack(values)
                                    for family, values in coeffs[lam].items()},
                           {family: tuple(items) for family, items in standards.items()},
                           patients) for lam in LAMBDAS}


def predict_direct(fit: DirectFit, deployment: DeploymentSection) -> dict[str, np.ndarray]:
    basis = build_section_basis(deployment, fit.h0)
    predicted: dict[str, np.ndarray] = {}
    for q in questions_for_deployment(deployment):
        values = []
        for g in range(len(deployment.gene_ids)):
            row = direct_question_features(q, basis, g)[None, :]
            design = apply_standardizer(row, fit.standardizers[q.family][g])
            residual = float((design @ fit.coefficients[q.family][g]).item())
            source = question_truth(q, deployment.mu[:, g])[0]
            values.append(source + question_scale(q, deployment.target_sd_meanfit[g]) *
                          residual)
        predicted[q.question_id] = np.asarray(values, dtype=np.float64)
    return predicted


def _direct_patient_mse(fit: DirectFit, held: Sequence[SectionPair]) -> float:
    section_losses = []
    for pair in held:
        predictions = predict_direct(fit, pair.deployment)
        families: dict[str, list[float]] = {f: [] for f in ("C", "G", "H")}
        for q in questions_for_deployment(pair.deployment):
            truth = question_truth(q, pair.truth.y)
            scale = np.asarray([question_scale(q, s) for s in pair.deployment.target_sd_meanfit])
            families[q.family].append(float(np.mean(((predictions[q.question_id] - truth) /
                                                       scale) ** 2)))
        section_losses.append(float(np.mean([np.mean(families[f]) for f in ("C", "G", "H")])))
    return float(np.mean(section_losses))


def fit_all_models(pairs: Sequence[SectionPair]) -> tuple[dict[str, NativeFit | DirectFit], dict]:
    """One frozen four-patient LOPO and final fit, before evaluation truth exists."""
    _validate_fit_pairs(pairs, FIT_PATIENTS)
    losses: dict[str, dict[float, list[float]]] = {
        arm: {lam: [] for lam in LAMBDAS}
        for arm in (*NATIVE_FITTED_ARMS, DIRECT_ARM)}
    inner_bandwidth = {}
    for held_patient in FIT_PATIENTS:
        train = [p for p in pairs if p.deployment.patient_id != held_patient]
        held = [p for p in pairs if p.deployment.patient_id == held_patient]
        h0, ledger = fit_bandwidth([p.deployment for p in train])
        inner_bandwidth[held_patient] = ledger
        for arm in NATIVE_FITTED_ARMS:
            grid = fit_native_grid(train, arm, h0)
            for lam in LAMBDAS:
                losses[arm][lam].append(_native_patient_mse(grid[lam], held))
        direct_grid = fit_direct_grid(train, h0)
        for lam in LAMBDAS:
            losses[DIRECT_ARM][lam].append(_direct_patient_mse(direct_grid[lam], held))
    mean_losses = {arm: {lam: float(np.mean(rows)) for lam, rows in grid.items()}
                   for arm, grid in losses.items()}
    selected = {arm: choose_lambda(grid) for arm, grid in mean_losses.items()}
    final_h0, final_bandwidth = fit_bandwidth([p.deployment for p in pairs])
    fitted: dict[str, NativeFit | DirectFit] = {}
    for arm in NATIVE_FITTED_ARMS:
        fitted[arm] = fit_native_grid(pairs, arm, final_h0)[selected[arm]]
    fitted[DIRECT_ARM] = fit_direct_grid(pairs, final_h0)[selected[DIRECT_ARM]]
    identity = fit_candidate_identity(pairs, fitted["C15_RELATION"])
    delta = float(np.max(np.abs(identity.coefficients - fitted["C15_RELATION"].coefficients)))
    if not math.isfinite(delta) or delta > 1e-8:
        raise ValueError("STOP-INVALID_INPUT: candidate algebra identity fails")
    return fitted, {"selected_lambda": selected, "lopo_patient_mse": losses,
                    "lopo_mean_mse": mean_losses, "inner_bandwidth": inner_bandwidth,
                    "final_bandwidth": final_bandwidth, "identity_coefficient_maxdiff": delta,
                    "final_fit_patients": FIT_PATIENTS}
