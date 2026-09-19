"""Transparent N1 array baselines on a caller-frozen numeric design matrix.

For P patients, fit within MSE + gamma * between-patient mean-residual MSE
+ alpha * ||beta||^2. Both MSE terms weight patients equally. gamma=1 is
equal-patient ridge, gamma=0 is within regression, and other gamma values are
the patient-mean anchor objective. This is NOT an implementation of an anchor
causal/shift theorem. The intercept for gamma=0 is only a train-global convention.

An optional relation penalty averages squared conditional residual moments.
It is exactly an augmented quadratic least-squares baseline, not a new algorithm.
All conditions, pair geometry, common-support flags, features, gene targets and
weights are fixed by the caller. This module performs no learned preprocessing,
feature/context selection, source-role audit, split construction or biological QC.
Dense moment operators are intended only for small prototypes.
"""
from dataclasses import dataclass

import numpy as np


_UNKNOWN = {"", "unknown", "unk", "na", "n/a", "none", "null", "nan", "?"}


def _numeric(values, name, ndim):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.ndim not in ndim or 0 in raw.shape:
        raise ValueError(f"{name} must be a nonempty numeric array of dimension {ndim}")
    result = np.array(raw, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _ids(values, n, name):
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or len(values) != n:
        raise ValueError(f"{name} must have one ID per row")
    for value in values:
        if not isinstance(value, str) or value != value.strip() or value.lower() in _UNKNOWN:
            raise ValueError(f"{name} contains an unknown, empty, or malformed ID")
    return np.array(values, dtype=str, copy=True)


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite nonnegative number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative number") from exc
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def validate_pairs(pairs, patient_ids, section_ids):
    """Return a copy of fixed oriented pairs after identity/deduplication checks.

    Patient and section equality are both necessary; section IDs need not be
    globally unique. This validates identities, not physical locality/alignment.
    Reverse pairs count as duplicates, since they reuse the same measured edge.
    Orientation is caller-fixed. Reversing an edge flips its residual difference;
    an antisymmetric psi (e.g. X_i-X_j) must flip too for its moment to be invariant.
    """
    if np.asarray(patient_ids).ndim != 1:
        raise ValueError("patient_ids must be one-dimensional")
    patients = _ids(patient_ids, len(patient_ids), "patient_ids")
    sections = _ids(section_ids, len(patients), "section_ids")
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or pairs.dtype.kind not in "iu":
        raise ValueError("pairs must be a nonempty integer array with two columns")
    if (pairs < 0).any() or (pairs >= len(patients)).any():
        raise ValueError("pair index outside the input rows")
    seen = set()
    for left, right in pairs:
        if left == right:
            raise ValueError("self pairs are not allowed")
        if patients[left] != patients[right] or sections[left] != sections[right]:
            raise ValueError("each pair must be from the same patient and section")
        key = tuple(sorted((int(left), int(right))))
        if key in seen:
            raise ValueError("duplicate or reversed pair")
        seen.add(key)
    return np.array(pairs, dtype=np.int64, copy=True)


@dataclass(frozen=True)
class RelationSpec:
    """Frozen-by-protocol inputs; arrays are copied and validated when consumed.

    section_ids: N spot IDs; all other fields have M pair rows. psi is M by Q.
    support_mask is boolean, explicit, image-defined, and never inferred from RNA.
    Each retained condition must have positive support in every training patient.
    psi=1 instead gives an orientation-dependent signed residual difference. It
    must not be interpreted as an orientation-invariant physical relationship.
    pair_weights, when supplied, must be strictly positive; use support_mask to
    exclude a pair. Within each patient-condition, weights are normalized to one.
    """
    pairs: object
    section_ids: object
    condition_ids: object
    psi: object
    support_mask: object
    pair_weights: object = None


@dataclass(frozen=True)
class MomentSummary:
    keys: tuple
    moments: np.ndarray  # patient-condition by Q by output
    pair_counts: np.ndarray


def _relation_operator(patient_ids, relation):
    if not isinstance(relation, RelationSpec):
        raise ValueError("relation must be a RelationSpec")
    patients = _ids(patient_ids, len(patient_ids), "patient_ids")
    groups = tuple(sorted(set(patients)))
    if len(groups) < 2:
        raise ValueError("common-support relation comparisons require at least two patients")
    pairs = validate_pairs(relation.pairs, patients, relation.section_ids)
    n_pairs = len(pairs)
    conditions = _ids(relation.condition_ids, n_pairs, "condition_ids")
    psi = _numeric(relation.psi, "psi", (1, 2))
    if psi.ndim == 1:
        psi = psi[:, None]
    if len(psi) != n_pairs:
        raise ValueError("psi must have one row per pair")
    support = np.asarray(relation.support_mask)
    if support.dtype.kind != "b" or support.ndim != 1 or len(support) != n_pairs:
        raise ValueError("support_mask must be an explicit boolean per pair")
    if not support.any():
        raise ValueError("zero common support")
    if relation.pair_weights is None:
        weights = np.ones(n_pairs)
    else:
        weights = _numeric(relation.pair_weights, "pair_weights", (1,))
        if len(weights) != n_pairs or (weights <= 0).any():
            raise ValueError("pair_weights must be strictly positive and match pairs")
    pair_patients = patients[pairs[:, 0]]
    retained_conditions = tuple(sorted(set(conditions[support])))
    keys, operators, counts = [], [], []
    for patient in groups:
        for condition in retained_conditions:
            chosen = np.flatnonzero(support & (pair_patients == patient) & (conditions == condition))
            if not len(chosen):
                raise ValueError("condition lacks common support across all input patients")
            operator = np.zeros((psi.shape[1], len(patients)))
            weight_sum = weights[chosen].sum()
            if not np.isfinite(weight_sum) or weight_sum <= 0:
                raise ValueError("pair weight sum must be positive and finite")
            for pair_index in chosen:
                left, right = pairs[pair_index]
                contribution = weights[pair_index] / weight_sum * psi[pair_index]
                operator[:, left] += contribution
                operator[:, right] -= contribution
            if not np.isfinite(operator).all():
                raise ValueError("nonfinite moment operator")
            keys.append((str(patient), str(condition)))
            operators.append(operator)
            counts.append(len(chosen))
    return tuple(keys), np.stack(operators), np.asarray(counts, dtype=int)


def conditional_relation_moments(residual, patient_ids, relation):
    """Compute E_weight[psi * (r_i-r_j) | patient, condition] on fixed support.

    This is a descriptive moment, neither an independent-sample statistic nor a
    confidence interval. RNA residuals used here are not real biological states.
    """
    residual = _numeric(residual, "residual", (1, 2))
    if residual.ndim == 1:
        residual = residual[:, None]
    patients = _ids(patient_ids, len(residual), "patient_ids")
    keys, operator, counts = _relation_operator(patients, relation)
    moments = operator @ residual
    if not np.isfinite(moments).all():
        raise ValueError("nonfinite moments; rescale the fixed inputs")
    return MomentSummary(keys, moments, counts)


@dataclass(frozen=True)
class LinearModel:
    coefficients: np.ndarray  # features by outputs
    intercept: np.ndarray
    one_output: bool
    training_patients: tuple
    gamma: float
    # True identifies the within objective's missing level. False does not imply
    # identification: rank defects or new-patient baseline shifts can still occur.
    within_level_unidentified: bool
    mechanism_status: str = "direct_quadratic_baseline_not_new_algorithm"

    def predict(self, X):
        """H&E-derived fixed features only; no patient RNA or RNA mean accepted."""
        X = _numeric(X, "X", (2,))
        if X.shape[1] != len(self.coefficients):
            raise ValueError("prediction feature dimension differs from training")
        prediction = X @ self.coefficients + self.intercept
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite predictions; rescale the fixed inputs")
        return prediction[:, 0] if self.one_output else prediction


def fit_patient_ridge(X, y, patient_ids, *, alpha=1.0, gamma=1.0,
                      relation=None, moment_strength=0.0):
    """Fit direct linear baselines and an optional fixed conditional-moment term.

    Objective per output:
      mean_p mean_i[(r_pi - mean_i r_pi)^2]
      + gamma * mean_p[(mean_i r_pi)^2] + alpha * ||beta||^2
      + moment_strength * mean_(p,b,q)[m_pbq^2].
    r = y - intercept - X beta. The last term is omitted when strength is zero.
    A shared unpenalized intercept uses equal-patient training means; at gamma=0
    this is an explicit convention and is NOT learned target-patient restoration.
    Whole-patient replication leaves these first two terms unchanged; duplicating
    selected individual spots changes the empirical distribution and is not safe.
    """
    X = _numeric(X, "X", (2,))
    y = _numeric(y, "y", (1, 2))
    one_output = y.ndim == 1
    if one_output:
        y = y[:, None]
    if len(X) != len(y):
        raise ValueError("X and y row counts differ")
    patients = _ids(patient_ids, len(X), "patient_ids")
    groups = tuple(sorted(set(patients)))
    alpha, gamma = _scalar(alpha, "alpha"), _scalar(gamma, "gamma")
    moment_strength = _scalar(moment_strength, "moment_strength")
    if relation is None and moment_strength != 0:
        raise ValueError("positive moment_strength requires an explicit relation")
    means_x, means_y, design_rows, target_rows = [], [], [], []
    for group in groups:
        chosen = patients == group
        mx, my = X[chosen].mean(axis=0), y[chosen].mean(axis=0)
        means_x.append(mx)
        means_y.append(my)
        scale = np.sqrt(1 / (len(groups) * np.sum(chosen)))
        design_rows.append(scale * (X[chosen] - mx))
        target_rows.append(scale * (y[chosen] - my))
    means_x, means_y = np.asarray(means_x), np.asarray(means_y)
    global_x, global_y = means_x.mean(axis=0), means_y.mean(axis=0)
    if gamma:
        scale = np.sqrt(gamma / len(groups))
        design_rows.append(scale * (means_x - global_x))
        target_rows.append(scale * (means_y - global_y))
    if alpha:
        design_rows.append(np.sqrt(alpha) * np.eye(X.shape[1]))
        target_rows.append(np.zeros((X.shape[1], y.shape[1])))
    if relation is not None:
        _, operator, _ = _relation_operator(patients, relation)
        if moment_strength:
            flat_operator = operator.reshape(-1, len(X))
            scale = np.sqrt(moment_strength / len(flat_operator))
            design_rows.append(scale * (flat_operator @ X))
            target_rows.append(scale * (flat_operator @ y))
    design, target = np.vstack(design_rows), np.vstack(target_rows)
    if not np.isfinite(design).all() or not np.isfinite(target).all():
        raise ValueError("nonfinite quadratic system; rescale the fixed inputs")
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    intercept = global_y - global_x @ coefficients
    if not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():
        raise ValueError("nonfinite fitted coefficients")
    coefficients.setflags(write=False)
    intercept.setflags(write=False)
    return LinearModel(coefficients, intercept, one_output, tuple(str(g) for g in groups), gamma, gamma == 0)
