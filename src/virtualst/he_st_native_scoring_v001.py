"""Independent native observed-count scores. NumPy64 only; no I/O or fitting.

Rows are the declared native supports, columns the fixed fitting-defined panel.
The row-mean/residual split is a mask-dependent identity, not biological truth.
The primary statistic is the mean of case-relative errors, never a pooled ratio.
"""
import hashlib
import json
import math
import re
from collections.abc import Mapping

import numpy as np


CASE_SCHEMA = "virtualst.native_count_case_score.v001"
AGGREGATE_SCHEMA = "virtualst.native_count_aggregate_score.v001"
_HEX = re.compile(r"^[0-9a-f]{64}$")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _ids(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(label + " must be an ordered collection")
    result = tuple(values)
    if (not result or any(type(v) is not str or not v.strip() for v in result)
            or len(set(result)) != len(result)):
        raise ValueError(label + " must contain unique nonempty strings")
    return result


def _name(value, label):
    if type(value) is not str or not value.strip():
        raise ValueError(label + " must be a nonempty string")
    return value


def _array_digest(value):
    dtype = "bool" if value.dtype == np.bool_ else "float64"
    array = np.ascontiguousarray(value, dtype=np.bool_ if dtype == "bool" else "<f8")
    # Canonical missing-value payloads, independent of the input NaN bit pattern.
    if dtype == "float64" and np.isnan(array).any():
        array = array.copy()
        array[np.isnan(array)] = np.nan
    h = hashlib.sha256()
    h.update(json.dumps([dtype, list(array.shape)], separators=(",", ":")).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def _pairs(value, n):
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and not value:
        return np.empty((0, 2), dtype=np.int64)  # canonical JSON for an E=0 graph
    pairs = np.asarray(value)
    if (pairs.ndim != 2 or pairs.shape[1] != 2
            or pairs.dtype.kind not in "iu" or pairs.dtype == np.bool_):
        raise ValueError("neighbor_pairs must be an integer E-by-2 array")
    if (np.any(pairs < 0) or np.any(pairs >= n) or np.any(pairs[:, 0] >= pairs[:, 1])
            or len(set(map(tuple, pairs.tolist()))) != len(pairs)):
        raise ValueError("neighbor pairs require unique in-range canonical i<j edges")
    # Edge order does not change the graph identity.
    return np.asarray(sorted(map(tuple, pairs.tolist())), dtype=np.int64).reshape(-1, 2)


def make_neighbor_pairs(centers_xy, window_side, radius_factor=1.5, max_pairs=1000000):
    """H-only radius graph, complete or rejected at a finite edge cap.

    The caller freezes this geometry graph before outcomes. No nearest-neighbor
    or outcome-dependent edge selection, truncation, or automatic graph tuning.
    """
    centers = np.asarray(centers_xy)
    if (centers.dtype != np.float64 or centers.ndim != 2 or centers.shape[1] != 2
            or not len(centers) or not np.isfinite(centers).all()):
        raise ValueError("finite N-by-2 float64 centers required")
    if (isinstance(window_side, (bool, np.bool_)) or not math.isfinite(window_side)
            or window_side <= 0 or isinstance(radius_factor, (bool, np.bool_))
            or not math.isfinite(radius_factor) or radius_factor <= 0
            or type(max_pairs) is not int or max_pairs < 0):
        raise ValueError("positive finite radius and finite nonnegative integer edge cap required")
    radius = float(window_side) * float(radius_factor)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius overflow or underflow")
    edges = []
    # One row of distances at a time bounds temporary memory; no NxN allocation.
    for i in range(len(centers) - 1):
        with np.errstate(over="ignore"):
            delta = centers[i + 1:] - centers[i]
            distance = np.hypot(delta[:, 0], delta[:, 1])
        for offset in np.flatnonzero(distance <= radius):
            if len(edges) >= max_pairs:
                raise ValueError("neighbor graph exceeds max_pairs; no partial graph returned")
            edges.append((i, i + 1 + int(offset)))
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def score_case(case_id, Y, M, predictions_by_arm, *, support_ids, gene_ids,
               source_key, expected_arms, neighbor_pairs=None):
    """Score every arm with an identical ordered truth/mask, rejecting partial cases."""
    case_id, source_key = _name(case_id, "case_id"), _name(source_key, "source_key")
    supports, genes, arm_ids = (_ids(support_ids, "support_ids"),
                               _ids(gene_ids, "gene_ids"),
                               _ids(expected_arms, "expected_arms"))
    shape = (len(supports), len(genes))
    if not isinstance(Y, np.ndarray) or Y.dtype != np.float64 or Y.shape != shape:
        raise ValueError("Y must be ordered N-by-G float64")
    if not isinstance(M, np.ndarray) or M.dtype != np.bool_ or M.shape != shape:
        raise ValueError("M must be an ordered N-by-G bool mask")
    if (not np.array_equal(np.isnan(Y), ~M) or not np.isfinite(Y[M]).all()
            or np.any(Y[M] < 0) or not M.any()):
        raise ValueError("finite nonnegative observed truth; NaN exactly off M; nonempty observations required")
    if not isinstance(predictions_by_arm, Mapping) or set(predictions_by_arm) != set(arm_ids):
        raise ValueError("exactly every expected arm required")
    for arm in arm_ids:
        pred = predictions_by_arm[arm]
        if (not isinstance(pred, np.ndarray) or pred.dtype != np.float64
                or pred.shape != shape or not np.isfinite(pred).all() or np.any(pred < 0)):
            raise ValueError("every prediction must be aligned finite nonnegative float64, including missing entries")
    edges = _pairs(neighbor_pairs, len(supports))
    q = M.sum(axis=1)
    active = q > 0
    n_observed, n_active = int(M.sum()), int(active.sum())
    clean_truth = np.where(M, Y, 0.)  # remove NaNs before ANY arithmetic
    if edges is not None:
        common = M[edges[:, 0]] & M[edges[:, 1]]
        common_count = int(common.sum())
        spatial_status = "AVAILABLE" if common_count else "NO_COMMON_OBSERVED_EDGE"
    else:
        common, common_count, spatial_status = None, 0, "NOT_REQUESTED"
    scores = {}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for arm in arm_ids:
                pred = predictions_by_arm[arm]
                residual = np.zeros(shape, dtype=np.float64)
                np.subtract(pred, clean_truth, out=residual, where=M)
                sse = float(np.square(residual).sum())
                row_sum = residual.sum(axis=1)
                row_mean = np.divide(row_sum, q, out=np.zeros(len(q)), where=active)
                row_sse = float((q * np.square(row_mean)).sum())
                centered = np.where(M, residual - row_mean[:, None], 0.)
                within_sse = float(np.square(centered).sum())
                spatial_mse = spatial_mae = None
                if common_count:
                    difference_error = residual[edges[:, 0]] - residual[edges[:, 1]]
                    spatial_mse = float(np.square(difference_error[common]).sum() / common_count)
                    spatial_mae = float(np.abs(difference_error[common]).sum() / common_count)
                scores[arm] = dict(
                    mse=sse / n_observed, mae=float(np.abs(residual).sum() / n_observed),
                    sse=sse, sse_row_mean=row_sse, sse_within_row=within_sse,
                    sse_partition_error=float(sse - row_sse - within_sse),
                    panel_mass_mse=float(np.square(row_sum[active]).sum() / n_active),
                    spatial_difference_mse=spatial_mse, spatial_difference_mae=spatial_mae,
                    prediction_sha256=_array_digest(pred))
    except FloatingPointError as exc:
        raise ValueError("score arithmetic overflow; no partial score returned") from exc
    result = dict(schema=CASE_SCHEMA, case_id=case_id, source_key=source_key,
        identity=dict(support_ids=list(supports), gene_ids=list(genes),
                      order_sha256=_digest([case_id, source_key, supports, genes]),
                      truth_sha256=_array_digest(Y), mask_sha256=_array_digest(M)),
        observation=dict(supports=len(supports), genes=len(genes), entries=n_observed,
                         active_rows=n_active, missing_rows=int((~active).sum()),
                         partial_panel_rows=int(((q > 0) & (q < len(genes))).sum()),
                         panel_mass_scope="observed genes per active row; partial panels retained",
                         sse_split_scope="mask-dependent row-mean plus within-row algebraic identity"),
        neighbors=dict(status=spatial_status, edges=0 if edges is None else len(edges),
                       observed_gene_pairs=common_count,
                       pairs_sha256=None if edges is None else _digest(edges.tolist())),
        arms=scores)
    # Python's JSON encoder also guards against finite-input reduction overflow.
    json.dumps(result, allow_nan=False)
    return result


def _relative(candidate, reference):
    if reference == 0.:
        return 0. if candidate == 0. else None
    value = 100. * (1. - candidate / reference)
    if not math.isfinite(value):
        raise ValueError("relative-error arithmetic overflow")
    return value


def _validate_case_score(row, arms):
    """Validate complete score identities before aggregating saved case JSON.

    Hashes bind the score to arrays when the independent artifact verifier
    recomputes them. This array-free entry cannot authenticate the raw arrays.
    """
    source = _name(row["source_key"], "source_key")
    case = _name(row["case_id"], "case_id")
    identity, obs, neighbors = row["identity"], row["observation"], row["neighbors"]
    supports, genes = _ids(identity["support_ids"], "support_ids"), _ids(identity["gene_ids"], "gene_ids")
    for field in ("order_sha256", "truth_sha256", "mask_sha256"):
        if type(identity[field]) is not str or not _HEX.fullmatch(identity[field]):
            raise ValueError("complete identity hashes required")
    if identity["order_sha256"] != _digest([case, source, supports, genes]):
        raise ValueError("case/source/support/panel order hash mismatch")
    for field in ("supports", "genes", "entries", "active_rows", "missing_rows", "partial_panel_rows"):
        if type(obs[field]) is not int or obs[field] < 0:
            raise ValueError("complete nonnegative integer observation counts required")
    if (obs["supports"] != len(supports) or obs["genes"] != len(genes)
            or not 0 < obs["active_rows"] <= obs["entries"] <= len(supports)*len(genes)
            or obs["active_rows"] + obs["missing_rows"] != len(supports)
            or obs["partial_panel_rows"] > obs["active_rows"]):
        raise ValueError("observation dimensions/counts disagree")
    if neighbors["status"] not in ("NOT_REQUESTED", "AVAILABLE", "NO_COMMON_OBSERVED_EDGE"):
        raise ValueError("complete spatial availability required")
    for field in ("edges", "observed_gene_pairs"):
        if type(neighbors[field]) is not int or neighbors[field] < 0:
            raise ValueError("nonnegative integer edge counts required")
    requested = neighbors["status"] != "NOT_REQUESTED"
    if ((requested and (type(neighbors["pairs_sha256"]) is not str
                        or not _HEX.fullmatch(neighbors["pairs_sha256"])))
            or (not requested and (neighbors["pairs_sha256"] is not None or neighbors["edges"]
                                   or neighbors["observed_gene_pairs"]))
            or (neighbors["status"] == "AVAILABLE") != (neighbors["observed_gene_pairs"] > 0)):
        raise ValueError("spatial status/hash/count mismatch")
    for arm in arms:
        score = row["arms"][arm]
        if type(score["prediction_sha256"]) is not str or not _HEX.fullmatch(score["prediction_sha256"]):
            raise ValueError("prediction hash required for every arm")
        for field in ("mse", "mae", "sse", "sse_row_mean", "sse_within_row", "panel_mass_mse"):
            value = score[field]
            if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
                raise ValueError("complete finite nonnegative arm metrics required")
        if score["mse"] != score["sse"] / obs["entries"]:
            raise ValueError("MSE/SSE/observation count mismatch")
        error = score["sse_partition_error"]
        if not math.isfinite(error) or error != score["sse"]-score["sse_row_mean"]-score["sse_within_row"]:
            raise ValueError("SSE partition error mismatch")
        for field in ("spatial_difference_mse", "spatial_difference_mae"):
            value = score[field]
            if neighbors["status"] == "AVAILABLE":
                if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
                    raise ValueError("finite spatial metrics required when available")
            elif value is not None:
                raise ValueError("unavailable spatial metric must be null")
    return genes


def aggregate_scores(case_scores, *, candidate_arm, primary_arm,
                     expected_case_ids, expected_arms,
                     target_percent=30., minimum_percent=20.):
    """Case-equal primary statistic with strict minimum; no case-win/control veto."""
    cases, arms = _ids(expected_case_ids, "expected_case_ids"), _ids(expected_arms, "expected_arms")
    if candidate_arm not in arms or primary_arm not in arms or candidate_arm == primary_arm:
        raise ValueError("distinct expected candidate and primary arms required")
    if (isinstance(target_percent, (bool, np.bool_)) or isinstance(minimum_percent, (bool, np.bool_))
            or not math.isfinite(target_percent) or not math.isfinite(minimum_percent)
            or not 0 <= minimum_percent < target_percent <= 100):
        raise ValueError("finite 0<=minimum<target<=100 required")
    by_case = {}
    panel = None
    for row in case_scores:
        if not isinstance(row, Mapping) or row.get("schema") != CASE_SCHEMA:
            raise ValueError("case score schema required")
        case_id = row.get("case_id")
        if case_id not in cases or case_id in by_case or set(row.get("arms", {})) != set(arms):
            raise ValueError("exact expected cases/arms without duplicate or dropping required")
        try:
            genes = _validate_case_score(row, arms)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("complete case score fields required") from exc
        if panel is None:
            panel = genes
        if genes != panel or type(row["observation"]["entries"]) is not int or row["observation"]["entries"] <= 0:
            raise ValueError("same ordered panel and nonempty observations required")
        by_case[case_id] = row
    if set(by_case) != set(cases):
        raise ValueError("no expected scoring case may be dropped")
    rows = [by_case[case_id] for case_id in cases]
    arm_means = {arm: float(np.mean([row["arms"][arm]["mse"] for row in rows])) for arm in arms}
    contrasts = {}
    for reference in arms:
        if reference == candidate_arm:
            continue
        candidate = [row["arms"][candidate_arm]["mse"] for row in rows]
        baseline = [row["arms"][reference]["mse"] for row in rows]
        relative = [_relative(c, b) for c, b in zip(candidate, baseline)]
        defined = all(v is not None for v in relative)
        contrasts[reference] = dict(
            case_relative_reduction_percent=dict(zip(cases, relative)),
            mean_case_relative_reduction_percent=float(np.mean(relative)) if defined else None,
            median_case_relative_reduction_percent=float(np.median(relative)) if defined else None,
            population_std_descriptive_percent=float(np.std(relative)) if defined else None,
            range_percent=[float(min(relative)), float(max(relative))] if defined else None,
            ratio_of_mean_MSE_reduction_percent=_relative(arm_means[candidate_arm], arm_means[reference]),
            wins=sum(c < b for c, b in zip(candidate, baseline)),
            ties=sum(c == b for c, b in zip(candidate, baseline)),
            undefined_cases=[case for case, value in zip(cases, relative) if value is None])
    primary = dict(contrasts[primary_arm])
    mean = primary["mean_case_relative_reduction_percent"]
    status = ("UNDEFINED_ZERO_REFERENCE" if mean is None else
              "TARGET_MET" if mean >= target_percent else
              "USEFUL_BELOW_TARGET" if mean > minimum_percent else "BELOW_MINIMUM")
    primary.update(status=status, candidate_arm=candidate_arm, reference_arm=primary_arm,
                   target_percent=float(target_percent), minimum_percent=float(minimum_percent),
                   minimum_is_strict=True, hard_case_win_requirement=None,
                   strongest_internal_primary_veto=False)
    result = dict(schema=AGGREGATE_SCHEMA, case_ids=list(cases), arm_ids=list(arms),
                  primary=primary, descriptive_mean_case_MSE=arm_means,
                  candidate_contrasts=contrasts, case_scores=rows,
                  inference="descriptive adaptive case-equal comparison; no population p-values")
    json.dumps(result, allow_nan=False)
    return result
