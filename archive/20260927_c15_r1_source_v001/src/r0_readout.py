"""Deterministic R0 point prediction and regional-query data layer.

This consumes already audited ST-Net counts and frozen image embeddings. It
does no image encoding, patient selection, geometry J/T, calibration, or real
experiment execution on import. The five-fold run is adaptive development.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
import time
from typing import Sequence

import numpy as np
from threadpoolctl import threadpool_limits


SEED = 20260924
PENALTIES = (0.1, 1.0, 10.0)
TAU = 0.5
MIN_REGION_SPOTS = 8
GENES_PER_FOLD = 8
RANK_SCORE_DECIMALS = 12  # Stable tie handling across gene-block sizes/BLAS vector paths.


@dataclass(frozen=True)
class SectionRecord:
    """One registered section; embeddings and counts use exact spot-ID order.

    Counts may be a NumPy memmap. The caller must verify source and embedding
    hashes and exclude border-crossing spots before constructing this record.
    No label is available to image feature construction.
    """

    section_id: str
    patient_id: str
    spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    xy: np.ndarray  # source full-resolution pixel columns/rows, shape N x 2
    embeddings: np.ndarray  # frozen H&E features, shape N x D
    counts: np.ndarray  # raw nonnegative integral assay counts, shape N x G
    feature_source_id: str | None = None  # same checkpoint, code and transform across cohort

    def __post_init__(self) -> None:
        for name in ("section_id", "patient_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be an explicit nonempty source ID")
        spot_ids = tuple(self.spot_ids)
        gene_ids = tuple(self.gene_ids)
        if (not spot_ids or len(set(spot_ids)) != len(spot_ids)
                or any(not isinstance(s, str) or not s for s in spot_ids)):
            raise ValueError("spot IDs must be unique nonempty source strings")
        if (not gene_ids or len(set(gene_ids)) != len(gene_ids)
                or any(not isinstance(s, str) or not s for s in gene_ids)):
            raise ValueError("gene IDs must be unique nonempty source strings")
        xy = np.asarray(self.xy)
        features = np.asarray(self.embeddings)
        counts = np.asarray(self.counts)
        n = len(spot_ids)
        if xy.shape != (n, 2) or xy.dtype.kind not in "fi" or not np.isfinite(xy).all():
            raise ValueError("XY must be a finite N x 2 raw pixel array")
        if (features.ndim != 2 or features.shape[0] != n or features.shape[1] < 1
                or features.dtype.kind not in "fi" or not np.isfinite(features).all()):
            raise ValueError("embeddings must be a finite N x D real array")
        if (counts.shape != (n, len(gene_ids)) or counts.dtype.kind not in "iu"
                or (counts.dtype.kind == "i" and np.any(counts < 0))):
            raise ValueError("counts must be a nonnegative integral N x G array")
        object.__setattr__(self, "spot_ids", spot_ids)
        object.__setattr__(self, "gene_ids", gene_ids)


@dataclass(frozen=True)
class FoldRoles:
    fold: int
    seed: int
    frozen_patient_order: tuple[str, ...]
    mean_fit: tuple[str, ...]
    tuning: tuple[str, ...]
    residual: tuple[str, ...]
    evaluation: tuple[str, ...]

    def role_of(self, patient_id: str) -> str:
        for name in ("mean_fit", "tuning", "residual", "evaluation"):
            if patient_id in getattr(self, name):
                return name
        raise ValueError(f"patient outside fold: {patient_id}")


@dataclass(frozen=True)
class RidgeModel:
    arm: str
    penalty: float
    tune_mse_by_penalty: tuple[tuple[float, float], ...]
    intercept_standardized: np.ndarray  # eight targets
    coefficients_standardized: np.ndarray  # feature x eight targets


@dataclass(frozen=True)
class SectionOutput:
    fold: int
    arm: str
    role: str
    patient_id: str
    section_id: str
    spot_ids: tuple[str, ...]
    gene_ids: tuple[str, ...]
    region_index: np.ndarray  # R0=lower x/y, R1=upper x/lower y, R2/R3 upper y
    zero_library_spots: int
    region_spot_counts: np.ndarray  # all retained spots
    region_valid_label_counts: np.ndarray
    spot_prediction: np.ndarray  # log1p normalized scale; every retained spot
    region_observed_mean: np.ndarray  # R x G; NaN unless all retained labels exist
    region_predicted_mean: np.ndarray  # R x G; all retained image spots
    regional_error_standardized: np.ndarray  # (observed-predicted)/mean-fit SD
    observed_contrast: np.ndarray  # (R1..R3 - R0)/mean-fit SD
    predicted_contrast: np.ndarray
    claim_direction: np.ndarray  # 0 if |predicted contrast| <= tau
    margin: np.ndarray  # abs(predicted contrast) - tau, including unclaimed
    claim_failure: np.ndarray  # 0/1 for available claimed contrast; NaN otherwise
    unclaimed_true: np.ndarray  # observed |contrast| > tau, no claim


@dataclass(frozen=True)
class FoldResult:
    roles: FoldRoles
    common_gene_ids: tuple[str, ...]
    selected_gene_ids: tuple[str, ...]
    candidate_gene_count: int
    selected_gene_scores: tuple[tuple[str, int, float], ...]
    target_mean_meanfit: np.ndarray
    target_sd_meanfit: np.ndarray
    feature_mean_meanfit: np.ndarray  # local + section mean
    feature_sd_meanfit: np.ndarray
    fit_weight_receipts: tuple[dict, ...]
    tune_weight_receipts: tuple[dict, ...]
    refit_weight_receipts: tuple[dict, ...]
    models: tuple[RidgeModel, ...]
    mean_control_refit: np.ndarray
    outputs: tuple[SectionOutput, ...]  # all four patient roles
    ridge_fit_count: int


@dataclass(frozen=True)
class ReadoutResult:
    seed: int
    frozen_patient_order: tuple[str, ...]
    common_gene_ids: tuple[str, ...]
    folds: tuple[FoldResult, ...]
    ridge_fit_count: int
    cpu_seconds: float
    wall_seconds: float
    blas_thread_limit: int
    numpy_version: str


def section_record_from_sources(stnet_section, embedding_payload: dict, *,
                                retained_counts: np.ndarray | None = None,
                                retained_count_spot_ids: Sequence[str] | None = None) -> SectionRecord:
    """Bind verified adapter counts to a verified frozen-encoder NPZ payload.

    The caller loads the NPZ through `frozen_kaiko_encoder.load_embeddings`
    with its expected file SHA-256. If crops excluded spots, pass a retained
    count memmap plus its exact source IDs; this function checks every value
    against the adapter one gene block at a time, avoiding a cohort-wide copy.
    """
    if embedding_payload.get("section_id") != stnet_section.section:
        raise ValueError("embedding section differs from source section")
    if embedding_payload.get("patient_id") != stnet_section.source_patient_label:
        raise ValueError("embedding patient differs from source patient")
    provenance = embedding_payload.get("provenance")
    if (not isinstance(provenance, dict) or
            provenance.get("input_manifest_sha256") != stnet_section.manifest_sha256 or
            provenance.get("catalog_manifest_sha256") != stnet_section.catalog_manifest_sha256):
        raise ValueError("embedding source manifest hashes differ from adapter")
    feature_identity = {key: provenance.get(key) for key in
                        ("model_weight_local_sha256", "encoder_code_sha256", "preprocessing")}
    if (not isinstance(feature_identity["model_weight_local_sha256"], str) or
            not isinstance(feature_identity["encoder_code_sha256"], str) or
            not isinstance(feature_identity["preprocessing"], dict)):
        raise ValueError("embedding checkpoint/code/transform identity is incomplete")
    feature_source_id = sha256(json.dumps(feature_identity, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    feature_ids = tuple(str(s) for s in embedding_payload["spot_ids"])
    source_ids = tuple(spot.source_id for spot in stnet_section.spots)
    source_index = {source_id: i for i, source_id in enumerate(source_ids)}
    try:
        selected_rows = [source_index[source_id] for source_id in feature_ids]
    except KeyError as exc:
        raise ValueError(f"embedding spot absent from source coordinates: {exc}") from exc
    if not feature_ids or len(feature_ids) != len(set(feature_ids)) or selected_rows != sorted(selected_rows):
        raise ValueError("embedding IDs must be a unique coordinate-order subsequence")
    expected_xy = np.asarray([(stnet_section.spots[i].x, stnet_section.spots[i].y)
                              for i in selected_rows], dtype=np.float64)
    if not np.array_equal(embedding_payload["xy"], expected_xy):
        raise ValueError("embedding XY differs from source float coordinates")
    if retained_counts is None:
        if len(feature_ids) != len(source_ids):
            raise ValueError("excluded image spots require an explicit retained count memmap")
        counts = stnet_section.counts
    else:
        if tuple(() if retained_count_spot_ids is None else retained_count_spot_ids) != feature_ids:
            raise ValueError("retained count source IDs differ from embedding order")
        counts = np.asarray(retained_counts)
        if counts.shape != (len(feature_ids), len(stnet_section.gene_ids)):
            raise ValueError("retained count matrix shape differs from source")
        for start in range(0, counts.shape[1], 1024):
            stop = min(start + 1024, counts.shape[1])
            if not np.array_equal(counts[:, start:stop], stnet_section.counts[selected_rows, start:stop]):
                raise ValueError("retained count values differ from adapter source rows")
    return SectionRecord(
        stnet_section.section, stnet_section.source_patient_label, feature_ids,
        tuple(stnet_section.gene_ids), expected_xy, embedding_payload["embeddings"],
        counts, feature_source_id,
    )


def plan_folds(patient_ids: Sequence[str], *, seed: int = SEED) -> tuple[FoldRoles, ...]:
    """Shuffle sorted unique patients once, then use five balanced outer folds."""
    patients = tuple(patient_ids)
    if (len(patients) != len(set(patients)) or
            any(not isinstance(p, str) or not p for p in patients)):
        raise ValueError("patient IDs must be unique nonempty source strings")
    ordered = sorted(patients)
    random.Random(seed).shuffle(ordered)
    frozen = tuple(ordered)
    eval_groups = tuple(tuple(frozen[i::5]) for i in range(5))
    roles = []
    for fold, evaluation in enumerate(eval_groups):
        evaluation_set = set(evaluation)
        remaining = tuple(p for p in frozen if p not in evaluation_set)
        tuning, residual, mean_fit = remaining[:3], remaining[3:7], remaining[7:]
        if not evaluation or len(tuning) != 3 or len(residual) != 4 or not mean_fit:
            raise ValueError("eligible patient count cannot support five disjoint R0 roles")
        roles.append(FoldRoles(fold, seed, frozen, mean_fit, tuning, residual, evaluation))
    return tuple(roles)


def region_partition(xy: np.ndarray, *, min_spots: int = MIN_REGION_SPOTS) -> tuple[np.ndarray, np.ndarray]:
    """Partition retained source XY at their bounding-box midpoints; RNA-free."""
    points = np.asarray(xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("XY must be a finite N x 2 array")
    if type(min_spots) is not int or min_spots < 1:
        raise ValueError("min_spots must be positive")
    if points.shape[0] < 4 * min_spots:
        raise ValueError("section lacks minimum four-rectangle support")
    mid = (points.min(axis=0) + points.max(axis=0)) / 2
    region = (points[:, 0] >= mid[0]).astype(np.int8) + 2 * (points[:, 1] >= mid[1]).astype(np.int8)
    counts = np.bincount(region, minlength=4)
    if np.any(counts < min_spots):
        raise ValueError(f"section lacks {min_spots} spots in every fixed rectangle")
    return region, counts


def common_gene_universe(records: Sequence[SectionRecord]) -> tuple[str, ...]:
    """Intersect headers only; never consult expression values or annotations."""
    if not records:
        raise ValueError("at least one eligible section is required")
    shared = set(records[0].gene_ids)
    for record in records[1:]:
        shared.intersection_update(record.gene_ids)
    if len(shared) < GENES_PER_FOLD:
        raise ValueError("fewer than eight exact common gene IDs")
    return tuple(sorted(shared))


def normalized_labels(record: SectionRecord, gene_ids: Sequence[str], *,
                      library_totals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize targets with ALL assayed genes in each spot's denominator."""
    positions = {gene: i for i, gene in enumerate(record.gene_ids)}
    try:
        columns = [positions[gene] for gene in gene_ids]
    except KeyError as exc:
        raise ValueError(f"requested gene absent from source header: {exc}") from exc
    library = (np.sum(record.counts, axis=1, dtype=np.float64) if library_totals is None
               else np.asarray(library_totals, dtype=np.float64))
    if library.shape != (len(record.spot_ids),) or np.any(library < 0) or not np.isfinite(library).all():
        raise ValueError("invalid all-assay library totals")
    valid = library > 0
    factors = np.zeros(len(valid), dtype=np.float64)
    factors[valid] = 10_000.0 / library[valid]
    y = np.asarray(record.counts[:, columns], dtype=np.float64)
    y *= factors[:, None]
    np.log1p(y, out=y)
    y[~valid] = np.nan
    return y, valid, library


def select_panel(
    records: Sequence[SectionRecord], fit_patient_ids: Sequence[str],
    common_genes: Sequence[str], *, block_genes: int = 1024,
) -> tuple[tuple[str, ...], int, tuple[tuple[str, int, float], ...]]:
    """Mean-fit RNA only: equal-section detection and variance within patient."""
    fit_patients = tuple(fit_patient_ids)
    if not fit_patients:
        raise ValueError("empty mean-fit patient role")
    by_patient = {p: [] for p in fit_patients}
    for record in records:
        if record.patient_id in by_patient:
            by_patient[record.patient_id].append(record)
    if any(not items for items in by_patient.values()):
        raise ValueError("mean-fit patient lacks a section")
    if type(block_genes) is not int or block_genes < 1:
        raise ValueError("block_genes must be positive")
    genes = tuple(common_genes)
    detection_patients = np.zeros(len(genes), dtype=np.int64)
    variance_score = np.zeros(len(genes), dtype=np.float64)
    fit_records = [record for sections in by_patient.values() for record in sections]
    fit_libraries = {record.section_id: np.sum(record.counts, axis=1, dtype=np.float64)
                     for record in fit_records}
    for start in range(0, len(genes), block_genes):
        stop = min(start + block_genes, len(genes))
        block = genes[start:stop]
        for patient in fit_patients:
            sections = by_patient[patient]
            detection = np.zeros(len(block), dtype=np.float64)
            variance = np.zeros(len(block), dtype=np.float64)
            for record in sections:
                values, valid, _ = normalized_labels(record, block,
                    library_totals=fit_libraries[record.section_id])
                if not valid.any():
                    raise ValueError(f"mean-fit section has no available labels: {record.section_id}")
                observed = values[valid]
                detection += np.mean(observed > 0, axis=0) / len(sections)
                variance += np.var(observed, axis=0, ddof=0) / len(sections)
            # Threshold each patient's equal-section detection, then count patients.
            detection_patients[start:stop] += detection >= 0.10
            variance_score[start:stop] += variance / len(fit_patients)
    threshold = math.ceil(len(fit_patients) / 2)
    candidates = [(gene, int(detection_patients[i]), float(variance_score[i]))
                  for i, gene in enumerate(genes) if detection_patients[i] >= threshold]
    ranked = sorted(candidates, key=lambda item: (-round(item[2], RANK_SCORE_DECIMALS), item[0]))
    if len(ranked) < GENES_PER_FOLD:
        raise ValueError("fewer than eight mean-fit-selected genes")
    return tuple(item[0] for item in ranked[:GENES_PER_FOLD]), len(candidates), tuple(ranked[:GENES_PER_FOLD])


def _patient_section_weights(records: Sequence[SectionRecord], valid: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], tuple[dict, ...]]:
    by_patient: dict[str, list[SectionRecord]] = {}
    for record in records:
        by_patient.setdefault(record.patient_id, []).append(record)
    if not by_patient:
        raise ValueError("role has no patients")
    patient_count = len(by_patient)
    weights: dict[str, np.ndarray] = {}
    receipts = []
    for patient, sections in by_patient.items():
        for record in sections:
            mask = valid[record.section_id]
            n = int(mask.sum())
            if n == 0:
                raise ValueError(f"section has no available labels: {record.section_id}")
            value = 1.0 / (patient_count * len(sections) * n)
            weight = np.where(mask, value, 0.0)
            weights[record.section_id] = weight
            receipts.append({"patient_id": patient, "section_id": record.section_id,
                             "patient_count": patient_count, "sections_in_patient": len(sections),
                             "valid_spots_in_section": n, "spot_weight": value})
    if not np.isclose(sum(w.sum() for w in weights.values()), 1.0, atol=1e-12):
        raise ValueError("patient-section weights do not sum to one")
    return weights, tuple(receipts)


def _design(record: SectionRecord, *, local_only: bool) -> np.ndarray:
    local = np.asarray(record.embeddings, dtype=np.float64)
    if local_only:
        return local
    section_mean = np.mean(local, axis=0)
    return np.concatenate((local, np.broadcast_to(section_mean, local.shape)), axis=1)


def _role_arrays(records: Sequence[SectionRecord], labels: dict[str, np.ndarray],
                 valid: dict[str, np.ndarray], weights: dict[str, np.ndarray],
                 *, local_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_parts, target_parts, weight_parts = [], [], []
    for record in records:
        mask = valid[record.section_id]
        feature_parts.append(_design(record, local_only=local_only)[mask])
        target_parts.append(labels[record.section_id][mask])
        weight_parts.append(weights[record.section_id][mask])
    return np.vstack(feature_parts), np.vstack(target_parts), np.concatenate(weight_parts)


def _weighted_moments(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.sum(values * weights[:, None], axis=0)
    variance = np.sum((values - mean)**2 * weights[:, None], axis=0)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def _ridge_system(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Centering leaves the intercept unpenalized. Weights sum to one, and the
    # penalty has no extra target-gene multiplier.
    xbar = np.sum(x * weights[:, None], axis=0)
    ybar = np.sum(y * weights[:, None], axis=0)
    xc, yc = x - xbar, y - ybar
    gram = xc.T @ (weights[:, None] * xc)
    cross = xc.T @ (weights[:, None] * yc)
    return xbar, ybar, gram, cross


def _solve_ridge(system: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                 penalty: float, *, width: int) -> tuple[np.ndarray, np.ndarray]:
    xbar, ybar, gram, cross = system
    penalized = gram[:width, :width].copy()
    penalized.flat[::width + 1] += penalty
    coefficient = np.linalg.solve(penalized, cross[:width])
    intercept = ybar - xbar[:width] @ coefficient
    return intercept, coefficient


def _predict(model: RidgeModel, record: SectionRecord, xmean: np.ndarray,
             xsd: np.ndarray, ymean: np.ndarray, ysd: np.ndarray) -> np.ndarray:
    x = _design(record, local_only=model.arm == "local_only")
    width = x.shape[1]
    z = (x - xmean[:width]) / xsd[:width]
    return (model.intercept_standardized + z @ model.coefficients_standardized) * ysd + ymean


def smooth_four_neighbors(prediction: np.ndarray, xy: np.ndarray, spot_ids: Sequence[str]) -> np.ndarray:
    """Fixed self+four-nearest mean, ties resolved by exact source spot ID."""
    points = np.asarray(xy, dtype=np.float64)
    if len(points) < 5 or len(spot_ids) != len(points) or prediction.shape[0] != len(points):
        raise ValueError("four-neighbor smoother needs five ordered spots")
    source_order = np.argsort(np.asarray(spot_ids, dtype="U"), kind="stable")
    lex_rank = np.empty(len(points), dtype=np.int64)
    lex_rank[source_order] = np.arange(len(points))
    result = np.empty_like(prediction, dtype=np.float64)
    for i in range(len(points)):
        distance = np.sum((points - points[i])**2, axis=1)
        distance[i] = np.inf
        neighbors = np.lexsort((lex_rank, distance))[:4]
        result[i] = np.mean(prediction[np.r_[i, neighbors]], axis=0)
    return result


def _section_output(fold: int, arm: str, role: str, record: SectionRecord,
                    panel: tuple[str, ...], labels: np.ndarray, valid: np.ndarray,
                    prediction: np.ndarray, region: np.ndarray, region_counts: np.ndarray,
                    target_sd: np.ndarray) -> SectionOutput:
    observed = np.full((4, len(panel)), np.nan, dtype=np.float64)
    predicted = np.empty((4, len(panel)), dtype=np.float64)
    valid_counts = np.zeros(4, dtype=np.int64)
    for r in range(4):
        member = region == r
        observed_member = member & valid
        valid_counts[r] = int(observed_member.sum())
        # Preserve deployment support. A partial observed region cannot be
        # compared with its prediction over all image spots.
        if valid_counts[r] == region_counts[r]:
            observed[r] = np.mean(labels[observed_member], axis=0)
        predicted[r] = np.mean(prediction[member], axis=0)
    regional_error = (observed - predicted) / target_sd
    observed_contrast = (observed[1:] - observed[0]) / target_sd
    predicted_contrast = (predicted[1:] - predicted[0]) / target_sd
    margin = np.abs(predicted_contrast) - TAU
    direction = np.where(margin > 0, np.sign(predicted_contrast), 0).astype(np.int8)
    available = np.isfinite(observed_contrast)
    failure = np.full_like(observed_contrast, np.nan)
    claimed_and_observed = (direction != 0) & available
    failure[claimed_and_observed] = (
        direction[claimed_and_observed] * observed_contrast[claimed_and_observed] <= TAU
    ).astype(np.float64)
    unclaimed_true = (direction == 0) & available & (np.abs(observed_contrast) > TAU)
    return SectionOutput(
        fold, arm, role, record.patient_id, record.section_id, record.spot_ids, panel,
        region.copy(), int((~valid).sum()), region_counts.copy(), valid_counts,
        prediction.copy(), observed, predicted, regional_error,
        observed_contrast, predicted_contrast, direction, margin, failure, unclaimed_true,
    )


def run_readout(records: Sequence[SectionRecord], *, seed: int = SEED,
                max_cpu_seconds: float = 1800.0) -> ReadoutResult:
    """Run the frozen five-fold R0 readout; max 40 ridge fits, four BLAS threads.

    The caller must preregister and authorize any real cohort run. This function
    does not itself write receipts, fetch data, or invoke an encoder.
    """
    if seed != SEED:
        raise ValueError("R0 protocol fixes seed 20260924")
    if not isinstance(max_cpu_seconds, (int, float)) or not 0 < max_cpu_seconds <= 1800:
        raise ValueError("R0 CPU ceiling must be in (0, 1800] seconds")
    records = tuple(records)
    feature_sources = {r.feature_source_id for r in records}
    if len(feature_sources) != 1 or None in feature_sources or "" in feature_sources:
        raise ValueError("all sections require one explicit frozen checkpoint/code/transform identity")
    if len({r.section_id for r in records}) != len(records):
        raise ValueError("duplicate section IDs")
    if len({r.embeddings.shape[1] for r in records}) != 1:
        raise ValueError("frozen embedding dimensions differ across sections")
    common = common_gene_universe(records)
    patient_ids = tuple(sorted({r.patient_id for r in records}))
    roles = plan_folds(patient_ids, seed=seed)
    regions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record in records:
        regions[record.section_id] = region_partition(record.xy)
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    fit_count = 0
    fold_results = []

    def budget_check() -> None:
        if time.process_time() - cpu_start > max_cpu_seconds:
            raise TimeoutError("R0 1800 CPU-second ceiling exceeded; stop and record measured receipt")

    with threadpool_limits(limits=4, user_api="blas"):
        for fold_roles in roles:
            budget_check()
            panel, candidate_count, selected_scores = select_panel(records, fold_roles.mean_fit, common)
            labels: dict[str, np.ndarray] = {}
            valid: dict[str, np.ndarray] = {}
            for record in records:
                labels[record.section_id], valid[record.section_id], _ = normalized_labels(record, panel)
            fit_records = tuple(r for r in records if r.patient_id in fold_roles.mean_fit)
            tune_records = tuple(r for r in records if r.patient_id in fold_roles.tuning)
            refit_records = fit_records + tune_records
            fit_weights, fit_receipts = _patient_section_weights(fit_records, valid)
            tune_weights, tune_receipts = _patient_section_weights(tune_records, valid)
            refit_weights, refit_receipts = _patient_section_weights(refit_records, valid)
            xfit, yfit, wfit = _role_arrays(fit_records, labels, valid, fit_weights, local_only=False)
            xtune, ytune, wtune = _role_arrays(tune_records, labels, valid, tune_weights, local_only=False)
            xrefit, yrefit, wrefit = _role_arrays(refit_records, labels, valid, refit_weights, local_only=False)
            xmean, xsd = _weighted_moments(xfit, wfit)
            ymean, ysd = _weighted_moments(yfit, wfit)
            if np.any(ysd <= 0) or not np.isfinite(ysd).all():
                raise ValueError("selected gene has zero mean-fit scale; eight-gene contract fails")
            xsd = np.where(xsd > 0, xsd, 1.0)
            zfit_x, ztune_x = (xfit - xmean) / xsd, (xtune - xmean) / xsd
            zrefit_x = (xrefit - xmean) / xsd
            zfit_y, ztune_y = (yfit - ymean) / ysd, (ytune - ymean) / ysd
            zrefit_y = (yrefit - ymean) / ysd
            mean_control = np.sum(wrefit[:, None] * yrefit, axis=0)
            del xfit, xtune, xrefit, yfit, ytune, yrefit
            fit_system = _ridge_system(zfit_x, zfit_y, wfit)
            refit_system = _ridge_system(zrefit_x, zrefit_y, wrefit)
            models = []
            for arm in ("local_plus_section_mean", "local_only"):
                width = zfit_x.shape[1] if arm == "local_plus_section_mean" else zfit_x.shape[1] // 2
                tune_scores = []
                for penalty in PENALTIES:
                    budget_check()
                    if fit_count >= 40:
                        raise RuntimeError("R0 ridge fit count exceeded 40")
                    intercept, coefficient = _solve_ridge(fit_system, penalty, width=width)
                    fit_count += 1
                    tuning_prediction = intercept + ztune_x[:, :width] @ coefficient
                    mse = float(np.sum(wtune[:, None] * (tuning_prediction - ztune_y)**2)
                                / len(panel))
                    tune_scores.append((penalty, mse))
                    budget_check()
                # Exact equal tuning MSE favors the larger penalty.
                best_mse = min(mse for _, mse in tune_scores)
                chosen = max(p for p, mse in tune_scores if mse == best_mse)
                budget_check()
                if fit_count >= 40:
                    raise RuntimeError("R0 ridge fit count exceeded 40")
                intercept, coefficient = _solve_ridge(refit_system, chosen, width=width)
                fit_count += 1
                models.append(RidgeModel(arm, chosen, tuple(tune_scores), intercept, coefficient))
                budget_check()
            del zfit_x, ztune_x, zrefit_x, zfit_y, ztune_y, zrefit_y
            del fit_system, refit_system
            outputs = []
            for record in records:
                region, region_counts = regions[record.section_id]
                role = fold_roles.role_of(record.patient_id)
                section_labels = labels[record.section_id]
                section_valid = valid[record.section_id]
                for model in models:
                    prediction = _predict(model, record, xmean, xsd, ymean, ysd)
                    outputs.append(_section_output(fold_roles.fold, model.arm, role, record,
                        panel, section_labels, section_valid, prediction, region, region_counts, ysd))
                    smooth = smooth_four_neighbors(prediction, record.xy, record.spot_ids)
                    outputs.append(_section_output(fold_roles.fold, model.arm + "_smoothed", role,
                        record, panel, section_labels, section_valid, smooth, region, region_counts, ysd))
                mean_prediction = np.broadcast_to(mean_control, (len(record.spot_ids), len(panel)))
                outputs.append(_section_output(fold_roles.fold, "mean_control", role, record,
                    panel, section_labels, section_valid, mean_prediction, region, region_counts, ysd))
            fold_results.append(FoldResult(
                fold_roles, common, panel, candidate_count, selected_scores,
                ymean, ysd, xmean, xsd, fit_receipts, tune_receipts, refit_receipts,
                tuple(models), mean_control, tuple(outputs), len(models) * 4,
            ))
            budget_check()
    if fit_count != 40:
        raise RuntimeError(f"R0 expected exactly 40 ridge fits; observed {fit_count}")
    return ReadoutResult(seed, roles[0].frozen_patient_order, common, tuple(fold_results),
                         fit_count, time.process_time() - cpu_start,
                         time.perf_counter() - wall_start, 4, np.__version__)
