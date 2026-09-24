"""R0 direct regional-query scores and joint capture-support decisions.

This is a descriptive, small-dimensional numerical calculation. Fixed q values
are sensitivity settings, not calibrated risk thresholds or certificates.
Shapes use only residual-role patients, with equal patients and equal retained
sections within each patient. Evaluation labels never define claims or costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import floor, isfinite
from typing import Mapping, Sequence

import numpy as np

from src.r0_readout import FoldResult, SectionOutput


TAU = 0.5
ETA = 1.0 / 3.0
FIXED_Q = (0.0, 1.0, 4.0, 9.0)
COST_FRACTIONS = (0.5, 1.0)
SHAPE_NAMES = ("diagonal_query", "propagated_diagonal_regional", "propagated_half_shrinkage")
A = np.array([[-1.0, 1.0, 0.0, 0.0],
              [-1.0, 0.0, 1.0, 0.0],
              [-1.0, 0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class ShapeFit:
    fold: int
    arm: str
    variant: str  # raw or bias_only
    gene_ids: tuple[str, ...]
    residual_patient_ids: tuple[str, ...]
    bias: np.ndarray  # 4 x G, patient/section balanced
    regional_second_moment: np.ndarray  # G x 4 x 4, uncentered H
    regional_covariance: np.ndarray  # G x 4 x 4, H-bb'
    diagonal_floor: np.ndarray  # G
    query_shapes: dict[str, np.ndarray]  # each G x 3 x 3
    complete_sections_per_gene_patient: dict[str, dict[str, int]]
    incomplete_sections_per_gene_patient: dict[str, dict[str, int]]


@dataclass(frozen=True)
class Report:
    patient_id: str
    section_id: str
    gene_id: str
    gene_index: int
    targets: tuple[int, ...]  # 1,2,3: target region index, never R0
    directions: tuple[int, ...]
    margins: tuple[float, ...]
    support_mask: int  # R0 plus every target rectangle used by the report
    score_j: float
    truth_status: str  # good, bad or unknown
    claim_outcomes: tuple[str, ...]  # correct, wrong or unknown

    @property
    def claim_count(self) -> int:
        return len(self.targets)


@dataclass(frozen=True)
class PatientT:
    patient_id: str
    status: str  # exact or unknown
    exact_t: float | None
    known_bad_lower_bound: float
    possible_bad_upper_bound: float
    known_bad_report_count: int
    unknown_report_count: int


@dataclass(frozen=True)
class SupportCost:
    unique_spot_count: int
    pixel_area: float
    nominal_area_um2: float | None = None


@dataclass(frozen=True)
class Selection:
    section_id: str
    patient_id: str
    shape_name: str
    q: float
    cost_fraction: float
    selected_reports: tuple[Report, ...]
    claim_count: int
    correct_claim_count: int
    wrong_claim_count: int
    unknown_claim_count: int
    union_mask: int
    union_cost: SupportCost
    cost_cap_pixel_area: float
    report_error_proportions: tuple[float | None, ...]


@dataclass(frozen=True)
class Inversion:
    section_id: str
    patient_id: str
    gene_id: str
    bad_targets: tuple[int, ...]
    correct_targets: tuple[int, ...]
    j_bad: float
    j_correct: float
    common_support_mask: int
    common_support_cost: SupportCost


@dataclass(frozen=True)
class InversionAudit:
    section_id: str
    patient_id: str
    shape_name: str
    cost_fraction: float
    feasible_matched_pair_count: int
    inversion_count: int
    inversion_fraction: float | None  # None means no matched pair is available
    inversions: tuple[Inversion, ...]


@dataclass(frozen=True)
class FoldGeometryResult:
    fold: int
    arm: str
    variant: str
    shape_fit: ShapeFit
    report_families: dict[str, dict[str, tuple[Report, ...]]]  # shape -> section
    patient_t: dict[str, dict[str, PatientT]]  # shape -> patient
    selections: tuple[Selection, ...]
    inversion_audits: tuple[InversionAudit, ...]
    interpretation: str = "fixed-q descriptive development curves; no calibrated coverage claim"


def _as_complete_error(output: SectionOutput, gene_count: int) -> np.ndarray | None:
    array = np.asarray(output.regional_error_standardized, dtype=np.float64)
    if array.shape != (4, gene_count):
        raise ValueError("regional error shape differs from four regions and gene IDs")
    if np.isinf(array).any():
        raise ValueError("regional errors contain infinity")
    return array if np.isfinite(array).all() else None


def _query_shapes_from_regional(second: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    genes = second.shape[0]
    floors = 1e-6 * np.maximum(np.trace(second, axis1=1, axis2=2) / 4.0, 1.0)
    shapes = {name: np.empty((genes, 3, 3), dtype=np.float64) for name in SHAPE_NAMES}
    for gene_index in range(genes):
        h = (second[gene_index] + second[gene_index].T) / 2.0
        jitter = float(floors[gene_index])
        ahat = A @ h @ A.T
        shapes["diagonal_query"][gene_index] = np.diag(np.diag(ahat) + jitter)
        regional_diagonal = np.diag(np.diag(h) + jitter)
        shapes["propagated_diagonal_regional"][gene_index] = A @ regional_diagonal @ A.T
        shrunk = 0.5 * h + 0.5 * np.diag(np.diag(h)) + jitter * np.eye(4)
        shapes["propagated_half_shrinkage"][gene_index] = A @ shrunk @ A.T
        for name in SHAPE_NAMES:
            value = shapes[name][gene_index]
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite query shape: {name}, gene index {gene_index}")
            try:
                np.linalg.cholesky(value)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"query shape not positive definite: {name}, gene index {gene_index}") from exc
    return floors, shapes


def fit_error_shapes(fold: FoldResult, *, arm: str = "local_plus_section_mean") -> ShapeFit:
    """Fit H, b and the three frozen controls without evaluation RNA."""
    gene_ids = tuple(fold.selected_gene_ids)
    if not gene_ids or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("fold selected gene IDs must be unique and nonempty")
    patients = tuple(fold.roles.residual)
    if not patients or len(set(patients)) != len(patients):
        raise ValueError("residual role must contain unique patients")
    residual = [o for o in fold.outputs if o.role == "residual" and o.arm == arm]
    if not residual or set(o.patient_id for o in residual) != set(patients):
        raise ValueError("residual outputs do not cover exactly the residual-role patients")
    if len({(o.patient_id, o.section_id) for o in residual}) != len(residual):
        raise ValueError("duplicate patient/section residual output")
    if any(o.fold != fold.roles.fold or tuple(o.gene_ids) != gene_ids for o in residual):
        raise ValueError("residual output fold or gene order differs from fold")

    genes = len(gene_ids)
    complete = {gene: {} for gene in gene_ids}
    incomplete = {gene: {} for gene in gene_ids}
    per_patient_mean = []
    per_patient_second = []
    for patient_id in patients:
        own = [o for o in residual if o.patient_id == patient_id]
        matrices = [v for o in own if (v := _as_complete_error(o, genes)) is not None]
        for gene in gene_ids:
            complete[gene][patient_id] = len(matrices)
            incomplete[gene][patient_id] = len(own) - len(matrices)
        if not matrices:
            raise ValueError(f"no complete four-region/eight-gene residual section for patient {patient_id}")
        stack = np.stack(matrices)  # sections x four regions x genes
        per_patient_mean.append(stack.mean(axis=0))
        per_patient_second.append(np.einsum("srg,stg->grt", stack, stack) / len(stack))
    bias = np.stack(per_patient_mean).mean(axis=0)
    second = np.stack(per_patient_second).mean(axis=0)
    covariance = second - np.einsum("ig,jg->gij", bias, bias)
    floors, query_shapes = _query_shapes_from_regional(second)
    return ShapeFit(fold.roles.fold, arm, "raw", gene_ids, patients, bias, second,
                    covariance, floors, query_shapes, complete, incomplete)


def bias_only_shape_fit(base: ShapeFit) -> ShapeFit:
    """Fixed training-residual bias correction, with centered residual shapes."""
    if base.variant != "raw" or base.arm.endswith("_smoothed"):
        raise ValueError("bias-only sensitivity requires an unsmoothed raw fit")
    centered = (base.regional_covariance + np.swapaxes(base.regional_covariance, 1, 2)) / 2.0
    floors, query_shapes = _query_shapes_from_regional(centered)
    return ShapeFit(base.fold, base.arm, "bias_only", base.gene_ids,
                    base.residual_patient_ids, base.bias, centered, centered,
                    floors, query_shapes, base.complete_sections_per_gene_patient,
                    base.incomplete_sections_per_gene_patient)


def minimum_attack_energy(covariance: np.ndarray, margins: Sequence[float]) -> float:
    """Solve min x'K^-1 x, x>=margin, for one or two attack rows.

    Enumerate feasible primal candidates: both binding, and each singleton
    binding if it satisfies the other constraint. All candidate energies are
    calculated in the original covariance metric. This numerical small-case
    solver makes no exact-arithmetic certificate claim.
    """
    k = np.asarray(covariance, dtype=np.float64)
    m = np.asarray(margins, dtype=np.float64)
    if m.ndim != 1 or len(m) not in (1, 2) or k.shape != (len(m), len(m)):
        raise ValueError("attack solver supports one or two claims")
    if not np.isfinite(m).all() or np.any(m <= 0) or not np.isfinite(k).all():
        raise ValueError("attack margins and covariance must be finite, margins positive")
    if not np.allclose(k, k.T, rtol=0, atol=1e-12 * max(1.0, np.max(np.abs(k)))):
        raise ValueError("attack covariance is not symmetric")
    k = (k + k.T) / 2.0
    try:
        np.linalg.cholesky(k)
    except np.linalg.LinAlgError as exc:
        raise ValueError("attack covariance must be positive definite") from exc
    condition = float(np.linalg.cond(k))
    if not isfinite(condition) or condition > 1e14:
        raise ValueError("attack covariance is too ill-conditioned for descriptive numerical scoring")
    binding_solution = np.linalg.solve(k, m)
    candidates = [float(m @ binding_solution)]  # x=m is always primal-feasible.
    if len(m) == 2:
        for active in range(2):
            other = 1 - active
            induced_other = k[other, active] * m[active] / k[active, active]
            if induced_other >= m[other]:  # No covariance-scaled feasibility tolerance.
                candidates.append(float(m[active] ** 2 / k[active, active]))
    if any(not isfinite(energy) or energy <= 0 for energy in candidates):
        raise ArithmeticError("nonpositive or nonfinite attack energy")
    return min(candidates)


def report_score(query_shape: np.ndarray, targets: Sequence[int],
                 directions: Sequence[int], margins: Sequence[float]) -> float:
    """Direct J: minimum attack energy over subsets exceeding n/3 claims."""
    targets = tuple(targets)
    directions = tuple(directions)
    margins = tuple(margins)
    k = np.asarray(query_shape, dtype=np.float64)
    if k.shape != (3, 3) or not 1 <= len(targets) <= 3:
        raise ValueError("query shape must be 3x3 and report must have 1-3 claims")
    if (len(set(targets)) != len(targets) or tuple(sorted(targets)) != targets or
            any(target not in (1, 2, 3) for target in targets) or
            len(directions) != len(targets) or len(margins) != len(targets) or
            any(direction not in (-1, 1) for direction in directions)):
        raise ValueError("invalid report targets, directions or margins")
    if not np.isfinite(margins).all() or any(m <= 0 for m in margins):
        raise ValueError("report margins must be finite and positive")
    attack_count = floor(len(targets) * ETA) + 1
    energies = []
    for attacked in combinations(range(len(targets)), attack_count):
        indices = [targets[position] - 1 for position in attacked]
        signs = np.asarray([-directions[position] for position in attacked], dtype=np.float64)
        signed_covariance = k[np.ix_(indices, indices)] * np.outer(signs, signs)
        energies.append(minimum_attack_energy(signed_covariance,
                                              [margins[position] for position in attacked]))
    return min(energies)


def enumerate_reports(output: SectionOutput, shape: ShapeFit, shape_name: str,
                      *, bias_corrected: bool = False) -> tuple[Report, ...]:
    """Build every nonempty within-gene subset using predictions only."""
    if shape_name not in SHAPE_NAMES:
        raise ValueError("unknown error shape")
    if output.fold != shape.fold or output.arm != shape.arm or tuple(output.gene_ids) != shape.gene_ids:
        raise ValueError("output fold, arm or gene order differs from residual shape fit")
    predicted = np.asarray(output.predicted_contrast, dtype=np.float64)
    observed = np.asarray(output.observed_contrast, dtype=np.float64)
    if predicted.shape != (3, len(shape.gene_ids)) or observed.shape != predicted.shape:
        raise ValueError("output contrasts must be 3 x selected genes")
    if not np.isfinite(predicted).all() or np.isinf(observed).any():
        raise ValueError("predicted contrasts must be finite; observed may only be finite or NaN")
    if bias_corrected != (shape.variant == "bias_only"):
        raise ValueError("bias correction flag and shape variant disagree")
    if bias_corrected:
        predicted = predicted + A @ shape.bias
    reports = []
    for gene_index, gene_id in enumerate(shape.gene_ids):
        eligible = tuple(region for region in (1, 2, 3)
                         if abs(predicted[region - 1, gene_index]) > TAU)
        for count in range(1, len(eligible) + 1):
            for targets in combinations(eligible, count):
                directions = tuple(1 if predicted[t - 1, gene_index] > 0 else -1 for t in targets)
                margins = tuple(float(abs(predicted[t - 1, gene_index]) - TAU) for t in targets)
                outcomes = []
                for target, direction in zip(targets, directions):
                    truth = observed[target - 1, gene_index]
                    outcomes.append("unknown" if np.isnan(truth) else
                                    ("wrong" if direction * truth <= TAU else "correct"))
                wrong = outcomes.count("wrong")
                unknown = outcomes.count("unknown")
                # Primary report correctness requires every claim's truth.
                # Partial-failure bounds, if reported, must remain auxiliary.
                status = ("unknown" if unknown else "bad" if 3 * wrong > count else "good")
                reports.append(Report(
                    output.patient_id, output.section_id, gene_id, gene_index,
                    targets, directions, margins,
                    1 | sum(1 << target for target in targets),
                    report_score(shape.query_shapes[shape_name][gene_index], targets,
                                 directions, margins), status, tuple(outcomes),
                ))
    return tuple(reports)


def patient_t(patient_id: str, reports: Sequence[Report]) -> PatientT:
    """Return an exact T only when unknown truth cannot change the max."""
    if any(report.patient_id != patient_id for report in reports):
        raise ValueError("patient T may not pool sections from different patients")
    bad = [report.score_j for report in reports if report.truth_status == "bad"]
    unknown = [report.score_j for report in reports if report.truth_status == "unknown"]
    if any(report.truth_status not in ("good", "bad", "unknown") for report in reports):
        raise ValueError("invalid report truth status")
    lower = max(bad, default=0.0)
    upper = max([lower, *unknown])
    exact = lower if not unknown else None
    return PatientT(patient_id, "exact" if exact is not None else "unknown",
                    exact, lower, upper, len(bad), len(unknown))


def _validate_cost_table(cost_by_mask: Mapping[int, SupportCost]) -> dict[int, SupportCost]:
    if set(cost_by_mask) != set(range(16)):
        raise ValueError("cost table must contain every four-region support mask 0..15")
    table = dict(cost_by_mask)
    for mask, cost in table.items():
        if (not isinstance(cost, SupportCost) or type(cost.unique_spot_count) is not int or
                cost.unique_spot_count < 0 or not isfinite(cost.pixel_area) or
                cost.pixel_area < 0 or (cost.nominal_area_um2 is not None and
                (not isfinite(cost.nominal_area_um2) or cost.nominal_area_um2 < 0))):
            raise ValueError(f"invalid support cost for mask {mask}")
    if table[0].unique_spot_count != 0 or table[0].pixel_area != 0:
        raise ValueError("empty support mask must have zero cost")
    if table[15].pixel_area <= 0:
        raise ValueError("full retained capture support must have positive pixel area")
    for small in range(16):
        for large in range(16):
            if small & large == small:
                if (table[small].unique_spot_count > table[large].unique_spot_count or
                        table[small].pixel_area > table[large].pixel_area + 1e-8):
                    raise ValueError("union capture costs must be monotone in the support mask")
    return table


def _validate_report_family(reports: Sequence[Report], section_id: str, patient_id: str) -> None:
    for report in reports:
        if report.section_id != section_id or report.patient_id != patient_id:
            raise ValueError("report family cannot mix sections or patients")
        if (not isfinite(report.score_j) or report.score_j < 0 or
                not report.gene_id or not 1 <= report.claim_count <= 3 or
                tuple(sorted(set(report.targets))) != report.targets or
                any(target not in (1, 2, 3) for target in report.targets) or
                report.support_mask != 1 | sum(1 << target for target in report.targets) or
                len(report.claim_outcomes) != report.claim_count or
                report.truth_status not in ("good", "bad", "unknown") or
                any(outcome not in ("correct", "wrong", "unknown")
                    for outcome in report.claim_outcomes)):
            raise ValueError("malformed report in family")


def select_reports(reports: Sequence[Report], cost_by_mask: Mapping[int, SupportCost],
                   *, section_id: str, patient_id: str, shape_name: str,
                   q: float, cost_fraction: float) -> Selection:
    """Jointly select at most one passing report per gene under union area cost."""
    if shape_name not in SHAPE_NAMES or q not in FIXED_Q or cost_fraction not in COST_FRACTIONS:
        raise ValueError("unregistered shape, q or cost fraction")
    _validate_report_family(reports, section_id, patient_id)
    table = _validate_cost_table(cost_by_mask)
    cap = cost_fraction * table[15].pixel_area
    by_gene: dict[str, list[Report]] = {}
    for report in reports:
        if report.score_j > q:  # threshold ties abstain
            by_gene.setdefault(report.gene_id, []).append(report)
    best_key: tuple | None = None
    best_reports: tuple[Report, ...] = ()
    best_union = 0
    for enclosing_mask in range(16):
        if table[enclosing_mask].pixel_area > cap + 1e-10:
            continue
        chosen = []
        for gene_id in sorted(by_gene):
            choices = [report for report in by_gene[gene_id]
                       if report.support_mask & enclosing_mask == report.support_mask]
            if choices:
                chosen.append(min(choices, key=lambda report: (-report.claim_count, report.targets)))
        actual_mask = 0
        for report in chosen:
            actual_mask |= report.support_mask
        selected = tuple(chosen)
        claim_count = sum(report.claim_count for report in selected)
        lexical = tuple((report.gene_id, report.targets) for report in selected)
        key = (-claim_count, lexical)
        if best_key is None or key < best_key:
            best_key, best_reports, best_union = key, selected, actual_mask
    if best_key is None:
        raise ValueError("even empty mask exceeds capture budget")
    if table[best_union].pixel_area > cap + 1e-10:
        raise ArithmeticError("selected report union exceeds shared capture budget")
    all_outcomes = tuple(outcome for report in best_reports for outcome in report.claim_outcomes)
    proportions = []
    for report in best_reports:
        proportions.append(None if "unknown" in report.claim_outcomes else
                           report.claim_outcomes.count("wrong") / report.claim_count)
    return Selection(section_id, patient_id, shape_name, q, cost_fraction,
                     best_reports, -best_key[0], all_outcomes.count("correct"),
                     all_outcomes.count("wrong"), all_outcomes.count("unknown"),
                     best_union, table[best_union], cap, tuple(proportions))


def audit_inversions(reports: Sequence[Report], cost_by_mask: Mapping[int, SupportCost],
                     *, section_id: str, patient_id: str, shape_name: str,
                     cost_fraction: float) -> InversionAudit:
    """Match eta-bad and all-correct reports under the SAME common support."""
    if shape_name not in SHAPE_NAMES or cost_fraction not in COST_FRACTIONS:
        raise ValueError("unregistered inversion shape or cap")
    _validate_report_family(reports, section_id, patient_id)
    table = _validate_cost_table(cost_by_mask)
    cap = cost_fraction * table[15].pixel_area
    bad = [r for r in reports if r.truth_status == "bad"]
    correct = [r for r in reports if r.claim_outcomes and all(x == "correct" for x in r.claim_outcomes)]
    feasible_count = 0
    inversions = []
    for bad_report in bad:
        for correct_report in correct:
            if (bad_report.gene_id != correct_report.gene_id or
                    bad_report.claim_count != correct_report.claim_count):
                continue
            common_mask = bad_report.support_mask | correct_report.support_mask
            if table[common_mask].pixel_area > cap + 1e-10:
                continue
            feasible_count += 1
            if bad_report.score_j > correct_report.score_j:
                inversions.append(Inversion(
                    section_id, patient_id, bad_report.gene_id,
                    bad_report.targets, correct_report.targets,
                    bad_report.score_j, correct_report.score_j,
                    common_mask, table[common_mask],
                ))
    fraction = None if feasible_count == 0 else len(inversions) / feasible_count
    return InversionAudit(section_id, patient_id, shape_name, cost_fraction,
                          feasible_count, len(inversions), fraction, tuple(inversions))


def evaluate_fold(fold: FoldResult, costs_by_section: Mapping[str, Mapping[int, SupportCost]],
                  *, arm: str = "local_plus_section_mean", variant: str = "raw") -> FoldGeometryResult:
    """Fit residual-role shapes, then score evaluation sections at fixed q/caps."""
    fit = fit_error_shapes(fold, arm=arm)
    if variant == "bias_only":
        fit = bias_only_shape_fit(fit)
    elif variant != "raw":
        raise ValueError("variant must be raw or bias_only")
    outputs = [o for o in fold.outputs if o.role == "evaluation" and o.arm == arm]
    if not outputs or set(o.patient_id for o in outputs) != set(fold.roles.evaluation):
        raise ValueError("evaluation outputs do not cover the evaluation-role patients")
    if len({o.section_id for o in outputs}) != len(outputs):
        raise ValueError("duplicate evaluation section output")
    if set(costs_by_section) != {o.section_id for o in outputs}:
        raise ValueError("explicit capture-cost tables must match evaluation sections exactly")
    families: dict[str, dict[str, tuple[Report, ...]]] = {name: {} for name in SHAPE_NAMES}
    patient_scores: dict[str, dict[str, PatientT]] = {name: {} for name in SHAPE_NAMES}
    selections: list[Selection] = []
    inversions: list[InversionAudit] = []
    for name in SHAPE_NAMES:
        for output in outputs:
            family = enumerate_reports(output, fit, name, bias_corrected=(variant == "bias_only"))
            families[name][output.section_id] = family
            for q in FIXED_Q:
                for fraction in COST_FRACTIONS:
                    selections.append(select_reports(
                        family, costs_by_section[output.section_id],
                        section_id=output.section_id, patient_id=output.patient_id,
                        shape_name=name, q=q, cost_fraction=fraction,
                    ))
            for fraction in COST_FRACTIONS:
                inversions.append(audit_inversions(
                    family, costs_by_section[output.section_id],
                    section_id=output.section_id, patient_id=output.patient_id,
                    shape_name=name, cost_fraction=fraction,
                ))
        for patient_id in fold.roles.evaluation:
            reports = [report for output in outputs if output.patient_id == patient_id
                       for report in families[name][output.section_id]]
            patient_scores[name][patient_id] = patient_t(patient_id, reports)
    return FoldGeometryResult(fold.roles.fold, arm, variant, fit, families,
                              patient_scores, tuple(selections), tuple(inversions))
