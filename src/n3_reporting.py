"""Transparent N3 reporting and a conservative direct LTT baseline.

This module validates finite computation, not ST accuracy or novel methodology.
Inputs describe one fixed expression/program estimand on already audited,
mutually disjoint atomic measurement supports. Areas are caller-provided physical
areas, not evidence of correct registration; no diameter is inferred from area.
Prediction, regional hierarchy and policy must be constructed without target RNA.

The LTT reduction follows https://arxiv.org/html/2110.01052v5 (Theorem 1), using
plain Hoeffding p-values, not the paper's sharper HB implementation/results.
No external source code was copied. HCP/SCIP are not implemented here.
"""
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


def _id(value, name):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or value.lower() in {"na", "n/a", "none", "null", "nan", "?"}
            or value.lower().startswith("unknown")):
        raise ValueError(f"{name} must be a known, nonblank string ID")
    return value


def _ids(values, name):
    result = tuple(_id(v, name) for v in values)
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate {name}")
    return result


def _finite(value, name, nonnegative=False):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"{name} must be finite and in the required range")
    return number


@dataclass(frozen=True)
class Region:
    region_id: str
    atom_ids: tuple[str, ...]
    parent_id: str | None = None


@dataclass(frozen=True)
class Comparison:
    comparison_id: str
    target_id: str
    reference_id: str


@dataclass(frozen=True)
class ReportPolicy:
    policy_id: str
    ordered_comparison_ids: tuple[str, ...]
    min_abs_predicted_effect: float = 0.
    reject_all: bool = False
    max_region_area: float | None = None


@dataclass(frozen=True)
class Claim:
    comparison_id: str
    target_id: str
    reference_id: str
    direction: int
    predicted_delta: float
    tau: float


@dataclass(frozen=True)
class SpatialReport:
    policy_id: str
    claims: tuple[Claim, ...]
    regions: tuple[Region, ...]
    atom_areas: tuple[tuple[str, float], ...]
    area_unit: str
    rejections: dict[str, str]


def _geometry(atom_areas, regions):
    if not isinstance(atom_areas, Mapping) or not atom_areas:
        raise ValueError("atom_areas must contain audited disjoint supports")
    _ids(atom_areas, "atom ID")
    areas = {k: _finite(v, "atom area", True) for k, v in atom_areas.items()}
    if any(v <= 0 for v in areas.values()):
        raise ValueError("Atom areas must be positive")
    try:
        _finite(math.fsum(areas.values()), "total atomic area")
    except OverflowError as exc:
        raise ValueError("Total atomic area overflows finite arithmetic") from exc
    ids = _ids([r.region_id for r in regions], "region ID")
    if not ids:
        raise ValueError("At least one region is required")
    by_id = dict(zip(ids, regions))
    supports = {}
    for r in regions:
        atoms = _ids(r.atom_ids, "region atom ID")
        if not atoms or not set(atoms) <= areas.keys():
            raise ValueError("Every region requires known nonempty atomic support")
        supports[r.region_id] = frozenset(atoms)
        if r.parent_id is not None and r.parent_id not in by_id:
            raise ValueError("Unknown parent region")
    ancestors = {}
    for rid in ids:
        path = set()
        current = rid
        while by_id[current].parent_id is not None:
            parent = by_id[current].parent_id
            if parent in path or parent == rid:
                raise ValueError("Region hierarchy has a cycle")
            if not supports[current] < supports[parent]:
                raise ValueError("Child support must be a strict subset of its parent")
            path.add(parent)
            current = parent
        ancestors[rid] = path
    for i, rid in enumerate(ids):
        for other in ids[i + 1:]:
            if supports[rid] & supports[other]:
                if rid not in ancestors[other] and other not in ancestors[rid]:
                    raise ValueError("Overlapping regions require an explicit nested hierarchy")
    return areas, by_id, supports


def _values(values, areas, name):
    if not isinstance(values, Mapping) or set(values) != set(areas):
        raise ValueError(f"{name} must match the complete atomic support exactly")
    return {k: _finite(v, name) for k, v in values.items()}


def _mean(values, atoms, areas):
    denominator = math.fsum(areas[a] for a in atoms)
    try:
        mean = math.fsum(values[a] * (areas[a] / denominator) for a in atoms)
    except OverflowError as exc:
        raise ValueError("Regional mean overflows finite arithmetic") from exc
    return _finite(mean, "regional mean")


def generate_report(predicted_values: Mapping[str, float], atom_areas: Mapping[str, float],
                    regions: Sequence[Region], comparisons: Sequence[Comparison],
                    policy: ReportPolicy, *, tau: float, area_unit: str) -> SpatialReport:
    """Generate claims without truth: + means Delta > tau; - means Delta < -tau.

    Candidates are visited in the policy's predeclared order. A candidate needs
    abs(predicted Delta) > max(tau, policy threshold); ties abstain. Distinct
    retained region nodes must have disjoint support, so parents and children
    cannot coexist. Exactly shared region nodes (including references) are
    allowed. This fixed greedy rule is a baseline, not optimal spatial merging.
    Area limits apply to both target and reference; no diameter limit is implied.
    """
    tau = _finite(tau, "tau", True)
    threshold = _finite(policy.min_abs_predicted_effect, "prediction threshold", True)
    _id(policy.policy_id, "policy ID")
    _id(area_unit, "area unit")
    if type(policy.reject_all) is not bool:
        raise ValueError("reject_all must be Boolean")
    max_area = policy.max_region_area
    if max_area is not None:
        max_area = _finite(max_area, "maximum region area", True)
        if max_area == 0:
            raise ValueError("maximum region area must be positive")
    areas, by_id, supports = _geometry(atom_areas, regions)
    predictions = _values(predicted_values, areas, "predicted values")
    cids = _ids([c.comparison_id for c in comparisons], "comparison ID")
    c_by_id = dict(zip(cids, comparisons))
    seen_pairs = set()
    for c in comparisons:
        if c.target_id not in by_id or c.reference_id not in by_id:
            raise ValueError("Comparison refers to an unknown region")
        if supports[c.target_id] & supports[c.reference_id]:
            raise ValueError("A comparison's target and reference must be disjoint")
        pair = frozenset((c.target_id, c.reference_id))
        if pair in seen_pairs:
            raise ValueError("Duplicate comparison object, including reversed or renamed pairs")
        seen_pairs.add(pair)
    order = _ids(policy.ordered_comparison_ids, "policy comparison ID")
    if not set(order) <= c_by_id.keys():
        raise ValueError("Policy contains an unknown comparison")
    claims, rejections, used_nodes = [], {}, set()
    for cid in order:
        c = c_by_id[cid]
        if policy.reject_all:
            rejections[cid] = "analytic_reject_all"
            continue
        nodes = (c.target_id, c.reference_id)
        if max_area is not None and any(math.fsum(areas[a] for a in supports[r]) > max_area for r in nodes):
            rejections[cid] = "region_area_exceeds_limit"
            continue
        delta = _finite(_mean(predictions, supports[c.target_id], areas)
                        - _mean(predictions, supports[c.reference_id], areas), "predicted contrast")
        if abs(delta) <= max(tau, threshold):
            rejections[cid] = "predicted_effect_not_strictly_above_threshold"
            continue
        if any(node != old and supports[node] & supports[old] for node in nodes for old in used_nodes):
            rejections[cid] = "overlapping_report_support"
            continue
        claims.append(Claim(cid, c.target_id, c.reference_id, 1 if delta > 0 else -1, delta, tau))
        used_nodes.update(nodes)
    copied_regions = tuple(Region(r.region_id, tuple(r.atom_ids), r.parent_id) for r in regions)
    return SpatialReport(policy.policy_id, tuple(claims), copied_regions, tuple(areas.items()),
                         area_unit, rejections)


def evaluate_report(report: SpatialReport, true_values: Mapping[str, float]) -> dict:
    """Evaluate only against matched measured values; this is not biological truth.

    A positive claim with true Delta <= tau, or negative claim with true Delta
    >= -tau, is false. FDP is false claims / all claims and is zero if empty.
    Area/scale utility uses unique support unions, never summed pair areas.
    """
    _id(report.policy_id, "report policy ID")
    _id(report.area_unit, "report area unit")
    _ids([atom for atom, _ in report.atom_areas], "report atom ID")
    _ids([claim.comparison_id for claim in report.claims], "reported comparison ID")
    areas, _, supports = _geometry(dict(report.atom_areas), report.regions)
    truth = _values(true_values, areas, "true values")
    false_ids, deltas, targets, nodes = [], {}, set(), set()
    seen_pairs = set()
    for c in report.claims:
        if type(c.direction) is not int or c.direction not in {-1, 1}:
            raise ValueError("Report direction must be +1 or -1")
        tau = _finite(c.tau, "reported tau", True)
        prediction = _finite(c.predicted_delta, "reported predicted contrast")
        if c.direction * prediction <= tau:
            raise ValueError("Report direction/effect is inconsistent with the predicted contrast")
        if c.target_id not in supports or c.reference_id not in supports:
            raise ValueError("Reported comparison refers to an unknown region")
        if supports[c.target_id] & supports[c.reference_id]:
            raise ValueError("Reported target and reference must be disjoint")
        pair = frozenset((c.target_id, c.reference_id))
        if pair in seen_pairs:
            raise ValueError("Duplicate reported comparison object")
        seen_pairs.add(pair)
        if any(node != old and supports[node] & supports[old]
               for node in (c.target_id, c.reference_id) for old in nodes):
            raise ValueError("Reported distinct nodes must have disjoint support")
        delta = _finite(_mean(truth, supports[c.target_id], areas)
                        - _mean(truth, supports[c.reference_id], areas), "measured contrast")
        deltas[c.comparison_id] = delta
        if c.direction * delta <= tau:
            false_ids.append(c.comparison_id)
        targets.add(c.target_id)
        nodes.update((c.target_id, c.reference_id))
    target_atoms = set().union(*(supports[r] for r in targets)) if targets else set()
    all_atoms = set().union(*(supports[r] for r in nodes)) if nodes else set()
    target_area = math.fsum(areas[a] for a in target_atoms)
    regional_areas = [math.fsum(areas[a] for a in supports[r]) for r in targets]
    return {"n_claims": len(report.claims), "n_false_claims": len(false_ids),
            "fdp": len(false_ids) / len(report.claims) if report.claims else 0.,
            "false_claim_ids": false_ids, "measured_deltas": deltas,
            "target_union_area": target_area,
            "reported_support_area": math.fsum(areas[a] for a in all_atoms),
            "target_area_fraction": target_area / math.fsum(areas.values()),
            "target_area_weighted_mean_region_area":
                math.fsum(a * (a / target_area) for a in regional_areas) if target_area else 0.,
            "maximum_target_region_area": max(regional_areas, default=0.),
            "area_unit": report.area_unit}


@dataclass(frozen=True)
class LTTResult:
    n_patients: int
    n_strategies: int
    empirical_risks: tuple[float, ...]
    p_values: tuple[float, ...]
    passing_strategy_ids: tuple[str, ...]
    selected_strategy_id: str | None
    alpha: float
    delta: float
    assumptions: tuple[str, ...]
    fallback: str = "analytic_reject_all_when_no_strategy_passes"


def calibrate_ltt(losses, *, patient_ids: Sequence[str], strategy_ids: Sequence[str],
                  preregistered_strategy_ids: Sequence[str], strategy_rank: Sequence[str],
                  alpha: float, delta: float, patients_iid: bool,
                  policies_fixed_before_calibration: bool,
                  calibration_disjoint_from_training: bool) -> LTTResult:
    """Conservative finite-policy LTT with one loss per independent patient.

    For H_j: R_j > alpha and K iid bounded patient losses, use valid
    p_j=exp[-2 K max(alpha-mean(loss_j), 0)^2]. Bonferroni tests all M fixed
    policies, including unsuccessful ones, at delta/M. Pick the first passing
    policy in the predeclared ranking; return None if none passes. A caller may
    then report nothing (analytically zero FDP/utility), without calling that
    fallback a calibration discovery. A fixed all-reject policy may also be an
    ordinary column; empirical zeros alone do not exempt it from testing.

    Conditional on independent training/fixed policies, the simultaneous event
    that every returned passing policy has NEW IID PATIENT EXPECTED loss <=
    alpha has calibration probability >=1-delta. This is neither a per-patient
    FDP bound nor arbitrary distribution-shift validity. Boolean declarations
    are required assumptions, not checks that their scientific truth is proven.
    """
    alpha, delta = _finite(alpha, "alpha"), _finite(delta, "delta")
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("alpha and delta must lie strictly between zero and one")
    declarations = (patients_iid, policies_fixed_before_calibration, calibration_disjoint_from_training)
    if any(v is not True for v in declarations):
        raise ValueError("iid patients, fixed policies and disjoint training must be explicitly declared")
    patients = _ids(patient_ids, "patient ID")
    strategies = _ids(strategy_ids, "strategy ID")
    predefined = _ids(preregistered_strategy_ids, "preregistered strategy ID")
    ranking = _ids(strategy_rank, "ranked strategy ID")
    if not patients or not strategies:
        raise ValueError("At least one complete patient and strategy are required")
    if set(strategies) != set(predefined) or set(ranking) != set(strategies):
        raise ValueError("All predeclared strategies and a complete fixed ranking must be supplied")
    values = np.asarray(losses, dtype=float)
    if values.shape != (len(patients), len(strategies)):
        raise ValueError("Losses must have one complete row per patient and one column per policy")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Every patient loss must be finite in [0,1]")
    risks = values.mean(axis=0)
    log_p = -2. * len(patients) * np.maximum(alpha - risks, 0.) ** 2
    cutoff = math.log(delta) - math.log(len(strategies))
    passing = tuple(s for s, p in zip(strategies, log_p) if p <= cutoff)
    selected = next((s for s in ranking if s in passing), None)
    return LTTResult(len(patients), len(strategies), tuple(float(v) for v in risks),
                     tuple(float(v) for v in np.exp(log_p)), passing, selected, alpha, delta,
                     ("iid complete source patients from the deployment distribution",
                      "policies and ranking fixed before calibration labels",
                      "calibration patients disjoint from all fitting and policy construction",
                      "bounded loss fixed before calibration; finite complete strategy family"))
