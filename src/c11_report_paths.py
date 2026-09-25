"""C11A native report paths and common first-failure policy interface.

All regions use indices into one patient's declared measured support grid. An
equal index in a different patient implies no anatomical alignment. This
module constructs no regions, features, native-field laws, or scientific roles.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
ROUTING_GRID = (0.80, 0.90, 0.95, 0.975, 0.99)
ROLE_NAMES = (
    "fitting", "tuning_inner_calibration", "tuning_evaluation",
    "final_calibration", "evaluation",
)


def _finite_array(value: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {ndim}-D array")
    return array


@dataclass(frozen=True)
class NativeField:
    """A measured or independently predicted field on a declared assay scale."""

    patient_id: str
    support_ids: tuple[str, ...]
    areas: object
    expression: object
    programs: Mapping[str, object]

    def __post_init__(self) -> None:
        ids = tuple(self.support_ids)
        areas = _finite_array(self.areas, "areas", 1).copy()
        y = _finite_array(self.expression, "expression", 2).copy()
        if not self.patient_id or not ids or len(set(ids)) != len(ids):
            raise ValueError("patient and unique local support IDs are required")
        if len(ids) != len(areas) or y.shape[0] != len(ids) or y.shape[1] == 0:
            raise ValueError("field/support dimensions disagree")
        if np.any(areas <= 0):
            raise ValueError("physical support areas must be positive")
        programs: dict[str, np.ndarray] = {}
        for name, weights in self.programs.items():
            vector = _finite_array(weights, f"program {name}", 1).copy()
            if not name or vector.shape != (y.shape[1],) or not np.any(vector):
                raise ValueError("program weights must match genes and be nonzero")
            for prior in programs.values():
                pivot = int(np.flatnonzero(prior)[0])
                ratio = vector[pivot] / prior[pivot]
                if np.isfinite(ratio) and np.array_equal(vector, ratio * prior):
                    raise ValueError("proportional program weights need one canonical name")
            vector.setflags(write=False)
            programs[name] = vector
        if not programs:
            raise ValueError("at least one explicit program is required")
        areas.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "support_ids", ids)
        object.__setattr__(self, "areas", areas)
        object.__setattr__(self, "expression", y)
        object.__setattr__(self, "programs", MappingProxyType(programs))

    @property
    def signature(self) -> tuple:
        return (
            self.patient_id, self.support_ids, tuple(self.areas),
            tuple(sorted((name, tuple(weights)) for name, weights in self.programs.items())),
        )

    def program_values(self, name: str) -> np.ndarray:
        if name not in self.programs:
            raise ValueError(f"undeclared program: {name}")
        return self.expression @ self.programs[name]


@dataclass(frozen=True)
class Question:
    """Supported canonical atom: directional contrast, interval, or variance."""

    question_id: str
    claim_id: str
    kind: str
    program: str
    region: tuple[int, ...]
    other_region: tuple[int, ...] = ()
    direction: int = 1
    margin: float | None = None
    lower: float | None = None
    upper: float | None = None
    references: tuple[int, ...] = ()

    def validate(self, field: NativeField) -> None:
        if not self.question_id or not self.claim_id or self.program not in field.programs:
            raise ValueError("canonical IDs and a declared program are required")
        if self.kind not in {"contrast", "interval", "variance"}:
            raise ValueError("unsupported predicate kind")
        for label, region in (("region", self.region), ("other", self.other_region),
                              ("references", self.references)):
            if len(set(region)) != len(region) or any(
                not isinstance(i, int) or i < 0 or i >= len(field.support_ids)
                for i in region
            ):
                raise ValueError(f"invalid {label} supports")
        if not self.region:
            raise ValueError("region cannot be empty")
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        if self.kind == "contrast":
            if not self.other_region or set(self.region) == set(self.other_region):
                raise ValueError("contrast requires distinct nonempty regions")
            if self.margin is None or not math.isfinite(self.margin) or self.margin <= 0:
                raise ValueError("directional margin must be positive and nonzero")
            if self.lower is not None or self.upper is not None:
                raise ValueError("contrast cannot have interval endpoints")
        elif self.kind == "interval":
            if self.margin is not None or (not self.other_region and self.direction != 1):
                raise ValueError("interval mean/contrast operator is invalid")
            if self.other_region and set(self.region) == set(self.other_region):
                raise ValueError("interval contrast needs distinct regions")
            if self.lower is None or self.upper is None or not (
                math.isfinite(self.lower) and math.isfinite(self.upper)
                and self.lower < self.upper
            ):
                raise ValueError("interval requires finite lower < upper")
        else:
            if len(self.region) < 2 or self.other_region or self.direction != 1:
                raise ValueError("variance needs at least two supports and no direction")
            if self.margin is None or not math.isfinite(self.margin) or self.margin <= 0:
                raise ValueError("variance threshold must be positive")
            if self.lower is not None or self.upper is not None:
                raise ValueError("variance cannot have interval endpoints")

    @property
    def semantic_key(self) -> tuple:
        region = tuple(sorted(self.region))
        if self.kind == "contrast" or (self.kind == "interval" and self.other_region):
            other = tuple(sorted(self.other_region))
            # Reversing both region order and direction is the same question.
            forward = (region, other, self.direction)
            reverse = (other, region, -self.direction)
            return (self.kind, self.program, min(forward, reverse))
        return (self.kind, self.program, region)

    @property
    def claim_key(self) -> tuple:
        value = (self.lower, self.upper) if self.kind == "interval" else self.margin
        return (self.semantic_key, value, tuple(sorted(self.references)))

    @property
    def support_indices(self) -> frozenset[int]:
        return frozenset(self.region + self.other_region + self.references)

    def statistic(self, field: NativeField) -> float:
        self.validate(field)
        values = field.program_values(self.program)

        def average(region: tuple[int, ...]) -> float:
            idx = np.asarray(region, dtype=np.intp)
            return float(np.dot(field.areas[idx], values[idx]) / field.areas[idx].sum())

        if self.kind == "contrast" or (self.kind == "interval" and self.other_region):
            return self.direction * (average(self.region) - average(self.other_region))
        if self.kind == "interval":
            return average(self.region)
        idx = np.asarray(self.region, dtype=np.intp)
        center = average(self.region)
        return float(np.dot(field.areas[idx], (values[idx] - center) ** 2)
                     / field.areas[idx].sum())

    def true_on(self, field: NativeField) -> bool:
        z = self.statistic(field)
        if self.kind == "interval":
            return bool(self.lower < z <= self.upper)
        return bool(z > self.margin)


@dataclass(frozen=True)
class Claim:
    question: Question
    value: float


@dataclass(frozen=True)
class Increment:
    operation: str  # add or refine
    claim: Claim


@dataclass(frozen=True)
class PathSpec:
    path_id: str
    increments: tuple[Increment, ...]


@dataclass(frozen=True)
class ReportState:
    claims: tuple[Claim, ...]
    question_ids: tuple[str, ...]
    claim_ids: tuple[str, ...]
    value: float
    support_mask: tuple[bool, ...]
    cost: float


@dataclass(frozen=True)
class CompiledPath:
    path_id: str
    field_signature: tuple
    states: tuple[ReportState, ...]

    @property
    def length(self) -> int:
        return len(self.states)


def _register_question(
    question: Question, question_keys: dict, semantic_ids: dict,
    claim_keys: dict, claim_ids: dict, claim_values: dict, value: float,
) -> None:
    semantic, claim = question.semantic_key, question.claim_key
    if question.question_id in question_keys and question_keys[question.question_id] != semantic:
        raise ValueError("question ID reused for a different operator")
    if semantic in semantic_ids and semantic_ids[semantic] != question.question_id:
        raise ValueError("operator alias uses a different question ID")
    if question.claim_id in claim_keys and claim_keys[question.claim_id] != claim:
        raise ValueError("claim ID reused for a different predicate")
    if claim in claim_ids and claim_ids[claim] != question.claim_id:
        raise ValueError("predicate alias uses a different claim ID")
    if question.claim_id in claim_values and claim_values[question.claim_id] != value:
        raise ValueError("canonical claim has inconsistent value across paths")
    question_keys[question.question_id] = semantic
    semantic_ids[semantic] = question.question_id
    claim_keys[question.claim_id] = claim
    claim_ids[claim] = question.claim_id
    claim_values[question.claim_id] = value


def _contrast_edge(question: Question) -> tuple[tuple, tuple, float] | None:
    if question.kind != "contrast":
        return None
    source, destination = tuple(sorted(question.region)), tuple(sorted(question.other_region))
    if question.direction == -1:
        source, destination = destination, source
    return (question.program, source), (question.program, destination), question.margin


def _implied_by_contrast_chain(question: Question, existing: Sequence[Claim]) -> bool:
    """Detect a simple transitive restatement with identical program/regions.

    An edge A -> B of weight m means mean(A)-mean(B)>m. Path weights add.
    This deliberately does not solve general predicate implication.
    """
    target = _contrast_edge(question)
    if target is None:
        return False
    source, destination, required = target
    edges = [edge for claim in existing
             if (edge := _contrast_edge(claim.question)) is not None]
    best = {source: 0.0}
    # Path length is bounded by the number of prior contrasts. Positive cycles
    # mean an inconsistent mean witness and are already blocked by compilation.
    for _ in range(len(edges)):
        changed = False
        for start, end, margin in edges:
            if start in best and best.get(end, -math.inf) < best[start] + margin:
                best[end] = best[start] + margin
                changed = True
        if not changed:
            break
    return best.get(destination, -math.inf) >= required


def _implied_by_contrast_interval(question: Question, existing: Sequence[Claim]) -> bool:
    if question.kind != "contrast":
        return False
    target_operator = question.semantic_key[1:]
    return any(
        prior.question.kind == "interval"
        and bool(prior.question.other_region)
        and prior.question.semantic_key[1:] == target_operator
        and prior.question.lower >= question.margin
        for prior in existing
    )


def compile_family(
    specs: Sequence[PathSpec], mean_field: NativeField, budget: float,
) -> tuple[CompiledPath, ...]:
    """Compile supplied paths; their atoms must all hold on one mean field.

    Supported nesting is conjunction with a new distinct question, or strict
    containment of an interval replacing that question's prior precision.
    Canonical rejection covers identical region/program descriptors, reversed
    directional pairs, interval containment, directly implied contrast claims
    under a matching contrast interval, and additive transitivity of
    identical-program directional contrasts. Algebraically identical weighted
    rows from different overlapping region descriptors, and other symbolic
    implications, are not inferred. The supplied bank must be audited for
    these remaining aliases before a scientific comparison.
    """
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("positive finite physical budget required")
    path_ids: set[str] = set()
    question_keys: dict = {}
    semantic_ids: dict = {}
    claim_keys: dict = {}
    claim_ids: dict = {}
    claim_values: dict = {}
    compiled: list[CompiledPath] = []
    for spec in specs:
        if not spec.path_id or spec.path_id in path_ids or not spec.increments:
            raise ValueError("paths must have unique IDs and nonempty increments")
        path_ids.add(spec.path_id)
        active: dict[str, Claim] = {}
        used_claim_ids: set[str] = set()
        states: list[ReportState] = []
        for increment in spec.increments:
            q = increment.claim.question
            q.validate(mean_field)
            if not math.isfinite(increment.claim.value) or increment.claim.value <= 0:
                raise ValueError("caller-supplied question value must be positive finite")
            _register_question(q, question_keys, semantic_ids, claim_keys,
                               claim_ids, claim_values, increment.claim.value)
            if q.claim_id in used_claim_ids:
                raise ValueError("claim ID repeated within a path")
            used_claim_ids.add(q.claim_id)
            if increment.operation == "add":
                if q.question_id in active:
                    raise ValueError("duplicate question/alias cannot be an addition")
                if (_implied_by_contrast_chain(q, tuple(active.values()))
                        or _implied_by_contrast_interval(q, tuple(active.values()))):
                    raise ValueError("implied contrast restatement cannot count again")
                active[q.question_id] = increment.claim
            elif increment.operation == "refine":
                prior = active.get(q.question_id)
                if prior is None or prior.question.kind != "interval" or q.kind != "interval":
                    raise ValueError("only an existing interval can be refined")
                old = prior.question
                if q.semantic_key != old.semantic_key or q.support_indices != old.support_indices:
                    raise ValueError("refinement changed its operator or support")
                if not (q.lower >= old.lower and q.upper <= old.upper
                        and (q.lower > old.lower or q.upper < old.upper)):
                    raise ValueError("refinement must be strictly nested")
                if increment.claim.value <= prior.value:
                    raise ValueError("refinement precision value must increase")
                active[q.question_id] = increment.claim
            else:
                raise ValueError("increment must add or refine")
            mask = tuple(i in frozenset().union(*(
                c.question.support_indices for c in active.values()
            )) for i in range(len(mean_field.support_ids)))
            cost = math.fsum(float(area) for area, used in zip(mean_field.areas, mask) if used)
            if cost > budget + 1e-12:
                raise ValueError("support union, including references, exceeds budget")
            if not all(c.question.true_on(mean_field) for c in active.values()):
                raise ValueError("no common mean-field consistency witness")
            claims = tuple(active.values())
            states.append(ReportState(
                claims=claims,
                question_ids=tuple(active),
                claim_ids=tuple(c.question.claim_id for c in claims),
                value=math.fsum(c.value for c in claims),
                support_mask=mask,
                cost=cost,
            ))
        compiled.append(CompiledPath(spec.path_id, mean_field.signature, tuple(states)))
    return tuple(compiled)


def truth_states(path: CompiledPath, native_field: NativeField) -> tuple[bool, ...]:
    if path.field_signature != native_field.signature:
        raise ValueError("truth field does not match the compiled patient/grid/programs")
    truth = tuple(all(c.question.true_on(native_field) for c in state.claims)
                  for state in path.states)
    if any(truth[k] and not truth[k - 1] for k in range(1, len(truth))):
        raise AssertionError("compiled path violated nested truth")
    return truth


def first_failure(states: Sequence[bool]) -> int:
    for k, good in enumerate(states, start=1):
        if not good:
            if any(states[k:]):
                raise ValueError("states after first failure must remain false")
            return k
    return len(states) + 1


@dataclass(frozen=True)
class RolePartition:
    ids: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if set(self.ids) != set(ROLE_NAMES):
            raise ValueError("all five independent patient roles are required")
        normalized = {name: tuple(self.ids[name]) for name in ROLE_NAMES}
        seen: set[str] = set()
        for name, ids in normalized.items():
            if not ids or len(set(ids)) != len(ids) or any(not i for i in ids):
                raise ValueError(f"invalid patient IDs in {name}")
            if seen.intersection(ids):
                raise ValueError("patient roles overlap")
            seen.update(ids)
        object.__setattr__(self, "ids", MappingProxyType(normalized))


@dataclass(frozen=True)
class HazardPathSample:
    patient_id: str
    path: CompiledPath
    native_field: NativeField
    features: object  # supplied finite K x d tensor; no serialization is invented here
    path_weight: float


@dataclass(frozen=True)
class HazardRows:
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    patient_ids: tuple[str, ...]


def build_hazard_rows(
    samples: Sequence[HazardPathSample], patient_weights: Mapping[str, float],
) -> HazardRows:
    if not samples:
        raise ValueError("at least one fitted path is required")
    paths: dict[str, set[str]] = {}
    path_sums: dict[str, float] = {}
    x_parts, y_parts, w_parts, patient_rows = [], [], [], []
    dimensions: set[int] = set()
    for sample in samples:
        x = _finite_array(sample.features, "hazard features", 2)
        k, d = x.shape
        if (not sample.patient_id or k == 0 or d == 0 or k != sample.path.length
                or sample.native_field.patient_id != sample.patient_id):
            raise ValueError("each fitted path needs ID and nonempty K x d features")
        failure = first_failure(truth_states(sample.path, sample.native_field))
        if not math.isfinite(sample.path_weight) or sample.path_weight <= 0:
            raise ValueError("positive explicit path weights required")
        paths.setdefault(sample.patient_id, set())
        if sample.path.path_id in paths[sample.patient_id]:
            raise ValueError("duplicate path for one patient")
        paths[sample.patient_id].add(sample.path.path_id)
        path_sums[sample.patient_id] = path_sums.get(sample.patient_id, 0) + sample.path_weight
        dimensions.add(d)
        n_risk = min(failure, k)
        labels = np.zeros(n_risk, dtype=np.float64)
        if failure <= k:
            labels[-1] = 1.0
        x_parts.append(x[:n_risk])
        y_parts.append(labels)
        w_parts.append(np.full(n_risk, sample.path_weight, dtype=np.float64))
        patient_rows.extend([sample.patient_id] * n_risk)
    if len(dimensions) != 1 or set(patient_weights) != set(paths):
        raise ValueError("feature dimensions or explicit patient weights disagree")
    if any(not math.isfinite(w) or w <= 0 for w in patient_weights.values()):
        raise ValueError("positive finite patient weights required")
    if not math.isclose(math.fsum(patient_weights.values()), 1.0, abs_tol=1e-10):
        raise ValueError("patient weights must sum to one")
    if any(not math.isclose(w, 1.0, abs_tol=1e-10) for w in path_sums.values()):
        raise ValueError("path weights must sum to one within each patient")
    patient_count = len(paths)
    if any(not math.isclose(weight, 1 / patient_count, abs_tol=1e-10)
           for weight in patient_weights.values()):
        raise ValueError("C10 requires equal patient balance")
    if any(not math.isclose(sample.path_weight, 1 / len(paths[sample.patient_id]),
                            abs_tol=1e-10) for sample in samples):
        raise ValueError("C10 requires equal path balance within patient")
    row_weights = np.concatenate(w_parts)
    row_weights *= np.asarray([patient_weights[p] for p in patient_rows])
    return HazardRows(np.vstack(x_parts), np.concatenate(y_parts), row_weights,
                      tuple(patient_rows))


def hazard_loss_gradient(beta: object, rows: HazardRows, ridge: float) -> tuple[float, np.ndarray]:
    beta = _finite_array(beta, "beta", 1)
    if beta.shape != (rows.features.shape[1],) or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("beta/ridge dimension or value invalid")
    logits = rows.features @ beta
    loss = np.sum(rows.weights * (np.logaddexp(0.0, logits) - rows.labels * logits))
    loss += ridge * float(beta @ beta) / 2
    gradient = rows.features.T @ (rows.weights * (expit(logits) - rows.labels))
    gradient += ridge * beta
    return float(loss), gradient


@dataclass(frozen=True)
class HazardFit:
    beta: np.ndarray
    ridge: float
    objective: float
    iterations: int


def fit_shared_hazard(
    samples: Sequence[HazardPathSample], patient_weights: Mapping[str, float],
    roles: RolePartition, ridge: float,
) -> HazardFit:
    if ridge not in LAMBDA_GRID:
        raise ValueError("ridge must come from the frozen C10 grid")
    rows = build_hazard_rows(samples, patient_weights)
    if set(rows.patient_ids) != set(roles.ids["fitting"]):
        raise ValueError("fit rows must exactly match the fitting role")
    result = minimize(
        hazard_loss_gradient, np.zeros(rows.features.shape[1]), args=(rows, ridge),
        method="L-BFGS-B", jac=True, bounds=[(-12.0, 12.0)] * rows.features.shape[1],
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not result.success or not np.isfinite(result.x).all() or not math.isfinite(result.fun):
        raise RuntimeError(f"hazard optimizer failed: {result.message}")
    return HazardFit(result.x.copy(), ridge, float(result.fun), int(result.nit))


def hazard_scores(features: object, beta: object) -> tuple[np.ndarray, np.ndarray]:
    x = _finite_array(features, "features", 2)
    b = _finite_array(beta, "beta", 1)
    if x.shape[0] == 0 or x.shape[1] != len(b):
        raise ValueError("scores need nonempty compatible features")
    logits = x @ b
    log_survival = np.cumsum(-np.logaddexp(0.0, logits))
    return expit(logits), np.exp(log_survival)


def hazard_category_masses(hazards: object) -> np.ndarray:
    """Failure masses for supplied floating hazards; exact 1 is absorbing."""
    h = _finite_array(hazards, "hazards", 1)
    if not len(h) or np.any((h < 0) | (h > 1)):
        raise ValueError("hazards must lie in [0,1]")
    masses = np.empty(len(h) + 1)
    log_survival = 0.0
    for k, risk in enumerate(h):
        masses[k] = math.exp(log_survival) * risk
        log_survival += math.log1p(-risk) if risk < 1 else -math.inf
    masses[-1] = math.exp(log_survival)
    return masses


def logit_category_masses(logits: object) -> np.ndarray:
    """Stable logistic failure masses, retaining tiny tails after h rounds to 1."""
    z = _finite_array(logits, "hazard logits", 1)
    if not len(z):
        raise ValueError("at least one logit is required")
    log_survival = 0.0
    masses = np.empty(len(z) + 1)
    for k, logit in enumerate(z):
        log_h = -np.logaddexp(0.0, -logit)
        masses[k] = math.exp(log_survival + log_h)
        log_survival -= np.logaddexp(0.0, logit)
    masses[-1] = math.exp(log_survival)
    return masses


def category_tail_scores(masses: object) -> np.ndarray:
    p = _finite_array(masses, "category masses", 1)
    if len(p) < 2 or np.any(p < 0) or not math.isclose(float(p.sum()), 1.0, abs_tol=1e-10):
        raise ValueError("failure-category masses must sum to one")
    return np.cumsum(p[:0:-1])[::-1]


@dataclass(frozen=True)
class PathScores:
    path: CompiledPath
    scores: object  # supplied prefix survival scores, independent of final q


@dataclass(frozen=True)
class Route:
    selected: PathScores
    proxy_prefix: int
    proxy_value: float


def _checked_scores(candidate: PathScores) -> np.ndarray:
    scores = _finite_array(candidate.scores, "prefix scores", 1)
    if scores.shape != (candidate.path.length,) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("prefix scores must match path and lie in [0,1]")
    if np.any(np.diff(scores) > 0):
        raise ValueError("prefix survival scores must be nonincreasing")
    return scores


def route_paths(paths: Sequence[PathScores], t: float) -> Route | None:
    """Choose once before q; an empty family has no selected path."""
    if t not in ROUTING_GRID:
        raise ValueError("t must come from the frozen C10 grid")
    if not paths:
        return None
    ids = [candidate.path.path_id for candidate in paths]
    patients = {candidate.path.field_signature[0] for candidate in paths}
    if len(set(ids)) != len(ids) or len(patients) != 1:
        raise ValueError("route family needs unique IDs on one patient")
    rows = []
    for candidate in paths:
        scores = _checked_scores(candidate)
        qualifying = np.flatnonzero(scores >= t)
        j = int(qualifying[-1]) + 1 if len(qualifying) else 0
        value = candidate.path.states[j - 1].value * scores[j - 1] if j else 0.0
        cost = candidate.path.states[j - 1].cost if j else 0.0
        rows.append((candidate, scores, j, value, cost))
    if any(row[2] for row in rows):
        chosen = min(rows, key=lambda r: (-r[3], r[4], r[0].path.path_id))
    else:
        chosen = min(rows, key=lambda r: (
            -r[1][0], r[0].path.states[0].cost, r[0].path.path_id,
        ))
    return Route(chosen[0], chosen[2], chosen[3])


def selected_max_bad(route: Route | None, native_field: NativeField) -> float:
    if route is None:
        return -math.inf
    states = truth_states(route.selected.path, native_field)
    failure = first_failure(states)
    if failure == route.selected.path.length + 1:
        return -math.inf
    return float(_checked_scores(route.selected)[failure - 1])


@dataclass(frozen=True)
class CalibrationCase:
    patient_id: str
    paths: tuple[PathScores, ...]
    native_field: NativeField


@dataclass(frozen=True)
class CalibrationResult:
    q: float
    rank: int
    scores_by_patient: tuple[tuple[str, float], ...]


def calibrate_selected(
    cases: Sequence[CalibrationCase], roles: RolePartition, alpha: float,
    t: float, role_name: str = "final_calibration",
) -> CalibrationResult:
    if role_name not in ("tuning_inner_calibration", "final_calibration"):
        raise ValueError("calibration is allowed only in an independent calibration role")
    if not 0 < alpha < 1 or not math.isfinite(alpha):
        raise ValueError("alpha must be in (0,1)")
    ids = [case.patient_id for case in cases]
    if len(set(ids)) != len(ids) or set(ids) != set(roles.ids[role_name]):
        raise ValueError("calibration cases must exactly match their role IDs")
    scored = []
    for case in cases:
        if case.native_field.patient_id != case.patient_id:
            raise ValueError("calibration truth uses another patient")
        route = route_paths(case.paths, t)
        scored.append((case.patient_id, selected_max_bad(route, case.native_field)))
    rank = math.ceil((len(cases) + 1) * (1 - alpha))
    q = math.inf if rank > len(cases) else sorted(score for _, score in scored)[rank - 1]
    return CalibrationResult(float(q), rank, tuple(scored))


@dataclass(frozen=True)
class TuningSetting:
    ridge: float
    t: float
    inner_cases: tuple[CalibrationCase, ...]
    evaluation_cases: tuple[CalibrationCase, ...]


@dataclass(frozen=True)
class TuningChoice:
    ridge: float
    t: float
    mean_correct_value: float
    inner_q: float


def choose_tuning_setting(
    settings: Sequence[TuningSetting], roles: RolePartition, alpha: float,
) -> TuningChoice:
    """Evaluate supplied frozen scores on disjoint inner/evaluation patients.

    This orchestrates no fitting or feature construction. All 25 grid cells and
    exactly the declared role IDs are required; utility counts each currently
    correct question's caller-supplied value once, even after a refinement.
    """
    expected = {(ridge, t) for ridge in LAMBDA_GRID for t in ROUTING_GRID}
    pairs = [(setting.ridge, setting.t) for setting in settings]
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("tuning requires each frozen ridge/t grid cell once")
    choices = []
    for setting in settings:
        calibrated = calibrate_selected(
            setting.inner_cases, roles, alpha, setting.t,
            role_name="tuning_inner_calibration",
        )
        eval_ids = [case.patient_id for case in setting.evaluation_cases]
        if (len(set(eval_ids)) != len(eval_ids)
                or set(eval_ids) != set(roles.ids["tuning_evaluation"])):
            raise ValueError("tuning evaluation cases must exactly match role IDs")
        patient_values = []
        for case in setting.evaluation_cases:
            if case.native_field.patient_id != case.patient_id:
                raise ValueError("tuning truth uses another patient")
            route = route_paths(case.paths, setting.t)
            report = release_prefix(route, calibrated.q, case.native_field)
            correct = 0.0
            if route is not None and report.prefix:
                state = route.selected.path.states[report.prefix - 1]
                correct = math.fsum(
                    claim.value for claim in state.claims
                    if claim.question.true_on(case.native_field)
                )
            patient_values.append(correct)
        choices.append(TuningChoice(
            setting.ridge, setting.t,
            math.fsum(patient_values) / len(patient_values), calibrated.q,
        ))
    return max(choices, key=lambda choice: (
        choice.mean_correct_value, choice.ridge, choice.t,
    ))


@dataclass(frozen=True)
class ReportOutput:
    path_id: str | None
    prefix: int
    question_ids: tuple[str, ...]
    claim_ids: tuple[str, ...]
    truth_by_question: tuple[tuple[str, bool], ...] | None
    current_value: float
    support_mask: tuple[bool, ...]
    union_cost: float
    score: float  # s_0 = 1 for the empty report
    q: float
    errors: tuple[str, ...] | None
    abstained: bool


def release_prefix(
    route: Route | None, q: float, native_field: NativeField | None = None,
) -> ReportOutput:
    """Final q only truncates the already selected chain; no re-routing occurs."""
    if math.isnan(q):
        raise ValueError("q cannot be NaN")
    if route is None:
        return ReportOutput(None, 0, (), (), () if native_field else None,
                            0.0, (), 0.0, 1.0, q, () if native_field else None, True)
    scores = _checked_scores(route.selected)
    qualifying = np.flatnonzero(scores > q)
    j = int(qualifying[-1]) + 1 if len(qualifying) else 0
    path = route.selected.path
    if native_field is not None and path.field_signature != native_field.signature:
        raise ValueError("release truth field does not match selected path")
    if not j:
        return ReportOutput(path.path_id, 0, (), (), () if native_field else None,
                            0.0, tuple(False for _ in path.states[0].support_mask),
                            0.0, 1.0, q, () if native_field else None, True)
    state = path.states[j - 1]
    truths = None if native_field is None else tuple(
        (c.question.question_id, c.question.true_on(native_field)) for c in state.claims
    )
    errors = None if truths is None else tuple(qid for qid, good in truths if not good)
    return ReportOutput(path.path_id, j, state.question_ids, state.claim_ids, truths,
                        state.value, state.support_mask, state.cost,
                        float(scores[j - 1]), q, errors, False)
