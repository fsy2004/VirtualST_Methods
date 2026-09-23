"""Tiny exact oracle for joint-field attacks and strict weighted reports (B09).

This is a transparent implementation of standard convex QP/KKT enumeration,
not a new optimization theorem or a calibrated biological model. The oracle
provides a strong exact reference for the separate scalable certificate path.

For selected E, solve min ||xi||^2 subject to B_i xi >= margins_i, i in E.
All arithmetic is rational; finite floats mean their exact binary values. The
dual convention is xi = B_E.T lambda, lambda >= 0 (the KKT convention for the
half-cost). The returned energy is the full squared norm, with dual expression
2*m_E.T*lambda - ||B_E.T*lambda||^2. Binding equality counts as failure.

Completeness without a full-rank or Slater assumption: if the polyhedron is
nonempty, its unique minimum-norm point exists. The polyhedral normal-cone
condition expresses that point as a nonnegative combination of binding row
normals. A minimal such representation has linearly independent normals.
Enumerating every independent subset of at most the ambient dimension therefore
finds an exact KKT point. If the origin is feasible it is handled separately.
Only exhaustion of this enumeration justifies infeasibility; size/input errors
raise ValueError and do not produce infinity. No numerical tolerance is used.

No target RNA is accepted here. Only exact_family_score accepts observed errors,
and it is a calibration/evaluation primitive, never a deployment input path.
Patient identity, frozen family, fit boundaries and quantiles belong upstream.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from numbers import Integral, Real


MAX_CONSTRAINTS = 10
MAX_DIMENSION = 16
MAX_FAMILY_REPORTS = 1024


@dataclass(frozen=True)
class AttackResult:
    energy: Fraction | float
    witness: tuple[Fraction, ...] | None
    dual: tuple[Fraction, ...] | None
    indices: tuple[int, ...]
    active_indices: tuple[int, ...]
    active_sets_checked: int
    arithmetic: str = "exact_rational"


@dataclass(frozen=True)
class ReportResult:
    energy: Fraction | float
    witness: tuple[Fraction, ...] | None
    failed_indices: tuple[int, ...]
    report: tuple[int, ...]
    attacks_checked: int
    active_sets_checked: int
    arithmetic: str = "exact_rational"


def _fraction(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not Boolean")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Real) and math.isfinite(float(value)):
        return Fraction.from_float(float(value))
    raise ValueError(f"{name} must be a finite real number or Fraction")


def _ordered(values, name):
    if isinstance(values, (str, bytes, set, frozenset, dict)):
        raise ValueError(f"{name} must be an ordered sequence")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an ordered sequence") from exc


def _problem(B, margins):
    rows = tuple(tuple(_fraction(v, "B entry") for v in _ordered(row, "B row"))
                 for row in _ordered(B, "B"))
    m = tuple(_fraction(v, "margin") for v in _ordered(margins, "margins"))
    if len(rows) != len(m):
        raise ValueError("B row count and margins length must agree")
    dimension = len(rows[0]) if rows else 0
    if any(len(row) != dimension for row in rows):
        raise ValueError("B must be rectangular")
    if dimension > MAX_DIMENSION:
        raise ValueError(f"Exact oracle dimension limit is {MAX_DIMENSION}")
    return rows, m, dimension


def _indices(values, n, name):
    raw = _ordered(values, name)
    if len(raw) > MAX_CONSTRAINTS:
        raise ValueError(f"Exact oracle {name} limit is {MAX_CONSTRAINTS}")
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n for i in raw):
        raise ValueError(f"{name} must contain valid integer row indices")
    result = tuple(int(i) for i in raw)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate indices")
    return result


def _report_parameters(weights, eta, n):
    w = tuple(_fraction(v, "weight") for v in _ordered(weights, "weights"))
    e = _fraction(eta, "eta")
    if len(w) != n or any(v <= 0 for v in w):
        raise ValueError("A strictly positive weight is required for every B row")
    if not 0 <= e <= 1:
        raise ValueError("eta must lie in [0, 1]")
    return w, e


def _dot(left, right):
    return sum((a * b for a, b in zip(left, right)), Fraction(0))


def _solve_nonsingular(matrix, rhs):
    """Exact Gaussian elimination; None means singular, never infeasible QP."""
    n = len(rhs)
    augmented = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(n):
        pivot = next((r for r in range(column, n) if augmented[r][column] != 0), None)
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [v / scale for v in augmented[column]]
        for row in range(column + 1, n):
            scale = augmented[row][column]
            if scale:
                augmented[row] = [v - scale * p for v, p in zip(augmented[row], augmented[column])]
    answer = [Fraction(0)] * n
    for row in range(n - 1, -1, -1):
        answer[row] = augmented[row][-1] - sum(
            (augmented[row][j] * answer[j] for j in range(row + 1, n)), Fraction(0))
    return tuple(answer)


def _attack(B, m, dimension, indices):
    zero = (Fraction(0),) * dimension
    if all(m[i] <= 0 for i in indices):
        return AttackResult(Fraction(0), zero, (Fraction(0),) * len(indices), indices, (), 0)
    checked = 0
    for size in range(1, min(len(indices), dimension) + 1):
        for active in combinations(indices, size):
            checked += 1
            gram = tuple(tuple(_dot(B[i], B[j]) for j in active) for i in active)
            lam = _solve_nonsingular(gram, tuple(m[i] for i in active))
            if lam is None or any(value < 0 for value in lam):
                continue
            x = tuple(sum((B[i][j] * value for i, value in zip(active, lam)), Fraction(0))
                      for j in range(dimension))
            if any(_dot(B[i], x) < m[i] for i in indices):
                continue
            active_dual = dict(zip(active, lam))
            dual = tuple(active_dual.get(i, Fraction(0)) for i in indices)
            return AttackResult(_dot(x, x), x, dual, indices, active, checked)
    return AttackResult(math.inf, None, None, indices, (), checked)


def exact_attack(B, margins, indices):
    """Exact I(E); infinity means proven infeasible after finite enumeration.

    At most 10 selected constraints in at most 16 dimensions. Other rows may be
    present so small subsets of a larger query catalog can be audited. Empty E
    has cost zero. A nonpositive margin is allowed and is not dropped, since it
    may bind after another constraint moves the common field.
    """
    rows, m, dimension = _problem(B, margins)
    idx = _indices(indices, len(rows), "indices")
    return _attack(rows, m, dimension, idx)


def _report(B, m, dimension, weights, eta, report, cache=None):
    threshold = eta * sum((weights[i] for i in report), Fraction(0))
    best = math.inf
    witness = None
    failed = ()
    attacks_checked = active_sets_checked = 0
    for size in range(1, len(report) + 1):
        for subset in combinations(report, size):
            weight = sum((weights[i] for i in subset), Fraction(0))
            # Positive weights make single-deletion minimality sufficient.
            if weight <= threshold or any(weight - weights[i] > threshold for i in subset):
                continue
            key = tuple(sorted(subset))
            if cache is not None and key in cache:
                attack = cache[key]
            else:
                attack = _attack(B, m, dimension, key)
                if cache is not None:
                    cache[key] = attack
            attacks_checked += 1
            active_sets_checked += attack.active_sets_checked
            if attack.energy < best:
                best, witness, failed = attack.energy, attack.witness, key
    return ReportResult(best, witness, failed, report, attacks_checked, active_sets_checked)


def exact_report(B, margins, weights, eta, report):
    """Exact J_eta(S) for strict error weight > eta * report total weight.

    Enumerate inclusion-minimal bad subsets only: every bad set contains one,
    and adding constraints cannot reduce attack cost. Positive rational weights
    are handled without epsilon or decimal rounding. Empty reports and eta=1
    have infinity cost because no bad subset exists. Empty reports carry no
    nonempty publication certificate; this function does not implement release.
    """
    rows, m, dimension = _problem(B, margins)
    w, e = _report_parameters(weights, eta, len(rows))
    selected = _indices(report, len(rows), "report")
    return _report(rows, m, dimension, w, e, selected)


def exact_family_score(B, margins, weights, eta, family, error_mask):
    """Calibration/evaluation T_F = max J(S) over observed genuinely bad S.

    No bad reports gives zero, including an empty family. A bad report whose
    attacks are unreachable gives infinity; a pseudoinverse norm cannot replace
    that result. Each report has at most 10 rows; family has at most 1024 reports.
    This exact finite computation does not establish patient exchangeability.
    """
    rows, m, dimension = _problem(B, margins)
    w, e = _report_parameters(weights, eta, len(rows))
    reports = _ordered(family, "family")
    if len(reports) > MAX_FAMILY_REPORTS:
        raise ValueError(f"Exact oracle family limit is {MAX_FAMILY_REPORTS}")
    reports = tuple(_indices(report, len(rows), "report") for report in reports)
    errors = _ordered(error_mask, "error_mask")
    if len(errors) != len(rows) or any(type(value) is not bool for value in errors):
        raise ValueError("error_mask must contain one explicit Boolean for every B row")
    score = Fraction(0)
    cache = {}
    for report in reports:
        total = sum((w[i] for i in report), Fraction(0))
        error = sum((w[i] for i in report if errors[i]), Fraction(0))
        if error > e * total:
            score = max(score, _report(rows, m, dimension, w, e, report, cache).energy)
    return score
