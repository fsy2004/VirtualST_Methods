"""Exact, small-dimensional score kernel for the D056 artificial method test.

This module contains no fitting, biological data reader, or outcome-dependent
deployment choice. All arithmetic relevant to an attack or a decision is
integer/rational. Query coordinates are 0, 1, 2; the report family is all seven
nonempty subsets. Unit claim weights and eta=1/3 are fixed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from typing import Mapping, Sequence


Report = tuple[int, ...]
REPORTS: tuple[Report, ...] = tuple(
    report for size in (1, 2, 3) for report in combinations(range(3), size)
)
ETA = Fraction(1, 3)


def _rational(value: int | Fraction, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an integer or Fraction")
    return Fraction(value)


def _report(value: Sequence[int]) -> Report:
    report = tuple(value)
    if any(type(j) is not int for j in report) or report not in REPORTS:
        raise ValueError("report must be a canonical nonempty subset of (0,1,2)")
    return report


def all_reports() -> tuple[Report, ...]:
    return REPORTS


def strict_bad_count(report: Sequence[int]) -> int:
    """Smallest number of failed unit-weight claims with weight > |S|/3."""
    return len(_report(report)) // 3 + 1


@dataclass(frozen=True)
class ModeSystem:
    """Frozen deployment inputs: 1-4 Euclidean component centers and margins."""

    means: tuple[tuple[Fraction, Fraction, Fraction], ...]
    margins: tuple[Fraction, Fraction, Fraction]

    def __post_init__(self) -> None:
        if not 1 <= len(self.means) <= 4:
            raise ValueError("one to four modes are required")
        if any(len(mode) != 3 for mode in self.means) or len(self.margins) != 3:
            raise ValueError("exactly three query coordinates are required")
        means = tuple(tuple(_rational(x, "mode center") for x in mode)
                      for mode in self.means)
        margins = tuple(_rational(x, "margin") for x in self.margins)
        if any(x <= 0 for x in margins):
            raise ValueError("attack margins must be strictly positive")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "margins", margins)


def component_score(system: ModeSystem, error: Sequence[int | Fraction]) -> Fraction:
    """s(e)=min_k ||e-mu_k||^2; diagnostic only, never a deployment input."""
    vector = _error_vector(error)
    return min(sum((vector[j] - mode[j]) ** 2 for j in range(3))
               for mode in system.means)


def _error_vector(error: Sequence[int | Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    if len(error) != 3:
        raise ValueError("observed error must have three coordinates")
    return tuple(_rational(x, "observed error") for x in error)


def attack_energy_for_mode(system: ModeSystem, mode_index: int,
                           attacked: Sequence[int]) -> Fraction:
    """I_k(E): exact distance from one center to e_j >= margin_j for j in E."""
    subset = _report(attacked)
    if isinstance(mode_index, bool) or not isinstance(mode_index, int) or not 0 <= mode_index < len(system.means):
        raise IndexError("mode index outside frozen mixture")
    mode = system.means[mode_index]
    return sum(max(Fraction(0), system.margins[j] - mode[j]) ** 2 for j in subset)


def attack_energy(system: ModeSystem, attacked: Sequence[int]) -> Fraction:
    """I(E)=min_k I_k(E), because minimization over e and k commutes."""
    subset = _report(attacked)
    return min(attack_energy_for_mode(system, k, subset)
               for k in range(len(system.means)))


def report_score(system: ModeSystem, report: Sequence[int]) -> Fraction:
    """J(S)=min_{E subset S, |E|>|S|/3} min_k I_k(E)."""
    selected = _report(report)
    count = strict_bad_count(selected)
    # Enumerate every strict-bad E. The independent test oracle uses only the
    # cheapest minimal-cardinality E, justified by attack-cost monotonicity.
    return min(attack_energy(system, attacked)
               for size in range(count, len(selected) + 1)
               for attacked in combinations(selected, size))


def calibration_score(system: ModeSystem,
                      observed_error: Sequence[int | Fraction]) -> Fraction:
    """T(e)=max J(S) over actually bad reports, or zero when none is bad.

    This function alone accepts outcome-derived errors. Deployment below does
    not call it and has no observed-error argument.
    """
    error = _error_vector(observed_error)
    failed = frozenset(j for j in range(3) if error[j] >= system.margins[j])
    return max((report_score(system, report) for report in REPORTS
                if len(failed.intersection(report)) >= strict_bad_count(report)),
               default=Fraction(0))


def split_quantile(scores: Sequence[int | Fraction],
                   alpha: int | Fraction) -> Fraction | float:
    """Rank ceil((n+1)(1-alpha)); insufficient n gives an infinite threshold."""
    risk = _rational(alpha, "alpha")
    if not 0 < risk < 1:
        raise ValueError("alpha must be strictly between zero and one")
    values = tuple(_rational(value, "calibration score") for value in scores)
    if any(value < 0 for value in values):
        raise ValueError("calibration scores cannot be negative")
    n = len(values)
    rank = math.ceil((n + 1) * (1 - risk))
    return math.inf if rank > n else sorted(values)[rank - 1]


@dataclass(frozen=True)
class DeploymentChoice:
    report: Report | None
    score: Fraction | None
    utility: Fraction
    union_cost: Fraction


def deploy(system: ModeSystem, q: int | Fraction | float,
           query_supports: Sequence[Sequence[str]],
           atom_costs: Mapping[str, int | Fraction],
           budget: int | Fraction,
           query_utilities: Sequence[int | Fraction] = (1, 1, 1)) -> DeploymentChoice:
    """Choose the feasible strict-release report with maximum unit-claim utility.

    Ties are fixed: smaller union cost, then lexicographically smaller report.
    Supports are physical atom IDs, so a shared reference is charged once.
    No measured error or target RNA enters this deployment interface.
    """
    if isinstance(q, float):
        if q != math.inf:
            raise TypeError("only positive infinity or exact rational q is allowed")
        radius: Fraction | float = math.inf
    else:
        radius = _rational(q, "q")
        if radius < 0:
            raise ValueError("q cannot be negative")
    if len(query_supports) != 3 or len(query_utilities) != 3:
        raise ValueError("supports and utilities must describe all three queries")
    supports = tuple(frozenset(items) for items in query_supports)
    if any(not atoms or any(not isinstance(atom, str) or not atom for atom in atoms)
           for atoms in supports):
        raise ValueError("every query requires nonempty named physical support")
    costs = {atom: _rational(value, "atom cost") for atom, value in atom_costs.items()}
    if any(not isinstance(atom, str) or not atom for atom in costs):
        raise ValueError("atom IDs must be nonempty strings")
    if set(costs) != set().union(*supports) or any(value < 0 for value in costs.values()):
        raise ValueError("atom costs must be complete, nonnegative and without extras")
    cap = _rational(budget, "budget")
    if cap < 0:
        raise ValueError("budget cannot be negative")
    utilities = tuple(_rational(x, "query utility") for x in query_utilities)
    if any(x <= 0 for x in utilities):
        raise ValueError("query utilities must be positive")

    feasible: list[tuple[Fraction, Fraction, Report, Fraction]] = []
    for report in REPORTS:
        atoms = set().union(*(supports[j] for j in report))
        cost = sum((costs[atom] for atom in atoms), Fraction(0))
        if cost > cap:
            continue
        score = report_score(system, report)
        if score > radius:  # equality abstains; infinity abstains from all.
            utility = sum((utilities[j] for j in report), Fraction(0))
            feasible.append((-utility, cost, report, score))
    if not feasible:
        return DeploymentChoice(None, None, Fraction(0), Fraction(0))
    minus_utility, cost, report, score = min(feasible)
    return DeploymentChoice(report, score, -minus_utility, cost)
