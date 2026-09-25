"""Exact, shared C12 greedy preparation with batched integer option work.

The native compiler and independent incumbent validator remain in C12.  This
module changes only the common greedy implementation; its table construction
and validation must be charged to every later arm's common clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np

from src import c12_report_planner as c12


_I64_MAX = np.iinfo(np.int64).max


@dataclass(frozen=True)
class OptionTable:
    """Original option identity, DFS ancestry intervals, and exact int columns."""

    options: tuple[c12.Option, ...]
    tin: np.ndarray
    tout: np.ndarray
    cost: np.ndarray
    value: np.ndarray
    mask: np.ndarray
    mass_lut: tuple[np.ndarray, ...]

    def masses(self, masks: np.ndarray) -> np.ndarray:
        result = np.zeros(np.shape(masks), dtype=np.int64)
        for byte, lut in enumerate(self.mass_lut):
            result += lut[np.bitwise_and(np.right_shift(masks, 8 * byte), 255).astype(np.intp)]
        return result

    def conflicts_with(self, index: int) -> np.ndarray:
        return ((self.tin <= self.tin[index]) & (self.tout >= self.tout[index])
                | (self.tin[index] <= self.tin) & (self.tout[index] >= self.tout))


def _checked_int64_problem(problem: c12.Problem, options: tuple[c12.Option, ...],
                           epsilons: Sequence[Fraction]) -> bool:
    """Reject every possible int64 intermediate overflow before vector work."""
    masses = problem.law.mass_num
    values = [o.value_num for o in options]
    costs = [o.cost for o in options]
    if (len(masses) > 64 or not epsilons or problem.budget < 0
            or any(v < 0 for v in values) or any(c < 0 for c in costs)
            or any(o.fail_mask < 0 or o.fail_mask >> len(masses) for o in options)):
        return False
    integers = [problem.budget, problem.law.denominator, *masses, *values, *costs]
    if any(not isinstance(n, int) or n > _I64_MAX for n in integers):
        return False
    if sum(values) > _I64_MAX or problem.budget + max(costs, default=0) > _I64_MAX:
        return False
    for eps in epsilons:
        if (eps.numerator < 0 or eps.denominator <= 0
                or eps.numerator > _I64_MAX or eps.denominator > _I64_MAX):
            return False
        # Risk products, ratio denominators, and exact pairwise cross products.
        if problem.law.denominator * eps.denominator > _I64_MAX:
            return False
        max_den = (max(costs, default=0) * problem.law.denominator * eps.numerator
                   + 4 * problem.law.denominator * eps.denominator * problem.budget)
        if max_den > _I64_MAX or max(values, default=0) * max_den > _I64_MAX:
            return False
        if eps.numerator * problem.law.denominator > _I64_MAX:
            return False
    return True


def build_option_table(problem: c12.Problem, clock: c12.WorkClock,
                       epsilons: Sequence[Fraction] = c12.EPSILONS) -> OptionTable | None:
    """Build charged common tables, or return None for an exact Python fallback."""
    if clock.expired():
        raise TimeoutError("common table deadline")
    options = tuple(sorted(problem.all_options(),
                           key=lambda o: problem.option_bits[(o.node_path, o.kind)]))
    if not _checked_int64_problem(problem, options, epsilons):
        return None
    intervals: dict[str, tuple[int, int]] = {}
    counter = 0

    def visit(path: str) -> None:
        nonlocal counter
        start = counter
        counter += 1
        node = problem.nodes[path]
        if not node.leaf:
            assert node.left is not None and node.right is not None
            visit(node.left)
            visit(node.right)
        intervals[path] = start, counter

    visit("")
    tin = np.fromiter((intervals[o.node_path][0] for o in options), dtype=np.int64)
    tout = np.fromiter((intervals[o.node_path][1] for o in options), dtype=np.int64)
    cost = np.fromiter((o.cost for o in options), dtype=np.int64)
    value = np.fromiter((o.value_num for o in options), dtype=np.int64)
    mask = np.fromiter((o.fail_mask for o in options), dtype=np.uint64)
    lookups = []
    for byte in range((len(problem.law.mass_num) + 7) // 8):
        lookups.append(np.fromiter(
            (sum(problem.law.mass_num[8 * byte + bit]
                 for bit in range(8)
                 if value_byte & (1 << bit)
                 and 8 * byte + bit < len(problem.law.mass_num))
             for value_byte in range(256)), dtype=np.int64))
    if clock.expired(force_memory=True):
        raise TimeoutError("common table finished after deadline")
    return OptionTable(options, tin, tout, cost, value, mask, tuple(lookups))


def _ratio_winner(indices: np.ndarray, value: np.ndarray, denominator: np.ndarray,
                  cost: np.ndarray) -> int:
    """Exact tree reduction; index is the original canonical option order."""
    remaining = indices
    while len(remaining) > 1:
        left, right = remaining[0::2], remaining[1::2]
        paired = len(right)
        left_pair = left[:paired]
        lhs = value[left_pair] * denominator[right]
        rhs = value[right] * denominator[left_pair]
        choose_left = ((lhs > rhs) | ((lhs == rhs) &
                       ((value[left_pair] > value[right]) |
                        ((value[left_pair] == value[right]) &
                         ((cost[left_pair] < cost[right]) |
                          ((cost[left_pair] == cost[right]) &
                           (left_pair < right)))))))
        remaining = np.where(choose_left, left_pair, right)
        if len(left) > paired:
            remaining = np.append(remaining, left[-1])
    return int(remaining[0])


def joint_greedy_fast(
    problem: c12.Problem, clock: c12.WorkClock,
    epsilons: Sequence[Fraction] = c12.EPSILONS,
) -> c12.SolveResult:
    """Equivalent four-epsilon, three-lambda, two-exchange common initializer.

    A failed fixed-width safety check uses the untouched C12 exact Python path.
    Only a fully independently validated, predeadline incumbent is returned.
    """
    if problem.budget == 0:
        return c12.joint_greedy(problem, clock, epsilons)
    best = {eps: c12.EMPTY for eps in epsilons}
    transitions = 0
    try:
        table = build_option_table(problem, clock, epsilons)
        if table is None:
            return c12.joint_greedy(problem, clock, epsilons)
        n = len(table.options)
        all_indices = np.arange(n, dtype=np.intp)
        denominator = problem.law.denominator
        budget = problem.budget
        for epsilon in epsilons:
            limit = epsilon.numerator * denominator
            for penalty in (0, 1, 4):
                chosen: list[int] = []
                available = np.ones(n, dtype=np.bool_)
                current_cost = current_value = current_mask = 0
                while True:
                    if clock.expired():
                        raise TimeoutError("greedy deadline")
                    indices = all_indices[available]
                    transitions += len(indices)
                    if not len(indices):
                        break
                    candidate_cost = current_cost + table.cost[indices]
                    candidate_mask = np.bitwise_or(table.mask[indices], np.uint64(current_mask))
                    candidate_mass = table.masses(candidate_mask)
                    valid = ((candidate_cost <= budget)
                             & (candidate_mass * epsilon.denominator <= limit))
                    if clock.expired():
                        raise TimeoutError("greedy vector block deadline")
                    indices = indices[valid]
                    if not len(indices):
                        break
                    current_mass = problem.law.mask_mass(current_mask)
                    score_den = (table.cost[indices] * denominator * epsilon.numerator
                                 + penalty * (candidate_mass[valid] - current_mass)
                                 * epsilon.denominator * budget)
                    winner = _ratio_winner(
                        indices, table.value,
                        _scatter_denominators(n, indices, score_den), table.cost)
                    if clock.expired():
                        raise TimeoutError("greedy ratio block deadline")
                    chosen.append(winner)
                    current_cost += int(table.cost[winner])
                    current_value += int(table.value[winner])
                    current_mask |= int(table.mask[winner])
                    available &= ~table.conflicts_with(winner)
                    c12._best_update(best, c12._as_state([table.options[i] for i in chosen]),
                                     problem, (epsilon,), clock)
                for _ in range(2):
                    if clock.expired():
                        raise TimeoutError("exchange deadline")
                    transitions += n
                    if chosen:
                        picked = np.asarray(chosen, dtype=np.intp)
                        conflict = (((table.tin[:, None] <= table.tin[picked])
                                     & (table.tout[:, None] >= table.tout[picked]))
                                    | ((table.tin[picked] <= table.tin[:, None])
                                       & (table.tout[picked] >= table.tout[:, None])))
                        removed_cost = np.where(conflict, table.cost[picked], 0).sum(axis=1)
                        removed_value = np.where(conflict, table.value[picked], 0).sum(axis=1)
                        retained_mask = np.bitwise_or.reduce(
                            np.where(conflict, np.uint64(0), table.mask[picked]),
                            axis=1, initial=np.uint64(0))
                    else:
                        conflict = np.empty((n, 0), dtype=np.bool_)
                        removed_cost = removed_value = np.zeros(n, dtype=np.int64)
                        retained_mask = np.zeros(n, dtype=np.uint64)
                    candidate_cost = current_cost - removed_cost + table.cost
                    candidate_value = current_value - removed_value + table.value
                    candidate_mask = retained_mask | table.mask
                    candidate_mass = table.masses(candidate_mask)
                    gain = candidate_value - current_value
                    valid = ((gain > 0) & (candidate_cost <= budget)
                             & (candidate_mass * epsilon.denominator <= limit))
                    if clock.expired():
                        raise TimeoutError("exchange vector block deadline")
                    indices = all_indices[valid]
                    if not len(indices):
                        break
                    best_gain = gain[indices].max()
                    indices = indices[gain[indices] == best_gain]
                    best_cost = candidate_cost[indices].min()
                    indices = indices[candidate_cost[indices] == best_cost]
                    best_mass = candidate_mass[indices].min()
                    indices = indices[candidate_mass[indices] == best_mass]
                    # Only the final tie class needs unbounded report codes.
                    winner = min((int(i) for i in indices), key=lambda i: sum(
                        problem.option_bits[(table.options[j].node_path,
                                             table.options[j].kind)]
                        for position, j in enumerate(chosen) if not conflict[i, position])
                        + problem.option_bits[(table.options[i].node_path,
                                               table.options[i].kind)])
                    if clock.expired():
                        raise TimeoutError("exchange tie deadline")
                    chosen = [j for position, j in enumerate(chosen)
                              if not conflict[winner, position]] + [winner]
                    current_cost = int(candidate_cost[winner])
                    current_value = int(candidate_value[winner])
                    current_mask = int(candidate_mask[winner])
                    c12._best_update(best, c12._as_state([table.options[i] for i in chosen]),
                                     problem, (epsilon,), clock)
                c12._best_update(best, c12._as_state([table.options[i] for i in chosen]),
                                 problem, (epsilon,), clock)
        if clock.expired(force_memory=True):
            raise TimeoutError("greedy resource bound")
        return c12.SolveResult(best, True, "complete-heuristic", transitions=transitions)
    except TimeoutError:
        return c12.SolveResult(best, False, clock.stop_reason or "deadline",
                               transitions=transitions)


def _scatter_denominators(n: int, indices: np.ndarray,
                          values: np.ndarray) -> np.ndarray:
    result = np.zeros(n, dtype=np.int64)
    result[indices] = values
    return result
