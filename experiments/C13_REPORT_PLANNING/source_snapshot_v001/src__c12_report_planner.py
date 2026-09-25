"""C12 finite native-scenario spatial report planning.

The module accepts declared scenarios; import and calls here generate no
scientific contexts. Scenario masses remain integers until presentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import heapq
import math
import os
import time
from typing import Callable, Mapping, Sequence

import numpy as np


EPSILONS = (Fraction(1, 50), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5))
KINDS = ("C", "H", "CH")


@dataclass(frozen=True)
class Node:
    path: str
    bounds: tuple[int, int, int, int]  # half-open x0,x1,y0,y1
    columns: tuple[int, ...]
    left: str | None = None
    right: str | None = None

    @property
    def leaf(self) -> bool:
        return self.left is None


def coordinate_tree(m: int) -> dict[str, Node]:
    """Alternating midpoint x/y splits; pair j=i*m+y is row-major."""
    if not isinstance(m, int) or m < 2 or m & (m - 1):
        raise ValueError("m must be a power of two at least 2")
    nodes: dict[str, Node] = {}

    def visit(path: str, bounds: tuple[int, int, int, int], depth: int) -> None:
        x0, x1, y0, y1 = bounds
        columns = tuple(i * m + y for i in range(x0, x1) for y in range(y0, y1))
        if len(columns) == 1:
            nodes[path] = Node(path, bounds, columns)
            return
        if depth % 2 == 0:
            mid = (x0 + x1) // 2
            children = (x0, mid, y0, y1), (mid, x1, y0, y1)
        else:
            mid = (y0 + y1) // 2
            children = (x0, x1, y0, mid), (x0, x1, mid, y1)
        if any(a >= b or c >= d for a, b, c, d in children):
            raise ValueError("invalid coordinate split")
        nodes[path] = Node(path, bounds, columns, path + "0", path + "1")
        visit(path + "0", children[0], depth + 1)
        visit(path + "1", children[1], depth + 1)

    visit("", (0, m, 0, m), 0)
    return nodes


@dataclass(frozen=True)
class NativeScenarios:
    """Y[world, support, program], support slots 2*j=+, 2*j+1=-."""

    y: object
    mass_num: tuple[int, ...]
    denominator: int
    areas: object
    _mass_cache: dict[int, int] = field(default_factory=lambda: {0: 0},
                                        init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        raw = np.asarray(self.y)
        area_raw = np.asarray(self.areas)
        if np.iscomplexobj(raw) or np.iscomplexobj(area_raw):
            raise ValueError("native fields and areas must be real")
        y = np.asarray(raw, dtype=np.float64).copy()
        areas = np.asarray(area_raw, dtype=np.float64).copy()
        if (y.ndim != 3 or y.shape[2] != 2 or y.shape[1] % 2
                or len(y) < 2 or not np.isfinite(y).all() or np.any(y <= 0)):
            raise ValueError("positive finite two-program native worlds required")
        if (areas.shape != (y.shape[1],) or not np.isfinite(areas).all()
                or np.any(areas <= 0) or np.any(areas != np.floor(areas))):
            raise ValueError("positive integer physical support costs/areas required")
        masses = tuple(self.mass_num)
        if (not isinstance(self.denominator, int) or self.denominator <= 0
                or len(masses) != len(y)
                or any(not isinstance(n, int) or n <= 0 for n in masses)
                or sum(masses) != self.denominator):
            raise ValueError("positive integer world masses must sum to denominator")
        y.setflags(write=False)
        areas.setflags(write=False)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "areas", areas)
        object.__setattr__(self, "mass_num", masses)

    @property
    def pairs(self) -> int:
        return self.y.shape[1] // 2

    def mask_mass(self, mask: int) -> int:
        if mask < 0 or mask >> len(self.mass_num):
            raise ValueError("failure mask exceeds declared worlds")
        result = self._mass_cache.get(mask)
        if result is None:
            result = sum(mass for s, mass in enumerate(self.mass_num)
                         if mask & (1 << s))
            self._mass_cache[mask] = result
        return result


@dataclass(frozen=True)
class Option:
    node_path: str
    kind: str
    question_ids: tuple[str, ...]
    cost: int
    fail_mask: int
    value_num: int

    @property
    def id(self) -> str:
        return f"{self.node_path or 'root'}:{self.kind}"


@dataclass(frozen=True)
class Problem:
    m: int
    nodes: Mapping[str, Node]
    options: Mapping[str, tuple[Option, ...]]
    law: NativeScenarios
    budget: int
    tau_c: Fraction
    tau_h: Fraction
    option_bits: Mapping[tuple[str, str], int]

    def option(self, path: str, kind: str) -> Option:
        return next(option for option in self.options[path] if option.kind == kind)

    def all_options(self) -> tuple[Option, ...]:
        return tuple(option for path in sorted(self.options)
                     for option in self.options[path])

    def report_code(self, selected: tuple[tuple[str, str], ...]) -> int:
        return sum(self.option_bits[item] for item in selected)


def _mask(false: np.ndarray) -> int:
    return sum(1 << index for index, value in enumerate(false) if value)


def compile_problem(
    m: int, law: NativeScenarios, budget: int,
    tau_c: Fraction = Fraction(5, 4), tau_h: Fraction = Fraction(37, 32),
    clock: WorkClock | None = None,
) -> Problem:
    """Compile native truth once; all four arms receive these exact options."""
    nodes = coordinate_tree(m)
    if law.pairs != m * m or not isinstance(budget, int) or budget < 0:
        raise ValueError("native pairs or integer budget disagree with tree")
    options: dict[str, tuple[Option, ...]] = {}
    for path, node in nodes.items():
        if clock is not None and clock.expired():
            raise TimeoutError("native compiler deadline")
        top = np.asarray([2 * j for j in node.columns], dtype=np.intp)
        bottom = top + 1
        all_supports = np.sort(np.concatenate((top, bottom)))
        areas = law.areas
        y = law.y
        c = ((y[:, top, 0] * areas[top]).sum(axis=1) / areas[top].sum()
             - (y[:, bottom, 0] * areas[bottom]).sum(axis=1) / areas[bottom].sum())
        h_values = y[:, all_supports, 1]
        h_areas = areas[all_supports]
        h_mean = (h_values * h_areas).sum(axis=1) / h_areas.sum()
        h = (((h_values - h_mean[:, None]) ** 2) * h_areas).sum(axis=1) / h_areas.sum()
        # Strict thresholds; equality is false. Float evaluation is exact for
        # the card's dyadic native values and rational thresholds.
        c_good = c > float(tau_c)
        h_good = h > float(tau_h)
        if not c_good[0] or not h_good[0]:
            raise ValueError("nominal world is not a common consistency witness")
        cost = int(areas[all_supports].sum())
        c_mask, h_mask = _mask(~c_good), _mask(~h_good)
        c_value = sum(n for n, good in zip(law.mass_num, c_good) if good)
        h_value = sum(n for n, good in zip(law.mass_num, h_good) if good)
        # Each path names an exact coordinate region. Its C/H support and
        # program/operator signatures differ on arbitrary native fields; no
        # finite-scenario equality is treated as a semantic alias.
        options[path] = (
            Option(path, "C", (f"C:{path or 'root'}",), cost, c_mask, c_value),
            Option(path, "H", (f"H:{path or 'root'}",), cost, h_mask, h_value),
            Option(path, "CH", (f"C:{path or 'root'}", f"H:{path or 'root'}"),
                   cost, c_mask | h_mask, c_value + h_value),
        )
    universe = sorted(
        ((path, kind) for path in nodes for kind in KINDS),
        key=lambda item: (nodes[item[0]].bounds, KINDS.index(item[1])),
    )
    option_bits = {item: 1 << index for index, item in enumerate(universe)}
    if clock is not None and clock.expired(force_memory=True):
        raise TimeoutError("native compiler finished after deadline")
    return Problem(m, nodes, options, law, budget, tau_c, tau_h, option_bits)


@dataclass(frozen=True)
class State:
    cost: int = 0
    mask: int = 0
    value_num: int = 0
    selected: tuple[tuple[str, str], ...] = ()


EMPTY = State()


def better(a: State, b: State, problem: Problem) -> bool:
    """Exact utility, then cost, risk, canonical report ID."""
    return (-a.value_num, a.cost, problem.law.mask_mass(a.mask),
            problem.report_code(a.selected)) < (
        -b.value_num, b.cost, problem.law.mask_mass(b.mask),
        problem.report_code(b.selected),
    )


def feasible(problem: Problem, state: State, epsilon: Fraction) -> bool:
    return (state.cost <= problem.budget
            and problem.law.mask_mass(state.mask) * epsilon.denominator
            <= epsilon.numerator * problem.law.denominator)


def _conflict(path_a: str, path_b: str) -> bool:
    # Equal nodes are mutually exclusive too: C, H and CH are options.
    return path_a.startswith(path_b) or path_b.startswith(path_a)


def validate_state(problem: Problem, state: State, epsilon: Fraction | None = None) -> State:
    """Independent antichain, support-union, truth-mask and value replay."""
    if len(set(state.selected)) != len(state.selected) or tuple(sorted(state.selected)) != state.selected:
        raise ValueError("report IDs must be unique and canonically sorted")
    for i, (path, kind) in enumerate(state.selected):
        if path not in problem.nodes or kind not in KINDS:
            raise ValueError("unknown report option")
        if any(_conflict(path, prior) for prior, _ in state.selected[:i]):
            raise ValueError("report regions violate spatial antichain")
    chosen = [problem.option(path, kind) for path, kind in state.selected]
    support_set = {2 * j + sign for option in chosen
                   for j in problem.nodes[option.node_path].columns for sign in (0, 1)}
    cost = int(sum(problem.law.areas[list(support_set)])) if support_set else 0
    mask = 0
    value = 0
    questions: set[str] = set()
    for option in chosen:
        if questions.intersection(option.question_ids):
            raise ValueError("semantic question alias counted twice")
        questions.update(option.question_ids)
        mask |= option.fail_mask
        value += option.value_num
    replay = State(cost, mask, value, state.selected)
    if replay != state:
        raise ValueError("reported cost, joint mask, or value disagrees with native compiler")
    if epsilon is not None and not feasible(problem, state, epsilon):
        raise ValueError("report exceeds physical or joint-risk budget")
    return replay


@lru_cache(maxsize=1)
def _windows_memory_api():
    import ctypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                    ("peak_working_set", ctypes.c_size_t),
                    ("working_set", ctypes.c_size_t),
                    ("quota_peak_paged", ctypes.c_size_t),
                    ("quota_paged", ctypes.c_size_t),
                    ("quota_peak_nonpaged", ctypes.c_size_t),
                    ("quota_nonpaged", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t),
                    ("peak_pagefile", ctypes.c_size_t)]

    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters),
                           ctypes.c_ulong]
    get_memory.restype = ctypes.c_int
    return ctypes, MemoryCounters, get_process, get_memory


def process_peak_bytes() -> int:
    """OS-reported peak resident process memory, including native solver code."""
    if os.name == "nt":
        ctypes, memory_type, get_process, get_memory = _windows_memory_api()
        counters = memory_type()
        counters.cb = ctypes.sizeof(memory_type)
        if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.peak_working_set)
    import resource
    import sys
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(size * (1 if sys.platform == "darwin" else 1024))


def _diagnostic_number(value: float) -> tuple[float | None, str | None]:
    number = float(value)
    return ((number, None) if math.isfinite(number) else (None, str(number)))


@dataclass
class WorkClock:
    deadline: float
    now: Callable[[], float] = time.perf_counter
    checks: int = 0
    max_peak_bytes: int | None = None
    stop_reason: str | None = None

    def expired(self, force_memory: bool = False) -> bool:
        self.checks += 1
        if self.stop_reason is not None:
            return True
        if self.now() >= self.deadline:
            self.stop_reason = "deadline"
            return True
        if (self.max_peak_bytes is not None
                and (force_memory or self.checks == 1 or self.checks % 256 == 0)
                and process_peak_bytes() > self.max_peak_bytes):
            self.stop_reason = "memory-limit"
            return True
        return False

    def remaining(self) -> float:
        return max(0.0, self.deadline - self.now())


@dataclass(frozen=True)
class SolveResult:
    proposals: Mapping[Fraction, State]
    complete: bool
    status: str
    states: int = 0
    transitions: int = 0
    cache_hits: int = 0
    upper_bounds_num: Mapping[Fraction, int | None] = field(default_factory=dict)
    diagnostics: Mapping[str, object] = field(default_factory=dict)


@dataclass
class HighsTemplate:
    """A context-local matrix/solver retained for the separate reference solve."""

    problem: Problem
    solver: object
    options: tuple[Option, ...]
    option_index: dict[tuple[str, str], int]
    worlds: tuple[int, ...]
    world_index: dict[int, int]
    n_x: int
    n_col: int
    risk_row: int
    n_row: int
    nonzeros: int


def _as_state(options: Sequence[Option]) -> State:
    selected = tuple(sorted((option.node_path, option.kind) for option in options))
    cost = sum(option.cost for option in options)
    mask = 0
    value = 0
    for option in options:
        mask |= option.fail_mask
        value += option.value_num
    return State(cost, mask, value, selected)


def _best_update(
    best: dict[Fraction, State], candidate: State, problem: Problem,
    epsilons: Sequence[Fraction], clock: WorkClock | None = None,
) -> None:
    for epsilon in epsilons:
        if feasible(problem, candidate, epsilon) and better(candidate, best[epsilon], problem):
            if clock is not None and clock.expired():
                raise TimeoutError("incumbent validation deadline")
            validate_state(problem, candidate, epsilon)
            if clock is not None and clock.expired(force_memory=True):
                raise TimeoutError("incumbent validation finished after deadline")
            best[epsilon] = candidate


def _dominates(a: State, b: State, problem: Problem) -> bool:
    if not (a.cost <= b.cost and a.mask & b.mask == a.mask
            and a.value_num >= b.value_num):
        return False
    if a.cost < b.cost or a.value_num > b.value_num:
        return True
    # Equal cost/value with a strict mask subset can tie in final risk after
    # joining an external mask. Preserve the lexically preferred report then.
    return problem.report_code(a.selected) <= problem.report_code(b.selected)


def pareto_prune(
    states: Sequence[State], problem: Problem, clock: WorkClock | None = None,
) -> tuple[State, ...]:
    """Dominance is safe for joining a disjoint external subtree."""
    by_key: dict[tuple[int, int], State] = {}
    for state in states:
        if clock is not None and clock.expired():
            raise TimeoutError("Pareto pruning deadline")
        key = (state.cost, state.mask)
        prior = by_key.get(key)
        if prior is None or state.value_num > prior.value_num or (
            state.value_num == prior.value_num
            and problem.report_code(state.selected) < problem.report_code(prior.selected)
        ):
            by_key[key] = state
    ordered = sorted(by_key.values(), key=lambda s: (
        s.cost, s.mask, -s.value_num, problem.report_code(s.selected),
    ))
    keep: list[State] = []
    for candidate in ordered:
        if clock is not None and clock.expired():
            raise TimeoutError("Pareto pruning deadline")
        if any(_dominates(other, candidate, problem) for other in keep):
            continue
        keep[:] = [other for other in keep if not _dominates(candidate, other, problem)]
        keep.append(candidate)
    return tuple(keep)


def sparse_mask_dp(
    problem: Problem, clock: WorkClock, initial: Mapping[Fraction, State] | None = None,
    epsilons: Sequence[Fraction] = EPSILONS,
) -> SolveResult:
    """Bottom-up `(cost, union mask, value)` frontier, shared across epsilons."""
    best = {eps: (initial or {}).get(eps, EMPTY) for eps in epsilons}
    for eps in epsilons:
        validate_state(problem, best[eps], eps)
    max_eps = max(epsilons)
    # Relative report IDs make identical coordinate subtrees share a frontier.
    # Translation preserves the bounds/kind ordering of their canonical bits.
    cache: dict[tuple, tuple[State, ...]] = {}
    counts = {"states": 0, "transitions": 0, "hits": 0}

    def frontier(path: str) -> tuple[tuple, tuple[State, ...]]:
        if clock.expired():
            raise TimeoutError("sparse DP deadline")
        node = problem.nodes[path]
        child = []
        if not node.leaf:
            child = [frontier(node.left), frontier(node.right)]
        local = tuple((o.kind, o.cost, o.fail_mask, o.value_num)
                      for o in problem.options[path])
        x0, x1, y0, y1 = node.bounds
        key = ((x1 - x0, y1 - y0), local, tuple(part[0] for part in child))
        if key in cache:
            counts["hits"] += 1
            return key, tuple(State(s.cost, s.mask, s.value_num,
                                    tuple((path + relative, kind)
                                          for relative, kind in s.selected))
                              for s in cache[key])
        candidates = [EMPTY]
        candidates.extend(State(o.cost, o.fail_mask, o.value_num, ((path, o.kind),))
                          for o in problem.options[path])
        if path == "":
            for state in candidates:
                _best_update(best, state, problem, epsilons, clock)
        if child:
            for left in child[0][1]:
                for right in child[1][1]:
                    counts["transitions"] += 1
                    if clock.expired():
                        raise TimeoutError("sparse DP deadline")
                    cost = left.cost + right.cost
                    if cost > problem.budget:
                        continue
                    mask = left.mask | right.mask
                    if (problem.law.mask_mass(mask) * max_eps.denominator
                            > max_eps.numerator * problem.law.denominator):
                        continue
                    candidate = State(
                        cost, mask, left.value_num + right.value_num,
                        tuple(sorted(left.selected + right.selected)),
                    )
                    if path == "":
                        _best_update(best, candidate, problem, epsilons, clock)
                    candidates.append(candidate)
        candidates = [s for s in candidates if s.cost <= problem.budget and feasible(problem, s, max_eps)]
        result = pareto_prune(candidates, problem, clock)
        counts["states"] += len(result)
        cache[key] = tuple(State(s.cost, s.mask, s.value_num,
                                 tuple((selected_path[len(path):], kind)
                                       for selected_path, kind in s.selected))
                           for s in result)
        if path == "":
            for state in result:
                _best_update(best, state, problem, epsilons, clock)
        return key, result

    try:
        frontier("")
        if clock.expired(force_memory=True):
            raise TimeoutError("sparse DP resource bound")
        return SolveResult(best, True, "optimal", counts["states"],
                           counts["transitions"], counts["hits"],
                           {eps: best[eps].value_num for eps in epsilons})
    except TimeoutError:
        return SolveResult(best, False, clock.stop_reason or "deadline",
                           counts["states"],
                           counts["transitions"], counts["hits"],
                           {eps: None for eps in epsilons})


def joint_greedy(
    problem: Problem, clock: WorkClock, epsilons: Sequence[Fraction] = EPSILONS,
) -> SolveResult:
    """Three exact-joint-risk ratios and two fixed global exchange sweeps."""
    options = sorted(problem.all_options(),
                     key=lambda option: problem.option_bits[(option.node_path, option.kind)])
    best = {eps: EMPTY for eps in epsilons}
    transitions = 0
    if problem.budget == 0:
        return SolveResult(best, True, "complete-heuristic")
    try:
        for epsilon in epsilons:
            for penalty in (0, 1, 4):
                chosen: list[Option] = []
                available = options
                while True:
                    if clock.expired():
                        raise TimeoutError("greedy deadline")
                    current = _as_state(chosen)
                    current_mass = problem.law.mask_mass(current.mask)
                    winner: Option | None = None
                    winner_num = winner_den = 0
                    winner_tie: tuple[int, int, int] | None = None
                    for option in available:
                        transitions += 1
                        if clock.expired():
                            raise TimeoutError("greedy deadline")
                        cost = current.cost + option.cost
                        if cost > problem.budget:
                            continue
                        mass = problem.law.mask_mass(current.mask | option.fail_mask)
                        if mass * epsilon.denominator > epsilon.numerator * problem.law.denominator:
                            continue
                        score_den = (option.cost * problem.law.denominator * epsilon.numerator
                                     + penalty * (mass - current_mass)
                                     * epsilon.denominator * problem.budget)
                        tie = (-option.value_num, option.cost,
                               problem.option_bits[(option.node_path, option.kind)])
                        if (winner is None
                                or option.value_num * winner_den > winner_num * score_den
                                or (option.value_num * winner_den == winner_num * score_den
                                    and tie < winner_tie)):
                            winner, winner_num, winner_den, winner_tie = (
                                option, option.value_num, score_den, tie)
                    if winner is None:
                        break
                    chosen.append(winner)
                    available = tuple(option for option in available
                                      if not _conflict(option.node_path, winner.node_path))
                    _best_update(best, _as_state(chosen), problem, (epsilon,), clock)
                for _ in range(2):
                    if clock.expired():
                        raise TimeoutError("exchange deadline")
                    current = _as_state(chosen)
                    replacements = []
                    for option in options:
                        transitions += 1
                        if clock.expired():
                            raise TimeoutError("exchange deadline")
                        retained = [old for old in chosen
                                    if not _conflict(option.node_path, old.node_path)]
                        if len(retained) == len(chosen) and option in chosen:
                            continue
                        candidate_options = retained + [option]
                        state = _as_state(candidate_options)
                        if (state.value_num > current.value_num
                                and feasible(problem, state, epsilon)):
                            replacements.append((state.value_num - current.value_num,
                                                 state.cost, problem.law.mask_mass(state.mask),
                                                 problem.report_code(state.selected),
                                                 candidate_options))
                    if not replacements:
                        break
                    chosen = min(replacements, key=lambda row: (
                        -row[0], row[1], row[2], row[3],
                    ))[-1]
                    _best_update(best, _as_state(chosen), problem, (epsilon,), clock)
                _best_update(best, _as_state(chosen), problem, (epsilon,), clock)
        if clock.expired(force_memory=True):
            raise TimeoutError("greedy resource bound")
        return SolveResult(best, True, "complete-heuristic", transitions=transitions)
    except TimeoutError:
        return SolveResult(best, False, clock.stop_reason or "deadline",
                           transitions=transitions)


def _scalar_tree_knapsack(
    problem: Problem, allowed: frozenset[str], clock: WorkClock,
    subtree_cache: dict[tuple, dict[int, State]] | None = None,
    cache_stats: dict[str, int] | None = None,
) -> tuple[State, int]:
    """Exact ordinary costed antichain DP for one eligible-option set."""
    transitions = 0
    subtree_cache = subtree_cache if subtree_cache is not None else {}

    def visit(path: str) -> tuple[tuple, dict[int, State]]:
        nonlocal transitions
        if clock.expired():
            raise TimeoutError("tree knapsack deadline")
        node = problem.nodes[path]
        children = () if node.leaf else (visit(node.left), visit(node.right))
        x0, x1, y0, y1 = node.bounds
        local = tuple((o.kind, o.cost, o.fail_mask, o.value_num, o.id in allowed)
                      for o in problem.options[path])
        key = ((x1 - x0, y1 - y0), local, tuple(child[0] for child in children))
        cached = subtree_cache.get(key)
        if cached is not None:
            if cache_stats is not None:
                cache_stats["hits"] = cache_stats.get("hits", 0) + 1
            return key, {
                cost: State(state.cost, state.mask, state.value_num,
                            tuple((path + relative, kind)
                                  for relative, kind in state.selected))
                for cost, state in cached.items()
            }
        table: dict[int, State] = {0: EMPTY}
        for option in problem.options[path]:
            if option.id in allowed and option.cost <= problem.budget:
                candidate = State(option.cost, option.fail_mask, option.value_num,
                                  ((path, option.kind),))
                prior = table.get(candidate.cost)
                if prior is None or better(candidate, prior, problem):
                    table[candidate.cost] = candidate
        if children:
            left, right = children[0][1], children[1][1]
            for a in left.values():
                for b in right.values():
                    transitions += 1
                    if clock.expired():
                        raise TimeoutError("tree knapsack deadline")
                    cost = a.cost + b.cost
                    if cost > problem.budget:
                        continue
                    candidate = State(cost, a.mask | b.mask, a.value_num + b.value_num,
                                      tuple(sorted(a.selected + b.selected)))
                    prior = table.get(cost)
                    if prior is None or better(candidate, prior, problem):
                        table[cost] = candidate
        subtree_cache[key] = {
            cost: State(state.cost, state.mask, state.value_num,
                        tuple((selected_path[len(path):], kind)
                              for selected_path, kind in state.selected))
            for cost, state in table.items()
        }
        return key, table

    table = visit("")[1]
    return min(table.values(), key=lambda s: (
        -s.value_num, s.cost, problem.law.mask_mass(s.mask),
        problem.report_code(s.selected),
    )), transitions


def scenario_envelope_dp(
    problem: Problem, clock: WorkClock, initial: Mapping[Fraction, State] | None = None,
    epsilons: Sequence[Fraction] = EPSILONS,
) -> SolveResult:
    """Branch on feasible maximal world envelopes; solve scalar tree knapsack.

    This is a different decomposition from the candidate's mask-union DP.
    An optimistic knapsack permits all not-yet-excluded worlds, so its value
    bounds every completion of that envelope branch.
    """
    best = {eps: (initial or {}).get(eps, EMPTY) for eps in epsilons}
    for eps in epsilons:
        validate_state(problem, best[eps], eps)
    relevant = 0
    for option in problem.all_options():
        relevant |= option.fail_mask
    world_bits = tuple(1 << s for s in range(len(problem.law.mass_num)) if relevant & (1 << s))
    # Heavy worlds first prunes mass-infeasible branches early.
    world_bits = tuple(sorted(world_bits, key=lambda bit: (
        -problem.law.mass_num[bit.bit_length() - 1], bit,
    )))
    knapsack_cache: dict[frozenset[str], tuple[State, int]] = {}
    subtree_cache: dict[tuple, dict[int, State]] = {}
    subtree_stats: dict[str, int] = {"hits": 0}
    nodes_examined = 0
    transitions = 0
    cache_hits = 0

    def optimistic(excluded: int) -> tuple[State, int]:
        nonlocal transitions, cache_hits
        allowed = frozenset(option.id for option in problem.all_options()
                            if option.fail_mask & excluded == 0)
        if allowed in knapsack_cache:
            cache_hits += 1
            return knapsack_cache[allowed]
        result = _scalar_tree_knapsack(problem, allowed, clock,
                                       subtree_cache, subtree_stats)
        transitions += result[1]
        knapsack_cache[allowed] = result
        return result

    try:
        for epsilon in epsilons:
            limit_num = epsilon.numerator * problem.law.denominator
            limit_den = epsilon.denominator
            heap = []
            upper, _ = optimistic(0)
            heapq.heappush(heap, (-upper.value_num, 0, 0, 0, 0))
            serial = 1
            while heap:
                if clock.expired():
                    raise TimeoutError("scenario-envelope deadline")
                neg_bound, _, index, included, excluded = heapq.heappop(heap)
                nodes_examined += 1
                if -neg_bound < best[epsilon].value_num:
                    continue
                if index == len(world_bits):
                    # Only maximal feasible envelopes are needed. Zero-mass
                    # worlds are excluded by NativeScenarios validation.
                    risk_num = problem.law.mask_mass(included)
                    if any((excluded & bit)
                           and (risk_num + problem.law.mass_num[bit.bit_length() - 1])
                           * limit_den <= limit_num for bit in world_bits):
                        continue
                    allowed = frozenset(option.id for option in problem.all_options()
                                        if option.fail_mask & ~included == 0)
                    if allowed in knapsack_cache:
                        candidate, _ = knapsack_cache[allowed]
                        cache_hits += 1
                    else:
                        candidate, count = _scalar_tree_knapsack(
                            problem, allowed, clock, subtree_cache, subtree_stats)
                        transitions += count
                        knapsack_cache[allowed] = (candidate, count)
                    _best_update(best, candidate, problem, (epsilon,), clock)
                    continue
                bit = world_bits[index]
                for next_included, next_excluded in (
                    (included | bit, excluded), (included, excluded | bit),
                ):
                    if (problem.law.mask_mass(next_included) * limit_den > limit_num):
                        continue
                    bound, _ = optimistic(next_excluded)
                    if bound.value_num < best[epsilon].value_num:
                        continue
                    heapq.heappush(heap, (-bound.value_num, serial, index + 1,
                                          next_included, next_excluded))
                    serial += 1
        if clock.expired(force_memory=True):
            raise TimeoutError("scenario-envelope resource bound")
        return SolveResult(best, True, "optimal", nodes_examined, transitions,
                           cache_hits + subtree_stats["hits"],
                           {eps: best[eps].value_num for eps in epsilons})
    except TimeoutError:
        return SolveResult(best, False, clock.stop_reason or "deadline",
                           nodes_examined, transitions,
                           cache_hits + subtree_stats["hits"],
                           {eps: None for eps in epsilons})


def cached_highs_milp(
    problem: Problem, clock: WorkClock, initial: Mapping[Fraction, State] | None = None,
    epsilons: Sequence[Fraction] = EPSILONS,
    relative_gap: float = 1e-9,
    reuse: dict[str, object] | None = None,
) -> SolveResult:
    """One bundled-HiGHS binary template, updated and truly seeded per epsilon.

    Each failure incidence uses x_a-z_s<=0, with no big-M relaxation.
    The bundled SciPy 1.16.3 interface is internal and must fail explicitly if
    unavailable. Independent integer replay guards every returned incumbent.
    """
    from scipy.optimize._highspy._core import (
        _Highs, HighsLp, HighsVarType, MatrixFormat, HighsStatus,
    )

    epsilons = tuple(sorted(epsilons))
    best = {eps: (initial or {}).get(eps, EMPTY) for eps in epsilons}
    for eps in epsilons:
        validate_state(problem, best[eps], eps)
    diagnostics: dict[str, object] = {"starts": [], "solves": [], "model_build_s": None}
    upper: dict[Fraction, int | None] = {eps: None for eps in epsilons}
    if clock.expired():
        return SolveResult(best, False, "deadline", upper_bounds_num=upper,
                           diagnostics=diagnostics)
    template = reuse.get("template") if reuse is not None else None
    if isinstance(template, HighsTemplate):
        if template.problem is not problem:
            raise ValueError("cached HiGHS template belongs to a different context")
        diagnostics.update({"model_build_s": 0.0, "model_reused": True,
                            "model_columns": template.n_col,
                            "model_rows": template.n_row,
                            "model_nonzeros": template.nonzeros})
        return _run_highs_template(template, clock, best, epsilons,
                                   relative_gap, diagnostics, upper)

    build_start = clock.now()
    options = tuple(option for option in problem.all_options()
                    if option.cost <= problem.budget
                    and feasible(problem, State(option.cost, option.fail_mask,
                                                option.value_num,
                                                ((option.node_path, option.kind),)),
                                 epsilons[-1]))
    if not options:
        return SolveResult(best, True, "optimal-empty", upper_bounds_num={
            eps: 0 for eps in epsilons}, diagnostics=diagnostics)
    option_index = {(o.node_path, o.kind): i for i, o in enumerate(options)}
    relevant = 0
    for option in options:
        relevant |= option.fail_mask
    worlds = tuple(s for s in range(len(problem.law.mass_num)) if relevant & (1 << s))
    world_index = {world: i for i, world in enumerate(worlds)}
    n_x, n_z = len(options), len(worlds)
    n_col = n_x + n_z
    n_leaf = problem.law.pairs
    budget_row = n_leaf
    first_failure_row = budget_row + 1
    failure_rows: dict[tuple[int, int], int] = {}
    for i, option in enumerate(options):
        for world in worlds:
            if option.fail_mask & (1 << world):
                failure_rows[(i, world)] = first_failure_row + len(failure_rows)
        if clock.expired():
            return SolveResult(best, False, "deadline-during-build",
                               upper_bounds_num=upper, diagnostics=diagnostics)
    risk_row = first_failure_row + len(failure_rows)
    n_row = risk_row + 1
    column_entries: list[list[tuple[int, float]]] = [[] for _ in range(n_col)]
    for i, option in enumerate(options):
        column_entries[i].extend((j, 1.0) for j in problem.nodes[option.node_path].columns)
        column_entries[i].append((budget_row, float(option.cost)))
        column_entries[i].extend((failure_rows[(i, s)], 1.0) for s in worlds
                                 if (i, s) in failure_rows)
        if clock.expired():
            return SolveResult(best, False, "deadline-during-build",
                               upper_bounds_num=upper, diagnostics=diagnostics)
    for s in worlds:
        j = n_x + world_index[s]
        column_entries[j].extend((row, -1.0) for (i, world), row in failure_rows.items()
                                 if world == s)
        column_entries[j].append((risk_row, float(problem.law.mass_num[s])))
    start = [0]
    indices: list[int] = []
    values: list[float] = []
    for entries in column_entries:
        entries.sort()
        indices.extend(row for row, _ in entries)
        values.extend(value for _, value in entries)
        start.append(len(indices))
        if clock.expired():
            return SolveResult(best, False, "deadline-during-build",
                               upper_bounds_num=upper, diagnostics=diagnostics)
    lp = HighsLp()
    lp.num_col_, lp.num_row_ = n_col, n_row
    lp.col_cost_ = [-float(o.value_num) for o in options] + [0.0] * n_z
    lp.col_lower_ = [0.0] * n_col
    lp.col_upper_ = [1.0] * n_col
    lp.row_lower_ = [-np.inf] * n_row
    lp.row_upper_ = ([1.0] * n_leaf + [float(problem.budget)]
                     + [0.0] * len(failure_rows) + [0.0])
    lp.integrality_ = [HighsVarType.kInteger] * n_col
    matrix = lp.a_matrix_
    matrix.num_col_, matrix.num_row_ = n_col, n_row
    matrix.format_ = MatrixFormat.kColwise
    matrix.start_, matrix.index_, matrix.value_ = start, indices, values
    solver = _Highs()
    for key, value in (("threads", 1), ("mip_rel_gap", relative_gap),
                       ("mip_abs_gap", 0.0), ("output_flag", False),
                       ("random_seed", 0), ("presolve", "on")):
        if solver.setOptionValue(key, value) != HighsStatus.kOk:
            raise RuntimeError(f"bundled HiGHS rejected option {key}")
    if solver.passModel(lp) != HighsStatus.kOk:
        raise RuntimeError("bundled HiGHS rejected C12 model")
    diagnostics["model_build_s"] = clock.now() - build_start
    diagnostics["model_columns"] = n_col
    diagnostics["model_rows"] = n_row
    diagnostics["model_nonzeros"] = len(indices)
    if clock.expired(force_memory=True):
        return SolveResult(best, False,
                           (clock.stop_reason or "deadline") + "-after-build",
                           upper_bounds_num=upper,
                           diagnostics=diagnostics)

    template = HighsTemplate(problem, solver, options, option_index, worlds,
                             world_index, n_x, n_col, risk_row, n_row, len(indices))
    if reuse is not None:
        reuse["template"] = template
    return _run_highs_template(template, clock, best, epsilons,
                               relative_gap, diagnostics, upper)


def _run_highs_template(
    template: HighsTemplate, clock: WorkClock, best: dict[Fraction, State],
    epsilons: Sequence[Fraction], relative_gap: float,
    diagnostics: dict[str, object], upper: dict[Fraction, int | None],
) -> SolveResult:
    from scipy.optimize._highspy._core import (
        HighsStatus, HighsModelStatus, SolutionStatus,
    )

    problem, solver = template.problem, template.solver
    options, option_index = template.options, template.option_index
    worlds, world_index = template.worlds, template.world_index
    n_x, n_col, risk_row = template.n_x, template.n_col, template.risk_row
    previous = EMPTY
    index_vector = np.arange(n_col, dtype=np.int32)
    completed = True
    status = "optimal"
    for epsilon in epsilons:
        if clock.expired():
            completed, status = False, clock.stop_reason or "deadline"
            break
        risk_limit = float(Fraction(epsilon.numerator * problem.law.denominator,
                                    epsilon.denominator))
        if solver.changeRowBounds(risk_row, -np.inf, risk_limit) != HighsStatus.kOk:
            raise RuntimeError("bundled HiGHS rejected epsilon row update")
        seed = best[epsilon]
        if feasible(problem, previous, epsilon) and better(previous, seed, problem):
            try:
                _best_update(best, previous, problem, (epsilon,), clock)
            except TimeoutError:
                completed, status = False, "deadline-during-seed-validation"
                break
            seed = best[epsilon]
        validate_state(problem, seed, epsilon)
        values_vector = np.zeros(n_col, dtype=np.float64)
        for item in seed.selected:
            values_vector[option_index[item]] = 1.0
        for world in worlds:
            if seed.mask & (1 << world):
                values_vector[n_x + world_index[world]] = 1.0
        if solver.setSolution(n_col, index_vector, values_vector) != HighsStatus.kOk:
            raise RuntimeError("bundled HiGHS rejected feasible MIP start")
        submitted = solver.getSolution()
        if (not submitted.value_valid or
                any(abs(a - b) > 1e-8 for a, b in zip(submitted.col_value, values_vector))):
            raise RuntimeError("bundled HiGHS did not retain submitted MIP start")
        cast_starts = diagnostics["starts"]
        assert isinstance(cast_starts, list)
        cast_starts.append({"epsilon": str(epsilon), "value_num": seed.value_num,
                            "selected": list(seed.selected), "accepted": True})
        remaining = clock.remaining()
        if remaining <= 0:
            completed, status = False, "deadline-before-solve"
            break
        if solver.setOptionValue("time_limit", remaining) != HighsStatus.kOk:
            raise RuntimeError("bundled HiGHS rejected remaining time limit")
        solve_start = clock.now()
        highs_start = solver.getRunTime()
        run_status = solver.run()
        solve_elapsed = clock.now() - solve_start
        highs_elapsed = solver.getRunTime() - highs_start
        model_status = solver.getModelStatus()
        info = solver.getInfo()
        solution = solver.getSolution()
        gap = float(info.mip_gap)
        dual = float(info.mip_dual_bound)
        gap_json, gap_nonfinite = _diagnostic_number(gap)
        dual_json, dual_nonfinite = _diagnostic_number(dual)
        cast_solves = diagnostics["solves"]
        assert isinstance(cast_solves, list)
        record = {"epsilon": str(epsilon), "wall_s": solve_elapsed,
                  "highs_run_s": highs_elapsed,
                  "run_status": str(run_status), "model_status": str(model_status),
                  "mip_gap": gap_json,
                  "mip_gap_nonfinite": gap_nonfinite,
                  "mip_dual_bound": dual_json,
                  "mip_dual_bound_nonfinite": dual_nonfinite,
                  "mip_node_count": int(info.mip_node_count),
                  "primal_feasible": bool(solution.value_valid and
                                          info.primal_solution_status ==
                                          SolutionStatus.kSolutionStatusFeasible)}
        cast_solves.append(record)
        # An uninterruptible solve can overrun; it may not donate its late
        # incumbent to the one-second comparison.
        if clock.expired(force_memory=True):
            completed, status = False, (clock.stop_reason or "solver") + "-overrun"
            break
        if run_status == HighsStatus.kError:
            completed, status = False, "solver-error"
            break
        if not record["primal_feasible"]:
            completed, status = False, "solver-no-feasible-incumbent"
            break
        if record["primal_feasible"]:
            selected = tuple(options[i] for i in range(n_x)
                             if solution.col_value[i] >= 0.5)
            candidate = _as_state(selected)
            try:
                _best_update(best, candidate, problem, (epsilon,), clock)
            except TimeoutError:
                completed, status = False, "deadline-during-incumbent-validation"
                break
            previous = best[epsilon]
        if math.isfinite(dual):
            # Binary option values are integers. A real dual bound U implies
            # an integer upper bound floor(U); leave a small tolerance for
            # native floating point solver arithmetic and retain raw dual.
            tolerance = max(1e-7, 1e-9 * abs(dual))
            upper[epsilon] = max(best[epsilon].value_num,
                                 math.floor(-dual + tolerance))
        if (model_status != HighsModelStatus.kOptimal or not math.isfinite(gap)
                or gap > relative_gap):
            completed, status = False, "solver-incomplete"
    if clock.expired(force_memory=True):
        completed, status = False, (clock.stop_reason or "solver") + "-after-return"
    return SolveResult(best, completed, status, transitions=template.nonzeros,
                       upper_bounds_num=upper, diagnostics=diagnostics)


def exhaustive_tiny(
    problem: Problem, epsilons: Sequence[Fraction] = EPSILONS,
) -> dict[Fraction, State]:
    """Independent n<=8 antichain enumerator for behavior tests only."""
    if problem.law.pairs > 8:
        raise ValueError("exhaustive reference is restricted to <=8 pairs")

    def visit(path: str) -> tuple[tuple[Option, ...], ...]:
        node = problem.nodes[path]
        choices = [()]
        choices.extend((option,) for option in problem.options[path])
        if not node.leaf:
            for left in visit(node.left):
                for right in visit(node.right):
                    choices.append(left + right)
        return tuple(choices)

    best = {eps: EMPTY for eps in epsilons}
    for chosen in visit(""):
        state = _as_state(chosen)
        if state.cost > problem.budget:
            continue
        _best_update(best, state, problem, epsilons)
    return best
