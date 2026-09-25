"""C13-B1 report planning on C12's frozen native option universe.

The C12 primitives are imported unchanged (source SHA256
b7a68f6ffa61d14776b5944273ecbe9ac98bf2386328b4021a03971072e41bd4).
Only complete, independently checked reports may replace an incumbent.
Importing this module constructs no scientific context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import time
from typing import Mapping, Sequence

from src import c12_report_planner as c12


def _state_order(problem: c12.Problem, state: c12.State) -> tuple[int, int, int, int]:
    return (state.cost, state.mask, -state.value_num,
            problem.report_code(state.selected))


@dataclass
class CompletionTracker:
    """Four independent verified incumbents and versioned outside summaries."""

    problem: c12.Problem
    clock: c12.WorkClock
    initial: Mapping[Fraction, c12.State]
    epsilons: Sequence[Fraction] = c12.EPSILONS
    best: dict[Fraction, c12.State] = field(init=False)
    version: dict[Fraction, int] = field(init=False)
    outside_cache: dict[tuple[Fraction, int, str], c12.State] = field(default_factory=dict)
    completion_seen: set[tuple[Fraction, int, str, c12.State]] = field(default_factory=set)
    completion_proposals: int = 0
    search_transitions: int = 0
    accepted_updates: int = 0
    strict_updates: int = 0
    completion_seconds: float = 0.0
    first_strict: dict[str, dict[str, object]] = field(default_factory=dict)
    start_time: float = field(init=False)

    def __post_init__(self) -> None:
        self.start_time = self.clock.now()
        self.best = {eps: self.initial.get(eps, c12.EMPTY) for eps in self.epsilons}
        self.version = {eps: 0 for eps in self.epsilons}
        for eps in self.epsilons:
            if self.clock.expired():
                raise TimeoutError("initial incumbent deadline")
            c12.validate_state(self.problem, self.best[eps], eps)
            if self.clock.expired(force_memory=True):
                raise TimeoutError("initial validation finished after deadline")

    def _outside(self, eps: Fraction, path: str) -> c12.State:
        key = (eps, self.version[eps], path)
        if key not in self.outside_cache:
            # A selected ancestor reports its whole region. Removing it also
            # removes its entire value and physical footprint. Direct OR of
            # retained masks is exact even with shared failure worlds.
            options = [self.problem.option(node, kind)
                       for node, kind in self.best[eps].selected
                       if not c12._conflict(node, path)]
            self.outside_cache[key] = c12._as_state(options)
        return self.outside_cache[key]

    def _candidate(self, outside: c12.State, local: c12.State) -> c12.State:
        return c12.State(
            outside.cost + local.cost,
            outside.mask | local.mask,
            outside.value_num + local.value_num,
            tuple(sorted(outside.selected + local.selected)),
        )

    def emit(self, path: str, local: c12.State, source: str) -> None:
        start = time.perf_counter()
        try:
            if self.clock.expired():
                raise TimeoutError("completion deadline")
            for eps in self.epsilons:
                version = self.version[eps]
                key = (eps, version, path, local)
                if key in self.completion_seen:
                    continue
                self.completion_seen.add(key)
                self.completion_proposals += 1
                outside = self._outside(eps, path)
                candidate = self._candidate(outside, local)
                # The cheap checks never mutate the incumbent. Exact mask OR
                # and rational comparison precede independent replay.
                if (candidate.cost > self.problem.budget
                        or not c12.feasible(self.problem, candidate, eps)
                        or not c12.better(candidate, self.best[eps], self.problem)):
                    continue
                if self.clock.expired():
                    raise TimeoutError("prevalidation deadline")
                c12.validate_state(self.problem, candidate, eps)
                if self.clock.expired(force_memory=True):
                    raise TimeoutError("postvalidation deadline")
                verified_at = self.clock.now()
                if verified_at >= self.clock.deadline:
                    self.clock.stop_reason = "deadline"
                    raise TimeoutError("postvalidation timestamp deadline")
                previous = self.best[eps]
                self.best[eps] = candidate
                self.version[eps] += 1
                self.accepted_updates += 1
                if candidate.value_num > previous.value_num:
                    self.strict_updates += 1
                    self.first_strict.setdefault(str(eps), {
                        "from_value_num": previous.value_num,
                        "to_value_num": candidate.value_num,
                        "verified_solver_elapsed_s": verified_at - self.start_time,
                        "verified_perf_counter_s": verified_at,
                        "transition_index": self.search_transitions,
                        "completion_proposal_index": self.completion_proposals,
                        "path": path,
                        "source": source,
                    })
                # Old versions cannot suppress callbacks against the new
                # outside report. They also cannot be reused as summaries.
                self.outside_cache.clear()
        finally:
            self.completion_seconds += time.perf_counter() - start

    def actual_root(self, state: c12.State, source: str) -> None:
        """Check a complete optimistic SET root even at a nonmaximal branch."""
        self.emit("", state, source)

    def diagnostics(self) -> dict[str, object]:
        return {
            "completion_proposals": self.completion_proposals,
            "accepted_updates": self.accepted_updates,
            "strict_updates": self.strict_updates,
            "completion_seconds": self.completion_seconds,
            "first_strict_verified_improvement": self.first_strict,
            "incumbent_versions": {str(k): v for k, v in self.version.items()},
        }


def completed_mask_dp(
    problem: c12.Problem, clock: c12.WorkClock,
    initial: Mapping[Fraction, c12.State] | None = None,
    epsilons: Sequence[Fraction] = c12.EPSILONS,
) -> c12.SolveResult:
    """C12 exact sparse mask frontier with prospective early emissions."""
    try:
        tracker = CompletionTracker(problem, clock, initial or {}, epsilons)
    except TimeoutError:
        return _initial_timeout(initial, epsilons, clock)
    max_eps = max(epsilons)
    cache: dict[tuple, tuple[c12.State, ...]] = {}
    counts = {"states": 0, "transitions": 0, "hits": 0}
    dominance_seconds = 0.0
    root_complete = False

    def visit(path: str) -> tuple[tuple, tuple[c12.State, ...]]:
        nonlocal dominance_seconds
        if clock.expired():
            raise TimeoutError("completed mask deadline")
        node = problem.nodes[path]
        local = [c12.EMPTY]
        for option in problem.options[path]:  # frozen C,H,CH order
            local.append(c12.State(option.cost, option.fail_mask,
                                   option.value_num, ((path, option.kind),)))
        for state in local:
            tracker.emit(path, state, "node-entry")
        children: tuple = ()
        if not node.leaf:
            assert node.left is not None and node.right is not None
            left = visit(node.left)
            # Left reports omit the right subtree; omission is abstention.
            for state in left[1]:
                tracker.emit(path, state, "left-plus-empty-right")
            right = visit(node.right)
            children = (left, right)
        signature = tuple((o.kind, o.cost, o.fail_mask, o.value_num)
                          for o in problem.options[path])
        x0, x1, y0, y1 = node.bounds
        key = ((x1 - x0, y1 - y0), signature,
               tuple(child[0] for child in children))
        cached = cache.get(key)
        if cached is not None:
            counts["hits"] += 1
            translated = tuple(c12.State(s.cost, s.mask, s.value_num,
                                         tuple((path + relative, kind)
                                               for relative, kind in s.selected))
                               for s in cached)
            for state in translated:
                tracker.emit(path, state, "cache-hit")
            return key, translated
        candidates = local.copy()
        if children:
            for left_state in children[0][1]:
                for right_state in children[1][1]:
                    counts["transitions"] += 1
                    tracker.search_transitions = counts["transitions"]
                    if clock.expired():
                        raise TimeoutError("completed mask join deadline")
                    cost = left_state.cost + right_state.cost
                    if cost > problem.budget:
                        continue
                    mask = left_state.mask | right_state.mask
                    if (problem.law.mask_mass(mask) * max_eps.denominator
                            > max_eps.numerator * problem.law.denominator):
                        continue
                    state = c12.State(cost, mask,
                                      left_state.value_num + right_state.value_num,
                                      tuple(sorted(left_state.selected + right_state.selected)))
                    tracker.emit(path, state, "generated-join")
                    candidates.append(state)
        candidates = [s for s in candidates if s.cost <= problem.budget
                      and c12.feasible(problem, s, max_eps)]
        prune_start = time.perf_counter()
        try:
            result = c12.pareto_prune(candidates, problem, clock)
        finally:
            dominance_seconds += time.perf_counter() - prune_start
        counts["states"] += len(result)
        cache[key] = tuple(c12.State(s.cost, s.mask, s.value_num,
                                     tuple((chosen_path[len(path):], kind)
                                           for chosen_path, kind in s.selected))
                           for s in result)
        if path == "":
            for state in result:
                tracker.emit(path, state, "root-retained")
        return key, result

    try:
        visit("")
        root_complete = True
        if clock.expired(force_memory=True):
            raise TimeoutError("completed mask resource bound")
        return c12.SolveResult(tracker.best, True, "optimal", counts["states"],
                               counts["transitions"], counts["hits"],
                               {eps: tracker.best[eps].value_num for eps in epsilons},
                               {**tracker.diagnostics(), "dominance_seconds": dominance_seconds,
                                "root_completed": root_complete})
    except TimeoutError:
        return c12.SolveResult(tracker.best, False, clock.stop_reason or "deadline",
                               counts["states"], counts["transitions"], counts["hits"],
                               {eps: None for eps in epsilons},
                               {**tracker.diagnostics(), "dominance_seconds": dominance_seconds,
                                "root_completed": root_complete})


def completed_set_dp(
    problem: c12.Problem, clock: c12.WorkClock,
    initial: Mapping[Fraction, c12.State] | None = None,
    epsilons: Sequence[Fraction] = c12.EPSILONS,
) -> c12.SolveResult:
    """C12 scenario-envelope search with equally available completion.

    The scalar per-cost table remains distinct from the mask DP frontier.
    Completion may reject its scalar winner against the external union risk;
    that rejection never changes the exact envelope objective.
    """
    try:
        tracker = CompletionTracker(problem, clock, initial or {}, epsilons)
    except TimeoutError:
        return _initial_timeout(initial, epsilons, clock)
    all_options = problem.all_options()
    relevant = 0
    for option in all_options:
        relevant |= option.fail_mask
    world_bits = tuple(sorted((1 << s for s in range(len(problem.law.mass_num))
                               if relevant & (1 << s)),
                              key=lambda bit: (-problem.law.mass_num[bit.bit_length()-1], bit)))
    knapsack_cache: dict[frozenset[str], tuple[dict[int, c12.State], int]] = {}
    subtree_cache: dict[tuple, dict[int, c12.State]] = {}
    stats = {"nodes": 0, "transitions": 0, "hits": 0}
    dominance_seconds = 0.0
    root_complete = False

    def scalar_knapsack(allowed: frozenset[str]) -> tuple[dict[int, c12.State], int]:
        nonlocal dominance_seconds
        transitions = 0

        def visit(path: str) -> tuple[tuple, dict[int, c12.State]]:
            nonlocal transitions, dominance_seconds
            if clock.expired():
                raise TimeoutError("completed SET knapsack deadline")
            node = problem.nodes[path]
            local: dict[int, c12.State] = {0: c12.EMPTY}
            tracker.emit(path, c12.EMPTY, "set-node-entry")
            for option in problem.options[path]:
                if option.id not in allowed or option.cost > problem.budget:
                    continue
                state = c12.State(option.cost, option.fail_mask, option.value_num,
                                  ((path, option.kind),))
                tracker.emit(path, state, "set-node-entry")
                prior = local.get(state.cost)
                if prior is None or c12.better(state, prior, problem):
                    local[state.cost] = state
            children: tuple = ()
            if not node.leaf:
                assert node.left is not None and node.right is not None
                left = visit(node.left)
                for state in left[1].values():
                    tracker.emit(path, state, "set-left-plus-empty-right")
                right = visit(node.right)
                children = (left, right)
            x0, x1, y0, y1 = node.bounds
            signature = tuple((o.kind, o.cost, o.fail_mask, o.value_num,
                               o.id in allowed) for o in problem.options[path])
            key = ((x1 - x0, y1 - y0), signature,
                   tuple(child[0] for child in children))
            cached = subtree_cache.get(key)
            if cached is not None:
                stats["hits"] += 1
                translated = {cost: c12.State(s.cost, s.mask, s.value_num,
                                               tuple((path + relative, kind)
                                                     for relative, kind in s.selected))
                              for cost, s in cached.items()}
                for state in translated.values():
                    tracker.emit(path, state, "set-cache-hit")
                return key, translated
            table = local
            if children:
                for a in children[0][1].values():
                    for b in children[1][1].values():
                        transitions += 1
                        stats["transitions"] += 1
                        tracker.search_transitions = stats["transitions"]
                        if clock.expired():
                            raise TimeoutError("completed SET join deadline")
                        cost = a.cost + b.cost
                        if cost > problem.budget:
                            continue
                        state = c12.State(cost, a.mask | b.mask,
                                          a.value_num + b.value_num,
                                          tuple(sorted(a.selected + b.selected)))
                        tracker.emit(path, state, "set-generated-join")
                        prune_start = time.perf_counter()
                        prior = table.get(cost)
                        if prior is None or c12.better(state, prior, problem):
                            table[cost] = state
                        dominance_seconds += time.perf_counter() - prune_start
            subtree_cache[key] = {
                cost: c12.State(s.cost, s.mask, s.value_num,
                                tuple((chosen_path[len(path):], kind)
                                      for chosen_path, kind in s.selected))
                for cost, s in table.items()
            }
            return key, table

        table = visit("")[1]
        return table, transitions

    def optimistic(excluded: int) -> c12.State:
        allowed = frozenset(o.id for o in all_options if o.fail_mask & excluded == 0)
        cached = knapsack_cache.get(allowed)
        if cached is None:
            table, transitions = scalar_knapsack(allowed)
            knapsack_cache[allowed] = (table, transitions)
        else:
            stats["hits"] += 1
            table = cached[0]
            for state in table.values():
                tracker.emit("", state, "set-root-cache-hit")
        candidate = min(table.values(), key=lambda s: (
            -s.value_num, s.cost, problem.law.mask_mass(s.mask),
            problem.report_code(s.selected)))
        tracker.actual_root(candidate, "set-optimistic-root")
        return candidate

    try:
        for eps in epsilons:
            limit_num = eps.numerator * problem.law.denominator
            limit_den = eps.denominator
            upper = optimistic(0)
            heap = [(-upper.value_num, 0, 0, 0, 0)]
            serial = 1
            while heap:
                if clock.expired():
                    raise TimeoutError("completed SET envelope deadline")
                neg_bound, _, index, included, excluded = heapq.heappop(heap)
                stats["nodes"] += 1
                if -neg_bound < tracker.best[eps].value_num:
                    continue
                if index == len(world_bits):
                    risk_num = problem.law.mask_mass(included)
                    if any((excluded & bit)
                           and (risk_num + problem.law.mass_num[bit.bit_length()-1])
                           * limit_den <= limit_num for bit in world_bits):
                        continue
                    allowed = frozenset(o.id for o in all_options
                                        if o.fail_mask & ~included == 0)
                    if allowed in knapsack_cache:
                        stats["hits"] += 1
                        table = knapsack_cache[allowed][0]
                        for state in table.values():
                            tracker.emit("", state, "set-envelope-cache-hit")
                    else:
                        table, transitions = scalar_knapsack(allowed)
                        knapsack_cache[allowed] = (table, transitions)
                    candidate = min(table.values(), key=lambda s: (
                        -s.value_num, s.cost, problem.law.mask_mass(s.mask),
                        problem.report_code(s.selected)))
                    tracker.actual_root(candidate, "set-maximal-envelope")
                    continue
                bit = world_bits[index]
                for next_included, next_excluded in (
                    (included | bit, excluded), (included, excluded | bit)):
                    if problem.law.mask_mass(next_included) * limit_den > limit_num:
                        continue
                    bound = optimistic(next_excluded)
                    if bound.value_num < tracker.best[eps].value_num:
                        continue
                    heapq.heappush(heap, (-bound.value_num, serial, index + 1,
                                          next_included, next_excluded))
                    serial += 1
        root_complete = True
        if clock.expired(force_memory=True):
            raise TimeoutError("completed SET resource bound")
        return c12.SolveResult(tracker.best, True, "optimal", stats["nodes"],
                               stats["transitions"], stats["hits"],
                               {eps: tracker.best[eps].value_num for eps in epsilons},
                               {**tracker.diagnostics(), "dominance_seconds": dominance_seconds,
                                "root_completed": root_complete})
    except TimeoutError:
        return c12.SolveResult(tracker.best, False, clock.stop_reason or "deadline",
                               stats["nodes"], stats["transitions"], stats["hits"],
                               {eps: None for eps in epsilons},
                               {**tracker.diagnostics(), "dominance_seconds": dominance_seconds,
                                "root_completed": root_complete})


def root_only_mask_dp(problem: c12.Problem, clock: c12.WorkClock,
                      initial: Mapping[Fraction, c12.State] | None = None,
                      epsilons: Sequence[Fraction] = c12.EPSILONS) -> c12.SolveResult:
    """Frozen C12 root-only algorithm, solely the attribution ablation."""
    result = c12.sparse_mask_dp(problem, clock, initial, epsilons)
    return c12.SolveResult(result.proposals, result.complete, result.status,
                           result.states, result.transitions, result.cache_hits,
                           result.upper_bounds_num,
                           {**result.diagnostics, "root_completed": result.complete,
                            "attribution_only": True})


def _initial_timeout(initial: Mapping[Fraction, c12.State] | None,
                     epsilons: Sequence[Fraction],
                     clock: c12.WorkClock) -> c12.SolveResult:
    """Retain the previously validated common proposal at solver entry."""
    proposals = {eps: (initial or {}).get(eps, c12.EMPTY) for eps in epsilons}
    return c12.SolveResult(proposals, False, clock.stop_reason or "deadline",
                           upper_bounds_num={eps: None for eps in epsilons},
                           diagnostics={"root_completed": False,
                                        "solver_entry_timed_out": True,
                                        "completion_proposals": 0,
                                        "accepted_updates": 0})
