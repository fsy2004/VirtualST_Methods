"""Finite exact-certificate search with optional node-conditioned energy bounds.

Standard weak duality and normalized energy inequalities, not novel theory.
All geometry and bound arithmetic are rational; OSQP only proposes witnesses.
Interrupted search retains every open branch. No patient data or fitted model.
"""
from fractions import Fraction as F
import heapq
import math

from .n3_generic_qp import GenericQP
from .n3_joint_field import _indices, _eta, rational, dot


def required_mass(weights, threshold):
    """Smallest lattice mass strictly above threshold (necessary, not sufficient)."""
    denominator = math.lcm(*(w.denominator for w in weights))
    unit = F(math.gcd(*(int(w * denominator) for w in weights)), denominator)
    return (threshold // unit + 1) * unit


def cover_lower(costs, weights, need):
    """Exact fractional covering lower bound, with a strict-threshold lattice target."""
    if need <= 0:
        return F(0)
    if sum(weights, F(0)) < need:
        return math.inf
    result = F(0)
    for c, w in sorted(zip(costs, weights), key=lambda cw: cw[0] / cw[1]):
        used = min(w, need)
        result += c * used / w
        need -= used
        if need <= 0:
            return result
    raise AssertionError("Feasible cover was not completed")


class CompletionSearch:
    """Shared algorithm; conditioned=False is the strengthened generic baseline."""
    def __init__(self, system, conditioned=False):
        self.system = system
        self.fingerprint = system.fingerprint
        self.conditioned = conditioned
        self.qp = GenericQP(system)
        self.norms = tuple(dot(b, b) for b in system.B)
        self.costs = tuple(max(F(0), m)**2 / n if n else F(0)
                           for m, n in zip(system.margins, self.norms))
        self.rho_cache = {}

    def rho(self, indices):
        """Rational Gershgorin upper bound for sum b_i b_i^T / ||b_i||^2."""
        key = tuple(sorted(indices))
        if key not in self.rho_cache:
            dim = len(self.system.B[0])
            H = [[F(0) for _ in range(dim)] for _ in range(dim)]
            for i in key:
                if self.norms[i]:
                    b = self.system.B[i]
                    for j in range(dim):
                        for k in range(dim):
                            H[j][k] += b[j] * b[k] / self.norms[i]
            self.rho_cache[key] = max(sum(map(abs, row), F(0)) for row in H)
        return self.rho_cache[key]

    def node_bound(self, forced, remaining, target):
        s = self.system
        if any(not self.norms[i] and s.margins[i] > 0 for i in forced):
            return math.inf, None
        mass = sum((s.weights[i] for i in forced), F(0))
        if mass + sum((s.weights[i] for i in remaining), F(0)) < target:
            return math.inf, None
        attack = self.qp.attack(forced)
        if attack.lower == math.inf:
            return math.inf, attack
        if mass >= target:
            return attack.lower, attack
        weights = tuple(s.weights[i] for i in remaining)
        C = sum((self.costs[i] for i in forced), F(0)) + cover_lower(
            tuple(self.costs[i] for i in remaining), weights, target - mass)
        rho = self.rho(forced + remaining)
        lower = max(attack.lower, C / rho if rho else F(0))
        if self.conditioned and forced:
            v = tuple(sum((l * s.B[i][j] for i, l in zip(attack.indices, attack.dual)), F(0))
                      for j in range(len(s.B[0])))
            d = 2 * sum((l * s.margins[i] for i, l in zip(attack.indices, attack.dual)), F(0)) - dot(v, v)
            costs = tuple(max(F(0), s.margins[i] - dot(s.B[i], v))**2 / self.norms[i]
                          if self.norms[i] else F(0) for i in remaining)
            C = cover_lower(costs, weights, target - mass)
            rho = self.rho(remaining)
            lower = max(lower, d + (C / rho if rho else F(0)))
        return lower, attack

    def report(self, report, eta, q=0, max_nodes=4096):
        if self.system.fingerprint != self.fingerprint:
            raise ValueError("Frozen system changed; cached geometry cannot be reused")
        idx = _indices(report, len(self.system.B))
        eta, q = _eta(eta), rational(q)
        if q < 0 or isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 0:
            raise ValueError("Nonnegative radius and integer node budget required")
        if len(idx) > 16:
            raise ValueError("Finite reference implementation report limit is 16")
        if not idx:
            return dict(lower=math.inf, upper=math.inf, released=False, complete=True,
                        visited=0, pruned=0, live=0, qp_calls=0)
        s = self.system
        target = required_mass(tuple(s.weights[i] for i in idx), eta * sum((s.weights[i] for i in idx), F(0)))
        # A zero row with positive margin cannot belong to a feasible attack.
        remaining = tuple(i for i in idx if self.norms[i] or s.margins[i] <= 0)
        lower, _ = self.node_bound((), remaining, target)
        queue = [(lower, 0, (), remaining)]
        upper = closed_lower = math.inf
        serial = visited = pruned = 0
        calls_before = self.qp.solve_calls
        while queue and visited < max_nodes:
            lb, _, forced, remaining = heapq.heappop(queue)
            visited += 1
            if lb >= upper:
                pruned += 1
                continue
            if sum((s.weights[i] for i in forced), F(0)) >= target:
                attack = self.qp.attack(forced)
                upper = min(upper, attack.upper)
                closed_lower = min(closed_lower, max(lb, attack.lower))
                continue
            if not remaining:
                continue
            chosen, rest = remaining[0], remaining[1:]
            for child in (tuple(sorted(forced + (chosen,))), forced):
                child_lb, _ = self.node_bound(child, rest, target)
                if child_lb >= upper:
                    pruned += 1
                    continue
                serial += 1
                heapq.heappush(queue, (max(lb, child_lb), serial, child, rest))
        lower = min(upper, closed_lower, queue[0][0] if queue else math.inf)
        return dict(lower=lower, upper=upper, released=lower > q,
                    complete=not queue, visited=visited, pruned=pruned, live=len(queue),
                    qp_calls=self.qp.solve_calls - calls_before)
