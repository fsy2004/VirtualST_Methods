"""Finite exact-certificate search with optional node-conditioned energy bounds.

Standard weak duality and normalized energy inequalities, not novel theory.
All geometry and bound arithmetic are rational; OSQP only proposes witnesses.
Interrupted search retains every open branch. No patient data or fitted model.
"""
from fractions import Fraction as F
import heapq
import math

from .n3_generic_qp import GenericQP
from .n3_joint_field import _indices, _eta, rational, dot, verified_infeasible, AttackBounds


class FairQP(GenericQP):
    """B11-only common refinement: exact antipodal witnesses in every solver arm."""
    def __init__(self, system):
        super().__init__(system)
        self.pair_certificates = []
        for j, right in enumerate(system.B):
            for i, left in enumerate(system.B[:j]):
                pivot = next((k for k, x in enumerate(left) if x), None)
                if pivot is not None:
                    ratio = -right[pivot] / left[pivot]
                    if ratio > 0 and verified_infeasible(system, (i,j), (ratio,F(1))):
                        self.pair_certificates.append((i,j,ratio))

    def attack(self, indices):
        if self.system.fingerprint != self.system_fingerprint:
            raise ValueError("Frozen generic-solver system changed")
        idx = _indices(indices,len(self.system.B))
        if idx in self.cache:
            return self.cache[idx]
        for i,j,ratio in self.pair_certificates:
            if i in idx and j in idx:
                z = tuple(ratio if k==i else F(1) if k==j else F(0) for k in idx)
                if not verified_infeasible(self.system,idx,z):
                    raise AssertionError("Exact pair extension failed")
                result = AttackBounds(idx,math.inf,math.inf,(F(0),)*len(idx),None,
                                      'exact_pair_farkas_verified',z)
                self.cache[idx] = result
                return result
        return super().attack(idx)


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
        self.qp = FairQP(system)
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

    def _node_bound(self, forced, remaining, target, parent=None, incumbent=math.inf):
        """Internal search node, not a public certificate-validation interface.

        report() supplies disjoint sorted sets and a parent produced by this
        frozen system's QP cache, with parent.indices a subset of forced.
        External callers must use report(), which enforces the frozen system.
        """
        s = self.system
        if any(not self.norms[i] and s.margins[i] > 0 for i in forced):
            return math.inf, None
        mass = sum((s.weights[i] for i in forced), F(0))
        if mass + sum((s.weights[i] for i in remaining), F(0)) < target:
            return math.inf, None
        weights = tuple(s.weights[i] for i in remaining)
        C = sum((self.costs[i] for i in forced), F(0)) + cover_lower(
            tuple(self.costs[i] for i in remaining), weights, target - mass)
        rho = self.rho(forced + remaining)
        lower = max(parent.lower if parent is not None else F(0), C / rho if rho else F(0))
        if self.conditioned and parent is not None and parent.indices:
            # Reuse the parent's verified dual BEFORE solving this child's QP.
            # Newly forced rows incur mandatory normalized residual energy.
            extra = tuple(i for i in forced if i not in parent.indices)
            eligible = extra + remaining
            v = tuple(sum((l * s.B[i][j] for i, l in zip(parent.indices, parent.dual)), F(0))
                      for j in range(len(s.B[0])))
            d = 2 * sum((l * s.margins[i] for i, l in zip(parent.indices, parent.dual)), F(0)) - dot(v, v)
            costs = {i:max(F(0), s.margins[i] - dot(s.B[i], v))**2 / self.norms[i]
                     if self.norms[i] else F(0) for i in eligible}
            C = sum((costs[i] for i in extra),F(0)) + cover_lower(
                tuple(costs[i] for i in remaining), weights, target - mass)
            rho = self.rho(eligible)
            lower = max(lower, d + (C / rho if rho else F(0)))
        # Both arms receive the same cheap-bound-first ordering and incumbent.
        if lower >= incumbent:
            return lower, None
        attack = self.qp.attack(forced)
        return max(lower,attack.lower), attack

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
        lower, _ = self._node_bound((), remaining, target)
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
            parent = self.qp.attack(forced)
            chosen, rest = remaining[0], remaining[1:]
            for child in (tuple(sorted(forced + (chosen,))), forced):
                child_lb, _ = self._node_bound(child, rest, target, parent, upper)
                if child_lb >= upper:
                    pruned += 1
                    continue
                serial += 1
                heapq.heappush(queue, (max(lb, child_lb), serial, child, rest))
        lower = min(upper, closed_lower, queue[0][0] if queue else math.inf)
        return dict(lower=lower, upper=upper, released=lower > q,
                    complete=not queue, visited=visited, pruned=pruned, live=len(queue),
                    qp_calls=self.qp.solve_calls - calls_before)
