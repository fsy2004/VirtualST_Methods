"""Exact restricted scalar frontier for the original B09 query geometry.

This is a deterministic computation for B = [g | diag(ell)], ell_i != 0,
with equal positive query weights. It does not fit geometry, approximate an
arbitrary B, or establish scientific utility. Every finite result supplies a
primal witness for the original rational QuerySystem.
"""

from dataclasses import dataclass
from fractions import Fraction
import math

from .n3_joint_field import QuerySystem, ReportFamily, _bind, _indices, rational, verified_primal


@dataclass(frozen=True)
class FrontierResult:
    energy: object
    witness: tuple | None
    failed_indices: tuple
    report: tuple
    required_failures: int
    regions_checked: int
    system_fingerprint: str
    query_ids: tuple


class ScalarFrontier:
    """Reusable exact one-shared-column plus independent-local-column oracle.

    For each selected report of n equal-weight queries, the strict badness
    threshold needs k=floor(eta*n)+1 failures. Conditional on shared scalar h,
    the least local cost for row i is ((m_i-g_i*h)_+/abs(ell_i))**2. The k least
    costs give the conditional optimum. Hinges and pair equality candidates
    partition the real line into regions with a fixed ordering/activity pattern.
    A quadratic minimizer on every closed region, re-evaluated exactly at its
    boundary, gives the global minimum. No optimization status is trusted.
    """

    def __init__(self, system: QuerySystem):
        if not isinstance(system, QuerySystem):
            raise TypeError("A QuerySystem with original rational rows is required")
        n = len(system.B)
        if len(system.B[0]) != n + 1:
            raise ValueError("Only B=[shared column | n independent local columns] is supported")
        g, ell = [], []
        for i, row in enumerate(system.B):
            if any(row[j + 1] != 0 for j in range(n) if j != i):
                raise ValueError("Off-diagonal local coupling is unsupported; original B was not scalar-local")
            if row[i + 1] == 0:
                raise ValueError("Every local loading ell_i must be nonzero")
            g.append(row[0])
            ell.append(row[i + 1])
        if any(w != system.weights[0] for w in system.weights):
            raise ValueError("Unequal query weights are unsupported")
        self.system = system
        self.system_fingerprint = system.fingerprint
        self.query_ids = system.query_ids
        self.g = tuple(g)
        self.ell = tuple(ell)
        self._affine = tuple((system.margins[i] / abs(ell[i]), -g[i] / abs(ell[i]))
                             for i in range(n))
        self._hinges = tuple(system.margins[i] / g[i] if g[i] else None for i in range(n))
        self._pair_roots = {}
        for i in range(n):
            a_i, b_i = self._affine[i]
            for j in range(i + 1, n):
                a_j, b_j = self._affine[j]
                roots = set()
                # Squared positive parts can change order only at a hinge or
                # where the untruncated affine residuals agree in magnitude.
                if b_i != b_j:
                    roots.add((a_j - a_i) / (b_i - b_j))
                if b_i != -b_j:
                    roots.add((-a_j - a_i) / (b_i + b_j))
                self._pair_roots[i, j] = tuple(sorted(roots))
        all_roots = {x for x in self._hinges if x is not None}
        for roots in self._pair_roots.values():
            all_roots.update(roots)
        self._global_breakpoints = tuple(sorted(all_roots))
        self._cache = {}
        self._cache_hits = 0
        self._intervals_evaluated = 0

    @property
    def statistics(self):
        """Accounting only; counts are not a speed or scalability guarantee."""
        return {'rows': len(self.system.B),
                'global_breakpoints': len(self._global_breakpoints),
                'cached_reports': len(self._cache),
                'cache_hits': self._cache_hits,
                'intervals_evaluated': self._intervals_evaluated}

    def _check(self, query_ids):
        if self.system.fingerprint != self.system_fingerprint:
            raise ValueError("QuerySystem changed after scalar frontier construction")
        if isinstance(query_ids, (str, bytes, set, frozenset, dict)):
            raise ValueError("Ordered query_ids must be supplied")
        if tuple(query_ids) != self.query_ids:
            raise ValueError("Query ID semantics/order differs from the frozen system")

    def _cost(self, i, h):
        a, b = self._affine[i]
        residual = a + b * h
        return max(Fraction(0), residual) ** 2

    def _chosen(self, report, k, h):
        return tuple(sorted(report, key=lambda i: (self._cost(i, h), i))[:k])

    def _candidate(self, report, k, h):
        chosen = self._chosen(report, k, h)
        witness = [Fraction(0)] * (len(self.system.B) + 1)
        witness[0] = h
        for i in chosen:
            residual = self.system.margins[i] - self.g[i] * h
            if residual > 0:
                witness[i + 1] = residual / self.ell[i]
        witness = tuple(witness)
        energy = verified_primal(self.system, chosen, witness)
        expected = h*h + sum((self._cost(i, h) for i in chosen), Fraction(0))
        if energy == math.inf or energy != expected:
            raise ArithmeticError("Original rational primal validation failed")
        return energy, witness, chosen

    def report_score(self, report, eta, *, query_ids):
        """Exact J_eta(S); eta=1 or an empty report has no bad subset."""
        self._check(query_ids)
        selected = _indices(report, len(self.system.B))
        eta = rational(eta)
        if not 0 <= eta <= 1:
            raise ValueError("eta must lie in [0,1]")
        n = len(selected)
        k = (eta * n).__floor__() + 1
        if not n or k > n:
            return FrontierResult(math.inf, None, (), selected, k, 0,
                                  self.system_fingerprint, self.query_ids)
        key = (selected, eta)
        if key in self._cache:
            self._cache_hits += 1
            return self._cache[key]
        roots = {self._hinges[i] for i in selected if self._hinges[i] is not None}
        for pos, i in enumerate(selected):
            for j in selected[pos + 1:]:
                roots.update(self._pair_roots[i, j])
        points = sorted(roots)
        bounds = (None, *points, None)
        best = None
        for lo, hi in zip(bounds, bounds[1:]):
            self._intervals_evaluated += 1
            if lo is None and hi is None:
                sample = Fraction(0)
            elif lo is None:
                sample = hi - 1
            elif hi is None:
                sample = lo + 1
            else:
                sample = (lo + hi) / 2
            chosen = self._chosen(selected, k, sample)
            active = tuple(i for i in chosen if self._affine[i][0] +
                           self._affine[i][1] * sample > 0)
            # On this open region, h^2 + sum chosen active (m_i-g_i h)^2/ell_i^2
            # is a strictly convex quadratic. Its minimizer is rational.
            denominator = Fraction(1) + sum((self.g[i]**2 / self.ell[i]**2
                                             for i in active), Fraction(0))
            numerator = sum((self.g[i] * self.system.margins[i] / self.ell[i]**2
                             for i in active), Fraction(0))
            optimum = numerator / denominator
            if lo is not None:
                optimum = max(lo, optimum)
            if hi is not None:
                optimum = min(hi, optimum)
            candidate = self._candidate(selected, k, optimum)
            if best is None or candidate[0] < best[0]:
                best = candidate
        energy, witness, failed = best
        result = FrontierResult(energy, witness, failed, selected, k, len(bounds)-1,
                                self.system_fingerprint, self.query_ids)
        self._cache[key] = result
        return result

    def family_score(self, family: ReportFamily, error_mask, eta, *, query_ids):
        """Exact calibration T_F for an explicit family and Boolean observed errors."""
        self._check(query_ids)
        if not isinstance(family, ReportFamily):
            raise TypeError("An explicit ReportFamily is required")
        _bind(self.system, family)
        mask = tuple(error_mask)
        if len(mask) != len(self.system.B) or any(type(value) is not bool for value in mask):
            raise ValueError("One explicit Boolean observed-error flag per query required")
        eta = rational(eta)
        if not 0 <= eta <= 1:
            raise ValueError("eta must lie in [0,1]")
        score = Fraction(0)
        for report in family.reports:
            total = sum((self.system.weights[i] for i in report), Fraction(0))
            bad = sum((self.system.weights[i] for i in report if mask[i]), Fraction(0))
            if bad > eta * total:
                score = max(score, self.report_score(report, eta,
                                                      query_ids=query_ids).energy)
        return score
