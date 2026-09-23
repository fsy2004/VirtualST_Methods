"""Strong direct QP proposal baseline for B09, with cached OSQP factorization.

OSQP is an optional existing runtime dependency, not vendored source. Its status
or tolerance is never itself a certificate. Identical rational primal/dual
validators are used by this baseline and the candidate. No scientific fitting.
"""
from fractions import Fraction
from itertools import combinations
import math

from .n3_joint_field import (AttackBounds, rational, _indices, _eta, _repair_ray,
                             verified_dual, verified_primal, verified_infeasible)


class GenericQP:
    """One frozen full constraint matrix; selected rows change only bounds.

    Warm starts, shared factorization and exact-result caching are explicitly
    granted to this baseline. Each returned finite value has an exact witness.
    """
    def __init__(self, system, max_iterations=2000):
        import numpy as np
        import osqp
        from scipy import sparse
        self.system = system
        self.system_fingerprint = system.fingerprint
        self.cache = {}
        self.solve_calls = 0
        self.np = np
        self.B = np.asarray(system.B, dtype=float)
        if not np.all(np.isfinite(self.B)):
            raise ValueError("Finite generic-solver matrix required")
        dim = self.B.shape[1]
        self.solver = osqp.OSQP()
        self.solver.setup(P=sparse.eye(dim, format='csc')*2, q=np.zeros(dim),
                          A=sparse.csc_matrix(self.B), l=np.full(len(self.B), -np.inf),
                          u=np.full(len(self.B), np.inf), verbose=False,
                          warm_starting=True, max_iter=max_iterations,
                          eps_abs=1e-8, eps_rel=1e-8, polishing=False)

    def attack(self, indices):
        if self.system.fingerprint != self.system_fingerprint:
            raise ValueError("Frozen generic-solver system changed; cannot reuse factorization/cache")
        idx = _indices(indices, len(self.system.B))
        if idx in self.cache:
            return self.cache[idx]
        system, np = self.system, self.np
        dim = len(system.B[0])
        if not idx:
            result = AttackBounds(idx, Fraction(0), Fraction(0), (), (Fraction(0),)*dim, 'empty')
            self.cache[idx] = result
            return result
        lower = np.full(len(self.B), -np.inf)
        lower[list(idx)] = [float(system.margins[i]) for i in idx]
        self.solver.update(l=lower)
        raw = self.solver.solve(raise_error=False)
        self.solve_calls += 1
        dual = (Fraction(0),)*len(idx)
        witness = None
        upper = math.inf
        # A status merely gates proposals. Every accepted proposal is verified
        # against the original rational B, never OSQP's rounded internal matrix.
        if raw.info.status == 'solved' and np.all(np.isfinite(raw.x)) and np.all(np.isfinite(raw.y)):
            dual = tuple(Fraction.from_float(max(0., -float(raw.y[i])/2)).limit_denominator(10**6) for i in idx)
            xi = tuple(Fraction.from_float(float(x)).limit_denominator(10**6) for x in raw.x)
            witness = _repair_ray(system, idx, xi)
            if witness is not None:
                upper = verified_primal(system, idx, witness)
        elif raw.info.status == 'primal infeasible':
            ray = getattr(raw, 'prim_inf_cert', None)
            if ray is not None and np.all(np.isfinite(ray)):
                z = tuple(Fraction.from_float(max(0., -float(ray[i]))).limit_denominator(10**6) for i in idx)
                if verified_infeasible(system, idx, z):
                    result = AttackBounds(idx, math.inf, math.inf, dual, None,
                                          'exact_farkas_verified', z)
                    self.cache[idx] = result
                    return result
        result = AttackBounds(idx, max(Fraction(0), verified_dual(system, idx, dual)), upper,
                              dual, witness, str(raw.info.status))
        self.cache[idx] = result
        return result

    def report(self, weights, eta, report, q):
        """Direct combinatorial baseline: every minimal bad subset needs LB>q.

        Small explicit-bank reference, exponential in report size. Partial
        enumeration is not allowed to publish. The exact oracle remains the
        criterion for the comparison, since this baseline may be conservative.
        """
        w = tuple(rational(x) for x in weights)
        if len(w) != len(self.system.B) or any(x <= 0 for x in w):
            raise ValueError("Positive weights required")
        eta, q = _eta(eta), rational(q)
        if q < 0:
            raise ValueError("Nonnegative radius required")
        idx = _indices(report, len(w))
        if len(idx) > 10:
            raise ValueError("Explicit baseline report limit 10; a larger solver is not implemented")
        if not idx:
            return {'released': False, 'lower': math.inf, 'upper': math.inf, 'subsets': 0}
        threshold = eta*sum((w[i] for i in idx), Fraction(0))
        lower = upper = math.inf
        count = 0
        for size in range(1, len(idx)+1):
            for subset in combinations(idx, size):
                mass = sum((w[i] for i in subset), Fraction(0))
                if mass <= threshold or any(mass-w[i] > threshold for i in subset):
                    continue
                bounds = self.attack(subset)
                lower, upper = min(lower, bounds.lower), min(upper, bounds.upper)
                count += 1
        return {'released': lower > q, 'lower': lower, 'upper': upper, 'subsets': count}
