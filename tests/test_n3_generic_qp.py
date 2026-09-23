"""Equal certificate standards for the installed warm-start QP baseline."""
from dataclasses import replace
from fractions import Fraction as F
import math
import unittest

from src.n3_joint_field import QuerySystem, verified_infeasible
from src.n3_generic_qp import GenericQP


def system(B):
    n = len(B)
    return QuerySystem(tuple(map(tuple, B)), (F(1),)*n, (F(1),)*n,
                       tuple('q'+str(i) for i in range(n)), 'a'*64)


class GenericQPTests(unittest.TestCase):
    def test_exact_farkas_checker_does_not_accept_residual_tolerances(self):
        s = system([[1], [-1]])
        self.assertTrue(verified_infeasible(s, [0, 1], [1, 1]))
        self.assertFalse(verified_infeasible(s, [0, 1], [1, 1+F(1, 10**12)]))
        self.assertFalse(verified_infeasible(s, [0, 1], [0, 0]))
        self.assertFalse(verified_infeasible(s, [0, 1], [-1, -1]))

    def test_infeasible_generic_baseline_has_verified_farkas_not_status_only(self):
        s = system([[1], [-1]])
        solver = GenericQP(s)
        result = solver.attack([0, 1])
        self.assertEqual(result.lower, math.inf)
        self.assertEqual(result.proposal_status, 'exact_farkas_verified')
        self.assertTrue(verified_infeasible(s, result.indices, result.infeasibility_witness))
        self.assertTrue(solver.report(s.weights, F(1, 2), [0, 1], 1)['released'])

    def test_heteroscedastic_strong_baseline_and_radius_tie(self):
        s = system([[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        solver = GenericQP(s)
        report = solver.report(s.weights, F(2, 3), [0, 1, 2], 2)
        self.assertEqual(report['lower'], F(9, 4))
        self.assertEqual(report['upper'], F(9, 4))
        self.assertTrue(report['released'])
        self.assertFalse(solver.report(s.weights, F(2, 3), [0, 1, 2], F(9, 4))['released'])

    def test_cache_reuses_exact_subset_but_refuses_changed_system(self):
        s = system([[1, 0], [0, 1]])
        solver = GenericQP(s)
        first = solver.attack([0])
        self.assertEqual(solver.attack([0]), first)
        self.assertEqual(solver.solve_calls, 1)
        solver.system = replace(s, margins=(F(2), F(1)))
        with self.assertRaises(ValueError):
            solver.attack([0])


if __name__ == '__main__':
    unittest.main()
