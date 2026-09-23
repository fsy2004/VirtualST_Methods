"""Behavior checks for the exact restricted scalar-local B09 extension."""

from fractions import Fraction as F
from itertools import combinations
import hashlib
import math
import unittest

from src.n3_field_oracle import exact_family_score, exact_report
from src.n3_joint_field import QuerySystem, ReportFamily, verified_primal
from src.n3_scalar_frontier import ScalarFrontier


def system_for(g, ell, margins=None, weights=None, name='scalar'):
    n = len(g)
    B = tuple(tuple([g[i]] + [ell[i] if j == i else 0 for j in range(n)])
              for i in range(n))
    return QuerySystem(B, tuple(margins if margins is not None else [1]*n),
                       tuple(weights if weights is not None else [1]*n),
                       tuple('query_'+str(i) for i in range(n)),
                       hashlib.sha256(name.encode()).hexdigest())


def family_for(system, reports):
    n = len(system.B)
    return ReportFamily(tuple(reports), tuple(('atom_'+str(i), 'reference') for i in range(n)),
                        tuple([('atom_'+str(i), 1) for i in range(n)] + [('reference', 1)]),
                        n+1, system.design_id)


class ScalarFrontierTests(unittest.TestCase):
    def test_heteroscedastic_failure_becomes_exact_frontier(self):
        system = system_for([0]*6, [2,1,1,1,1,1], name='hetero')
        frontier = ScalarFrontier(system)
        result = frontier.report_score(range(6), F(1,3), query_ids=system.query_ids)
        self.assertEqual(result.energy, F(9,4))
        self.assertEqual(result.required_failures, 3)
        self.assertEqual(verified_primal(system, result.failed_indices, result.witness), result.energy)
        self.assertEqual(result.energy, exact_report(system.B, system.margins,
                                                    system.weights, F(1,3), range(6)).energy)

    def test_calibration_single_leaf_is_exact_J_not_old_union_cost(self):
        system = system_for([0]*6, [1]*6, name='six')
        family = family_for(system, [tuple(range(6))])
        frontier = ScalarFrontier(system)
        score = frontier.family_score(family, [True]*6, F(1,3), query_ids=system.query_ids)
        self.assertEqual(score, F(3))
        self.assertEqual(score, exact_family_score(system.B, system.margins,
                                                  system.weights, F(1,3), family.reports, [True]*6))
        self.assertEqual(frontier.statistics['cached_reports'], 1)

    def test_calibration_mask_selects_reports_but_J_uses_all_query_rows(self):
        system = system_for([0,0,0], [1,1,1], [1,10,10], name='mask_scope')
        family = family_for(system, [(0,1,2)])
        frontier = ScalarFrontier(system)
        score = frontier.family_score(family, [False,True,True], F(1,3),
                                      query_ids=system.query_ids)
        self.assertEqual(score, F(101))
        self.assertEqual(score, exact_family_score(system.B, system.margins,
                                                  system.weights, F(1,3), family.reports,
                                                  [False,True,True]))

    def test_shared_scalar_and_mixed_signs_match_independent_exact_oracle(self):
        cases = [
            ([1]*4, [1]*4, [1]*4, F(1,2)),
            ([1,-1,2,-2], [1,2,1,2], [1,-1,2,0], F(1,2)),
            ([0,1,-1,2], [-2,1,-3,1], [-1,1,-2,2], F(1,3)),
            ([2,-1,0], [1,-2,1], [0,-1,1], F(2,3)),
        ]
        for case_no, (g, ell, m, eta) in enumerate(cases):
            system = system_for(g, ell, m, name='case'+str(case_no))
            frontier = ScalarFrontier(system)
            for size in range(1, len(g)+1):
                for report in combinations(range(len(g)), size):
                    result = frontier.report_score(report, eta, query_ids=system.query_ids)
                    exact = exact_report(system.B, system.margins, system.weights, eta, report)
                    self.assertEqual(result.energy, exact.energy, (case_no, report))
                    self.assertEqual(verified_primal(system, result.failed_indices,
                                                     result.witness), result.energy)

    def test_hinge_zero_order_ties_empty_eta_one_and_cache(self):
        system = system_for([1,-1,0], [1,1,-2], [1,-1,-1], name='hinge')
        frontier = ScalarFrontier(system)
        result = frontier.report_score((0,1,2), F(1,3), query_ids=system.query_ids)
        exact = exact_report(system.B, system.margins, system.weights, F(1,3), (0,1,2))
        self.assertEqual(result.energy, exact.energy)
        self.assertGreater(frontier.statistics['global_breakpoints'], 0)
        self.assertEqual(frontier.statistics['rows'], 3)
        intervals = frontier.statistics['intervals_evaluated']
        self.assertIs(result, frontier.report_score((0,1,2), F(1,3), query_ids=system.query_ids))
        self.assertEqual(frontier.statistics['intervals_evaluated'], intervals)
        self.assertEqual(frontier.statistics['cache_hits'], 1)
        self.assertEqual(frontier.report_score((), F(0), query_ids=system.query_ids).energy, math.inf)
        self.assertEqual(frontier.report_score((0,1), F(1), query_ids=system.query_ids).energy, math.inf)

    def test_structure_and_query_identity_are_mandatory(self):
        base = system_for([1,2], [1,1], name='base')
        correlated = QuerySystem(((0,1,0), (0,F(3,5),F(4,5))), (1,1), (1,1),
                                 base.query_ids, base.design_id)
        self.assertEqual(exact_report(correlated.B, correlated.margins,
                                      correlated.weights, F(1,2), (0,1)).energy, F(5,4))
        with self.assertRaises(ValueError):
            ScalarFrontier(correlated)
        with self.assertRaises(ValueError):
            ScalarFrontier(QuerySystem(((1,1,1), (2,1,1)), (1,1), (1,1),
                                       base.query_ids, base.design_id))
        with self.assertRaises(ValueError):
            ScalarFrontier(system_for([1,2], [1,0], name='zero_local'))
        with self.assertRaises(ValueError):
            ScalarFrontier(system_for([1,2], [1,1], weights=[1,2], name='unequal'))
        with self.assertRaises(ValueError):
            ScalarFrontier(QuerySystem(((1,1,0,0), (1,0,1,0)), (1,1), (1,1),
                                       base.query_ids, base.design_id))
        frontier = ScalarFrontier(base)
        with self.assertRaises(ValueError):
            frontier.report_score((0,1), F(0), query_ids=tuple(reversed(base.query_ids)))
        with self.assertRaises(ValueError):
            frontier.family_score(family_for(base, [(0,)]), [True, False], F(0),
                                  query_ids=tuple(reversed(base.query_ids)))
        with self.assertRaises(ValueError):
            frontier.family_score(family_for(base, [(0,)]), ['true', False], F(0),
                                  query_ids=base.query_ids)


if __name__ == '__main__':
    unittest.main()
