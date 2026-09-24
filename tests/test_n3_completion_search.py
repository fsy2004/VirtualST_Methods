"""Exact safety, strict weighting, full geometry and interrupted coverage checks."""
from fractions import Fraction as F
from itertools import product, combinations
import math
import unittest
from dataclasses import replace

from src.n3_joint_field import QuerySystem
from src.n3_field_oracle import exact_report, exact_attack
from src.n3_completion_search import CompletionSearch, required_mass


def system(B, margins=None, weights=None):
    n = len(B)
    return QuerySystem(tuple(map(tuple, B)), tuple(margins or [1]*n), tuple(weights or [1]*n),
                       tuple('q'+str(i) for i in range(n)), 'b'*64)


class CompletionTests(unittest.TestCase):
    def test_diagonal_inequality_also_granted_to_baseline(self):
        s = system([[2,0,0],[0,1,0],[0,0,1]])
        for mode in (False, True):
            solver = CompletionSearch(s, mode)
            result = solver.report(range(3), F(2,3), F(9,4))
            self.assertEqual(result['lower'], F(9,4))
            self.assertEqual(result['upper'], F(9,4))
            self.assertFalse(result['released'])

    def test_every_small_node_bound_covers_every_completion(self):
        for s in (system([[1,0],[F(3,5),F(4,5)],[-1,0]]),
                  system([[1,1],[1,-1],[0,0]], [1,-1,0], [F(1,2),F(3,2),1])):
            solver = CompletionSearch(s, True)
            threshold = F(1,3)*sum(s.weights)
            target = required_mass(s.weights, threshold)
            for allocation in product(range(3), repeat=3):
                forced = tuple(i for i,a in enumerate(allocation) if a==1)
                remaining = tuple(i for i,a in enumerate(allocation) if a==2)
                lb, _ = solver._node_bound(forced, remaining, target)
                truth = math.inf
                for size in range(len(remaining)+1):
                    for additional in combinations(remaining,size):
                        selected = forced+additional
                        if sum(s.weights[i] for i in selected)>threshold:
                            truth = min(truth,exact_attack(s.B,s.margins,selected).energy)
                self.assertLessEqual(lb,truth)
                # Every feasible ancestor dual is transported without solving
                # the child first; mandatory newly forced rows must be kept.
                for count in range(len(forced)+1):
                    for ancestor in combinations(forced,count):
                        parent=solver.qp.attack(ancestor)
                        if parent.lower != math.inf:
                            transported,_=solver._node_bound(forced,remaining,target,parent,incumbent=F(0))
                            self.assertLessEqual(transported,truth)

    def test_correlated_original_geometry_and_interruption(self):
        s=system([[1,0],[F(3,5),F(4,5)]])
        truth=exact_report(s.B,s.margins,s.weights,F(1,2),range(2)).energy
        self.assertEqual(truth,F(5,4))
        for budget in (0,1,2,4096):
            result=CompletionSearch(s,True).report(range(2),F(1,2),F(3,2),budget)
            self.assertLessEqual(result['lower'],truth)
            self.assertGreaterEqual(result['upper'],truth)
            self.assertFalse(result['released'])
        self.assertEqual(result['lower'],truth)
        self.assertEqual(result['upper'],truth)

    def test_antipodal_zero_rows_and_strict_unequal_weights(self):
        cases=[system([[1],[-1]]),system([[0],[0]],[1,0],[2,1]),
               system([[2,0],[1,1],[0,1]],[1,1,-1],[F(1,3),F(2,3),1])]
        for s in cases:
            eta=F(1,2)
            truth=exact_report(s.B,s.margins,s.weights,eta,range(len(s.B))).energy
            for mode in (False,True):
                result=CompletionSearch(s,mode).report(range(len(s.B)),eta,0)
                self.assertLessEqual(result['lower'],truth)
                self.assertGreaterEqual(result['upper'],truth)
                self.assertTrue(result['complete'])
        self.assertEqual(CompletionSearch(cases[0],True).report([0,1],F(1,2))['lower'],math.inf)

    def test_frozen_geometry_and_empty_report_guards(self):
        solver=CompletionSearch(system([[1,0],[0,1]]),True)
        self.assertFalse(solver.report([],F(1,2))['released'])
        solver.system=replace(solver.system,margins=(F(2),F(1)))
        with self.assertRaises(ValueError):solver.report([0,1],F(1,2))


if __name__=='__main__':
    unittest.main()
