"""Exact finite decision fixtures, not validation on spatial transcriptomics."""
from fractions import Fraction as F
from itertools import combinations, product
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n3_semantic_budget import (SemanticBudget, SemanticCandidate, SemanticGeometry,
    SharedReferenceGeometryHead, calibrate_semantic_budget, minimum_flip_energy,
    select_semantic_reports, semantic_error_score, shared_reference_probit_nll,
    semantic_marginal_score, marginal_flip_energy, full_residual_score)


def active_set_reference(m, d, s, sr, indices):
    """Independent exponential active-set solution for tiny convex subset problems."""
    best = None
    for flags in product((False, True), repeat=len(indices)):
        active = [i for i, flag in zip(indices, flags) if flag]
        a = 1 / sr**2 + sum(1 / s[i]**2 for i in active)
        b = sum(m[i] * d[i] / s[i]**2 for i in active)
        t = b / a
        if all((m[i] - d[i] * t >= 0) if flag else (m[i] - d[i] * t <= 0)
               for i, flag in zip(indices, flags)):
            value = t*t / sr**2 + sum(max(m[i]-d[i]*t, F(0))**2 / s[i]**2 for i in indices)
            best = value if best is None else min(best, value)
    if best is None:
        raise AssertionError("No active set minimizer")
    return best


class ExactSemanticTests(unittest.TestCase):
    def test_single_atom_shared_reference_cost_and_subset_monotonicity(self):
        m, d, s = [1., 2., 3.], [1, 1, -1], [1., 1., 1.]
        one = semantic_error_score(m, d, s, 1., [True, False, False])
        more = semantic_error_score(m, d, s, 1., [True, True, False])
        all_bad = semantic_error_score(m, d, s, 1., [True]*3)
        self.assertEqual(one, F(1, 2))
        self.assertLessEqual(one, more)
        self.assertLessEqual(more, all_bad)
        self.assertEqual(semantic_error_score(m, d, s, 1., [False]*3), 0)

    def test_exact_oracle_matches_independent_subset_active_set_enumeration(self):
        m, d, s, sr = [F(1), F(2), F(3,2), F(2,3)], [1,-1,1,-1], [F(1),F(2),F(1,2),F(3,2)], F(3,2)
        for k in range(1, 5):
            expected = min(active_set_reference(m,d,s,sr,idx) for idx in combinations(range(4),k))
            actual = minimum_flip_energy(m,d,s,sr,k=k,atom_areas=[1]*4)
            self.assertEqual(actual.energy, expected)
            self.assertEqual(len(actual.witness_indices), k)
            self.assertEqual(actual.arithmetic, "exact_rational")

    def test_same_marginal_uncertainty_can_have_different_joint_tail(self):
        same = minimum_flip_energy([1,1],[1,1],[1,1],1,k=2,atom_areas=[1,1])
        opposite = minimum_flip_energy([1,1],[1,-1],[1,1],1,k=2,atom_areas=[1,1])
        self.assertEqual(same.energy, F(2,3))
        self.assertEqual(opposite.energy, F(2))
        for signs in ([1,1],[1,-1]):
            self.assertEqual(minimum_flip_energy([1,1],signs,[1,1],1,k=1,atom_areas=[1,1]).energy,F(1,2))

    def test_semantics_ignore_large_point_error_that_preserves_correct_direction(self):
        # pred Delta=(10,10), tau=1, measured=(100,100) => empty error mask.
        self.assertEqual(semantic_error_score([9,9],[1,1],[1,1],1,[False,False]),0)
        self.assertGreater(semantic_error_score([9,9],[1,1],[1,1],1,[True,False]),0)

    def test_unknown_ids_insufficient_patients_and_exact_quantile_ties(self):
        args = dict(fixed_before_calibration=True, patients_exchangeable=True, calibration_disjoint=True)
        small = calibrate_semantic_budget([F(0)]*8,[f"P{i}" for i in range(8)],F(1,10),**args)
        self.assertTrue(math.isinf(small.q))
        enough = calibrate_semantic_budget([F(1,2)]*9,[f"P{i}" for i in range(9)],F(1,10),**args)
        self.assertEqual(enough.q,F(1,2))
        for ids in (["P1","P1"],["P1","unknown"],["P1","donor_unknown"]):
            with self.assertRaises(ValueError):
                calibrate_semantic_budget([F(0),F(0)],ids,.1,**args)
        with self.assertRaises(ValueError):
            calibrate_semantic_budget([F(0)],['P1'],.1,**{**args,'fixed_before_calibration':False})
        with self.assertRaises(ValueError):
            calibrate_semantic_budget([F(0)],['P1'],.1,**args,score_family='not-a-score')

    def test_scalar_id_container_and_shared_unknown_tokens_cannot_forge_patients(self):
        args=dict(fixed_before_calibration=True,patients_exchangeable=True,calibration_disjoint=True)
        for ids in ('ABCDEFGHI',b'ABCDEFGHI'):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                calibrate_semantic_budget([F(0)]*9,ids,F(1,10),**args)
        for token in ('N/A','UNK','unresolved','not_audited'):
            with self.subTest(token=token),self.assertRaises(ValueError):
                calibrate_semantic_budget([F(0)],[token],F(1,10),**args)
        with self.assertRaises(ValueError):
            select_semantic_reports(self.geometry(),[SemanticCandidate('A',('a',))],'A',self.budget(F(0)),eta=0.)

    def geometry(self):
        return SemanticGeometry(('a','b'),(1.,1.),(1,1),(1.,1.),1.,(1.,1.))

    def budget(self, q):
        return SemanticBudget(q=q,n_patients=9,alpha=F(1,10),assumptions=('fixture_only',))

    def test_strict_boundary_and_infinity_never_certify(self):
        candidates=[SemanticCandidate('A',('a',))]
        equal=select_semantic_reports(self.geometry(),candidates,('A',),self.budget(F(1,2)),eta=0.)
        below=select_semantic_reports(self.geometry(),candidates,('A',),self.budget(F(1,2)-F(1,10**30)),eta=0.)
        infinite=select_semantic_reports(self.geometry(),candidates,('A',),self.budget(math.inf),eta=0.)
        self.assertEqual(equal.selected_candidate_ids,())
        self.assertEqual(below.selected_candidate_ids,('A',))
        self.assertEqual(infinite.atom_ids,())

    def test_compression_preserves_atoms_and_rejects_overlapping_reports(self):
        candidates=[SemanticCandidate('AB',('a','b')),SemanticCandidate('A',('a',))]
        r=select_semantic_reports(self.geometry(),candidates,('AB','A'),self.budget(F(0)),eta=0.)
        self.assertEqual(r.selected_candidate_ids,('AB',))
        self.assertEqual(r.atom_ids,('a','b'))
        self.assertEqual(r.rejections['A'],'overlap_with_selected_atoms')
        self.assertEqual(r.atom_directions,(1,1))

    def test_domain_and_precision_guards(self):
        with self.assertRaises(ValueError):
            minimum_flip_energy([1,1],[1,1],[1,1],1,k=1,atom_areas=[1,2])
        with self.assertRaises(ValueError):
            minimum_flip_energy([1]*25,[1]*25,[1]*25,1,k=1,atom_areas=[1]*25)
        for bad in ([float('nan')],[0.],[-1.]):
            with self.assertRaises(ValueError):semantic_error_score(bad,[1],[1],1,[True])
        with self.assertRaises(ValueError):semantic_error_score([1],[1],[0],1,[True])

    def test_marginal_direct_scores_have_matching_order_statistic_oracles(self):
        args=([1,2,3],[1,1,1],[1,1,1],1)
        self.assertEqual(semantic_marginal_score(*args,[True,True,False],mode='max'),F(2))
        self.assertEqual(semantic_marginal_score(*args,[True,True,False],mode='sum'),F(5,2))
        self.assertEqual(marginal_flip_energy(*args,k=2,atom_areas=[1]*3,mode='max'),F(2))
        self.assertEqual(marginal_flip_energy(*args,k=2,atom_areas=[1]*3,mode='sum'),F(5,2))
        for family in ('marginal_max','marginal_sum'):
            budget=SemanticBudget(q=F(0),n_patients=9,alpha=F(1,10),assumptions=('fixture',),score_family=family)
            r=select_semantic_reports(self.geometry(),[SemanticCandidate('AB',('a','b'))],('AB',),budget,eta=0.)
            self.assertEqual(r.score_family,family)
            self.assertEqual(r.atom_ids,('a','b'))

    def test_full_residual_energy_can_waste_budget_on_still_correct_atoms(self):
        # margin=9; true contrast errors (+90,+90) do not invalidate either claim.
        residual=full_residual_score([90,90],[1,1],1)
        semantic=semantic_error_score([9,9],[1,1],[1,1],1,[False,False])
        self.assertGreater(residual,semantic)
        for errors in ([-10,90],[-10,-10]):
            mask=[v<=-9 for v in errors]
            self.assertGreaterEqual(full_residual_score(errors,[1,1],1),
                                    semantic_error_score([9,9],[1,1],[1,1],1,mask))


class GeometryLearningTests(unittest.TestCase):
    def test_head_uses_features_only_positive_scales_and_receives_gradients(self):
        torch.manual_seed(4)
        head=SharedReferenceGeometryHead(in_features=3,hidden_dim=5).double()
        out=head(torch.randn(3,3,dtype=torch.double),torch.randn(2,3,dtype=torch.double),
                 torch.tensor([.5,.5],dtype=torch.double))
        self.assertTrue(torch.all(out['atom_scales']>0))
        self.assertGreater(out['reference_scale'].item(),0)
        loss=shared_reference_probit_nll(torch.tensor([1.,2.,1.],dtype=torch.double),
            torch.tensor([1.,1.,-1.],dtype=torch.double),out['atom_scales'],out['reference_scale'],
            torch.tensor([True,False,True]),quadrature_points=12)
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_joint_probit_likelihood_is_permutation_invariant(self):
        m=torch.tensor([.4,.8,1.2],dtype=torch.double)
        d=torch.tensor([1.,-1.,1.],dtype=torch.double)
        s=torch.tensor([.8,.9,1.],dtype=torch.double,requires_grad=True)
        r=torch.tensor(.5,dtype=torch.double,requires_grad=True)
        b=torch.tensor([True,False,False]); perm=torch.tensor([2,0,1])
        a=shared_reference_probit_nll(m,d,s,r,b)
        v=shared_reference_probit_nll(m[perm],d[perm],s[perm],r,b[perm])
        self.assertAlmostEqual(a.item(),v.item(),places=12)
        self.assertTrue(torch.autograd.gradcheck(lambda ss,rr: shared_reference_probit_nll(m,d,ss,rr,b),
                                                (s,r),eps=1e-6,atol=1e-4))

    def test_geometry_training_cannot_update_the_frozen_selection_margins(self):
        with self.assertRaises(ValueError):
            shared_reference_probit_nll(torch.tensor([1.],requires_grad=True),torch.ones(1),
                                        torch.ones(1),torch.tensor(1.),torch.tensor([True]))


if __name__=='__main__':unittest.main()
