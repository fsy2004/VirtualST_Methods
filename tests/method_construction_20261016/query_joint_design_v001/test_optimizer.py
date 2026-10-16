"""Constructed algebra/certificate checks for the NEW joint design solver."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_joint_design_v001.population import compile_joint_population
from virtualst.method_construction_20261016.query_joint_design_v001.optimizer import (
    JointOptions,JointSolution,RiskEngine,compile_reference,prepare_scenarios,
    optimize_joint_design,validate_joint_solution,save_joint_solution,load_joint_solution)


def population(xy):
    xy=np.asarray(xy,dtype=np.int64)
    base=compile_geometry(tuple(f'{x}x{y}' for x,y in xy),xy,
        query_id='invented:tile:0,0',source_group='invented_source',geometry_input_id='invented_H')
    return compile_joint_population(base)


def matching():
    return population([(0,0),(1,0),(3,0),(3,1),(0,2),(1,2),(2,3),(3,3)])


class JointOptimizerChecks(unittest.TestCase):
    def test_risk_and_gradient_match_direct_finite_formula_and_finite_differences(self):
        pop=matching();q=compile_reference(pop)
        rng=np.random.default_rng(10);A=rng.normal(size=(4,4));M=A@A.T
        engine=RiskEngine(pop,[M],[1.]);risk,gradient=engine.evaluate(q)
        value=sum(float(q[pop.offsets[s]:pop.offsets[s+1]] @ M[np.ix_(js,js)] @ q[pop.offsets[s]:pop.offsets[s+1]])/
                  float(q[pop.offsets[s]:pop.offsets[s+1]].sum()) for s,js in enumerate(pop.edge_lists))-float(pop.edge_mass@M@pop.edge_mass)
        self.assertAlmostEqual(risk[0],value,places=12)
        for i in (0,5,20,pop.n_variables-1):
            epsilon=1e-7;delta=np.zeros(pop.n_variables);delta[i]=epsilon
            finite=(engine.evaluate(q+delta,gradient=False)[0]-engine.evaluate(q-delta,gradient=False)[0])/(2*epsilon)
            self.assertAlmostEqual(gradient[0,i],finite,places=7)

    def test_four_edge_correlation_certificate_brackets_independent_exact_optimum(self):
        pop=matching();self.assertEqual(pop.n_edges,4)
        v=np.array([1.,1.,-1.,-1.]);M=np.outer(v,v);ref=compile_reference(pop)
        scenario,names,_=prepare_scenarios(pop,{'source':M},ref,JointOptions())
        engine=RiskEngine(pop,*scenario)
        # Independent lower bound: exploration forces probability .04 on
        # single-edge states and .003333... on the two same-sign pairs.
        # Every remaining state observes at most2 edges, hence isotropic
        # contrast risk >=.04*1+.96*.5-.25=.27. Balanced opposite-sign
        # pairs attain BOTH minima, source risk .75*(.04+1/300)+.01*.27.
        exact=np.max(np.array([.75*(.04+1/300)+.01*.27,.27])/scenario[1])
        z=np.zeros(pop.n_variables)
        for pair in ((0,2),(1,3)):
            S=set(pop.edge_ids[pair[0]])|set(pop.edge_ids[pair[1]])
            s=next(i for i,x in enumerate(pop.endpoint_sets) if set(x)==S)
            for e in pair:
                idx=np.flatnonzero((pop.state_indices==s)&(pop.edge_indices==e))[0];z[idx]=.25
        candidate=pop.lift_reference(z,.05)
        self.assertAlmostEqual(float(engine.evaluate(candidate,gradient=False).max()),float(exact),places=12)
        law=optimize_joint_design(pop,{'source':M});cert=law.certificate
        validate_joint_solution(pop,law)
        self.assertLess(cert['upper_bound'],1.)
        self.assertLessEqual(cert['lower_bound'],exact+1e-10)
        self.assertGreaterEqual(cert['upper_bound'],exact-1e-10)
        self.assertAlmostEqual(cert['optimality_gap'],cert['upper_bound']-cert['lower_bound'])
        self.assertGreaterEqual(cert['optimality_gap']+1e-10,cert['upper_bound']-exact)

    def test_saved_law_is_design_unbiased_and_observes_only_its_edges(self):
        pop=matching();v=np.array([1.,1.,-1.,-1.]);law=optimize_joint_design(pop,{'source':np.outer(v,v)})
        t=np.array([3.,8.,1.,5.]);pred=[]
        for s,edges in enumerate(pop.edge_lists):
            sl=slice(pop.offsets[s],pop.offsets[s+1]);pred.append(law.a[sl]@t[list(edges)])
        self.assertAlmostEqual(float(law.p@pred),float(t.mean()),places=12)
        self.assertTrue(np.all(law.q>=.05*pop.reference_q-1e-14))
        with self.assertRaises(ValueError):law.q.setflags(write=True)
        with self.assertRaises(TypeError):law.certificate['status']='altered'

    def test_zero_and_common_mode_moments_return_reference_without_orientation(self):
        pop=matching();ref=compile_reference(pop)
        for M in (np.zeros((4,4)),np.ones((4,4)),np.full((4,4),1e-310)):
            law=optimize_joint_design(pop,{'source':M})
            np.testing.assert_array_equal(law.q,ref)
            self.assertEqual(law.certificate['status'],'ZERO_MOMENT_REFERENCE')
            self.assertEqual(law.certificate['accepted_iterations'],0)
            self.assertEqual(tuple(law.certificate['zero_moment_names']),('source',))

    def test_tiny_nonzero_shape_is_not_underflowed(self):
        pop=matching();v=np.array([1.,1.,-1.,-1.]);a=np.outer(v,v)
        qref=compile_reference(pop)
        normal,_,_=prepare_scenarios(pop,{'s':a},qref,JointOptions())
        tiny,_,zero=prepare_scenarios(pop,{'s':a*1e-310},qref,JointOptions())
        self.assertFalse(zero)
        np.testing.assert_allclose(normal[0],tiny[0],rtol=1e-13,atol=1e-13)

    def test_cap_keeps_explicit_feasible_reference_without_false_convergence(self):
        pop=matching();v=np.array([1.,1.,-1.,-1.]);law=optimize_joint_design(pop,{'s':np.outer(v,v)},options=JointOptions(max_iterations=0))
        np.testing.assert_array_equal(law.q,compile_reference(pop))
        self.assertEqual(law.certificate['status'],'ITERATION_CAP_UNRESOLVED')
        self.assertEqual(law.certificate['accepted_iterations'],0)
        self.assertGreater(law.certificate['optimality_gap'],1e-3)

    def test_census_uses_fixed_known_query_without_moment_optimizer(self):
        pop=population([(0,0),(1,0),(1,1),(0,1)])
        law=optimize_joint_design(pop,{})
        self.assertEqual(law.certificate['status'],'CENSUS_KNOWN_QUERY')
        self.assertEqual(law.certificate['upper_bound'],0.)
        np.testing.assert_allclose(law.a,pop.edge_mass,atol=1e-15)

    def test_indefinite_or_wrong_moment_shape_is_rejected_without_matrix_repair(self):
        pop=matching();ref=compile_reference(pop)
        for matrix in (-np.eye(4),np.eye(3),np.full((4,4),np.nan),np.eye(4).astype(complex)+1j):
            with self.assertRaises(ValueError):prepare_scenarios(pop,{'bad':matrix},ref,JointOptions())
            fallback=optimize_joint_design(pop,{'bad':matrix})
            self.assertEqual(fallback.certificate['status'],'REFERENCE_ON_CONSTRUCTION_FAILURE')
            self.assertIsNone(fallback.certificate['upper_bound'])
            np.testing.assert_array_equal(fallback.q,ref)

    def test_full_grid_sparse_blocks_keep_declared_finite_time_receipt(self):
        pop=population([(x,y) for y in range(4) for x in range(4)])
        law=optimize_joint_design(pop,{'s':np.eye(24)},options=JointOptions(max_iterations=2))
        self.assertEqual(pop.n_variables,2184);validate_joint_solution(pop,law)
        self.assertLessEqual(law.certificate['accepted_iterations'],2)
        self.assertTrue(np.isfinite(law.certificate['lower_bound']))

    def test_no_pickle_roundtrip_and_tamper_are_detected(self):
        pop=matching();law=optimize_joint_design(pop,{},moment_identities={'fit_source':'explicit_toy_identity'})
        directory=Path('work/research_hub_20261016/joint_optimizer_v001');directory.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            stem=Path(temp)/'law';meta,arrays=save_joint_solution(pop,law,stem)
            loaded=load_joint_solution(pop,stem)
            self.assertEqual(loaded.fingerprint,law.fingerprint);np.testing.assert_array_equal(loaded.q,law.q)
            with self.assertRaises(FileExistsError):save_joint_solution(pop,law,stem)
            data=json.loads(meta.read_text());data['query_id']='other';meta.write_text(json.dumps(data))
            with self.assertRaises(ValueError):load_joint_solution(pop,stem)


if __name__=='__main__':unittest.main()
