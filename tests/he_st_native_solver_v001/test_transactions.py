"""Fixed literal primitive tests, without a learner/trajectory or biological input."""
import dataclasses
import math
import unittest
import numpy as np

from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_native_solver_v001 import (
    HeadState,HeadProblem,SolverBudget,WorkLedger,profile_bias,pcg,armijo_step,solve_head,
)


PRIMITIVE_LEDGERS=[]
REFERENCE_WORK={"dense_linear_solves":0,"neural_backwards":0,"learner_invocations":0}


def ledger():
    value=WorkLedger(); PRIMITIVE_LEDGERS.append(value); return value


def scalar(y=8.,b=math.log(3.),ridge=0.,ref=0.,missing=False):
    q=HeadState([b],[[0.]],[[0.]])
    p=HeadProblem([[1.]],SupportOperator.from_dense([[1.]]),[[float("nan") if missing else y]],
                  np.array([[not missing]]),[1.],2.,.1,ridge_alpha=ridge,
                  reference=HeadState([ref],[[0.]],[[0.]]))
    return p,q


def mixed():
    h=np.array([[.3,1.],[-.5,1.],[.8,1.]])
    q=HeadState([.2,.6],[[.1,-.2],[.3,.05]],[[.1,-.2,.4],[-.3,.3,.2]])
    p=HeadProblem(h,SupportOperator.from_dense([[1.,.5,0.],[0.,.75,1.25],[.2,0.,.8]]),
                  [[4.,0.,1.],[0.,float("nan"),2.],[float("nan")]*3],
                  np.array([[1,1,1],[1,0,1],[0,0,0]],dtype=bool),[.5,1.5,1.],2.,.03,
                  ridge_alpha=[.02,.04],ridge_W=.01,reference=q)
    return p,q


class TransactionChecks(unittest.TestCase):
    def test_existing_bias_root_closed_scalar(self):
        p,q=scalar(); l=ledger(); out=profile_bias(p,q,budget=SolverBudget(),ledger=l)
        self.assertEqual(out.status,"ROOT_TOLERANCE_REACHED"); self.assertTrue(out.accepted)
        self.assertAlmostEqual(out.state.alpha[-1],math.log(8.),places=10)
        self.assertLess(out.objective,p.evaluate(q).objective)
        np.testing.assert_array_equal(q.alpha,[math.log(3.)])
        self.assertGreater(out.ledger["root_iterations"],0)

    def test_bias_actual_ridge_reference_partial_mask(self):
        p,q=mixed(); out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        e=p.evaluate(out.state); r=np.broadcast_to(p.ridge_alpha,q.alpha.shape)[-1]
        expected=np.sum(p.weights*p.kappa*(e.t-e.n)/(p.kappa+e.t))+2*r*(out.state.alpha[-1]-p.reference.alpha[-1])
        self.assertLess(abs(expected),2e-9)
        np.testing.assert_array_equal(out.state.alpha[:-1],q.alpha[:-1])
        np.testing.assert_array_equal(out.state.W,q.W); np.testing.assert_array_equal(out.state.eta,q.eta)

    def test_zero_count_boundary_is_not_a_root(self):
        p,q=scalar(y=0); out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"SCALE_BOUNDARY_NO_FINITE_ROOT"); self.assertIs(out.state,q)
        self.assertNotIn("root_evaluations",out.ledger)

    def test_absent_data_unidentified(self):
        p,q=scalar(missing=True); out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"SCALE_UNIDENTIFIED"); self.assertIs(out.state,q)

    def test_absent_data_actual_ridge_has_anchor_root(self):
        p,q=scalar(missing=True,ridge=.4,ref=-.7)
        out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"ROOT_TOLERANCE_REACHED")
        self.assertAlmostEqual(out.state.alpha[-1],-.7,places=12)

    def test_allzero_with_ridge_has_finite_root(self):
        p,q=scalar(y=0,ridge=.4,ref=-.7)
        out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"ROOT_TOLERANCE_REACHED")
        self.assertLess(abs(p.gradient(out.state).alpha[-1]),1e-9)

    def test_root_budget_and_deadline_keep_state(self):
        p,q=scalar()
        out=profile_bias(p,q,budget=SolverBudget(max_root_evaluations=1),ledger=ledger())
        self.assertEqual(out.status,"ROOT_BUDGET"); self.assertIs(out.state,q)
        self.assertEqual(out.ledger["root_evaluations"],1)
        out=profile_bias(p,q,budget=SolverBudget(time_limit_seconds=0.),ledger=ledger())
        self.assertEqual(out.status,"TIME_LIMIT"); self.assertEqual(out.history[-1]["status"],"TIME_LIMIT")
        self.assertIs(out.state,q)

    def test_unrepresentable_root_candidate_is_rejected(self):
        p,q=scalar(missing=True,ridge=.4,ref=-1000.)
        out=profile_bias(p,q,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"NONFINITE"); self.assertIs(out.state,q)

    def test_pcg_against_independent_dense_solve_and_residual(self):
        a=np.array([[3.,.2,.1],[.2,2.,-.3],[.1,-.3,1.5]])
        g=np.array([.4,-.6,.8]); l=ledger()
        out=pcg(lambda v:a@v,g,scale=np.diag(a),budget=SolverBudget(cg_rtol=1e-12),ledger=l)
        REFERENCE_WORK["dense_linear_solves"]+=1
        expected=np.linalg.solve(a,-g)
        np.testing.assert_allclose(out.direction,expected,atol=1e-13,rtol=1e-12)
        self.assertEqual(out.status,"CG_TOLERANCE_REACHED"); self.assertLess(out.descent_inner_product,0.)
        self.assertEqual(out.ledger["cg_matvecs"],out.iterations+1)
        self.assertEqual(out.ledger["explicit_residual_matvecs"],1)

    def test_pcg_cap_indefinite_and_deadline(self):
        g=np.array([.4,-.6]); a=np.array([[2.,.1],[.1,1.]])
        out=pcg(lambda v:a@v,g,scale=np.ones(2),budget=SolverBudget(max_cg_iterations=0),ledger=ledger())
        self.assertEqual(out.status,"MAX_CG"); self.assertEqual(out.iterations,0)
        self.assertGreater(out.explicit_residual,0.)
        out=pcg(lambda v:-v,g,scale=np.ones(2),budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"LINEAR_NOT_POSITIVE")
        out=pcg(lambda v:a@v,g,scale=np.ones(2),budget=SolverBudget(time_limit_seconds=0),ledger=ledger())
        self.assertEqual(out.status,"TIME_LIMIT")

    def test_masked_normal_operator_and_pcg_against_dense(self):
        p,q=mixed(); e=p.evaluate(q); size=q.pack().size; scale=np.linspace(.8,1.4,size)
        dense=np.column_stack([p.normal_action(q,q.with_vector(row),tau=.3,scale=scale,evaluation=e).pack()
                               for row in np.eye(size)])
        np.testing.assert_allclose(dense,dense.T,atol=2e-15,rtol=2e-14)
        self.assertGreater(np.linalg.eigvalsh(dense).min(),0.)
        g=p.gradient(q,e).pack()
        out=pcg(lambda v:p.normal_action(q,q.with_vector(v),tau=.3,scale=scale,evaluation=e).pack(),
                g,scale=scale,budget=SolverBudget(cg_rtol=1e-11),ledger=ledger())
        REFERENCE_WORK["dense_linear_solves"]+=1
        np.testing.assert_allclose(out.direction,np.linalg.solve(dense,-g),rtol=1e-9,atol=1e-11)
        self.assertEqual(out.status,"CG_TOLERANCE_REACHED")

    def test_armijo_full_objective_accepts_and_preserves_exact_state(self):
        p,q=mixed(); e=p.evaluate(q); d=q.with_vector(-p.gradient(q,e).pack())
        out=armijo_step(p,q,d,budget=SolverBudget(initial_step=.01),ledger=ledger())
        self.assertTrue(out.accepted); self.assertLess(out.objective,e.objective)
        self.assertEqual(out.state.alpha.dtype,np.float64)
        self.assertEqual(out.evaluation.state_identity,out.state.identity)
        self.assertEqual(out.objective,p.evaluate(out.state).objective)

    def test_rejected_trials_restore_state_and_distinguish_timeout(self):
        p,q=mixed(); g=p.gradient(q); d=q.with_vector(-g.pack())
        out=armijo_step(p,q,d,budget=SolverBudget(initial_step=1e300,max_line_trials=2),ledger=ledger())
        self.assertEqual(out.status,"STALLED_LINE_SEARCH"); self.assertIs(out.state,q)
        self.assertEqual(out.ledger["armijo_trials"],2); self.assertEqual(out.ledger["rejected_armijo_trials"],2)
        out=armijo_step(p,q,d,budget=SolverBudget(time_limit_seconds=0.),ledger=ledger())
        self.assertEqual(out.status,"TIME_LIMIT"); self.assertIs(out.state,q)
        self.assertEqual(out.history[-1]["status"],"TIME_LIMIT")
        out=armijo_step(p,q,g,budget=SolverBudget(),ledger=ledger())
        self.assertEqual(out.status,"LINEAR_NOT_DESCENT"); self.assertIs(out.state,q)

    def test_deadline_after_bias_keeps_latest_accepted_bias(self):
        p,q=scalar(); l=ledger()
        def clock(): return 100. if l.counts.get("accepted_bias_updates",0) else 0.
        out=solve_head(p,q,budget=SolverBudget(time_limit_seconds=1),ledger=l,clock=clock)
        self.assertEqual(out.status,"TIME_LIMIT"); self.assertTrue(out.accepted)
        self.assertAlmostEqual(out.state.alpha[-1],math.log(8.),places=10)
        self.assertEqual(out.evaluation.state_identity,out.state.identity)

    def test_cg_failure_rolls_back_damping_and_state(self):
        p,q=mixed()
        out=solve_head(p,q,budget=SolverBudget(max_cg_iterations=0,max_damping_attempts=2),
                       calibrate_bias=False,ledger=ledger())
        self.assertEqual(out.status,"LINEAR_SOLVE_FAILED"); self.assertIs(out.state,q)
        self.assertEqual(out.damping,.1); self.assertEqual(out.ledger["damping_attempts"],2)
        self.assertEqual(out.ledger["explicit_residual_matvecs"],2)

    def test_one_head_primitive_is_bounded_with_full_score_acceptance(self):
        p,q=mixed()
        out=solve_head(p,q,budget=SolverBudget(max_head_steps=1),calibrate_bias=False,ledger=ledger())
        self.assertEqual(out.status,"MAX_HEAD"); self.assertTrue(out.accepted)
        self.assertLess(out.objective,p.evaluate(q).objective)
        self.assertEqual(out.ledger["accepted_head_updates"],1)
        self.assertEqual(out.objective,p.evaluate(out.state).objective)

    def test_workspace_cache_and_budget_guards(self):
        p,q=mixed(); e=p.evaluate(q)
        with self.assertRaises(ValueError): p.gradient(q.add(q,.1),e)
        p2,_=mixed()
        with self.assertRaises(ValueError): p2.gradient(q,e)
        with self.assertRaises(ValueError): dataclasses.replace(SolverBudget(),max_cg_iterations=-1)
        with self.assertRaises(ValueError): dataclasses.replace(SolverBudget(),initial_tau=0.)
        with self.assertRaises(ValueError):
            HeadProblem(p.h,p.A,p.Y,p.M,p.weights,p.kappa,p.beta,max_array_bytes=1).evaluate(q)


if __name__=="__main__": unittest.main(verbosity=2)
