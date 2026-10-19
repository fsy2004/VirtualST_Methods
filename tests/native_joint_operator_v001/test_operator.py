"""NEW unexecuted operator contracts; no scientific inputs or new backbone."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from joint_fixture import cases_three_patients
from virtualst.native_relation_v002.preprocessing import fit_preprocessing, align_case
from virtualst.native_joint_operator_v001.contracts import (
    JointOperatorConfig, NativeTrainingCase, identity, tensor_identity,
)
from virtualst.native_joint_operator_v001.moments import (
    ContrastMoments, compile_contrast_moments, contrast_vjp, reference_vjp,
)
from virtualst.native_joint_operator_v001.operator import solve_joint, joint_adjoint
import virtualst.native_joint_operator_v001.operator as operator_engine


DTYPE=torch.float64


def config(): return JointOperatorConfig(width=8,heads=2,probe_width=1,code_width=4,
                                         operator_ridge=.1,operator_pooling=1.)


def moments(gram,cross,n=None):
    p,g,d=cross.shape
    if n is None: n=torch.full((p,g),4,dtype=torch.int64)
    return ContrastMoments(gram,cross,torch.zeros((p,g,d),dtype=DTYPE),
        torch.zeros((p,g),dtype=DTYPE),n,tuple("p"+str(i) for i in range(p)),
        tuple("g"+str(i) for i in range(g)),"0"*64,
        dict(schema="constructed_array_only_no_fitting_ancestry",costs={}))


def dense_solution(gram,cross,indices,ridge,pooling):
    """Independent full block-SPD normal equations, not Schur elimination."""
    p=len(indices); g,d=cross.shape[1:]
    eye=torch.eye(d,dtype=DTYPE); result=[]
    for gene in range(g):
        H=torch.zeros(((p+1)*d,(p+1)*d),dtype=DTYPE)
        rhs=torch.zeros(((p+1)*d,),dtype=DTYPE)
        H[:d,:d]=(ridge+pooling)*eye
        for local,original in enumerate(indices):
            slot=slice((local+1)*d,(local+2)*d)
            H[:d,slot]=-pooling*eye/p; H[slot,:d]=-pooling*eye/p
            H[slot,slot]=(gram[original,gene]+pooling*eye)/p
            rhs[slot]=cross[original,gene]/p
        result.append(torch.linalg.solve(H,rhs).reshape(p+1,d))
    return torch.stack(result)


class ProbeOnly(nn.Module):
    """A tensor probe seam; reuses old invented H objects without any backbone."""
    def __init__(self,cases):
        super().__init__()
        self.preprocessing=fit_preprocessing(cases,panel_size=4)
        self.gene_ids=self.preprocessing.gene_ids
        self.config=config()
        self.probes=nn.ParameterDict()
        for index,case in enumerate(sorted(cases,key=lambda x:x.case_id)):
            x=torch.arange(case.image.n_supports,dtype=DTYPE)+index/4
            self.probes[case.case_id]=nn.Parameter(torch.stack((x,x.square()/3,(x+.3).sin()),dim=1))
    def probe(self,batch,*,prefix_cache=None):
        if prefix_cache is not None: raise AssertionError("This seam has no cache")
        return self.probes[batch.case_id]
    def _versions(self):
        return tuple((name,id(value),value._version) for name,value in self.named_parameters())
    def prediction_identity(self):
        return identity(dict(preprocessing=self.preprocessing.identity,
            tensors={name:tensor_identity(value) for name,value in self.named_parameters()}))


class JointOperatorTests(unittest.TestCase):
    def test_schur_matches_independent_block_spd_and_owns_outputs(self):
        generator=torch.Generator().manual_seed(204)
        X=torch.randn((3,2,5,3),dtype=DTYPE,generator=generator)
        gram=X.transpose(-1,-2)@X/5
        cross=torch.randn((3,2,3),dtype=DTYPE,generator=generator)
        source=moments(gram,cross); chosen=("p2","p0")
        result=solve_joint(source,chosen,config=config())
        expected=dense_solution(gram,cross,(2,0),.1,1.)
        torch.testing.assert_close(result.beta,expected[:,0],rtol=2e-13,atol=2e-13)
        torch.testing.assert_close(result.local_v,expected[:,1:].transpose(0,1),rtol=2e-13,atol=2e-13)
        external=result.beta; external.fill_(99.)
        self.assertFalse(torch.equal(external,result.beta))
        self.assertFalse(result.report["rigorous_float_certificate"])
        self.assertEqual(result.report["status"],"NUMERICAL_RESIDUAL_ACCEPTED")
        replay=solve_joint(source,chosen,config=config())
        self.assertEqual(replay.identity,result.identity)
        second=solve_joint(source,("p1",),config=config())
        self.assertEqual(second.costs["K_factorizations"],0)
        self.assertEqual(second.costs["local_factor_cache_hits"],1)

    def test_complementary_full_gram_coverage_and_diagonal_descriptor_alias(self):
        gram=torch.zeros((2,1,3,3),dtype=DTYPE)
        gram[0,0,0,0]=1; gram[1,0,1,1]=1
        cross=torch.tensor([[[2.,0.,0.]],[[0.,3.,0.]]],dtype=DTYPE)
        beta=solve_joint(moments(gram,cross),("p0","p1"),config=config()).beta
        torch.testing.assert_close(beta[0,:2],torch.tensor([2.,3.],dtype=DTYPE)*5/7,rtol=2e-14,atol=2e-14)
        self.assertFalse(torch.allclose(beta[0,:2],torch.tensor([2.,3.],dtype=DTYPE)*5/11))
        plus=torch.eye(3,dtype=DTYPE); plus[0,1]=plus[1,0]=.5
        minus=plus.clone(); minus[0,1]=minus[1,0]=-.5
        c=torch.tensor([[[3.,0.,0.]]],dtype=DTYPE)
        bp=solve_joint(moments(plus[None,None],c),("p0",),config=config()).beta
        bm=solve_joint(moments(minus[None,None],c),("p0",),config=config()).beta
        self.assertTrue(torch.equal(plus.diag(),minus.diag()))
        self.assertLess(float(bp[0,1]),0); self.assertGreater(float(bm[0,1]),0)
        torch.testing.assert_close(bp[:,0],bm[:,0],rtol=2e-14,atol=2e-14)

    def test_implicit_adjoint_matches_dense_autograd_with_full_input_axis(self):
        generator=torch.Generator().manual_seed(205)
        X=torch.randn((3,2,4,3),dtype=DTYPE,generator=generator)
        gram=(X.transpose(-1,-2)@X/4).requires_grad_()
        cross=torch.randn((3,2,3),dtype=DTYPE,generator=generator,requires_grad=True)
        t=torch.randn((2,3),dtype=DTYPE,generator=generator)
        state=solve_joint(moments(gram.detach(),cross.detach()),("p2","p0"),config=config())
        dg,dc=joint_adjoint(state,t)
        dense=dense_solution(.5*gram+.5*gram.transpose(-1,-2),cross,(2,0),.1,1.)
        expected_g,expected_c=torch.autograd.grad((dense[:,0]*t).sum(),(gram,cross))
        torch.testing.assert_close(dg,expected_g,rtol=4e-12,atol=4e-12)
        torch.testing.assert_close(dc,expected_c,rtol=4e-12,atol=4e-12)
        self.assertTrue(torch.equal(dg[1],torch.zeros_like(dg[1])))
        self.assertTrue(torch.equal(dc[1],torch.zeros_like(dc[1])))
        self.assertEqual(state.adjoint_costs["joint_adjoint_calls"],1)
        state._values["A_cholesky"].add_(.01)
        with self.assertRaisesRegex(ValueError,"stale|mutated"): joint_adjoint(state,t)

    def test_unavailable_and_constant_counts_keep_fixed_patient_denominator(self):
        gram=torch.zeros((2,1,3,3),dtype=DTYPE); gram[0,0]=torch.eye(3,dtype=DTYPE)
        cross=torch.zeros((2,1,3),dtype=DTYPE); cross[0,0,0]=1
        source=moments(gram,cross,torch.tensor([[3],[1]],dtype=torch.int64))
        both=solve_joint(source,("p0","p1"),config=config())
        one=solve_joint(source,("p0",),config=config())
        self.assertLess(float(both.beta[0,0]),float(one.beta[0,0]))
        torch.testing.assert_close(both.local_v[1],both.beta,rtol=0,atol=0)
        gram[1,0]=torch.eye(3,dtype=DTYPE)
        constant=solve_joint(moments(gram,cross),("p0","p1"),config=config())
        self.assertLess(float(constant.beta[0,0]),float(both.beta[0,0]))

    def test_centered_full_gram_vjp_mixed_masks_and_zero_cross_stays_live(self):
        z=torch.tensor([[-1.,.3,0.],[0.,-.2,.4],[1.,.7,-.2]],dtype=DTYPE,requires_grad=True)
        y=torch.tensor([[3.,2.,float("nan")],[1.,2.,7.],[3.,2.,float("nan")]],dtype=DTYPE)
        mask=torch.isfinite(y); grams=[]; crosses=[]; mz=[]; my=[]; counts=[]
        for gene in range(3):
            take=mask[:,gene]; x=z[take]; values=y[take,gene]; counts.append(len(x))
            mz.append(x.mean(0)); my.append(values.mean())
            xc=x-x.mean(0); yc=values-values.mean()
            grams.append(xc.T@xc/len(x) if len(x)>=2 else z.new_zeros((3,3)))
            crosses.append((xc*yc[:,None]).mean(0) if len(x)>=2 else z.new_zeros(3))
        G=torch.stack(grams)[None]; c=torch.stack(crosses)[None]
        source=ContrastMoments(G.detach(),c.detach(),torch.stack(mz).detach()[None],
            torch.stack(my).detach()[None],torch.tensor([counts],dtype=torch.int64),
            ("p",),("g0","g1","g2"),"0"*64,dict(costs={}))
        self.assertEqual(float(c[0,0,0]),0.)
        self.assertTrue(torch.equal(c[0,1],torch.zeros(3,dtype=DTYPE)))
        dg=torch.zeros_like(G); dg[0,1,0,1]=dg[0,1,1,0]=.4
        dc=torch.zeros_like(c); dc[0,0,0]=1.; dc[0,2]=19.
        expected=torch.autograd.grad((G*dg).sum()+(c*dc).sum(),z)[0]
        actual=contrast_vjp(source,"p",z.detach(),y,mask,dg,dc)
        torch.testing.assert_close(actual,expected,rtol=3e-14,atol=3e-14)
        self.assertGreater(float(actual[:,0].abs().sum()),0.)
        self.assertTrue(torch.equal(source.operator_gram[0,2],torch.zeros((3,3),dtype=DTYPE)))

    def test_complete_ancestry_two_pass_deletion_and_reference_graph_replay(self):
        cases=cases_three_patients(); model=ProbeOnly(cases); pp=model.preprocessing
        values=compile_contrast_moments(model,cases,pp)
        replay=compile_contrast_moments(model,cases,pp)
        self.assertEqual(replay.identity,values.identity)
        self.assertEqual(values.costs["probe_case_forwards"],2*len(cases))
        self.assertEqual(values.patient_ids,tuple(sorted({case.patient_id for case in cases})))
        dg=torch.ones_like(values.operator_gram)*.07
        dc=torch.ones_like(values.cross)*.2
        # Independent dense per-patient centered moments, including aliases/cases.
        objective=torch.zeros((),dtype=DTYPE)
        for row,patient in enumerate(values.patient_ids):
            own=[case for case in cases if case.patient_id==patient]
            probes=torch.cat([model.probe(case.image) for case in own])
            targets=torch.cat([align_case(case,pp)[0] for case in own])
            masks=torch.cat([align_case(case,pp)[1] for case in own])
            for gene in range(len(pp.gene_ids)):
                take=masks[:,gene]
                if int(take.sum())<2: continue
                x=probes[take]; y=targets[take,gene]
                x=x-x.mean(0); y=y-y.mean()
                objective=objective+((x.T@x/len(x))*dg[row,gene]).sum()+((x*y[:,None]).mean(0)*dc[row,gene]).sum()
        expected=torch.autograd.grad(objective,tuple(model.parameters()))
        result=reference_vjp(model,cases,pp,values,dg,dc)
        self.assertEqual(result["costs"]["probe_case_backwards"],len(cases))
        for parameter,wanted in zip(model.parameters(),expected):
            torch.testing.assert_close(parameter.grad,wanted,rtol=3e-12,atol=3e-12)
        first=cases[0]
        deleted=compile_contrast_moments(model,cases,pp,
            excluded_supports={first.case_id:tuple(first.image.support_ids)})
        self.assertEqual(deleted.patient_ids,values.patient_ids)
        self.assertTrue(bool((deleted.n<=values.n).all()))
        changed=first.counts.clone(); changed[first.observed]+=1
        bad=NativeTrainingCase(first.image,first.gene_ids,changed,first.observed)
        with self.assertRaisesRegex(ValueError,"count/mask ancestry"):
            compile_contrast_moments(model,(bad,)+tuple(cases[1:]),pp)
        with torch.no_grad(): next(model.parameters()).add_(.01)
        with self.assertRaisesRegex(ValueError,"stale"): solve_joint(values,values.patient_ids,config=config())

    def test_non_spd_or_deadline_rejects_without_zero_fallback(self):
        gram=torch.zeros((1,1,3,3),dtype=DTYPE); gram[0,0,0,0]=-2
        source=moments(gram,torch.ones((1,1,3),dtype=DTYPE))
        with self.assertRaises(FloatingPointError) as failed:
            solve_joint(source,("p0",),config=config())
        self.assertEqual(failed.exception.costs["K_factorizations_attempted"],1)
        self.assertEqual(failed.exception.costs["K_factorizations_returned"],0)
        self.assertEqual(failed.exception.costs["K_backsolve_calls_attempted"],0)
        with self.assertRaises(TimeoutError) as expired:
            solve_joint(source,("p0",),config=config(),deadline=0.)
        self.assertEqual(expired.exception.costs["K_factorizations_attempted"],0)
        self.assertEqual(expired.exception.costs["A_backsolve_calls_returned"],0)

        def good():
            return moments(torch.eye(3,dtype=DTYPE)[None,None],torch.ones((1,1,3),dtype=DTYPE))

        # A deadline AFTER a returned K factor/backsolve must retain that work.
        with patch.object(operator_engine,"deadline_check",side_effect=[None,None,TimeoutError("after K")]):
            with self.assertRaises(TimeoutError) as partial:
                solve_joint(good(),("p0",),config=config())
        self.assertEqual(partial.exception.costs["K_factorizations_returned"],1)
        self.assertEqual(partial.exception.costs["K_backsolve_calls_returned"],1)
        self.assertEqual(partial.exception.costs["A_factorizations_attempted"],0)

        # Independently reject each residual AFTER its kernels returned. This
        # catches counters accidentally charged only after numerical acceptance.
        actual_residual=operator_engine._residual
        for rejected in ("local_K","schur","local_normal"):
            with self.subTest(residual=rejected):
                def reject_after_return(matrix,solution,rhs,dimension,references,name):
                    if name==rejected: raise FloatingPointError("constructed residual rejection")
                    return actual_residual(matrix,solution,rhs,dimension,references,name)
                with patch.object(operator_engine,"_residual",side_effect=reject_after_return):
                    with self.assertRaises(FloatingPointError) as rejected_state:
                        solve_joint(good(),("p0",),config=config())
                costs=rejected_state.exception.costs
                self.assertEqual(costs["K_factorizations_attempted"],1)
                self.assertEqual(costs["K_factorizations_returned"],1)
                self.assertEqual(costs["K_backsolve_calls_returned"],1)
                self.assertEqual(costs["A_backsolve_calls_returned"],int(rejected!="local_K"))
                self.assertEqual(costs["local_v_backsolve_calls_returned"],int(rejected=="local_normal"))

        state=solve_joint(good(),("p0",),config=config())
        with patch.object(operator_engine,"_residual",side_effect=FloatingPointError("after adjoint A")):
            with self.assertRaises(FloatingPointError) as adjoint_failed:
                joint_adjoint(state,torch.ones((1,3),dtype=DTYPE))
        self.assertEqual(adjoint_failed.exception.costs["adjoint_A_backsolve_calls_attempted"],1)
        self.assertEqual(adjoint_failed.exception.costs["adjoint_A_backsolve_calls_returned"],1)
        self.assertEqual(adjoint_failed.exception.costs["adjoint_K_backsolve_calls_attempted"],0)
        self.assertEqual(adjoint_failed.exception.costs["adjoint_A_factorizations_attempted"],0)


if __name__=="__main__": unittest.main()
