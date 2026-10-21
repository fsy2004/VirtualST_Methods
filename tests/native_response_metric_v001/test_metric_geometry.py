"""Independent tiny dense mathematics for the NEW metric, authored UNEXECUTED.

These are invented arithmetic/conduct checks. No scientific result is implied.
Production modules use canonical virtualst imports; ROOT alone executes tests.
"""
import copy
from dataclasses import replace
import math
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _metric_fixtures import metric_fixture,new_ledger
from virtualst.native_response_metric_v001.contracts import MetricConfig
from virtualst.native_response_metric_v001.metric import (
    _Work, _permutation, _accumulate_gram, _cholesky, _factor_metric,
    _tangent_proposal, _outward_dot, build_metric_proposal,
    preflight_metric_resources, validate_metric_proof)
from virtualst.native_response_optimized_v001.contracts import (
    IncompleteFit, tensor_record, stable_id)


def _work():
    return _Work(new_ledger(),time.monotonic()+120,100000000)


def _frames(inventory,S,K):
    """Independent NumPy principal root, without the production frame helper."""
    frames=[]
    for row in inventory:
        mixed=np.einsum('a,ark->rk',row,S)
        eigenvalues,basis=np.linalg.eigh(np.eye(K)+mixed.T@mixed)
        inverse=(basis/np.sqrt(eigenvalues)[None,:])@basis.T
        frames.append(np.vstack((np.eye(K),mixed))@inverse)
    return np.asarray(frames)


def _dense_gram(x,*,receiver_frames=False,feature_scale=1.):
    """Build L=phi tensor F for each unique block and sum dense LL^T."""
    model=x['model'];spec=x['field_spec'];C=spec.morphotypes;D=spec.global_dim;K=spec.local_dim
    features=C+3*C*C;t=features*D
    result=np.zeros((t,t))
    for cid in model.prep.B_case_ids:
        pc=x['prepared'][cid];inventory=pc.inventory.numpy();S=model.S.detach().numpy()
        frames=_frames(inventory,S,K)
        weight=model.context_weight.detach().numpy();bias=float(model.context_bias.detach())
        context=1.+.25*np.tanh(np.sum(inventory.mean(0)*weight)+bias)
        denominator=len(model.prep.B_patient_ids)*model.prep.patient_N[pc.patient_id]*K
        for j in range(pc.n_supports):
            phi=np.zeros(features);phi[:C]=inventory[j]
            L=np.kron(phi[:,None]*feature_scale,frames[j])
            result+=L@L.T/denominator
        for edge,(i,j) in enumerate(zip(pc.graph['receiver'].tolist(),pc.graph['sender'].tolist())):
            phi=np.zeros(features)
            for a in range(C):
                for b in range(C):
                    for kernel in range(3):
                        phi[C+(a*C+b)*3+kernel]=(context*inventory[i,a]*inventory[j,b]
                                                              *float(pc.graph['kernels'][edge,kernel]))
            L=np.kron(phi[:,None]*feature_scale,frames[i if receiver_frames else j])
            result+=L@L.T/denominator
    return result


def _arguments(x,**kwargs):
    return dict(metric_config=kwargs.get('metric_config',x['metric_config']),config=x['config'],
        limits=x['limits'],ledger=x['ledger'],deadline=kwargs.get('deadline',x['deadline']))


def _set_covector(x):
    model=x['model']
    with torch.no_grad():
        model.context_weight.copy_(torch.tensor([.27,-.39],dtype=torch.float64))
        model.context_bias.fill_(.18)
    model.U.grad=(.03*torch.sin(torch.arange(model.U.numel(),dtype=torch.float64)*.23+.2))


def _algebra(u,g,metric,*,eta=.03,metric_config=None):
    config=metric_config or MetricConfig(.2,100000000,100000000,1000)
    u=torch.tensor(np.asarray(u).reshape(1,-1),dtype=torch.float64)
    g=torch.tensor(np.asarray(g).reshape(1,-1),dtype=torch.float64)
    matrix=torch.tensor(metric,dtype=torch.float64);work=_work()
    factor=_cholesky(matrix,work);actual=_factor_metric(factor,work)
    return _tangent_proposal(u,g,factor,actual,eta=eta,metric_config=config,work=work)


class MetricGeometryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_explicit_self_edge_channel_permutation_and_roundtrip(self):
        x=metric_fixture('metric_permutation')
        try:
            spec=x['field_spec'];forward,reverse=_permutation(spec)
            C,m,D=spec.morphotypes,spec.channels,spec.global_dim
            source=torch.arange(C*m*D+3*C*C*m*D,dtype=torch.float64)
            expected=[]
            for channel in range(m):
                for a in range(C):
                    for d in range(D):expected.append(source[(a*m+channel)*D+d])
                for a in range(C):
                    for b in range(C):
                        for kernel in range(3):
                            for d in range(D):
                                expected.append(source[C*m*D+((((a*C+b)*3+kernel)*m+channel)*D+d)])
            self.assertTrue(torch.equal(source[forward],torch.stack(expected)))
            self.assertTrue(torch.equal(source[forward][reverse],source))
            self.assertEqual(len(set(forward.tolist())),source.numel())
        finally:x['engine'].close()

    def test_current_sender_gram_matches_independent_dense_LL_transpose(self):
        x=metric_fixture('metric_dense_sender')
        try:
            _set_covector(x)
            preflight_metric_resources(x['model'],x['prepared'],**_arguments(x))
            gram=_accumulate_gram(x['model'],x['prepared'],_work())
            expected=_dense_gram(x)
            np.testing.assert_allclose(gram.numpy(),expected,atol=2e-13,rtol=2e-12)
            self.assertGreater(np.trace(expected),0.)
            # Full patient denominator counts all cases, not each case equally.
            self.assertEqual(sum(x['prep'].patient_N.values()),sum(pc.n_supports for pc in x['prepared'].values()))
        finally:x['engine'].close()

    def test_dense_raw_response_quadratic_matches_channel_shared_gram(self):
        x=metric_fixture('metric_raw_quadratic')
        try:
            _set_covector(x);G=_dense_gram(x);spec=x['field_spec']
            U=x['model'].U.detach().numpy();C,m,D,K=spec.morphotypes,spec.channels,spec.global_dim,spec.local_dim
            Z=U.reshape(C+3*C*C,m,D).transpose(1,0,2).reshape(m,-1)
            expected=float(np.sum((Z@G)*Z));raw=0.
            own=U[:C*m*D].reshape(C,m,D);edge=U[C*m*D:].reshape(C,C,3,m,D)
            for pc in x['prepared'].values():
                inventory=pc.inventory.numpy();F=_frames(inventory,x['model'].S.detach().numpy(),K)
                context=1.+.25*np.tanh(np.sum(inventory.mean(0)*x['model'].context_weight.detach().numpy())
                                       +float(x['model'].context_bias.detach()))
                energy=0.
                for j in range(pc.n_supports):
                    block=sum(inventory[j,a]*own[a] for a in range(C))@F[j]
                    energy+=float(np.sum(block*block))
                for e,(i,j) in enumerate(zip(pc.graph['receiver'].tolist(),pc.graph['sender'].tolist())):
                    block=context*sum(inventory[i,a]*inventory[j,b]*float(pc.graph['kernels'][e,r])*edge[a,b,r]
                                      for a in range(C) for b in range(C) for r in range(3))@F[j]
                    energy+=float(np.sum(block*block))
                raw+=energy/(len(x['prep'].B_patient_ids)*x['prep'].patient_N[pc.patient_id]*K)
            self.assertAlmostEqual(expected,raw,delta=2e-13)
        finally:x['engine'].close()

    def test_true_metric_tangent_matches_independent_dense_KKT(self):
        u=np.array([.6,.8]);g=np.array([1.7,-.2]);M=np.array([[2.,.7],[.7,1.3]])
        trial,solve,direction,stationary=_algebra(u,g,M)
        inverse_g=np.linalg.solve(M,g);inverse_u=np.linalg.solve(M,u)
        d=-inverse_g+u.dot(inverse_g)/u.dot(inverse_u)*inverse_u
        expected=(u+.03*d)/np.linalg.norm(u+.03*d)
        self.assertFalse(stationary)
        np.testing.assert_allclose(trial.numpy()[0],expected,atol=3e-14,rtol=3e-14)
        self.assertLess(abs(u.dot(d)),3e-15)
        self.assertLess(direction['g_dot_d_upper'],0.)
        self.assertLessEqual(solve['g_residual'],solve['g_limit'])
        self.assertAlmostEqual(g.dot(d),-d.dot(M@d),delta=3e-14)

    def test_radial_covector_cancels_without_assuming_u_dot_g_zero(self):
        u=np.array([.6,.8]);g=np.array([1.7,-.2]);M=np.array([[2.,.7],[.7,1.3]])
        first=_algebra(u,g,M)[0];second=_algebra(u,g+4.7*u,M)[0]
        np.testing.assert_allclose(first.numpy(),second.numpy(),atol=3e-14,rtol=3e-14)

    def test_wrong_euclidean_projection_can_ascend_but_metric_projection_descends(self):
        u=np.array([1.,0.]);g=np.array([-10.,1.]);inverse=np.array([[1.,.8],[.8,1.]])
        wrong=-(np.eye(2)-np.outer(u,u))@inverse@g
        self.assertGreater(g.dot(wrong),0.)
        _,_,direction,stationary=_algebra(u,g,np.linalg.inv(inverse))
        self.assertFalse(stationary);self.assertLess(direction['g_dot_d_upper'],0.)

    def test_positive_global_feature_units_leave_trace_metric_and_update_invariant(self):
        G=np.array([[.8,.21],[.21,.2]]);tau=.17
        first=G/(np.trace(G)/2)+tau*np.eye(2)
        changed=(G*49.)/(np.trace(G*49.)/2)+tau*np.eye(2)
        trial0=_algebra([.6,.8],[1.7,-.2],first)[0]
        trial1=_algebra([.6,.8],[1.7,-.2],changed)[0]
        np.testing.assert_allclose(trial0.numpy(),trial1.numpy(),atol=2e-14,rtol=2e-14)

    def test_radial_stationarity_keeps_exact_U_and_zero_direction(self):
        u=np.array([.6,.8]);trial,_,direction,stationary=_algebra(u,3.*u,np.array([[2.,.7],[.7,1.3]]))
        self.assertTrue(stationary);self.assertEqual(direction['direction_norm'],0.)
        self.assertTrue(torch.equal(trial,torch.tensor(u[None],dtype=torch.float64)))

    def test_scaled_retraction_handles_finite_components_with_overflowing_raw_norm(self):
        root=math.sqrt(.5)
        trial,_,direction,stationary=_algebra([root,root],[.8,-.8],np.eye(2),eta=1.7e308)
        self.assertFalse(stationary);self.assertLess(direction['g_dot_d_upper'],0.)
        self.assertTrue(bool(torch.isfinite(trial).all()))
        self.assertAlmostEqual(float(torch.linalg.vector_norm(trial)),1.,delta=2e-15)
        np.testing.assert_allclose(trial.numpy()[0],[-root,root],atol=2e-15,rtol=2e-15)

    def test_indefinite_factor_is_named_incomplete_without_jitter(self):
        with self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_METRIC_FACTOR'):
            _cholesky(torch.tensor([[1.,2.],[2.,1.]],dtype=torch.float64),_work())

    def test_outward_stored_vector_interval_encloses_independent_exact_dot(self):
        from fractions import Fraction
        a=torch.tensor([1.,1e-250,1.,-1.],dtype=torch.float64)
        b=torch.tensor([1.,-1e-250,-1.,1e-17],dtype=torch.float64)
        low,high=_outward_dot(a,b,_work())
        exact=sum((Fraction.from_float(float(x))*Fraction.from_float(float(y)) for x,y in zip(a,b)),Fraction(0))
        self.assertLessEqual(Fraction.from_float(low),exact)
        self.assertGreaterEqual(Fraction.from_float(high),exact)

    def test_proposal_matches_independent_dense_metric_and_does_not_mutate_old_state(self):
        x=metric_fixture('metric_proposal_dense')
        try:
            _set_covector(x);model=x['model'];before={name:tensor_record(p) for name,p in model.named_parameters()}
            G=_dense_gram(x);M=G/(np.trace(G)/len(G))+x['metric_config'].tau*np.eye(len(G))
            C,m,D=x['field_spec'].morphotypes,x['field_spec'].channels,x['field_spec'].global_dim
            u=model.U.detach().numpy().reshape(C+3*C*C,m,D).transpose(1,0,2).reshape(m,-1)
            g=model.U.grad.numpy().reshape(C+3*C*C,m,D).transpose(1,0,2).reshape(m,-1)
            h=np.linalg.solve(M,g.T).T;b=np.linalg.solve(M,u.T).T
            d=-h+np.sum(u*h)/np.sum(u*b)*b;expected=u+x['config'].operator_learning_rate*d
            expected/=np.linalg.norm(expected);expected=expected.reshape(m,C+3*C*C,D).transpose(1,0,2).reshape(-1)
            U,proof=build_metric_proposal(model,x['prepared'],**_arguments(x))
            np.testing.assert_allclose(U.numpy(),expected,atol=4e-13,rtol=4e-12)
            self.assertEqual(before,{name:tensor_record(p) for name,p in model.named_parameters()})
            self.assertEqual(proof['old_state']['native_covector'],tensor_record(model.U.grad))
            self.assertTrue(validate_metric_proof(proof,metric_config=x['metric_config'],config=x['config'],field_spec=x['field_spec']))
            self.assertEqual(proof['work']['old_nu_prepasses'],1)
            self.assertEqual(proof['work']['charts'],sum(pc.n_supports for pc in x['prepared'].values()))
        finally:x['engine'].close()

    def test_budget_rejects_before_any_guard_or_hash_and_retains_receipt(self):
        x=metric_fixture('metric_admission_first')
        try:
            tiny=replace(x['metric_config'],max_resident_bytes=x['metric_config'].external_reserved_bytes)
            with patch.object(x['model'],'_field_guard',side_effect=AssertionError('guard before admission')):
                with self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_METRIC_BUDGET') as caught:
                    build_metric_proposal(x['model'],x['prepared'],**_arguments(x,metric_config=tiny))
            self.assertIn('resources',caught.exception.receipt)
            self.assertEqual(x['ledger'].counts.get('metric_proposal_attempts',0),0)
        finally:x['engine'].close()

    def test_zero_external_or_low_work_cap_rejected_without_fallback(self):
        x=metric_fixture('metric_external_work_cap')
        try:
            for config in (replace(x['metric_config'],external_reserved_bytes=0),replace(x['metric_config'],max_operations=1)):
                with self.subTest(config=config),self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_METRIC_BUDGET'):
                    preflight_metric_resources(x['model'],x['prepared'],**_arguments(x,metric_config=config))
        finally:x['engine'].close()

    def test_known_adaptive_embedding_payload_admitted_before_native_work(self):
        x=metric_fixture('metric_adaptive_payload')
        try:
            old=x['model'].prep.image_spec
            x['model'].prep.image_spec=dict(old,embedding_dim=1000000000)
            with self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_METRIC_BUDGET'):
                preflight_metric_resources(x['model'],x['prepared'],**_arguments(x))
            x['model'].prep.image_spec=old
        finally:x['engine'].close()

    def test_nonfinite_covector_and_old_unit_floor_reject_without_proposal(self):
        x=metric_fixture('metric_finite_and_unit')
        try:
            _set_covector(x);x['model'].U.grad[0]=float('nan')
            with self.assertRaisesRegex(ValueError,'native U covector'):
                build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
            _set_covector(x)
            with patch.object(x['model'],'scale',return_value=torch.tensor(0.,dtype=torch.float64)):
                with self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_FIELD_RESPONSE_SCALE'):
                    build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
        finally:x['engine'].close()

    def test_duplicate_graph_or_incomplete_whole_patient_roster_rejected(self):
        x=metric_fixture('metric_roster_guards')
        try:
            _set_covector(x)
            partial=dict(x['prepared']);partial.pop(next(iter(partial)))
            with self.assertRaisesRegex(ValueError,'B mapping'):
                preflight_metric_resources(x['model'],partial,**_arguments(x))
            pc=max(x['prepared'].values(),key=lambda row:row.graph['sender'].numel());graph=pc.graph;old=pc._identity
            self.assertGreater(graph['sender'].numel(),0)
            bad=dict(graph)
            for key in ('receiver','sender','kernels'):bad[key]=torch.cat((graph[key],graph[key][:1]),dim=0)
            pc.graph=bad;pc._identity=stable_id(pc._record())
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
            pc.graph=graph;pc._identity=old
        finally:x['engine'].close()

    def test_strict_proof_rejects_unknown_fields_inflated_bounds_or_sign_tamper(self):
        x=metric_fixture('metric_proof_tamper')
        try:
            _set_covector(x);_,proof=build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
            changes=[lambda p:p.update(extra=True),
                lambda p:p['solve'].update(g_limit=p['solve']['g_limit']+1),
                lambda p:p['direction'].update(tangent_limit=p['direction']['tangent_limit']+1),
                lambda p:p['direction'].update(g_dot_d_upper=0.),
                lambda p:p['permutation']['forward'].update(sha256='0'*64),
                lambda p:p['old_state']['patient_N'].update({next(iter(p['old_state']['patient_N'])):1}),
                lambda p:p['resources'].update(total_reserved_bytes=1),
                lambda p:p['work'].update(factor_attempts=2)]
            for change in changes:
                bad=copy.deepcopy(proof);change(bad)
                with self.subTest(change=change),self.assertRaises(ValueError):
                    validate_metric_proof(bad,metric_config=x['metric_config'],config=x['config'],field_spec=x['field_spec'])
        finally:x['engine'].close()

    def test_public_stationary_proof_keeps_exact_U_and_complete_metric_work(self):
        x=metric_fixture('metric_stationary_public')
        try:
            x['model'].U.grad=3.*x['model'].U.detach().clone()
            U,proof=build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
            self.assertEqual(proof['status'],'U_BLOCK_SMALL_COVECTOR')
            self.assertTrue(torch.equal(U,x['model'].U.detach()))
            self.assertEqual(proof['direction']['direction_norm'],0.)
            self.assertEqual(proof['work']['factor_returns'],1)
            self.assertTrue(validate_metric_proof(proof,metric_config=x['metric_config'],config=x['config'],
                field_spec=x['field_spec'],ledger=x['ledger'],deadline=x['deadline']))
        finally:x['engine'].close()

    def test_pure_proof_cap_rejects_before_permutation_hashing(self):
        x=metric_fixture('metric_proof_early_cap')
        try:
            _set_covector(x);_,proof=build_metric_proposal(x['model'],x['prepared'],**_arguments(x))
            cap=replace(x['metric_config'],max_resident_bytes=x['metric_config'].external_reserved_bytes)
            proof['metric_config']=cap.to_dict()
            with patch('virtualst.native_response_metric_v001.metric._permutation_digests',
                       side_effect=AssertionError('hash before admission')):
                with self.assertRaisesRegex(ValueError,'resource admission'):
                    validate_metric_proof(proof,metric_config=cap,config=x['config'],field_spec=x['field_spec'])
        finally:x['engine'].close()

    def test_expired_deadline_stops_before_metric_arithmetic(self):
        x=metric_fixture('metric_deadline')
        try:
            with self.assertRaises(TimeoutError):
                build_metric_proposal(x['model'],x['prepared'],**_arguments(x,deadline=time.monotonic()-1))
            self.assertEqual(x['ledger'].counts.get('metric_operations',0),0)
        finally:x['engine'].close()


if __name__=='__main__':unittest.main()
