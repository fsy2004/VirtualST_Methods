"""Independent invented teacher/atlas obligations; authored, UNEXECUTED.

The in-memory source/bank below exercise required boundary calls without pixels,
files, weights or an encoder. They do not establish the ORIGINAL file guards.
Original Preparation/PreparedCase and the original rank-D residual recipe are
used through their real interfaces. All numeric values are invented.
"""
from contextlib import contextmanager
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from virtualst.native_response_field_v001 import teachers as subject
from virtualst.native_response_field_v001.contracts import FieldSpec, FieldTrainingConfig
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, IncompleteFit, Ledger, Limits, stable_id, tensor_record,
)
from virtualst.native_response_optimized_v001.preparation import Preparation, PreparedCase


class _MemorySource:
    def __init__(self, cases, counts, masks, limits, ledger):
        self.cases = cases; self.counts = counts; self.masks = masks
        self.limits = limits; self.ledger = ledger; self.active = 0; self.read_ids = []
        self.assays = {cid: SimpleNamespace(identity=stable_id(dict(case=cid, assay='invented')))
                       for cid in cases}
    def case(self, cid):
        if cid not in self.cases:
            raise AssertionError('Non-B source access')
        return self.cases[cid]
    @contextmanager
    def lease(self, ids, include_assays=False):
        if set(ids) != set(self.cases) or include_assays is not True:
            raise AssertionError('Complete B assay lease required')
        self.ledger.add('invented_source_lease_entries'); self.active += 1
        try:
            yield self
            self.ledger.add('invented_source_lease_returns')
        finally:
            self.active -= 1
    def assay_block(self, cid, r0, r1, genes):
        if not self.active:
            raise AssertionError('Missing source/assay lease')
        self.case(cid); self.read_ids.append(cid)
        columns = [int(g[1:]) for g in genes]
        return self.counts[cid][r0:r1, columns].clone(), self.masks[cid][r0:r1, columns].clone()


class _MemoryBank:
    def __init__(self, source, image_spec):
        self.source = source; self.case_ids = tuple(source.cases)
        self.image_spec = image_spec; self.limits = source.limits; self.ledger = source.ledger
        self.identity = stable_id(dict(invented_bank=list(self.case_ids)))
        self.active = 0; self.on_checkpoint = None
        self._original_H = {cid: case.identity for cid, case in source.cases.items()}
    def case_identity(self, cid):
        return self._original_H[cid]
    def validate(self):
        self.ledger.add('invented_bank_validation_calls')
    def verify_checkpoint(self):
        self.ledger.add('invented_bank_checkpoint_calls')
        if self.on_checkpoint is not None:
            self.on_checkpoint()
    @contextmanager
    def lease(self, ids):
        if tuple(ids) != self.case_ids:
            raise AssertionError('B bank roster differs')
        self.active += 1; self.ledger.add('invented_bank_lease_entries')
        try:
            yield self
            self.ledger.add('invented_bank_lease_returns')
        finally:
            self.active -= 1


class _PrivateReference:
    def __init__(self, prep, direct, ledger):
        self.prep = prep; self.config = prep.config; self.direct = direct; self.ledger = ledger
        self._frozen = self._record()
    def _record(self):
        return {cid: tensor_record(value) for cid, value in self.direct.items()}
    @property
    def frozen_identity(self):
        self.validate_frozen(); return stable_id(self._frozen)
    def validate_frozen(self):
        if self._record() != self._frozen:
            raise ValueError('Invented private reference mutated')
    def baseline_hidden(self, pc, bank, limits, deadline):
        if not bank.active:
            raise AssertionError('Missing image-bank lease')
        self.validate_frozen(); self.ledger.add('invented_baseline_hidden_cases')
        return self.direct[pc.case_id].clone()
    def readout(self, hidden, g0, g1):
        return hidden[:, g0:g1].clone()


def fixture():
    config = FitConfig(panel_size=4, rank=1, morphotypes=2, fixed_channels=1,
        learned_channels=1, width=4, inventory_steps=1, axis_steps=1,
        warm_steps=0, initializer_steps=0, joint_steps=0)
    limits = Limits(row_block=2, gene_block=2, max_supports=30, max_genes=20)
    ledger = Ledger(); counts = {
        'a': torch.tensor([[3., float('nan'), 1., 4.],
                           [float('nan')]*4], dtype=torch.float64),
        'b': torch.tensor([[1., 4., 2., float('nan')]], dtype=torch.float64),
        'c': torch.tensor([[0., 3., 2., 1.], [5., 2., float('nan'), 3.]], dtype=torch.float64),
    }
    masks = {cid: ~torch.isnan(y) for cid, y in counts.items()}
    cases = {cid: SimpleNamespace(case_id=cid, patient_id=('p0' if cid != 'c' else 'p1'),
        n_supports=len(y), identity=stable_id(dict(case=cid, H='invented_no_image')))
        for cid, y in counts.items()}
    source = _MemorySource(cases, counts, masks, limits, ledger)
    ancestry = [dict(case_id=cid, patient_id=case.patient_id, H_identity=case.identity,
        assay_identity=source.assays[cid].identity, support_count=case.n_supports)
        for cid, case in cases.items()]
    image_spec = dict(embedding_dim=1, recipe='invented_teacher_boundary_no_pixels')
    state = dict(c_B=torch.tensor(2., dtype=torch.float64),
        initial_means=torch.full((4,), 2., dtype=torch.float64),
        mean=torch.zeros(11, dtype=torch.float64), scale=torch.ones(11, dtype=torch.float64),
        projection=torch.eye(11, dtype=torch.float64)[:, :1], centers=torch.tensor([[-1.], [1.]], dtype=torch.float64))
    metadata = dict(schema='virtualst.optimized.preparation.v001', gene_ids=['g0','g1','g2','g3'],
        B_case_ids=['a','b','c'], B_patient_ids=['p0','p1'], patient_D={'p0':6,'p1':7},
        patient_N={'p0':3,'p1':2}, image_spec=image_spec, config=config.to_dict(),
        ancestry=ancestry, fit=dict(panel_recipe='patient_equal_raw_gene_mean_then_lexical',
        panel_restriction=None, original_union_gene_ids=['g0','g1','g2','g3'],
        second_moment=4., inventory_objectives=[0.], image_population_weight='1/(P*N_patient)',
        inventory_initialization='weighted_first_then_weighted_farthest_first_index_ties',
        observation_scale='sqrt_weighted_population_variance_clamp1e-6'),
        state_specs={key:tensor_record(value) for key,value in state.items()})
    prep = Preparation(state, metadata); prepared = {}
    inventory = {'a': [[1.,0.],[.2,.8]], 'b': [[.65,.35]], 'c': [[0.,1.],[.3,.7]]}
    for cid, case in cases.items():
        n = case.n_supports; c = torch.tensor(inventory[cid], dtype=torch.float64)
        pc = PreparedCase(case, torch.zeros((n,1),dtype=torch.float64), c,
            torch.zeros((n,3),dtype=torch.float64), c.mean(0),
            torch.zeros((n,2,5),dtype=torch.float64), {}, prep.identity, '')
        pc._identity = stable_id(pc._record()); prepared[cid] = pc
    direct = {cid: torch.full_like(y, 1.25) for cid,y in counts.items()}
    baseline = _PrivateReference(prep, direct, ledger); bank = _MemoryBank(source, image_spec)
    spec = FieldSpec(4,3,1,2,2,max_array_bytes=limits.max_array_bytes)
    fc = FieldTrainingConfig(2,.035,.027,.19,.13,.15)
    raw = torch.tensor([[1.,.2,.3],[.2,1.,-.1],[.3,.1,1.],[-.2,.5,.1]],dtype=torch.float64)
    W, _ = torch.linalg.qr(raw, mode='reduced')
    S = torch.tensor([[[.20],[-.15]],[[-.25],[.10]]],dtype=torch.float64)
    return SimpleNamespace(config=config, limits=limits, ledger=ledger, source=source,
        bank=bank, prep=prep, prepared=prepared, baseline=baseline, spec=spec, fc=fc,
        W=W, S=S, ids=('a','b','c'), deadline=float('inf'), hidden=direct)


def independent_profile(x, W, S, chart_ridge=None):
    """NumPy SVD frames and independently gathered masked row normal equations."""
    out = {}; data = 0.; axis = 0.; P = len(x.prep.B_patient_ids)
    for cid in x.ids:
        pc = x.prepared[cid]; p = pc.patient_id; rows = []
        for i, c in enumerate(pc.inventory.numpy()):
            mixed = np.tensordot(c, S, axes=(0,0))
            E = np.concatenate((np.eye(x.spec.local_dim), mixed),axis=0)
            left, _, right = np.linalg.svd(E,full_matrices=False); F = left@right
            V = W@F; observed = np.flatnonzero(x.source.masks[cid][i].numpy())
            y = x.source.counts[cid][i].numpy()[observed]
            d0 = x.baseline.direct[cid][i].numpy()[observed]
            residual = (y-d0)/float(x.prep.c_B); v = V[observed]
            ridge = x.fc.axis_ridge*x.prep.patient_D[p]/x.prep.patient_N[p]
            t = np.linalg.solve(v.T@v+ridge*np.eye(x.spec.local_dim),v.T@residual)
            data += np.sum((v@t-residual)**2)/(P*x.prep.patient_D[p])
            axis += x.fc.axis_ridge*np.sum(t*t)/(P*x.prep.patient_N[p]); rows.append(t)
        out[cid] = np.stack(rows)
    eta = x.fc.chart_ridge if chart_ridge is None else chart_ridge
    chart = eta*np.sum(S*S)/x.spec.morphotypes
    return out, data+axis+chart, (data,axis,chart)


def math_pass(x, *, fc=None, gradients=True):
    fc = x.fc if fc is None else fc
    with x.bank.lease(x.ids), x.source.lease(x.ids,include_assays=True):
        T = subject._teacher_rows(x.source,x.ids,x.prepared,x.hidden,x.baseline,x.W,x.S,
            spec=x.spec,fc=fc,limits=x.limits,ledger=x.ledger,deadline=x.deadline)
        value,gW,gS,detail = subject._atlas_pass(x.source,x.ids,x.prepared,x.hidden,
            x.baseline,x.W,x.S,T,spec=x.spec,fc=fc,limits=x.limits,
            ledger=x.ledger,deadline=x.deadline,gradients=gradients)
    return T,value,gW,gS,detail


def initialize(x):
    return subject.initialize_field(x.source,x.ids,x.prepared,x.bank,x.baseline,
        config=x.config,field_spec=x.spec,field_config=x.fc,limits=x.limits,
        ledger=x.ledger,deadline=x.deadline)


class LocalFieldTeacherContracts(unittest.TestCase):
    def test_masked_rows_and_patient_denominators_match_independent_ridges(self):
        x=fixture(); T,value,_,_,detail=math_pass(x)
        expected,objective,terms=independent_profile(x,x.W.numpy(),x.S.numpy())
        for cid in x.ids:
            np.testing.assert_allclose(T[cid].numpy(),expected[cid],atol=2e-13,rtol=2e-13)
        self.assertEqual(float(T['a'][1,0]),0.)  # Entirely absent row, positive fixed ridge.
        self.assertAlmostEqual(value,objective,places=13)
        np.testing.assert_allclose([detail['data_objective'],detail['axis_objective'],
                                   detail['chart_penalty']],terms,atol=2e-13,rtol=2e-13)
        self.assertEqual(detail['observed_entries'],13)

    def test_profiled_W_and_S_gradients_match_independent_reoptimized_finite_differences(self):
        x=fixture(); _,_,gW,gS,_=math_pass(x); epsilon=1e-6
        for name,base,actual in (('W',x.W.numpy(),gW.numpy()),('S',x.S.numpy(),gS.numpy())):
            expected=np.empty_like(base)
            for index in np.ndindex(base.shape):
                plus=base.copy(); minus=base.copy(); plus[index]+=epsilon; minus[index]-=epsilon
                if name=='W':
                    a=independent_profile(x,plus,x.S.numpy())[1]; b=independent_profile(x,minus,x.S.numpy())[1]
                else:
                    a=independent_profile(x,x.W.numpy(),plus)[1]; b=independent_profile(x,x.W.numpy(),minus)[1]
                expected[index]=(a-b)/(2*epsilon)
            np.testing.assert_allclose(actual,expected,atol=3e-8,rtol=4e-7)

    def test_chart_penalty_is_present_in_both_profile_value_and_gradient(self):
        x=fixture(); _,value,_,gS,_=math_pass(x)
        _,bare,_,bare_gS,_=math_pass(x,fc=replace(x.fc,chart_ridge=0.))
        self.assertAlmostEqual(value-bare,x.fc.chart_ridge*float(x.S.square().sum())/2,places=13)
        torch.testing.assert_close(gS-bare_gS,2*x.fc.chart_ridge*x.S/2,atol=2e-13,rtol=2e-13)

    def test_missing_payload_is_excluded_before_arithmetic(self):
        x=fixture(); original=math_pass(x)
        for cid in x.ids:
            x.source.counts[cid][~x.source.masks[cid]]=float('inf')
        poisoned=math_pass(x)
        self.assertEqual(original[1],poisoned[1])
        for cid in x.ids: torch.testing.assert_close(original[0][cid],poisoned[0][cid],atol=0.,rtol=0.)
        torch.testing.assert_close(original[2],poisoned[2],atol=0.,rtol=0.)
        torch.testing.assert_close(original[3],poisoned[3],atol=0.,rtol=0.)

    def test_invalid_observed_native_values_are_rejected(self):
        for value in (float('nan'),float('inf'),-1.):
            with self.subTest(value=value):
                x=fixture(); x.source.counts['a'][0,0]=value
                with self.assertRaises(ValueError): math_pass(x)

    def test_public_initializer_keeps_K_prep_and_returns_final_fresh_scaled_K_teachers(self):
        x=fixture(); before=x.config.to_dict(); prep_identity=x.prep.identity
        W,S,T,sZ,receipt=initialize(x)
        expected,final_objective,_=independent_profile(x,W.numpy(),S.numpy())
        self.assertEqual(x.config.to_dict(),before); self.assertEqual(x.prep.identity,prep_identity)
        self.assertEqual(x.prep.config.rank,1); self.assertEqual(receipt['initial_rank_D_config']['rank'],3)
        self.assertEqual(receipt['initial_rank_D']['frame']['shape'],[4,3])
        self.assertEqual(receipt['initial_rank_D']['teacher_specs']['a']['shape'],[2,3])
        self.assertEqual(tuple(W.shape),(4,3)); self.assertEqual(tuple(S.shape),(2,2,1))
        for cid in x.ids:
            self.assertEqual(T[cid].shape[1],1)
            np.testing.assert_allclose((T[cid]*sZ).numpy(),expected[cid],atol=3e-12,rtol=3e-12)
            self.assertFalse(T[cid].requires_grad)
        self.assertAlmostEqual(receipt['final_atlas_objective'],final_objective,places=12)
        second=sum(np.sum(t*t)/(2*x.prep.patient_N[x.prepared[cid].patient_id]) for cid,t in expected.items())
        self.assertAlmostEqual(sZ,math.sqrt(second),places=13)
        self.assertEqual(receipt['c_R'],2*sZ); self.assertTrue(receipt['fixed_scales'])
        for key in ('complete','final_teacher_refresh_complete','final_verification_complete',
                    'teacher_refreshed_after_final_frame'):
            self.assertIs(receipt[key],True)
        self.assertEqual(receipt['atlas_steps_committed'],x.fc.atlas_steps)
        self.assertEqual(len(receipt['atlas_objectives']),x.fc.atlas_steps)
        self.assertEqual(receipt['W'],tensor_record(W)); self.assertEqual(receipt['S'],tensor_record(S))
        self.assertEqual(set(x.source.read_ids),set(x.ids)); self.assertEqual(x.source.active,0)
        self.assertEqual(x.bank.active,0); self.assertFalse(W.requires_grad); self.assertFalse(S.requires_grad)
        self.assertGreater(receipt['capacity']['dictionary_parameters'],receipt['capacity']['common_K_dictionary_parameters'])
        self.assertEqual(receipt['stage_costs']['initial_rank_D']['axis_gradient_steps'],x.config.axis_steps)
        self.assertEqual(receipt['stage_costs']['initial_rank_D']['axis_row_ridge_solves'],5*(x.config.axis_steps+1))
        self.assertEqual(receipt['stage_costs']['final_teacher_refresh']['field_final_teacher_row_solve_returns'],5)
        self.assertEqual(receipt['stage_costs']['total']['field_teacher_row_solve_returns'],5*x.fc.atlas_steps)
        self.assertEqual(receipt['stage_costs']['total']['invented_bank_checkpoint_calls'],1)
        self.assertEqual(receipt['stage_costs']['total']['invented_source_lease_entries'],
                         receipt['stage_costs']['total']['invented_source_lease_returns'])

    def test_all_rows_are_refreshed_after_last_simultaneous_W_S_update(self):
        x=fixture(); states=[]; original=subject._teacher_rows
        def capture(*args,**kwargs):
            rows=original(*args,**kwargs)
            states.append((args[5].clone(),args[6].clone(),{k:v.clone() for k,v in rows.items()}))
            return rows
        with mock.patch.object(subject,'_teacher_rows',side_effect=capture):
            W,S,T,sZ,receipt=initialize(x)
        self.assertEqual(len(states),x.fc.atlas_steps+1)
        torch.testing.assert_close(states[-1][0],W,atol=0.,rtol=0.)
        torch.testing.assert_close(states[-1][1],S,atol=0.,rtol=0.)
        for cid in x.ids: torch.testing.assert_close(states[-1][2][cid],T[cid]*sZ,atol=2e-14,rtol=2e-14)
        self.assertTrue(receipt['final_teacher_refresh_complete'])

    def test_seed_is_bounded_nonzero_deterministic_and_draws_once_without_retry(self):
        x=fixture(); first=subject._seed_charts(x.spec,x.fc,x.config.seed,x.ledger)
        second=subject._seed_charts(x.spec,x.fc,x.config.seed,Ledger())
        torch.testing.assert_close(first,second,atol=0.,rtol=0.)
        norms=torch.linalg.vector_norm(first,dim=(-2,-1))
        self.assertTrue(bool(((norms>0)&(norms<=x.spec.beta*x.fc.chart_seed_scale)).all()))
        with mock.patch.object(subject.torch,'randn',return_value=torch.zeros_like(first)) as draw:
            with self.assertRaises(IncompleteFit): subject._seed_charts(x.spec,x.fc,41,Ledger())
            self.assertEqual(draw.call_count,1)

    def test_changed_original_assay_or_prepared_ancestry_rejected_before_factorization(self):
        for kind in ('assay','prepared'):
            with self.subTest(kind=kind):
                x=fixture()
                if kind=='assay': x.source.assays['a'].identity='0'*64
                else: x.prepared['a'].inventory[0]=torch.tensor([.5,.5],dtype=torch.float64)
                with mock.patch.object(subject,'residual_coordinates',side_effect=AssertionError('Factor must not run')):
                    with self.assertRaises(ValueError): initialize(x)

    def test_mismatched_dimensions_and_oversize_dictionary_rejected_before_draw(self):
        x=fixture(); x.spec=replace(x.spec,local_dim=2)
        with mock.patch.object(subject.torch,'randn',side_effect=AssertionError('No seed allocation')):
            with self.assertRaises(ValueError): initialize(x)
        x=fixture(); x.limits=replace(x.limits,max_array_bytes=64)
        x.source.limits=x.limits; x.bank.limits=x.limits; x.spec=replace(x.spec,max_array_bytes=64)
        with mock.patch.object(subject.torch,'randn',side_effect=AssertionError('No seed allocation')):
            with self.assertRaises(MemoryError): initialize(x)

    def test_expired_deadline_and_nonB_roster_have_no_fit_return(self):
        x=fixture(); x.deadline=0.
        with self.assertRaises(TimeoutError): initialize(x)
        self.assertNotIn('field_initialization_returns',x.ledger.counts)
        x=fixture(); x.ids=('a','b','c','forbidden_C')
        with self.assertRaises(ValueError): initialize(x)
        self.assertEqual(x.source.read_ids,[])

    def test_frozen_baseline_mutation_during_final_bank_checkpoint_prevents_return(self):
        x=fixture(); x.bank.on_checkpoint=lambda:x.baseline.direct['a'].add_(.1)
        with self.assertRaises(ValueError): initialize(x)
        self.assertNotIn('field_initialization_returns',x.ledger.counts)
        self.assertEqual(x.source.active,0); self.assertEqual(x.bank.active,0)

    def test_incomplete_original_D_receipt_is_not_promoted_to_complete_field(self):
        x=fixture(); original=subject.residual_coordinates
        def incomplete(*args,**kwargs):
            W,T,sZ,receipt=original(*args,**kwargs)
            receipt['teacher_refreshed_after_final_frame']=False
            return W,T,sZ,receipt
        with mock.patch.object(subject,'residual_coordinates',side_effect=incomplete):
            with self.assertRaises(ValueError): initialize(x)
        self.assertNotIn('field_initialization_returns',x.ledger.counts)

    def test_zero_final_teacher_scale_rejected_without_clamp_or_retry(self):
        x=fixture(); original=subject._teacher_rows
        def zero_rows(*args,**kwargs):
            return {cid:torch.zeros_like(t) for cid,t in original(*args,**kwargs).items()}
        with mock.patch.object(subject,'_teacher_rows',side_effect=zero_rows):
            with self.assertRaises(IncompleteFit) as error: initialize(x)
        self.assertEqual(error.exception.reason,'INCOMPLETE_FIELD_RESIDUAL_SCALE')
        self.assertNotIn('field_initialization_returns',x.ledger.counts)


if __name__=='__main__':
    unittest.main()
