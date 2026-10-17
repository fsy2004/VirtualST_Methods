"""Handwritten I/O fixtures and stub calls only; no optimizer or actual payload."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.he_st_native_execution_v001 import card
from virtualst.he_st_native_execution_v001.artifacts import ArtifactStore
from virtualst.he_st_native_execution_v001.contracts import ARM_IDS, CASES, FIT_CASES, SCORE_CASES, ExecutionError
from virtualst.he_st_native_execution_v001.fixture_backend import FixtureBackend
from virtualst.he_st_native_execution_v001.runner import run_pipeline


REPO=Path(__file__).resolve().parents[2]
WORK=REPO/'work/method_construction_20261016/he_st_native_execution_v001/runner'
RUN=Path(os.environ.get('VIRTUALST_RUNNER_TEST_ROOT',str(WORK/'manual_unclaimed')))


def _write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=value if isinstance(value,bytes) else json.dumps(value,sort_keys=True).encode()
    with path.open('xb') as stream: stream.write(raw)
    return dict(path=path.relative_to(REPO).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def fixture(name,stages=('cuda_interface','fit_predict_score'),genes=('G1','G2'),limits=None):
    root=RUN/name
    if root.exists(): raise RuntimeError('Test fixture output already exists: '+str(root))
    root.mkdir(parents=True)
    cases=[]
    for case_id in CASES:
        refs={kind:_write(root/'inputs'/case_id/(kind+'.txt'),
              ('new handwritten '+kind+' '+case_id+'\n').encode()) for kind in ('image','selection','counts')}
        cases.append(dict(case_id=case_id,role='fit' if case_id in FIT_CASES else 'score',source_key='source_'+case_id,
                          width=28,height=28,window_side=14,orientation=1,expected_support_count=2,**refs))
    arms=[dict(id=arm,arm='mil' if i<3 else 'profile',adapt_late=i>=2,
               token_retention='cls_broadcast' if i==0 else 'patch') for i,arm in enumerate(ARM_IDS)]
    proposal=dict(data_roles=dict(fitting=list(FIT_CASES),adaptive_scoring=list(SCORE_CASES)),arms=arms,
        primary=dict(target_percent=30,minimum_useful_percent_strictly_greater_than=20,
                     hard_case_win_requirement=None,strongest_internal_primary_veto=False))
    proposal_path=root/'proposal.json';_write(proposal_path,proposal)
    marker=root/'source_marker.py';_write(marker,b'# New literal fixture source, no model or input reading.\n')
    card_path=root/'card.json'
    value=card.prepare_card(REPO,proposal_path,card_path,mode='fixture',fixture_manifest=dict(
        fixture_root=root.relative_to(REPO).as_posix(),cases=cases,panel=dict(gene_ids=list(genes)),
        assay='constructed native captured counts',support='constructed selected rows'),
        source_paths=dict(sources=[marker.relative_to(REPO).as_posix()]),limits=limits)
    release=dict(schema=card.RELEASE_SCHEMA,mode='fixture',backend_kind='constructed',card_id=value['card_id'],
                 card_file_sha256=hashlib.sha256(card_path.read_bytes()).hexdigest(),source_digest=value['source_digest'],
                 allowed_stages=list(stages))
    release_path=root/'release.json';_write(release_path,release)
    permit=card.validate_release(REPO,card_path,release_path,stage='cuda_interface',backend_kind='constructed')
    return permit,root/'output'


class RunnerChecks(unittest.TestCase):
    def test_empty_graph_roundtrip_is_unavailable(self):
        class EmptyGraph(FixtureBackend):
            def _metadata(self,case_id,permit):
                item=super()._metadata(case_id,permit)
                if case_id=='E1':item['neighbor_pairs']=[]
                return item
        permit,out=fixture('empty_graph');result=run_pipeline(permit,EmptyGraph(constructed=True))
        store=ArtifactStore(out,permit.card)
        score=store.read_json(result['case_scores']['E1'])
        self.assertEqual(score['neighbors']['status'],'NO_COMMON_OBSERVED_EDGE')
        self.assertEqual(score['neighbors']['edges'],0)
        self.assertTrue(all(row['spatial_difference_mse'] is None for row in score['arms'].values()))

    def test_complete_five_twenty_original_held_once(self):
        permit,out=fixture('full',genes=('GENE1','G2'))
        backend=FixtureBackend(constructed=True)
        result=run_pipeline(permit,backend)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(len(result['models']),5)
        self.assertEqual(sum(map(len,result['predictions'].values())),20)
        fits=[i for i,x in enumerate(backend.calls) if x[0]=='fit']
        predicts=[i for i,x in enumerate(backend.calls) if x[0]=='predict']
        held=[(i,x[1]) for i,x in enumerate(backend.calls) if x[0]=='held']
        self.assertLess(max(fits),min(predicts));self.assertLess(max(predicts),min(i for i,_ in held))
        self.assertEqual([case for _,case in held],list(SCORE_CASES))
        self.assertEqual(backend.calls.count(('close_fitting',)),1)
        self.assertEqual(json.loads((out/'card.json').read_text()),permit.card)
        store=ArtifactStore(out,permit.card)
        for ref in result['models'].values():
            model=store.verify_ref(ref);self.assertTrue(model['optimization_limited'])
        for case in SCORE_CASES:
            meta,Y,M=store.read_truth(result['truths'][case])
            self.assertEqual(Y[0,0],0.);self.assertTrue(M[0,0]);self.assertFalse(M[1,1]);self.assertTrue(np.isnan(Y[1,1]))
            for ref in result['predictions'][case].values():store.verify_ref(ref)
        aggregate=store.read_json(result['aggregate'])
        self.assertEqual(aggregate['case_ids'],list(SCORE_CASES))
        self.assertTrue(aggregate['primary']['minimum_is_strict'])
        events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
        self.assertEqual([row['index'] for row in events],list(range(len(events))))
        barrier=next(row['index'] for row in events if row['stage']=='ALL_PREDICTIONS_SEALED')
        self.assertTrue(all(row['index']>barrier for row in events if row['stage']=='HELD_COUNTS_OPENED'))
        self.assertEqual(result['costs']['counts']['constructed_fit_stubs'],5)
        self.assertEqual(result['costs']['counts']['constructed_prediction_stubs'],20)

    def test_cuda_failure_preserved_and_retry_rejected(self):
        class Failed(FixtureBackend):
            def cuda_interface(self,*args):
                super().cuda_interface(*args);return dict(status='FAIL')
        permit,out=fixture('cuda_failure');backend=Failed(constructed=True)
        with self.assertRaisesRegex(ExecutionError,'CUDA_INTERFACE_FAILED'):run_pipeline(permit,backend)
        self.assertEqual(backend.calls[0],('cuda',));self.assertFalse(any(x[0]=='held' for x in backend.calls))
        self.assertTrue((out/'failure.json').is_file());self.assertFalse((out/'finalresult.json').exists())
        before=list(backend.calls)
        with self.assertRaisesRegex(ExecutionError,'OUTPUT_ALREADY_CLAIMED'):run_pipeline(permit,backend)
        self.assertEqual(backend.calls,before)

    def test_cuda_only_stage_has_no_fitting(self):
        permit,out=fixture('cuda_only',stages=('cuda_interface',));backend=FixtureBackend(constructed=True)
        result=run_pipeline(permit,backend)
        self.assertEqual(result['status'],'PASS_STAGE');self.assertEqual(backend.calls,[('cuda',)])
        self.assertFalse((out/'seal.json').exists())

    def test_guard_before_lease_backend_and_input(self):
        backend=FixtureBackend(constructed=True)
        with patch.object(card,'acquire_lease',side_effect=AssertionError('lease touched')):
            with self.assertRaisesRegex(ExecutionError,'INVALID_PERMIT'):run_pipeline(object(),backend)
        self.assertEqual(backend.calls,[])
        permit,out=fixture('bad_backend');backend.constructed_backend=False
        with patch.object(card,'acquire_lease',side_effect=AssertionError('lease touched')):
            with self.assertRaisesRegex(ExecutionError,'BACKEND_MODE_MISMATCH'):run_pipeline(permit,backend)
        self.assertFalse(out.exists())

    def test_parent_lease_reuse_and_tamper(self):
        permit,out=fixture('parent_lease',stages=('cuda_interface',))
        lease=card.acquire_lease(permit)
        with patch.object(card,'acquire_lease',side_effect=AssertionError('second lease')):
            self.assertEqual(run_pipeline(permit,FixtureBackend(constructed=True),lease=lease)['status'],'PASS_STAGE')
        permit2,out2=fixture('lease_tamper',stages=('cuda_interface',));lease2=card.acquire_lease(permit2)
        lease2['nonce']='0'*48
        with self.assertRaisesRegex(ExecutionError,'LEASE_REJECTED'):
            run_pipeline(permit2,FixtureBackend(constructed=True),lease=lease2)
        self.assertFalse((out2/'events.jsonl').exists())

    def test_model_tamper_barrier_blocks_held(self):
        class Tamper(FixtureBackend):
            def close(self):
                super().close()
                path=self.output/'deployment'/ARM_IDS[0]/'literal_state.json'
                path.write_bytes(path.read_bytes()+b' ')
            def fit(self,arm,context,permit,output,ledger):
                self.output=output;return super().fit(arm,context,permit,output,ledger)
        permit,out=fixture('model_tamper');backend=Tamper(constructed=True)
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):run_pipeline(permit,backend)
        self.assertFalse(any(x[0]=='held' for x in backend.calls));self.assertFalse((out/'seal.json').exists())

    def test_prediction_tamper_barrier_blocks_held(self):
        class Tamper(FixtureBackend):
            def close(self):
                super().close();path=self.output/'predictions'/SCORE_CASES[0]/(ARM_IDS[0]+'.npz')
                if path.exists():path.write_bytes(path.read_bytes()+b'x')
            def predict(self,arm,result,case,permit,output,ledger):
                self.output=output;return super().predict(arm,result,case,permit,output,ledger)
        permit,out=fixture('prediction_tamper');backend=Tamper(constructed=True)
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):run_pipeline(permit,backend)
        self.assertFalse(any(x[0]=='held' for x in backend.calls))

    def test_prediction_source_panel_order_and_card_rejected(self):
        for label,change in [('source',lambda item:item.update(source_key='wrong')),
                             ('gene_order',lambda item:item.update(gene_ids=tuple(reversed(item['gene_ids'])))),
                             ('input',lambda item:item.update(input_identity='0'*64)),
                             ('nonfinite',lambda item:item['mean'].__setitem__((0,0),np.nan))]:
            class Bad(FixtureBackend):
                def predict(self,*args):
                    item=super().predict(*args);change(item);return item
            permit,out=fixture('bad_'+label);backend=Bad(constructed=True)
            with self.assertRaises(ExecutionError):run_pipeline(permit,backend)
            self.assertFalse(any(x[0]=='held' for x in backend.calls));self.assertFalse((out/'finalresult.json').exists())

    def test_mask_drop_cannot_produce_primary(self):
        class MaskDrop(FixtureBackend):
            def load_held(self,*args):
                truth=super().load_held(*args);truth.M[0,0]=False;return truth
        permit,out=fixture('mask_drop');backend=MaskDrop(constructed=True)
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):run_pipeline(permit,backend)
        self.assertEqual([x for x in backend.calls if x[0]=='held'],[('held','E1')])
        self.assertFalse((out/'aggregate.json').exists());self.assertFalse((out/'finalresult.json').exists())

    def test_optimization_limited_is_valid_nonfinite_state_is_not(self):
        permit,out=fixture('stalled');backend=FixtureBackend(constructed=True,fit_status='STALLED_LINE_SEARCH')
        self.assertEqual(run_pipeline(permit,backend)['status'],'PASS')
        permit2,out2=fixture('bad_state');bad=FixtureBackend(constructed=True,fit_status='NONFINITE')
        with self.assertRaisesRegex(ExecutionError,'FIT_STATE_INVALID'):run_pipeline(permit2,bad)
        self.assertFalse(any(x[0] in ('predict','held') for x in bad.calls))

    def test_artifact_path_and_repin_ancestry_rejected(self):
        permit,out=fixture('repin');result=run_pipeline(permit,FixtureBackend(constructed=True))
        store=ArtifactStore(out,permit.card)
        bad=deepcopy(result['models'][ARM_IDS[0]]);bad['path']='../outside'
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):store.verify_ref(bad)
        bad=deepcopy(result['models'][ARM_IDS[0]]);bad['card_id']='0'*64
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):store.verify_ref(bad)
        ref=result['predictions']['E1'][ARM_IDS[0]];path=out/ref['path'];value=json.loads(path.read_text())
        value['source_digest']='0'*64;path.write_text(json.dumps(value),encoding='utf-8')
        repinned=store.pin(path,'prediction',case_id='E1',arm_id=ARM_IDS[0])
        with self.assertRaisesRegex(ExecutionError,'ARTIFACT_INVALID'):store.verify_ref(repinned)

    def test_array_bound_checks_header_before_allocation(self):
        permit,out=fixture('array_cap',stages=('cuda_interface',))
        lease=card.acquire_lease(permit);store=ArtifactStore(out,permit.card)
        path=out/'oversized.npz'
        with path.open('xb') as stream:np.savez(stream,mean=np.zeros((2,2),dtype=np.float64))
        pin=store.pin(path);store.limits['max_array_bytes']=16
        with patch.object(np,'load',side_effect=AssertionError('allocation before bound')):
            with self.assertRaisesRegex(ExecutionError,'ARTIFACT_LIMIT'):
                store.read_arrays(pin,{'mean':((2,2),np.float64)})

    def test_json_budget_rejected_before_terminal_write(self):
        permit,out=fixture('json_budget',stages=('cuda_interface',))
        card.acquire_lease(permit);store=ArtifactStore(out,permit.card)
        store.bound_output();store.limits['max_output_bytes']=store.accounted_bytes+1
        with self.assertRaisesRegex(ExecutionError,'OUTPUT_LIMIT'):
            store.json('finalresult.json',dict(status='PASS'),'result')
        self.assertFalse((out/'finalresult.json').exists())


if __name__=='__main__':unittest.main(verbosity=2)
