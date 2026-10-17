"""Literal parent/API seams and explicit constructed CLI; no actual backend run."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from virtualst.he_st_native_execution_v001 import card
from virtualst.he_st_native_execution_v001.backend import RealBackend, finite_steps, initialize_and_anchor, _clean_slot
from virtualst.he_st_native_execution_v001.contracts import (CASES, FIT_CASES, SCORE_CASES, ARM_IDS,
    ExecutionError, Ledger, observation_gate, json_write)
from virtualst.he_st_native_execution_v001.cuda_stage import validate_evidence
from virtualst.he_st_native_execution_v001.runtime import verify_host_profile, TorchCostHooks
from virtualst.he_st_native_execution_v001.supervisor import cap_reason
from virtualst.he_st_native_execution_v001.artifacts import ArtifactStore, VALID_STATES
from virtualst.he_st_native_execution_v001.runner import run_pipeline
from virtualst.he_st_native_execution_v001.fixture_backend import FixtureBackend

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ['NATIVE_EXECUTION_ROOT_RUN'])
COUNTS = {'literal_step_calls':0,'literal_checkpoint_calls':0,'literal_backward_calls':0,
          'constructed_pipeline_calls':0,'CLI_subprocesses':0,'actual_backend_calls':0}


def fixture(name):
    directory = RUN/'fixtures'/name
    directory.mkdir(parents=True, exist_ok=False)
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
        with path.open('xb') as stream: stream.write(raw)
        return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    cases=[]
    for case_id in CASES:
        refs={kind:write(directory/'inputs'/case_id/(kind+'.txt'), ('handwritten literal '+kind).encode())
              for kind in ('image','selection','counts')}
        cases.append(dict(case_id=case_id,role='fit' if case_id in FIT_CASES else 'score',source_key='literal_'+case_id,
            width=28,height=28,window_side=14,orientation=1,expected_support_count=2,**refs))
    proposal=json.loads((ROOT/'experiments/HE_ST_NATIVE_ENGINEERING_20261017/proposal_config_v001.json').read_text())
    write(directory/'proposal.json',proposal)
    write(directory/'source.py',b'# handwritten fixture source declaration, no model.\n')
    value=card.prepare_card(ROOT,directory/'proposal.json',directory/'card.json',mode='fixture',fixture_manifest={
        'fixture_root':directory.relative_to(ROOT).as_posix(),'cases':cases,'panel':{'gene_ids':['G1','G2']},
        'assay':'constructed native counts','support':'constructed image bags'},
        source_paths={'sources':[(directory/'source.py').relative_to(ROOT).as_posix()]})
    write(directory/'release.json',dict(schema=card.RELEASE_SCHEMA,mode='fixture',backend_kind='constructed',
        card_id=value['card_id'],card_file_sha256=hashlib.sha256((directory/'card.json').read_bytes()).hexdigest(),
        source_digest=value['source_digest'],allowed_stages=['cuda_interface','fit_predict_score']))
    permit=card.validate_release(ROOT,directory/'card.json',directory/'release.json',stage='cuda_interface',backend_kind='constructed')
    return permit,directory


class ParentChecks(unittest.TestCase):
    def test_finite_limit_keeps_latest_accepted_checkpoint(self):
        for status in ('TIME_LIMIT','MAX_CG'):
            state={'q':0}; checkpoints=[]; ledger=Ledger()
            def checkpoint(out,index):
                COUNTS['literal_checkpoint_calls']+=1;checkpoints.append((index,state['q']))
            def step(index):
                COUNTS['literal_step_calls']+=1;state['q']=7
                return SimpleNamespace(status=status,accepted_head=True,accepted_image=False)
            result=finite_steps(step,maximum=4,budget=SimpleNamespace(check=lambda:None),checkpoint=checkpoint,ledger=ledger,default_status='MAX_OUTER')
            self.assertEqual(result.status,status);self.assertEqual(checkpoints,[(0,0),(1,7)])
            self.assertEqual(result.steps,1)

    def test_initializer_precedes_original_ridge_anchor(self):
        value={'alpha':0};calls=[]
        def initialize(learner,means,**kw):
            calls.append('initialize');learner['alpha']=13;return{'initialized':True}
        def capture(learner):
            calls.append('anchor');return dict(learner)
        metadata,anchor=initialize_and_anchor(value,[1.],initialize=initialize,capture=capture,
            seed=1,epsilon=.01,profile_perturbation=.2)
        self.assertEqual(calls,['initialize','anchor']);self.assertEqual(anchor['alpha'],13)

    def test_limit_status_seals_but_nonfinite_never_seals(self):
        permit,directory=fixture('status')
        lease=card.acquire_lease(permit);out=Path(lease['output']);store=ArtifactStore(out,permit.card)
        deployment=out/'deployment'/'literal';deployment.mkdir(parents=True)
        json_write(deployment/'literal_state.json',{'schema':'virtualst.native_execution_stub_model.v001','value':1})
        self.assertTrue({'MAX_CG','PROFILE_ROOT_LIMIT','IMAGE_GRADIENT_ZERO'} <= set(VALID_STATES))
        ref=store.model(ARM_IDS[0],{'artifact_dir':deployment,'status':'MAX_CG','state_valid':True})
        self.assertTrue(store.verify_ref(ref)['optimization_limited'])
        with self.assertRaises(ExecutionError):
            store.model(ARM_IDS[1],{'artifact_dir':deployment,'status':'NONFINITE','state_valid':True})

    def test_gate_rejects_swapped_mapping_before_observation(self):
        models={a:dict(kind='model',arm_id=a,card_id='c') for a in ARM_IDS}
        predictions={c:{a:dict(kind='prediction',arm_id=a,case_id=c,card_id='c') for a in ARM_IDS} for c in SCORE_CASES}
        predictions['E1'][ARM_IDS[0]]=predictions['F1'][ARM_IDS[0]]
        with self.assertRaises(ExecutionError):observation_gate('c',models,predictions,verify_ref=lambda ref:None)

    def test_cuda_evidence_rejects_nan_negative_and_bool(self):
        limits=dict(card.DEFAULT_LIMITS)
        evidence=dict(status='PASS',token_shape=[2,197,768],CPU64_head=True,
            gradient_l1={k:1. for k in ('local_tokens','mapped_context_tokens','late_attention','late_mlp','final_norm')},
            frozen_prefix_gradient_tensors=0,reload_max_absolute_error=0.,elapsed_seconds=1.,CUDA_peak_allocated_bytes=1024,
            calls=dict(base_loads=2,prefix_pairs=2,late_pairs=2,backward_calls=1,optimizer_updates=0,biological_RNA_reads=0))
        validate_evidence(evidence,limits)
        for key in ('reload_max_absolute_error','elapsed_seconds','CUDA_peak_allocated_bytes'):
            for bad in (float('nan'),-1,True):
                changed=deepcopy(evidence);changed[key]=bad
                with self.assertRaises(ExecutionError):validate_evidence(changed,limits)
        changed=deepcopy(evidence);changed['calls']['optimizer_updates']=False
        with self.assertRaises(ExecutionError):validate_evidence(changed,limits)

    def test_host_identity_and_measured_vs_nominal(self):
        expected=dict(hostname='frozenhost',os='OS',python_executable='/python',RAM_nominal_bytes=32*2**30,
            GPU_nominal_bytes=8*2**30,minimum_RAM_bytes=30*10**9,minimum_GPU_bytes=8*10**9)
        observed=dict(hostname='frozenhost',os='OS',python_executable='/python',measured_RAM_bytes=32*2**30-2**20,
            measured_GPU_bytes=8*2**30-4*2**20,GPU_name='GPU')
        verify_host_profile(expected,observed)
        for key in ('hostname','os','python_executable'):
            changed=dict(observed);changed[key]='other'
            with self.assertRaises(ExecutionError):verify_host_profile(expected,changed)
        with self.assertRaises(ExecutionError):verify_host_profile(dict(expected,GPU_name='different'),observed)

    def test_real_backend_refuses_fixture_before_runtime(self):
        permit,directory=fixture('refuse')
        with patch('virtualst.he_st_native_execution_v001.backend.ActualRuntime',side_effect=AssertionError('heavy call')):
            with self.assertRaises(ExecutionError):RealBackend().cuda_interface(permit,directory,Ledger())
        self.assertEqual(COUNTS['actual_backend_calls'],0)

    def test_explicit_cuda_only_does_not_use_fit_even_with_both_permissions(self):
        permit,directory=fixture('stageonly');backend=FixtureBackend(constructed=True)
        COUNTS['constructed_pipeline_calls']+=1
        result=run_pipeline(permit,backend,stage='cuda_interface')
        self.assertEqual(result['status'],'PASS_STAGE');self.assertEqual(backend.calls,[('cuda',)])

    def test_cli_refusal_and_owned_fixture_child(self):
        permit,directory=fixture('cli')
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1')
        base=[sys.executable,'-m','virtualst.he_st_native_execution_v001.cli']
        common=['--root',str(ROOT),'--card',str(directory/'card.json'),'--release',str(directory/'release.json')]
        COUNTS['CLI_subprocesses']+=1
        refused=subprocess.run(base+['run']+common,cwd=ROOT,env=env,capture_output=True,text=True,timeout=15)
        self.assertNotEqual(refused.returncode,0);self.assertFalse((directory/'output').exists())
        COUNTS['CLI_subprocesses']+=1
        completed=subprocess.run(base+['fixture']+common,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
        (directory/'CLI_stdout.txt').write_text(completed.stdout)
        (directory/'CLI_stderr.txt').write_text(completed.stderr)
        self.assertEqual(completed.returncode,0,completed.stderr)
        terminal=json.loads((directory/'output/supervisor_result.json').read_text())
        self.assertEqual(terminal['status'],'PASS');self.assertEqual(terminal['child_launches'],1)

    def test_bounded_checkpoint_cleanup_and_resource_limits(self):
        base=RUN/'cleanup';slot=base/'slot';slot.mkdir(parents=True)
        (slot/'unknown.txt').write_text('retain')
        with self.assertRaises(ExecutionError):_clean_slot(slot,base)
        self.assertTrue((slot/'unknown.txt').exists())
        with self.assertRaises(ExecutionError):_clean_slot(base,base)
        limits=dict(total_wall_seconds=5,process_RSS_bytes=10,max_output_bytes=20)
        self.assertIsNone(cap_reason(5,10,20,limits));self.assertEqual(cap_reason(6,0,0,limits),'OUTER_WALL_CAP')

    def test_transfer_hooks_preserve_literal_CPU_gradient(self):
        import torch
        ledger={};value=torch.tensor([1.,2.],requires_grad=True)
        original=torch.Tensor.to
        with TorchCostHooks(torch,ledger):
            loss=value.to(dtype=torch.float64).square().sum()
            COUNTS['literal_backward_calls']+=1;loss.backward()
        torch.testing.assert_close(value.grad,torch.tensor([2.,4.]),rtol=0,atol=0)
        self.assertIs(torch.Tensor.to,original)


if __name__=='__main__':unittest.main(verbosity=2)
