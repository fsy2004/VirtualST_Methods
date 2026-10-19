"""Local own-family complete comparison and strict evidence/gradient transactions."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref
import torch
from study_fixture import (make_cases,make_slide,make_plan,study_config,fitting_loader,
    held_loader,truth_for,BASE_REFERENCE,backbone_factory,config)
from virtualst.native_response_study_v001.contracts import ARM_IDS,StudyPlan,StudyConfig,ResponseFitConfig
from virtualst.native_response_study_v001.resources import StudyLedger
from virtualst.native_response_study_v001 import runner
from virtualst.native_response_study_v001.evaluation import score_saved

class LocalStudyIntegrationTests(unittest.TestCase):
    def test_actual_four_independent_fits_serial_reload_seal_truth_and_fresh_saved_only_rescore(self):
        plan=make_plan();loaded=[];calls=[];original_load=runner.load_h_only
        def observe_load(*args,**kwargs):
            result=original_load(*args,**kwargs);model=result[0] if isinstance(result,tuple) else result
            loaded.append(weakref.ref(model));return result
        with tempfile.TemporaryDirectory(prefix='own_response_study_') as temporary:
            directory=Path(temporary)/'study'
            def read_truth(case_id):
                self.assertTrue((directory/'predictions/manifest.json').is_file())
                self.assertTrue(all(ref() is None for ref in loaded),'No loaded model may remain at held-truth access')
                calls.append(case_id);return truth_for(plan.case(case_id))
            with patch.object(runner,'load_h_only',side_effect=observe_load):
                result=runner.run_study(plan,fitting_loader=fitting_loader,held_loader=held_loader,
                    truth_reader=read_truth,backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,
                    config=study_config(),output_directory=directory,device='cpu')
            self.assertTrue(result['complete'],result)
            self.assertEqual(calls,list(plan.held_case_ids));self.assertEqual(len(loaded),4)
            self.assertTrue(all(ref() is None for ref in loaded))
            self.assertEqual(set(result['fit_reports']),set(ARM_IDS))
            for arm in ARM_IDS:self.assertEqual(result['fit_reports'][arm]['costs']['optimizer_committed'],3)
            self.assertEqual(result['factory_counts']['fit']['returned'],8)
            self.assertEqual(result['factory_counts']['reload']['returned'],8)
            self.assertEqual(result['report'],score_saved(result['evaluation_directory']))
            self.assertTrue((directory/'study_report.json').is_file())
            self.assertFalse((directory/'FAILED.json').exists())
            # Independent process uses saved evidence only: fit/model loaders forbidden.
            output=Path(temporary)/'rescore.json'
            code=f"""from pathlib import Path
import json
from unittest.mock import patch
from virtualst.native_response_study_v001.evaluation import score_saved
evaluation_directory=Path({str(result['evaluation_directory'])!r})
output_path=Path({str(output)!r})
assert evaluation_directory.resolve()==Path({str(directory/'evaluation')!r}).resolve()
assert output_path.parent.resolve()==Path({str(temporary)!r}).resolve()
assert output_path.name=='rescore.json'
with patch('virtualst.native_response_v002.training.fit_response',side_effect=RuntimeError('forbidden fit')),patch('virtualst.native_response_v002.persistence.load_h_only',side_effect=RuntimeError('forbidden model')):
    result=score_saved(evaluation_directory)
with output_path.open('x',encoding='utf-8') as stream:
    stream.write(json.dumps(result,sort_keys=True))
"""
            env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['OMP_NUM_THREADS']='1'
            process=subprocess.run([sys.executable,'-B','-c',code],env=env,capture_output=True,timeout=90)
            (Path(temporary)/'fresh_rescore_stdout.txt').write_bytes(process.stdout)
            (Path(temporary)/'fresh_rescore_stderr.txt').write_bytes(process.stderr)
            (Path(temporary)/'fresh_rescore_execution.json').write_text(
                json.dumps(dict(returncode=process.returncode,output=str(output.resolve())),indent=2))
            self.assertEqual(process.returncode,0,process.stderr.decode(errors='replace'))
            self.assertEqual(json.loads(output.read_text()),result['report'])

    def test_plan_and_opportunities_are_explicit_and_metadata_owned(self):
        plan=make_plan();metadata=plan.metadata();metadata['case_records'][0]['support_ids'].reverse()
        self.assertNotEqual(metadata,plan.metadata())
        self.assertEqual(StudyPlan.from_metadata(plan.metadata()).identity,plan.identity)
        with self.assertRaises(ValueError):make_plan(protocol_changes=dict(primary_contrast='MEAN_CASE_RELATIVE'))
        with self.assertRaises(ValueError):study_config(total_seconds=1.)
        self.assertEqual(set(study_config().arm_fit_configs),set(ARM_IDS))

    def test_required_zero_rhs_adjoint_failure_rolls_back_actual_training_and_keeps_live_receipt(self):
        from virtualst.native_response_v002 import model as model_module
        from virtualst.native_response_v002.training import fit_response
        original_parts=model_module.NativeResponseModel.response_parts
        original_solve=model_module.solve_response
        def no_response(self,*args,**kwargs):
            parts=original_parts(self,*args,**kwargs);parts['response']=parts['response']*0.;return parts
        def no_adjoint_budget(*args,**kwargs):
            kwargs['max_iterations']=0;return original_solve(*args,**kwargs)
        cases=make_cases();recipe=ResponseFitConfig(warmup_steps=0,initializer_steps=0,joint_steps=1,seconds=120.)
        with patch.object(model_module.NativeResponseModel,'response_parts',no_response),patch.object(model_module,'solve_response',side_effect=no_adjoint_budget):
            result=fit_response(cases[:2],(),backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,
                config=config(),fit_config=recipe,panel_size=4)
        self.assertIsNone(result.model,result.report)
        self.assertEqual(result.report['costs']['optimizer_rolled_back'],1)
        self.assertEqual(result.report['costs']['backwards_returned'],0)
        reports=[row['solver_report'] for row in result.report['forward_work_reports'] if row.get('solver_report')]
        self.assertTrue(any(report.get('backward',{}).get('calls_failed',0)>0 for report in reports))
        self.assertTrue(any(report.get('gradient_complete') is False for report in reports))

    def test_versioned_h_only_state_cannot_be_loaded_by_frozen_v001_before_factory(self):
        from virtualst.native_response_v002.model import NativeResponseModel
        from virtualst.native_response_v002.contracts import NativeImageEncoder
        from virtualst.native_response_v002.preprocessing import fit_preparation
        from virtualst.native_response_v002.persistence import save_h_only
        from virtualst.native_response_v001.persistence import load_h_only as old_load
        cases=make_cases();cfg=config()
        reference=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE,adapt_late=False)
        preparation=fit_preparation(cases[:2],reference,config=cfg,panel_size=4)
        adaptive=NativeImageEncoder(backbone_factory(BASE_REFERENCE),base_reference=BASE_REFERENCE)
        model=NativeResponseModel(adaptive,reference,preparation,config=cfg)
        with tempfile.TemporaryDirectory(prefix='response_version_') as temporary:
            destination=Path(temporary)/'v002';save_h_only(model,destination);calls=[]
            with self.assertRaises(ValueError):old_load(destination,backbone_factory=lambda *args:calls.append(args))
            self.assertEqual(calls,[])

    def test_ledger_preserves_terminal_failure_and_declares_sampled_resource_scope(self):
        with tempfile.TemporaryDirectory(prefix='response_resources_') as temporary:
            ledger=StudyLedger(Path(temporary)/'resources',seconds=10.,run_id='constructed')
            ledger.event('ENTRY','loader',unexposed_work='UNKNOWN')
            report=ledger.finish('INCOMPLETE',error_type='InventedFailure')
            self.assertEqual(report['opaque_loader_work'],'UNKNOWN_UNLESS_CALLER_EXPOSES_IT')
            self.assertIn(report['rss_status'],('UNAVAILABLE','SAMPLED_OWN_PROCESS_NOT_CONTINUOUS_OR_PROCESS_TREE_PEAK'))
            self.assertEqual(json.loads((ledger.directory/'summary.json').read_text())['status'],'INCOMPLETE')
            with self.assertRaises(ValueError):ledger.event('late','invalid')
