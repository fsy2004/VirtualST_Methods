"""Genuine NEW verifier->runner chain using wholly invented disk fixtures."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import test_real_adapter as fixture
from virtualst.method_construction_20261016.query_joint_design_v001 import release
from virtualst.method_construction_20261016.query_joint_design_v001.runner import run_joint_development
from virtualst.method_construction_20261016.query_joint_design_v001 import runner
from virtualst.method_construction_20261016.query_pilot_v001.learning import WeightedPCAProjection


class JointActualFormatRunnerChecks(unittest.TestCase):
    def new_fixture(self):
        release.FIXTURE_ROOT.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=release.FIXTURE_ROOT,prefix='runner_')
        self.addCleanup(temporary.cleanup);root=Path(temporary.name)
        path,digest=fixture.make_fixture(root)
        verified=release.verify_joint_release(path,digest,fixture_root=root);verified.claim_output()
        return verified

    def test_new_complete_pipeline_seal_sparse_prediction_score_and_costs(self):
        verified=self.new_fixture()
        with patch.object(WeightedPCAProjection,'fit',side_effect=AssertionError('HistoricalPCA must not refit')):
            result=run_joint_development(verified)
        self.assertEqual(result['status'],'JOINT_ACTUAL_COMPLETE');self.assertFalse(result['scientific_evidence'])
        self.assertEqual(result['input_material_kind'],'invented_disk_fixture')
        self.assertEqual(result['costs']['fit_object_count'],7)
        self.assertEqual(result['costs']['learned_component_count'],11)
        self.assertEqual(result['costs']['closed_solves'],3)
        self.assertEqual(result['costs']['new_AdamW_updates'],0)
        self.assertEqual(result['costs']['genuine_scientific_fitting_objects'],0)
        self.assertEqual(result['costs']['optimizer_updates'],result['costs']['projected_gradient_accepted_steps'])
        self.assertEqual(result['held_simulator_decoded_once_cases'],['E1','F1','G2','H1'])
        self.assertEqual(set(result['primary_source_equal_design_MSE']),set(release.ARMS))
        seal=result['events'].index('ALL_H_MODEL_DESIGNS_SEALED_BEFORE_HELD_DECODE')
        for c in ('E1','F1','G2','H1'):
            self.assertLess(seal,result['events'].index('isolated_held_simulator:'+c))
            self.assertTrue((verified.output_dir/'predictions'/(c+'_predictions.json')).is_file())
        for arm,value in result['primary_source_equal_design_MSE'].items():
            expected=np.mean([result['source_risks'][c][arm] for c in ('E1','F1','G2','H1')])
            self.assertEqual(value,expected)
        self.assertEqual(result['coverage']['A1']['n_eligible'],0)
        self.assertTrue((verified.output_dir/'result.json').is_file())
        with self.assertRaises(RuntimeError):run_joint_development(verified)

    def test_completed_source_objects_are_charged_before_later_fitting_failure(self):
        verified=self.new_fixture();real=runner.fit_moment_shapes;calls=0
        def fail_second(*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls==2:raise RuntimeError('Deliberate invented second-source solver failure')
            return real(*args,**kwargs)
        with patch.object(runner,'fit_moment_shapes',side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError,'Deliberate invented'):run_joint_development(verified)
        failure=json.loads((verified.output_dir/'failure.json').read_text())
        self.assertEqual(failure['costs']['fit_object_count'],4)
        self.assertEqual(failure['costs']['learned_component_count'],5)
        self.assertEqual(failure['held_simulator_open_cases'],[])
        self.assertFalse(failure['complete_primary_saved'])
        self.assertFalse((verified.output_dir/'result.json').exists())


if __name__=='__main__':unittest.main()
