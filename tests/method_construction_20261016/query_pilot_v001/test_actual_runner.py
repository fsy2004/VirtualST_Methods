"""Production interfaces exercised on wholly invented on-disk inputs only."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_real_adapter import write_actual_format_fixture
from virtualst.method_construction_20261016.query_pilot_v001 import release
from virtualst.method_construction_20261016.query_pilot_v001.runner import (
    ActualPilotOptions,PilotBudget,run_actual_pilot)


def plain(value):
    if hasattr(value,'items'):
        return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [plain(v) for v in value]
    return value


def pin(path,root):
    payload=path.read_bytes()
    return {'path':path.relative_to(root).as_posix(),'bytes':len(payload),
            'sha256':sha256(payload).hexdigest()}


class ActualFormatEngine(unittest.TestCase):
    def setUp(self):
        release.WORK_ROOT.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=release.WORK_ROOT,prefix='invented-engine-')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        cases=write_actual_format_fixture(self.root,include_missing_row=False)
        self.config={'schema':release.SCHEMA,'execution_kind':release.EXECUTION_KIND,
            'cases':cases,'genes':list(release.SIX_GENE_IDS),'programs':plain(release.FIXED_PROGRAMS),
            'query':plain(release.FIXED_QUERY),'arms':list(release.ARMS),'options':plain(release.FIXED_OPTIONS),
            'output_dir':'one_invocation','source_pins':[
                pin(release.REPOSITORY/path,release.REPOSITORY) for path in release.required_source_paths()]}
        self.path=self.root/'wholly_invented_config.json'
        self.path.write_text(json.dumps(self.config,allow_nan=False),encoding='utf-8')
        digest=sha256(self.path.read_bytes()).hexdigest()
        self.verified=release.verify_actual_release(self.path,digest,fixture_root=self.root)
        self.verified.claim_output()

    def test_fixed_source_closure_and_production_options_are_the_same_contract(self):
        self.assertEqual(len(release.required_source_paths()),19)
        self.assertEqual(plain(asdict(ActualPilotOptions())),plain(release.FIXED_OPTIONS))
        self.assertEqual(len(self.verified.input_pins),23)

    def test_genuine_verified_format_runs_once_with_real_mode_fit_counters_and_lazy_truth(self):
        import virtualst.data as data
        original=data.load_her2st_counts;calls=[]
        output=self.verified.output_dir
        def observed_load(path,**kwargs):
            case=Path(path).name.split('.')[0]
            if case in ('E1','F1','G2','H1'):
                self.assertTrue((output/'prediction_barrier.json').is_file())
                self.assertEqual(len(list((output/'fields').glob('*.npz'))),48)
            else:
                self.assertFalse((output/'prediction_barrier.json').exists())
            calls.append(case)
            return original(path,**kwargs)
        with patch.object(data,'load_her2st_counts',observed_load):
            result=run_actual_pilot(self.verified)
            self.assertEqual(calls,['B1','C1','D1','E1','F1','G2','H1'])
            with self.assertRaisesRegex(RuntimeError,'consumed'):
                run_actual_pilot(self.verified)
            self.assertEqual(len(calls),7)
        self.assertEqual(result['status'],'ACTUAL_COMPLETE')
        self.assertEqual(result['execution_kind'],'actual_scientific')
        self.assertEqual(result['input_material_kind'],'invented_disk_fixture')
        self.assertFalse(result['scientific_evidence'])
        self.assertEqual(result['costs']['scientific_fit_count'],7)
        self.assertEqual(result['costs']['learned_component_count'],10)
        head=json.loads((output/'models/common_mean.json').read_text(encoding='utf-8'))
        steps=head['head']['fit_metadata']['accepted_steps']
        self.assertEqual(result['costs']['scientific_optimizer_updates'],steps)
        self.assertEqual(result['costs']['optimizer_updates'],steps)
        self.assertIn('excludes prior verifier',result['costs']['wall_start_boundary'])
        self.assertTrue((output/'invocation_started.json').exists())
        self.assertEqual(result['held_provider_read_cases'],('E1','F1','G2','H1'))
        self.assertEqual(result['coverage']['A1']['eligible_queries'],0)

    def test_postfit_failure_keeps_actual_counters_and_consumes_the_only_attempt(self):
        original=PilotBudget.check
        def cap(budget,stage):
            if stage=='common_full_feature_program_mean:after':
                raise RuntimeError('invented actual-format postfit cap')
            return original(budget,stage)
        with patch.object(PilotBudget,'check',cap),self.assertRaisesRegex(RuntimeError,'postfit cap'):
            run_actual_pilot(self.verified)
        output=self.verified.output_dir
        failure=json.loads((output/'failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['status'],'ACTUAL_FAILURE_NO_RETRY')
        self.assertEqual(failure['costs']['scientific_fit_count'],3)
        self.assertGreater(failure['costs']['scientific_optimizer_updates'],0)
        self.assertEqual(failure['held_provider_reads'],[])
        self.assertFalse((output/'result.json').exists())
        with self.assertRaisesRegex(RuntimeError,'consumed'):
            run_actual_pilot(self.verified)


if __name__=='__main__':
    unittest.main()
