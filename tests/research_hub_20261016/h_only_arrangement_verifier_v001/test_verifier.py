"""Invented-only contracts for the independent checker; no virtualst import."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'tools/research_hub_20261016/verify_h_only_arrangement_v001.py'
SPEC = importlib.util.spec_from_file_location('independent_arrangement_checker', SOURCE)
checker = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(checker)
WORK = ROOT / checker.CHECK_WORK / 'unitfixtures'


class GateChecks(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=WORK)
        self.repo = Path(self.temp.name)
        self.fixture = self.repo / checker.ADAPTER_WORK / 'invented'
        self.run = self.fixture / 'new_run'; self.run.mkdir(parents=True)
        self.config = self.fixture / 'config.json'; self.process = self.repo / 'process.json'
        self.data = {'execution_kind': 'constructed_fixture', 'output_dir': 'new_run',
            'protocol': None, 'resource_card': None, 'population_provenance': None,
            'cases': {c: {k: {'path': f'inputs/{c}/{k}', 'bytes': 1, 'sha256': '0'*64}
                          for k in ('features', 'selection', 'counts')} for c in checker.CASES}}
        self.data['cases']['A1']['counts'] = None
        self.write()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, exit_code=0, scientific=False, status='COMPLETE'):
        self.config.write_bytes(checker.encoded(self.data, newline=True))
        self.sha = sha256(self.config.read_bytes()).hexdigest()
        self.process.write_text(json.dumps({'exit_code': exit_code, 'config_sha256': self.sha, 'output_dir': str(self.run)}))
        (self.run / 'result.json').write_text(json.dumps({'status': status, 'scientific_evidence': scientific,
            'execution_kind': 'constructed_fixture', 'config_sha256': self.sha, 'bank_mode': 'constructed_tiny_not_real_bank'}))

    def gate(self):
        return checker.terminal_gate(self.repo, self.config, self.run, self.process, self.sha, self.fixture)

    def test_positive_fixture_gate_does_not_open_any_payload(self):
        with (patch.object(checker, 'numeric_archive', side_effect=AssertionError('payload')),
              patch.object(checker, 'verify_pin', side_effect=AssertionError('payload'))):
            self.assertTrue(self.gate()['fixture'])

    def test_gate_rejects_bool_nonzero_and_unfinished_before_config_or_payload(self):
        for code in (True, False, 1, None, '0'):
            self.write(exit_code=code)
            with patch.object(checker, 'verify_pin', side_effect=AssertionError('payload')):
                with self.assertRaisesRegex(ValueError, 'integer exit0'):
                    self.gate()

    def test_gate_wrong_process_sha_and_output_are_rejected(self):
        for updates in ({'config_sha256': '0'*64}, {'output_dir': str(self.fixture)}):
            process = json.loads(self.process.read_text()); process.update(updates)
            self.process.write_text(json.dumps(process))
            with self.assertRaisesRegex(ValueError, 'config/output'):
                self.gate()
            self.write()

    def test_complete_and_non_scientific_fixture_identity_required(self):
        for status, scientific in (('FAILED', False), ('COMPARATOR_UNAVAILABLE', False),
                                   ('FAIL_INCOMPLETE_EVALUATION', False), ('COMPLETE', True)):
            self.write(status=status, scientific=scientific)
            with self.assertRaisesRegex(ValueError, 'Complete result/evidence'):
                self.gate()

    def test_fixture_cannot_escape_with_a_single_data_pin(self):
        self.data['cases']['H1']['counts']['path'] = '../real.tsv.gz'; self.write()
        with self.assertRaisesRegex(ValueError, 'escape'):
            self.gate()

    def test_fixture_cannot_point_to_repo_real_data_or_actual_metadata(self):
        self.data['cases']['E1']['features']['path'] = 'C:/real/H.npz'; self.write()
        with self.assertRaisesRegex(ValueError, 'relative POSIX'):
            self.gate()
        self.data['cases']['E1']['features']['path'] = 'inputs/E1/H.npz'
        self.data['protocol'] = {'path': 'realprotocol'}; self.write()
        with self.assertRaisesRegex(ValueError, 'actual metadata'):
            self.gate()

    def test_exact_config_bytes_are_checked_before_inputs(self):
        self.config.write_bytes(self.config.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'exact bytes'):
            self.gate()

    def test_module_import_never_imports_numpy_torch_or_virtualst(self):
        script = """import builtins,runpy
original=builtins.__import__
def guard(name,*a,**kw):
 if name.split('.')[0] in ('numpy','torch','virtualst'): raise RuntimeError('forbidden import '+name)
 return original(name,*a,**kw)
builtins.__import__=guard
runpy.run_path(%r,run_name='import_only')
""" % str(SOURCE)
        run = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)


class ArithmeticChecks(unittest.TestCase):
    @staticmethod
    def design():
        ids = ('6x0', '0x0', '5x0', '1x0', '4x0', '9x3')
        xy = [(6,0), (0,0), (5,0), (1,0), (4,0), (9,3)]
        return checker.reconstruct_design('E1', ids, xy, {'support_ids': list(ids), 'gene_ids': list(checker.GENES)})

    def test_native_numeric_orientation_all15_pairs_and_unavailable_statuses(self):
        d = self.design()
        self.assertEqual([r['n_edges'] for r in d['rois']], [1,2,0])
        self.assertEqual([r['status'] for r in d['rois']], ['AVAILABLE','AVAILABLE','EDGE_EMPTY'])
        self.assertEqual(len(d['quartets']), 45)
        for i,j,g,h in d['quartets']:
            self.assertLess(d['xy'][i], d['xy'][j]); self.assertLess(g,h)
        self.assertEqual(set((g,h) for i,j,g,h in d['quartets'][:15]), set(checker.PAIRS))
        missing = checker.reconstruct_design('A1', d['ids'], d['xy'],
            {'support_ids': list(d['ids']), 'gene_ids': [g for g in checker.GENES if g != 'CD3E']})
        self.assertTrue(all(r['status'] == 'UNAVAILABLE_GENE_COVERAGE' for r in missing['rois']))
        self.assertEqual(len(missing['quartets']), 0)

    def test_roi_equal_weights_preserve_unequal_query_counts(self):
        d = self.design()
        self.assertAlmostEqual(math.fsum(d['weights']), 1)
        self.assertAlmostEqual(d['weights'][0], 1/30)
        self.assertAlmostEqual(d['weights'][15], 1/60)

    def test_independent_stable_loss_and_roi_equal_not_query_equal(self):
        import numpy as np
        d = self.design(); counts = np.ones((6,6)); observed = np.ones((6,6),bool)
        T = [1.]*15 + [0.]*30
        score = checker.score_case(d, counts, observed, {a:T for a in checker.ARMS})
        l1 = checker.softplus(-1) + checker.softplus(1); l0 = 2*math.log(2)
        self.assertAlmostEqual(score['arms']['field']['risk'], (l1+l0)/2)
        self.assertNotAlmostEqual(score['arms']['field']['risk'], (l1+2*l0)/3)
        self.assertEqual(checker.softplus(1000), 1000)
        self.assertEqual(checker.softplus(-1000), 0)

    def test_all_four_entries_mask_required_unknown_preserves_query_mass(self):
        import numpy as np
        d=self.design(); counts=np.ones((6,6)); observed=np.ones((6,6),bool)
        for cell in ((d['quartets'][0][0],0), (d['quartets'][0][0],1),
                     (d['quartets'][0][1],0), (d['quartets'][0][1],1)):
            obs=observed.copy(); obs[cell]=False; counts2=counts.copy(); counts2[cell]=np.nan
            score=checker.score_case(d,counts2,obs,{a:[0.]*45 for a in checker.ARMS})
            self.assertEqual(score['status'],'UNOBSERVED'); self.assertIsNone(score['arms']['field']['risk'])
            self.assertEqual(score['n_declared_quartets'],45); self.assertGreater(score['n_unobserved_quartets'],0)
            self.assertEqual(score['arms']['field']['rois'][0]['status'],'UNOBSERVED')

    def test_observed_double_zero_has_true_zero_and_retains_mass(self):
        import numpy as np
        d=self.design(); score=checker.score_case(d,np.zeros((6,6)),np.ones((6,6),bool),{a:[1000.]*45 for a in checker.ARMS})
        self.assertEqual(score['status'],'SCORED'); self.assertEqual(score['arms']['field']['risk'],0)
        self.assertEqual(score['n_observed_zero_product_quartets'],45)

    def cases(self):
        return {c:{'status':'SCORED','arms':{a:{'risk':.7 if a=='field' else 1.} for a in checker.ARMS}}
                for c in checker.HELD}

    def test_screen_each_control_strict_each_source_and_zero_null(self):
        cases=self.cases(); self.assertEqual(checker.summarize(cases)['screen'],'PASS')
        cases['E1']['arms']['mean_only']['risk']=.6
        self.assertEqual(checker.summarize(cases)['screen'],'FAIL')
        cases=self.cases()
        for c in cases.values(): c['arms']['direct_pair']['risk']=0.
        result=checker.summarize(cases); self.assertEqual(result['screen'],'FAIL')
        self.assertIsNone(result['comparisons']['direct_pair']['relative_reduction'])

    def test_missing_source_control_and_quartet_cannot_pass(self):
        cases=self.cases(); del cases['H1']
        result=checker.summarize(cases); self.assertEqual(result['screen'],'UNASSESSED')
        self.assertTrue(all(v is None for v in result['primary'].values()))
        cases=self.cases(); cases['F1']['status']='UNOBSERVED'; cases['F1']['arms']['ppml_mean']=None
        self.assertEqual(checker.summarize(cases)['status'],'FAIL_INCOMPLETE_EVALUATION')
        cases=self.cases(); del cases['E1']['arms']['direct_pair']
        self.assertEqual(checker.summarize(cases)['screen'],'UNASSESSED')

    def test_observed_fractional_negative_and_nonfinite_counts_rejected(self):
        import numpy as np
        d=self.design()
        for bad in (-1.,.5,float('inf')):
            counts=np.ones((6,6)); i,j,g,h=d['quartets'][0]; counts[i,g]=bad
            with self.assertRaisesRegex(ValueError,'raw exact'):
                checker.score_case(d,counts,np.ones((6,6),bool),{a:[0.]*45 for a in checker.ARMS})

    def test_legacy_metadata_uses_case_source_when_roi_row_source_is_absent(self):
        # Fabricated JSON only; exercise both legacy and current row encodings.
        WORK.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root=Path(tmp); specs={c:{'source_group':checker.SOURCES[c], 'features':{}, 'selection':{},
                'counts':None, 'coverage':{}} for c in checker.CASES}
            original=root/'original.json'; original.write_text(json.dumps({'cases':specs}))
            designs={c:{'rois':[{'roi_id':c+':tile:0,0','status':'AVAILABLE'}]} for c in checker.CASES}
            paths=[]
            for c in checker.CASES:
                path=root/(c+'.json'); paths.append({'path':path.name})
                path.write_text(json.dumps({'case_id':c,'source_group':checker.SOURCES[c],
                    'coverage':{'case_id':c,'source_group':checker.SOURCES[c], 'query_ids':[c+':tile:0,0'],
                        'eligible':[True],'n_occupied':1,'n_eligible':1},'rois':[{'query_id':c+':tile:0,0'}]}))
            ctx={'fixture':False,'repo':root,'config':{'cases':specs,'population_provenance':{
                'original_config':{'path':original.name,'sha256':checker.ORIGINAL_SHA},'case_plan_metadata':paths}}}
            with patch.object(checker,'verify_pin',side_effect=lambda base,pin:base/pin['path']):
                self.assertEqual(checker.verify_legacy_population(ctx,designs)['status'],'EXACT_ORIGINAL_AVAILABLE_304_67_189')
                row=json.loads((root/'E1.json').read_text()); row['rois'][0]['source_group']='wrong-source'
                (root/'E1.json').write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError,'optional ROI source'):
                    checker.verify_legacy_population(ctx,designs)

    def test_core_and_release_canonical_encodings_are_distinct(self):
        obj={'unicode':'汉','array':[1,2]}
        self.assertNotEqual(checker.digest(obj),checker.release_digest(obj))
        self.assertEqual(checker.release_digest(obj),sha256((json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode()).hexdigest())

    def test_schema_roundtrip_keeps_none_and_fixed_weights(self):
        import numpy as np
        d=self.design(); score=checker.score_case(d,np.ones((6,6)),np.ones((6,6),bool),{a:[0.]*45 for a in checker.ARMS})
        checker.close(json.loads(json.dumps(score,allow_nan=False)),score,'score_roundtrip')
        d['rois'][0]['status']='UNAVAILABLE_COUNT_ROWS'
        self.assertEqual(d['rois'][0]['n_declared_quartets'],15)


if __name__ == '__main__':
    unittest.main()
