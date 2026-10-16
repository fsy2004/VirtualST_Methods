"""Vertical slice on invented native counts/H; never a real-data invocation."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.contract import (
    ALL_CASE_IDS,FIT_CASE_IDS,EVAL_CASE_IDS,SIX_GENE_IDS,PilotImageCase,SixGeneCounts)
from virtualst.method_construction_20261016.query_pilot_v001.learning import WeightedPCAProjection
from virtualst.method_construction_20261016.query_pilot_v001.runner import PilotBudget
from virtualst.method_construction_20261016.query_sampling_v001.features import fit_h_projection
from virtualst.method_construction_20261016.query_sampling_v001.runner import (
    WORK_ROOT,ARMS,run_constructed_sampling,run_sampling_pilot,_fitting_truth,_fitting_observation)
from virtualst.method_construction_20261016.query_sampling_v001.release import verify_sampling_release
from test_real_adapter import make_fixture


def constructed_inputs(output,*,held_scale=1,unexpected_missing=False,tamper_last=False):
    images,coverage,counts={},{},{}
    rng=np.random.default_rng(20261017);calls=[]
    grid=np.array([(x,y) for y in range(2) for x in range(3)],dtype=np.int64)
    ids=tuple(f'{x}x{y}' for x,y in grid)
    for k,c in enumerate(ALL_CASE_IDS):
        provenance={'execution_kind':'constructed_fixture'}
        h=rng.normal(size=(6,768))/10
        images[c]=PilotImageCase(c,'invented_source:'+c,ids,grid,h,'invented_H:'+c,'invented_encoder',provenance)
        x,y=grid.T
        values=np.column_stack(((x+k)%4,(y+1)%3,(2*x+y+k)%5,(k+y)%4,(x+y)%3,np.ones(6)))
        genes=SIX_GENE_IDS
        if c=='A1':
            selected=[i for i,g in enumerate(genes) if g!='CD3E']
            values=values[:,selected];genes=tuple(genes[i] for i in selected)
        counts[c]=SixGeneCounts(c,images[c].source_group,ids,genes,values,np.ones(values.shape,bool),
            'invented_counts:'+c,provenance)
        coverage[c]=counts[c].coverage
    projection=fit_h_projection({c:images[c] for c in FIT_CASE_IDS},evidence_kind='constructed')
    def fit(c):
        if c not in FIT_CASE_IDS:
            raise AssertionError('A1/eval counts requested for fitting')
        calls.append('fit:'+c);return counts[c]
    def opened(c,barrier,allowed_designs):
        if c not in EVAL_CASE_IDS:
            raise AssertionError('Invalid held case')
        barrier.verify();calls.append('open:'+c)
        if len(list((output/'models').iterdir()))!=7:
            # projection is2files; the other5 models are5directories.
            raise AssertionError('All models must persist before held decode')
        actual=counts[c]
        actual=replace(actual,counts=actual.counts*held_scale)
        if unexpected_missing and c=='F1':
            values=actual.counts.copy();mask=actual.observed.copy();values[0,0]=np.nan;mask[0,0]=False
            actual=replace(actual,counts=values,observed=mask)
        class Bank:
            def observe(self,request):
                if request.geometry_fingerprint not in allowed_designs:
                    raise AssertionError('Unknown acquisition design')
                if tamper_last and c=='H1':
                    with (output/'models/projection.npz').open('ab') as stream:
                        stream.write(b'invented postseal mutation')
                calls.append('observe:'+c)
                return _fitting_observation(request,actual)
            def truth_for_evaluation(self,design,*,predictions_path,expected_sha256):
                if sha256(Path(predictions_path).read_bytes()).hexdigest()!=expected_sha256:
                    raise AssertionError('Prediction receipt must be persisted before full truth')
                calls.append('truth:'+c)
                return _fitting_truth(design,actual)
        return Bank()
    return SimpleNamespace(images=images,coverage=coverage,projection=projection,
        load_fitting_counts=fit,open_held_case=opened),calls


class SamplingVerticalSlice(unittest.TestCase):
    def setUp(self):
        WORK_ROOT.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=WORK_ROOT,prefix='vertical-')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def test_constructed_complete_barrier_fit_costs_and_separate_scoring(self):
        output=self.root/'complete';inputs,calls=constructed_inputs(output)
        result=run_constructed_sampling(inputs,output)
        self.assertEqual(result['status'],'SAMPLING_CONSTRUCTED_COMPLETE')
        self.assertFalse(result['scientific_evidence']);self.assertTrue(result['raw_unclipped'])
        self.assertEqual(result['costs']['fit_object_count'],5)
        self.assertEqual(result['costs']['learned_component_count'],6)
        self.assertEqual(result['costs']['closed_solves'],4)
        self.assertEqual(result['costs']['scientific_fit_count'],0)
        self.assertEqual(result['costs']['inherited_projection_fitting_objects'],2)
        self.assertEqual(set(result['primary_source_equal_design_MSE']),set(ARMS))
        self.assertEqual(result['coverage']['A1']['n_eligible'],0)
        self.assertFalse(any(c.endswith('A1') for c in calls))
        self.assertEqual([c for c in calls if c.startswith('open:')],['open:'+c for c in EVAL_CASE_IDS])
        for c in EVAL_CASE_IDS:
            self.assertLess(calls.index('open:'+c),calls.index('observe:'+c))
            self.assertLess(calls.index('observe:'+c),calls.index('truth:'+c))
            self.assertIn('separate_full_truth_scoring:'+c,[s['stage'] for s in result['costs']['stages']])
        saved=json.loads((output/'result.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['costs']['final_total_output_bytes'],sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))

    def test_unexpected_sparse_missingness_fails_without_population_rescue(self):
        output=self.root/'missing';inputs,calls=constructed_inputs(output,unexpected_missing=True)
        with self.assertRaisesRegex(ValueError,'Missing endpoint'):
            run_constructed_sampling(inputs,output)
        self.assertFalse((output/'result.json').exists())
        failure=json.loads((output/'failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['costs']['fit_object_count'],5)
        self.assertNotIn('open:G2',calls)

    def test_last_case_cannot_tamper_with_preassay_artifact_before_scoring(self):
        output=self.root/'tamper';inputs,calls=constructed_inputs(output,tamper_last=True)
        with self.assertRaisesRegex(RuntimeError,'changed'):
            run_constructed_sampling(inputs,output)
        self.assertFalse((output/'result.json').exists());self.assertNotIn('truth:H1',calls)

    def test_postfit_cap_preserves_returned_fit_count_before_any_held_decode(self):
        output=self.root/'cap';inputs,calls=constructed_inputs(output)
        original=PilotBudget.check
        def check(budget,stage):
            if stage=='fit:packet_helper:after':
                raise RuntimeError('invented post-helper cap')
            return original(budget,stage)
        with patch.object(PilotBudget,'check',check),self.assertRaisesRegex(RuntimeError,'post-helper cap'):
            run_constructed_sampling(inputs,output)
        failure=json.loads((output/'failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['costs']['fit_object_count'],4)
        self.assertFalse(any(c.startswith('open:') for c in calls))

    def test_genuine_release_adapter_and_runner_on_fresh_invented_files(self):
        fixture_work=WORK_ROOT/'release_adapter';fixture_work.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixture_work,prefix='whole-invented-') as directory:
            root=Path(directory);path,digest=make_fixture(root)
            release=verify_sampling_release(path,digest,fixture_root=root);release.claim_output()
            with patch.object(WeightedPCAProjection,'fit',side_effect=AssertionError('Historical PCA must never refit')):
                result=run_sampling_pilot(release)
            self.assertEqual(result['status'],'SAMPLING_ACTUAL_COMPLETE')
            self.assertEqual(result['input_material_kind'],'invented_disk_fixture')
            self.assertFalse(result['scientific_evidence'])
            self.assertEqual(result['costs']['scientific_fit_count'],5)
            self.assertEqual(result['costs']['optimizer_updates'],0)
            self.assertEqual(result['costs']['closed_solves'],4)
            with self.assertRaisesRegex(RuntimeError,'consumed'):
                run_sampling_pilot(release)


if __name__=='__main__':
    unittest.main()
