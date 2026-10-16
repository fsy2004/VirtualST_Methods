"""End-to-end DRAFT fixtures with eight ROLE names and wholly invented data."""
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.contract import (
    ALL_CASE_IDS,FIT_CASE_IDS,EVAL_CASE_IDS,SIX_GENE_IDS,PilotImageCase,SixGeneCounts,
)
from virtualst.method_construction_20261016.query_pilot_v001.barrier import BarrierViolation
from virtualst.method_construction_20261016.query_pilot_v001.runner import (
    WORK_ROOT,ARMS,PilotDraftOptions,PilotBudget,FAILURE_RECORD_RESERVE,
    run_constructed_pilot,_array_hash,_concat_batches,_commit_result,
)
from virtualst.method_construction_20261016.direct_query.ridge import QueryFeatureBatch
from hashlib import sha256


def fixture():
    images,counts,coverage={},{},{}
    for cidx,c in enumerate(ALL_CASE_IDS):
        width=4 if c=='E1' else 12 if c=='G2' else 8
        grid=np.array([(x,y) for x in range(width) for y in range(4)],dtype=np.int64)
        x,y=grid.T
        h=np.column_stack((x,y,(x*y)%5,np.full(len(x),cidx/7)))
        ids=tuple(f'{a}x{b}' for a,b in grid)
        provenance={'execution_kind':'constructed_fixture','catalogue':'synthetic coordinate catalogue, no actual patient values'}
        images[c]=PilotImageCase(c,'constructed-source:'+c,ids,grid,h,
            'constructed-H:'+c,'constructed-four-channel-encoder',provenance)
        values=np.column_stack(((x+cidx)%3,(y+1)%3,(x//2+1)%4,(y+cidx)%2,(x+y)%3,np.ones(len(x))))
        genes=SIX_GENE_IDS
        if c=='A1':
            columns=[i for i,g in enumerate(genes) if g!='CD3E']
            genes=tuple(genes[i] for i in columns);values=values[:,columns]
        rows=np.arange(len(ids))
        if c=='C1':
            rows=rows[1:]  # Predeclared absent row makes one tile unavailable.
        selected_ids=tuple(ids[i] for i in rows)
        values=values[rows].astype(float)
        counts[c]=SixGeneCounts(c,images[c].source_group,selected_ids,genes,values,
            np.ones(values.shape,bool),'constructed-counts:'+c,provenance)
        coverage[c]=counts[c].coverage
    return images,counts,coverage


class ConstructedPilotRunner(unittest.TestCase):
    def setUp(self):
        WORK_ROOT.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=WORK_ROOT,prefix='unit-runner-')
        self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        self.options=PilotDraftOptions(feature_width=4,n_components=2,mean_max_steps=5)

    def invoke(self,name,*,held_scale=1,unexpected_missing=False,tamper_after_first=False,
               tamper_on_last=False,unexpected_mean_row=False):
        images,counts,coverage=fixture();calls=[];output=self.directory/name
        def fit_provider(case):
            self.assertIn(case,FIT_CASE_IDS);calls.append('fit:'+case)
            if unexpected_mean_row and case=='C1':
                original=counts[case];values=original.counts.copy();observed=original.observed.copy()
                # C1:0x1 remains a declared count row, but lies in an already
                # ineligible ROI because C1:0x0 was absent in the metadata.
                self.assertEqual(original.support_ids[0],'0x1')
                values[0,3]=np.nan;observed[0,3]=False
                return dataclasses.replace(original,counts=values,observed=observed)
            return counts[case]
        def held_provider(case):
            self.assertIn(case,EVAL_CASE_IDS)
            # Actual persisted files/receipt precede any held value-provider call.
            receipt=json.loads((output/'prediction_barrier.json').read_text(encoding='utf-8'))
            self.assertTrue(receipt)
            self.assertEqual(len(list((output/'fields').glob('*.npz'))),48)
            for model in ('projection','common_mean')+ARMS[2:]:
                self.assertTrue((output/'models'/(model+'.npz')).exists())
            calls.append('held:'+case)
            if tamper_after_first and case=='E1':
                with (output/'fields'/'mean_product_B1.npz').open('ab') as stream:
                    stream.write(b'constructed tamper')
            if tamper_on_last and case=='H1':
                stem=output/'fields'/'mean_product_E1'
                with np.load(str(stem)+'.npz',allow_pickle=False) as source:
                    arrays={k:source[k] for k in source.files}
                arrays['raw_values']=np.full_like(arrays['raw_values'],1234.)
                arrays['primary_values']=np.full_like(arrays['primary_values'],1234.)
                np.savez(str(stem)+'.npz',**arrays)
                metadata=json.loads(Path(str(stem)+'.json').read_text(encoding='utf-8'))
                metadata.pop('metadata_hash')
                metadata['array_hashes']={k:_array_hash(v) for k,v in arrays.items()}
                metadata['metadata_hash']=sha256(json.dumps(metadata,sort_keys=True,allow_nan=False).encode()).hexdigest()
                Path(str(stem)+'.json').write_text(json.dumps(metadata),encoding='utf-8')
            original=counts[case]
            values=original.counts.copy()*held_scale;observed=original.observed.copy()
            if unexpected_missing and case=='F1':
                observed[0,3]=False;values[0,3]=np.nan
            return dataclasses.replace(original,counts=values,observed=observed)
        result=run_constructed_pilot(images,coverage,fit_provider,held_provider,output,options=self.options)
        return result,output,calls

    def test_all_fields_and_models_precede_truth_and_costs_count_each_fit(self):
        result,output,calls=self.invoke('complete')
        self.assertEqual(calls,['fit:B1','fit:C1','fit:D1','held:E1','held:F1','held:G2','held:H1'])
        self.assertEqual(result['status'],'CONSTRUCTED_COMPLETE')
        self.assertFalse(result['eight_case_complete'])
        self.assertEqual(result['coverage']['A1']['eligible_queries'],0)
        self.assertEqual(result['coverage']['A1']['role'],'unavailable_coverage')
        self.assertEqual(result['costs']['fit_object_count'],7)
        self.assertEqual(result['costs']['learned_component_count'],10)
        self.assertEqual(result['costs']['optimizer_updates'],5)
        self.assertLess(result['events'].index('prediction_barrier_sealed'),result['events'].index('evaluation_counts_read:E1'))
        self.assertEqual(result['primary'].output_policy,'nonnegative_projection')
        self.assertEqual(result['raw_diagnostics'].output_policy,'raw_unclipped')
        for arm in ARMS:
            self.assertLessEqual(result['primary'].arm(arm).primary_mse,
                                 result['raw_diagnostics'].arm(arm).primary_mse+1e-10)
            with np.load(output/'fields'/(arm+'_A1.npz'),allow_pickle=False) as field:
                self.assertTrue(np.all(field['primary_values'][field['available']]>=0))
                np.testing.assert_array_equal(field['primary_values'],np.maximum(field['raw_values'],0))
        self.assertTrue((output/'result.json').exists())
        saved=json.loads((output/'result.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['costs']['final_result_bytes'],(output/'result.json').stat().st_size)
        self.assertEqual(saved['costs']['final_total_output_bytes'],sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        self.assertEqual(result['costs']['scientific_fit_count'],0)

    def test_held_values_cannot_change_fits_or_persisted_predictions(self):
        first,p1,_=self.invoke('truth1',held_scale=1)
        second,p2,_=self.invoke('truth3',held_scale=3)
        self.assertEqual(first['common_mean_identity'],second['common_mean_identity'])
        self.assertEqual(first['projection_identity'],second['projection_identity'])
        for c in ALL_CASE_IDS:
            for arm in ARMS:
                with np.load(p1/'fields'/(arm+'_'+c+'.npz'),allow_pickle=False) as a,np.load(p2/'fields'/(arm+'_'+c+'.npz'),allow_pickle=False) as b:
                    np.testing.assert_array_equal(a['raw_values'],b['raw_values'])
                    np.testing.assert_array_equal(a['primary_values'],b['primary_values'])
        self.assertNotEqual(first['primary'].arm('mean_product').primary_mse,
                            second['primary'].arm('mean_product').primary_mse)

    def test_unexpected_missing_eligible_query_invalidates_whole_primary(self):
        result,_,_=self.invoke('missing',unexpected_missing=True)
        self.assertEqual(result['status'],'CONSTRUCTED_INCOMPLETE_FIXED_POPULATION')
        self.assertFalse(result['primary'].available)
        self.assertTrue(any('F1' in x for x in result['primary'].reasons))
        self.assertTrue(all(a.primary_mse is None for a in result['primary'].arms))

    def test_post_seal_tamper_blocks_next_provider_without_retry(self):
        with self.assertRaises(BarrierViolation):
            self.invoke('tamper',tamper_after_first=True)
        failure=json.loads((self.directory/'tamper/failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['held_provider_reads'],['E1'])
        self.assertFalse((self.directory/'tamper/result.json').exists())

    def test_last_provider_cannot_rewrite_valid_selfhashed_predictions_before_scoring(self):
        with self.assertRaises(BarrierViolation):
            self.invoke('last_tamper',tamper_on_last=True)
        failure=json.loads((self.directory/'last_tamper/failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['held_provider_reads'],list(EVAL_CASE_IDS))
        self.assertFalse((self.directory/'last_tamper/result.json').exists())

    def test_mean_population_cannot_shrink_inside_an_already_unavailable_roi(self):
        with self.assertRaisesRegex(ValueError,'predeclared mean-fitting native row'):
            self.invoke('mean_missing',unexpected_mean_row=True)
        failure=json.loads((self.directory/'mean_missing/failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['held_provider_reads'],[])
        self.assertEqual(failure['costs']['fit_object_count'],0)

    def test_batch_combination_cannot_overwrite_actual_checkpoint_identity(self):
        a=QueryFeatureBatch(np.ones((1,2)),np.ones(1),np.ones(1,bool),('intercept','Q_mu'),
            ('one',),('fingerprint1',),('H1',),'rule','mean1','producer')
        b=dataclasses.replace(a,sample_ids=('two',),instance_query_fingerprints=('fingerprint2',),mean_checkpoint_id='mean2')
        with self.assertRaisesRegex(ValueError,'different actual mean'):
            _concat_batches([a,b],[np.ones(1,bool),np.ones(1,bool)])

    def test_draft_entry_rejects_real_provenance_before_value_providers(self):
        images,counts,coverage=fixture();called=[]
        images['B1']=dataclasses.replace(images['B1'],provenance={'execution_kind':'actual_data'})
        with self.assertRaisesRegex(ValueError,'Real-coordinate'):
            run_constructed_pilot(images,coverage,lambda c:called.append(c),lambda c:called.append(c),
                self.directory/'not_released',options=self.options)
        self.assertEqual(called,[])

    def test_known_source_aliases_reject_before_any_count_provider(self):
        for first,second in [('B1','C1'),('E1','F1'),('B1','E1')]:
            with self.subTest(pair=(first,second)):
                images,counts,coverage=fixture();called=[]
                images[second]=dataclasses.replace(images[second],source_group=images[first].source_group)
                coverage[second]=dataclasses.replace(coverage[second],source_group=images[first].source_group)
                with self.assertRaisesRegex(ValueError,'Known shared provided source'):
                    run_constructed_pilot(images,coverage,lambda c:called.append(c),lambda c:called.append(c),
                        self.directory/('alias_'+first+second),options=self.options)
                self.assertEqual(called,[])

    def test_completed_head_is_charged_before_post_fit_cap_aborts(self):
        original=PilotBudget.check
        def check(budget,stage):
            if stage=='common_full_feature_program_mean:after':
                raise RuntimeError('forced post-fit cap')
            return original(budget,stage)
        with patch.object(PilotBudget,'check',check),self.assertRaisesRegex(RuntimeError,'post-fit cap'):
            self.invoke('post_head_cap')
        failure=json.loads((self.directory/'post_head_cap/failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['costs']['fit_object_count'],3)
        self.assertEqual(failure['costs']['optimizer_updates'],5)
        self.assertEqual(failure['costs']['scientific_fit_count'],0)
        self.assertEqual(failure['held_provider_reads'],[])

    def test_final_json_itself_must_fit_and_computed_metrics_remain_in_failure(self):
        def limit_at_final(output,result,budget):
            existing=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
            budget.options=dataclasses.replace(budget.options,max_output_bytes=existing+FAILURE_RECORD_RESERVE+16)
            return _commit_result(output,result,budget)
        with patch('virtualst.method_construction_20261016.query_pilot_v001.runner._commit_result',limit_at_final),self.assertRaisesRegex(RuntimeError,'Final result would exceed'):
            self.invoke('final_storage_cap')
        output=self.directory/'final_storage_cap'
        self.assertFalse((output/'result.json').exists())
        self.assertFalse((output/'result.json.pending').exists())
        failure=json.loads((output/'failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure['costs']['fit_object_count'],7)
        self.assertTrue(failure['computed_evaluation_before_failure']['primary']['available'])
        self.assertGreater(failure['finalization']['proposed_result_bytes'],16)

    def test_final_write_time_cap_cleans_only_own_result(self):
        original=PilotBudget.check
        for boundary in ('final_result_pending_written','final_result_committed'):
            with self.subTest(boundary=boundary):
                def check(budget,stage):
                    if stage==boundary:
                        raise RuntimeError('forced final write elapsed cap')
                    return original(budget,stage)
                with patch.object(PilotBudget,'check',check),self.assertRaisesRegex(RuntimeError,'elapsed cap'):
                    self.invoke(boundary)
                output=self.directory/boundary
                self.assertFalse((output/'result.json').exists())
                self.assertFalse((output/'result.json.pending').exists())
                self.assertEqual(len(list((output/'fields').glob('*.npz'))),48)
                self.assertTrue((output/'failure.json').exists())

    def test_exclusive_pending_creation_failure_preserves_another_writer_file(self):
        output=self.directory/'pending_race';output.mkdir()
        pending=output/'result.json.pending';original=Path.open
        def competing_open(path,*args,**kwargs):
            if path==pending and args and args[0]=='xb':
                with original(path,'wb') as stream:
                    stream.write(b'other writer marker')
                raise FileExistsError('competing pending writer')
            return original(path,*args,**kwargs)
        with patch.object(Path,'open',competing_open),self.assertRaises(FileExistsError):
            _commit_result(output,{'costs':{}},PilotBudget(self.options,output))
        self.assertEqual(pending.read_bytes(),b'other writer marker')
        self.assertFalse((output/'result.json').exists())


if __name__=='__main__':
    unittest.main()
