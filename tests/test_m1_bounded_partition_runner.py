"""Independent root contracts using toy metadata and mocked model execution.

No real inputs or numerical model fitting. Failure-path checks verify that
returned work survives the guard which rejects it.
"""
import json,tempfile,types,unittest
import copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src import run_m1_bounded_partition_real as run
from src import m1_bounded_partition_data as data


def image_and_truth():
    image=types.SimpleNamespace(embeddings=np.zeros((4,768)),operator=np.array([-1.,0.,1.,0.]),
        anchored_tumor=np.array([1,1,1,0],bool),count_present=np.ones(4,bool))
    truth=types.SimpleNamespace(primary_available=True,fraction=np.array([.2,.5,.8,np.nan]),
        valid_native=np.array([1,1,1,0],bool))
    return image,truth


class RootContracts(unittest.TestCase):
    def test_safe_outside_support_nan_and_zero_weight_required_row(self):
        image,truth=image_and_truth();packet={'field':np.array([.2,.5,.8,.4])}
        self.assertEqual(run.score_prediction(packet,image,truth)['squared_error'],0.)
        truth.fraction[1]=np.nan;truth.valid_native[1]=False
        with self.assertRaisesRegex(ValueError,'Complete fixed S'):run.score_prediction(packet,image,truth)

    def test_raw_and_clipped_cancellation_are_separate(self):
        image,truth=image_and_truth();raw=np.array([-.1,.5,.5,.4])
        score=run.score_prediction({'field':np.clip(raw,0,1),'raw_field':raw},image,truth)
        self.assertAlmostEqual(score['raw_unrestricted_diagnostic']['squared_error'],0.,places=15)
        self.assertAlmostEqual(score['squared_error'],250000.)
        with self.assertRaisesRegex(ValueError,'Raw/clipped'):
            run.score_prediction({'field':np.array([0.,.5,.4,.4]),'raw_field':raw},image,truth)

    def test_unavailable_truth_does_not_hide_bad_field(self):
        image,truth=image_and_truth();truth.primary_available=False
        with self.assertRaisesRegex(ValueError,'Complete finite'):
            run.score_prediction({'field':np.array([np.nan,.2,.3,.4])},image,truth)
        self.assertFalse(run.score_prediction({'field':np.full(4,.2)},image,truth)['available'])

    def test_report_only_and_CE_are_required_gate_opponents(self):
        rows={str(i):{'data_available':True,'arms':{a:{'available':True,'squared_error':1.} for a in (run.CANDIDATE,)+run.PRIMARY}} for i in range(6)}
        for r in rows.values():r['arms'][run.CANDIDATE]['squared_error']=.5
        gate={'minimum_available_patients':5,'minimum_relative_mse_gain':.1,'minimum_win_fraction':.6}
        self.assertTrue(run.evaluate_gate(rows,gate)['passed'])
        for r in rows.values():r['arms']['BOX_REPORT_ONLY']['squared_error']=.4
        self.assertFalse(run.evaluate_gate(rows,gate)['passed'])
        del rows['0']['arms']['CE16_NATIVE_ONLY']
        self.assertEqual(run.evaluate_gate(rows,gate)['decision'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')

    def test_cache_keys_preserve_F_arm_penalty_and_width(self):
        a=run.model_key(['B1','A1'],'BOX_NATIVE_REPORT',data.SQUARE_MENU[0])[0]
        self.assertEqual(a,run.model_key(['A1','B1'],'BOX_NATIVE_REPORT',data.SQUARE_MENU[0])[0])
        self.assertNotEqual(a,run.model_key(['A1'],'BOX_NATIVE_REPORT',data.SQUARE_MENU[0])[0])
        self.assertNotEqual(a,run.model_key(['A1','B1'],'BOX_NATIVE_REPORT',data.SQUARE_MENU[2])[0])
        self.assertNotEqual(a,run.model_key(['A1','B1'],'BOX_REPORT_ONLY',data.SQUARE_MENU[0])[0])

    def _failure_fixture(self,fail_prediction,fail_preparation=False):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cardpath=root/'card.json';cardpath.write_text('{}')
            capname='PCA_fits' if fail_preparation else 'returned_prediction' if fail_prediction else 'returned_fit'
            card={'output_dir':'run','sections':list(data.SECTIONS),'tuning_recipient':{p:'B1' if p=='A1' else 'A1' for p in data.SECTIONS},
                'primary_gate':{'minimum_available_patients':5,'minimum_relative_mse_gain':.1,'minimum_win_fraction':.6},
                'wall_cap_seconds':1e9,'cpu_cap_seconds':1e9,'memory_cap_bytes':2**40,'output_cap_bytes':2**30,
                'unique_supervised_fit_cap':252,'numerical_call_caps':{capname:0},
                'reuse':{'old_card':'card.json','old_output_dir':'old','cached_array_locks':{}}}
            images={};truths={};rows={}
            for p in data.SECTIONS:
                images[p],truths[p]=image_and_truth()
                rows[p]={'arms':{a:{'available':True,'squared_error':1.} for a in data.OLD_PRIMARY}}
            old={'patient_losses':rows,'summary':{'actual_numerical_calls':{}}}
            model=types.SimpleNamespace(status='CONVERGED',accepted=True,counters={} if fail_prediction else {'returned_fit':1},diagnostics={})
            fake=types.ModuleType('src.m1_bounded_partition_learner')
            fake.prepare_fold=lambda *a:types.SimpleNamespace(counters={})
            if fail_preparation:
                error=RuntimeError('mock rank failure after partial work')
                error.diagnostics={'counters':{'PCA_fits':1,'lloyd_updates':7}}
                def failed_prepare(*a):raise error
                fake.prepare_fold=failed_prepare
            fake.fit_arm=lambda *a:model
            fake.predict_arm=lambda *a:{'field':np.array([.2,.5,.8,.4]),'diagnostics':{'counters':{'returned_prediction':1}}}
            fake.model_snapshot=lambda m:{}
            with patch.dict('sys.modules',{'src.m1_bounded_partition_learner':fake}),patch.object(run,'ROOT',root),\
                 patch.object(run,'validate_card',return_value=(cardpath,card)),patch.object(run,'cached_records',return_value=old),\
                 patch.object(run,'load_images',return_value=(images,{},{})),patch.object(run,'load_truths',return_value=(truths,{})),\
                 patch.object(run,'verify_measurement'),patch.object(run,'_snapshot',return_value={}):
                with self.assertRaisesRegex(RuntimeError,'mock rank failure' if fail_preparation else 'Numerical cap'):run.run(cardpath)
            failure=json.loads((root/'run/failure.json').read_text())
            self.assertEqual(failure['actual_numerical_calls'][capname],1)
            if fail_preparation:
                self.assertEqual(failure['actual_numerical_calls']['lloyd_updates'],7)
                self.assertEqual(next(iter(failure['preparation_journal'].values()))['status'],'FAILED')
                self.assertEqual(failure['started_unique_fits'],0)
            elif fail_prediction:
                self.assertEqual(failure['prediction_journal'][0]['status'],'RETURNED_PENDING_VALIDATION')
                self.assertEqual(failure['prediction_journal'][0]['diagnostics']['counters'][capname],1)
            else:
                self.assertEqual(failure['fit_journal'][0]['status'],'CONVERGED')
                self.assertEqual(failure['fit_journal'][0]['counters'][capname],1)

    def test_returned_fit_is_charged_before_cap_failure(self):self._failure_fixture(False)
    def test_returned_prediction_is_charged_before_cap_failure(self):self._failure_fixture(True)
    def test_failed_preparation_partial_counters_are_charged(self):self._failure_fixture(False,True)

    def test_cached_failure_overrides_a_complete_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'failure.json').write_text('{}')
            with patch.object(data,'ROOT',root),patch.object(data,'_read') as reader:
                with self.assertRaisesRegex(ValueError,'failure overrides'):
                    data.cached_records({'reuse':{'old_output_dir':'.'}})
                reader.assert_not_called()

    def test_new_image_adapter_checks_complete_support_identity(self):
        image,truth=image_and_truth();S=image.anchored_tumor & image.count_present
        report={'measured_support':S.copy(),'audit':{'fixed':'yes'}}
        with patch.object(data,'_load_images',return_value=({'A1':image},{},{'A1':report})):
            self.assertIs(data.load_images({'geometry_audit':{'A1':report['audit']}})[0]['A1'],image)
            report['measured_support'][1]=False
            with self.assertRaisesRegex(ValueError,'Complete measured S'):
                data.load_images({'geometry_audit':{'A1':report['audit']}})

    def test_new_card_rejects_semantic_reuse_or_old_pin_changes(self):
        card={'status':'FROZEN_BEFORE_RNA','kind':'ADAPTIVE_PATIENT_HELDOUT_BOUNDED_PARTITION_COMPARISON',
            'sections':list(data.SECTIONS),'markers':['CD3D','TRAC'],'scale':5000,'invocations':1,'scientific_retries':0,
            'arms':list(data.ARMS),'primary_rivals':list(data.PRIMARY),'configurations':list(data.SQUARE_MENU),
            'CE_configurations':list(data.CE_MENU),'tuning_recipient':{p:'B1' if p=='A1' else 'A1' for p in data.SECTIONS},
            'primary_gate':{'minimum_available_patients':5,'minimum_relative_mse_gain':.1,'minimum_win_fraction':.6},
            'unique_supervised_fit_cap':252,'task_scoped_fit_cap':280,'opportunity_slot_cap':280,
            'count_sha256':{'A1':'h'},'embedding_sha256':{'A1':'h'},'encoder_receipt':'receipt',
            'operator_sha256':{'A1':'h'},'geometry_audit':{},'reuse':{'old_card':'oldcard',
                'old_output_dir':'old','audit_paths':['auditMD','auditJSON'],
                'original_primary_rivals':list(data.OLD_PRIMARY),'cached_array_locks':{}},'source_locks':{'oldcard':'h',
                'auditMD':'h','auditJSON':'h','immutable_old_source':'h'}}
        for k in ('summary','measurement','patient_losses','selection_journal','prediction_journal','fit_journal'):
            card['source_locks']['old/'+k+'.json']='h'
        old={k:copy.deepcopy(card[k]) for k in data.INPUT_CONTRACT}
        old.update(kind='ADAPTIVE_PATIENT_HELDOUT_SOFT_REFERENCE_COMPARISON',status='FROZEN_BEFORE_RNA',
            configurations=data.OLD_MENU,primary_rivals=list(data.OLD_PRIMARY),source_locks={'immutable_old_source':'h'})
        with patch.object(data,'_read',side_effect=[card,old]),patch.object(data,'digest',return_value='h'):
            data.validate_card('toycard')
        changed=copy.deepcopy(card);changed['count_sha256']['A1']='substituted'
        with patch.object(data,'_read',side_effect=[changed,old]),patch.object(data,'digest',return_value='h'):
            with self.assertRaisesRegex(ValueError,'semantics changed'):data.validate_card('toycard')
        changed=copy.deepcopy(card);del changed['source_locks']['immutable_old_source']
        with patch.object(data,'_read',side_effect=[changed,old]),patch.object(data,'digest',return_value='h'):
            with self.assertRaisesRegex(ValueError,'historical source/input locks'):data.validate_card('toycard')


if __name__=='__main__':unittest.main()
