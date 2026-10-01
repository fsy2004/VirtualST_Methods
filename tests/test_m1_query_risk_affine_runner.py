"""Root contracts: fixed-floor futility, complete fields and returned-work journals."""
import json, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import src
from src import run_m1_query_risk_affine_real as run
from src import m1_query_risk_affine_data as data


def image_truth(available=True):
    image=types.SimpleNamespace(embeddings=np.zeros((4,768)),operator=np.array([-1.,0.,1.,0.]),
        anchored_tumor=np.array([1,1,1,0],bool),count_present=np.ones(4,bool))
    truth=types.SimpleNamespace(primary_available=available,fraction=np.array([.2,.5,.8,np.nan]),
        valid_native=np.array([1,1,1,0],bool))
    return image,truth


def floor_rows():
    return {p:{'data_available':p in data.FUTILITY['valid_patients'],
        'arms':{a:{'available':p in data.FUTILITY['valid_patients'],'squared_error':1.}
                for a in data.OLD_PRIMARY}} for p in data.SECTIONS}


class RootContracts(unittest.TestCase):
    def test_full_support_including_zero_weight_row(self):
        image,truth=image_truth();packet={'field':np.array([.2,.5,.8,.4])}
        self.assertEqual(run.score_prediction(packet,image,truth)['squared_error'],0.)
        truth.fraction[1]=np.nan;truth.valid_native[1]=False
        with self.assertRaisesRegex(ValueError,'Complete fixed S'):
            run.score_prediction(packet,image,truth)

    def test_unavailable_still_validates_complete_raw_and_deployed(self):
        image,truth=image_truth(False)
        with self.assertRaisesRegex(ValueError,'Complete finite'):
            run.score_prediction({'field':np.array([np.nan,.2,.3,.4])},image,truth)
        with self.assertRaisesRegex(ValueError,'Raw/clipped'):
            run.score_prediction({'field':np.full(4,.2),'raw_field':np.full(4,.3)},image,truth)
        self.assertFalse(run.score_prediction({'field':np.full(4,.2),'raw_field':np.full(4,.2)},image,truth)['available'])

    def test_preclip_and_deployed_report_are_distinct(self):
        image,truth=image_truth();raw=np.array([-.1,.5,.5,.4])
        score=run.score_prediction({'field':np.clip(raw,0,1),'raw_field':raw},image,truth)
        self.assertAlmostEqual(score['raw_unrestricted_diagnostic']['squared_error'],0.,places=15)
        self.assertAlmostEqual(score['squared_error'],250000.)

    def test_nineteen_required_rivals_include_old_candidate(self):
        self.assertEqual(len(data.PRIMARY),19);self.assertIn('BOX_NATIVE_REPORT',data.PRIMARY)
        rows={p:{'data_available':True,'arms':{a:{'available':True,'squared_error':1.}
            for a in (run.CANDIDATE,)+data.PRIMARY}} for p in data.FUTILITY['valid_patients']}
        for r in rows.values():r['arms'][run.CANDIDATE]['squared_error']=.5
        self.assertTrue(run.evaluate_gate(rows,data.GATE)['passed'])
        for r in rows.values():r['arms']['CGL_AFFINE_ZERO_OFFSET']['squared_error']=.4
        self.assertFalse(run.evaluate_gate(rows,data.GATE)['passed'])
        del rows['A1']['arms']['BOX_NATIVE_REPORT']
        self.assertEqual(run.evaluate_gate(rows,data.GATE)['decision'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')

    def test_futility_uses_nonnegative_remaining_and_keeps_unknown(self):
        rows=floor_rows();rows['A1']['arms'][run.CANDIDATE]={'available':True,'squared_error':6.}
        stop=run.partial_futility(rows,data.GATE)
        self.assertTrue(stop['stop']);self.assertEqual(stop['nonnegative_full_mse_lowerbound'],1.)
        self.assertEqual(len(stop['unprocessed_valid_patients']),5)
        self.assertIn('UNKNOWN',stop['uncomputed_rivals'])

    def test_futility_strict_win_limit_and_conservative_boundary(self):
        rows=floor_rows()
        for p in ['A1','B1','D1']:
            rows[p]['arms'][run.CANDIDATE]={'available':True,'squared_error':1.}
        stop=run.partial_futility(rows,data.GATE)
        self.assertTrue(stop['stop']);self.assertEqual(stop['maximum_strict_wins'],3)
        rows=floor_rows();rows['A1']['arms'][run.CANDIDATE]={'available':True,'squared_error':5.4}
        self.assertFalse(run.partial_futility(rows,data.GATE)['stop'])

    def test_menus_and_full_signature(self):
        self.assertEqual(len(data.ARMS),13)
        self.assertTrue(all(len(data.menu_for(a))==4 for a in data.ARMS))
        config=data.JOINT_MENU[0]
        key,signature=run.model_key(['B1','A1'],run.CANDIDATE,config)
        self.assertEqual(key,run.model_key(['A1','B1'],run.CANDIDATE,config)[0])
        self.assertNotEqual(key,run.model_key(['A1','B1'],run.CANDIDATE,data.JOINT_MENU[1])[0])
        self.assertEqual(signature['configuration'],config)

    def _failure(self,where):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cardpath=root/'card.json';cardpath.write_text('{}')
            capped=('query_partial_PCA' if where=='prepare' else 'query_returned_prediction'
                    if where in ('predict','raised_predict') else 'bounded_partition_evaluations'
                    if where=='bounded' else 'query_returned_fit')
            card={'output_dir':'run','sections':list(data.SECTIONS),
                'tuning_recipient':{p:'B1' if p=='A1' else 'A1' for p in data.SECTIONS},
                'primary_gate':data.GATE,'futility':data.FUTILITY,
                'wall_cap_seconds':1e9,'cpu_cap_seconds':1e9,'memory_cap_bytes':2**40,'output_cap_bytes':2**30,
                'unique_supervised_fit_cap':468,'task_scoped_fit_cap':520,'outer_selection_cap':104,
                'preparation_group_cap':30,'numerical_call_caps':{capped:0},
                'reuse':{'old_card':'card.json','old_output_dir':'old','cached_array_locks':{}}}
            images={};truths={}
            for p in data.SECTIONS:images[p],truths[p]=image_truth(p in data.FUTILITY['valid_patients'])
            old={'patient_losses':floor_rows(),'summary':{'actual_numerical_calls':{}}}
            fake=types.ModuleType('src.m1_query_risk_affine')
            def prepared(*args):
                if where=='prepare':
                    exc=RuntimeError('partial preparation failure')
                    exc.diagnostics={'counters':{'partial_PCA':1,'transforms':2}}
                    raise exc
                return types.SimpleNamespace(counters={'PCA':1})
            fake.prepare_fitting_group=prepared
            fake.alias_report=lambda p:{'family_numerical_alias':False}
            def fitted(prep,arm,*args):
                if where!='bounded':prep.counters['returned_fit']=1  # QUERY cumulative delta must not double count
                if where=='bounded':prep.counters['partition_evaluations']=1
                return types.SimpleNamespace(arm=arm,status='CONVERGED',accepted=True,
                    counters={'returned_fit':1},diagnostics={})
            fake.fit_arm=fitted
            def predicted(*args):
                if where=='raised_predict':
                    exc=RuntimeError('raised prediction failure after eager work')
                    exc.diagnostics={'counters':{'returned_prediction':1}}
                    raise exc
                return {'field':np.array([.2,.5,.8,.4]),
                    'diagnostics':{'counters':{'returned_prediction':1}}}
            fake.predict_arm=predicted
            fake.model_snapshot=lambda model:{}
            fake.prepare_fold=prepared
            with patch.object(src,'m1_query_risk_affine',fake,create=True),\
                patch.object(src,'m1_bounded_partition_learner_v2',fake,create=True),\
                patch.object(run,'ARMS',('BOX_NATIVE_REPORT',) if where=='bounded' else data.ARMS),\
                patch.object(run,'ROOT',root),\
                patch.object(run,'validate_card',return_value=(cardpath,card)),\
                patch.object(run,'cached_records',return_value=old),\
                patch.object(run,'load_images',return_value=(images,{},{})),\
                patch.object(run,'load_truths',return_value=(truths,{})),\
                patch.object(run,'verify_measurement'),patch.object(run,'_snapshot',return_value={}):
                expected=('partial preparation' if where=='prepare' else 'raised prediction' if where=='raised_predict' else 'Numerical cap')
                with self.assertRaisesRegex(RuntimeError,expected):
                    run.run(cardpath)
            failure=json.loads((root/'run/failure.json').read_text())
            self.assertEqual(failure['actual_numerical_calls'][capped],1)
            if where=='prepare':
                self.assertEqual(failure['started_unique_fits'],0)
                self.assertEqual(failure['actual_numerical_calls']['query_transforms'],2)
            else:
                name='bounded_returned_fit' if where=='bounded' else 'query_returned_fit'
                self.assertEqual(failure['actual_numerical_calls'][name],1)
                self.assertEqual(failure['started_unique_fits'],1)
            if where=='predict':
                self.assertEqual(failure['prediction_journal'][0]['status'],'RETURNED_PENDING_VALIDATION')
            if where=='raised_predict':
                self.assertEqual(failure['prediction_journal'][0]['status'],'FAILED_EXCEPTION')

    def test_failed_preparation_preserves_partial_cost(self):self._failure('prepare')
    def test_returned_fit_charged_once_before_guard(self):self._failure('fit')
    def test_returned_prediction_charged_before_guard(self):self._failure('predict')
    def test_raised_prediction_preserves_eager_cost(self):self._failure('raised_predict')
    def test_bounded_live_prep_partition_cost_is_not_omitted(self):self._failure('bounded')


if __name__=='__main__':unittest.main()
