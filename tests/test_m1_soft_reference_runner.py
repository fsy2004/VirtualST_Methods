"""Root evaluator/measurement/role contracts; no scientific learner runs."""
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from src.run_m1_soft_reference_real import model_key,score_prediction,evaluate_gate,CANDIDATE,PRIMARY
import src.run_m1_soft_reference_real as runner
from src.m1_soft_reference_data import load_truths


class RootSoftReferenceContracts(unittest.TestCase):
    def _failed_driver(self,mode,caps=None):
        """Literal mocked driver; no actual PCA/learner/RNA/resource fixture."""
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'work',prefix='mock_soft_ledger_') as tmp:
            root=Path(tmp);card_path=root/'literal_card.json';card_path.write_text('{}',encoding='utf-8')
            patients=['A1','B1','C1','D1','E1','F1','G2','H1']
            card={'sections':patients,'arms':list(runner.ARMS),'primary_rivals':list(PRIMARY),
                  'tuning_recipient':{p:('B1' if p=='A1' else 'A1') for p in patients},
                  'configurations':[{'tau':.5,'ridge':.01},{'tau':.5,'ridge':1.},{'tau':2.,'ridge':.01},{'tau':2.,'ridge':1.}],
                  'output_dir':'local_run','wall_cap_seconds':100000,'cpu_cap_seconds':100000,
                  'memory_cap_bytes':2**40,'output_cap_bytes':2**30,'unique_supervised_fit_cap':310,
                  'numerical_call_caps':caps or {},'primary_gate':{'minimum_available_patients':5}}
            images={p:SimpleNamespace(embeddings=np.zeros((2,768)),operator=np.array([-1.,1.])) for p in patients}
            truths={p:SimpleNamespace(primary_available=True,fraction=np.array([.1,.2])) for p in patients}
            def prepare(images,truths):return SimpleNamespace(counters={'PCA_fits':1})
            def fit(prep,arm,tau,ridge):
                if mode=='fit_exception':raise RuntimeError('literal interrupted fit')
                prep.counters['supervised_fits']=1
                failed=mode in ('fit_cap','fit_nonfinite')
                return SimpleNamespace(arm=arm,status='UNCERTAIN_OPTIMIZATION' if failed else 'CONVERGED',
                    accepted=not failed,counters={'supervised_fits':1},
                    diagnostics={'projected_gradient_residual':np.float64(np.nan) if mode=='fit_nonfinite' else .0004,
                                 'normal_gradient_residual':np.inf if mode=='fit_nonfinite' else 1e-14})
            packet={'field':None,'direct_fraction_report':None,
                    'diagnostics':{'status':'NUMERICAL_UNAVAILABLE','failure_reason':'literal failure',
                                   'counters':{'soft_solver_calls':3,'solver_sweeps':17}}}
            with ExitStack() as stack:
                for name,value in [('ROOT',root),('validate_card',lambda _: (card_path,card)),
                    ('load_images',lambda _: (images,{},{})),('load_truths',lambda *_: (truths,{}))]:
                    stack.enter_context(patch.object(runner,name,value))
                stack.enter_context(patch('src.m1_soft_reference_learner.prepare_fold',side_effect=prepare))
                stack.enter_context(patch('src.m1_soft_reference_learner.fit_arm',side_effect=fit))
                predictor=stack.enter_context(patch('src.m1_soft_reference_learner.predict_arm',return_value=packet))
                with self.assertRaises(RuntimeError):runner.run(card_path)
                actual=json.loads((root/'local_run/failure.json').read_text(encoding='utf-8'))
                fit_journal=json.loads((root/'local_run/fit_journal.json').read_text(encoding='utf-8'))
                prediction_calls=predictor.call_count
            return actual,fit_journal,prediction_calls

    def test_failed_prediction_is_charged_before_cap_and_availability_checks(self):
        for caps in ({},{'soft_solver_calls':2}):
            with self.subTest(caps=caps):
                actual,_,calls=self._failed_driver('prediction',caps)
                self.assertEqual(calls,1)
                self.assertEqual(actual['actual_numerical_calls']['soft_solver_calls'],3)
                self.assertEqual(actual['actual_numerical_calls']['solver_sweeps'],17)
                self.assertEqual(actual['prediction_journal'][0]['status'],'RETURNED_PENDING_VALIDATION')
                self.assertEqual(actual['status'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')
                self.assertIn('Numerical call cap exceeded:soft_solver_calls' if caps else 'Required prediction unavailable',actual['message'])

    def test_failed_fit_diagnostics_survive_post_fit_cap(self):
        actual,journal,calls=self._failed_driver('fit_cap',{'supervised_fits':0})
        self.assertEqual(calls,0)
        self.assertEqual(journal,actual['fit_journal'])
        self.assertEqual(journal[0]['status'],'UNCERTAIN_OPTIMIZATION')
        self.assertEqual(journal[0]['diagnostics']['projected_gradient_residual'],.0004)
        self.assertEqual(actual['actual_numerical_calls']['supervised_fits'],1)

    def test_started_fit_is_saved_even_when_computation_raises(self):
        actual,journal,calls=self._failed_driver('fit_exception')
        self.assertEqual(calls,0)
        self.assertEqual(journal[0]['status'],'STARTED')
        self.assertEqual(journal,actual['fit_journal'])
        self.assertEqual(journal[0]['signature']['arm'],'PLAIN_CONTEXT')
        self.assertEqual(actual['started_unique_supervised_fits'],1)

    def test_rejected_nonfinite_diagnostics_are_retained_as_unavailable_tags(self):
        actual,journal,calls=self._failed_driver('fit_nonfinite')
        self.assertEqual(calls,0)
        self.assertEqual(actual['status'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')
        self.assertEqual(journal[0]['status'],'UNCERTAIN_OPTIMIZATION')
        self.assertEqual(journal[0]['diagnostics']['projected_gradient_residual'],{'nonfinite_unavailable_diagnostic':'NaN'})
        self.assertEqual(journal[0]['diagnostics']['normal_gradient_residual'],{'nonfinite_unavailable_diagnostic':'+Infinity'})

    def test_reference_roles_and_context_alias_reuse(self):
        menu={'tau':.5,'ridge':.01}
        first,_=model_key(['D1','C1'],'PLAIN_CONTEXT',menu)
        alias,_=model_key(['C1','D1'],'PLAIN_CONTEXT',{'tau':2.,'ridge':.01})
        self.assertEqual(first,alias)
        other,_=model_key(['C1','D1'],'SOFT_RESIDUAL',{'tau':2.,'ridge':.01})
        row,_=model_key(['C1','D1'],'SOFT_RESIDUAL',menu)
        self.assertNotEqual(row,other)
        held_included,_=model_key(['A1','C1','D1'],'PLAIN_CONTEXT',menu)
        self.assertNotEqual(first,held_included)

    def test_native_fields_and_direct_report_have_same_root_score(self):
        image=SimpleNamespace(embeddings=np.zeros((3,768)),operator=np.array([-1.,0,1.]))
        truth=SimpleNamespace(primary_available=True,fraction=np.array([.1,np.nan,.4]))
        field=score_prediction({'field':np.array([.1,.2,.3])},image,truth)
        direct=score_prediction({'direct_fraction_report':.2},image,truth)
        self.assertAlmostEqual(field['squared_error'],250000,places=7)
        self.assertAlmostEqual(field['squared_error'],direct['squared_error'],places=7)
        self.assertAlmostEqual(field['observed_gradient'],1500,places=10)

    def test_missing_truth_cannot_hide_bad_field_but_missing_image_query_is_valid(self):
        image=SimpleNamespace(embeddings=np.zeros((3,768)),operator=None)
        truth=SimpleNamespace(primary_available=False,fraction=np.full(3,np.nan))
        with self.assertRaises(ValueError):score_prediction({'field':np.array([np.nan,0,0])},image,truth)
        with self.assertRaises(ValueError):score_prediction({'field':np.zeros(2)},image,truth)
        result=score_prediction({'field':None,'direct_fraction_report':None,'diagnostics':{'status':'UNAVAILABLE_IMAGE_OPERATOR'}},image,truth)
        self.assertFalse(result['available']);self.assertFalse(result['prediction_available'])

    def test_zero_coefficient_required_library_still_invalidates_whole_report(self):
        # All three are fixed S; the middle zero coefficient does not license
        # deleting its L=1 measurement row or making a report available.
        raw={'row_present':np.ones(3,bool),'marker_headers':[True]*4,
             'marker_counts':np.array([[1,0,0,0],[0,0,0,0],[1,0,0,0]]),
             'library_totals':np.array([2,1,2]),'source_sha256':'fixture','ordered_gene_count':4}
        geometry={'A1':{'spot_ids':['fixture0','fixture1','fixture2'],'count_row_present':np.ones(3,bool)}}
        operators={'A1':{'operator':np.array([-1.,0,1.]),'measured_support':np.ones(3,bool),'audit':{'geometry_available':True}}}
        with patch('src.m1_soft_reference_data.read_truth',return_value=raw) as reader:
            truths,measurement=load_truths('unused_fixture_card',{'sections':['A1']},geometry,operators)
        self.assertFalse(truths['A1'].primary_available)
        self.assertFalse(measurement['A1']['available'])
        np.testing.assert_equal(truths['A1'].valid_native,[True,False,True])
        self.assertTrue(np.isnan(truths['A1'].fraction[1]))
        reader.assert_called_once()

    def test_gate_does_not_drop_failed_opponents_or_patient_signs(self):
        gate={'minimum_available_patients':5,'minimum_relative_mse_gain':.10,'minimum_win_fraction':.60}
        rows={str(i):{'data_available':True,'arms':{a:{'available':True,'squared_error':2.} for a in (CANDIDATE,)+PRIMARY}} for i in range(5)}
        for r in rows.values():r['arms'][CANDIDATE]['squared_error']=1.
        self.assertEqual(evaluate_gate(rows,gate)['decision'],'ADAPTIVE_ONE_SOURCE_SIGNAL')
        rows['0']['arms']['LEARNED_GLOBAL_BIAS']['available']=False
        self.assertEqual(evaluate_gate(rows,gate)['decision'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')
        rows['0']['arms']['LEARNED_GLOBAL_BIAS']['available']=True
        # Two very large patient improvements cannot override three losses.
        for i,r in enumerate(rows.values()):
            for a in PRIMARY:r['arms'][a]['squared_error']=100. if i<2 else .5
            r['arms'][CANDIDATE]['squared_error']=0. if i<2 else 1.
        result=evaluate_gate(rows,gate)
        self.assertEqual(result['decision'],'STOP_ABSORBED_ADAPTIVE')
        self.assertEqual(result['comparisons']['ZERO']['strict_wins'],2)
        rows['4']['data_available']=False
        self.assertEqual(evaluate_gate(rows,gate)['decision'],'NOT_EVALUATED_MEASUREMENT')


if __name__=='__main__':unittest.main()
