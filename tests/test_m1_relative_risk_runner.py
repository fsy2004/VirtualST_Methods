"""Root pure evaluator/shrink/role checks, zero numerical fits."""
import unittest
import tempfile
from types import SimpleNamespace
import numpy as np
from src.run_m1_relative_risk_real import (exact_shrink,evaluate_gate,score_prediction,
    model_key,CANDIDATE,MEAN,SHRUNK,OLD_ROW,VALID,ROBUST_MENU,MEAN_MENU,Engine)

ROOT_MOCK_CALLBACKS=[]


class EvaluatorTests(unittest.TestCase):
    def test_interior_shrink_root_and_plateau_smallest_tie(self):
        b=np.array([.2,.8]);d=np.array([1.,-1.]);a=np.array([1.,-1.])
        result=exact_shrink(b,d,a,0.)
        self.assertAlmostEqual(result['alpha'],.3,places=14)
        result=exact_shrink(b,d,a,2.)
        self.assertAlmostEqual(result['alpha'],.8,places=14)
        self.assertEqual(result['fraction_squared_error'],1.)

    def test_shrink_zero_and_invalid_fields(self):
        result=exact_shrink([.2,.8],[0,0],[1,-1],0.)
        self.assertEqual(result['alpha'],0.)
        with self.assertRaises(ValueError): exact_shrink([-.2,.8],[1,1],[1,-1],0.)

    def test_shrink_signed_report_nonmonotone_against_dense_line(self):
        b=np.array([.05,.9,.4,.1]);d=np.array([2.,-.2,-1.,3.]);a=np.array([1.,-1.,.7,-.7])
        result=exact_shrink(b,d,a,.11)
        grid=np.linspace(0,1,10001)
        losses=(np.clip(b[None,:]+grid[:,None]*d,0,1)@a-.11)**2
        self.assertLessEqual(result['fraction_squared_error'],float(losses.min())+1e-13)
        self.assertGreaterEqual(result['alpha'],0);self.assertLessEqual(result['alpha'],1)

    def test_mean_cache_ignores_unused_tau_but_not_fitting_or_lambda(self):
        self.assertEqual(model_key(['B','A'],MEAN,(.01,.1)),model_key(['A','B'],MEAN,(.01,1.)))
        self.assertNotEqual(model_key(['A','B'],MEAN,(.01,1.)),model_key(['A','C'],MEAN,(.01,1.)))
        self.assertEqual(ROBUST_MENU,((.01,.1),(.01,1.),(1.,.1),(1.,1.)))
        self.assertEqual([x[0] for x in MEAN_MENU],[.001,.01,.1,1.])

    def test_baseline_outside_request_shared_across_configurations(self):
        packet={'field':np.array([.2,.3])}
        def predict(fitting,recipient):
            ROOT_MOCK_CALLBACKS.append('unique_outside_baseline_request')
            return packet
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine({}, {},folder,lambda:None,None,SimpleNamespace(predict=predict))
            self.assertIs(engine.baseline_packet(['B','A'],'C'),packet)
            self.assertIs(engine.baseline_packet(['A','B'],'C'),packet)
            self.assertEqual(len(engine.baseline_packets),1)

    def test_gate_requires_mean_and_four_wins(self):
        rows={p:{'data_available':p in VALID,'arms':{
            CANDIDATE:{'available':True,'squared_error':.8},
            OLD_ROW:{'available':True,'squared_error':1.}}} for p in ('A1','B1','C1','D1','E1','F1','G2','H1')}
        self.assertTrue(evaluate_gate(rows,(OLD_ROW,))['passed'])
        # Four wins alone cannot rescue a failed mean gate.
        rows['F1']['arms'][CANDIDATE]['squared_error']=2.
        rows['G2']['arms'][CANDIDATE]['squared_error']=2.
        self.assertFalse(evaluate_gate(rows,(OLD_ROW,))['passed'])
        rows['A1']['arms'][CANDIDATE]['available']=False
        self.assertEqual(evaluate_gate(rows,(OLD_ROW,))['decision'],'UNCERTAIN_COMPUTATION_NOT_EFFICACY')

    def test_score_uses_complete_once_clipped_field_and_full_support(self):
        image=SimpleNamespace(embeddings=np.zeros((3,768)),operator=np.array([-1.,0.,1.]),
                              anchored_tumor=np.ones(3,bool),count_present=np.ones(3,bool))
        truth=SimpleNamespace(primary_available=True,operator=image.operator,
                              fraction=np.array([.1,.2,.3]),valid_native=np.ones(3,bool))
        raw=np.array([.1,-1.,.3]);packet={'field':np.clip(raw,0,1),'unclipped_field':raw}
        self.assertAlmostEqual(score_prediction(packet,image,truth)['squared_error'],0.)
        truth.valid_native[1]=False
        with self.assertRaises(ValueError): score_prediction(packet,image,truth)

    def test_configured_unselected_failure_propagates(self):
        image=SimpleNamespace(embeddings=np.zeros((2,768)),operator=np.array([-1.,1.]),
            anchored_tumor=np.ones(2,bool),count_present=np.ones(2,bool))
        truth=SimpleNamespace(primary_available=True,operator=image.operator,
            fraction=np.array([.2,.4]),valid_native=np.ones(2,bool))
        images={p:image for p in ('A1','B1','C1','D1','E1','F1','G2','H1')}
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(images,{p:truth for p in images},folder,lambda:None,None,None)
            def mocked_predict(fitting,arm,config,recipient,alpha=1.):
                ROOT_MOCK_CALLBACKS.append('configured_failure_'+str(config))
                if config==ROBUST_MENU[1]: raise RuntimeError('Configured numerical failure')
                return {'field':truth.fraction,'unclipped_field':truth.fraction}
            engine.predict=mocked_predict
            with self.assertRaises(RuntimeError):engine.select('B1',CANDIDATE)
            self.assertEqual(len(engine.selections),0)

    def test_inner_shrink_alpha_is_retained_for_outer_prediction(self):
        image=SimpleNamespace(embeddings=np.zeros((2,768)),operator=np.array([-1.,1.]),
            anchored_tumor=np.ones(2,bool),count_present=np.ones(2,bool))
        truth=SimpleNamespace(primary_available=True,operator=image.operator,
            fraction=np.array([.2,.4]),valid_native=np.ones(2,bool))
        images={p:image for p in ('A1','B1','C1','D1','E1','F1','G2','H1')}
        baseline=np.array([.2,.2]);raw=np.array([.2,.6]);outer_alpha=[]
        provider=SimpleNamespace(predict=lambda fitting,recipient:{'field':baseline})
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(images,{p:truth for p in images},folder,lambda:None,None,provider)
            def mocked_predict(fitting,arm,config,recipient,alpha=1.):
                ROOT_MOCK_CALLBACKS.append('retain_alpha_'+str(config))
                if len(fitting)==7:outer_alpha.append(alpha)
                deployed=baseline+alpha*(raw-baseline)
                return {'field':np.clip(deployed,0,1),'unclipped_field':deployed}
            engine.predict=mocked_predict
            engine.select('B1',SHRUNK)
            self.assertAlmostEqual(outer_alpha[0],.5,places=14)
            self.assertEqual(engine.selections[0]['selected_index'],0)


if __name__=='__main__':unittest.main()
