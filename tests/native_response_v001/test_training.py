"""Complete own-learner and source/geometry behavior; invented input only."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from response_fixture import config,make_slide,make_cases,make_preparation,BASE_REFERENCE,backbone_factory
from virtualst.native_response_v001.contracts import ResponseFitConfig,ResponseTrainingCase,NativeResponseSlide
from virtualst.native_response_v001.geometry import build_graph
from virtualst.native_response_v001.training import fit_response,_risk
from virtualst.native_response_v001.preprocessing import align_case

class GeometryTests(unittest.TestCase):
    def test_extreme_finite_radius_preserves_finite_graph_or_explicit_domain_failure(self):
        original=make_slide(n=2)
        zero=NativeResponseSlide(original.image,torch.zeros((2,2),dtype=torch.float64),('a','a'))
        for radius in (1e-200,1e200):
            graph=build_graph(zero,radius=radius,max_edges=4)
            self.assertEqual(len(graph['sender']),2)
            self.assertTrue(torch.isfinite(graph['kernels']).all())
        huge=NativeResponseSlide(original.image,torch.tensor([[0.,0.],[1e200,0.]],dtype=torch.float64),('a','a'))
        self.assertTrue(torch.isfinite(build_graph(huge,radius=1e200,max_edges=4)['kernels']).all())
        with self.assertRaisesRegex(ValueError,'representable'):
            build_graph(huge,radius=1e-200,max_edges=4)

    def test_whole_context_graph_is_directed_ordered_and_component_lawful(self):
        slide=make_slide(n=3,components=('a','a','b'))
        graph=build_graph(slide,radius=2.5,max_edges=10)
        self.assertEqual(list(zip(graph['receiver'].tolist(),graph['sender'].tolist())),[(0,1),(1,0)])
        self.assertTrue(torch.equal(graph['kernels'][:,0],torch.ones(2,dtype=torch.float64)))
        self.assertTrue(torch.equal(graph['kernels'][0,1:],-graph['kernels'][1,1:]))
        with self.assertRaises(ValueError):build_graph(slide,radius=2.5,max_edges=1)
        self.assertEqual(build_graph(slide,radius=.1,max_edges=10)['kernels'].shape,(0,3))
        centers=slide.centers_xy;centers.zero_()
        self.assertFalse(torch.equal(centers,slide.centers_xy))

class ResponseTrainingTests(unittest.TestCase):
    def test_real_complete_finite_B_fit_C_mix_full_F_direct_and_B_eco_are_independent(self):
        cases=make_cases();recipe=ResponseFitConfig(warmup_steps=1,initializer_steps=1,joint_steps=1,seconds=240.)
        result=fit_response(cases[:2],cases[2:],backbone_factory=backbone_factory,
            base_reference=BASE_REFERENCE,config=config(),fit_config=recipe,panel_size=4)
        self.assertIsNotNone(result.model,result.report)
        self.assertTrue(result.report['complete_predictor'])
        self.assertEqual(result.report['costs']['optimizer_committed'],3)
        self.assertEqual(result.report['costs']['backbone_factory_returned'],2)
        self.assertTrue(result.report['calibration']['target_arithmetic_after_all_predictions'])
        self.assertEqual(result.report['calibration']['C_prediction_case_order'],['c3'])
        if result.report['calibration']['direct_risk'] is not None:
            self.assertLessEqual(result.report['calibration']['mixture_risk'],result.report['calibration']['direct_risk'])
        new=make_slide('new_H','new_patient',offset=.77)
        pred=result.model.predict_mean(new)
        self.assertEqual(pred.shape,(3,4));self.assertTrue(torch.isfinite(pred).all());self.assertTrue((pred>=0).all())
        subset=result.model.predict_mean(new,support_ids=('s2','s0'),gene_ids=tuple(reversed(result.model.preparation.gene_ids)))
        self.assertTrue(torch.equal(subset,pred[[2,0]][:,list(reversed(range(4)))]))
        direct=fit_response(cases,(),backbone_factory=backbone_factory,
            base_reference=BASE_REFERENCE,config=config('direct'),fit_config=replace(recipe,initializer_steps=0),
            panel_size=4,panel_gene_ids=result.model.preparation.gene_ids)
        self.assertIsNotNone(direct.model,direct.report)
        self.assertEqual(direct.report['costs']['optimizer_committed'],2)
        self.assertFalse({id(p) for p in result.model.parameters()}&{id(p) for p in direct.model.parameters()})
        self.assertEqual(set(direct.model.preparation.gene_ids),set(result.model.preparation.gene_ids))
        eco=fit_response(cases[:2],(),backbone_factory=backbone_factory,
            base_reference=BASE_REFERENCE,config=config('eco'),fit_config=replace(recipe,initializer_steps=0),
            panel_size=4,panel_gene_ids=result.model.preparation.gene_ids)
        self.assertIsNotNone(eco.model,eco.report)
        self.assertEqual(eco.report['costs']['optimizer_committed'],2)
        self.assertEqual(eco.report['costs']['C_scalar_stacking_calls_returned'],0)
        self.assertFalse({id(p) for p in eco.model.parameters()}&{id(p) for p in result.model.parameters()})

    def test_overlapping_groups_aliases_and_factory_reuse_never_complete(self):
        cases=make_cases();recipe=ResponseFitConfig(warmup_steps=1,initializer_steps=0,joint_steps=1,seconds=120.)
        with self.assertRaises(ValueError):fit_response(cases[:2],(cases[0],),backbone_factory=backbone_factory,
            base_reference=BASE_REFERENCE,config=config(),fit_config=recipe,panel_size=4)
        shared=backbone_factory(BASE_REFERENCE)
        result=fit_response(cases[:2],(),backbone_factory=lambda _:shared,
            base_reference=BASE_REFERENCE,config=config(),fit_config=recipe,panel_size=4)
        self.assertIsNone(result.model);self.assertFalse(result.report['complete_predictor'])
        self.assertEqual(result.report['costs']['models_initialized'],0)
        self.assertIn('Independent',result.report['failure']['message'])

    def test_forward_failure_rolls_back_and_never_yields_complete_direct_fallback(self):
        from virtualst.native_response_v001.model import NativeResponseModel
        cases=make_cases()
        with patch.object(NativeResponseModel,'forward',side_effect=FloatingPointError('constructed bad forward')):
            result=fit_response(cases[:2],(),backbone_factory=backbone_factory,
                base_reference=BASE_REFERENCE,config=config(),fit_config=ResponseFitConfig(seconds=120.),panel_size=4)
        self.assertIsNone(result.model);self.assertEqual(result.report['costs']['optimizer_rolled_back'],1)
        self.assertEqual(result.report['costs']['optimizer_committed'],0)
        self.assertEqual(result.report['failure_stage'],'warmup')

    def test_patient_denominators_span_unequal_cases_and_missing_values(self):
        first,second=make_cases()[:2]
        extra=ResponseTrainingCase(make_slide('extra_p1','p1',n=1,offset=.8),first.gene_ids,
            torch.full((1,4),100.,dtype=torch.float64),torch.ones((1,4),dtype=torch.bool))
        cases=(first,second,extra);_,preparation=make_preparation(cases,config())
        prediction={c.case_id:torch.zeros_like(c.counts) for c in cases}
        first_risk=(float(first.counts[first.observed].square().sum())+40000)/(int(first.observed.sum())+4)
        expected=(first_risk+float(second.counts[second.observed].square().mean()))/2
        self.assertAlmostEqual(float(_risk(prediction,cases,preparation)),expected)
        # Predictor columns use preparation order. ORIGINAL assay masks can be
        # permuted differently; poison only missing entries in the fitted order.
        for c in cases:
            y,observed=align_case(c,preparation)
            prediction[c.case_id]=torch.where(observed,torch.zeros_like(y),torch.full_like(y,float('nan')))
        self.assertAlmostEqual(float(_risk(prediction,cases,preparation)),expected)
