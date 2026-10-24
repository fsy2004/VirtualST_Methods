"""One tiny constructed batch for the new complete-scene allocation operation."""
import unittest
import json
import numpy as np
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch
from virtualst import molecular_spatial_field as field


class SpatialFieldTests(unittest.TestCase):
    def test_scene_budget_zero_mean_and_count_tangent_loading(self):
        mean=np.array([2.,0.,4.]); direction=np.array([1.,0.,-2.])
        loading,normalizer=field.program_loading(mean,direction)
        score=np.array([[1000.,-8.,2.],[999.,0.,-2.],[1001.,8.,0.],[-20.,1.,3.],[20.,2.,-3.]])
        scenes=('a','a','a','b','b')
        prediction,probability=field.allocate_scores(score,scenes,mean)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue((prediction>=0).all())
        for scene in ('a','b'):
            selected=np.array([s==scene for s in scenes])
            np.testing.assert_allclose(prediction[selected].mean(0),mean,atol=1e-12)
            np.testing.assert_allclose(probability[selected].sum(0),1.,atol=1e-12)
        t=np.array([-1.,0.,1.]); step=1e-6
        plus=field.allocate_scores(step*t[:,None]*loading,('a',)*3,mean)[0]
        minus=field.allocate_scores(-step*t[:,None]*loading,('a',)*3,mean)[0]
        np.testing.assert_allclose((plus-minus)/(2*step),t[:,None]*direction/normalizer,atol=1e-8)

    def test_missing_rna_row_still_receives_scene_normalizer_gradient(self):
        mean=np.array([1.,2.]); scores=np.array([[.2,-.3],[.4,.1],[-.2,.5]])
        scenes=('a',)*3
        y=np.array([[0.,4.],[2.,np.nan],[np.nan,np.nan]])
        mask=np.isfinite(y)
        prediction,probability=field.allocate_scores(scores,scenes,mean)
        covector=np.zeros_like(prediction)
        covector[mask]=(prediction[mask]-y[mask])/mask.sum()
        gradient=field.allocation_score_gradient(prediction,probability,covector,scenes)
        self.assertTrue(np.any(np.abs(gradient[2])>1e-8))
        self.assertTrue(np.all(covector[2]==0.))
        def risk(s):
            m=field.allocate_scores(s,scenes,mean)[0]
            return .5*np.mean((m[mask]-y[mask])**2)
        step=1e-6
        for index in np.ndindex(scores.shape):
            plus=scores.copy(); minus=scores.copy(); plus[index]+=step; minus[index]-=step
            self.assertAlmostEqual(gradient[index],(risk(plus)-risk(minus))/(2*step),delta=2e-8)
        np.testing.assert_allclose(gradient.sum(0),0.,atol=1e-12)

    def test_complete_program_parameter_gradient(self):
        x=np.array([[-1.,.3],[.2,-.5],[.8,1.],[-.4,.7]])
        params=(np.array([[.3,-.1],[.2,.4]]),np.array([.05,-.03]),np.array([[.2],[-.4]]))
        mean=np.array([1.5,2.5]); loading=np.array([.7,-.3])
        y=np.array([[0.,3.],[2.,np.nan],[1.,4.],[np.nan,0.]])
        mask=np.isfinite(y); groups=('g1','g1','g2','g2'); scenes=('a','a','b','b')
        def objective(p):
            return field.spatial_objective_gradient(p,x,y,mask,groups,scenes,mean,loading=loading,ridge=.03)
        _,grads=objective(params)
        step=1e-6
        for j,p in enumerate(params):
            for index in np.ndindex(p.shape):
                plus=[v.copy() for v in params]; minus=[v.copy() for v in params]
                plus[j][index]+=step; minus[j][index]-=step
                self.assertAlmostEqual(grads[j][index],(objective(tuple(plus))[0]-objective(tuple(minus))[0])/(2*step),delta=2e-8)

    def test_complete_scene_selection_and_valid_zero_progress(self):
        base=BaseReference('constructed','two-fixed-features','fixed','native-row')
        x=np.array([[-1.,0.],[0.,1.],[1.,.5]])
        features=FixedFeatures(x,('x0','x1'),base,('a:0','a:1','a:2'))
        config=field.SpatialConfig(hidden=2,steps=0,seed=17)
        params=(np.array([[.3,-.1],[.2,.4]]),np.array([.05,-.03]),np.array([[.2],[-.4]]))
        model=field.SpatialField(params,np.zeros(2),np.ones(2),features.feature_ids,base,
                                 ('g0','g1'),np.array([1.,2.]),np.array([.7,-.3]),1.,config)
        scene=model.predict_scene(features,scene_id='a',complete_row_ids=features.row_ids)
        np.testing.assert_array_equal(scene.select(('a:2','a:0')),scene.values[[2,0]])
        subset=FixedFeatures(x[:2],features.feature_ids,base,features.row_ids[:2])
        with self.assertRaises(ValueError):
            model.predict_scene(subset,scene_id='a',complete_row_ids=features.row_ids)
        batch=NativeBatch(features,np.zeros((3,2)),np.ones((3,2),bool),('group',)*3,('g0','g1'),features.row_ids)
        result=field.fit_spatial_field(batch,('a',)*3,config)
        json.dumps(result.history,allow_nan=False)
        self.assertEqual(result.status,'STALLED_VALID')
        self.assertEqual(result.model.alpha,0.)
        np.testing.assert_array_equal(result.model.predict_scene(features,scene_id='a',complete_row_ids=features.row_ids).values,np.zeros((3,2)))


if __name__=='__main__': unittest.main()
