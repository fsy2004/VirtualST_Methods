"""Small witnesses for changed loading and held-group scene-budget operations.

Constructed checks only; no measured-data utility or transfer claim.
"""
import unittest
import numpy as np
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch
from virtualst import molecular_spatial_field as field
from virtualst.scene_budget import fit_scene_budget


def budget_batch(constant=False, held_offset=0.):
    sizes=(2,3,4)
    groups=tuple(g for g,n in zip(('a','b','c'),sizes) for _ in range(n))
    ids=tuple(f'{g}:{i}' for g,n in zip(('a','b','c'),sizes) for i in range(n))
    x=np.concatenate([np.full((n,1),0. if constant else j) for j,n in enumerate(sizes)])
    y=np.concatenate([np.tile([1.+j*2,0.],(n,1)) for j,n in enumerate(sizes)])
    y[:sizes[0],0]+=held_offset
    features=FixedFeatures(x,('image',),BaseReference('toy','fixed','scene','native'),ids)
    return NativeBatch(features,y,np.ones_like(y,bool),groups,('varying','zero'),ids),groups


class PredictableStructureTests(unittest.TestCase):
    def test_joint_loading_and_body_directional_derivative(self):
        x=np.array([[-1.,.3],[.2,-.5],[.8,1.],[-.4,.7]])
        params=(np.array([[.3,-.1],[.2,.4]]),np.array([.05,-.03]),np.array([[.2],[-.4]]))
        direction=(np.array([[.2,.4],[-.5,.1]]),np.array([.1,.3]),np.array([[-.7],[.2]]))
        loading=np.array([.6,-.8]); loading_direction=np.array([.3,.7])
        y=np.array([[0.,3.],[2.,np.nan],[1.,4.],[np.nan,0.]])
        def evaluate(p,l):
            return field.adaptive_spatial_objective_gradient(p,x,y,np.isfinite(y),
                ('g1','g1','g2','g2'),('a','a','b','b'),np.array([1.5,2.5]),
                l,np.array([1.,0.]),prior_strength=.07,ridge=.03)
        _,body_gradient,loading_gradient=evaluate(params,loading)
        analytic=sum(float(np.sum(g*d)) for g,d in zip(body_gradient,direction))
        analytic+=float(loading_gradient@loading_direction)
        eps=1e-6
        plus=tuple(p+eps*d for p,d in zip(params,direction))
        minus=tuple(p-eps*d for p,d in zip(params,direction))
        finite=(evaluate(plus,loading+eps*loading_direction)[0]-
                evaluate(minus,loading-eps*loading_direction)[0])/(2*eps)
        self.assertAlmostEqual(analytic,finite,delta=3e-8)

    def test_loading_retraction_tangent_and_zero_support(self):
        loading=np.array([.6,-.8,0.]); gradient=np.array([.3,.7,100.])
        support=np.array([True,True,False]); eps=1e-6
        plus=field.project_loading(loading,gradient,eps,support=support)
        supported=gradient*support
        expected=-supported+loading*float(loading@supported)
        np.testing.assert_allclose((plus-loading)/eps,expected,atol=6e-7)
        self.assertAlmostEqual(float(plus@plus),1.,delta=1e-12)
        self.assertEqual(plus[2],0.)
        np.testing.assert_array_equal(field.project_loading(np.zeros(3),gradient,.1,support=support),np.zeros(3))

    def test_native_pc_and_molecular_initializers_have_same_rank_scale(self):
        # Orthogonal within-scene axes, with a known dominant count-space PC.
        y=np.array([[6.,10.,0.],[14.,10.,0.],
                    [10.,9.,0.],[10.,11.,0.],[10.,9.,0.],[10.,11.,0.]])
        scenes=('a','a','b','b','b','b'); ids=tuple(f'r{i}' for i in range(6))
        features=FixedFeatures(np.arange(6.)[:,None],('image',),
                               BaseReference('toy','fixed','scene','native'),ids)
        batch=NativeBatch(features,y,np.ones_like(y,bool),scenes,('one','two','zero'),ids)
        pc,_=field.loading_initializer(batch,scenes,np.array([10.,10.,0.]),mode='basal_pc1')
        molecular,_=field.loading_initializer(batch,scenes,np.array([10.,10.,0.]),
                                             mode='molecular',program_ratio=np.array([0.,2.,0.]))
        np.testing.assert_allclose(np.abs(pc),[1.,0.,0.],atol=1e-12)
        np.testing.assert_allclose(molecular,[0.,1.,0.],atol=1e-12)
        self.assertAlmostEqual(float(pc@pc),float(molecular@molecular),delta=1e-12)

    def test_budget_fold_excludes_held_counts_and_scales(self):
        batch,scenes=budget_batch()
        changed,_=budget_batch(held_offset=100.)
        first=fit_scene_budget(batch,scenes)
        second=fit_scene_budget(changed,scenes)
        # The held a target may train final eta, but cannot enter its own prediction.
        np.testing.assert_array_equal(first.cv_predictions[0],second.cv_predictions[0])
        np.testing.assert_array_equal(first.cv_baselines[0],second.cv_baselines[0])
        self.assertEqual(first.history[1]['folds'][0],second.history[1]['folds'][0])
        np.testing.assert_array_equal(first.cv_baselines[0],[4.,0.])
        np.testing.assert_array_equal(first.history[1]['folds'][0]['descriptor_mean'],[1.5,0.])
        np.testing.assert_array_equal(first.history[1]['folds'][0]['descriptor_scale'],[.5,1.])

    def test_constant_scene_descriptors_return_valid_equal_group_budget(self):
        batch,scenes=budget_batch(constant=True)
        result=fit_scene_budget(batch,scenes)
        self.assertEqual(result.status,'STALLED_VALID')
        self.assertEqual(result.model.eta,0.)
        np.testing.assert_array_equal(result.cv_predictions,result.cv_baselines)
        # Unequal scene sizes must not turn a reported-group mean into a spot mean.
        np.testing.assert_array_equal(result.model.target_mean,[3.,0.])
        np.testing.assert_array_equal(result.model.descriptor_scale,[1.,1.])
        query=FixedFeatures(np.array([[99.],[-99.]]),batch.features.feature_ids,
                            batch.features.base_reference,('q:0','q:1'))
        np.testing.assert_array_equal(result.model.predict_scene(query,scene_id='q',
                                      complete_row_ids=query.row_ids),[3.,0.])


if __name__=='__main__':
    unittest.main()
