"""Constructed fixed-query risk/identity/fit-only regression checks."""
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.direct_query.ridge import (
    QueryFeatureBatch, ResidualRidge, fit_residual_ridge, mean_product_prediction,
    oriented_query_features, query_squared_risk,
)


def batch(qmu, left=None, right=None, available=None, ids=None):
    qmu=np.asarray(qmu,float);n=len(qmu)
    left=np.zeros((n,1)) if left is None else np.asarray(left,float)
    right=np.zeros_like(left) if right is None else np.asarray(right,float)
    return oriented_query_features(qmu,left,right,
        available=np.ones(n,bool) if available is None else available,
        sample_ids=tuple(f's{i}' for i in range(n)) if ids is None else ids,
        instance_query_fingerprints=tuple(f'instance{i}' for i in range(n)),
        input_ancestry=tuple(f'image{i}' for i in range(n)),
        query_contract_id='fixed oriented query rule',mean_checkpoint_id='frozen-mean-v1',
        image_feature_id='H-only-feature-v1')


def fit(data,y,weights=None,**extra):
    n=len(data.features)
    args=dict(ridge_lambda=1.,fitting_boundary='constructed training rows only',
        target_available=np.ones(n,bool),target_sample_ids=data.sample_ids,
        target_query_fingerprints=data.instance_query_fingerprints,
        target_query_contract_id=data.query_contract_id,
        target_input_ancestry=tuple(f'count-query{i}' for i in range(n)))
    args.update(extra)
    return fit_residual_ridge(data,y,np.full(n,1/n) if weights is None else weights,**args)


def risk(pred,y,available=None,**extra):
    n=len(pred.values)
    args=dict(target_sample_ids=pred.sample_ids,target_query_fingerprints=pred.instance_query_fingerprints,
              target_query_contract_id=pred.query_contract_id)
    args.update(extra)
    return query_squared_risk(pred,y,np.ones(n,bool) if available is None else available,
                              np.full(n,1/n),**args)


class DirectRidgeChecks(unittest.TestCase):
    def test_residual_target_is_T_minus_Qmu_not_centered_observed_product(self):
        # mA=mB=1 are deliberately imperfect frozen means.
        za,zb=np.array([1.,3.]),np.array([2.,4.])
        target=za*zb
        data=batch([1.,1.])
        result=fit(data,target)
        np.testing.assert_allclose(result.model.predict(data).values,[7.,7.],atol=1e-13)
        wrong_centered=np.mean((za-1)*(zb-1))+1
        self.assertEqual(wrong_centered,4.)
        self.assertFalse(np.allclose(result.model.predict(data).values,wrong_centered))
        np.testing.assert_array_equal(result.model.training_target_ancestry,
                                       ('count-query0','count-query1'))

    def test_fixed_penalty_solution_matches_constructed_shrinkage(self):
        data=batch([1.,1.],left=[[-1.],[1.]],right=[[0.],[0.]])
        result=fit(data,[0.,2.],ridge_lambda=1.)
        # Unit-variance feature and source weights1/2: coefficient1/(1+lambda).
        np.testing.assert_allclose(result.model.predict(data).values,[.5,1.5],atol=1e-12)
        self.assertAlmostEqual(result.training_query_risk,.25)

    def test_tiny_feature_spread_is_scaled_without_variance_underflow(self):
        data=batch([1.,1.],left=[[-1e-200],[1e-200]],right=[[0.],[0.]])
        result=fit(data,[0.,2.])
        self.assertAlmostEqual(result.model.scale[2]/1e-200,1.)
        np.testing.assert_allclose(result.model.predict(data).values,[.5,1.5],atol=1e-12)

    def test_six_equal_weights_do_not_make_constant_columns_vary(self):
        data=batch(np.ones(6))
        for lam in (0.,1.):
            result=fit(data,np.arange(6.),ridge_lambda=lam)
            self.assertEqual(result.model.center[1],1.)
            self.assertEqual(result.model.scale[1],1.)
            self.assertAlmostEqual(result.model.coefficients[1],0.)
            shifted=batch([2.],ids=('new',))
            np.testing.assert_allclose(result.model.predict(shifted).values,[3.5],atol=1e-12)

    def test_kernel_pair_outer_is_not_silently_replaced_by_outer_of_pools(self):
        # Two directed edges (0,2) and (2,0) with equal weights: pools1,1 but
        # the mean of pair products is0, while their pooled outer is1.
        ordinary=batch([1.],left=[[1.]],right=[[1.]])
        weighted=oriented_query_features([1.],[[1.]],[[1.]],available=np.ones(1,bool),
            sample_ids=('s0',),instance_query_fingerprints=('instance0',),input_ancestry=('image0',),
            query_contract_id=ordinary.query_contract_id,mean_checkpoint_id=ordinary.mean_checkpoint_id,
            image_feature_id=ordinary.image_feature_id,directed_pair_outer=np.zeros((1,1,1)))
        self.assertEqual(ordinary.features[0,-1],1.)
        self.assertEqual(weighted.features[0,-1],0.)
        self.assertNotEqual(ordinary.feature_names,weighted.feature_names)

    def test_scales_fit_only_and_prediction_keeps_directed_context(self):
        data=batch([1.,2.,3.],left=[[-1.,2.],[0.,1.],[1.,0.]],right=[[2.,0.],[1.,1.],[0.,2.]])
        reversed_data=batch([1.,2.,3.],left=[[2.,0.],[1.,1.],[0.,2.]],right=[[-1.,2.],[0.,1.],[1.,0.]])
        self.assertFalse(np.array_equal(data.features,reversed_data.features))
        self.assertEqual(data.feature_names[6],'left_0_right_0')
        result=fit(data,[2.,4.,9.])
        center,scale=result.model.center.copy(),result.model.scale.copy()
        shifted=batch([10.,20.],left=[[9.,8.],[10.,7.]],right=[[1.,2.],[2.,1.]],ids=('new0','new1'))
        prediction=result.model.predict(shifted)
        np.testing.assert_array_equal(result.model.center,center)
        np.testing.assert_array_equal(result.model.scale,scale)
        self.assertEqual(prediction.sample_ids,('new0','new1'))
        self.assertEqual(prediction.instance_query_fingerprints,shifted.instance_query_fingerprints)

    def test_unavailable_query_never_becomes_zero_or_an_implicit_smaller_population(self):
        data=batch([1.,np.nan],left=[[0.],[np.nan]],right=[[0.],[np.nan]],available=np.array([True,False]))
        prediction=mean_product_prediction(data)
        self.assertTrue(np.isnan(prediction.values[1]))
        result=risk(prediction,[2.,np.nan],np.array([True,False]))
        self.assertFalse(result.available)
        self.assertIsNone(result.value)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            fit(data,[2.,np.nan])
        with self.assertRaisesRegex(ValueError,'target query'):
            fit(batch([1.,1.]),[2.,0.],target_available=np.array([True,False]))

    def test_misordered_target_and_changed_query_mean_feature_identities_are_rejected(self):
        data=batch([1.,2.])
        with self.assertRaisesRegex(ValueError,'exact ordered query'):
            fit(data,[2.,3.],target_sample_ids=('s1','s0'))
        with self.assertRaisesRegex(ValueError,'exact ordered query'):
            fit(data,[2.,3.],target_query_fingerprints=('other','instance1'))
        model=fit(data,[2.,3.]).model
        for key in ('query_contract_id','mean_checkpoint_id','image_feature_id'):
            with self.assertRaisesRegex(ValueError,'fixed'):
                model.predict(dataclasses.replace(data,**{key:'changed'}))
        with self.assertRaisesRegex(ValueError,'same ordered query'):
            risk(model.predict(data),[2.,3.],target_sample_ids=('s1','s0'))

    def test_query_average_risk_differs_from_edge_loss(self):
        # Two edges errors cancel within one declared ROI query.
        edge_errors=np.array([2.,-2.])
        self.assertEqual(float(np.mean(edge_errors)**2),0.)
        self.assertEqual(float(np.mean(edge_errors**2)),4.)
        with self.assertRaisesRegex(ValueError,'query risk'):
            dataclasses.replace(batch([1.,1.]),granularity='edge')

    def test_no_pickle_reload_binds_query_checkpoint_and_scaling(self):
        data=batch([1.,1.],left=[[-1.],[1.]],right=[[0.],[0.]])
        model=fit(data,[0.,2.]).model
        with tempfile.TemporaryDirectory() as directory:
            stem=Path(directory)/'ridge'
            model.save(stem)
            restored=ResidualRidge.load(stem)
            np.testing.assert_array_equal(restored.predict(data).values,model.predict(data).values)
            self.assertEqual(restored.training_query_fingerprints,model.training_query_fingerprints)
            with np.load(str(stem)+'.npz',allow_pickle=False) as saved:
                self.assertTrue(all(saved[k].dtype!=object for k in saved.files))
            metadata=json.loads(Path(str(stem)+'.json').read_text(encoding='utf-8'))
            metadata['mean_checkpoint_id']='changed'
            Path(str(stem)+'.json').write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'integrity'):
                ResidualRidge.load(stem)


if __name__=='__main__':
    unittest.main()
