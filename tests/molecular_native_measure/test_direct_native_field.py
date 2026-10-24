"""Three constructed direct-native contracts; no scientific data/utility claims."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from virtualst import direct_native_field as dn
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch


class DirectNativeFieldTests(unittest.TestCase):
    def arrays(self):
        rng=np.random.default_rng(57); x=rng.normal(size=(6,3)); H=4; G=3
        params=(rng.normal(0,.3,(3,H)),rng.normal(0,.2,H),rng.normal(0,.2,(H,G)),rng.normal(0,.2,G))
        mu=np.array([2.,1.,0.]); y=np.array([[1.,3.,0.],[2.,np.nan,0.],[np.nan]*3,[4.,1.,0.],[0.,2.,0.],[3.,0.,0.]])
        ids=tuple(f'r{i}' for i in range(6)); genes=('g0','g1','g2'); groups=('a',)*3+('b',)*3
        features=FixedFeatures(x,('x0','x1','x2'),BaseReference('constructed','direct','frozen','native-row'),ids)
        batch=NativeBatch(features,y,np.isfinite(y),groups,genes,ids)
        return rng,x,params,mu,batch

    def test_complete_masked_joint_gradient(self):
        rng,x,params,mu,batch=self.arrays()
        def objective(p):
            return dn.direct_native_objective_gradient(p,x,batch.targets,batch.mask,batch.groups,mu,.013)
        _,grad=objective(params)
        for j,param in enumerate(params):
            direction=rng.normal(size=param.shape); direction/=np.linalg.norm(direction)
            plus=[p.copy() for p in params]; minus=[p.copy() for p in params]
            plus[j]+=1e-6*direction; minus[j]-=1e-6*direction
            finite=(objective(plus)[0]-objective(minus)[0])/2e-6
            self.assertAlmostEqual(float(np.sum(grad[j]*direction)),finite,delta=3e-8)
        _,unpenalized=dn.direct_native_objective_gradient(params,x,batch.targets,batch.mask,batch.groups,mu,0.)
        np.testing.assert_array_equal(unpenalized[2][:,2],0.)
        self.assertEqual(unpenalized[3][2],0.)

    def test_positive_unbounded_zero_constant_and_feature_boundary(self):
        _,x,params,mu,batch=self.arrays()
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            extreme=np.array([1e-300,1e3,0.]); offset,active=dn.mean_offset(extreme)
            recovered=dn.softplus(offset); recovered[~active]=0.
        np.testing.assert_allclose(recovered,extreme,rtol=1e-12,atol=0.)
        pred=dn.direct_native_predictions(params,x,mu)[0]
        self.assertTrue((pred[:,:2]>0).all()); np.testing.assert_array_equal(pred[:,2],0.)
        raised=[p.copy() for p in params]; raised[3][0]=1000.
        self.assertGreater(dn.direct_native_predictions(raised,x,mu)[0][:,0].min(),900.)
        # No fixed mean budget: the direct candidate can shift mean counts arbitrarily.
        self.assertGreater(dn.direct_native_predictions(raised,x,mu)[0][:,0].mean(),100*mu[0])
        config=dn.SpatialConfig(hidden=4,steps=0)
        model=dn.DirectNativeField(params,np.zeros(3),np.ones(3),batch.features.feature_ids,
            batch.features.base_reference,batch.gene_ids,mu,1.,config)
        np.testing.assert_allclose(model.predict(dn._subset(batch,np.arange(6)<2).features),model.predict(batch.features)[:2],atol=1e-14)
        constant=replace(model,alpha=0.)
        np.testing.assert_array_equal(constant.predict(batch.features),np.broadcast_to(mu,(6,3)))
        wrong=FixedFeatures(x,('bad','x1','x2'),batch.features.base_reference,batch.row_ids)
        with self.assertRaises(ValueError): model.predict(wrong)
        with self.assertRaises(ValueError): model.predict_scene(batch.features,scene_id='s',complete_row_ids=batch.row_ids[:2])

    def test_tiny_transfer_save_reload_and_exclusion(self):
        _,x,_,_,batch=self.arrays(); cfg=dn.SpatialConfig(hidden=4,steps=2,checkpoint_every=1)
        result=dn.fit_transfer_direct_native_field(batch,cfg,scene_ids=batch.groups)
        self.assertEqual(result.history[-1]['total_fits'],3); json.dumps(result.history,allow_nan=False)
        for fold,model in zip(result.history[0]['folds'],result.fold_models):
            keep=np.array([g!=fold['held_group'] for g in batch.groups])
            self.assertNotIn(fold['held_group'],fold['fit_groups'])
            np.testing.assert_allclose(model.mean,x[keep].mean(0))
            np.testing.assert_allclose(model.mean_counts,dn._group_mean(dn._subset(batch,keep)))
        with tempfile.TemporaryDirectory() as directory:
            dn.save_direct_native_result(result,directory); path=Path(directory)
            loaded=dn.DirectNativeField.load(path/'model.npz')
            np.testing.assert_array_equal(loaded.predict(batch.features),result.model.predict(batch.features))
            for i in range(2): self.assertTrue((path/f'fold_{i}_model.npz').is_file())
            self.assertTrue((path/'all_F_unshrunk_model.npz').is_file())
            with np.load(path/'crossfit.npz',allow_pickle=False) as d:
                for key,expected in [('targets',batch.targets),('mask',batch.mask),('row_ids',batch.row_ids),
                    ('groups',batch.groups),('scene_ids',batch.groups),('gene_ids',batch.gene_ids),('predictions',result.crossfit_predictions)]:
                    np.testing.assert_array_equal(d[key],expected)
                np.testing.assert_allclose(d['selected'],d['baselines']+float(d['transfer_alpha'])*(d['predictions']-d['baselines']))
            with np.load(path/'model.npz',allow_pickle=False) as d:
                self.assertNotIn('targets',d.files); self.assertNotIn('reference_values',d.files)
        self.assertFalse(result.crossfit_targets.flags.writeable)
        zero=NativeBatch(batch.features,np.zeros_like(batch.targets),np.ones_like(batch.mask),batch.groups,batch.gene_ids,batch.row_ids)
        stalled=dn.fit_direct_native_field(zero,dn.SpatialConfig(hidden=4,steps=0))
        self.assertEqual(stalled.model.alpha,0.); self.assertEqual(stalled.status,'STALLED_VALID')
        np.testing.assert_array_equal(stalled.model.predict(batch.features),np.zeros_like(batch.targets))
        self.assertEqual(dn.direct_native_disclosure(3,4,3)['parameters'],sum(p.size for p in result.model.params))


if __name__=='__main__': unittest.main()
