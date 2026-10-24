"""Three constructed contracts only; no measured data or utility inference."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from virtualst import gene_conditioned_field as gc
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch


class GeneConditionedFieldTests(unittest.TestCase):
    def arrays(self):
        rng=np.random.default_rng(41); x=rng.normal(size=(6,3))
        conditioning=gc.ConditioningConfig(width=3,row_block=2)
        initial=gc.initialize_parameters(3,3,5,conditioning,17)
        params=tuple(rng.normal(0,.25,p.shape) for p in initial)
        mu=np.array([1.,2.,1.5,3.,0.]); ratio=np.array([1.,-.7,0.,np.nan,2.])
        support=np.array([True,True,True,False,True])
        metadata,_=gc.gene_metadata(ratio,support,mu)
        y=np.array([[0.,3.,1.,2.,0.],[2.,np.nan,0.,4.,0.],[np.nan]*5,
                    [1.,4.,2.,0.,0.],[3.,0.,1.,5.,0.],[0.,2.,4.,1.,0.]])
        return rng,x,params,mu,ratio,support,metadata,y,conditioning

    def test_complete_masked_derivative_and_exact_blocks(self):
        rng,x,params,mu,_,_,metadata,y,_=self.arrays()
        groups=('a',)*3+('b',)*3; mask=np.isfinite(y)
        def objective(p,block=2):
            return gc.conditioned_objective_gradient(p,x,y,mask,groups,groups,mu,metadata,.013,block)
        value,grads=objective(params)
        other,other_grads=objective(params,100)
        self.assertAlmostEqual(value,other,places=13)
        for actual,expected in zip(grads,other_grads): np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=1e-12)
        for j,param in enumerate(params):
            direction=rng.normal(size=param.shape); direction/=np.linalg.norm(direction)
            plus=[p.copy() for p in params]; minus=[p.copy() for p in params]
            plus[j]+=1e-6*direction; minus[j]-=1e-6*direction
            finite=(objective(plus)[0]-objective(minus)[0])/2e-6
            self.assertAlmostEqual(float(np.sum(grads[j]*direction)),finite,delta=3e-8)
        # The embedding, metadata map, context map and shared output all participate.
        for j in (3,4,5,7): self.assertGreater(float(np.linalg.norm(grads[j])),0.)

    def test_full_freegene_submodel_bounds_and_reference_information(self):
        _,x,params,mu,_,_,metadata,_,conditioning=self.arrays()
        direct=[p.copy() for p in params]; direct[-1][:]=0.
        expected=np.tanh(np.tanh(x@params[0]+params[1])@params[2])
        np.testing.assert_allclose(gc.conditioned_scores(direct,x,metadata,2)[0],expected,atol=0.,rtol=0.)
        z=gc.conditioned_scores(params,x,metadata,2)[0]
        self.assertTrue((np.abs(z)<=1).all())
        pred,_=gc.allocate_scores(z,('a',)*3+('b',)*3,mu)
        for rows in (slice(0,3),slice(3,6)): np.testing.assert_allclose(pred[rows].mean(0),mu,atol=1e-14)
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            m,r=gc.gene_metadata(np.array([1e308,-1e-300,np.nan]),np.array([1,1,0],bool),np.ones(3))
        self.assertTrue(np.isfinite(m).all()); self.assertEqual(r[2],0.)
        self.assertGreater(m[0,1],700.); self.assertLess(m[1,1],0.)
        self.assertEqual(m[2,3],0.)
        initialized=gc.initialize_parameters(3,3,5,conditioning,17)
        np.testing.assert_array_equal(initialized[0],np.random.default_rng(17).normal(0,1/np.sqrt(3),(3,3)))
        np.testing.assert_array_equal(gc.conditioned_scores(initialized,x,metadata)[0],np.zeros((6,5)))
        disclosure=gc.computation_disclosure(3,3,5,3,6,2)
        self.assertEqual(disclosure['parameters'],sum(p.size for p in initialized))
        self.assertGreater(disclosure['parameters'],disclosure['exchange_dynamic_parameters'])

    def test_tiny_transfer_persistence_boundaries_and_constant(self):
        _,x,_,_,ratio,support,_,y,conditioning=self.arrays()
        ids=tuple(f'r{i}' for i in range(6)); genes=tuple(f'g{i}' for i in range(5))
        base=BaseReference('constructed','direct-conditioned','frozen','native-row')
        features=FixedFeatures(x,('x0','x1','x2'),base,ids)
        batch=NativeBatch(features,y,np.isfinite(y),('a',)*3+('b',)*3,genes,ids)
        config=gc.SpatialConfig(hidden=3,steps=2,checkpoint_every=1)
        result=gc.fit_transfer_gene_conditioned_field(batch,batch.groups,ratio,support,config,conditioning)
        self.assertEqual(result.history[-1]['total_fits'],3)
        json.dumps(result.history,allow_nan=False)
        for fold,model in zip(result.history[0]['folds'],result.fold_models):
            keep=np.array([g!=fold['held_group'] for g in batch.groups])
            np.testing.assert_allclose(model.mean,x[keep].mean(0))
            np.testing.assert_allclose(model.mean_counts,gc._group_mean(gc._subset(batch,keep)))
        part=gc._subset(batch,np.arange(6)<3)
        scene=result.model.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids)
        np.testing.assert_array_equal(scene.select(('r2','r0')),scene.values[[2,0]])
        with self.assertRaises(ValueError):
            result.model.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids[:2])
        with tempfile.TemporaryDirectory() as directory:
            gc.save_gene_conditioned_result(result,directory); path=Path(directory)
            loaded=gc.GeneConditionedField.load(path/'model.npz')
            np.testing.assert_array_equal(loaded.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids).values,scene.values)
            self.assertTrue((path/'fold_0_model.npz').is_file()); self.assertTrue((path/'fold_1_model.npz').is_file())
            with np.load(path/'crossfit.npz',allow_pickle=False) as data:
                for key,expected in [('targets',y),('mask',batch.mask),('row_ids',ids),('groups',batch.groups),
                    ('scene_ids',batch.groups),('gene_ids',genes),('predictions',result.crossfit_predictions)]:
                    np.testing.assert_array_equal(data[key],expected)
                np.testing.assert_allclose(data['selected'],data['baselines']+float(data['transfer_alpha'])*(data['predictions']-data['baselines']))
            with np.load(path/'model.npz',allow_pickle=False) as data: self.assertNotIn('targets',data.files)
        self.assertFalse(result.crossfit_targets.flags.writeable)
        zero=NativeBatch(features,np.zeros_like(y),np.ones_like(y,bool),batch.groups,genes,ids)
        stalled=gc.fit_gene_conditioned_field(zero,batch.groups,ratio,support,gc.SpatialConfig(hidden=3,steps=0),conditioning)
        self.assertEqual(stalled.status,'STALLED_VALID'); self.assertEqual(stalled.model.alpha,0.)


if __name__=='__main__': unittest.main()
