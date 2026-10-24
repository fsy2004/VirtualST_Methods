"""Three bounded constructed contracts; no measured inputs or scientific claims."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from virtualst import molecular_exchange_field as ex
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch


class MolecularExchangeTests(unittest.TestCase):
    def setup_arrays(self):
        rng=np.random.default_rng(31)
        x=rng.normal(size=(6,3)); H=3; G=5
        params=(rng.normal(0,.4,(3,H)),rng.normal(0,.1,H),rng.normal(0,.3,(H,G)),
                rng.normal(0,.5,(H,4)),np.array([-.4]))
        mean=np.array([1.,2.,1.5,3.,0.])
        graph=ex.build_graph(np.array([1.,-.7,.4,0.,2.]),np.ones(G,bool),mean)
        y=np.array([[0.,3.,1.,2.,0.],[2.,np.nan,0.,4.,0.],[np.nan]*5,
                    [1.,4.,2.,0.,0.],[3.,0.,1.,5.,0.],[0.,2.,4.,1.,0.]])
        return rng,x,params,mean,graph,y

    def test_complete_masked_joint_derivative(self):
        rng,x,params,mean,graph,y=self.setup_arrays()
        mask=np.isfinite(y); groups=('a',)*3+('b',)*3; scenes=groups
        for mode in ('dynamic','static','identity'):
            def objective(p):
                return ex.exchange_objective_gradient(p,x,y,mask,groups,scenes,mean,graph,mode,.013)
            _,grads=objective(params)
            # Each parameter block separately; dynamic U includes both gate and evidence paths.
            for j,param in enumerate(params):
                direction=rng.normal(size=param.shape); direction/=np.linalg.norm(direction)
                plus=[p.copy() for p in params]; minus=[p.copy() for p in params]
                plus[j]+=1e-6*direction; minus[j]-=1e-6*direction
                finite=(objective(plus)[0]-objective(minus)[0])/2e-6
                self.assertAlmostEqual(float(np.sum(grads[j]*direction)),finite,delta=3e-8)
        self.assertGreater(np.linalg.norm(grads[0]),0.)

    def test_positive_lift_bound_identity_and_unsupported(self):
        _,x,params,mean,graph,_=self.setup_arrays()
        z,h,v=ex.exchange_scores(params,x,graph)
        self.assertLessEqual(np.max(np.abs(z)),1.+1e-14)
        for i in range(len(x)):
            P=ex.lifted_operator(h[i],params,graph)
            self.assertTrue((P>=0).all()); np.testing.assert_allclose(P.sum(1),1.)
            channels=np.column_stack(((1+v[i])/2,(1-v[i])/2)).ravel()
            u=(P@(P@channels)).reshape(-1,2)
            np.testing.assert_allclose(u.sum(1),1.,atol=1e-14)
            np.testing.assert_allclose(u[:,0]-u[:,1],z[i],atol=1e-14)
        np.testing.assert_array_equal(z[:,3:],v[:,3:])
        np.testing.assert_array_equal(ex.exchange_scores(params,x,graph,'identity')[0],v)
        empty=ex.build_graph(np.full(5,np.nan),np.zeros(5,bool),mean)
        np.testing.assert_array_equal(ex.exchange_scores(params,x,empty)[0],v)
        extreme=ex.build_graph(np.array([1e308,1e-300]),np.ones(2,bool),np.ones(2))
        np.testing.assert_array_equal(extreme.strengths,np.ones(1))
        self.assertTrue(np.isfinite(extreme.descriptors).all())
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            inactive=ex.build_graph(np.array([1e-300,2e-300,1e308]),np.ones(3,bool),np.array([1.,1.,0.]))
        self.assertTrue(np.isfinite(inactive.strengths).all())
        self.assertTrue(np.isfinite(inactive.descriptors).all())
        pred,_=ex.allocate_scores(z,('a',)*3+('b',)*3,mean)
        np.testing.assert_allclose(pred[:3].mean(0),mean,atol=1e-14)
        np.testing.assert_allclose(pred[3:].mean(0),mean,atol=1e-14)

    def test_tiny_transfer_persistence_scene_slice_and_stalled(self):
        _,x,_,_,_,y=self.setup_arrays()
        # Every group observes every gene; missing row remains lawful full-scene input.
        ids=tuple(f'r{i}' for i in range(6)); genes=tuple(f'g{i}' for i in range(5))
        base=BaseReference('constructed','exchange','frozen','native-row')
        features=FixedFeatures(x,('x0','x1','x2'),base,ids)
        batch=NativeBatch(features,y,np.isfinite(y),('a',)*3+('b',)*3,genes,ids)
        ratio=np.array([1.,-.7,.4,0.,2.]); config=ex.SpatialConfig(hidden=3,steps=2,checkpoint_every=1)
        result=ex.fit_transfer_exchange_field(batch,batch.groups,ratio,config=config)
        self.assertEqual(result.history[-1]['total_fits'],3)
        self.assertEqual(result.crossfit_predictions.shape,y.shape)
        json.dumps(result.history,allow_nan=False)
        for fold in result.history[0]['folds']:
            rows=np.array([g!=fold['held_group'] for g in batch.groups])
            np.testing.assert_allclose(fold['feature_mean'],x[rows].mean(0))
        part=ex._subset(batch,np.arange(6)<3)
        scene=result.model.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids)
        np.testing.assert_array_equal(scene.select(('r2','r0')),scene.values[[2,0]])
        with self.assertRaises(ValueError):
            result.model.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids[:2])
        with tempfile.TemporaryDirectory() as directory:
            ex.save_exchange_result(result,directory)
            loaded=ex.MolecularExchangeField.load(Path(directory)/'model.npz')
            np.testing.assert_array_equal(loaded.predict_scene(part.features,scene_id='a',complete_row_ids=part.row_ids).values,scene.values)
            with np.load(Path(directory)/'crossfit.npz',allow_pickle=False) as data:
                np.testing.assert_array_equal(data['predictions'],result.crossfit_predictions)
                np.testing.assert_array_equal(data['targets'],batch.targets)
                np.testing.assert_array_equal(data['mask'],batch.mask)
                np.testing.assert_array_equal(data['row_ids'],batch.row_ids)
                np.testing.assert_array_equal(data['groups'],batch.groups)
                np.testing.assert_array_equal(data['scene_ids'],batch.groups)
                np.testing.assert_array_equal(data['gene_ids'],batch.gene_ids)
            self.assertFalse(result.crossfit_targets.flags.writeable)
            with np.load(Path(directory)/'model.npz',allow_pickle=False) as data:
                self.assertNotIn('targets',data.files)
        zero=NativeBatch(features,np.zeros_like(y),np.ones_like(y,bool),batch.groups,genes,ids)
        stalled=ex.fit_exchange_field(zero,batch.groups,ratio,config=ex.SpatialConfig(hidden=3,steps=0))
        self.assertEqual(stalled.status,'STALLED_VALID'); self.assertEqual(stalled.model.alpha,0.)


if __name__=='__main__': unittest.main()
