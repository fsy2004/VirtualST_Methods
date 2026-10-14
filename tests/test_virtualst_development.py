"""Prior, fitted state and evaluation boundary checks on constructed data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.virtualst.model import CountQueryEstimator,fit_count_prior
from src.virtualst.observation import ImageCase,CountObservation
from src.virtualst.development import save_model,load_model,count_metrics,prediction_barrier,digest


torch.set_num_threads(1)


def cases():
    result=[]
    for p,shift in [('a',0.),('b',1.)]:
        image=ImageCase(p,p,('s0','s1','s2'),torch.tensor([[0.,1.],[1.,0.],[.5,.5]],dtype=torch.float64)+shift,
                        torch.tensor([[0,1],[1,2]]), 'constructed','native','constructed H&E')
        obs=CountObservation(image.support_ids,('G0','G1','G2'),
            torch.tensor([[0.,1.,2.],[2.,1.,0.],[1.,3.,1.]],dtype=torch.float64)+shift,
            torch.ones((3,3),dtype=torch.bool),'constructed','native','constructed counts')
        result.append((image,obs))
    return result


class DevelopmentChecks(unittest.TestCase):
    def test_fitting_prior_mean_and_fisher_bound(self):
        training=cases()
        prior=fit_count_prior(training,('G0','G1','G2'),('G0','G2'),coordinates=2)
        expected=sum(obs.counts.mean(0) for _,obs in training)/2
        torch.testing.assert_close(prior['native_mean'],expected)
        self.assertEqual(prior['fit_groups'],('a','b'))
        ev=torch.linalg.eigvalsh(prior['initial_curvature'])
        self.assertLessEqual(float(ev.max()),1.+1e-12)
        # The fixed initial tangent transform restores direct local drive scale.
        c=prior['initial_curvature']
        actual=torch.linalg.solve(torch.eye(2,dtype=torch.float64)+c,torch.eye(2,dtype=torch.float64)+c)
        torch.testing.assert_close(actual,torch.eye(2,dtype=torch.float64))

    def test_prior_preserves_missing_mask_and_observed_zero(self):
        training=cases()
        training[0][1].observed[0,0]=False
        training[0][1].counts[0,0]=float('nan')
        prior=fit_count_prior(training,('G0','G1','G2'),('G0','G2'),coordinates=2)
        self.assertTrue(torch.isfinite(prior['descriptors']).all())
        self.assertAlmostEqual(float(prior['native_mean'][0]),(1.5+2.)/2)

    def test_no_pickle_fitted_model_restores_all_families(self):
        training=cases()
        genes=('G0','G1','G2')
        prior=fit_count_prior(training,genes,('G0','G2'),coordinates=2)
        for family in ('direct','direct_mlp','monotone','state'):
            with self.subTest(family=family), TemporaryDirectory() as folder:
                model=CountQueryEstimator(2,genes,prior['descriptors'],('G0','G2'),
                    assay='constructed',support='native',prior_source='constructed fitting prior',
                    prior_fit_groups=('a','b'),family=family,hidden_width=2)
                model.fit_preprocessing([image for image,_ in training])
                with torch.no_grad():
                    model.intercept.copy_(prior['baseline'].log())
                path=Path(folder)/'fitted.npz'
                identity=save_model(model,path)
                restored=load_model(path,expected_sha256=identity)
                torch.testing.assert_close(model.predict(training[0][0]).mean,
                                           restored.predict(training[0][0]).mean)
                self.assertEqual(restored.scaler.fit_groups,('a','b'))
                with self.assertRaises(ValueError):
                    load_model(path,expected_sha256='0'*64)

    def test_prediction_barrier_rejects_missing_or_changed_fields(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'field.npz'
            path.write_bytes(b'constructed persisted field placeholder')
            entry=dict(arm='direct',case='held',path=path.name,sha256=digest(path))
            prediction_barrier([entry],('direct','failed'),('held',),folder,{'failed':'numerical failure'})
            with self.assertRaises(ValueError):
                prediction_barrier([],('direct',),('held',),folder,{})
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                prediction_barrier([entry],('direct',),('held',),folder,{})

    def test_native_metrics_exact_mean_and_zero_count_terms(self):
        image,obs=cases()[0]
        result=count_metrics(torch.ones_like(obs.counts),obs,image)
        y=obs.counts
        expected=2*(1-y+y*(y.clamp_min(1).log()))
        self.assertAlmostEqual(result['poisson_deviance'],float(expected.mean()))
        self.assertEqual(result['observed_cells'],9)
        self.assertEqual(result['observed_edge_gene_pairs'],6)


if __name__=='__main__':unittest.main(verbosity=2)
