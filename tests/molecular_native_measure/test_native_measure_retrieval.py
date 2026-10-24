"""Three small constructed contracts, not measured scientific validation."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from virtualst import native_measure_retrieval as nr
from virtualst.stagewise_native_risk import BaseReference, FixedFeatures, NativeBatch


def fixture():
    base=BaseReference('constructed','retrieval-H','fixed-context','observed-native')
    x=np.array([[-1.,.2,.8],[.1,.4,-.3],[.4,-.5,.2],[.7,.3,-.8],[-.2,1.,.4],
                [.3,-.7,.9],[.8,-.2,.1],[-.5,.6,-.4],[.2,.9,.3]])
    y=np.array([[0.,2.,1.],[2.,np.nan,3.],[np.nan,np.nan,np.nan],
                [1.,0.,2.],[3.,1.,np.nan],[0.,2.,4.],
                [2.,3.,0.],[np.nan,1.,2.],[4.,0.,1.]])
    ids=tuple(f'row{i}' for i in range(9)); groups=('a',)*3+('b',)*3+('c',)*3
    features=FixedFeatures(x,('f0','f1','f2'),base,ids)
    return NativeBatch(features,y,np.isfinite(y),groups,('g0','g1','g2'),ids)


class NoQueryRNA(FixedFeatures):
    @property
    def targets(self):
        raise AssertionError('deployment tried to read query RNA')


class NativeMeasureRetrievalTests(unittest.TestCase):
    def test_joint_key_query_amplitude_derivative_and_blocks(self):
        batch=fixture(); config=nr.RetrievalConfig(latent=2,steps=0,block_rows=2,ridge=.013)
        episodes=nr.prepare_episodes(batch,config); rng=np.random.default_rng(51)
        params=tuple(rng.normal(0,.3,p.shape) for p in nr.initialize_retrieval(3,3,config))
        value,grads,pred=nr.retrieval_objective_gradient(params,episodes,config)
        for j,p in enumerate(params):
            direction=rng.normal(size=p.shape); direction/=np.linalg.norm(direction)
            plus=[a.copy() for a in params]; minus=[a.copy() for a in params]
            plus[j]+=1e-6*direction; minus[j]-=1e-6*direction
            finite=(nr.retrieval_objective_gradient(plus,episodes,config)[0]-nr.retrieval_objective_gradient(minus,episodes,config)[0])/2e-6
            self.assertAlmostEqual(float(np.sum(grads[j]*direction)),finite,delta=4e-8)
        self.assertGreater(np.linalg.norm(grads[2]),1e-8)
        self.assertGreater(np.linalg.norm(grads[4]),1e-8)
        other=nr.retrieval_objective_gradient(params,episodes,replace(config,block_rows=4))
        self.assertAlmostEqual(value,other[0],delta=1e-13)
        np.testing.assert_allclose(pred,other[2],rtol=1e-13,atol=1e-13)
        for a,b in zip(grads,other[1]): np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-13)
        self.assertTrue((pred>=0).all())
        # Complete-profile fast path equals the explicit gene-wise definition.
        complete=NativeBatch(batch.features,np.where(batch.mask,batch.targets,0.),np.ones_like(batch.mask),
                             batch.groups,batch.gene_ids,batch.row_ids)
        full_episodes=nr.prepare_episodes(complete,config); ep=full_episodes[0]
        scores=nr._scores(ep.x@params[0]+params[1],nr._keys(params,ep.bank,'molecular'))
        explicit=np.zeros((len(ep.x),3))
        for group in ep.bank.groups:
            for g in range(3):
                columns=np.flatnonzero(np.array([d==group for d in ep.bank.atom_groups]) & ep.bank.mask[:,g])
                logits=scores[:,columns]; weights=np.exp(logits-logits.max(1,keepdims=True))
                weights/=weights.sum(1,keepdims=True)
                explicit[:,g]+=(weights@ep.bank.counts[columns,g])/len(ep.bank.groups)
        np.testing.assert_allclose(nr._mixture(scores,ep.bank),explicit,rtol=1e-13,atol=1e-13)
        _,fast_grads,_=nr.retrieval_objective_gradient(params,full_episodes,config)
        directions=tuple(rng.normal(size=p.shape) for p in params)
        plus=tuple(p+1e-6*d for p,d in zip(params,directions)); minus=tuple(p-1e-6*d for p,d in zip(params,directions))
        finite=(nr.retrieval_objective_gradient(plus,full_episodes,config)[0]-nr.retrieval_objective_gradient(minus,full_episodes,config)[0])/2e-6
        self.assertAlmostEqual(sum(float(np.sum(g*d)) for g,d in zip(fast_grads,directions)),finite,delta=6e-8)

    def test_actual_nested_exclusions_and_held_target_isolation(self):
        batch=fixture(); config=nr.RetrievalConfig(latent=2,steps=1,checkpoint_every=1,block_rows=2)
        changed=batch.targets.copy(); a=np.array([g=='a' for g in batch.groups]); observed=a[:,None]&batch.mask
        changed[observed]=changed[observed]*7+3
        shifted=NativeBatch(batch.features,changed,batch.mask,batch.groups,batch.gene_ids,batch.row_ids)
        e1=nr.prepare_episodes(batch,config)[0]; e2=nr.prepare_episodes(shifted,config)[0]
        self.assertEqual(e1.query_group,'a')
        np.testing.assert_array_equal(e1.bank.counts,e2.bank.counts)
        np.testing.assert_array_equal(e1.bank.molecular_mean,e2.bank.molecular_mean)
        np.testing.assert_array_equal(e1.x,e2.x)
        first=nr.fit_transfer_retrieval_field(batch,config); second=nr.fit_transfer_retrieval_field(shifted,config)
        # Global gamma is allowed to change; pre-gamma held-a candidate must not.
        np.testing.assert_array_equal(first.crossfit_predictions[a],second.crossfit_predictions[a])
        for p,q in zip(first.fold_states[0].params,second.fold_states[0].params): np.testing.assert_array_equal(p,q)
        for fold in first.history[0]['folds']:
            held=fold['held_group']; self.assertNotIn(held,fold['bank']['source_groups'])
            boundaries=next(h for h in fold['history'] if h.get('event')=='episode_boundaries')['episodes']
            for episode in boundaries:
                self.assertNotIn(held,episode['source_groups'])
                self.assertNotIn(episode['query_group'],episode['source_groups'])
                self.assertFalse(set(episode['query_ids'])&set(episode['source_row_ids']))
                bank_groups=tuple(dict.fromkeys(episode['source_groups']))
                means=[batch.features.values[np.array([g==d for g in batch.groups])].mean(0) for d in bank_groups]
                np.testing.assert_allclose(episode['image_mean'],np.mean(means,axis=0),atol=1e-14)
        self.assertEqual(first.work['model_fits'],4)
        self.assertEqual(first.work['episode_banks'],9)
        self.assertEqual(first.work['adam_updates'],4)
        # All-missing row is excluded as an atom, but kept among scaler source rows.
        allbank=first.model.bank
        self.assertIn('row2',allbank.excluded_atom_ids); self.assertNotIn('row2',allbank.atom_ids)
        self.assertIn('row2',allbank.source_row_ids)
        self.assertEqual(allbank.counts[allbank.atom_ids.index('row0'),0],0.)

    def test_tiny_persistence_query_slice_and_simple_kernel(self):
        batch=fixture(); config=nr.RetrievalConfig(latent=2,steps=0,block_rows=2)
        fit=nr.fit_transfer_retrieval_field(batch,config)
        query=NoQueryRNA(batch.features.values[:4]+.17,batch.features.feature_ids,batch.features.base_reference,
                         ('new0','new1','new2','new3'))
        prediction=fit.model.predict(query)
        subset=NoQueryRNA(query.values[[3,0]],query.feature_ids,query.base_reference,('new3','new0'))
        np.testing.assert_allclose(fit.model.predict(subset).values,prediction.select(subset.row_ids),rtol=1e-13,atol=1e-13)
        with tempfile.TemporaryDirectory() as directory:
            nr.save_retrieval_result(fit,directory)
            loaded=nr.NativeMeasureRetrieval.load(Path(directory)/'model.npz')
            np.testing.assert_array_equal(loaded.predict(query).values,prediction.values)
            with np.load(Path(directory)/'crossfit.npz',allow_pickle=False) as data:
                for name,expected in (('targets',batch.targets),('mask',batch.mask),('row_ids',batch.row_ids),
                                      ('groups',batch.groups),('gene_ids',batch.gene_ids),
                                      ('predictions',fit.crossfit_predictions),('baselines',fit.crossfit_baselines)):
                    np.testing.assert_array_equal(data[name],expected)
            meta=json.loads((Path(directory)/'history.json').read_text(encoding='utf-8'))
            self.assertEqual(len(meta['fold_states']),3)
            for i,path in enumerate(meta['fold_states']):
                state=nr.NativeMeasureRetrieval.load(Path(directory)/path)
                self.assertEqual(state.bank.source_row_ids,fit.fold_states[i].bank.source_row_ids)
                np.testing.assert_array_equal(state.reference_keys,fit.fold_states[i].reference_keys)
            with np.load(Path(directory)/'model.npz',allow_pickle=False) as data:
                model_meta=json.loads(str(data['metadata']))
                self.assertEqual(model_meta['reference_role'],'fitted_training_ancestors_not_query_RNA')
                self.assertNotIn('crossfit_targets',data.files)
        image_config=replace(config,mode='image_kernel')
        simple=nr.fit_retrieval_field(batch,image_config)
        self.assertTrue(np.isfinite(simple.model.predict(query).values).all())
        episodes=nr.prepare_episodes(batch,image_config)
        _,grads,_=nr.retrieval_objective_gradient(simple.model.params,episodes,image_config)
        np.testing.assert_array_equal(grads[2],np.zeros_like(grads[2]))
        np.testing.assert_array_equal(grads[3],np.zeros_like(grads[3]))
        self.assertEqual(simple.work['pair_scores_per_objective'],0)
        self.assertEqual(simple.work['fixed_mixture_builds'],3)
        self.assertEqual(simple.work['total_pair_scores'],simple.work['fixed_mixture_build_pairs'])
        self.assertEqual(simple.work['fixed_mixture_cache_bytes'],batch.targets.nbytes)
        cache_params=list(simple.model.params); cache_params[4]=np.array([.1,-.2]); cache_params[5]=np.array([.3])
        cached=nr.retrieval_objective_gradient(cache_params,episodes,image_config)
        uncached=nr.retrieval_objective_gradient(cache_params,tuple(replace(e,fixed_mixture=None) for e in episodes),image_config)
        self.assertAlmostEqual(cached[0],uncached[0],delta=1e-13)
        np.testing.assert_array_equal(cached[2],uncached[2])
        for g,h in zip(cached[1],uncached[1]): np.testing.assert_allclose(g,h,rtol=1e-13,atol=1e-13)
        self.assertTrue(all(not e.fixed_mixture.flags.writeable for e in episodes))
        zero=NativeBatch(batch.features,np.zeros_like(batch.targets),np.ones_like(batch.mask),batch.groups,batch.gene_ids,batch.row_ids)
        stalled=nr.fit_retrieval_field(zero,config)
        self.assertEqual(stalled.status,'STALLED_VALID'); self.assertEqual(stalled.model.alpha,0.)
        np.testing.assert_array_equal(stalled.model.predict(query).values,np.zeros((4,3)))


if __name__=='__main__': unittest.main()
