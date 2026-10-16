"""Exact finite-population checks; every count/feature value is invented."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import (
    compile_geometry,compile_finite_design)
from virtualst.method_construction_20261016.query_sampling_v001.inference import (
    SIX_GENE_IDS,EndpointCounts,HOnlyQueryContext,freeze_helper,load_helper_snapshot,
    prepare_acquisition,acquire_endpoints,estimate_query,compare_paired,estimate_direct_conditional)

WORK=Path(__file__).resolve().parents[3]/'work/method_construction_20261016/query_sampling_v001'


def geometry(grid=((0,0),(1,0),(1,1),(0,1)),query_id='inventedROI',source='inventedSource'):
    xy=np.asarray(grid,dtype=np.int64)
    return compile_geometry(tuple(f'{x}x{y}' for x,y in xy),xy,
        query_id=query_id,source_group=source,geometry_input_id='invented-catalogue')


def native_counts(design):
    index=np.arange(len(design.support_ids))
    # Two nonconstant, unequal endpoint program patterns with genuine zero genes.
    a=np.array([1,2,4,7])[:len(index)];b=np.array([9,3,2,6])[:len(index)]
    return np.column_stack((a,np.zeros(len(index)),b,np.zeros((len(index),3))))


def edge_truth(design,counts):
    a=counts[:,:2].sum(axis=1);b=counts[:,2:].sum(axis=1)
    return np.array([(a[i]*b[j]+a[j]*b[i])/2 for i,j in design.edges])


def observe(design,request,counts):
    # Full invented population exists only in this TEST fixture provider. The
    # estimator receives precisely the requested native rows in reversed order.
    lookup={s:i for i,s in enumerate(design.support_ids)}
    ids=tuple(reversed(request.endpoint_ids));genes=tuple(reversed(SIX_GENE_IDS))
    subset=counts[[lookup[s] for s in ids]][:,::-1]
    return EndpointCounts(request.fingerprint,design.query_id,design.source_group,ids,genes,
        subset,np.ones(subset.shape,bool),'invented-assay:'+request.fingerprint)


class SparseEndpointInference(unittest.TestCase):
    def test_enumeration_unbiasedness_exact_risk_and_strict_same_S_gain(self):
        d=geometry();counts=native_counts(d);t=edge_truth(d,counts)
        helper=freeze_helper(d,[2.,-3.,1.,4.],feature_identity='inventedH',model_identity='fixed-before-design')
        outputs={mode:[] for mode in ('srs','rb')}
        for i in range(d.n_designs):
            request=prepare_acquisition(d,[helper],draw_index=i)
            provider=Mock(side_effect=lambda r:observe(d,r,counts))
            observation=acquire_endpoints(d,request,provider)
            values=[estimate_query(d,request,observation,mode=m,helper=helper) for m in outputs]
            provider.assert_called_once_with(request)
            self.assertEqual(request.provider_attempts,1)
            self.assertEqual(values[0].endpoint_ids,values[1].endpoint_ids)
            self.assertEqual(values[0].six_gene_entry_count,values[1].six_gene_entry_count)
            for mode,value in zip(outputs,values):
                outputs[mode].append(value.value)
                self.assertEqual(value.six_gene_entry_count,6*len(request.endpoint_ids))
                self.assertIsNone(value.physical_assay_cost)
        r=t-helper.values
        risks={}
        for mode,values in outputs.items():
            values=np.asarray(values);self.assertAlmostEqual(float(d.probabilities@values),t.mean(),places=12)
            risks[mode]=float(d.probabilities@(values-t.mean())**2)
            self.assertAlmostEqual(risks[mode],float(r@d.covariance(mode)@r),places=11)
        self.assertGreater(risks['srs'],risks['rb'])
        loss_within=0.
        for group in d.endpoint_groups.values():
            p=d.probabilities[list(group)];values=np.asarray(outputs['srs'])[list(group)]
            conditional=float(p@values/p.sum())
            loss_within+=float(p@((values-conditional)**2))
        self.assertAlmostEqual(risks['srs']-risks['rb'],loss_within,places=11)

    def test_constants_cancel_and_bad_fixed_helper_can_be_worse_than_molecular_only(self):
        d=geometry();counts=native_counts(d);t=edge_truth(d,counts)
        helpers=[freeze_helper(d,v,feature_identity='inventedH',model_identity=str(k))
            for k,v in enumerate((np.array([1.,4.,-2.,5.]),np.array([1.,4.,-2.,5.])+123,
                                  t+13,3*t))]
        plain=[];bad=[]
        for i in range(d.n_designs):
            request=prepare_acquisition(d,helpers,draw_index=i);observation=observe(d,request,counts)
            values=[estimate_query(d,request,observation,helper=h).value for h in helpers]
            self.assertAlmostEqual(values[0],values[1],places=12)
            self.assertAlmostEqual(values[2],t.mean(),places=12)
            plain.append(estimate_query(d,request,observation).value);bad.append(values[3])
        self.assertGreater(np.mean((np.array(bad)-t.mean())**2),np.mean((np.array(plain)-t.mean())**2))

    def test_path_no_ambiguity_and_census_are_exact_where_required(self):
        for grid in (((0,0),(1,0)),((0,0),(1,0),(2,0)),((0,0),(1,0),(2,0),(3,0))):
            d=geometry(grid);counts=native_counts(d);t=edge_truth(d,counts)
            helper=freeze_helper(d,np.arange(d.n_edges)*2.,feature_identity='H',model_identity='fixed')
            for i in range(d.n_designs):
                request=prepare_acquisition(d,[helper],draw_index=i);obs=observe(d,request,counts)
                a=estimate_query(d,request,obs,mode='srs',helper=helper).value
                b=estimate_query(d,request,obs,mode='rb',helper=helper).value
                self.assertAlmostEqual(a,b,places=12)
                if d.m==d.n_edges:
                    self.assertAlmostEqual(a,t.mean(),places=12)

    def test_empty_query_never_calls_provider_or_fabricates_zero(self):
        d=geometry(((0,0),(2,2)));request=prepare_acquisition(d);provider=Mock()
        self.assertIsNone(acquire_endpoints(d,request,provider));provider.assert_not_called()
        value=estimate_query(d,request,None)
        self.assertFalse(value.available);self.assertIsNone(value.value)
        self.assertEqual(value.six_gene_entry_count,0)

    def test_missing_or_outsideS_and_wrong_roles_cannot_shrink_population(self):
        d=geometry();counts=native_counts(d);request=prepare_acquisition(d,draw_index=0)
        obs=observe(d,request,counts)
        with self.assertRaisesRegex(TypeError,'never a full truth'):
            estimate_query(d,request,counts)
        missing=replace(obs,endpoint_ids=obs.endpoint_ids[:-1],counts=obs.counts[:-1],observed=obs.observed[:-1])
        with self.assertRaisesRegex(ValueError,'outside-S'):
            estimate_query(d,request,missing)
        outside=replace(obs,endpoint_ids=('99x99',)+obs.endpoint_ids[1:])
        with self.assertRaisesRegex(ValueError,'outside-S'):
            estimate_query(d,request,outside)
        mask=obs.observed.copy();mask[0,0]=False
        with self.assertRaisesRegex(ValueError,'Missing endpoint'):
            replace(obs,observed=mask)
        for change in ({'role':'held_truth'},{'gene_ids':SIX_GENE_IDS[:-1]+('REPLACED',)}):
            with self.assertRaises(ValueError):
                replace(obs,**change)
        with self.assertRaises(ValueError):
            estimate_query(d,replace(request,source_group='other'),obs)

    def test_failed_acquisition_cannot_retry_and_new_helper_is_not_postfit(self):
        d=geometry();request=prepare_acquisition(d,draw_index=0)
        provider=Mock(side_effect=ValueError('missing approved endpoint'))
        with self.assertRaises(ValueError):
            acquire_endpoints(d,request,provider)
        with self.assertRaisesRegex(RuntimeError,'no retry'):
            acquire_endpoints(d,request,provider)
        self.assertEqual(provider.call_count,1)
        helper=freeze_helper(d,np.ones(d.n_edges),feature_identity='H',model_identity='after-assay')
        with self.assertRaisesRegex(ValueError,'not bound before'):
            estimate_query(d,request,observe(d,request,native_counts(d)),helper=helper)

    def test_paired_five_arms_share_one_payload_and_actual_endpoint_cost(self):
        d=geometry();h=[freeze_helper(d,np.arange(4)+offset,feature_identity='H',model_identity=mode,
            training_design=mode) for mode,offset in (('rb',0),('srs',2))]
        request=prepare_acquisition(d,h,draw_index=0);provider=Mock(side_effect=lambda r:observe(d,r,native_counts(d)))
        obs=acquire_endpoints(d,request,provider)
        result=compare_paired(d,request,obs,rb_helper=h[0],srs_helper=h[1])
        self.assertEqual(len(result),5);self.assertEqual(provider.call_count,1)
        self.assertEqual(len({e.endpoint_ids for e in result.values()}),1)
        self.assertEqual(len({e.six_gene_entry_count for e in result.values()}),1)

    def test_general_padded_same_S_design_is_conditioned_and_charged_exactly(self):
        base=geometry();d=compile_finite_design(base,[(i,) for i in range(4)],[.25]*4,
            rule='invented-four-endpoint-padding',observed_endpoint_sets=[base.support_ids]*4)
        counts=native_counts(d);t=edge_truth(d,counts)
        for i in range(d.n_designs):
            request=prepare_acquisition(d,draw_index=i);obs=observe(d,request,counts)
            rb=estimate_query(d,request,obs);ordinary=estimate_query(d,request,obs,mode='ordinary')
            self.assertAlmostEqual(rb.value,t.mean(),places=12)
            self.assertEqual(rb.unique_endpoint_count,4);self.assertEqual(ordinary.six_gene_entry_count,24)
            self.assertEqual(rb.sampled_edge_count,1)

    def test_helper_snapshot_reload_and_immutability_preserve_inference(self):
        d=geometry();helper=freeze_helper(d,np.arange(4.),feature_identity='H',model_identity='model')
        WORK.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK,prefix='helper-') as directory:
            stem=Path(directory)/'frozen';helper.save(stem);loaded=load_helper_snapshot(stem,d)
            self.assertEqual(helper.identity,loaded.identity)
            np.testing.assert_array_equal(helper.values,loaded.values)
            with self.assertRaises(ValueError):
                loaded.values.setflags(write=True)
            with self.assertRaises(ValueError):
                load_helper_snapshot(stem,geometry(query_id='altered'))
            array=Path(str(stem)+'.npz');np.savez(array,values=np.ones(4))
            with self.assertRaisesRegex(ValueError,'array integrity'):
                load_helper_snapshot(stem,d)

    def test_direct_interface_uses_same_bound_H_and_sparse_counts_without_unbiased_claim(self):
        d=geometry();context=HOnlyQueryContext(d.fingerprint,d.support_ids,np.ones((4,8)),'H8','image')
        model=Mock();model.identity='direct';model.predict_query.return_value=-4.
        request=prepare_acquisition(d,draw_index=0,image_context=context,direct_model_identities=[model.identity])
        obs=observe(d,request,native_counts(d));value=estimate_direct_conditional(d,request,obs,context,model)
        self.assertEqual(value.value,-4.);self.assertFalse(value.raw_design_unbiased_for_fixed_query)
        model.predict_query.assert_called_once_with(context,request,obs)
        self.assertEqual(value.six_gene_entry_count,6*len(request.endpoint_ids))
        with self.assertRaisesRegex(ValueError,'bound before'):
            estimate_direct_conditional(d,request,obs,replace(context,input_identity='otherH'),model)

    def test_whole_active_population_census_overrides_deliberately_wrong_direct_coefficients(self):
        base=geometry();d=compile_finite_design(base,[(i,) for i in range(4)],[.25]*4,
            rule='declared-four-active-endpoint-census',observed_endpoint_sets=[base.support_ids]*4)
        counts=native_counts(d);target=float(edge_truth(d,counts).mean())
        helper=freeze_helper(d,[900.,-800.,100.,700.],feature_identity='H',model_identity='bad-H-helper')
        context=HOnlyQueryContext(d.fingerprint,d.support_ids,np.ones((4,8)),'H8','image')
        model=Mock();model.identity='deliberately-wrong-direct';model.coefficients=np.full(362,1e6)
        model.predict_query.return_value=-1e9
        for i in range(d.n_designs):
            request=prepare_acquisition(d,[helper],draw_index=i,image_context=context,direct_model_identities=[model.identity])
            obs=observe(d,request,counts)
            for mode in ('ordinary','rb'):
                self.assertEqual(estimate_query(d,request,obs,mode=mode,helper=helper).value,target)
            direct=estimate_direct_conditional(d,request,obs,context,model)
            self.assertEqual(direct.value,target)
            self.assertEqual(direct.six_gene_entry_count,24)
            self.assertEqual(direct.reason,'known_active_population_census')
        model.predict_query.assert_not_called()

    def test_active_path_census_ignores_isolated_catalogue_node_with_missing_RNA(self):
        d=geometry(((0,0),(1,0),(2,0),(3,3)))
        counts=native_counts(d).astype(float);counts[3]=np.nan
        helper=freeze_helper(d,[900.,-800.],feature_identity='H',model_identity='wrong-helper')
        context=HOnlyQueryContext(d.fingerprint,d.support_ids,np.ones((4,8)),'H8','image-with-isolate')
        model=Mock();model.identity='wrong-direct';model.coefficients=np.full(362,1e6)
        request=prepare_acquisition(d,[helper],draw_index=0,image_context=context,direct_model_identities=[model.identity])
        self.assertEqual(set(request.endpoint_ids),{'0x0','1x0','2x0'})
        self.assertNotIn('3x3',request.endpoint_ids)
        obs=observe(d,request,counts)
        target=float(edge_truth(d,counts).mean())
        for mode in ('ordinary','rb'):
            value=estimate_query(d,request,obs,mode=mode,helper=helper)
            self.assertEqual(value.value,target);self.assertEqual(value.unique_endpoint_count,3)
            self.assertEqual(value.six_gene_entry_count,18)
        self.assertEqual(estimate_direct_conditional(d,request,obs,context,model).value,target)
        model.predict_query.assert_not_called()


if __name__=='__main__':
    unittest.main()
