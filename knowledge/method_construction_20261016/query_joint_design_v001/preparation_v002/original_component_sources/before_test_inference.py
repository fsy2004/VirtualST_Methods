"""Joint b0 acquisition/inference and363-column inputs on invented counts/H."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import EndpointCounts,HOnlyQueryContext,SIX_GENE_IDS
from virtualst.method_construction_20261016.query_joint_design_v001.population import compile_joint_population
from virtualst.method_construction_20261016.query_joint_design_v001.optimizer import optimize_joint_design
from virtualst.method_construction_20261016.query_joint_design_v001.inference import (
    JointRequest,prepare_joint_request,acquire_joint_endpoints,estimate_joint_query,
    unavailable_joint_estimate,direct_features,DIRECT_FEATURE_NAMES)


def base(points=None,query='E:tile:0,0'):
    points=[(x,y) for y in range(2) for x in range(3)] if points is None else points
    xy=np.asarray(points,dtype=np.int64)
    return compile_geometry(tuple(f'{x}x{y}' for x,y in xy),xy,query_id=query,source_group='invented-held',geometry_input_id='invented-C')


def setup(points=None):
    population=compile_joint_population(base(points))
    solution=optimize_joint_design(population,{})
    counts=np.asarray([[1+(x+2*y+g)%7 for g in range(6)] for x,y in population.native_grid_xy],float)
    H=HOnlyQueryContext(population.base_fingerprint,population.support_ids,
        np.arange(len(counts)*8,dtype=float).reshape(-1,8)/7,'invented-PCA8','invented-H')
    return population,solution,counts,H


def observe(population,request,counts):
    lookup={s:i for i,s in enumerate(population.support_ids)}
    ids=tuple(reversed(request.endpoint_ids));genes=tuple(reversed(SIX_GENE_IDS))
    selected=counts[[lookup[s] for s in ids]][:,::-1]
    return EndpointCounts(request.fingerprint,request.query_id,request.source_group,ids,genes,selected,
        np.ones(selected.shape,bool),'invented-exact-S')


def full_truth(population,counts):
    a=counts[:,:2].sum(axis=1);b=counts[:,2:].sum(axis=1)
    return np.asarray([(a[i]*b[j]+a[j]*b[i])/2 for i,j in population.base_geometry.edges])


class JointInferenceChecks(unittest.TestCase):
    def test_exact_enumeration_unbiased_raw_convex_estimate_and_actual_endpoint_cost(self):
        pop,law,counts,H=setup();target=full_truth(pop,counts)
        values=[]
        for state in range(pop.n_states):
            request=prepare_joint_request(pop,law,state_index=state,image_context=H)
            provider=Mock(side_effect=lambda req:observe(pop,req,counts))
            payload=acquire_joint_endpoints(pop,law,request,provider)
            prediction=estimate_joint_query(pop,law,request,payload)
            provider.assert_called_once_with(request);self.assertEqual(request.provider_attempts,1)
            self.assertGreaterEqual(prediction.value,target[list(pop.edge_lists[state])].min()-1e-12)
            self.assertLessEqual(prediction.value,target[list(pop.edge_lists[state])].max()+1e-12)
            self.assertEqual(prediction.unique_endpoint_count,pop.endpoint_budget)
            self.assertEqual(prediction.six_gene_entry_count,6*pop.endpoint_budget)
            self.assertTrue(prediction.raw_unclipped);self.assertIsNone(prediction.physical_assay_cost)
            values.append(prediction.value)
        self.assertAlmostEqual(float(law.p@values),float(target.mean()),places=11)

    def test_provider_failure_consumes_attempt_and_frozen_law_cannot_change_after_counts(self):
        pop,law,counts,H=setup();request=prepare_joint_request(pop,law,state_index=0)
        provider=Mock(side_effect=ValueError('missing requested native RNA'))
        with self.assertRaises(ValueError):
            acquire_joint_endpoints(pop,law,request,provider)
        with self.assertRaisesRegex(RuntimeError,'no retry'):
            acquire_joint_endpoints(pop,law,request,provider)
        self.assertEqual(provider.call_count,1)
        altered=replace(law,moment_identities=(('different','after-assay'),),fingerprint='')
        with self.assertRaisesRegex(ValueError,'frozen law'):
            estimate_joint_query(pop,altered,request,observe(pop,request,counts))

    def test_only_exact_S_six_genes_complete_native_counts_and_original_roles(self):
        pop,law,counts,H=setup();request=prepare_joint_request(pop,law,state_index=0)
        payload=observe(pop,request,counts)
        with self.assertRaisesRegex(TypeError,'full truth array'):
            estimate_joint_query(pop,law,request,counts)
        missing=replace(payload,endpoint_ids=payload.endpoint_ids[:-1],counts=payload.counts[:-1],observed=payload.observed[:-1])
        with self.assertRaisesRegex(ValueError,'outside-S'):
            estimate_joint_query(pop,law,request,missing)
        for change in ({'endpoint_ids':('99x99',)+payload.endpoint_ids[1:]},{'source_group':'other'}):
            with self.assertRaises(ValueError):
                estimate_joint_query(pop,law,request,replace(payload,**change))
        for change in ({'role':'full_held_truth'},{'gene_ids':('FAKE',)*6},
                       {'observed':np.zeros(payload.observed.shape,bool)}):
            with self.assertRaises(ValueError):
                replace(payload,**change)
        damaged=replace(payload)
        object.__setattr__(damaged,'counts',np.full(damaged.counts.shape,.5))
        with self.assertRaisesRegex(ValueError,'integers'):
            estimate_joint_query(pop,law,request,damaged)

    def test_census_counts_only_ACTIVE_vertices_with_isolated_missing_RNA(self):
        pop,law,counts,H=setup([(0,0),(1,0),(2,0),(3,3)])
        counts[3]=np.nan;request=prepare_joint_request(pop,law,image_context=H)
        self.assertEqual(set(request.endpoint_ids),{'0x0','1x0','2x0'})
        prediction=estimate_joint_query(pop,law,request,observe(pop,request,counts))
        self.assertTrue(prediction.census)
        self.assertEqual(prediction.value,float(full_truth(pop,counts).mean()))
        self.assertEqual(prediction.six_gene_entry_count,18)
        z,_,_=direct_features(pop,law,request,observe(pop,request,counts),H)
        self.assertEqual(z[129+15],1)  # Catalogue/H retain isolatedslot15.
        self.assertEqual(z[145+15],0)  # RNA mask does not assay it.
        empty=base([(0,0),(3,3)])
        value=unavailable_joint_estimate(empty)
        self.assertFalse(value.available);self.assertIsNone(value.value);self.assertEqual(value.six_gene_entry_count,0)

    def test_joint_law_request_H_and_observation_tampering_is_detected(self):
        pop,law,counts,H=setup();request=prepare_joint_request(pop,law,state_index=0,image_context=H)
        payload=observe(pop,request,counts)
        damaged=replace(law);object.__setattr__(damaged,'a',np.zeros_like(damaged.a))
        with self.assertRaises(ValueError):
            estimate_joint_query(pop,damaged,request,payload)
        changed=replace(request);object.__setattr__(changed,'image_context_identity','post-assay-H')
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            estimate_joint_query(pop,law,changed,payload)
        damaged_H=replace(H);object.__setattr__(damaged_H,'features',H.features+1)
        with self.assertRaisesRegex(ValueError,'frozen identity'):
            direct_features(pop,law,request,payload,damaged_H)

    def test_lawful_reference_on_model_failure_remains_deployable_with_receipt(self):
        pop,law,counts,H=setup()
        failed=optimize_joint_design(pop,{'bad':-np.eye(pop.n_edges)})
        self.assertEqual(failed.certificate['status'],'REFERENCE_ON_CONSTRUCTION_FAILURE')
        self.assertIsNone(failed.certificate['upper_bound'])
        request=prepare_joint_request(pop,failed,state_index=0)
        value=estimate_joint_query(pop,failed,request,observe(pop,request,counts))
        self.assertTrue(value.available);self.assertEqual(value.solution_status,'REFERENCE_ON_CONSTRUCTION_FAILURE')

    def test_fixed363_control_all_H_counts_masks_observed_edges_coefficients_and_p(self):
        pop,law,counts,H=setup();request=prepare_joint_request(pop,law,state_index=0,image_context=H)
        payload=observe(pop,request,counts);z,names,identity=direct_features(pop,law,request,payload,H)
        self.assertEqual(z.shape,(363,));self.assertEqual(len(names),363);self.assertEqual(names,DIRECT_FEATURE_NAMES)
        self.assertEqual(z[0],1);self.assertAlmostEqual(z[362],law.p[0],places=15)
        self.assertEqual(z[360],pop.n_edges);self.assertEqual(z[361],pop.endpoint_budget)
        self.assertEqual(z[145:161].sum(),pop.endpoint_budget)
        self.assertEqual(z[129:145].sum(),len(pop.support_ids))
        self.assertAlmostEqual(float(z[336:360].sum()),1.,places=13)
        self.assertEqual(z[329],estimate_joint_query(pop,law,request,payload).value)
        refq=law.reference_q[pop.offsets[0]:pop.offsets[1]]
        refp=pop.state_probabilities(law.reference_q)[0]
        self.assertAlmostEqual(z[330],float((refq/refp)@full_truth(pop,counts)[list(pop.edge_lists[0])]),places=12)
        columns={s:i for i,s in enumerate(pop.support_ids)}
        for ident in request.endpoint_ids:
            x,y=map(int,ident.split('x'));slot=4*y+x
            np.testing.assert_array_equal(z[161+6*slot:161+6*(slot+1)],counts[columns[ident]])
            np.testing.assert_array_equal(z[1+8*slot:1+8*(slot+1)],H.features[columns[ident]])
        self.assertTrue(identity);self.assertFalse(z.flags.writeable)
        # Policy provenance is carried by the law/request, while the compiler
        # identity remains common across ROI/law values of those same columns.
        other_law=replace(law,moment_identities=(('other-source-model','different-state'),),fingerprint='')
        other_request=prepare_joint_request(pop,other_law,state_index=0,image_context=H)
        self.assertEqual(identity,direct_features(pop,other_law,other_request,observe(pop,other_request,counts),H)[2])

    def test_unobserved_truth_never_enters_features_and_seed_reproduces_state(self):
        pop,law,counts,H=setup();request=prepare_joint_request(pop,law,seed=20261017,image_context=H)
        repeated=prepare_joint_request(pop,law,seed=20261017,image_context=H)
        self.assertEqual(request.state_index,repeated.state_index)
        first=direct_features(pop,law,request,observe(pop,request,counts),H)
        changed=counts.copy()
        for i,ident in enumerate(pop.support_ids):
            if ident not in request.endpoint_ids:
                changed[i]=10**6
        second=direct_features(pop,law,request,observe(pop,request,changed),H)
        np.testing.assert_array_equal(first[0],second[0]);self.assertEqual(first[2],second[2])
        unbound=prepare_joint_request(pop,law,state_index=request.state_index)
        with self.assertRaisesRegex(ValueError,'bound before'):
            direct_features(pop,law,unbound,observe(pop,unbound,counts),H)


if __name__=='__main__':
    unittest.main()
