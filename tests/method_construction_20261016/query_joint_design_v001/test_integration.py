"""One constructed learning->jointlaw->typedassay->matchedcontrol chain."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.inference import EndpointCounts,HOnlyQueryContext,SIX_GENE_IDS
from virtualst.method_construction_20261016.query_sampling_v001.learning import InputAncestry
from virtualst.method_construction_20261016.query_joint_design_v001.population import compile_joint_population
from virtualst.method_construction_20261016.query_joint_design_v001.optimizer import optimize_joint_design
from virtualst.method_construction_20261016.query_joint_design_v001.moments import MomentImageROI,MomentTrainingROI,fit_moment_shapes,predict_moment_shapes
from virtualst.method_construction_20261016.query_joint_design_v001.inference import prepare_joint_request,acquire_joint_endpoints,estimate_joint_query,direct_features
from virtualst.method_construction_20261016.query_joint_design_v001.direct import JointDirectROI,fit_joint_direct_ridge,estimate_direct_joint_query,JointDirectModel


def fixture(source,index,*,census=False):
    rng=np.random.default_rng(index)
    xy=np.array([(0,0),(1,0),(1,1),(0,1)] if census else [(x,y) for y in range(2) for x in range(3)])
    ids=tuple(f'{x}x{y}' for x,y in xy)
    base=compile_geometry(ids,xy,query_id=source+':query',source_group=source,geometry_input_id='inventedC:'+source)
    H=rng.normal(size=(len(xy),8));X=(H[base.edges[:,0],:2]+H[base.edges[:,1],:2])/2
    image=MomentImageROI(geometry=base,X=X,feature_names=('toy_H0','toy_H1'),feature_identity='invented_global_edge_contract',h_input_identity='inventedH:'+source,feature_contract='constructed_tiny')
    context=HOnlyQueryContext(base.fingerprint,ids,H,'PCA8:invented_transform','inventedH:'+source)
    counts=rng.integers(0,4,size=(len(ids),6));A=counts[:,:2].sum(axis=1);B=counts[:,2:].sum(axis=1)
    i,j=base.edges.T;t=(A[i]*B[j]+A[j]*B[i])/2
    pop=compile_joint_population(base)
    def provider(request):
        take=[ids.index(s) for s in request.endpoint_ids]
        return EndpointCounts(request.fingerprint,request.query_id,request.source_group,request.endpoint_ids,
            SIX_GENE_IDS,counts[take],np.ones((len(take),6),bool),'inventedRNA:'+source)
    ancestry=(InputAncestry(image.h_input_identity,source),InputAncestry('inventedRNA:'+source,source,modality='training_truth'))
    return image,context,pop,t,provider,ancestry


class CompleteJointCoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training=[fixture('fitA',10),fixture('fitB',11,census=True),fixture('fitC',12)]
        records=[MomentTrainingROI(image=f[0],full_t=f[3],observed_edges=np.ones(len(f[3]),bool),input_ancestry=f[5]) for f in cls.training]
        cls.state=fit_moment_shapes(records,allowed_fit_sources=('fitA','fitB','fitC'),held_sources=('heldE','heldCensus'),evidence_kind='constructed')
        direct=[]
        for image,context,pop,t,provider,ancestry in cls.training:
            law=optimize_joint_design(pop,predict_moment_shapes(cls.state,image),moment_identities={s:m.identity for s,m in cls.state.models.items()})
            rows=[]
            for index in range(pop.n_states):
                request=prepare_joint_request(pop,law,state_index=index,image_context=context)
                obs=acquire_joint_endpoints(pop,law,request,provider)
                z,names,identity=direct_features(pop,law,request,obs,context);rows.append(z)
            direct.append(JointDirectROI(pop,law,np.asarray(rows),float(t.mean()),names,identity,ancestry))
        cls.direct=fit_joint_direct_ridge(direct,allowed_fit_sources=('fitA','fitB','fitC'),held_sources=('heldE','heldCensus'))

    def test_held_typed_predictions_preserve_exact_design_mean_and_all_control_inputs(self):
        image,context,pop,t,provider,_=fixture('heldE',99)
        models=predict_moment_shapes(self.state,image);law=optimize_joint_design(pop,models,moment_identities={s:m.identity for s,m in self.state.models.items()})
        molecular=[];direct=[]
        for index in range(pop.n_states):
            request=prepare_joint_request(pop,law,state_index=index,image_context=context,direct_model_identity=self.direct.identity)
            obs=acquire_joint_endpoints(pop,law,request,provider)
            molecular.append(estimate_joint_query(pop,law,request,obs).value)
            direct.append(estimate_direct_joint_query(pop,law,request,obs,context,self.direct).value)
            z,names,identity=direct_features(pop,law,request,obs,context)
            self.assertEqual(len(z),363);self.assertEqual(identity,self.direct.feature_identity)
            self.assertAlmostEqual(z[names.index('candidate_p_S')],law.p[index])
            self.assertEqual(obs.counts.size,6*pop.endpoint_budget)
        self.assertAlmostEqual(float(law.p@molecular),float(t.mean()),places=10)
        self.assertTrue(np.isfinite(direct).all())
        self.assertNotIn('heldE',self.state.models)

    def test_census_direct_bypasses_even_deliberately_wrong_coefficients(self):
        image,context,pop,t,provider,_=fixture('heldCensus',88,census=True)
        law=optimize_joint_design(pop,{})
        bad=replace(self.direct,coefficients=np.full(363,1e9),identity='')
        request=prepare_joint_request(pop,law,image_context=context,direct_model_identity=bad.identity)
        obs=acquire_joint_endpoints(pop,law,request,provider)
        with patch.object(JointDirectModel,'predict_features',side_effect=AssertionError('Census must use observed T')):
            answer=estimate_direct_joint_query(pop,law,request,obs,context,bad)
        self.assertTrue(answer.census);self.assertEqual(answer.value,float(t.mean()))


if __name__=='__main__':unittest.main()
