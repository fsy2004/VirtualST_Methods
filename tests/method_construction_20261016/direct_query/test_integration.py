"""Common-base law/query/identity integration with tiny hand-specified arrays."""
import unittest

import numpy as np

from virtualst.method_construction_20261016.direct_query.query import (
    BaseCoefficient, SparseLinearForm, DirectedKernelTerm, FixedQuery, NativeField,
    corrected_count_query, mean_product_query, second_moment_query, finite_law_query,
)
from virtualst.method_construction_20261016.direct_query.readouts import FiniteAtomReadout
from virtualst.method_construction_20261016.direct_query.ridge import (
    oriented_query_features, fit_residual_ridge, mean_product_prediction, query_squared_risk,
)


def definition(name):
    return FixedQuery(name,
        (SparseLinearForm('left',(BaseCoefficient('s1','a',1.),)),
         SparseLinearForm('right',(BaseCoefficient('s2','b',1.),))),
        (DirectedKernelTerm('left','right',1.),),'native-directed-edge','fixed-constructed-rule')


def native(values,identity,mask=None):
    return NativeField(values,np.ones((2,2),bool) if mask is None else mask,
                       ('s1','s2'),('a','b'),identity)


class DirectQueryIntegration(unittest.TestCase):
    def test_finite_atom_callback_and_enumeration_match_the_same_query_not_mean_product(self):
        q=definition('case-law')
        ids=(('s1','a'),('s2','b'))
        law=FiniteAtomReadout([.5,.5],[.5,.5],[[2.,0.],[0.,2.]],
            input_ancestry={'means':'H-only-constructed'},query_ancestry={'rule':q.query_contract_id},base_ids=ids)
        metadata=native([[.5,np.nan],[np.nan,.5]],'H-only-means',np.array([[True,False],[False,True]]))
        index={key:i for i,key in enumerate(ids)}
        def moment(a,b):
            return float(law.pair_second_moments([index[a]],[index[b]])[0])
        full=second_moment_query(q,metadata,moment,'same-fixed-mean')
        atoms=np.full((2,2,2),np.nan)
        atoms[:,0,0]=law.atom_values[0]
        atoms[:,1,1]=law.atom_values[1]
        enumerated=finite_law_query(q,law.gate_probabilities,atoms,metadata,'same-fixed-mean')
        plugin=mean_product_query(q,metadata,'same-fixed-mean')
        self.assertEqual(full.value,0.)
        self.assertEqual(enumerated.value,full.value)
        self.assertEqual(plugin.value,.25)
        self.assertEqual(full.query_fingerprint,plugin.query_fingerprint)
        self.assertEqual(full.mean_checkpoint_identity,plugin.mean_checkpoint_identity)
        self.assertNotEqual(full.contraction_kind,plugin.contraction_kind)

    def test_count_query_to_exact_identity_residual_fit_and_unavailable_risk(self):
        qs=[definition(f'case{i}') for i in range(3)]
        labels=[];means=[]
        for i,(a,b) in enumerate(((1,2),(2,3),(3,4))):
            labels.append(corrected_count_query(qs[i],native([[a,0.],[0.,b]],f'count-input{i}')))
            means.append(mean_product_query(qs[i],native(np.ones((2,2)),f'mean-input{i}'),'fixed-mean'))
        sample_ids=tuple(f'case{i}' for i in range(3))
        fingerprints=tuple(q.query_fingerprint for q in labels)
        features=oriented_query_features([q.value for q in means],[[-1.],[0.],[1.]],[[1.],[1.],[1.]],
            available=np.array([q.available for q in means]),sample_ids=sample_ids,
            instance_query_fingerprints=fingerprints,input_ancestry=('H0','H1','H2'),
            query_contract_id=qs[0].query_contract_id,mean_checkpoint_id='fixed-mean',image_feature_id='same-H-producer')
        target=np.array([q.value for q in labels]);weights=np.full(3,1/3)
        result=fit_residual_ridge(features,target,weights,ridge_lambda=.1,fitting_boundary='constructed fit only',
            target_available=np.array([q.available for q in labels]),target_sample_ids=sample_ids,
            target_query_fingerprints=fingerprints,target_query_contract_id=qs[0].query_contract_id,
            target_input_ancestry=tuple(q.input_identity for q in labels))
        prediction=result.model.predict(features)
        args=dict(target_sample_ids=sample_ids,target_query_fingerprints=fingerprints,
                  target_query_contract_id=qs[0].query_contract_id)
        direct=query_squared_risk(prediction,target,np.ones(3,bool),weights,**args)
        baseline=query_squared_risk(mean_product_prediction(features),target,np.ones(3,bool),weights,**args)
        self.assertTrue(direct.available)
        self.assertLess(direct.value,baseline.value)  # Constructed regression behavior only.
        self.assertEqual(result.model.training_target_ancestry,('count-input0','count-input1','count-input2'))
        missing=corrected_count_query(qs[1],native([[2,0.],[0.,np.nan]],'missing-count',
            np.array([[True,True],[True,False]])))
        self.assertFalse(missing.available)
        self.assertIsNone(missing.value)
        metric=query_squared_risk(prediction,[2.,np.nan,12.],np.array([True,False,True]),weights,**args)
        self.assertFalse(metric.available)
        self.assertIsNone(metric.value)


if __name__=='__main__':
    unittest.main()
