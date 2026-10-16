"""Shared producer versus per-case provenance and budget callback contracts."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from virtualst.feature_identity import bind_feature_producer, feature_identity
from virtualst.molecular_field import MolecularField,MolecularFieldOptions,_mean_offset
from virtualst.count_operator import SourceRegretCountOperator,OperatorOptions
from virtualst.observation import ImageCase,CountObservation


def pair(name,group,counts):
    h=torch.tensor([[0.,1.],[2.,3.]],dtype=torch.float64)
    image=ImageCase(name,group,(name+'a',name+'b'),h,torch.tensor([[0,1]]),
        'constructed count assay','constructed supports',json.dumps({'case_feature_pin':name}))
    observation=CountObservation(image.support_ids,('g1','g2'),torch.tensor(counts,dtype=torch.float64),
        torch.ones((2,2),dtype=torch.bool),image.assay,image.support,'constructed counts')
    return image,observation


class FeatureIdentityChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.contract={'feature_width':2,'encoder':'constructed encoder','weights':'fixed constructed identity'}

    def test_case_identity_preserved_and_producer_comparison_is_explicit(self):
        a,_=pair('A','one',[[0,1],[2,3]])
        b,_=pair('B','two',[[1,2],[3,4]])
        self.assertNotEqual(feature_identity(a),feature_identity(b))
        aa,bb=bind_feature_producer(a,self.contract),bind_feature_producer(b,self.contract)
        self.assertEqual(feature_identity(aa),feature_identity(bb))
        self.assertNotEqual(aa.feature_source,bb.feature_source)
        self.assertEqual(json.loads(aa.feature_source)['case_provenance'],a.feature_source)
        with self.assertRaises(ValueError):
            feature_identity(replace(aa,case_id='wrong'))
        with self.assertRaises(ValueError):
            bind_feature_producer(a,dict(self.contract,feature_width=3))

    def test_complete_models_accept_multiple_case_pins_and_keep_guard_and_reload(self):
        a,ya=pair('A','one',[[0,1],[2,3]])
        b,yb=pair('B','two',[[1,2],[3,4]])
        pairs=((bind_feature_producer(a,self.contract),ya),(bind_feature_producer(b,self.contract),yb))
        calls=[]
        guard=lambda:calls.append(1)
        field=MolecularField.fit(pairs,options=MolecularFieldOptions(states=2,hidden_width=3,
            fourier_width=0,teacher_steps=1,student_steps=1),teaching=True,guard=guard)
        spectral=SourceRegretCountOperator.fit(pairs,options=OperatorOptions(radius=1.,steps=1,
            temperature=.5,aggregation='mean',fourier_width=0,correction_steps=0),guard=guard)
        self.assertGreater(len(calls),6)
        c,_=pair('C','new',[[0,0],[1,1]])
        c=bind_feature_producer(c,self.contract)
        for model in (field,spectral):
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'fit.npz'
                restored=type(model).load(path,expected_sha256=model.save(path))
                torch.testing.assert_close(model.predict(c,('g2','g1')).mean,
                    restored.predict(c,('g2','g1')).mean,atol=0,rtol=0)
            with self.assertRaises(ValueError):
                model.predict(bind_feature_producer(a,dict(self.contract,encoder='different')),('g1',))
        self.assertEqual(set(field.fit_feature_sources),{'A','B'})

    def test_source_balanced_mean_uses_float64_mask_denominator(self):
        a,ya=pair('A','one',[[0,2],[4,2]])
        b,yb=pair('B','two',[[1,0],[4,4]])
        mask=yb.observed.clone(); mask[1,1]=False
        counts=yb.counts.clone(); counts[1,1]=float('nan')
        pairs=((a,ya),(b,replace(yb,observed=mask,counts=counts)))
        expected=torch.tensor([16/7,6/5],dtype=torch.float64)
        torch.testing.assert_close(_mean_offset(pairs,1e-8).exp(),expected,rtol=1e-15,atol=1e-15)
        def abort():
            raise TimeoutError('constructed boundary')
        with self.assertRaises(TimeoutError):
            MolecularField.fit(tuple((bind_feature_producer(image,self.contract),obs) for image,obs in pairs),
                               options=MolecularFieldOptions(teacher_steps=1,student_steps=1),
                               teaching=True,guard=abort)


if __name__=='__main__':
    unittest.main()
