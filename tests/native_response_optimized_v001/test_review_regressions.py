"""Concrete independent-review regressions at source/resource/report seams."""
from dataclasses import replace
import json
from pathlib import Path
import time
import unittest
from unittest import mock

import torch

from _fixtures import factory,BASE,OUT,make_session
from virtualst.native_response_optimized_v001.contracts import stable_id,IncompleteFit
from virtualst.native_response_optimized_v001.source import HCase
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import prepare_native,prepare_H,PreparedCase
from virtualst.native_response_optimized_v001.model import DirectPredictor,ResidualPredictor
from virtualst.native_response_optimized_v001.operator import normalize_nuisance,build_graph
from virtualst.native_response_optimized_v001 import learning,study


class ReviewRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory,cls.session,cls.stores,cls.config,cls.limits,cls.ledger=make_session('review_regressions')
        cls.deadline=time.monotonic()+120
        cls.engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=cls.limits,ledger=cls.ledger)
        cls.bank=cls.engine.prepare(cls.session.H_only(),('b0','b1','b2','c0'),cls.directory/'bank',cls.deadline)
        cls.prep=prepare_native(cls.session,cls.bank,('b0','b1','b2'),config=cls.config,limits=cls.limits,ledger=cls.ledger,deadline=cls.deadline)

    def test_changed_H_identity_rejected_before_descriptor_or_graph_read(self):
        original=self.session.case('b0')
        changed=HCase(original.case_id,original.patient_id,tuple(reversed(original.support_ids)),original.centers_xy.flip(0),original.component_ids,
            original.image_path,original.side_pixels,source_id=original.source_id)
        with mock.patch.object(self.bank,'descriptor_rows',side_effect=AssertionError('wrong-source descriptors were accessed')):
            with self.assertRaisesRegex(ValueError,'identity binding'):
                prepare_H(changed,self.bank,self.prep,config=self.config,limits=self.limits,ledger=self.ledger,deadline=self.deadline)
        self.assertEqual(self.bank.case_identity('b0'),original.identity)

    def test_ECO_complete_edge_feature_is_rejected_before_materialization(self):
        # Independent valid full-roster constructed tables isolate admission;
        # they are not asserted to be empirical morphology observations.
        base=self.session.case('b0');n=10
        case=HCase('dense_newH','new_patient',tuple('dense_'+str(i) for i in range(n)),
            torch.tensor([[8.+i*.01,8.+i*.01] for i in range(n)],dtype=torch.float64),torch.zeros(n,dtype=torch.int64),base.image_path,8)
        inventory=torch.full((n,self.config.morphotypes),1./self.config.morphotypes,dtype=torch.float64)
        stain=torch.zeros(n,3,dtype=torch.float64)
        graph=build_graph(case.centers_xy/8,case.component_ids,radius=self.config.radius,max_edges=self.limits.max_edges,max_candidates=self.limits.max_candidates)
        pc=PreparedCase(case,torch.zeros(n,self.config.fixed_channels,dtype=torch.float64),inventory,stain,inventory.mean(0),normalize_nuisance(stain,self.config.m),graph,self.prep.identity,'')
        pc._identity=stable_id(pc._record());pc.validate()
        baseline=DirectPredictor(self.prep,self.config,self.engine).freeze()
        V=torch.eye(len(self.prep.gene_ids),dtype=torch.float64)[:,:self.config.rank]
        model=ResidualPredictor(self.prep,self.config,self.engine,baseline,V,.5,mode='residual_eco')
        previous=self.engine.limits;self.engine.limits=replace(previous,max_array_bytes=16384)
        try:
            with mock.patch('virtualst.native_response_optimized_v001.model._features',side_effect=AssertionError('feature allocation happened')):
                with self.assertRaisesRegex(IncompleteFit,'ECO_EDGE_LIMIT'):
                    model.coordinates(torch.zeros(n,16,dtype=torch.float64),pc,None,deadline=self.deadline)
        finally:self.engine.limits=previous

    def test_fit_report_failure_or_post_write_deadline_cannot_count_returned_predictor(self):
        cfg=replace(self.config,warm_steps=0,initializer_steps=0,joint_steps=0)
        original=learning._write_fit_report;real_check=learning.check_deadline
        for kind in ('io','post_write_deadline'):
            with self.subTest(kind=kind):
                before=self.ledger.counts.get('fit_predictors_returned',0);written=[False]
                def writer(directory,receipt):
                    if kind=='io':raise OSError('deliberate fit report failure')
                    original(directory,receipt);written[0]=True
                def deadline(value):
                    if written[0]:raise TimeoutError('deliberate post-write deadline')
                    real_check(value)
                destination=self.directory/('fit_report_'+kind)
                with mock.patch.object(learning,'_write_fit_report',side_effect=writer),mock.patch.object(learning,'check_deadline',side_effect=deadline):
                    with self.assertRaises(IncompleteFit):
                        learning.fit_native(self.session,self.bank,('b0','b1','b2'),(),engine=self.engine,config=cfg,limits=self.limits,ledger=self.ledger,deadline=self.deadline,directory=destination,mode='direct')
                self.assertEqual(self.ledger.counts.get('fit_predictors_returned',0),before)
                self.assertTrue((destination/'FAILED.json').exists())
                self.assertFalse((destination/'fit_report.json').exists())

    def test_locked_success_report_does_not_suppress_FAILED_marker(self):
        root=self.directory/'locked_report';root.mkdir()
        (root/'study_report.json').write_text('{"complete":true}',encoding='utf-8')
        error=TimeoutError('deliberate final deadline')
        with mock.patch.object(Path,'rename',side_effect=PermissionError('deliberate Windows lock')):
            study._record_study_failure(root,dict(complete=False,status='INCOMPLETE'),error)
        self.assertFalse(json.loads((root/'FAILED.json').read_text(encoding='utf-8'))['complete'])
        self.assertTrue((root/'study_report.json').exists())
        self.assertTrue(any('rename' in note for note in error.__notes__))

if __name__=='__main__':unittest.main()
