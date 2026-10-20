"""Invented source/renderer/prefix obligations; ROOT alone executes this file."""
from __future__ import annotations

from copy import deepcopy
import gzip
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.native_response_optimized_v001.contracts import Limits,Ledger,file_record
from virtualst.native_response_optimized_v001.source import HCase,SourceSession,DirectoryAssay,write_assay
from virtualst.native_response_optimized_v001.adapters import hcase_her2st,ingest_her2st
from virtualst.native_response_optimized_v001.imaging import ImageEngine,render_rows
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe,make_h_only_views
from virtualst.native_query_v001.encoder import NativeImageEncoder


class TinyPatch(nn.Module):
    num_patches=196
    def __init__(self,e):super().__init__();self.proj=nn.Linear(3,e)
    def forward(self,x):
        return self.proj(F.adaptive_avg_pool2d(x,(14,14)).flatten(2).transpose(1,2))


class TinyBlock(nn.Module):
    def __init__(self,e):super().__init__();self.mix=nn.Linear(e,e)
    def forward(self,x):return x+torch.tanh(self.mix(x))+.03*x.mean(1,keepdim=True)


class TinyBackbone(nn.Module):
    constructed_fake=True
    num_prefix_tokens=1
    embed_dim=4
    def __init__(self):
        super().__init__();e=self.embed_dim
        self.patch_embed=TinyPatch(e);self.cls_token=nn.Parameter(torch.randn(1,1,e)*.1)
        self.pos_embed=nn.Parameter(torch.randn(1,197,e)*.1)
        self.patch_drop=nn.Identity();self.norm_pre=nn.LayerNorm(e)
        self.blocks=nn.ModuleList([TinyBlock(e) for _ in range(12)]);self.norm=nn.LayerNorm(e)
    def _pos_embed(self,x):return torch.cat((self.cls_token.expand(len(x),-1,-1),x),1)+self.pos_embed


def tiny_factory():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81)
        return TinyBackbone()


BASE=dict(kind='constructed_fake',name='invented_twelve_block_source_image_fixture')


class SourceImageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.limits=Limits(row_block=2,gene_block=2,
            max_array_bytes=128*1024*1024,max_view_bytes=32*1024*1024)
        self.ledger=Ledger()
    def image(self,name='a',offset=0):
        values=((np.arange(24*24*3,dtype=np.int64)+offset)%251).astype(np.uint8).reshape(24,24,3)
        path=self.root/(name+'.png');Image.fromarray(values,'RGB').save(path)
        return path,values
    def case(self,name='a',patient='P',offset=0,aliases=()):
        path,values=self.image(name,offset)
        case=HCase(name,patient,('s0','s1','s2'),
            torch.tensor([[.5,.5],[12.25,11.5],[22.,22.]],dtype=torch.float64),
            torch.tensor([0,0,1],dtype=torch.int64),path,8,source_id='invented_study',alias_ids=aliases)
        return case,values
    def assay(self,case):
        y=torch.tensor([[0.,2.,3.],[4.,float('nan'),6.],[7.,8.,9.]],dtype=torch.float64)
        return write_assay(self.root/('assay_'+case.case_id),y,~torch.isnan(y),case.support_ids,
            ('g0','g1','g2'),self.limits,self.ledger)
    def bank(self):
        case,rgb=self.case();session=SourceSession([case],{},limits=self.limits,ledger=self.ledger)
        engine=ImageEngine(tiny_factory,device='cpu',base_reference=BASE,limits=self.limits,ledger=self.ledger)
        bank=engine.prepare(session.H_only(),('a',),self.root/'bank',math.inf)
        return engine,bank,case,rgb
    def original_files(self,*,bad_count=False):
        image,_=self.image('original')
        selection=self.root/'selection.tsv'
        selection.write_text('x\ty\tpixel_x\tpixel_y\n1.0\t2.0\t4.0\t5.0\n2.0\t2.0\t12.0\t5.0\n3.0\t2.0\t20.0\t5.0\n',encoding='utf-8')
        counts=self.root/'counts.tsv.gz'
        with gzip.open(counts,'wb') as stream:
            stream.write(('\tg0\tg1\n1x2\t0\t4\n2x2\t'+('1.5' if bad_count else '2')+'\t3\n9x9\tnot_interpreted\t0\n').encode())
        return dict(case_id='original',patient_id='reportedP',image=file_record(image),
            selection=file_record(selection),counts=file_record(counts),source_id='original_study',reported_patient_id='P')
    def test_bounded_seek_preserves_zero_missing_and_requested_order(self):
        case,_=self.case();assay=self.assay(case)
        session=SourceSession([case],{'a':assay},limits=self.limits,ledger=self.ledger)
        with patch('numpy.load',side_effect=AssertionError('Whole np.load forbidden')):
            with session.lease(('a',)):
                y,m=session.assay_block('a',0,2,('g2','g0'))
                self.assertTrue(torch.equal(y,torch.tensor([[3.,0.],[6.,4.]],dtype=torch.float64)))
                self.assertTrue(bool(m.all()))
                y,m=session.assay_block('a',0,2,('g1','absent'))
                self.assertEqual(float(y[0,0]),2.);self.assertTrue(bool(m[0,0]))
                self.assertTrue(bool(torch.isnan(y[1,0])));self.assertFalse(bool(m[1,0]))
                self.assertTrue(bool(torch.isnan(y[:,1]).all()));self.assertFalse(bool(m[:,1].any()))
        self.assertGreater(self.ledger.counts['assay_physical_read_bytes'],0)
    def test_source_requires_active_assay_lease(self):
        case,_=self.case();session=SourceSession([case],{'a':self.assay(case)},limits=self.limits,ledger=self.ledger)
        with self.assertRaisesRegex(ValueError,'lease'):session.assay_block('a',0,1,('g0',))
    def test_H_only_object_graph_has_no_assay_capability(self):
        case,_=self.case();session=SourceSession([case],{'a':self.assay(case)},limits=self.limits,ledger=self.ledger)
        view=session.H_only()
        self.assertFalse(hasattr(view,'assays'));self.assertFalse(hasattr(view,'assay_block'))
        self.assertFalse(any(isinstance(v,(DirectoryAssay,SourceSession)) for v in vars(view).values()))
        with self.assertRaises(ValueError):
            with view.lease(('a',),include_assays=True):pass
    def test_original_assay_leaf_mutation_invalidates_read(self):
        case,_=self.case();assay=self.assay(case)
        path=assay.directory/'counts.npy'
        with path.open('r+b') as stream:
            stream.seek(-8,2);stream.write(np.asarray([77.],dtype='<f8').tobytes())
        with self.assertRaises(ValueError):assay.read(2,3,2,3)
    def test_late_image_mutation_invalidates_complete_source_pass(self):
        case,_=self.case();session=SourceSession([case],{},limits=self.limits,ledger=self.ledger)
        with self.assertRaises(ValueError):
            with session.lease(('a',),include_assays=False):
                case.image_path.write_bytes(case.image_path.read_bytes()+b'changed')
        with self.assertRaises(ValueError):session.case('a')
    def test_known_alias_or_image_cannot_cross_roles(self):
        a,_=self.case('a','P0',0,('shared',));b,_=self.case('b','P1',1,('shared',))
        session=SourceSession([a,b],{},limits=self.limits,ledger=self.ledger)
        with self.assertRaisesRegex(ValueError,'alias'):session.check_roles(('a',),('b',),())
        self.assertEqual(session.check_roles(('a',),(),())['C'],[])
    def test_source_geometry_accessor_is_owned_copy(self):
        case,_=self.case();expected=case.centers_xy
        borrowed=case.centers_xy;borrowed.add_(10)
        self.assertTrue(torch.equal(case.centers_xy,expected));case.validate(self.ledger)
    def test_HER2ST_H_only_never_looks_up_counts(self):
        files=self.original_files()
        class NoCounts(dict):
            def __getitem__(self,key):
                if key=='counts':raise AssertionError('Held RNA touched')
                return super().__getitem__(key)
        case=hcase_her2st(NoCounts(files),limits=self.limits,ledger=self.ledger,deadline=math.inf)
        self.assertEqual(case.support_ids,('1x2','2x2','3x2'));self.assertEqual(case.side_pixels,8)
    def test_streamed_original_conversion_retains_all_selection_rows(self):
        files=self.original_files()
        case,assay=ingest_her2st(files,self.root/'converted',limits=self.limits,ledger=self.ledger,deadline=math.inf)
        self.assertEqual(case.support_ids,assay.support_ids);self.assertEqual(assay.gene_ids,('g0','g1'))
        y,m=assay.read(0,2,0,2);self.assertEqual(float(y[0,0]),0.);self.assertTrue(bool(m[0,0]))
        y,m=assay.read(2,3,0,2);self.assertTrue(bool(torch.isnan(y).all()));self.assertFalse(bool(m.any()))
        self.assertEqual(assay.metadata['provenance']['unselected_source_rows_not_interpreted'],1)
    def test_fractional_native_original_token_rejects_without_loadable_manifest(self):
        with self.assertRaises(ValueError):
            ingest_her2st(self.original_files(bad_count=True),self.root/'bad',limits=self.limits,ledger=self.ledger,deadline=math.inf)
        self.assertFalse((self.root/'bad'/'assay.json').exists())
    def test_numeric_ROI_port_matches_independent_genuine_old_renderer(self):
        case,rgb=self.case();local,context,w,geom,rgb_mean=render_rows(rgb,case,0,2,
            limits=self.limits,ledger=self.ledger,deadline=math.inf)
        old=make_h_only_views(rgb,case_id='a',patient_id='P',support_ids=case.support_ids[:2],
            centers_xy=case.centers_xy[:2].numpy(),recipe=NativeViewRecipe(8),source_identity='invented',
            coordinate_transform_id='original_pixels',max_work_bytes=self.limits.max_view_bytes).image
        self.assertTrue(torch.equal(local,old.local_views));self.assertTrue(torch.equal(context,old.context_views))
        self.assertTrue(torch.equal(w,old.native_weights));self.assertTrue(torch.equal(geom,old.geometry))
        expected=torch.cat((local.to(torch.float64).mean((2,3)),context.to(torch.float64).mean((2,3))),1)
        self.assertTrue(torch.equal(rgb_mean,expected))
    def test_shared_prefix_tail_matches_independent_old_encoder_forward_and_gradient(self):
        engine,bank,case,rgb=self.bank();chunk=bank.rows('a',0,2);tail=engine.new_tail()
        old_views=make_h_only_views(rgb,case_id='a',patient_id='P',support_ids=case.support_ids[:2],
            centers_xy=case.centers_xy[:2].numpy(),recipe=NativeViewRecipe(8),source_identity='invented',
            coordinate_transform_id='original_pixels',max_work_bytes=self.limits.max_view_bytes).image
        independent=NativeImageEncoder(tiny_factory(),base_reference=BASE,adapt_late=True,device='cpu')
        old=independent(old_views);old_local=old.local.to(torch.float64)
        expected=torch.cat(((old_local*(old_views.native_weights/old_views.native_weights.sum(1,keepdim=True)).unsqueeze(-1)).sum(1),old.context[:,0].to(torch.float64)),1)
        actual=tail(chunk);self.assertTrue(torch.allclose(actual,expected,atol=1e-12,rtol=1e-12))
        probe=torch.arange(actual.numel(),dtype=torch.float64).reshape_as(actual)+1
        (actual*probe).sum().backward();(expected*probe).sum().backward()
        old_named=dict(independent.backbone.named_parameters())
        for name,p in tail.named_parameters():
            old_name=('blocks.11.'+name[6:]) if name.startswith('block.') else name
            self.assertIsNotNone(p.grad);self.assertTrue(torch.allclose(p.grad,old_named[old_name].grad,atol=1e-6,rtol=1e-6))
    def test_fractional_interior_valid_fraction_is_exact_without_relaxing_validator(self):
        from fractions import Fraction
        rgb=(np.arange(128*128*3).reshape(128,128,3)%251).astype(np.uint8)
        path=self.root/'fractional.png';Image.fromarray(rgb).save(path)
        center=63.9;side=32
        old_width=(center+side/2)-(center-side/2)
        self.assertGreater(old_width*old_width/(side*side),1.)
        case=HCase('fractional','P',('interior','border'),
            torch.tensor([[center,center],[.1,126.7]],dtype=torch.float64),torch.zeros(2,dtype=torch.int64),path,side)
        source=SourceSession({'fractional':case},{},limits=self.limits,ledger=self.ledger)
        engine=ImageEngine(tiny_factory,device='cpu',base_reference=BASE,limits=self.limits,ledger=self.ledger)
        bank=engine.prepare(source.H_only(),('fractional',),self.root/'fractional_bank',math.inf)
        chunk=bank.rows('fractional',0,2);chunk.validate(bank.embedding_dim)
        self.assertEqual(float(chunk.geometry[0,1]),1.)
        def overlap(c):
            c=Fraction(c);return min(Fraction(128),c+16)-max(Fraction(0),c-16)
        expected=float(overlap('0.1')*overlap('126.7')/(side*side))
        self.assertAlmostEqual(float(chunk.geometry[1,1]),expected,places=14)
        self.assertEqual(case.n_supports,2)
        torch.testing.assert_close(chunk.weights.sum(1),torch.ones(2,dtype=torch.float64),atol=1e-12,rtol=0)
        chunk.geometry[0,1]=1.01
        with self.assertRaises(ValueError):chunk.validate(bank.embedding_dim)
    def test_distinct_role_tails_and_complete_owned_bank(self):
        engine,bank,case,rgb=self.bank();a=engine.new_tail();b=engine.new_tail(trainable=False)
        self.assertEqual(set(a.state_dict()),set(engine.image_spec['tail_state_spec']))
        for x,y in zip(a.parameters(),b.parameters()):self.assertNotEqual(x.untyped_storage().data_ptr(),y.untyped_storage().data_ptr())
        original=b.state_dict();next(a.parameters()).data.add_(.1)
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in original.items()))
        self.assertEqual(bank.rows('a',1,3).local.shape,(2,197,4))
        self.assertEqual(bank.descriptor_rows('a',1,3).shape,(2,20));bank.validate()
        self.assertEqual(self.ledger.counts['image_factory_returns'],1)
        self.assertEqual(self.ledger.counts['image_foundation_releases'],1)
    def test_image_bank_mutated_member_fails_used_leaf(self):
        engine,bank,case,rgb=self.bank();path=next(bank.directory.glob('*_local.npy'))
        with path.open('r+b') as stream:stream.seek(-4,2);stream.write(np.asarray([999.],dtype='<f4').tobytes())
        with self.assertRaises(ValueError):bank.rows('a',0,1)
    def test_explicit_device_rejects_before_factory(self):
        called=[]
        with self.assertRaises(ValueError):ImageEngine(lambda:called.append(True),device='cuda',base_reference=BASE,limits=self.limits,ledger=self.ledger)
        self.assertFalse(called)
    def test_view_budget_rejects_before_numeric_render(self):
        case,rgb=self.case();limits=Limits(max_view_bytes=1)
        with patch('virtualst.native_response_optimized_v001.imaging._render',side_effect=AssertionError('Render should not start')):
            with self.assertRaisesRegex(ValueError,'LIMIT'):render_rows(rgb,case,0,1,limits=limits,ledger=self.ledger,deadline=math.inf)
    def test_duplicate_original_support_and_invalid_observed_zero_reject(self):
        path,rgb=self.image()
        with self.assertRaises(ValueError):HCase('a','P',('x','x'),torch.zeros((2,2),dtype=torch.float64),torch.zeros(2,dtype=torch.int64),path,8)
        case,_=self.case('b',offset=1)
        y=torch.zeros((3,1),dtype=torch.float64);mask=torch.zeros((3,1),dtype=torch.bool)
        with self.assertRaises(ValueError):write_assay(self.root/'bad_fixture',y,mask,case.support_ids,('g',),self.limits,self.ledger)


if __name__=='__main__':unittest.main()
