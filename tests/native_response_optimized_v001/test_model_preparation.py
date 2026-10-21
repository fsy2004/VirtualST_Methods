"""Constructed source/model contracts; authored here, executed only by ROOT.

The tiny honest twelve-block backbone is invented and is never a substitute for
real pretrained encoder, assay or scientific validation.
"""
from dataclasses import replace
from pathlib import Path
import math
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, IncompleteFit, stable_id, tensor_record)
from virtualst.native_response_optimized_v001.source import HCase, SourceSession, write_assay
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import (
    prepare_native, prepare_H, residual_coordinates,scaled_observed_column_sum)
from virtualst.native_response_optimized_v001.model import (
    DirectPredictor, ResidualPredictor, Predictor, state_bundle, restore_bundle,
    validate_bundle, bundle_state_spec)


BASE={'kind':'constructed_fake','name':'optimized_model_preparation_tiny12','seed':707}


class PatchEmbed(nn.Module):
    num_patches=196
    def __init__(self):super().__init__();self.projection=nn.Linear(3,4)
    def forward(self,x):
        return self.projection(F.avg_pool2d(x,16,16).flatten(2).transpose(1,2))


class Block(nn.Module):
    def __init__(self):super().__init__();self.projection=nn.Linear(4,4)
    def forward(self,x):return x+.05*torch.tanh(self.projection(x))


class Backbone(nn.Module):
    constructed_fake=True
    embed_dim=4
    num_prefix_tokens=1
    def __init__(self):
        super().__init__();self.patch_embed=PatchEmbed();self.blocks=nn.ModuleList([Block() for _ in range(12)])
        self.norm=nn.LayerNorm(4);self.patch_drop=nn.Identity();self.norm_pre=nn.Identity()
        self.cls_token=nn.Parameter(torch.zeros(1,1,4));self._token_base_reference=dict(BASE)
    def _pos_embed(self,x):return torch.cat((self.cls_token.expand(len(x),-1,-1)+x.mean(1,keepdim=True),x),dim=1)


def factory():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(707);return Backbone()


def setup_at(directory,*,ones=False):
    limits=Limits(row_block=2,gene_block=2,max_supports=64,max_genes=64)
    ledger=Ledger();cfg=FitConfig(panel_size=3,rank=2,morphotypes=2,fixed_channels=2,
        learned_channels=2,width=4,axis_steps=2,inventory_steps=1,pcg_iterations=100)
    cases=[];assays={};truth={};genes=('g0','g1','g2','g3')
    for j,(cid,p,n) in enumerate((('a','p1',2),('b','p1',3),('c','p2',2))):
        yy,xx=np.indices((64,96))
        rgb=np.stack(((xx*3+yy+j*13)%256,(xx+yy*4+j*19)%256,(xx*2+yy*2+j*23)%256),axis=-1).astype(np.uint8)
        image=Path(directory)/(cid+'.png');Image.fromarray(rgb).save(image)
        centers=torch.tensor([[16+20*i,20+6*i] for i in range(n)],dtype=torch.float64)
        case=HCase(cid,p,tuple('s'+str(i) for i in range(n)),centers,torch.zeros(n,dtype=torch.int64),image,24,
                   source_id='source_'+p)
        y=torch.ones((n,4),dtype=torch.float64) if ones else (torch.arange(n*4,dtype=torch.float64).reshape(n,4)+j).remainder(7)
        if not ones and cid=='a':y[0,2]=float('nan')
        mask=~torch.isnan(y);truth[cid]=(y.clone(),mask.clone())
        assays[cid]=write_assay(Path(directory)/('assay_'+cid),y,mask,case.support_ids,genes,limits,ledger)
        cases.append(case)
    session=SourceSession(cases,assays,limits=limits,ledger=ledger)
    engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
    deadline=time.monotonic()+600
    bank=engine.prepare(session.H_only(),tuple(x.case_id for x in cases),Path(directory)/'bank',deadline)
    prep=prepare_native(session,bank,('a','b','c'),config=cfg,limits=limits,ledger=ledger,deadline=deadline)
    prepared={cid:prepare_H(session.case(cid),bank,prep,config=cfg,limits=limits,ledger=ledger,deadline=deadline) for cid in prep.B_case_ids}
    return session,engine,bank,prep,prepared,cfg,limits,ledger,deadline,truth


def native_columns_fixture(directory):
    """Independent shuffled assay axes, missing columns and a two-case patient."""
    root=Path(directory);limits=Limits(row_block=2,gene_block=2,max_supports=64,max_genes=64)
    ledger=Ledger();config=FitConfig(panel_size=3,rank=2,morphotypes=2,fixed_channels=2,
        learned_channels=2,width=4,axis_steps=2,inventory_steps=1,pcg_iterations=100)
    data={
        'a':('p1',('tie_b','g2','g0','only_p1','tie_a','g1'),
             {'tie_a':[5.,float('nan')],'tie_b':[5.,5.],'g0':[10.,10.],
              'g1':[0.,float('nan')],'g2':[float('nan'),1.],'only_p1':[100.,100.]}),
        'b':('p1',('g1','g0','tie_a','tie_b','g2'),
             {'tie_a':[5.,5.,5.],'tie_b':[5.,5.,5.],'g0':[10.,10.,10.],
              'g1':[1.,2.,0.],'g2':[1.,0.,float('nan')]}),
        'c':('p2',('tie_b','tie_a','g1','g0'),
             {'tie_a':[5.,5.],'tie_b':[5.,5.],'g0':[10.,10.],'g1':[2.,0.]}),
        'd':('p3',('tie_b','g0','g1','tie_a','g2'),
             {'tie_a':[1.,1.],'tie_b':[30.,30.],'g0':[0.,0.],'g1':[0.,0.],'g2':[0.,0.]})}
    cases=[];assays={};truth={}
    for j,(cid,(patient,genes,columns)) in enumerate(data.items()):
        n=len(columns[genes[0]]);y=torch.tensor([[columns[g][i] for g in genes] for i in range(n)],dtype=torch.float64)
        mask=~torch.isnan(y);path=root/(cid+'.png')
        rgb=np.full((64,96,3),80+20*j,dtype=np.uint8);Image.fromarray(rgb).save(path)
        case=HCase(cid,patient,tuple('s'+str(i) for i in range(n)),
            torch.tensor([[16.+20*i,24.+3*i] for i in range(n)],dtype=torch.float64),
            torch.zeros(n,dtype=torch.int64),path,24,source_id='source_'+patient)
        assays[cid]=write_assay(root/('assay_'+cid),y,mask,case.support_ids,genes,limits,ledger)
        cases.append(case);truth[cid]=(patient,genes,y.clone(),mask.clone())
    session=SourceSession(cases,assays,limits=limits,ledger=ledger)
    engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
    deadline=time.monotonic()+600
    bank=engine.prepare(session.H_only(),tuple(data),root/'bank',deadline)
    return session,bank,config,limits,ledger,deadline,truth


def dense_reference_native_statistics(truth,case_ids,config,limits,panel_set=None):
    """Independent tiny aligned reference retaining the pre-repair reductions.

    Dense matrices exist ONLY for the explicitly invented few-row test fixture.
    Neither new original_blocks nor panel caches enter this reference.
    """
    ids=tuple(sorted(case_ids));union=tuple(sorted({g for cid in ids for g in truth[cid][1]}))
    patients=tuple(sorted({truth[cid][0] for cid in ids}));P=len(patients)
    aligned={};N={p:0 for p in patients};number={p:torch.zeros(len(union),dtype=torch.int64) for p in patients}
    for cid in ids:
        patient,genes,y,mask=truth[cid];lookup={g:i for i,g in enumerate(genes)}
        a=torch.full((len(y),len(union)),float('nan'),dtype=torch.float64);m=torch.zeros_like(a,dtype=torch.bool)
        for j,g in enumerate(union):
            if g in lookup:a[:,j]=y[:,lookup[g]];m[:,j]=mask[:,lookup[g]]
        aligned[cid]=(a,m);N[patient]+=len(y)
        for r0 in range(0,len(y),limits.row_block):
            r1=min(len(y),r0+limits.row_block)
            for g0 in range(0,len(union),limits.gene_block):
                g1=min(len(union),g0+limits.gene_block)
                number[patient][g0:g1]+=m[r0:r1,g0:g1].contiguous().sum(0)
    means={p:torch.zeros(len(union),dtype=torch.float64) for p in patients}
    for cid in ids:
        patient=truth[cid][0];y,m=aligned[cid]
        for r0 in range(0,len(y),limits.row_block):
            r1=min(len(y),r0+limits.row_block)
            for g0 in range(0,len(union),limits.gene_block):
                g1=min(len(union),g0+limits.gene_block);v=y[r0:r1,g0:g1].contiguous();mask=m[r0:r1,g0:g1].contiguous()
                denominator=number[patient][g0:g1].clamp_min(1).to(torch.float64)
                means[patient][g0:g1]+=(torch.where(mask,v,torch.zeros_like(v))/denominator[None]).sum(0)
    eligible=torch.stack([number[p]>0 for p in patients]).all(0)
    rank_mean=torch.stack([means[p]/P for p in patients]).sum(0)
    rank=sorted((j for j,g in enumerate(union) if eligible[j] and (panel_set is None or g in panel_set)),
                key=lambda j:(-float(rank_mean[j]),union[j]))[:config.panel_size]
    genes=tuple(union[j] for j in rank);D={p:int(number[p][rank].sum()) for p in patients}
    weight=torch.zeros(len(rank),dtype=torch.float64);total=torch.zeros_like(weight);second=0.
    for p in patients:weight+=number[p][rank].to(torch.float64)/D[p]/P
    for cid in ids:
        patient=truth[cid][0];a,m=aligned[cid];y=a[:,rank].contiguous();mask=m[:,rank].contiguous()
        for r0 in range(0,len(y),limits.row_block):
            r1=min(len(y),r0+limits.row_block)
            for g0 in range(0,len(rank),limits.gene_block):
                g1=min(len(rank),g0+limits.gene_block);v=y[r0:r1,g0:g1].contiguous();obs=mask[r0:r1,g0:g1].contiguous()
                safe=torch.where(obs,v,torch.zeros_like(v))
                denominator=torch.full((g1-g0,),float(D[patient])*P,dtype=torch.float64)
                total[g0:g1]+=(safe/denominator[None]).sum(0)
                scaled=safe/math.sqrt(D[patient])/math.sqrt(P);second+=float(scaled.square().sum())
    return dict(genes=genes,D=D,N=N,initial_means=total/weight,second_moment=second,
                c_B=torch.tensor(math.sqrt(max(1.,second)),dtype=torch.float64),union=union)


class ModelPreparationContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        (self.session,self.engine,self.bank,self.prep,self.prepared,self.cfg,self.limits,
         self.ledger,self.deadline,self.truth)=setup_at(self.temp.name)
    def baseline(self):
        return DirectPredictor(self.prep,self.cfg,self.engine).freeze()
    def residual(self,mode='inverse'):
        baseline=self.baseline()
        V,teachers,sz,receipt=residual_coordinates(self.session,self.prep.B_case_ids,self.prepared,
            self.bank,baseline,config=self.cfg,limits=self.limits,ledger=self.ledger,deadline=self.deadline)
        return ResidualPredictor(self.prep,self.cfg,self.engine,baseline,V,sz,mode=mode),teachers,receipt
    def adaptive(self,model,pc):
        return torch.cat([model.adaptive_rows(pc,self.bank,r0,min(pc.n_supports,r0+self.limits.row_block))
                          for r0 in range(0,pc.n_supports,self.limits.row_block)])

    def test_patient_moments_preserve_zeros_missing_and_complete_denominators(self):
        lookup={g:i for i,g in enumerate(('g0','g1','g2','g3'))}
        selected=[lookup[g] for g in self.prep.gene_ids];sums=torch.zeros(3,dtype=torch.float64)
        weights=torch.zeros_like(sums);second=0.
        for patient in self.prep.B_patient_ids:
            ids=[cid for cid in self.prep.B_case_ids if self.session.case(cid).patient_id==patient]
            y=torch.cat([self.truth[cid][0][:,selected] for cid in ids]);mask=torch.isfinite(y)
            safe=torch.where(mask,y,torch.zeros_like(y));D=int(mask.sum())
            self.assertEqual(D,self.prep.patient_D[patient])
            self.assertEqual(len(y),self.prep.patient_N[patient])
            sums+=safe.sum(0)/D;weights+=mask.sum(0).to(torch.float64)/D
            second+=float(safe.square().sum())/(len(self.prep.B_patient_ids)*D)
        torch.testing.assert_close(self.prep.initial_means,sums/weights,atol=1e-12,rtol=1e-12)
        self.assertAlmostEqual(float(self.prep.c_B),max(1.,second)**.5,places=12)
        self.assertFalse(hasattr(self.prep,'teachers'));self.assertNotIn('V',self.prep.state_dict())

    def test_full_case_nuisance_and_graph_identity_reject_mutation(self):
        pc=self.prepared['b'];norm2=pc.nuisance.square().sum((0,1))
        self.assertTrue(torch.all(((norm2-1).abs()<1e-10)|(norm2==0)))
        pairs=list(zip(pc.graph['receiver'].tolist(),pc.graph['sender'].tolist()))
        self.assertEqual(len(pairs),len(set(pairs)));self.assertTrue(all(i!=j for i,j in pairs))
        before=pc.identity;_ = self.bank.rows('b',0,1);self.assertEqual(pc.identity,before)
        pc.fixed[0,0]+=1
        with self.assertRaisesRegex(ValueError,'Prepared full-case'):pc.validate()

    def test_private_baseline_has_distinct_storage_and_all_flags_frozen(self):
        baseline=self.baseline();model,_,_=self.residual()
        external={n:p for n,p in baseline.named_parameters()}
        for name,p in model.baseline.named_parameters():
            self.assertFalse(p.requires_grad);self.assertNotEqual(p.untyped_storage().data_ptr(),external[name].untyped_storage().data_ptr())
        model.train(True);model.baseline.validate_frozen()
        self.assertFalse(any(m.training for m in model.baseline.modules()))
        first=next(model.baseline.parameters());first.requires_grad_(True)
        with self.assertRaisesRegex(ValueError,'baseline'):model.baseline.validate_frozen()

    def test_final_frame_teachers_match_independent_masked_row_ridge(self):
        baseline=self.baseline();V,T,sz,receipt=residual_coordinates(self.session,self.prep.B_case_ids,
            self.prepared,self.bank,baseline,config=self.cfg,limits=self.limits,ledger=self.ledger,deadline=self.deadline)
        self.assertTrue(receipt['teacher_refreshed_after_final_frame']);self.assertEqual(receipt['centering'],'NONE')
        with self.session.lease(self.prep.B_case_ids):
            total=0.
            for cid,pc in self.prepared.items():
                hidden=baseline.baseline_hidden(pc,self.bank,self.limits,self.deadline)
                for i in range(pc.n_supports):
                    # Obtain every gene under the actual bounded source API.
                    ys=[];ms=[];ds=[]
                    for g0 in range(0,len(self.prep.gene_ids),self.limits.gene_block):
                        g1=min(len(self.prep.gene_ids),g0+self.limits.gene_block)
                        y,M=self.session.assay_block(cid,i,i+1,self.prep.gene_ids[g0:g1]);ys.append(y);ms.append(M)
                        ds.append(baseline.readout(hidden[i:i+1],g0,g1))
                    y=torch.cat(ys,1)[0];M=torch.cat(ms,1)[0];d0=torch.cat(ds,1)[0]
                    E=(y[M]-d0[M])/self.prep.c_B;v=V[M]
                    ridge=self.cfg.axis_ridge*self.prep.patient_D[pc.patient_id]/self.prep.patient_N[pc.patient_id]
                    z=torch.linalg.solve(v.T@v+ridge*torch.eye(self.cfg.rank,dtype=torch.float64),v.T@E)
                    torch.testing.assert_close(T[cid][i]*sz,z,atol=1e-10,rtol=1e-10)
                    total+=float(z.square().sum())/(len(self.prep.B_patient_ids)*self.prep.patient_N[pc.patient_id]*self.cfg.rank)
        self.assertAlmostEqual(sz,total**.5,places=11)

    def test_initializer_membership_only_U_and_global_scale_remain_differentiable(self):
        model,teachers,_=self.residual();nu=model.initializer_scale(self.prepared)
        loss=sum(model.initializer_loss(pc,self.adaptive(model,pc),teachers[cid],nu) for cid,pc in self.prepared.items())
        loss.backward()
        self.assertIsNotNone(model.U.grad);self.assertTrue(torch.isfinite(model.U.grad).all())
        for name,p in model.named_parameters():
            if name!='U':self.assertIsNone(p.grad,name)
        self.assertEqual(model.initializer_parameters(),(model.U,))

    def test_ECO_is_a_trainable_independent_graph_without_any_solver(self):
        model,teachers,_=self.residual('residual_eco');pc=self.prepared['b']
        with patch('virtualst.native_response_optimized_v001.model.solve_response',side_effect=AssertionError('ECO called solver')):
            z,report=model.coordinates(self.adaptive(model,pc),pc,None,deadline=self.deadline)
            (z-teachers['b']).square().sum().backward()
        self.assertEqual(report['solver_calls'],0);self.assertIsNotNone(model.eco_message_output.weight.grad)
        self.assertIsNotNone(model.eco_observation.weight.grad);self.assertIsNone(model.U.grad)
        self.assertTrue(all(p.requires_grad for p in model.initializer_parameters()))

    def test_pure_capsule_and_restore_preserve_predictions_and_exclude_training_payloads(self):
        model,_,_=self.residual();nu=float(model.scale(self.prepared).detach())
        receipt=dict(complete=True,energy=dict(complete=True,B_case_ids=list(self.prep.B_case_ids),value=nu))
        predictor=Predictor(model,self.prep,.6,nu,receipt);meta,state=state_bundle(predictor)
        self.assertEqual(set(state),set(bundle_state_spec(meta)));validate_bundle(meta,state)
        self.assertEqual(set(meta['receipt']),{'schema','energy','fit','calibration'})
        restored=restore_bundle(meta,state,self.engine);pc=self.prepared['a']
        left=list(predictor.iter_predictions(pc,self.bank,limits=self.limits,deadline=self.deadline))
        right=list(restored.iter_predictions(pc,self.bank,limits=self.limits,deadline=self.deadline))
        self.assertEqual([x[:4] for x in left],[x[:4] for x in right])
        for a,b in zip(left,right):torch.testing.assert_close(a[4],b[4],atol=0,rtol=0)
        altered={k:v.clone() for k,v in state.items()};altered['model.c_R']*=2
        forged=dict(meta,state_specs={k:tensor_record(v) for k,v in altered.items()})
        forged['identity']=stable_id({k:v for k,v in forged.items() if k!='identity'})
        with self.assertRaisesRegex(ValueError,'coordinate units'):validate_bundle(forged,altered)

    def test_direct_capsule_is_an_explicit_no_response_leaf(self):
        predictor=Predictor(self.baseline(),self.prep,0.,None,dict(complete=True))
        meta,state=state_bundle(predictor);self.assertEqual(meta['kind'],'direct')
        self.assertIsNone(meta['nu']);self.assertFalse(any(k in state for k in ('model.V','model.U')))
        validate_bundle(meta,state)
        with self.assertRaisesRegex(ValueError,'Direct leaf'):
            Predictor(self.baseline(),self.prep,.1,None,dict(complete=True))

    def test_near_zero_residual_scale_is_incomplete_without_a_replacement_fit(self):
        baseline=self.baseline();V=torch.eye(len(self.prep.gene_ids),dtype=torch.float64)[:,:self.cfg.rank]
        before=dict(self.ledger.counts)
        with self.assertRaisesRegex(IncompleteFit,'INCOMPLETE_RESIDUAL_SCALE'):
            ResidualPredictor(self.prep,self.cfg,self.engine,baseline,V,0.)
        for key in ('image_factory_requests','source_write_attempts','fit_entries'):
            self.assertEqual(before.get(key,0),self.ledger.counts.get(key,0))
        baseline.validate_frozen()

    def test_source_prescaling_precedes_reduction_in_expanded_numeric_domain(self):
        # Deliberately outside DirectoryAssay's <=2**53 native-count domain:
        # this isolates float64 arithmetic, not a lawful assay or science fit.
        values=torch.tensor([[1.2e308],[1.2e308]],dtype=torch.float64)
        mask=torch.ones_like(values,dtype=torch.bool)
        self.assertTrue(torch.isinf(values.sum(0)).all())
        actual=scaled_observed_column_sum(values,mask,torch.tensor([2.],dtype=torch.float64))
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual,torch.tensor([1.2e308],dtype=torch.float64),rtol=1e-15,atol=0)
        # The selected-panel second moment has the same order obligation.
        y=torch.tensor([1.e154,1.e154],dtype=torch.float64)
        self.assertTrue(torch.isinf(y.square().sum()))
        scaled=y/(2.**.5)
        self.assertTrue(torch.isfinite(scaled.square().sum()))


class NativeColumnPreparationContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        (self.session,self.bank,self.config,self.limits,self.ledger,
         self.deadline,self.truth)=native_columns_fixture(self.temp.name)

    def assert_statistics_exact(self,prep,reference):
        self.assertEqual(prep.gene_ids,reference['genes']);self.assertEqual(prep.patient_D,reference['D'])
        self.assertEqual(prep.patient_N,reference['N'])
        self.assertTrue(torch.equal(prep.initial_means,reference['initial_means']))
        self.assertTrue(torch.equal(prep.c_B,reference['c_B']))
        self.assertEqual(prep.metadata()['fit']['second_moment'],reference['second_moment'])
        self.assertEqual(prep.metadata()['fit']['original_union_gene_ids'],list(reference['union']))

    def test_shuffled_original_columns_exact_multicase_reference_and_B_cache_barrier(self):
        B=('a','b','c');expected=dense_reference_native_statistics(self.truth,B,self.config,self.limits)
        self.assertEqual(expected['genes'],('g0','tie_a','tie_b'))
        installs=[];installed=False;original_install=self.session.install_panel_cache;original_read=self.session.assay_block
        def install(ids,genes,directory,*,deadline):
            nonlocal installed
            self.assertEqual(tuple(ids),B);self.assertEqual(tuple(genes),expected['genes'])
            self.assertEqual(Path(directory),self.bank.directory.parent/'assay_panel_caches')
            result=original_install(ids,genes,directory,deadline=deadline)
            installed=True;installs.append(result);return result
        def panel_read(cid,r0,r1,genes):
            self.assertTrue(installed,'Aligned reads occurred before native statistics selected/installed B panel')
            self.assertIn(cid,B);self.assertTrue(set(genes)<=set(expected['genes']))
            return original_read(cid,r0,r1,genes)
        with patch.object(self.session,'install_panel_cache',side_effect=install),patch.object(self.session,'assay_block',side_effect=panel_read),patch.object(self.session,'original_blocks',wraps=self.session.original_blocks) as scans:
            prep=prepare_native(self.session,self.bank,tuple(reversed(B)),config=self.config,limits=self.limits,
                ledger=self.ledger,deadline=self.deadline)
        self.assert_statistics_exact(prep,expected);self.assertEqual(len(installs),1)
        statistic_scans=scans.call_args_list[:2*len(B)]
        self.assertEqual([call.args[0] for call in statistic_scans],list(B)+list(B))
        self.assertTrue(all(call.kwargs['gene_ids'] is None for call in statistic_scans))
        self.assertTrue(all(call.args[0] in B for call in scans.call_args_list))
        for ancestor in prep.ancestry:self.assertEqual(ancestor['assay_identity'],self.session.assays[ancestor['case_id']].identity)
        self.assertFalse(any('cache' in key.lower() for key in prep.state_dict()))
        self.assertNotIn('cache',str(prep.metadata()).lower())

    def test_common_panel_full_F_has_own_native_ranking_scale_and_original_ancestry(self):
        B=('a','b','c');F_ids=('a','b','c','d')
        initial=prepare_native(self.session,self.bank,B,config=self.config,limits=self.limits,ledger=self.ledger,deadline=self.deadline)
        common=tuple(reversed(initial.gene_ids));expected=dense_reference_native_statistics(self.truth,F_ids,self.config,self.limits,set(common))
        self.assertEqual(expected['genes'],('tie_b','g0','tie_a'))
        with patch.object(self.session,'original_blocks',wraps=self.session.original_blocks) as scans:
            full=prepare_native(self.session,self.bank,F_ids,config=self.config,limits=self.limits,
                ledger=self.ledger,deadline=self.deadline,panel_set=common)
        self.assert_statistics_exact(full,expected)
        self.assertEqual(set(full.gene_ids),set(initial.gene_ids));self.assertNotEqual(full.gene_ids,initial.gene_ids)
        self.assertFalse(torch.equal(full.c_B,initial.c_B));self.assertEqual(full.B_case_ids,F_ids)
        statistic_scans=scans.call_args_list[:2*len(F_ids)]
        self.assertEqual([call.args[0] for call in statistic_scans],list(F_ids)+list(F_ids))
        self.assertTrue(all(set(call.kwargs['gene_ids'])==set(common) for call in statistic_scans))
        self.assertEqual({x['case_id'] for x in full.ancestry},set(F_ids))


if __name__=='__main__':unittest.main()
