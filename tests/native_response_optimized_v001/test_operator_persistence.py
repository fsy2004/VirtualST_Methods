"""Independent small dense arithmetic and genuine owned-capsule contracts.

Authored without execution by the numeric-state implementer. Tiny backbones and
invented metadata are explicit constructed fixtures, not scientific fit evidence.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, canonical, stable_id, tensor_record)
from virtualst.native_response_optimized_v001 import operator as op
from virtualst.native_response_optimized_v001 import persistence as disk
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.preparation import Preparation
from virtualst.native_response_optimized_v001.model import (
    DirectPredictor, ResidualPredictor, Predictor, state_bundle, validate_bundle)


def _graph(n, edges=()):
    return dict(n_supports=n,
        receiver=torch.tensor([a for a, b in edges], dtype=torch.int64),
        sender=torch.tensor([b for a, b in edges], dtype=torch.int64),
        kernels=torch.tensor([[.7, -.13, .21] for _ in edges], dtype=torch.float64).reshape(-1, 3))


def _dense(own, edge, graph, nuisance):
    """Independent explicit A/Q, never calls production apply/profile routines."""
    n, m, k = own.shape
    rows = []
    for i in range(n):
        blocks = []
        for j in range(n):
            value = own[i] if i == j else torch.zeros_like(own[i])
            for e, (receiver, sender) in enumerate(zip(graph['receiver'].tolist(), graph['sender'].tolist())):
                if receiver == i and sender == j: value = value+edge[e]
            blocks.append(value)
        rows.append(torch.cat(blocks, dim=1))
    A = torch.cat(rows, dim=0)
    N = nuisance.reshape(n*m, -1)
    Q = torch.eye(n*m, dtype=torch.float64)-N@torch.linalg.solve(
        torch.eye(N.shape[1], dtype=torch.float64)+N.T@N, N.T)
    return A, Q


def _prepared():
    result = {}
    for cid, patient, n, shift in (('a', 'p1', 2, .0), ('b', 'p2', 3, .2), ('c', 'p1', 2, .4)):
        coords = torch.stack((torch.arange(n, dtype=torch.float64)*.65,
                              torch.arange(n, dtype=torch.float64)*.1), dim=1)
        graph = op.build_graph(coords, ['t']*n, radius=1.2, max_edges=100, max_candidates=100)
        probability = torch.linspace(.15+shift, .65+shift, n, dtype=torch.float64).clamp_max(.95)
        inventory = torch.stack((probability, 1.-probability), dim=1)
        stain = torch.stack((torch.arange(n, dtype=torch.float64)+1+shift,
                             torch.zeros(n, dtype=torch.float64),
                             torch.arange(n, dtype=torch.float64)*.2+shift), dim=1)
        result[cid] = SimpleNamespace(hcase=SimpleNamespace(case_id=cid), patient_id=patient,
            inventory=inventory, graph=graph, nuisance=op.normalize_nuisance(stain, 3))
    return result


class OperatorContracts(unittest.TestCase):
    def test_graph_matches_independent_radius_order_components_and_three_kernels(self):
        centers = torch.tensor([[0., 0.], [.4, .3], [1.1, 0.], [.2, .1]], dtype=torch.float64)
        components = ['a', 'a', 'a', 'b']; radius = .8
        graph = op.build_graph(centers, components, radius=radius, max_edges=20, max_candidates=20)
        expected = []
        for i in range(len(centers)):
            candidates = []
            for j in range(len(centers)):
                if i == j or components[i] != components[j]: continue
                dx, dy = (centers[j]-centers[i]).tolist(); dx /= radius; dy /= radius
                if math.hypot(dx, dy) <= 1:
                    candidates.append((j, math.exp(-(dx*dx+dy*dy)), dx, dy))
            denom = math.fsum(row[1] for row in candidates)
            expected.extend((i, j, [w/denom, w*dx/denom, w*dy/denom]) for j, w, dx, dy in candidates)
        self.assertEqual(list(zip(graph['receiver'].tolist(), graph['sender'].tolist())), [(i,j) for i,j,_ in expected])
        torch.testing.assert_close(graph['kernels'], torch.tensor([v for _,_,v in expected], dtype=torch.float64))
        for scale in (1e-150, 1e150):
            scaled = op.build_graph(centers*scale, components, radius=radius*scale, max_edges=20, max_candidates=20)
            torch.testing.assert_close(scaled['kernels'], graph['kernels'], atol=2e-15, rtol=2e-15)
        with self.assertRaises(ValueError):
            op.build_graph(centers, components, radius=2., max_edges=20, max_candidates=1)
        with self.assertRaises(ValueError):
            op.build_graph(centers, components, radius=2., max_edges=1, max_candidates=20)

    def test_stable_completecase_nuisance_extreme_zero_and_collinear_columns(self):
        stain = torch.tensor([[1e300, 0., 1e-300], [-1e300, 0., 2e-300]], dtype=torch.float64)
        N = op.normalize_nuisance(stain, 3)
        self.assertTrue(bool(torch.isfinite(N).all()))
        norms = N.square().sum((0,1))
        torch.testing.assert_close(norms, torch.tensor([1.,1.,1.,1.,0.,1.], dtype=torch.float64))
        self.assertTrue(torch.equal(N[:,:,4], torch.zeros((2,3), dtype=torch.float64)))
        unit = op.normalize_nuisance(torch.ones((4,3),dtype=torch.float64), 2).reshape(8,5)
        Q = torch.eye(8,dtype=torch.float64)-unit@torch.linalg.solve(torch.eye(5,dtype=torch.float64)+unit.T@unit,unit.T)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(Q).min()), 1./6-1e-14)

    def test_signed_raw_contraction_matches_independent_loops_and_gradients(self):
        generator = torch.Generator().manual_seed(19)
        C,m,K,n = 2,3,2,3; graph=_graph(n, ((0,1),(1,2),(2,0)))
        inventory = torch.tensor([[.2,.8],[.7,.3],[.4,.6]],dtype=torch.float64)
        length=C*m*K+C*C*3*m*K
        U=torch.randn(length,dtype=torch.float64,generator=generator,requires_grad=True)
        w=torch.tensor([.2,-.4],dtype=torch.float64,requires_grad=True)
        b=torch.tensor(.1,dtype=torch.float64,requires_grad=True)
        own,edge=op.raw_blocks(inventory,graph,U,w,b,m=m,k=K)
        self_coeff=U[:C*m*K].reshape(C,m,K);edge_coeff=U[C*m*K:].reshape(C,C,3,m,K)
        expected_own=torch.stack([sum(inventory[i,a]*self_coeff[a] for a in range(C)) for i in range(n)])
        scale=1+.25*torch.tanh(sum(w[a]*inventory[:,a].mean() for a in range(C))+b)
        expected_edge=[]
        for e,(i,j) in enumerate(zip(graph['receiver'].tolist(),graph['sender'].tolist())):
            value=sum(inventory[i,a]*inventory[j,c]*graph['kernels'][e,t]*edge_coeff[a,c,t]
                      for a in range(C) for c in range(C) for t in range(3))
            expected_edge.append(value*scale)
        expected_edge=torch.stack(expected_edge)
        torch.testing.assert_close(own,expected_own,atol=1e-14,rtol=1e-14)
        torch.testing.assert_close(edge,expected_edge,atol=1e-14,rtol=1e-14)
        actual_grad=torch.autograd.grad(own.square().sum()+edge.square().sum(),(U,w,b),retain_graph=True)
        expected_grad=torch.autograd.grad(expected_own.square().sum()+expected_edge.square().sum(),(U,w,b))
        for actual,expected in zip(actual_grad,expected_grad):
            torch.testing.assert_close(actual,expected,atol=2e-13,rtol=2e-13)

    def test_profiled_energy_and_all_block_derivatives_match_independent_dense(self):
        generator=torch.Generator().manual_seed(7);n,m,K=4,3,2
        graph=_graph(n,((0,1),(0,3),(1,2),(3,0)))
        own=torch.randn((n,m,K),dtype=torch.float64,generator=generator,requires_grad=True)
        edge=torch.randn((4,m,K),dtype=torch.float64,generator=generator,requires_grad=True)
        for stain in (torch.zeros((n,3),dtype=torch.float64),torch.ones((n,3),dtype=torch.float64),
                      torch.randn((n,3),dtype=torch.float64,generator=generator)):
            nuisance=op.normalize_nuisance(stain,m)
            energy=op.reference_energy(own,edge,graph,nuisance)
            A,Q=_dense(own,edge,graph,nuisance);expected=(A*(Q@A)).sum()
            torch.testing.assert_close(energy,expected,atol=2e-12,rtol=2e-13)
            actual_grad=torch.autograd.grad(energy,(own,edge),retain_graph=True)
            expected_grad=torch.autograd.grad(expected,(own,edge),retain_graph=True)
            for actual,target in zip(actual_grad,expected_grad):
                torch.testing.assert_close(actual,target,atol=3e-12,rtol=3e-13)
            self.assertGreaterEqual(float(energy),float(A.square().sum())/(m+4)-1e-12)
        empty=_graph(n)
        noedges=torch.empty((0,m,K),dtype=torch.float64)
        N=op.normalize_nuisance(torch.zeros((n,3),dtype=torch.float64),m)
        A,Q=_dense(own,noedges,empty,N)
        torch.testing.assert_close(op.reference_energy(own,noedges,empty,N),(A*(Q@A)).sum())

    def test_duplicate_self_and_unnormalized_nuisance_reject_before_square(self):
        own=torch.ones((2,2,1),dtype=torch.float64);N=op.normalize_nuisance(torch.zeros((2,3),dtype=torch.float64),2)
        for edges in (((0,1),(0,1)),((0,0),)):
            graph=_graph(2,edges)
            with self.assertRaisesRegex(ValueError,'Duplicate|self-free'):
                op.reference_energy(own,torch.ones((len(edges),2,1),dtype=torch.float64),graph,N)
        with self.assertRaisesRegex(ValueError,'normalized'):
            op.reference_energy(own,torch.empty((0,2,1),dtype=torch.float64),_graph(2),2*N)
        with self.assertRaises(FloatingPointError):
            op.reference_energy(own*1e-250,torch.empty((0,2,1),dtype=torch.float64),_graph(2),N)

    def test_fullB_scale_value_and_crosscase_vjp_match_dense_and_reject_local_detach(self):
        prepared=_prepared();C,m,K=2,3,2
        U=torch.linspace(-.7,.9,C*m*K+C*C*3*m*K,dtype=torch.float64).requires_grad_()
        w=torch.tensor([.17,-.31],dtype=torch.float64,requires_grad=True)
        b=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
        nu=op.global_scale(prepared,U,w,b,patient_N={'p1':4,'p2':3},k=K)
        dense_energy=U.sum()*0.
        for pc in prepared.values():
            own,edge=op.raw_blocks(pc.inventory,pc.graph,U,w,b,m=m,k=K)
            A,Q=_dense(own,edge,pc.graph,pc.nuisance)
            dense_energy=dense_energy+(A*(Q@A)).sum()/(2*{'p1':4,'p2':3}[pc.patient_id]*K)
        torch.testing.assert_close(nu,dense_energy.sqrt(),atol=1e-13,rtol=1e-13)
        g=torch.autograd.grad((U[:4]/nu).square().sum(),(U,w,b),retain_graph=True)
        reference=torch.autograd.grad((U[:4]/dense_energy.sqrt()).square().sum(),(U,w,b),retain_graph=True)
        for a,e in zip(g,reference):torch.testing.assert_close(a,e,atol=2e-12,rtol=2e-12)
        detached=torch.autograd.grad((U[:4]/nu.detach()).square().sum(),U)[0]
        self.assertGreater(float((g[0]-detached).abs().max()),1e-5)
        with self.assertRaisesRegex(ValueError,'denominators'):
            op.global_scale(prepared,U,w,b,patient_N={'p1':2,'p2':3},k=K)
        with self.assertRaises(FloatingPointError):
            op.global_scale(prepared,U*0.,w,b,patient_N={'p1':4,'p2':3},k=K)

    def test_finite_frame_and_sphere_steps_match_independent_numpy_conventions(self):
        V=torch.tensor([[1.,0.],[0.,1.],[0.,0.]],dtype=torch.float64)
        grad=torch.tensor([[.3,-.1],[.5,.7],[-.2,.4]],dtype=torch.float64)
        lr=.13;v=V.numpy();g=grad.numpy();t=g-v@((v.T@g+g.T@v)/2)
        q,r=np.linalg.qr(v-lr*t,mode='reduced');q=q*np.where(np.diag(r)>=0,1.,-1.)
        result=op.project_frame(V,grad,lr)
        torch.testing.assert_close(result,torch.from_numpy(q),atol=1e-14,rtol=1e-14)
        torch.testing.assert_close(result.T@result,torch.eye(2,dtype=torch.float64),atol=1e-14,rtol=1e-14)
        U=torch.tensor([.6,.8],dtype=torch.float64);G=torch.tensor([-.3,.7],dtype=torch.float64)
        trial=U.numpy()-lr*(G.numpy()-U.numpy()*float(U@G));trial/=np.linalg.norm(trial)
        torch.testing.assert_close(op.project_sphere(U,G,lr),torch.from_numpy(trial),atol=1e-14,rtol=1e-14)
        with self.assertRaises(ValueError):op.project_frame(2*V,grad,lr)
        with self.assertRaises(ValueError):op.project_sphere(2*U,G,lr)


BASE=dict(kind='constructed_fake',identity='operator_persistence_tiny12_v001')


class _Patch(nn.Module):
    num_patches=196
    def __init__(self,e):
        super().__init__();self.proj=nn.Conv2d(3,e,16,16)
    def forward(self,x):return self.proj(x).flatten(2).transpose(1,2)


class _TinyBackbone(nn.Module):
    constructed_fake=True;num_prefix_tokens=1;embed_dim=4
    def __init__(self):
        super().__init__();self.patch_embed=_Patch(4)
        self.cls_token=nn.Parameter(torch.zeros((1,1,4),dtype=torch.float32))
        self.pos_embed=nn.Parameter(torch.zeros((1,197,4),dtype=torch.float32))
        self.patch_drop=nn.Identity();self.norm_pre=nn.Identity()
        self.blocks=nn.ModuleList([nn.Linear(4,4) for _ in range(12)]);self.norm=nn.LayerNorm(4)
        self._token_base_reference=deepcopy(BASE)
    def _pos_embed(self,x):return torch.cat((self.cls_token.expand(len(x),-1,-1),x),dim=1)+self.pos_embed


def _factory():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71);return _TinyBackbone()


def _predictor(kind='direct'):
    limits=Limits(row_block=2,gene_block=2);ledger=Ledger()
    engine=ImageEngine(_factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
    config=FitConfig(panel_size=3,rank=2,morphotypes=2,fixed_channels=2,learned_channels=1,width=3)
    d=3*engine.embedding_dim+8
    state=dict(c_B=torch.tensor(2.,dtype=torch.float64),initial_means=torch.tensor([1.,2.,3.],dtype=torch.float64),
        mean=torch.zeros(d,dtype=torch.float64),scale=torch.ones(d,dtype=torch.float64),
        projection=torch.eye(d,dtype=torch.float64)[:,:2],centers=torch.tensor([[0.,0.],[1.,1.]],dtype=torch.float64))
    ancestry=[dict(case_id=cid,patient_id=pid,H_identity=stable_id(dict(H=cid)),
                   assay_identity=stable_id(dict(assay=cid)),support_count=n)
              for cid,pid,n in (('a','p1',2),('b','p2',3))]
    metadata=dict(schema='virtualst.optimized.preparation.v001',gene_ids=['g0','g1','g2'],
        B_case_ids=['a','b'],B_patient_ids=['p1','p2'],patient_D={'p1':6,'p2':9},patient_N={'p1':2,'p2':3},
        image_spec=engine.image_spec,config=config.to_dict(),ancestry=ancestry,
        fit=dict(panel_recipe='patient_equal_raw_gene_mean_then_lexical',panel_restriction=None,
            original_union_gene_ids=['g0','g1','g2'],second_moment=4.,
            inventory_objectives=[0.]*config.inventory_steps,image_population_weight='1/(P*N_patient)',
            inventory_initialization='weighted_first_then_weighted_farthest_first_index_ties',
            observation_scale='sqrt_weighted_population_variance_clamp1e-6'),
        state_specs={k:tensor_record(v) for k,v in state.items()})
    prep=Preparation(state,metadata);baseline=DirectPredictor(prep,config,engine).freeze()
    if kind=='direct':return Predictor(baseline,prep,0.,None,dict(complete=True,kind='CONSTRUCTED')),engine,limits,ledger
    V=torch.tensor([[1.,0.],[0.,1.],[0.,0.]],dtype=torch.float64)
    model=ResidualPredictor(prep,config,engine,baseline,V,.7,mode=kind)
    if kind=='inverse':
        prepared=_prepared();prepared={k:v for k,v in prepared.items() if k in ('a','b')}
        nu=float(op.global_scale(prepared,model.U,model.context_weight,model.context_bias,patient_N=prep.patient_N,k=config.rank).detach())
        receipt=dict(complete=True,energy=dict(complete=True,B_case_ids=list(prep.B_case_ids),value=nu,
                                              preparation_identity=prep.identity))
    else:nu=None;receipt=dict(complete=True,kind='CONSTRUCTED_ECO')
    return Predictor(model,prep,.4,nu,receipt),engine,limits,ledger


def _metadata(root):return json.loads((root/'metadata.json').read_bytes())


def _commit(root,manifest):
    manifest['bundle']['identity']=stable_id({k:v for k,v in manifest['bundle'].items() if k!='identity'})
    manifest['identity']=stable_id({k:v for k,v in manifest.items() if k!='identity'})
    (root/'metadata.json').write_bytes(canonical(manifest))


def _replace_tensor(root,name,transform):
    manifest=_metadata(root);record=manifest['arrays'][name];path=root/record['file']
    array=np.load(path,allow_pickle=False);array=transform(array.copy())
    with path.open('wb') as stream:np.lib.format.write_array(stream,array,version=(1,0),allow_pickle=False)
    raw=path.read_bytes();header=10+struct.unpack('<H',raw[8:10])[0]
    record.update(header_bytes=header,file_bytes=len(raw),sha256=sha256(raw).hexdigest(),
                  data_bytes=array.nbytes,data_sha256=sha256(raw[header:]).hexdigest())
    manifest['bundle']['state_specs'][name]=tensor_record(torch.from_numpy(np.asarray(array).copy()))
    _commit(root,manifest)


class PersistenceContracts(unittest.TestCase):
    def test_genuine_direct_and_inverse_capsule_roundtrip_retain_state_and_owned_tails(self):
        for kind in ('direct','inverse','residual_eco'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                predictor,engine,limits,ledger=_predictor(kind);root=Path(tmp)/'capsule'
                receipt=disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
                checked=disk.preflight_h_only(root,limits=limits)
                self.assertEqual(receipt['identity'],checked.identity)
                self.assertFalse(any(isinstance(getattr(checked,name,None),torch.Tensor) for name in checked.__slots__))
                with self.assertRaises(AttributeError):checked._root=Path(tmp)
                calls=[]
                def factory():calls.append(1);return _factory()
                loaded,newengine=disk.load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=ledger,deadline=math.inf)
                self.assertEqual(len(calls),1)
                expected,state=state_bundle(predictor);actual,reloaded=state_bundle(loaded)
                self.assertEqual(expected,actual)
                for name in state:torch.testing.assert_close(state[name],reloaded[name],atol=0,rtol=0)
                self.assertEqual(newengine.image_spec,engine.image_spec)
                engine.close();newengine.close()

    def test_all_members_preflight_before_any_factory_and_root_rechecked_after_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'capsule'
            disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
            checked=disk.preflight_h_only(root,limits=limits);manifest=_metadata(root)
            last=manifest['arrays'][sorted(manifest['arrays'])[-1]]
            with (root/last['file']).open('r+b') as stream:
                stream.seek(-1,2);value=stream.read(1);stream.seek(-1,2);stream.write(bytes([value[0]^1]))
            calls=[]
            with self.assertRaises(ValueError):
                disk.load_h_only(checked,factory=lambda:calls.append(1),device='cpu',limits=limits,ledger=ledger,deadline=math.inf)
            self.assertEqual(calls,[])
            with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=limits)
            engine.close()

    def test_rehashed_frame_sphere_units_nubinding_and_frozenbaseline_forgery_reject(self):
        mutations=(('V',lambda root:_replace_tensor(root,'model.V',lambda a:2*a)),
                   ('U',lambda root:_replace_tensor(root,'model.U',lambda a:2*a)),
                   ('cR',lambda root:_replace_tensor(root,'model.c_R',lambda a:a*1.3)),
                   ('nu_U_binding',lambda root:_replace_tensor(root,'model.U',lambda a:-a)))
        for label,mutate in mutations:
            with self.subTest(label=label),tempfile.TemporaryDirectory() as tmp:
                predictor,engine,limits,ledger=_predictor('inverse');root=Path(tmp)/'capsule'
                disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
                mutate(root)
                with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=limits)
                engine.close()
        with tempfile.TemporaryDirectory() as tmp:
            predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'capsule'
            disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
            manifest=_metadata(root);key=next(iter(manifest['bundle']['frozen_direct']['flags']))
            manifest['bundle']['frozen_direct']['flags'][key]=True;_commit(root,manifest)
            with self.assertRaisesRegex(ValueError,'baseline'):disk.preflight_h_only(root,limits=limits)
            engine.close()

    def test_ancestry_source_inventory_and_unknown_metadata_reject_without_factory(self):
        for label in ('ancestry','source','extra','escape','shape'):
            with self.subTest(label=label),tempfile.TemporaryDirectory() as tmp:
                predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'capsule'
                disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
                manifest=_metadata(root)
                if label=='ancestry':manifest['bundle']['preparation']['ancestry'][0]['support_count']+=1
                elif label=='source':manifest['source_pins']=manifest['source_pins'][:-1]
                elif label=='extra':manifest['optimizer']={}
                elif label=='escape':next(iter(manifest['arrays'].values()))['file']='../outside.npy'
                elif label=='shape':next(iter(manifest['arrays'].values()))['shape']=[10**12]
                _commit(root,manifest)
                with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=limits)
                engine.close()

    def test_duplicate_json_truncation_extras_and_expired_write_are_unloadable(self):
        for label in ('duplicate','truncated','extra_file','failure_marker'):
            with self.subTest(label=label),tempfile.TemporaryDirectory() as tmp:
                predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'capsule'
                disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
                if label=='duplicate':
                    raw=(root/'metadata.json').read_bytes();(root/'metadata.json').write_bytes(b'{"schema":"duplicate",'+raw[1:])
                elif label=='truncated':
                    manifest=_metadata(root);record=next(iter(manifest['arrays'].values()));p=root/record['file'];p.write_bytes(p.read_bytes()[:-1])
                elif label=='extra_file':(root/'unexpected.npy').write_bytes(b'junk')
                else:(root/'FAILED.json').write_bytes(b'{}')
                with self.assertRaises(ValueError):disk.preflight_h_only(root,limits=limits)
                engine.close()
        with tempfile.TemporaryDirectory() as tmp:
            predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'expired'
            with self.assertRaises(TimeoutError):disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=0.)
            self.assertTrue((root/'FAILED.json').is_file())
            self.assertFalse((root/'metadata.json').exists());engine.close()

    def test_original_numeric_io_exception_preserved_and_output_root_never_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            predictor,engine,limits,ledger=_predictor();root=Path(tmp)/'capsule';original=OSError('invented disk failure')
            with patch.object(disk,'_write_tensor',side_effect=original):
                with self.assertRaises(OSError) as caught:
                    disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
            self.assertIs(caught.exception,original);self.assertTrue((root/'FAILED.json').is_file())
            with self.assertRaises(FileExistsError):
                disk.save_h_only(predictor,root,limits=limits,ledger=ledger,deadline=math.inf)
            engine.close()


if __name__=='__main__':unittest.main()
