"""Full-patient finite-gradient replay with compact native gene adjoints.

Cold preparation/targets and finite response graph remain resident. Only image
activation and gene-loss blocks are bounded here; no implicit-gradient change.
"""
from __future__ import annotations
import copy
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from virtualst.native_response_v002.model import NativeResponseModel
from virtualst.native_response_v002.operator import response_blocks
from virtualst.native_response_v002.solver import solve_response
from .contracts import (PreparedSlide,StreamTrainingCase,StreamLimits,denominators,
    check_deadline,plain,tensor_identity)

class IncompleteReplay(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__('Incomplete finite response replay: '+str(report.get('failure')))

def _snapshot(model):
    return (tuple((n,id(v),v._version,v.requires_grad,
            tensor_identity(v.detach())['sha256'] if v.requires_grad else None) for n,v in
            list(model.named_parameters())+list(model.named_buffers())),
        tuple((n,m.training) for n,m in model.named_modules()),
        tuple((n,tensor_identity(v)) for n,v in sorted(model.preparation.state_dict().items())))

def _admit(model,prepared,store,limits):
    from .prefix import PrefixStore
    if type(model) is not NativeResponseModel or type(prepared) is not PreparedSlide or type(limits) is not StreamLimits:
        raise TypeError('Exact accepted response model/prepared H-only slide/limits required')
    if type(store) is not PrefixStore:raise TypeError('Exact own typed live prefix store required')
    model._validate();prepared.validate();store.validate()
    if model.compute_device.type!='cpu' or model.config.mode not in ('inverse','direct'):
        raise ValueError('First F replay supports CPU inverse/direct only; eco pending')
    if (prepared.preparation_identity!=model.preparation.identity or store.encoder is not model.encoder
            or store.source is not prepared.source or store.role!='adaptive'
            or prepared.metadata['input_recipe_id']!=model.preparation.input_recipe_id
            or tuple(prepared.metadata['geometry_feature_names'])!=tuple(model.preparation.geometry_feature_names)
            or prepared.fixed.shape[1]!=model.config.fixed_channels
            or prepared.inventory.shape[1]!=model.config.morphotypes):
        raise ValueError('Replay source/encoder/preparation/observation binding mismatch')
    cursor=0
    for s,t in store.blocks():
        if s!=cursor or not s<t<=len(prepared.support_ids) or t-s>limits.support_block:
            raise ValueError('Prefix blocks must cover complete original roster within declared bound')
        cursor=t
    if cursor!=len(prepared.support_ids):raise ValueError('Incomplete original support prefix roster')

def _features(model,prepared,store,s,t,deadline):
    a=store.features(s,t,deadline=deadline)
    if a.dtype!=torch.float64 or a.device.type!='cpu' or a.shape!=(t-s,2*model.encoder.embedding_dim):
        raise ValueError('Compact CPU64 native image features required')
    c=prepared.inventory[s:t];summary=prepared.inventory.mean(0,keepdim=True).expand(t-s,-1)
    x=torch.cat((a,prepared.fixed[s:t],c,summary),dim=1)
    h=torch.tanh(model.direct_hidden(x))
    learned=torch.tanh(model.reader_output(torch.tanh(model.reader_hidden(a))))
    r=torch.cat((prepared.fixed[s:t],learned),dim=1)-model.background(torch.cat((c,summary),dim=1))
    return h,r

def _first(model,prepared,store,limits,deadline,receipt):
    n=len(prepared.support_ids);w=model.direct_hidden.out_features;m=model.config.fixed_channels+model.config.learned_channels
    need=8*n*(2*w+2*m+3*model.config.rank)
    if need>limits.max_work_bytes:raise MemoryError('Compact whole-case working tables exceed declared byte bound')
    h=torch.empty((n,w),dtype=torch.float64);r=torch.empty((n,m),dtype=torch.float64)
    with torch.no_grad():
        for s,t in store.blocks():
            check_deadline(deadline);hv,rv=_features(model,prepared,store,s,t,deadline)
            h[s:t]=hv;r[s:t]=rv
            receipt['image_no_grad_blocks']+=1
            receipt['max_image_supports']=max(receipt['max_image_supports'],t-s)
    receipt['compact_table_planning_bytes']=max(receipt.get('compact_table_planning_bytes',0),need)
    return h,r

def _solve(model,prepared,r,deadline,receipt,limits,gradient):
    if model.config.mode=='direct':return None,None,None
    n,m=r.shape;C=prepared.inventory.shape[1];K=model.config.rank;E=len(prepared.graph['receiver']);q=m+3
    planned=8*((n+E)*m*K+E*C*C+2*E*3*m*K+n*m*q+n*m)
    if planned>limits.max_work_bytes:raise MemoryError('Declared response construction payload/workspace bound exceeded')
    work=dict(case_id=prepared.case_id,status='ENTERED',solver_report=None,saved_tensor_reference_bytes=0)
    work['response_construction_planning_bytes']=planned
    receipt['response_work'].append(work)
    def pack(value):
        work['saved_tensor_reference_bytes']+=value.numel()*value.element_size()
        if work['saved_tensor_reference_bytes']>limits.max_work_bytes:
            raise MemoryError('Conservative finite-solver saved-tensor reference byte budget exceeded')
        return value
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        c=prepared.inventory;summary=c.mean(0,keepdim=True)
        scale=1.+.25*torch.tanh(model.context_modulation(summary)).reshape(())
        own,edge=response_blocks(c,prepared.graph,torch.tanh(model.self_coeff_raw),torch.tanh(model.edge_coeff_raw),scale)
        omega=(model.config.weight_min+(model.config.weight_max-model.config.weight_min)*torch.sigmoid(model.omega_raw))[None,:].expand_as(r)
        N=torch.cat((torch.eye(m,dtype=torch.float64)[None,:,:].expand(n,-1,-1),prepared.stain[:,None,:].expand(-1,m,-1)),dim=2)
        ridge=model.config.lambda_min+(model.config.lambda_max-model.config.lambda_min)*torch.sigmoid(model.lambda_raw)
        gamma=model.config.gamma_min+(model.config.gamma_max-model.config.gamma_min)*torch.sigmoid(model.gamma_raw)
        leaf=r.detach().requires_grad_(gradient)
        z,report=solve_response(own,edge,prepared.graph,leaf,omega,N,ridge,gamma,
            max_iterations=model.config.solver_iterations,rtol=model.config.solver_rtol,
            atol=model.config.solver_atol,deadline=deadline)
    work['solver_report']=report
    if not report['complete']:raise RuntimeError('Incomplete original finite response solve: '+str(report.get('reason')))
    work['status']='PRIMAL_RETURNED'
    return z,leaf,work

def _add(parameter,gradient,rows=None):
    if gradient is None or not parameter.requires_grad:return
    if parameter.grad is None:parameter.grad=torch.zeros_like(parameter)
    if rows is None:parameter.grad.add_(gradient)
    else:parameter.grad[rows].add_(gradient)

def _blocks(model,case,store,h,z,limits,D,P,beta,alpha,receipt,gradient,deadline,objective):
    barh=torch.zeros_like(h) if gradient else None
    t=torch.zeros_like(z) if gradient and z is not None else None
    loss_value=0.;n=len(case.prepared.support_ids);G=len(model.gene_ids)
    V=model.preparation.V;cB=float(model.preparation.c_B)
    for s,e in store.blocks():
        for start in range(0,G,limits.gene_block):
            check_deadline(deadline);end=min(start+limits.gene_block,G)
            rows=e-s;cols=end-start;rank=model.config.rank
            planned=8*(rows*cols*12+2*rows*(h.shape[1]+rank)+cols*(h.shape[1]+rank+1))+rows*cols
            if planned>limits.max_work_bytes:raise MemoryError('Native gene-block planned workspace exceeds declared byte bound')
            receipt['gene_block_planning_bytes']=max(receipt.get('gene_block_planning_bytes',0),planned)
            Y,M=case.block(s,e,model.gene_ids[start:end]);Nobs=int(M.sum())
            hh=h[s:e].detach().requires_grad_(gradient)
            zz=z[s:e].detach().requires_grad_(gradient) if z is not None else None
            W=model.direct_output.weight[start:end].detach().requires_grad_(gradient)
            b=model.direct_output.bias[start:end].detach().requires_grad_(gradient)
            d=F.softplus(F.linear(hh,W,b))
            if zz is None:p=d
            else:
                f=torch.relu(d+cB*(zz@V[start:end].T));p=f if objective=='inverse' else d+alpha*(f-d)
            value=(p[M]-Y[M]).square().sum()
            if beta:value=value+beta*(d[M]-Y[M]).square().sum()
            value=value/(P*D[case.patient_id]*cB*cB)
            if not bool(torch.isfinite(value)):raise FloatingPointError('Nonfinite masked native block risk')
            loss_value+=float(value.detach());receipt['gene_blocks']+=1;receipt['observed_entries']+=Nobs
            receipt['max_gene_block_elements']=max(receipt['max_gene_block_elements'],(e-s)*(end-start))
            if gradient:
                args=(hh,W,b) if zz is None else (hh,zz,W,b)
                grads=torch.autograd.grad(value,args,allow_unused=True)
                if zz is None:gh,gW,gb=grads
                else:
                    gh,gz,gW,gb=grads
                    if gz is not None:t[s:e].add_(gz)
                if gh is not None:barh[s:e].add_(gh)
                _add(model.direct_output.weight,gW,slice(start,end));_add(model.direct_output.bias,gb,slice(start,end))
    return loss_value,barh,t

def _receipt():
    return dict(schema='virtualst.native_response_stream.gradient.v001',gradient_mode='F_FINITE_ORIGINAL_SOLVER',
        complete=False,image_no_grad_blocks=0,image_replay_blocks=0,max_image_supports=0,
        gene_blocks=0,max_gene_block_elements=0,observed_entries=0,response_work=[],case_losses={},
        finite_solver_history='RETAINED; reference-byte sum budget is conservative, not measured RSS',
        guards='Repeated full H/target validation and selected-state hashes are charged source traversals; no O(1) guard claim',
        byte_limit_scope='Individual compact/response-planning/saved-reference buffers, not total process peak; source/hash/allocator work additional',
        resident_inputs='Original H/RGB, assay and cold preparation remain resident in this first slice',
        scientific_inference='NONE_CONSTRUCTED_SOURCE_CONTRACT_ONLY')

def _training_admission(model,cases,stores,limits):
    cases=tuple(cases)
    if not cases or any(type(c) is not StreamTrainingCase for c in cases) or type(stores) is not dict:
        raise TypeError('Complete original B cases and exact keyed stores required')
    if set(stores)!={c.case_id for c in cases} or {c.case_id for c in cases}!=set(model.preparation.B_case_ids):
        raise ValueError('Every original preparation B case must be present exactly once')
    originals={x['case_id']:x for x in model.preparation.metadata()['original_inputs']}
    for c in cases:
        _admit(model,c.prepared,stores[c.case_id],limits);c.validate();old=originals[c.case_id]
        if (c.patient_id!=old['patient_id'] or c.prepared.original_slide_identity!=old['slide_identity']
                or list(c.gene_ids)!=old['gene_ids'] or tensor_identity(c.counts)!=old['counts']
                or tensor_identity(c.observed)!=old['observed']):
            raise ValueError('Original B fitting ancestry/counts/panel axis changed')
    return cases,denominators(cases,model.gene_ids,limits)

def backward_native(model,cases,stores,*,limits,beta=0.,alpha=1.,deadline=float('inf'),objective='inverse'):
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (beta,alpha)) or beta<0 or not 0<=alpha<=1:
        raise ValueError('Finite beta>=0 and alpha in[0,1] required')
    if objective not in ('inverse','deployed') or objective=='inverse' and alpha!=1:
        raise ValueError('Explicit inverse(alpha1) or fixed-alpha deployed objective required')
    cases,D=_training_admission(model,cases,stores,limits);params=list(model.parameters())
    previous=[None if p.grad is None else p.grad.detach().clone() for p in params]
    versions=_snapshot(model);receipt=_receipt();receipt['patient_denominators']=D
    receipt.update(case_order=[c.case_id for c in cases],objective=objective,beta=beta,alpha=alpha,
        traversal='Declared case order, ordered prefix support shards, ascending fitted-panel gene blocks')
    for p in params:p.grad=None
    def guard():
        check_deadline(deadline);model._validate()
        if _snapshot(model)!=versions:raise ValueError('Model state/flags changed within replay transaction')
        for c in cases:c.validate()
    try:
        total=0.
        for c in cases:
            guard();store=stores[c.case_id];h,r=_first(model,c.prepared,store,limits,deadline,receipt)
            z,leaf,work=_solve(model,c.prepared,r,deadline,receipt,limits,True)
            value,barh,t=_blocks(model,c,store,h,z,limits,D,len(D),beta,alpha,receipt,True,deadline,objective)
            total+=value;receipt['case_losses'][c.case_id]=value
            if z is not None:
                guard();z.backward(t);work['status']='BACKWARD_RETURNED';barr=leaf.grad
                if barr is None:raise RuntimeError('Missing finite response residual gradient')
            else:barr=None
            for s,e in store.blocks():
                guard();hh,rr=_features(model,c.prepared,store,s,e,deadline)
                if not torch.equal(hh.detach(),h[s:e]) or not torch.equal(rr.detach(),r[s:e]):
                    raise ValueError('Image/head replay differs from first-pass values')
                surrogate=(hh*barh[s:e]).sum()
                if barr is not None:surrogate=surrogate+(rr*barr[s:e]).sum()
                surrogate.backward();receipt['image_replay_blocks']+=1
            guard()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            raise FloatingPointError('Nonfinite complete replay gradient')
        receipt.update(complete=True,status='COMPLETE_FULL_B_GRADIENT',loss=total,
            gradient_parameters=[n for n,p in model.named_parameters() if p.grad is not None],
            gradient_none_parameters=[n for n,p in model.named_parameters() if p.grad is None])
        return plain(receipt)
    except BaseException as error:
        for p,g in zip(params,previous):p.grad=None if g is None else g
        receipt.update(status='INCOMPLETE_'+type(error).__name__,failure=dict(type=type(error).__name__,message=str(error)[:1000]),gradients_rolled_back=True)
        raise IncompleteReplay(plain(receipt)) from error

def loss_native(model,cases,stores,*,limits,beta=0.,alpha=1.,deadline=float('inf'),objective='inverse',return_receipt=False):
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (beta,alpha)) or beta<0 or not 0<=alpha<=1:
        raise ValueError('Finite beta>=0 and alpha in[0,1] required')
    if objective not in ('inverse','deployed') or objective=='inverse' and alpha!=1:raise ValueError('Explicit objective/alpha required')
    if type(return_receipt) is not bool:raise TypeError('Explicit receipt flag required')
    cases,D=_training_admission(model,cases,stores,limits);receipt=_receipt();total=0.;versions=_snapshot(model)
    receipt.update(case_order=[c.case_id for c in cases],objective=objective,beta=beta,alpha=alpha,patient_denominators=D)
    try:
        with torch.no_grad():
            for c in cases:
                check_deadline(deadline);h,r=_first(model,c.prepared,stores[c.case_id],limits,deadline,receipt)
                z,_,_=_solve(model,c.prepared,r,deadline,receipt,limits,False)
                value,_,_=_blocks(model,c,stores[c.case_id],h,z,limits,D,len(D),beta,alpha,receipt,False,deadline,objective)
                total+=value;receipt['case_losses'][c.case_id]=value
                if _snapshot(model)!=versions:raise ValueError('Model changed within complete loss traversal')
        check_deadline(deadline);receipt.update(complete=True,status='COMPLETE_FULL_B_LOSS',loss=total)
        return (total,plain(receipt)) if return_receipt else total
    except BaseException as error:
        receipt.update(status='INCOMPLETE_'+type(error).__name__,failure=dict(type=type(error).__name__,message=str(error)[:1000]))
        raise IncompleteReplay(plain(receipt)) from error

def step_native(model,cases,stores,optimizer,*,limits,beta=0.,alpha=1.,deadline=float('inf'),objective='inverse'):
    cases,_=_training_admission(model,cases,stores,limits)
    active={id(p) for p in model.parameters() if p.requires_grad}
    proposed=[p for group in optimizer.param_groups for p in group['params']]
    if len({id(p) for p in proposed})!=len(proposed) or {id(p) for p in proposed}!=active:
        raise ValueError('Optimizer must cover exactly all active model parameters without aliases/foreign tensors')
    parameters=list(model.parameters());before=[p.detach().clone() for p in parameters]
    flags=[p.requires_grad for p in parameters];training=[(m,m.training) for m in model.modules()]
    buffers=[(b,b.detach().clone()) for b in model.buffers()]
    grads=[None if p.grad is None else p.grad.detach().clone() for p in parameters]
    state=copy.deepcopy(optimizer.state_dict());rng=torch.get_rng_state();py_rng=random.getstate();np_rng=np.random.get_state()
    prep_before=tuple((n,tensor_identity(v)) for n,v in sorted(model.preparation.state_dict().items()))
    result=dict(schema='virtualst.native_response_stream.step.v001',complete=False,optimizer_attempted=1,
        optimizer_returned=0,optimizer_committed=0,optimizer_rolled_back=0,gradient=None,verification=None,
        source_work_before={c.case_id:dict(prefix=stores[c.case_id].costs,source=c.prepared.source.costs) for c in cases},
        work_counter_scope='Source before/after snapshots are cumulative; do not sum aliases or peaks')
    try:
        result['gradient']=backward_native(model,cases,stores,limits=limits,beta=beta,alpha=alpha,deadline=deadline,objective=objective)
        check_deadline(deadline);optimizer.step();result['optimizer_returned']=1
        if any(not bool(torch.isfinite(p).all()) for p in parameters):raise FloatingPointError('Nonfinite optimizer proposal')
        after,verification=loss_native(model,cases,stores,limits=limits,beta=beta,alpha=alpha,deadline=deadline,objective=objective,return_receipt=True)
        result['verification']=verification
        if not math.isfinite(after):raise FloatingPointError('Nonfinite complete proposal verification')
        check_deadline(deadline)
        result.update(complete=True,status='COMPLETE_COMMITTED_STEP',optimizer_committed=1,loss_before=result['gradient']['loss'],loss_after=after)
        result['source_work_after']={c.case_id:dict(prefix=stores[c.case_id].costs,source=c.prepared.source.costs) for c in cases}
        return plain(result)
    except BaseException as error:
        with torch.no_grad():
            for p,v in zip(parameters,before):
                if not torch.equal(p,v):p.copy_(v)
            for b,v in buffers:
                if not torch.equal(b,v):b.copy_(v)
        optimizer.load_state_dict(state)
        for p,g in zip(parameters,grads):p.grad=None if g is None else g
        for p,flag in zip(parameters,flags):p.requires_grad_(flag)
        for module,flag in training:module.training=flag
        torch.set_rng_state(rng);random.setstate(py_rng);np.random.set_state(np_rng)
        if isinstance(error,IncompleteReplay):
            result['verification' if result['optimizer_returned'] else 'gradient']=error.report
        result.update(status='INCOMPLETE_'+type(error).__name__,optimizer_rolled_back=1,
            immutable_preparation_unchanged=tuple((n,tensor_identity(v)) for n,v in sorted(model.preparation.state_dict().items()))==prep_before,
            failure=dict(type=type(error).__name__,message=str(error)[:1000]))
        result['source_work_after']={c.case_id:dict(prefix=stores[c.case_id].costs,source=c.prepared.source.costs) for c in cases}
        return plain(result)

def predict_native(model,prepared,store,*,limits,support_ids=None,gene_ids=None,deadline=float('inf')):
    _admit(model,prepared,store,limits)
    versions=_snapshot(model)
    supports=prepared.support_ids if support_ids is None else tuple(support_ids)
    genes=model.gene_ids if gene_ids is None else tuple(gene_ids)
    if (not supports or not genes or len(set(supports))!=len(supports) or len(set(genes))!=len(genes)
            or not set(supports)<=set(prepared.support_ids) or not set(genes)<=set(model.gene_ids)):
        raise ValueError('Requested output IDs must belong to complete original solved roster/panel')
    if len(supports)*len(genes)*8>limits.max_work_bytes:raise MemoryError('Requested output leaf exceeds declared byte bound')
    receipt=_receipt()
    with torch.no_grad():
        h,r=_first(model,prepared,store,limits,deadline,receipt);z,_,_=_solve(model,prepared,r,deadline,receipt,limits,False)
        out=torch.empty((len(supports),len(genes)),dtype=torch.float64)
        rows=[prepared.support_ids.index(x) for x in supports];columns=[model.gene_ids.index(x) for x in genes]
        for s in range(0,len(rows),limits.support_block):
            rr=rows[s:s+limits.support_block]
            for g in range(0,len(columns),limits.gene_block):
                check_deadline(deadline);cc=columns[g:g+limits.gene_block]
                d=F.softplus(F.linear(h[rr],model.direct_output.weight[cc],model.direct_output.bias[cc]))
                if z is not None:
                    f=torch.relu(d+float(model.preparation.c_B)*(z[rr]@model.preparation.V[cc].T));d=d+model.alpha*(f-d)
                if not bool(torch.isfinite(d).all()) or bool((d<0).any()):raise ValueError('Invalid native prediction block')
                out[s:s+len(rr),g:g+len(cc)]=d
                prepared.validate();store.validate()
                if _snapshot(model)!=versions:raise ValueError('Model changed within prediction traversal')
    check_deadline(deadline)
    if _snapshot(model)!=versions:raise ValueError('Model changed before prediction return')
    return out
