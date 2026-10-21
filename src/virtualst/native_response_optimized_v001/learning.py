"""Complete finite learning with a frozen baseline and an all-B scale VJP.

Image graphs live for one row block. The nonimage finite F graph is retained for
one complete case, as in the declared solver contract; it is not constant memory.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .contracts import (FitConfig, Limits, Ledger, IncompleteFit, canonical,
    stable_id, tensor_record, file_record, check_deadline)
from .preparation import prepare_native, prepare_H, residual_coordinates
from .model import DirectPredictor, ResidualPredictor, Predictor
from .operator import project_frame, project_sphere


def _rows(pc): return len(pc.hcase.support_ids)


def _batches(n, size):
    for start in range(0,n,size): yield start,min(n,start+size)


def _prepared_record(prepared):
    records={}
    for cid,pc in sorted(prepared.items()):
        records[cid]=dict(h=pc.hcase.identity,
            arrays={k:tensor_record(getattr(pc,k)) for k in ('fixed','inventory','stain','summary','nuisance')},
            graph={k:tensor_record(v) for k,v in pc.graph.items() if type(v) is torch.Tensor})
    return stable_id(records)


def _snapshot(model,optimizer):
    cuda_devices=sorted({p.device.index for p in model.parameters() if p.device.type=='cuda'})
    return dict(parameters={n:p.detach().clone() for n,p in model.named_parameters()},
        buffers={n:p.detach().clone() for n,p in model.named_buffers()},
        gradients={n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()},
        flags={n:p.requires_grad for n,p in model.named_parameters()},
        training={n:m.training for n,m in model.named_modules()},
        optimizer=None if optimizer is None else copy.deepcopy(optimizer.state_dict()),
        torch_rng=torch.get_rng_state().clone(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        cuda_rng={d:torch.cuda.get_rng_state(d).clone() for d in cuda_devices})


def _rollback(model,optimizer,snapshot):
    # Do not rewrite unchanged frozen tensors: even an equal copy can invalidate
    # a version-bound frozen role. Active changed values alone are restored.
    with torch.no_grad():
        for n,p in model.named_parameters():
            if not torch.equal(p,snapshot['parameters'][n]):p.copy_(snapshot['parameters'][n])
        for n,p in model.named_buffers():
            if not torch.equal(p,snapshot['buffers'][n]):p.copy_(snapshot['buffers'][n])
    for n,p in model.named_parameters():
        p.requires_grad_(snapshot['flags'][n])
        old=snapshot['gradients'][n];p.grad=None if old is None else old.clone()
    for n,module in model.named_modules():module.training=snapshot['training'][n]
    if optimizer is not None:optimizer.load_state_dict(snapshot['optimizer'])
    torch.set_rng_state(snapshot['torch_rng']);random.setstate(snapshot['python_rng']);np.random.set_state(snapshot['numpy_rng'])
    for d,rng in snapshot['cuda_rng'].items():torch.cuda.set_rng_state(rng,d)


def _finite_state(model):
    for n,p in list(model.named_parameters())+list(model.named_buffers()):
        if p.is_floating_point() and not bool(torch.isfinite(p).all()):raise FloatingPointError('Nonfinite parameter/buffer '+n)
    if hasattr(model,'V'):
        V=model.V.detach();eye=torch.eye(V.shape[1],dtype=V.dtype,device=V.device)
        if not torch.allclose(V.T@V,eye,atol=1e-9,rtol=1e-9):raise ValueError('Learned V lost orthonormality')
    if getattr(model,'mode',None)=='inverse':
        if abs(float(torch.linalg.vector_norm(model.U.detach()))-1.)>1e-9:raise ValueError('U lost unit sphere')
    if hasattr(model,'baseline'):model.baseline.validate_frozen()


def _adaptive(model,pc,bank,limits,deadline,*,leaf=False,ledger=None):
    planned=_rows(pc)*2*model.prep.image_spec['embedding_dim']*8
    if planned>limits.max_array_bytes:raise MemoryError('Compact adaptive table exceeds bound before image work')
    values=[]
    with torch.no_grad():
        for r0,r1 in _batches(_rows(pc),limits.row_block):
            check_deadline(deadline)
            value=model.adaptive_rows(pc,bank,r0,r1)
            if value.dtype!=torch.float64 or value.device.type!='cpu' or not bool(torch.isfinite(value).all()):raise ValueError('Finite CPU64 image-head bridge required')
            values.append(value.detach())
            if ledger is not None:ledger.add('image_first_pass_rows',r1-r0)
    result=torch.cat(values).detach()
    if result.numel()*result.element_size()>limits.max_array_bytes:raise MemoryError('Compact adaptive table exceeds admitted array bound')
    return result.requires_grad_(leaf)


def _replay(model,pc,bank,adjoint,limits,ledger,deadline):
    if adjoint is None:raise IncompleteFit('Missing image-leaf adjoint')
    for r0,r1 in _batches(_rows(pc),limits.row_block):
        check_deadline(deadline);ledger.add('tail_replay_blocks_attempted')
        actual=model.adaptive_rows(pc,bank,r0,r1)
        torch.autograd.backward(actual,adjoint[r0:r1])
        ledger.add('tail_replay_blocks_returned');ledger.add('tail_replay_rows',r1-r0)


def _target(session,cid,r0,r1,genes):
    y,mask=session.assay_block(cid,r0,r1,genes)
    if y.dtype!=torch.float64 or mask.dtype!=torch.bool or y.shape!=mask.shape:raise ValueError('Original aligned assay block required')
    if not torch.equal(torch.isnan(y),~mask):raise ValueError('Missing target must be NaN iff unobserved')
    return torch.where(mask,y,torch.zeros_like(y)),mask


def _direct_case(model,pc,bank,session,prep,limits,ledger,deadline,*,backward):
    a=_adaptive(model,pc,bank,limits,deadline,leaf=backward,ledger=ledger)
    hidden=model.hidden(a,pc)
    denominator=prep.patient_D[pc.hcase.patient_id]*len(prep.B_patient_ids)
    total=0.
    for r0,r1 in _batches(_rows(pc),limits.row_block):
        for g0,g1 in _batches(len(prep.gene_ids),limits.gene_block):
            check_deadline(deadline);target,mask=_target(session,pc.hcase.case_id,r0,r1,prep.gene_ids[g0:g1])
            pred=model.readout(hidden[r0:r1],g0,g1)
            if not bool(torch.isfinite(pred).all()):raise FloatingPointError('Nonfinite direct mean')
            residual=torch.where(mask,(pred-target)/float(prep.c_B),torch.zeros_like(pred))
            loss=residual.square().sum()/denominator
            total+=float(loss.detach());ledger.add('native_loss_observed',int(mask.sum()))
            if backward:loss.backward(retain_graph=True)
    if backward:_replay(model,pc,bank,a.grad,limits,ledger,deadline)
    return total


def _solver_complete(report,*,after_backward=False):
    if report.get('complete') is not True:raise IncompleteFit('Incomplete finite F solve',dict(solver=report))
    backward=report.get('backward',{})
    if after_backward and backward.get('required') and report.get('gradient_complete') is not True:
        raise IncompleteFit('Incomplete zero-RHS adjoint',dict(solver=report))


def _residual_case(model,pc,bank,session,limits,ledger,deadline,nu,*,backward):
    a=_adaptive(model,pc,bank,limits,deadline,leaf=backward,ledger=ledger)
    baseline_hidden=model.baseline_hidden(pc,bank,limits,deadline)
    z,report=model.coordinates(a,pc,nu,deadline=deadline);_solver_complete(report)
    ledger.add('coordinate_calls_returned')
    leaf=z.detach().requires_grad_(backward)
    prep=model.prep;denominator=prep.patient_D[pc.hcase.patient_id]*len(prep.B_patient_ids)
    total=0.;active=0;observed=0
    for r0,r1 in _batches(_rows(pc),limits.row_block):
        for g0,g1 in _batches(len(prep.gene_ids),limits.gene_block):
            check_deadline(deadline);target,mask=_target(session,pc.hcase.case_id,r0,r1,prep.gene_ids[g0:g1])
            f,d0=model.readout(leaf,baseline_hidden,r0,r1,g0,g1)
            if not bool(torch.isfinite(f).all() and torch.isfinite(d0).all()):raise FloatingPointError('Nonfinite native residual mean')
            residual=torch.where(mask,(f-target)/float(prep.c_B),torch.zeros_like(f))
            loss=residual.square().sum()/denominator;total+=float(loss.detach())
            active+=int(((f>0)&mask).sum());observed+=int(mask.sum())
            if backward:loss.backward(retain_graph=True)
    ledger.event('native_active_set',case_id=pc.hcase.case_id,active=active,observed=observed)
    if backward:
        if leaf.grad is None:raise IncompleteFit('Missing complete latent adjoint')
        torch.autograd.backward(z,leaf.grad);_solver_complete(report,after_backward=True)
        _replay(model,pc,bank,a.grad,limits,ledger,deadline)
    return total,report


def native_backward(model,prepared,bank,session,*,limits,ledger,deadline):
    """Serial complete-case reversal plus exactly one complete B scale VJP."""
    inverse=model.mode=='inverse'
    nu=None
    if inverse:
        with torch.no_grad():value=model.scale(prepared)
        nu=value.detach().clone().requires_grad_(True);ledger.add('B_energy_prepasses')
    total=0.;reports=[]
    for cid in model.prep.B_case_ids:
        loss,report=_residual_case(model,prepared[cid],bank,session,limits,ledger,deadline,nu,backward=True)
        total+=loss;reports.append(report)
    if inverse:
        if nu.grad is None or not bool(torch.isfinite(nu.grad)):raise IncompleteFit('Missing/nonfinite global scale adjoint')
        scale=model.scale(prepared)
        torch.autograd.backward(scale,nu.grad.detach())
        ledger.add('B_energy_global_VJP_passes')
    return total,reports


def _risk(model,prepared,bank,session,limits,ledger,deadline):
    result=0.;reports=[]
    with torch.no_grad():
        if isinstance(model,DirectPredictor):
            for cid in model.prep.B_case_ids:result+=_direct_case(model,prepared[cid],bank,session,model.prep,limits,ledger,deadline,backward=False)
        else:
            nu=model.scale(prepared) if model.mode=='inverse' else None
            if nu is not None:ledger.add('B_energy_verification_passes')
            for cid in model.prep.B_case_ids:
                value,report=_residual_case(model,prepared[cid],bank,session,limits,ledger,deadline,nu,backward=False)
                result+=value;reports.append(report)
    if not math.isfinite(result):raise FloatingPointError('Nonfinite complete native risk')
    return result,reports


def _optimizer(model,config,*,head_only=False):
    params=list(model.euclidean_parameters()) if isinstance(model,ResidualPredictor) else [p for p in model.parameters() if p.requires_grad]
    if head_only:
        tail_ids={id(p) for p in model.tail.parameters()};params=[p for p in params if id(p) not in tail_ids]
    if not params:raise ValueError('No admitted Euclidean parameters')
    return torch.optim.AdamW(params,lr=config.learning_rate,weight_decay=config.weight_decay)


def _transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,*,stage,index,backward,verify,proposal=None,failure_hook=None):
    check_deadline(deadline);before=_snapshot(model,optimizer)
    guard=_prepared_record(prepared);ledger.add('optimizer_attempts');ledger.event('update_entry',stage_name=stage,index=index)
    try:
        with session.lease(tuple(prepared),include_assays=True):
            bank.validate();model.zero_grad(set_to_none=True)
            value=backward()
            for name,p in model.named_parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):raise FloatingPointError('Nonfinite gradient '+name)
            if optimizer is not None:optimizer.step()
            if proposal is not None:proposal()
            if failure_hook is not None:failure_hook(stage,index,model)
            _finite_state(model);verified=verify();check_deadline(deadline)
            if _prepared_record(prepared)!=guard:raise ValueError('Prepared H state changed within optimizer transaction')
            bank.verify_checkpoint()
        ledger.add('optimizer_commits');ledger.event('update_commit',stage_name=stage,index=index,training_value=float(value),verification_value=float(verified))
        return dict(stage=stage,index=index,status='COMMITTED',training_value=float(value),verification_value=float(verified))
    except BaseException as error:
        _rollback(model,optimizer,before);ledger.add('optimizer_rollbacks')
        ledger.event('update_rollback',stage_name=stage,index=index,error_type=type(error).__name__,message=str(error)[:1000])
        raise


def _warm(model,prepared,bank,session,config,limits,ledger,deadline,steps,*,failure_hook=None):
    optimizer=_optimizer(model,config);updates=[]
    def backward():
        value=0.
        for cid in model.prep.B_case_ids:value+=_direct_case(model,prepared[cid],bank,session,model.prep,limits,ledger,deadline,backward=True)
        return value
    for index in range(steps):
        updates.append(_transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,stage='direct_warm',index=index,
            backward=backward,verify=lambda:_risk(model,prepared,bank,session,limits,ledger,deadline)[0],failure_hook=failure_hook))
    return updates


def _initialize(model,teachers,prepared,bank,session,config,limits,ledger,deadline,*,failure_hook=None):
    inverse=model.mode=='inverse';optimizer=None if inverse else _optimizer(model,config,head_only=True)
    updates=[]
    def objective(backward):
        with torch.no_grad():value=model.initializer_scale(prepared) if inverse else None
        nu=value.detach().clone().requires_grad_(backward) if inverse else None
        total=0.
        for cid in model.prep.B_case_ids:
            pc=prepared[cid];a=_adaptive(model,pc,bank,limits,deadline,ledger=ledger)
            if inverse:
                loss=model.initializer_loss(pc,a,teachers[cid],nu)
                if backward:
                    grads=torch.autograd.grad(loss,(model.U,nu),allow_unused=True)
                    for p,gradient in zip((model.U,nu),grads):
                        if gradient is not None:p.grad=gradient.detach().clone() if p.grad is None else p.grad+gradient.detach()
            else:
                z,report=model.coordinates(a,pc,None,deadline=deadline);_solver_complete(report)
                loss=(z-teachers[cid]).square().sum()/len(model.prep.B_patient_ids)/model.prep.patient_N[pc.hcase.patient_id]/config.rank
                if backward:loss.backward()
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite initializer objective')
            total+=float(loss.detach())
        if inverse and backward:
            if nu.grad is None:raise IncompleteFit('Initializer lacks global normalizer adjoint')
            grad=torch.autograd.grad(model.initializer_scale(prepared),model.U,grad_outputs=nu.grad.detach())[0]
            model.U.grad=grad if model.U.grad is None else model.U.grad+grad
            ledger.add('initializer_global_VJP_passes')
        return total
    def proposal():
        if inverse:
            grad=torch.zeros_like(model.U) if model.U.grad is None else model.U.grad
            with torch.no_grad():model.U.copy_(project_sphere(model.U,grad,config.operator_learning_rate))
    for index in range(config.initializer_steps):
        before={n:tensor_record(p) for n,p in model.named_parameters() if n!='U'} if inverse else None
        updates.append(_transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,stage='operator_initializer' if inverse else 'eco_teacher_initializer',index=index,
            backward=lambda:objective(True),verify=lambda:objective(False),proposal=proposal,failure_hook=failure_hook))
        if inverse and before!={n:tensor_record(p) for n,p in model.named_parameters() if n!='U'}:raise ValueError('Initializer changed a non-U parameter')
    return updates


def _joint(model,prepared,bank,session,config,limits,ledger,deadline,*,failure_hook=None):
    optimizer=_optimizer(model,config);updates=[]
    def proposal():
        with torch.no_grad():
            gv=torch.zeros_like(model.V) if model.V.grad is None else model.V.grad
            model.V.copy_(project_frame(model.V,gv,config.frame_learning_rate))
            if model.mode=='inverse':
                gu=torch.zeros_like(model.U) if model.U.grad is None else model.U.grad
                model.U.copy_(project_sphere(model.U,gu,config.operator_learning_rate))
    for index in range(config.joint_steps):
        updates.append(_transaction(model,optimizer,prepared,bank,session,config,limits,ledger,deadline,stage='native_joint',index=index,
            backward=lambda:native_backward(model,prepared,bank,session,limits=limits,ledger=ledger,deadline=deadline)[0],
            verify=lambda:_risk(model,prepared,bank,session,limits,ledger,deadline)[0],proposal=proposal,failure_hook=failure_hook))
    return updates


def _calibrate(model,prepared_C,bank,session,config,limits,ledger,deadline,directory,nu):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    prep=model.prep;seals={}
    with torch.no_grad():
        for cid,pc in sorted(prepared_C.items()):
            shape=(_rows(pc),len(prep.gene_ids))
            if math.prod(shape)*8>limits.max_array_bytes:raise MemoryError('C seal array exceeds admitted bound')
            dpath=directory/(str(len(seals))+'_d.npy');fpath=directory/(str(len(seals))+'_f.npy')
            ds=np.lib.format.open_memmap(dpath,mode='w+',dtype='<f8',shape=shape)
            fs=np.lib.format.open_memmap(fpath,mode='w+',dtype='<f8',shape=shape)
            a=_adaptive(model,pc,bank,limits,deadline,ledger=ledger);bh=model.baseline_hidden(pc,bank,limits,deadline)
            fixed_nu=None if nu is None else torch.tensor(nu,dtype=torch.float64)
            z,report=model.coordinates(a,pc,fixed_nu,deadline=deadline);_solver_complete(report)
            for r0,r1 in _batches(shape[0],limits.row_block):
                for g0,g1 in _batches(shape[1],limits.gene_block):
                    f,d=model.readout(z,bh,r0,r1,g0,g1)
                    if not bool(torch.isfinite(f).all() and torch.isfinite(d).all()):raise FloatingPointError('Nonfinite C prediction')
                    ds[r0:r1,g0:g1]=d.cpu().numpy();fs[r0:r1,g0:g1]=f.cpu().numpy()
            ds.flush();fs.flush();del ds,fs
            seals[cid]=dict(d=file_record(dpath),f=file_record(fpath),shape=list(shape))
    seal=dict(complete=True,case_ids=list(seals),files=seals,identity=stable_id(seals))
    (directory/'predictions_sealed.json').write_bytes(canonical(seal)+b'\n')
    ledger.event('ALL_C_PREDICTIONS_SEALED',seal_identity=seal['identity'])
    # No C target access occurs above this point.
    if prepared_C:
        session.install_panel_cache(tuple(prepared_C),prep.gene_ids,directory/'target_cache',deadline=deadline)
    denominator=defaultdict(int)
    for cid,pc in prepared_C.items():
        for r0,r1 in _batches(_rows(pc),limits.row_block):
            for g0,g1 in _batches(len(prep.gene_ids),limits.gene_block):
                _,m=_target(session,cid,r0,r1,prep.gene_ids[g0:g1]);denominator[pc.hcase.patient_id]+=int(m.sum())
    usable={p:n for p,n in denominator.items() if n>0}
    ledger.event('C_TARGET_ARITHMETIC',patients=len(usable))
    def terms(alpha=None):
        aa=bb=rr=0.
        for cid,pc in prepared_C.items():
            if pc.hcase.patient_id not in usable:continue
            ds=np.load(seals[cid]['d']['path'],mmap_mode='r',allow_pickle=False)
            fs=np.load(seals[cid]['f']['path'],mmap_mode='r',allow_pickle=False)
            for r0,r1 in _batches(_rows(pc),limits.row_block):
                for g0,g1 in _batches(len(prep.gene_ids),limits.gene_block):
                    check_deadline(deadline);y,m=_target(session,cid,r0,r1,prep.gene_ids[g0:g1])
                    d=torch.from_numpy(np.array(ds[r0:r1,g0:g1],copy=True));f=torch.from_numpy(np.array(fs[r0:r1,g0:g1],copy=True))
                    weight=1./usable[pc.hcase.patient_id]/len(usable)
                    if alpha is None:
                        delta=(f[m]-d[m])/float(prep.c_B);target=(y[m]-d[m])/float(prep.c_B)
                        aa+=float((delta*target).sum())*weight;bb+=float(delta.square().sum())*weight
                    else:
                        mu=d+alpha*(f-d);rr+=float(((mu[m]-y[m])/float(prep.c_B)).square().sum())*weight
            del ds,fs
        return (aa,bb) if alpha is None else rr
    a,b=terms();alpha=0. if not usable or b==0 else min(1.,max(0.,a/b))
    if not all(math.isfinite(v) for v in (a,b,alpha)):raise FloatingPointError('Nonfinite C scalar moments')
    direct=terms(0.) if usable else None;mixture=None;attempts=0
    if usable:
        for attempt in range(33):
            mixture=terms(alpha);attempts+=1
            if mixture<=direct:break
            alpha=alpha/2 if attempt<31 else 0.
        if mixture>direct:raise FloatingPointError('Saved-float C mixture exceeds own direct risk')
    receipt=dict(complete=True,alpha=alpha,a=a,b=b,patient_D=dict(denominator),unusable=[p for p,n in denominator.items() if n==0],
        prediction_seal=seal['identity'],all_predictions_before_targets=True,float_checks=attempts,direct_scaled_risk=direct,mixture_scaled_risk=mixture,
        claim='Finite C aggregate risk only; no unseen-patient safety')
    (directory/'calibration.json').write_bytes(canonical(receipt)+b'\n');return alpha,receipt


def _write_fit_report(directory,receipt):
    with (Path(directory)/'fit_report.json').open('xb') as stream:
        stream.write(canonical(receipt)+b'\n');stream.flush()
        __import__('os').fsync(stream.fileno())


def fit_native(session,bank,B_case_ids,C_case_ids,*,engine,config,limits,ledger,deadline,directory,mode='inverse',panel_set=None,failure_hook=None):
    """Fit one independently owned finite predictor; incomplete phases raise."""
    if mode not in ('inverse','residual_eco','direct'):raise ValueError('Closed optimized learner mode required')
    if type(config) is not FitConfig or type(limits) is not Limits or type(ledger) is not Ledger:raise TypeError('Owned config/limits/ledger required')
    if limits.to_dict()!=engine.limits.to_dict():raise ValueError('Fit limits differ from admitted image/model plan')
    B=tuple(sorted(B_case_ids));C=tuple(sorted(C_case_ids));session.check_roles(B,C,())
    if len({session.case(cid).patient_id for cid in B})<2:raise ValueError('At least two conservative B patient groups required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    ledger.add('fit_entries');receipt=dict(mode=mode,complete=False,stages=[],started=time.monotonic(),B_case_ids=list(B),C_case_ids=list(C),optimizer_meaning='Finite schedule, not optimum')
    phase='cold_preparation';baseline=None
    try:
        with bank.lease(B+C), session.lease(B+C,include_assays=True):
            prep=prepare_native(session,bank,B,config=config,limits=limits,ledger=ledger,deadline=deadline,panel_set=panel_set)
            prepared={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in B}
            phase='direct_warm';baseline=DirectPredictor(prep,config,engine)
            steps=config.warm_steps if mode!='direct' else config.warm_steps+config.initializer_steps+config.joint_steps
            receipt['stages']+=_warm(baseline,prepared,bank,session,config,limits,ledger,deadline,steps,failure_hook=failure_hook)
            baseline.freeze();baseline.validate_frozen()
            if mode=='direct':
                phase='direct_finalize'
                finalrisk,_=_risk(baseline,prepared,bank,session,limits,ledger,deadline)
                receipt.update(complete=True,final_scaled_risk=finalrisk,calibration=dict(status='INDEPENDENT_DIRECT_NO_C',alpha=0.),energy=None)
                predictor=Predictor(baseline,prep,0.,None,receipt)
            else:
                phase='residual_coordinates'
                V,teachers,s_Z,axis_receipt=residual_coordinates(session,B,prepared,bank,baseline,config=config,limits=limits,ledger=ledger,deadline=deadline)
                receipt['residual_coordinates']=axis_receipt
                model=ResidualPredictor(prep,config,engine,baseline,V,s_Z,mode=mode)
                phase='initializer';receipt['stages']+=_initialize(model,teachers,prepared,bank,session,config,limits,ledger,deadline,failure_hook=failure_hook)
                del teachers
                phase='native_joint';receipt['stages']+=_joint(model,prepared,bank,session,config,limits,ledger,deadline,failure_hook=failure_hook)
                phase='B_finalize';finalrisk,_=_risk(model,prepared,bank,session,limits,ledger,deadline)
                with torch.no_grad():nu=float(model.scale(prepared)) if mode=='inverse' else None
                receipt['energy']=dict(complete=True,B_case_ids=list(B),value=nu,preparation_identity=prep.identity) if mode=='inverse' else None
                prepared_C={cid:prepare_H(session.case(cid),bank,prep,config=config,limits=limits,ledger=ledger,deadline=deadline) for cid in C}
                phase='C_scalar_mixing';alpha,calibration=_calibrate(model,prepared_C,bank,session,config,limits,ledger,deadline,directory/'C_seals',nu)
                receipt.update(complete=True,final_scaled_risk=finalrisk,calibration=calibration,s_Z=float(s_Z),c_R=float(prep.c_B)*float(s_Z),no_final_F_refit=True)
                predictor=Predictor(model,prep,alpha,nu,receipt)
            bank.validate();check_deadline(deadline)
        phase='fit_report'
        receipt['elapsed_seconds']=time.monotonic()-receipt['started']
        receipt['elapsed_scope']='Before final report persistence; FIT_PREDICTOR_RETURN ledger event includes that I/O'
        _write_fit_report(directory,receipt);check_deadline(deadline)
        ledger.add('fit_predictors_returned');ledger.event('FIT_PREDICTOR_RETURN',mode=mode,full_elapsed_seconds=time.monotonic()-receipt['started'])
        return predictor,receipt
    except BaseException as error:
        receipt.update(complete=False,failure_phase=phase,failure=dict(type=type(error).__name__,message=str(error)[:1000]),elapsed_seconds=time.monotonic()-receipt['started'])
        if isinstance(error,IncompleteFit):receipt['nested_failure']=error.receipt
        success=directory/'fit_report.json'
        if success.exists():
            try:success.rename(directory/'fit_report.uncommitted.json')
            except BaseException as rename_error:error.add_note('Fit uncommitted report rename error: '+repr(rename_error))
        try:(directory/'FAILED.json').write_bytes(canonical(receipt)+b'\n')
        except BaseException as record_error:error.add_note('Fit failure recording error: '+repr(record_error))
        if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
        failure=IncompleteFit('Optimized fit incomplete at '+phase,receipt)
        if baseline is not None:
            failure.baseline_predictor=baseline
        raise failure from error
