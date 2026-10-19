"""Patient-excluded joint response learning with complete same-state reference VJP."""
from __future__ import annotations

from dataclasses import asdict,dataclass
import json
import math
import time

import torch
from torch.nn import functional as F

from .contracts import (NativeTrainingCase,NativeImageEncoder,JointOperatorConfig,
    CompiledJointState,OPERATOR_ID,canonical,deadline_check,checked_ids)
from .model import NativeJointOperatorModel
from .moments import compile_contrast_moments,reference_vjp
from .operator import solve_joint,joint_adjoint
from virtualst.native_relation_v002.preprocessing import fit_preprocessing,align_case
from virtualst.native_query_v001.training import _optimizer_transaction,_regularizer,_synchronize
from virtualst.native_relation_v002.training import FitConfig,_schedule,_assert_fitting_boundary


@dataclass(frozen=True)
class TrainingCheckpoint:
    model:NativeJointOperatorModel
    optimizer:object
    committed_steps:int


@dataclass(frozen=True)
class FitResult:
    model:NativeJointOperatorModel|None
    report:dict
    checkpoint:TrainingCheckpoint|None=None


def _population(cases,preprocessing):
    aligned={};denominators={}
    for case in cases:
        y,observed=align_case(case,preprocessing)
        aligned[case.case_id]=(y,observed)
        denominators[case.patient_id]=denominators.get(case.patient_id,0)+int(observed.sum())
    if not denominators or any(n<=0 for n in denominators.values()):
        raise ValueError('Every fitting patient needs actual observed native panel entries')
    return aligned,denominators


def _add_costs(target,source,prefix):
    if not isinstance(source,dict):return
    for key,value in source.items():
        if type(value) in (int,float) and math.isfinite(value):
            target[prefix+key]=target.get(prefix+key,0)+value
        elif isinstance(value,dict):
            _add_costs(target,value,prefix+key+'_')


def _costed_call(function,costs,prefix,*args,**kwargs):
    """Retain attempted/returned/failed calls and partial primitive work on error."""
    costs[prefix+'calls_attempted']=costs.get(prefix+'calls_attempted',0)+1
    try:
        value=function(*args,**kwargs)
    except Exception as error:
        costs[prefix+'calls_failed']=costs.get(prefix+'calls_failed',0)+1
        _add_costs(costs,getattr(error,'costs',{}),prefix+'interrupted_')
        raise
    costs[prefix+'calls_returned']=costs.get(prefix+'calls_returned',0)+1
    return value


def accumulate_joint_gradients(model,cases,preprocessing,caches,*,direct_weight=0.,
                               warmup=False,deadline=math.inf,costs=None):
    """No step here: complete query, code and FULL matrix-reference gradients."""
    if type(model) is not NativeJointOperatorModel:raise TypeError('Exact NEW joint model required')
    if type(warmup) is not bool or type(direct_weight) not in (int,float) or not math.isfinite(direct_weight) or direct_weight<0:
        raise ValueError('Finite nonnegative direct weight and explicit phase required')
    costs={} if costs is None else costs
    deadline_check(deadline)
    cases=tuple(sorted(cases,key=lambda c:(c.patient_id,c.case_id)))
    _assert_fitting_boundary(model,cases,preprocessing,caches)
    versions=model._versions()
    aligned,denominators=_population(cases,preprocessing)
    patients=tuple(sorted(denominators));P=len(patients)
    direct_only=warmup or model.config.mode=='direct'
    if not direct_only and P<2:raise ValueError('Joint inference episodes need at least two B patients')
    objective=0.;moments=None;states={};leaves={}
    if not direct_only:
        moments=_costed_call(compile_contrast_moments,costs,'moments_',
            model,cases,preprocessing,caches,deadline=deadline)
        _add_costs(costs,getattr(moments,'costs',{}),'moments_')
        for patient in patients:
            deadline_check(deadline)
            selected=tuple(p for p in patients if p!=patient)
            states[patient]=_costed_call(solve_joint,costs,'solve_',
                moments,selected,config=model.config,deadline=deadline)
            leaves[patient]=states[patient].beta.detach().clone().requires_grad_(True)
            costs['episode_joint_solves']=costs.get('episode_joint_solves',0)+1
            _add_costs(costs,getattr(states[patient],'report',{}),'solve_')
    for case in cases:
        deadline_check(deadline)
        if model._versions()!=versions:raise ValueError('Weights/flags changed within the complete query accumulation')
        encoded=model.encode(case.image,prefix_cache=caches[case.case_id])
        if direct_only:
            direct=F.softplus(encoded.ellD);mean=direct
        else:
            # Recompute this small Phi graph per case; image graphs are released
            # after each backward. The shared CPU leaf collects all patient loss.
            code=model.codes_from_beta(leaves[case.patient_id].to(model.encoder.compute_device))
            mean,direct=model.means_from_codes(encoded,code)
        y,mask=aligned[case.case_id];y=y.to(mean.device);mask=mask.to(mean.device)
        scale=P*denominators[case.patient_id]*model.global_scale_squared
        if warmup:
            value=(direct[mask]-y[mask]).square().sum()/scale
        elif model.config.mode=='direct':
            value=(1+direct_weight)*(direct[mask]-y[mask]).square().sum()/scale
        else:
            value=((mean[mask]-y[mask]).square().sum()
                   +direct_weight*(direct[mask]-y[mask]).square().sum())/scale
        if not bool(torch.isfinite(value)):raise FloatingPointError('Nonfinite native joint query objective')
        objective+=float(value.detach())
        value.backward()
        costs['query_case_backwards']=costs.get('query_case_backwards',0)+1
        del encoded,mean,direct,value,y,mask
    if moments is not None:
        total_G=torch.zeros_like(moments.operator_gram)
        total_c=torch.zeros_like(moments.cross)
        for patient in patients:
            deadline_check(deadline)
            incoming=leaves[patient].grad
            if incoming is None:raise RuntimeError('Operator beta was detached from the actual query graph')
            if not bool(torch.isfinite(incoming).all()):raise FloatingPointError('Nonfinite joint operator adjoint')
            Gadj,cadj=_costed_call(joint_adjoint,costs,'adjoint_',
                states[patient],incoming.detach().cpu(),deadline=deadline)
            total_G+=Gadj;total_c+=cadj
            costs['episode_joint_adjoints']=costs.get('episode_joint_adjoints',0)+1
            adjoint_report=getattr(states[patient],'report',{}).get('adjoint_costs',{})
            _add_costs(costs,adjoint_report,'adjoint_')
        replay=_costed_call(reference_vjp,costs,'reference_',
            model,cases,preprocessing,moments,total_G,total_c,caches,deadline=deadline)
        _add_costs(costs,replay if isinstance(replay,dict) else {},'reference_')
        costs['complete_reference_vjps']=costs.get('complete_reference_vjps',0)+1
    _synchronize(model.parameters())
    deadline_check(deadline)
    if model._versions()!=versions:raise ValueError('Weights/flags changed across query/reference accumulation')
    return dict(objective=objective,denominators=denominators,
        reference_pass=not direct_only,storage='Resident fullP*G*D*D moments; each query image graph freed after backward')


def compile_joint_codes(model,cases,preprocessing,caches=None,*,deadline=math.inf):
    """Commit one exact current-state operator, with separate patient ancestry."""
    if type(model) is not NativeJointOperatorModel:raise TypeError('Exact NEW joint model required')
    deadline_check(deadline)
    cases=tuple(sorted(cases,key=lambda c:(c.patient_id,c.case_id)))
    if caches is None:caches={c.case_id:model.encoder.prefix_cache(c.image) for c in cases}
    _assert_fitting_boundary(model,cases,preprocessing,caches)
    versions=model._versions();patients=tuple(sorted({c.patient_id for c in cases}))
    if model.config.mode=='direct':
        operators=();codes=torch.empty((0,len(model.gene_ids),model.config.code_width),dtype=torch.float64)
        available=torch.empty((0,len(model.gene_ids)),dtype=torch.bool)
        input_identity=solve_identity=None
    else:
        moments=_costed_call(compile_contrast_moments,model.costs,'final_moments_',
            model,cases,preprocessing,caches,deadline=deadline)
        state=_costed_call(solve_joint,model.costs,'final_solve_',
            moments,patients,config=model.config,deadline=deadline)
        work={}
        _add_costs(work,getattr(moments,'costs',{}),'final_moments_')
        _add_costs(work,getattr(state,'report',{}),'final_solve_')
        for key,value in work.items():model._charge(key,value)
        with torch.no_grad():
            codes=model.codes_from_beta(state.beta.to(model.encoder.compute_device)).detach().cpu()
        operators=(OPERATOR_ID,)
        available=moments.available.any(0).reshape(1,-1)
        codes=torch.where(available[...,None],codes,torch.zeros_like(codes))
        input_identity=moments.identity;solve_identity=state.identity
    _synchronize(model.parameters());deadline_check(deadline)
    if model._versions()!=versions:raise ValueError('Current-state joint compiler saw changing weights/flags')
    compiled=CompiledJointState(operators,patients,model.gene_ids,codes,available,
        model.prediction_identity(),dict(schema='virtualst.native_joint_operator.compiled.v001',
        kind=model.config.mode,preprocessing_identity=preprocessing.identity,
        fitting_case_ids=[c.case_id for c in cases],compiler='current_fullgram_partialpool_v001',
        operator_input_identity=input_identity,operator_solve_identity=solve_identity,
        operator_ridge=model.config.operator_ridge,operator_pooling=model.config.operator_pooling))
    previous=(model._compiled_state,model._compiled_versions,model._compiled_code_versions)
    try:
        model.install_codes(compiled);deadline_check(deadline)
    except Exception:
        model._compiled_state,model._compiled_versions,model._compiled_code_versions=previous
        raise
    return compiled


def fit_joint_dictionary(cases,*,backbone_factory,base_reference,joint_config,
                         panel_size,config,device='cpu'):
    if not isinstance(config,FitConfig) or not isinstance(joint_config,JointOperatorConfig):
        raise TypeError('Explicit complete joint and finite fit configs required')
    cases=tuple(cases)
    if not cases or any(not isinstance(c,NativeTrainingCase) for c in cases):
        raise TypeError('Nonempty fitting-only NativeTrainingCase inputs required')
    checked_ids(tuple(c.case_id for c in cases),'unique fitting cases')
    cases=tuple(sorted(cases,key=lambda c:(c.patient_id,c.case_id)))
    patients=tuple(sorted({c.patient_id for c in cases}))
    if len(patients)<2 and joint_config.mode!='direct':raise ValueError('Joint conditioning needs two B patients')
    if not callable(backbone_factory):raise TypeError('Explicit caller-supplied backbone factory required')
    for case in cases:
        case.validate();values=case.counts[case.observed]
        if bool((values!=values.floor()).any()):raise ValueError('Native captured-count supervision must be integer valued')
    started=time.monotonic();deadline=started+config.seconds
    training_deadline=started+config.seconds*(1-config.finalization_fraction)
    costs=dict(attempted_steps=0,optimizer_attempts=0,optimizer_executed=0,optimizer_returned=0,
        committed_steps=0,rejected_steps=0,incomplete_accumulations=0,regularizer_backwards=0,
        final_code_compilations=0)
    report=dict(schema='virtualst.native_joint_operator.fit.v001',status='NO_COMPLETE_PREDICTOR',
        complete_predictor=False,config=asdict(config),joint_config=asdict(joint_config),costs=costs,
        phases={name:dict(attempted=0,committed=0) for name in ('warmup','joint','terminal')},steps=[],
        fitting_patient_ids=list(patients),scientific_fits=0,
        independence='Query excluded from operator statistics; shared parameters/preprocessing trained on B; not OOF',
        storage='Resident full P*G*D*D moments, streamed per-case image graphs; no gene-stream storage claim',
        optimization='Finite complete-gradient AdamW(.9,.999,eps1e-8),decay0 plus one explicit regularizer; no optimum claim')
    model=optimizer=None
    def finish(status,stage,complete=False):
        report.update(status=status,stopped_stage=stage,complete_predictor=complete,
                      elapsed_seconds=time.monotonic()-started)
        if model is not None:
            report['model_costs']=dict(model.costs);report['encoder_costs']=dict(model.encoder.costs)
        checkpoint=None if model is None or optimizer is None else TrainingCheckpoint(model,optimizer,costs['committed_steps'])
        return FitResult(model if complete else None,report,checkpoint)
    preprocessing=fit_preprocessing(cases,panel_size=panel_size)
    if time.monotonic()>=training_deadline:return finish('NO_COMPLETE_PREDICTOR','preprocessing_deadline')
    target=torch.device(device)
    if target.type not in ('cpu','cuda'):raise ValueError('Explicit CPU/CUDA fitting device required')
    if target.type=='cuda' and target.index is None:target=torch.device('cuda',torch.cuda.current_device())
    devices=[target.index] if target.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(joint_config.seed)
        if devices:torch.cuda.default_generators[target.index].manual_seed(joint_config.seed)
        encoder=NativeImageEncoder(backbone_factory(json.loads(canonical(base_reference))),
            base_reference=base_reference,device=target)
        model=NativeJointOperatorModel(encoder,preprocessing,config=joint_config)
    image,new=tuple(model.image_parameters()),tuple(model.new_parameters())
    if not image or not new or len({id(p) for p in image+new})!=len(image+new):
        raise ValueError('Disjoint selected image/new fitting parameters required')
    anchors=[p.detach().to(torch.float64).clone() for p in image]
    optimizer=torch.optim.AdamW([dict(params=image,lr=config.image_lr),dict(params=new,lr=config.new_lr)],
        betas=(.9,.999),eps=1e-8,weight_decay=0.)
    caches={};status='MAX_STEPS'
    try:
        for case in cases:
            deadline_check(training_deadline);caches[case.case_id]=encoder.prefix_cache(case.image)
        report['prefix_cache_bytes']=sum(c.nbytes for c in caches.values())
        report['preprocessing_identity']=preprocessing.identity
        for phase,index,direct_weight in _schedule(config):
            if time.monotonic()>=training_deadline:status='TRAIN_TIME_LIMIT';break
            costs['attempted_steps']+=1;report['phases'][phase]['attempted']+=1
            model.train(True);model.set_image_adaptation(phase!='warmup');model.set_relation_learning(phase!='warmup')
            optimizer.zero_grad(set_to_none=True)
            row=dict(phase=phase,phase_index=index,direct_weight=direct_weight);report['steps'].append(row)
            try:
                info=accumulate_joint_gradients(model,cases,preprocessing,caches,direct_weight=direct_weight,
                    warmup=phase=='warmup',deadline=training_deadline,costs=costs)
                row['objective']=info['objective'];report['patient_denominators']=info['denominators']
                if config.weight_decay:
                    penalty=config.weight_decay*_regularizer(image,new,anchors);penalty.backward()
                    costs['regularizer_backwards']+=1;row['regularization']=float(penalty.detach())
                row['gradient_norm_before_clip']=float(torch.nn.utils.clip_grad_norm_(image+new,config.gradient_clip,error_if_nonfinite=True))
            except TimeoutError:
                costs['incomplete_accumulations']+=1;costs['rejected_steps']+=1
                row['status']='INCOMPLETE_GRADIENT_TIME_LIMIT';status=row['status'];optimizer.zero_grad(set_to_none=True);break
            except (FloatingPointError,RuntimeError,ValueError) as error:
                costs['rejected_steps']+=1;row.update(status='NUMERIC_OR_CONTRACT_GRADIENT_REJECTED',error_type=type(error).__name__,message=str(error)[:512])
                status=row['status'];optimizer.zero_grad(set_to_none=True);break
            costs['optimizer_attempts']+=1
            transaction=_optimizer_transaction(image+new,optimizer,training_deadline);row.update(transaction)
            costs['optimizer_executed']+=int(transaction['executed']);costs['optimizer_returned']+=int(transaction['returned'])
            optimizer.zero_grad(set_to_none=True)
            if transaction['status']!='COMMITTED':costs['rejected_steps']+=1;status=transaction['status'];break
            costs['committed_steps']+=1;report['phases'][phase]['committed']+=1
    except TimeoutError:return finish('NO_COMPLETE_PREDICTOR','prefix_preparation_deadline')
    model.set_image_adaptation(True);model.set_relation_learning(True);model.eval()
    try:
        costs['final_code_compilations']+=1
        compiled=compile_joint_codes(model,cases,preprocessing,caches,deadline=deadline)
        report['compiled_identity']=compiled.identity
        report['compiled_code_bytes']=compiled.codes.numel()*8+compiled.available.numel()
    except TimeoutError:return finish('NO_COMPLETE_PREDICTOR','final_code_compilation_deadline')
    except (FloatingPointError,RuntimeError,ValueError) as error:
        report['failure']=dict(type=type(error).__name__,message=str(error)[:512])
        return finish('NO_COMPLETE_PREDICTOR','final_code_compilation_failure')
    return finish(status,'joint_final_state_committed',True)
