"""Finite B learning, residual-only initialization and sealed C scalar stacking."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
import copy
import math
import time
import torch
from .contracts import (ResponseConfig,ResponseFitConfig,ResponseFitResult,ResponseTrainingCase,
    NativeImageEncoder,deadline_check,identity,tensor_identity)
from .preprocessing import fit_preparation,align_case
from .model import NativeResponseModel
from .operator import apply_response
from .solver import profile_precision

def _inputs(cases):
    return [dict(case_id=c.case_id,patient_id=c.patient_id,gene_ids=list(c.gene_ids),
        slide_identity=c.slide.identity,counts=tensor_identity(c.counts),observed=tensor_identity(c.observed)) for c in cases]

def _admit(B,C):
    B,C=tuple(B),tuple(C);allcases=B+C
    if not B or any(type(c) is not ResponseTrainingCase for c in allcases):
        raise TypeError('Explicit B response fitting cases required')
    if len({c.case_id for c in allcases})!=len(allcases):raise ValueError('Original B/C case IDs must be unique')
    for c in allcases:c.validate()
    if len({c.patient_id for c in B})<2:raise ValueError('At least two conservative B patient groups required')
    if {c.patient_id for c in B}&{c.patient_id for c in C}:raise ValueError('B/C conservative patient groups overlap')
    recipe=B[0].slide.image.input_recipe_id;geometry=B[0].slide.image.geometry_feature_names
    if any(c.slide.image.input_recipe_id!=recipe or c.slide.image.geometry_feature_names!=geometry for c in allcases):
        raise ValueError('Exact common H-only image recipe and geometry required')
    owners={}
    for role,cases in (('B',B),('C',C)):
        for c in cases:
            meta=c.slide.metadata();keys=[('model_group',c.patient_id),('image',identity(meta['image']))]
            if c.slide.reported_patient_id is not None:keys.append(('reported_patient',c.slide.reported_patient_id))
            keys += [('alias',a) for a in c.slide.alias_ids]
            for key in keys:
                if key in owners and owners[key]!=(role,c.patient_id):
                    raise ValueError('Known original patient/image/alias crosses role or model group')
                owners[key]=(role,c.patient_id)
    return B,C

def _denominators(cases,preparation):
    denominators=defaultdict(int)
    for c in cases:denominators[c.patient_id]+=int(align_case(c,preparation)[1].sum())
    return dict(denominators)

def _risk(predictions,cases,preparation,*,usable_only=False):
    denominator=_denominators(cases,preparation)
    if not usable_only and any(n==0 for n in denominator.values()):
        raise ValueError('Empty selected-panel fitting patient cannot be silently dropped')
    usable={p:n for p,n in denominator.items() if n>0}
    if not usable: return None
    result=None
    for c in cases:
        if c.patient_id not in usable:continue
        y,mask=align_case(c,preparation);p=predictions[c.case_id]
        index=mask.to(p.device);target=y.to(p.device)[index]
        term=(p[index]-target).square().sum()/usable[c.patient_id]/len(usable)
        result=term if result is None else result+term
    if result is None or not bool(torch.isfinite(result)):raise FloatingPointError('Finite observed native risk required')
    return result

def _residual_teachers(model,cases,preparation,deadline,costs,forward):
    direct={}
    with torch.no_grad():
        for c in cases:
            deadline_check(deadline);direct[c.case_id]=forward(c,'direct','residual_teacher').detach().cpu()
            costs['teacher_direct_forwards_returned']+=1
    by_patient=defaultdict(list)
    for c in cases:by_patient[c.patient_id].append(c)
    result={};V=preparation.V;c_B=float(preparation.c_B);ridge=model.config.axis_ridge
    for patient,rows in by_patient.items():
        residual=[];masks=[]
        for c in rows:
            y,m=align_case(c,preparation);safe=torch.where(m,y,torch.zeros_like(y))
            residual.append(torch.where(m,(safe-direct[c.case_id])/c_B,torch.zeros_like(y)));masks.append(m)
        allr=torch.cat(residual);allm=torch.cat(masks);n=allm.sum(0)
        mean=allr.sum(0)/n.clamp_min(1)
        for c,r,m in zip(rows,residual,masks):
            centered=torch.where(m,r-mean,torch.zeros_like(r));z=[]
            for values,observed in zip(centered,m):
                deadline_check(deadline)
                if bool(observed.any()):
                    X=V[observed];rhs=X.T@values[observed]
                    z.append(torch.linalg.solve(X.T@X+ridge*torch.eye(V.shape[1],dtype=torch.float64),rhs))
                    costs['teacher_ridge_solves_returned']+=1
                else:
                    z.append(torch.zeros(V.shape[1],dtype=torch.float64));costs['teacher_empty_rows']+=1
            result[c.case_id]=torch.stack(z).detach()
    return result

def _calibrate(model,C,preparation,deadline,costs,forward):
    # Every C H-only direct/inverse prediction precedes target arithmetic here.
    sealed={};order=[]
    with torch.no_grad():
        for c in C:
            deadline_check(deadline)
            d=forward(c,'direct','C_seal').detach().cpu()
            f=forward(c,'inverse','C_seal').detach().cpu()
            if not bool(torch.isfinite(d).all() and torch.isfinite(f).all()):raise FloatingPointError('Nonfinite complete C mean')
            sealed[c.case_id]=(d,f);order.append(c.case_id);costs['C_prediction_pairs_returned']+=1
    seal=identity({k:dict(d=tensor_identity(v[0]),f=tensor_identity(v[1])) for k,v in sealed.items()})
    den=_denominators(C,preparation);usable={p:n for p,n in den.items() if n>0};a=0.;b=0.
    for c in C:
        if c.patient_id not in usable:continue
        y,m=align_case(c,preparation);d,f=sealed[c.case_id];delta=f[m]-d[m];target=y[m]-d[m]
        weight=1./den[c.patient_id]/len(usable)
        a+=float((delta*target).sum())*weight;b+=float(delta.square().sum())*weight
    if not math.isfinite(a) or not math.isfinite(b):raise FloatingPointError('Finite C scalar moments required')
    alpha=0. if not usable or b==0 else min(1.,max(0.,a/b))
    direct_risk=_risk({k:v[0] for k,v in sealed.items()},C,preparation,usable_only=True) if C else None
    direct_risk=None if direct_risk is None else float(direct_risk)
    attempts=0;mixture_risk=None
    if usable:
        for attempt in range(33):
            deadline_check(deadline);attempts+=1
            # Match the deployed floating arithmetic, not merely an algebraic
            # equivalent weighted sum with different rounding.
            mixes={k:v[0]+alpha*(v[1]-v[0]) for k,v in sealed.items()}
            mixture_risk=float(_risk(mixes,C,preparation,usable_only=True))
            if mixture_risk<=direct_risk:break
            alpha=alpha/2 if attempt<31 else 0.
        if mixture_risk>direct_risk:raise FloatingPointError('Saved-float global C mixture did not meet its own finite risk')
    if not math.isfinite(alpha):raise FloatingPointError('Finite C mixing coefficient required')
    with torch.no_grad():model.alpha.fill_(alpha)
    costs['C_scalar_stacking_calls_returned']+=1;costs['C_float_risk_checks']+=attempts
    return dict(status='COMPLETE_SCALAR_C_STACKING' if usable else 'COMPLETE_DIRECT_NO_USABLE_C',
        alpha=alpha,C_prediction_seal=seal,C_prediction_case_order=order,
        target_arithmetic_after_all_predictions=True,C_observed_entries=den,
        unusable_C_patients=[p for p,n in den.items() if n==0],a=a,b=b,
        direct_risk=direct_risk,mixture_risk=mixture_risk,
        claim='Aggregate finite C risk only; no perpatient/population safety or confidence certificate')

def fit_response(B_cases,C_cases,*,backbone_factory,base_reference,config,
        fit_config,panel_size,device='cpu',panel_gene_ids=None):
    if type(config) is not ResponseConfig or type(fit_config) is not ResponseFitConfig:
        raise TypeError('Exact finite response/model config required')
    if config.mode=='inverse' and fit_config.joint_steps<1:raise ValueError('Actual inverse native-risk stage required')
    started=time.monotonic();deadline=started+fit_config.seconds
    B,C=_admit(B_cases,C_cases)
    stage='entry';model=None;optimizer=None
    costs=dict(fit_function_entries=1,backbone_factory_attempted=0,backbone_factory_returned=0,
        models_initialized=0,returned_predictors=0,optimizer_attempted=0,optimizer_returned=0,
        optimizer_committed=0,optimizer_rolled_back=0,committed_parameter_tensor_changes=0,
        backwards_returned=0,training_forwards_returned=0,verification_forwards_returned=0,
        teacher_direct_forwards_returned=0,teacher_ridge_solves_returned=0,teacher_empty_rows=0,
        C_prediction_pairs_returned=0,C_scalar_stacking_calls_returned=0,C_float_risk_checks=0,
        model_forward_attempted=0,model_forward_returned=0,response_parts_attempted=0,response_parts_returned=0,
        initializer_precision_attempted=0,initializer_precision_returned=0)
    events=[];report=dict(status='INCOMPLETE',complete_predictor=False,mode=config.mode,
        fit_config=asdict(fit_config),config=asdict(config),original_B_inputs=_inputs(B),
        original_C_inputs=_inputs(C),costs=costs,events=events,forward_work_reports=[],
        objective='Patient-equal native observed-entry squared risk projection under declared mask population',
        enforcement='COOPERATIVE_NOT_PREEMPTIVE',unexposed_external_factory_work='UNKNOWN')
    def event(kind,**data):events.append(dict(stage=stage,event=kind,elapsed_seconds=time.monotonic()-started,**data))
    def forward(case,branch,purpose):
        costs['model_forward_attempted']+=1
        row=dict(stage=stage,case_id=case.case_id,branch=branch,purpose=purpose)
        try:
            result=model.forward(case.slide,branch=branch,return_details=True,deadline=deadline)
        except BaseException as error:
            row.update(status='ERROR',error_type=type(error).__name__,
                solver_report=copy.deepcopy(getattr(error,'solver_report',None)),unexposed_work='UNKNOWN')
            report['forward_work_reports'].append(row);raise
        costs['model_forward_returned']+=1
        row.update(status='RETURNED',costs=copy.deepcopy(result.get('costs',{})),
            solver_report=copy.deepcopy(result.get('solver_report')),
            counter_scope='Raw source-labelled reports; image counters may be cumulative; never sum aliases/snapshots')
        report['forward_work_reports'].append(row)
        return result['mean']
    def predictions(branch,verify=False):
        values={}
        for c in B:
            deadline_check(deadline);values[c.case_id]=forward(c,branch,'verify' if verify else 'train')
            costs['verification_forwards_returned' if verify else 'training_forwards_returned']+=1
        return values
    def step(loss_fn,params,index):
        nonlocal optimizer
        deadline_check(deadline);optimizer.zero_grad(set_to_none=True)
        before=[p.detach().clone() for p in params];oldopt=copy.deepcopy(optimizer.state_dict())
        costs['optimizer_attempted']+=1;event('OPTIMIZER_ENTRY',step=index)
        try:
            loss=loss_fn(False)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite training loss')
            loss.backward();costs['backwards_returned']+=1
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
                raise FloatingPointError('Nonfinite complete native gradient')
            deadline_check(deadline);optimizer.step();costs['optimizer_returned']+=1
            if any(not bool(torch.isfinite(p).all()) for p in params):raise FloatingPointError('Nonfinite parameter proposal')
            with torch.no_grad():after=loss_fn(True)
            if not bool(torch.isfinite(after)):raise FloatingPointError('Nonfinite complete proposal')
            deadline_check(deadline)
        except BaseException:
            with torch.no_grad():
                for p,value in zip(params,before):p.copy_(value)
            optimizer.load_state_dict(oldopt);costs['optimizer_rolled_back']+=1;event('OPTIMIZER_ROLLBACK',step=index)
            raise
        costs['optimizer_committed']+=1
        changed=sum(not torch.equal(p.detach(),value) for p,value in zip(params,before))
        costs['committed_parameter_tensor_changes']+=changed
        event('OPTIMIZER_COMMIT',step=index,loss_before=float(loss.detach()),loss_after=float(after),changed_tensors=changed)
    try:
        stage='B_preparation';event('ENTRY');deadline_check(deadline)
        costs['backbone_factory_attempted']+=1;reference_base=backbone_factory(base_reference);costs['backbone_factory_returned']+=1
        reference=NativeImageEncoder(reference_base,base_reference=base_reference,adapt_late=False,device=device)
        preparation=fit_preparation(B,reference,config=config,panel_size=panel_size,panel_gene_ids=panel_gene_ids)
        report['preparation_identity']=preparation.identity;report['preparation_metadata']=preparation.metadata()
        if any(n==0 for n in _denominators(B,preparation).values()):raise ValueError('Empty B panel observations')
        deadline_check(deadline);costs['backbone_factory_attempted']+=1
        adaptive_base=backbone_factory(base_reference);costs['backbone_factory_returned']+=1
        if adaptive_base is reference_base or {id(p) for p in adaptive_base.parameters()}&{id(p) for p in reference_base.parameters()}:
            raise ValueError('Independent reference/adaptive image objects and parameters required')
        encoder=NativeImageEncoder(adaptive_base,base_reference=base_reference,adapt_late=True,device=device)
        model=NativeResponseModel(encoder,reference,preparation,config=config);costs['models_initialized']+=1
        report['initial_architecture']=model.architecture();event('RETURN')
        stage='warmup';branch='eco' if config.mode=='eco' else 'direct'
        params=list(model.direct_parameters()) if config.mode!='eco' else [p for p in model.parameters() if p.requires_grad]
        params=[p for p in params if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=fit_config.learning_rate,weight_decay=fit_config.weight_decay)
        for index in range(fit_config.warmup_steps):
            step(lambda verify:_risk(predictions(branch,verify),B,preparation)/float(preparation.c_B)**2,params,index)
        if config.mode=='inverse':
            stage='residual_teacher';event('ENTRY');teachers=_residual_teachers(model,B,preparation,deadline,costs,forward);event('RETURN')
            stage='response_initialization';params=[p for p in model.response_parameters() if p.requires_grad]
            optimizer=torch.optim.AdamW(params,lr=fit_config.learning_rate,weight_decay=fit_config.weight_decay)
            def initialize(verify):
                total=None;by_patient=defaultdict(list)
                for c in B:by_patient[c.patient_id].append(c)
                for patient,rows in by_patient.items():
                    rows_n=sum(len(c.slide.support_ids) for c in rows)
                    for c in rows:
                        deadline_check(deadline);costs['response_parts_attempted']+=1
                        parts=model.response_parts(c.slide,deadline=deadline);costs['response_parts_returned']+=1
                        report['forward_work_reports'].append(dict(stage=stage,case_id=c.case_id,
                            branch='response_parts',purpose='initializer_verify' if verify else 'initializer_train',
                            status='RETURNED',costs=copy.deepcopy(getattr(model,'costs',{})),
                            counter_scope='Raw source-labelled reports; cumulative image counters are not summed'))
                        costs['verification_forwards_returned' if verify else 'training_forwards_returned']+=1
                        z=teachers[c.case_id].to(parts['response'].device)
                        residual=parts['response']-apply_response(parts['self_blocks'],parts['edge_blocks'],parts['graph'],z)
                        costs['initializer_precision_attempted']+=1
                        weighted=profile_precision(residual,parts['omega'],parts['nuisance'],parts['gamma'])
                        costs['initializer_precision_returned']+=1
                        term=(residual*weighted).sum()/rows_n/residual.shape[1]/len(by_patient)
                        ridge=parts['self_blocks'].square().mean()
                        if parts['edge_blocks'].numel():ridge=ridge+parts['edge_blocks'].square().mean()
                        term=term+1e-3*ridge*len(c.slide.support_ids)/rows_n/len(by_patient)
                        total=term if total is None else total+term
                return total
            for index in range(fit_config.initializer_steps):step(initialize,params,index)
            del teachers
        stage='native_joint';params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=fit_config.learning_rate,weight_decay=fit_config.weight_decay)
        for index in range(fit_config.joint_steps):
            beta=(1-(index+1)/fit_config.joint_steps) if config.mode=='inverse' else 0.
            def joint(verify):
                values=predictions(config.mode,verify);value=_risk(values,B,preparation)
                if beta:value=value+beta*_risk(predictions('direct',verify),B,preparation)
                return value/float(preparation.c_B)**2
            step(joint,params,index)
        optimizer=None;model.clear_caches();stage='B_finalize';deadline_check(deadline)
        with torch.no_grad():
            for c in B:forward(c,config.mode,'B_finalize');costs['verification_forwards_returned']+=1
        model.clear_caches();stage='C_scalar_mixing'
        if config.mode=='inverse':report['calibration']=_calibrate(model,C,preparation,deadline,costs,forward)
        else:
            with torch.no_grad():model.alpha.fill_(0.)
            report['calibration']=dict(status='NOT_APPLICABLE_INDEPENDENT_DIRECT',C_targets_used=False,alpha=0.)
        model.clear_caches();deadline_check(deadline)
        report.update(status='COMPLETE_FINITE_RESPONSE_PREDICTOR',complete_predictor=True,
            prediction_identity=model.prediction_identity(),elapsed_seconds=time.monotonic()-started,
            terminal_direct_curriculum_beta=0.,no_final_F_refit=True,
            optimizer_terminal='MAX_STEPS_NOT_OPTIMUM',B_model_fit_returned=True)
        report['model_costs']=copy.deepcopy(getattr(model,'costs',{'unexposed_model_work':'UNKNOWN'}))
        costs['returned_predictors']+=1;event('FIT_RETURN_COMPLETE')
        return ResponseFitResult(model,report)
    except BaseException as error:
        event('FIT_RETURN_INCOMPLETE',error_type=type(error).__name__,message=str(error)[:1000])
        if model is not None:model.clear_caches()
        report.update(status='INCOMPLETE_'+type(error).__name__,failure_stage=stage,
            failure=dict(type=type(error).__name__,message=str(error)[:1000]),elapsed_seconds=time.monotonic()-started)
        return ResponseFitResult(None,report,dict(stage=stage,model=model,
            optimizer_state=None if optimizer is None else copy.deepcopy(optimizer.state_dict()),
            continuation='RECOVERABLE_STATE_ONLY_TRAINER_RESUME_NOT_PROVEN'))
