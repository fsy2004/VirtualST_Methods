"""Owned four-learner study: all predictions before once-only held truth."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import time
import weakref

import numpy as np
import torch

from .contracts import (ARMS, FitConfig, Limits, Ledger, canonical, stable_id,
    checked_ids, file_record, check_deadline)
from .source import SourceSession
from .imaging import ImageEngine
from .preparation import prepare_H
from .learning import fit_native
from .persistence import save_h_only, preflight_h_only, load_h_only


@dataclass(frozen=True)
class StudyPlan:
    study_id:str
    B_case_ids:tuple
    C_case_ids:tuple
    held_case_ids:tuple
    purpose:str='constructed'
    useful_minimum_percent:float=20.
    target_percent:float=30.
    def __post_init__(self):
        checked_ids((self.study_id,),'study')
        for name in ('B_case_ids','C_case_ids','held_case_ids'):checked_ids(getattr(self,name),name)
        allids=self.B_case_ids+self.C_case_ids+self.held_case_ids
        if len(set(allids))!=len(allids):raise ValueError('Study original roles overlap')
        if self.purpose not in ('constructed','adaptive_minimum_real'):raise ValueError('Declared evidence purpose required')
        if not math.isfinite(self.useful_minimum_percent) or not math.isfinite(self.target_percent):raise ValueError('Finite prospective utility bands required')
    def to_dict(self):return asdict(self)


def source_pins():
    # The persistence module owns exact recursive source discovery and validates
    # supplied snapshots; using its same pure scanner avoids an incomplete list.
    from . import persistence
    scanner=getattr(persistence,'current_source_pins',None)
    if scanner is not None:return scanner()
    return None


def _write(path,value):
    with Path(path).open('xb') as f:f.write(canonical(value)+b'\n');f.flush();os.fsync(f.fileno())


def _record_study_failure(root,report,error):
    success=Path(root)/'study_report.json'
    if success.exists():
        try:success.rename(Path(root)/'study_report.uncommitted.json')
        except BaseException as rename_error:error.add_note('Study uncommitted report rename error: '+repr(rename_error))
    try:_write(Path(root)/'FAILED.json',report)
    except BaseException as write_error:error.add_note('Study failure recording error: '+repr(write_error))


def _npy_record(path):
    rec=file_record(path);rec['path']=Path(path).name;return rec


def _read_checked(root,record):
    path=Path(root)/record['path']
    if path.is_symlink() or path.resolve().parent!=Path(root).resolve() or not path.is_file():raise ValueError('Saved array path escapes artifact')
    actual=file_record(path)
    if actual['sha256']!=record['sha256'] or actual['bytes']!=record['bytes']:raise ValueError('Saved numerical content changed')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def _prediction(predictor,engine,pc,bank,genes,path,limits,ledger,deadline):
    n=len(pc.hcase.support_ids);g=len(genes)
    if n*g*9>limits.max_array_bytes:raise MemoryError('Prediction and exact-cover allocation exceeds bound')
    if set(predictor.prep.gene_ids)!=set(genes):raise ValueError('Independent arm gene set differs')
    mapping={v:i for i,v in enumerate(genes)}
    order=[mapping[v] for v in predictor.prep.gene_ids]
    out=np.lib.format.open_memmap(path,mode='w+',dtype='<f8',shape=(n,g));cover=np.zeros((n,g),dtype=np.bool_)
    for r0,r1,g0,g1,value in predictor.iter_predictions(pc,bank,limits=limits,deadline=deadline):
        check_deadline(deadline)
        if any(type(v) is not int for v in (r0,r1,g0,g1)) or not 0<=r0<r1<=n or not 0<=g0<g1<=g:raise ValueError('Invalid prediction block cover')
        columns=order[g0:g1]
        if value.dtype!=torch.float64 or value.device.type!='cpu' or tuple(value.shape)!=(r1-r0,g1-g0) or not bool(torch.isfinite(value).all()) or bool((value<0).any()):raise ValueError('Finite nonnegative CPU64 native means required')
        if cover[r0:r1,columns].any():raise ValueError('Duplicate prediction block')
        out[r0:r1,columns]=value.detach().numpy();cover[r0:r1,columns]=True;ledger.add('prediction_values_written',value.numel())
    if not cover.all():raise ValueError('Incomplete full original held prediction')
    out.flush();del out,cover
    return dict(file=_npy_record(path),support_ids=list(pc.hcase.support_ids),gene_ids=list(genes),H_identity=pc.hcase.identity)


def _save_truth(case,truth,genes,directory,index,limits,ledger,deadline):
    if truth.ledger is not ledger:raise ValueError('Truth reader must use the declared shared source/resource ledger')
    session=SourceSession({case.case_id:case},{case.case_id:truth},limits=limits,ledger=ledger)
    n,g=len(case.support_ids),len(genes)
    if n*g*9>limits.max_array_bytes:raise MemoryError('Saved truth exceeds admitted bound')
    ypath=directory/(str(index)+'_truth.npy');mpath=directory/(str(index)+'_mask.npy')
    yy=np.lib.format.open_memmap(ypath,mode='w+',dtype='<f8',shape=(n,g));mm=np.lib.format.open_memmap(mpath,mode='w+',dtype='?',shape=(n,g))
    with session.lease((case.case_id,),include_assays=True):
        for r0 in range(0,n,limits.row_block):
            r1=min(n,r0+limits.row_block)
            for g0 in range(0,g,limits.gene_block):
                check_deadline(deadline);g1=min(g,g0+limits.gene_block)
                y,m=session.assay_block(case.case_id,r0,r1,genes[g0:g1])
                if not torch.equal(torch.isnan(y),~m):raise ValueError('Truth NaN/mask mismatch')
                yy[r0:r1,g0:g1]=y.numpy();mm[r0:r1,g0:g1]=m.numpy()
    yy.flush();mm.flush();del yy,mm
    return dict(Y=_npy_record(ypath),M=_npy_record(mpath),support_ids=list(case.support_ids),gene_ids=list(genes),original_assay_identity=truth.identity)


def predict_native(predictor,engine,H_source,case_id,*,limits,ledger,deadline,directory,support_ids=None,gene_ids=None):
    """New H-only original-case prediction; requests subset completed output."""
    from .source import HOnlySession
    if type(H_source) is not HOnlySession:raise TypeError('Prediction accepts separate H-only capability')
    case=H_source.case(case_id)
    supports=case.support_ids if support_ids is None else checked_ids(support_ids,'requested support')
    genes=predictor.prep.gene_ids if gene_ids is None else checked_ids(gene_ids,'requested gene')
    if not set(supports)<=set(case.support_ids) or not set(genes)<=set(predictor.prep.gene_ids):raise ValueError('Unknown requested native output ID')
    destination=Path(directory);destination.mkdir(parents=True,exist_ok=False)
    bank=engine.prepare(H_source,(case_id,),destination/'image_bank',deadline)
    with bank.lease((case_id,)):
        pc=prepare_H(case,bank,predictor.prep,config=predictor.model.config,limits=limits,ledger=ledger,deadline=deadline)
        full=_prediction(predictor,engine,pc,bank,predictor.prep.gene_ids,destination/'full_mean.npy',limits,ledger,deadline)
    matrix=_read_checked(destination,full['file'])
    rr={v:i for i,v in enumerate(case.support_ids)};gg={v:i for i,v in enumerate(predictor.prep.gene_ids)}
    requested=np.lib.format.open_memmap(destination/'requested_mean.npy',mode='w+',dtype='<f8',shape=(len(supports),len(genes)))
    for r0 in range(0,len(supports),limits.row_block):
        r1=min(len(supports),r0+limits.row_block)
        for g0 in range(0,len(genes),limits.gene_block):
            check_deadline(deadline);g1=min(len(genes),g0+limits.gene_block)
            requested[r0:r1,g0:g1]=matrix[np.ix_([rr[v] for v in supports[r0:r1]],[gg[v] for v in genes[g0:g1]])]
    requested.flush();del requested,matrix
    result=dict(complete=True,H_identity=case.identity,support_ids=list(supports),gene_ids=list(genes),full_prediction=full,
        requested_file=_npy_record(destination/'requested_mean.npy'),subset_after_complete_context_and_solve=True)
    result['identity']=stable_id(result);_write(destination/'prediction_seal.json',result);return result


def _relative(candidate,reference):
    return None if reference==0 else 100.*(reference-candidate)/reference


def score_saved(directory,*,row_block=32):
    """Independent NumPy patient-risk arithmetic; no model/original source reads."""
    root=Path(directory)
    if (root/'FAILED.json').exists():raise ValueError('Failed study is not a completed score source')
    seal=json.loads((root/'prediction_seal.json').read_text(encoding='utf-8'))
    truthseal=json.loads((root/'truth_seal.json').read_text(encoding='utf-8'))
    if not seal.get('complete') or not truthseal.get('complete') or truthseal['prediction_seal']!=seal['identity']:raise ValueError('Truth/prediction seal mismatch')
    for record in (seal,truthseal):
        body={k:v for k,v in record.items() if k!='identity'}
        if stable_id(body)!=record['identity']:raise ValueError('Saved seal identity mismatch')
    genes=seal['gene_ids'];cases=seal['cases'];g=len(genes)
    if set(truthseal['truth'])!=set(cases):raise ValueError('Held truth roster changed')
    denominator=defaultdict(int);sse={arm:defaultdict(float) for arm in ARMS}
    error_sum={arm:{} for arm in ARMS};observed_pergene={}
    for cid,meta in cases.items():
        truth=truthseal['truth'][cid]
        if truth['support_ids']!=meta['support_ids'] or truth['gene_ids']!=genes:raise ValueError('Original saved truth axes changed')
        y=_read_checked(root/'truth',truth['Y']);m=_read_checked(root/'truth',truth['M']);patient=meta['patient_id']
        if y.dtype!=np.dtype('float64') or m.dtype!=np.dtype('bool') or y.shape!=m.shape or y.shape!=(len(meta['support_ids']),g):raise ValueError('Invalid saved truth header')
        ng=observed_pergene.setdefault(patient,np.zeros(g,dtype=np.int64))
        predictions={arm:_read_checked(root/'predictions',seal['predictions'][arm][cid]['file']) for arm in ARMS}
        if any(p.shape!=y.shape or p.dtype!=np.dtype('float64') for p in predictions.values()):raise ValueError('Saved prediction axes/dtype mismatch')
        for r0 in range(0,len(y),row_block):
            r1=min(len(y),r0+row_block);mask=np.array(m[r0:r1],copy=True);target=np.array(y[r0:r1],copy=True)
            if not np.array_equal(np.isnan(target),~mask):raise ValueError('Saved zero/missing semantics invalid')
            values=target[mask]
            if not np.isfinite(values).all() or (values<0).any() or not np.equal(values,np.floor(values)).all():raise ValueError('Original captured count truth required')
            denominator[patient]+=int(mask.sum());ng+=mask.sum(axis=0)
            for arm,p in predictions.items():
                pp=np.array(p[r0:r1],copy=True)
                if not np.isfinite(pp).all() or (pp<0).any():raise ValueError('Invalid saved mean')
                err=np.zeros_like(pp);np.subtract(pp,target,out=err,where=mask)
                square=np.square(err)
                if not np.isfinite(square).all():raise FloatingPointError('Saved raw-MSE arithmetic overflow')
                sse[arm][patient]+=float(square.sum())
                error_sum[arm].setdefault(patient,np.zeros(g,dtype=np.float64))[:] += err.sum(axis=0)
        del y,m,predictions
    if any(n==0 for n in denominator.values()):raise ValueError('Empty held patient cannot be silently dropped')
    risks={arm:{p:sse[arm][p]/d for p,d in sorted(denominator.items())} for arm in ARMS}
    decomposition={}
    for arm in ARMS:
        decomposition[arm]={}
        for p,d in denominator.items():
            n=observed_pergene[p];valid=n>0
            bias=float((error_sum[arm][p][valid]**2/n[valid]).sum())/d
            decomposition[arm][p]=dict(raw=risks[arm][p],gene_mean_error=bias,centered_error=risks[arm][p]-bias)
    contrasts={}
    for comparator in ARMS[1:]:
        per={p:_relative(risks[ARMS[0]][p],risks[comparator][p]) for p in denominator}
        contrasts[comparator]=dict(patient_relative_percent=per,mean_patient_relative_percent=None if any(x is None for x in per.values()) else sum(per.values())/len(per))
    primary=contrasts['full_F_native_direct']['mean_patient_relative_percent']
    return dict(schema='virtualst.native_response_optimized.saved_risk.v001',patient_D=dict(denominator),patient_raw_MSE=risks,
        mean_patient_MSE={arm:sum(v.values())/len(v) for arm,v in risks.items()},decomposition=decomposition,contrasts=contrasts,
        primary_mean_patient_relative_percent=primary,useful_screen=None if primary is None else primary>seal['plan']['useful_minimum_percent'],
        screen_is_development_only=True,purpose=seal['plan']['purpose'],independent_confirmation=False,
        source_groups={cid:meta['source_id'] for cid,meta in cases.items()},
        source_group_inference='Metadata grouping only; cross-source donor independence is not established',
        scientific_efficacy_established=False,original_inputs_opened_by_rescore=0,model_factories_by_rescore=0)


def run_study(plan,session,*,factory,base_reference,device,config,limits,output_directory,total_seconds,truth_reader):
    """Four independent finite fits with a new model/state/protocol vocabulary."""
    if type(plan) is not StudyPlan or type(config) is not FitConfig or type(limits) is not Limits:raise TypeError('Owned finite protocol required')
    if type(total_seconds) not in (int,float) or not math.isfinite(total_seconds) or total_seconds<=0:raise ValueError('Prospective finite total seconds required')
    started=time.monotonic();deadline=started+total_seconds;root=Path(output_directory);root.mkdir(parents=True,exist_ok=False)
    ledger=session.ledger
    if type(ledger) is not Ledger or any(a.ledger is not ledger for a in session.assays.values()):
        raise ValueError('Study session and original assay readers require one shared resource ledger')
    source_intake_at_entry=ledger.snapshot()
    phase='entry';truth_calls={cid:0 for cid in plan.held_case_ids};report=dict(complete=False,plan=plan.to_dict(),config=config.to_dict(),limits=limits.to_dict(),truth_read_calls=truth_calls,fit_reports={},exports={},
        source_intake_at_entry=source_intake_at_entry,resource_counter_scope='One shared ledger, including separately identified caller source intake; no sum of aliased cumulative copies')
    calls=dict(attempted=0,returned=0)
    def counted_factory():
        check_deadline(deadline);calls['attempted']+=1;ledger.event('factory_entry',call=calls['attempted'])
        value=factory();calls['returned']+=1;ledger.event('factory_return',call=calls['returned']);return value
    try:
        session.check_roles(plan.B_case_ids,plan.C_case_ids,plan.held_case_ids)
        if set(session.assays)!=set(plan.B_case_ids+plan.C_case_ids):raise ValueError('Fitting session must contain B/C assays only; held truth is a separate capability')
        _write(root/'protocol.json',dict(plan=plan.to_dict(),config=config.to_dict(),limits=limits.to_dict(),base_reference=base_reference,device=device,total_seconds=total_seconds))
        pins=source_pins();report['source_pins']=pins
        phase='image_cold_preparation';engine=ImageEngine(counted_factory,device=device,base_reference=base_reference,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),plan.B_case_ids+plan.C_case_ids+plan.held_case_ids,root/'image_bank',deadline)
        common_genes=None
        (root/'models').mkdir();(root/'fits').mkdir()
        for arm in ARMS:
            phase='fit:'+arm;check_deadline(deadline)
            full=arm=='full_F_native_direct';direct=arm in ('full_F_native_direct','same_B_native_direct')
            B=plan.B_case_ids+plan.C_case_ids if full else plan.B_case_ids
            C=() if direct else plan.C_case_ids
            mode='direct' if direct else 'inverse' if arm=='optimized_inverse' else 'residual_eco'
            predictor,receipt=fit_native(session,bank,B,C,engine=engine,config=config,limits=limits,ledger=ledger,deadline=deadline,directory=root/'fits'/arm,mode=mode,panel_set=common_genes)
            report['fit_reports'][arm]=receipt
            if common_genes is None:common_genes=tuple(predictor.prep.gene_ids)
            report['exports'][arm]=save_h_only(predictor,root/'models'/arm,limits=limits,ledger=ledger,deadline=deadline,source_pins=pins)
            model_ref=weakref.ref(predictor.model);del predictor;gc.collect()
            if model_ref() is not None:raise RuntimeError('Fitted model retained across serial arms')
            ledger.event('FIT_EXPORT_DROP',arm=arm)
        del bank,engine;gc.collect()
        phase='all_leaf_preflight'
        checked={arm:preflight_h_only(root/'models'/arm,limits=limits,source_pins=pins) for arm in ARMS}
        ledger.event('ALL_LEAVES_PREFLIGHTED',arms=list(ARMS))
        predictions={arm:{} for arm in ARMS};(root/'predictions').mkdir()
        for ai,arm in enumerate(ARMS):
            phase='reload_predict:'+arm
            predictor,engine=load_h_only(checked[arm],factory=counted_factory,device=device,limits=limits,ledger=ledger,deadline=deadline)
            bank=engine.prepare(session.H_only(),plan.held_case_ids,root/('held_bank_'+str(ai)),deadline)
            with bank.lease(plan.held_case_ids):
                for ci,cid in enumerate(plan.held_case_ids):
                    pc=prepare_H(session.case(cid),bank,predictor.prep,config=config,limits=limits,ledger=ledger,deadline=deadline)
                    predictions[arm][cid]=_prediction(predictor,engine,pc,bank,common_genes,root/'predictions'/(str(ai)+'_'+str(ci)+'.npy'),limits,ledger,deadline)
            model_ref=weakref.ref(predictor.model);del predictor,engine,bank,pc;gc.collect()
            if model_ref() is not None:raise RuntimeError('Reloaded model retained before next arm/truth')
            ledger.event('RELOAD_PREDICT_DROP',arm=arm)
        phase='prediction_seal'
        seal=dict(complete=True,plan=plan.to_dict(),gene_ids=list(common_genes),predictions=predictions,
            cases={cid:dict(support_ids=list(session.case(cid).support_ids),patient_id=session.case(cid).patient_id,source_id=session.case(cid).source_id,H_identity=session.case(cid).identity) for cid in plan.held_case_ids},
            model_identities={arm:report['exports'][arm]['identity'] for arm in ARMS})
        seal['identity']=stable_id(seal);_write(root/'prediction_seal.json',seal)
        ledger.event('ALL_ARM_HELD_PREDICTIONS_SEALED',identity=seal['identity'])
        # Reauthenticate every sealed file before admitting any truth callback.
        for arm in ARMS:
            for cid in plan.held_case_ids:array=_read_checked(root/'predictions',predictions[arm][cid]['file']);del array
        phase='once_only_truth';(root/'truth').mkdir();truths={}
        for ci,cid in enumerate(plan.held_case_ids):
            check_deadline(deadline)
            if truth_calls[cid]:raise ValueError('Original held truth was already opened')
            truth_calls[cid]+=1;ledger.event('ORIGINAL_TRUTH_ENTRY',case_id=cid,read_number=truth_calls[cid])
            original=truth_reader(cid)
            truths[cid]=_save_truth(session.case(cid),original,common_genes,root/'truth',ci,limits,ledger,deadline)
            ledger.event('ORIGINAL_TRUTH_RETURN',case_id=cid);del original
        truthseal=dict(complete=True,prediction_seal=seal['identity'],truth=truths,truth_read_calls=truth_calls)
        truthseal['identity']=stable_id(truthseal);_write(root/'truth_seal.json',truthseal)
        phase='saved_only_score';score=score_saved(root);check_deadline(deadline)
        _write(root/'score.json',score)
        report.update(complete=True,status='COMPLETE_FINITE_ADAPTIVE_STUDY',score=score,factory_calls=calls,resources=ledger.snapshot(),elapsed_seconds=time.monotonic()-started,
            claim='Constructed workflow or explicitly adaptive development; no independent confirmation/clinical efficacy')
        check_deadline(deadline);_write(root/'study_report.json',report);check_deadline(deadline)
        return report
    except BaseException as error:
        report.update(complete=False,status='INCOMPLETE',failure_phase=phase,failure=dict(type=type(error).__name__,message=str(error)[:1000]),factory_calls=calls,resources=ledger.snapshot(),elapsed_seconds=time.monotonic()-started)
        _record_study_failure(root,report,error)
        raise
