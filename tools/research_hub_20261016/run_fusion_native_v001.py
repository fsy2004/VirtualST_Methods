"""One prospective fused native micro; actual mode and explicit invented roundtrip.

All original inputs remain behind the NEW IO adapter, card and one-run lease.
Selection fits are charged separately from three saved selected states. This first
micro adapts a head on real frozen final tokens; it does not update the backbone.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import gc
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

from fusion_native_io_v001 import (RealInputs, RawCounts, HeldGate, canonical, digest,
    extract_final_tokens, pin_file, scoped, select_panel, write_json)


ARMS=('direct_mean','reference_mean','fused_joint')
FIT=('A1','B1','C1','D1')
HELD=('E1','F1','G2','H1')


class Events(list):
    def __init__(self,path,started):
        super().__init__(); self.path=Path(path); self.started=started
        self.stream=self.path.open('xb')
    def append(self,row):
        row=dict(row,seq=len(self),elapsed_s=time.monotonic()-self.started)
        self.stream.write(canonical(row)+b'\n');self.stream.flush()
        super().append(row)
    def close(self):self.stream.close()


def save_npz(path,**arrays):
    with Path(path).open('xb') as stream:np.savez(stream,**arrays)


def output_pin(output,path):return pin_file(path,Path(path).relative_to(output).as_posix())


def manifest(output,directory):
    files=sorted((output_pin(output,p) for p in Path(directory).iterdir() if p.is_file()),key=lambda p:p['path'])
    if not files:raise ValueError('No deployed model files')
    return dict(files=files,identity=digest(files),directory=Path(directory).relative_to(output).as_posix())


def check_card(card):
    other={k:v for k,v in card.items() if k!='card_id'}
    if card.get('schema')!='virtualst.fusion.native_card.v001' or card.get('card_id')!=digest(other):
        raise ValueError('NEW frozen card identity/schema')
    if tuple(card['arm_ids'])!=ARMS or tuple(card['fit_case_ids'])!=FIT or tuple(card['held_case_ids'])!=HELD:
        raise ValueError('Exact finite arm/case contract')
    if card['source_digest']!=digest(card['source_pins']):raise ValueError('Source closure identity')
    if len(card['cases'])!=8 or [c['case_id'] for c in card['cases']]!=list(FIT+HELD):
        raise ValueError('Exact ordered cases')
    if len({c['patient_id'] for c in card['cases']})!=8:
        raise ValueError('This micro requires eight conservative distinct declared patient groups')
    if any(len(card['controls'][arm])!=2 for arm in ARMS):raise ValueError('Finite two-control opportunity')


def admit(root,card_path,release_path):
    card=json.loads(scoped(root,card_path).read_text(encoding='utf-8'))
    check_card(card)
    release=json.loads(scoped(root,release_path).read_text(encoding='utf-8'))
    if release!={
        'schema':'virtualst.fusion.owner_release.v001','card_id':card['card_id'],
        'source_digest':card['source_digest'],'authority':'D234',
        'allowed_stage':'one_finite_actual_micro','invocations':1}:
        raise ValueError('Exact NEW owner release required')
    for row in card['source_pins']:
        if pin_file(scoped(root,row['path']),row['path'])!=row:raise ValueError('Frozen source changed: '+row['path'])
    return card,release


def make_atomic(feature,raw,genes):
    import torch
    from virtualst.fused_native_v001.contracts import AtomicCase
    Y=M=None
    if raw is not None:
        Y,M=raw.subset(genes)
        Y=torch.tensor(Y,dtype=torch.float64);M=torch.tensor(M,dtype=torch.bool)
    return AtomicCase(feature['case_id'],feature['patient_id'],feature['tensor'],
        feature['row'],feature['col'],feature['weight'],feature['n_supports'],
        targets=Y,observed=M,support_ids=feature['support_ids'],
        feature_identity=feature['basis_identity'],measurement_id='HER2ST_native_'+feature['case_id'])


def raw_mse(prediction,raw,genes):
    Y,M=raw.subset(genes)
    if prediction.shape!=Y.shape or not M.any() or not np.isfinite(prediction).all() or (prediction<0).any():
        raise ValueError('Finite nonnegative aligned raw mean/observations')
    difference=prediction[M]-Y[M]
    sse=float(np.square(difference).sum(dtype=np.float64));n=int(M.sum())
    return dict(mse=sse/n,sse=sse,n_observed=n)


def comparison(cases,mse,candidate,reference,*,primary=False):
    gains={case:(100.*(1.-mse[case][candidate]/mse[case][reference])
                  if mse[case][reference]>0 else None) for case in cases}
    known=[v for v in gains.values() if v is not None]
    mean=float(np.mean(known)) if len(known)==len(cases) else None
    result=dict(candidate_arm=candidate,reference_arm=reference,case_relative_reduction_percent=gains,
        mean_case_relative_reduction_percent=mean,median_case_relative_reduction_percent=float(np.median(known)) if known else None,
        wins=sum(v>0 for v in known))
    if primary:
        result.update(minimum_percent=20.,target_percent=30.,status=('UNKNOWN' if mean is None else
            'TARGET_MET' if mean>=30. else 'ABOVE_MINIMUM' if mean>20. else 'BELOW_MINIMUM'))
    return result


def train_predict_score(root,card,output,events,features,inputs,plans,check_budget,*,mode):
    import torch
    from virtualst.fused_native_v001.training import Control,fit_model
    from virtualst.fused_native_v001.persistence import save_h_only,load_h_only
    raw_fit={case:inputs.counts(case,plans[case]) for case in FIT}
    features={case:dict(value,tensor=torch.tensor(value['h'],dtype=torch.float64),
        row=torch.tensor(value['row'],dtype=torch.int64),col=torch.tensor(value['col'],dtype=torch.int64),
        weight=torch.tensor(value['weight'],dtype=torch.float64)) for case,value in features.items()}
    selection={};models={};reports=[];fit_started=fit_returned=0
    model_kwargs=dict(card['model']);model_kwargs['dtype']=torch.float64
    panels={}

    def panel_for(training_ids):
        key=tuple(training_ids)
        if key not in panels:
            panels[key]=select_panel([raw_fit[c] for c in key],training_ids=key,size=card['panel']['size'])
        return panels[key]

    def fit_one(arm,index,held_case,training_ids,genes,panel):
        nonlocal fit_started,fit_returned
        check_budget()
        fit_id=arm+'__c'+str(index)+'__'+(held_case if held_case else 'final')
        cases=[make_atomic(features[c],raw_fit[c],genes) for c in training_ids]
        control=Control(**card['controls'][arm][index])
        fit_started+=1;events.append(dict(event='FIT_STARTED',fit_id=fit_id,arm_id=arm,
            control_index=index,held_case_id=held_case,train_case_ids=list(training_ids),panel_identity=panel['identity']))
        began=time.monotonic()
        # Small allowance for wrapper receipt/export lies INSIDE the declared fit cap.
        fit=fit_model(cases,genes,control,model_kwargs=model_kwargs,
            max_steps=card['fit']['max_steps'],seconds=max(.001,card['fit']['seconds']-2.),
            lr=card['fit']['lr'],seed=card['seed'])
        fit_returned+=1
        wrapper=dict(fit_id=fit_id,card_id=card['card_id'],arm_id=arm,control_index=index,
            held_case_id=held_case,train_case_ids=list(training_ids),panel_identity=panel['identity'],report=fit.report)
        relative='fit_runs/'+fit_id+'.json';write_json(output/relative,wrapper)
        reports.append(wrapper)
        events.append(dict(event='FIT_RETURNED',fit_id=fit_id,report_path=relative,
            status=fit.report['status'],optimizer_attempts=fit.report['optimizer_attempts'],
            optimizer_executed=fit.report['optimizer_executed'],optimizer_committed=fit.report['optimizer_committed'],
            wrapper_seconds=time.monotonic()-began))
        if not fit.report['latest_finite_state'] or fit.report['status'] not in ('max_steps','time_cap'):
            raise ValueError('No valid finite fitted state: '+fit_id)
        check_budget()
        return fit,relative

    for arm in ARMS:
        records=[];risks=[]
        for index in range(2):
            scores=[]
            for held_case in FIT:
                train=tuple(case for case in FIT if case!=held_case)
                genes,panel=panel_for(train)
                fit,path=fit_one(arm,index,held_case,train,genes,panel)
                query=make_atomic(features[held_case],None,genes)
                with torch.no_grad():
                    predicted=fit.model.predict_mean(query,fit.bank,exclude_patient=query.patient_id,
                        reference_enabled=card['controls'][arm][index]['reference_enabled']).detach().cpu().numpy()
                score=raw_mse(predicted,raw_fit[held_case],genes)['mse']
                records.append(dict(control_index=index,held_case_id=held_case,train_case_ids=list(train),
                    panel=panel,raw_mse=score,fit_report_path=path));scores.append(score)
                del fit;gc.collect();check_budget()
            risks.append(float(np.mean(scores)))
        selected=min(range(2),key=lambda index:(risks[index],index))
        selection[arm]=dict(selected_index=selected,candidate_risks=risks,folds=records,
            selected_control=card['controls'][arm][selected])
    final_genes,final_panel=panel_for(FIT)
    write_json(output/'panel.json',final_panel)
    for arm in ARMS:
        selected=selection[arm]['selected_index']
        fit,path=fit_one(arm,selected,None,FIT,final_genes,final_panel)
        directory=output/'models'/arm
        save_h_only(fit.model,fit.bank,directory,ancestry=dict(card_id=card['card_id'],arm_id=arm,
            panel_identity=final_panel['identity'],source_digest=card['source_digest'],
            selected_control_index=selected,feature_contract='frozen_Kaiko_final_local_context_1536',
            backbone_adapted=False))
        models[arm]=manifest(output,directory)
        selection[arm]['final_fit_report']=path
        del fit;gc.collect();check_budget()
    write_json(output/'selection.json',selection)
    prediction_paths={}
    for arm in ARMS:
        model,bank,_=load_h_only(output/'models'/arm,device='cpu')
        events.append(dict(event='DEPLOYMENT_MODEL_RELOADED',arm_id=arm,model_identity=models[arm]['identity']))
        enabled=selection[arm]['selected_control']['reference_enabled']
        for case_id in HELD:
            query=make_atomic(features[case_id],None,final_genes)
            with torch.no_grad():mean=model.predict_mean(query,bank,exclude_patient=query.patient_id,
                reference_enabled=enabled).detach().cpu().numpy().astype(np.float64,copy=False)
            if not np.isfinite(mean).all() or (mean<0).any():raise ValueError('Invalid H-only deployed mean')
            meta=dict(schema='virtualst.fusion.prediction.v001',card_id=card['card_id'],arm_id=arm,
                case_id=case_id,model_identity=models[arm]['identity'],panel_identity=final_panel['identity'],
                feature_identity=features[case_id]['identity'],units='expected_observed_native_count',backbone_adapted=False)
            path=output/'predictions'/(arm+'__'+case_id+'.npz')
            save_npz(path,mean=mean,support_ids=np.asarray(query.support_ids,dtype=np.str_),
                gene_ids=np.asarray(final_genes,dtype=np.str_),metadata_json=np.asarray(canonical(meta).decode(),dtype=np.str_))
            prediction_paths[(arm,case_id)]=path
            events.append(dict(event='PREDICTION_SAVED',arm_id=arm,case_id=case_id,pin=output_pin(output,path)))
            check_budget()
        del model,bank;gc.collect()
    gate=HeldGate(card_id=card['card_id'],expected_keys={(a,c) for a in ARMS for c in HELD},
        predictions=prediction_paths,output=output)
    events.append(dict(event='PREDICTION_SEALED',seal_identity=gate.seal['identity']))
    mse={case:{} for case in HELD}
    for case_id in HELD:
        truth=inputs.counts(case_id,plans[case_id],genes=final_genes,gate=gate)
        meta=dict(schema='virtualst.fusion.truth.v001',card_id=card['card_id'],case_id=case_id,
            source_key=inputs.cases[case_id]['source_key'],input_counts_sha256=inputs.cases[case_id]['counts']['sha256'],
            seal_identity=gate.seal['identity'])
        path=output/'truth'/(case_id+'.npz')
        save_npz(path,counts=truth.counts,observed=truth.observed,
            support_ids=np.asarray(truth.support_ids,dtype=np.str_),gene_ids=np.asarray(final_genes,dtype=np.str_),
            metadata_json=np.asarray(canonical(meta).decode(),dtype=np.str_))
        events.append(dict(event='HELD_TRUTH_SAVED',case_id=case_id,pin=output_pin(output,path)))
        for arm in ARMS:
            with np.load(prediction_paths[(arm,case_id)],allow_pickle=False) as saved:
                score=raw_mse(saved['mean'],truth,final_genes)
            write_json(output/'scores'/(arm+'__'+case_id+'.json'),dict(card_id=card['card_id'],arm_id=arm,case_id=case_id,**score))
            mse[case_id][arm]=score['mse']
        check_budget()
    core=[row['report'] for row in reports]
    summary=dict(neural_fit_started=fit_started,neural_fit_returned=fit_returned,selected_states=3,
        panel_constructions=len(panels),
        model_constructions=sum(row['model_constructions'] for row in core),
        bank_constructions=sum(row['bank_constructions'] for row in core),
        reference_bank_constructions=sum(row['reference_bank_constructions'] for row in core),
        posterior_objects=sum(row['posterior_count'] for row in core),
        optimizer_attempts=sum(row['optimizer_attempts'] for row in core),
        optimizer_executed=sum(row['optimizer_executed'] for row in core),
        optimizer_committed=sum(row['optimizer_committed'] for row in core),
        deployment_model_reloads=3,fitting_original_count_reads=4,held_original_count_reads=4,
        count_semantics='Every source fit_model returned one model and constructed one bank; q count separate; reloads are not new fits',
        raw_fitting_mse_provenance='core latest_metrics.native_raw_mse at its reported finite state/dropout mode; no postcap extra pass',
        scientific_fit_calls=fit_started if mode=='actual' else 0)
    write_json(output/'fitting_summary.json',summary)
    scope=dict(cohort='HER2ST_one_repeatedly_adaptive_cohort',fit_cases=list(FIT),held_cases=list(HELD),
        fit_supports=card['support_policy']['fit'],score_supports=card['support_policy']['held'],genes=len(final_genes),
        independent_confirmation=False,full_pixel_adaptation=False,fine_resolution_truth=False,data_efficiency_curve=False)
    aggregate=dict(card_id=card['card_id'],per_case=[dict(case_id=c,mse=mse[c]) for c in HELD],
        primary=comparison(HELD,mse,'fused_joint','direct_mean',primary=True),
        comparisons=dict(reference_vs_direct=comparison(HELD,mse,'reference_mean','direct_mean'),
            fused_vs_reference=comparison(HELD,mse,'fused_joint','reference_mean')),scope=scope)
    write_json(output/'aggregate.json',aggregate)
    return dict(schema='virtualst.fusion.native_result.v001',status='COMPLETE',mode=mode,
        card_id=card['card_id'],source_digest=card['source_digest'],panel_identity=final_panel['identity'],
        models=models,features={c:dict(pin=features[c]['file'],feature_identity=features[c]['identity']) for c in features},
        aggregate=aggregate,fitting_summary=summary,scope=scope)


def execute(root,card,release,*,mode='actual',fixture_features=None):
    import torch
    import psutil
    root=Path(root).resolve();output=scoped(root,card['output_relative'])
    output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic()
    for directory in ('features','models','predictions','truth','scores','fit_runs'):(output/directory).mkdir()
    write_json(output/'card.json',card);write_json(output/'owner_release.json',release)
    write_json(output/'lease.json',dict(card_id=card['card_id'],pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
        reservation='EXCLUSIVE_ONE_INVOCATION'))
    events=Events(output/'events.jsonl',began);rss_peak=0
    def check_budget():
        nonlocal rss_peak
        rss_peak=max(rss_peak,psutil.Process().memory_info().rss)
        if time.monotonic()-began>card['limits']['wall_seconds']-5:raise RuntimeError('TOTAL_TIME_LIMIT')
        if rss_peak>card['limits']['RSS_bytes']:raise RuntimeError('PROCESS_RSS_LIMIT')
        if mode=='actual' and torch.cuda.max_memory_allocated()>card['limits']['GPU_bytes']:raise RuntimeError('CUDA_ALLOCATED_LIMIT')
    try:
        inputs=RealInputs(root,card,ledger=events)
        plans={case:inputs.selection(case) for case in FIT+HELD}
        if plans!=card['support_plans']:raise ValueError('NEW frozen H-only support plans differ')
        write_json(output/'support_plan.json',dict(cases=[plans[c] for c in FIT+HELD]))
        features={}
        backbone=None;base_ledger={}
        if mode=='actual':
            if platform.python_version()!='3.12.5' or str(torch.__version__)!='2.6.0+cu124':raise ValueError('Exact actual runtime required')
            from virtualst.he_st_tokens_v001.loader import load_base
            backbone=load_base(root,device='cuda:0',ledger=base_ledger,seed=card['seed']).eval()
            for parameter in backbone.parameters():parameter.requires_grad_(False)
            events.append(dict(event='FROZEN_BASE_LOADED',ledger=base_ledger))
        for case_id in FIT+HELD:
            if mode=='actual':
                image=inputs.image(case_id,plans[case_id]);operator=image.geometry.operator
                h=extract_final_tokens(backbone,image,device='cuda:0',check_budget=check_budget,ledger=events)
                values=dict(h=h,row=np.array(operator.rows),col=np.array(operator.cols),weight=np.array(operator.values),
                    n_supports=len(plans[case_id]['support_ids']),support_ids=tuple(plans[case_id]['support_ids']))
                del image
            else:
                values=dict(fixture_features[case_id])
            meta=dict(case_id=case_id,patient_id=inputs.cases[case_id]['patient_id'],
                contract='frozen_final_local_context1536' if mode=='actual' else 'invented_features_no_actual_backbone',
                image_pin=inputs.cases[case_id].get('image'),selection_pin=inputs.cases[case_id]['selection'],
                feature_basis_identity=card['feature_basis_identity'])
            path=output/'features'/(case_id+'.npz')
            save_npz(path,**values,metadata_json=np.asarray(canonical(meta).decode(),dtype=np.str_))
            pin=output_pin(output,path)
            features[case_id]=dict(values,case_id=case_id,patient_id=inputs.cases[case_id]['patient_id'],
                identity=pin['sha256'],file=pin,basis_identity=card['feature_basis_identity'])
            check_budget()
        del backbone;gc.collect()
        if mode=='actual':torch.cuda.empty_cache()
        result=train_predict_score(root,card,output,events,features,inputs,plans,check_budget,mode=mode)
        runtime=dict(card_id=card['card_id'],elapsed_seconds=time.monotonic()-began,own_RSS_peak_bytes=rss_peak,
            cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if mode=='actual' else 0,
            frozen_base_model_constructions=base_ledger.get('model_initializations',0),python=platform.python_version(),torch=str(torch.__version__))
        write_json(output/'runtime.json',runtime);result['runtime']=runtime
        write_json(output/'finalresult.json',result)
        events.append(dict(event='RESULT_SAVED',status='COMPLETE'))
        return output,result
    except BaseException as error:
        write_json(output/'failure.json',dict(card_id=card['card_id'],status='FAILED_OR_CAPPED',
            error_type=type(error).__name__,message=str(error),elapsed_seconds=time.monotonic()-began))
        raise
    finally:events.close()


def supervise(root,card_path,release_path):
    began=time.monotonic()
    import psutil
    root=Path(root).resolve();card,release=admit(root,card_path,release_path)
    output=scoped(root,card['output_relative']);job=output.parent
    if output.exists():raise ValueError('Exclusive output already exists; do not restart')
    job.mkdir(parents=True,exist_ok=True)
    write_json(job/'invocation.json',dict(card_id=card['card_id'],authority='D234',reservation='ONE_ACTUAL_INVOCATION'))
    environment=dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED=str(card['seed']))
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'run','--root',str(root),'--card',card_path,'--release',release_path]
    peak=0;wall_cap=rss_cap=False
    with (job/'controller_stdout.txt').open('xb') as stdout,(job/'controller_stderr.txt').open('xb') as stderr:
        child=subprocess.Popen(command,cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
        write_json(job/'launch.json',dict(card_id=card['card_id'],child_pid=child.pid,supervisor_pid=os.getpid(),command=command))
        while child.poll() is None:
            try:
                process=psutil.Process(child.pid);owned=[process]+process.children(recursive=True)
                memory=sum(p.memory_info().rss for p in owned if p.is_running());peak=max(peak,memory)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            wall_cap=time.monotonic()-began>card['limits']['wall_seconds']
            rss_cap=peak>card['limits']['RSS_bytes']
            if wall_cap or rss_cap:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                break
            time.sleep(.5)
        code=child.wait()
    gpu_cap=False
    if (output/'runtime.json').exists():
        runtime=json.loads((output/'runtime.json').read_text(encoding='utf-8'))
        gpu_cap=runtime['cuda_peak_allocated_bytes']>card['limits']['GPU_bytes']
    receipt=dict(schema='virtualst.fusion.supervisor.v001',card_id=card['card_id'],exit_code=code,
        status='PASS' if code==0 and not(wall_cap or rss_cap or gpu_cap) else 'FAIL',
        wall_cap_exceeded=wall_cap,RSS_cap_exceeded=rss_cap,GPU_cap_exceeded=gpu_cap,
        process_tree_RSS_peak_bytes=peak,elapsed_seconds=time.monotonic()-began)
    if output.is_dir():write_json(output/'supervisor_result.json',receipt)
    else:write_json(job/'supervisor_failure.json',receipt)
    print(json.dumps(receipt),flush=True)
    return 0 if receipt['status']=='PASS' else 1


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('run','supervise'))
    parser.add_argument('--root',required=True);parser.add_argument('--card',required=True);parser.add_argument('--release',required=True)
    args=parser.parse_args();root=Path(args.root).resolve()
    if args.action=='supervise':return supervise(root,args.card,args.release)
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    card,release=admit(root,args.card,args.release)
    execute(root,card,release,mode='actual');return 0


if __name__=='__main__':raise SystemExit(main())
