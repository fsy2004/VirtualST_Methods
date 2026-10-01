"""Root-owned finite bounded-partition comparison; no automatic invocation.

The historical seven controls are exact audited cached selections. Every new
option has the same patient roles, and any computational failure stops a pass.
"""
import time
START=time.monotonic();CPU_START=time.process_time()
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,sys,traceback
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_bounded_partition_data import (validate_card,cached_records,verify_measurement,
    load_images,load_truths,ARMS,OLD_PRIMARY,PRIMARY,SQUARE_MENU,CE_MENU)
from src.m1_her2st_encoder import ROOT,digest
from src.run_m1_soft_reference_real import jsonable,save,_snapshot
CANDIDATE=ARMS[0]


def model_key(fitting,arm,config):
    signature={'fitting':sorted(fitting),'arm':arm,'alpha':float(config['alpha']),
               'penalty':float(config['penalty'])}
    return hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20],signature


def score_prediction(packet,image,truth):
    a=image.operator;field=packet.get('field');direct=packet.get('direct_fraction_report')
    if direct is not None:
        if a is None:raise ValueError('Direct report requires frozen image operator')
        f=float(direct)
        if not np.isfinite(f) or f<sum(a[a<0])-1e-10 or f>sum(a[a>0])+1e-10:
            raise ValueError('Direct fraction slope outside lawful signed range')
    elif field is not None:
        field=np.asarray(field,float)
        if field.shape!=(len(image.embeddings),) or not np.isfinite(field).all() or np.any(field<-1e-10) or np.any(field>1+1e-10):
            raise ValueError('Complete finite bounded native field required')
        f=None if a is None else float(a@field)
    elif a is None and packet.get('diagnostics',{}).get('status')=='UNAVAILABLE_IMAGE_OPERATOR':f=None
    else:raise ValueError('Missing numerical prediction cannot hide behind missing truth')
    if not truth.primary_available:
        return {'available':False,'reason':'data_defined_primary_unavailable',
                'prediction_available':a is not None,'native_field_available':field is not None}
    S=image.anchored_tumor & image.count_present
    if a is None or f is None or not truth.valid_native[S].all() or not np.isfinite(truth.fraction[S]).all():
        raise ValueError('Complete fixed S must be valid, including zero-a rows')
    obs=5000*float(a[S]@truth.fraction[S]);pred=5000*f
    result={'available':True,'prediction_available':True,'predicted_gradient':pred,
            'observed_gradient':obs,'squared_error':float((pred-obs)**2)}
    raw=packet.get('raw_field')
    if raw is not None:
        raw=np.asarray(raw,float)
        if raw.shape!=field.shape or not np.isfinite(raw).all():raise ValueError('Invalid raw unrestricted diagnostic')
        if not np.array_equal(field,np.clip(raw,0,1)):raise ValueError('Raw/clipped must derive from same fitted field')
        rawbeta=5000*float(a@raw)
        result['raw_unrestricted_diagnostic']={'predicted_gradient':rawbeta,
            'squared_error':float((rawbeta-obs)**2),'outside_fraction_rows':int(((raw<0)|(raw>1)).sum())}
    return result


def evaluate_gate(rows,gate):
    subjects=[p for p,r in rows.items() if r['data_available']]
    if len(subjects)<gate['minimum_available_patients']:
        return {'decision':'NOT_EVALUATED_MEASUREMENT','patients':subjects,'passed':False}
    missing=[(p,a) for p in subjects for a in (CANDIDATE,)+PRIMARY
             if not rows[p]['arms'].get(a,{}).get('available')]
    if missing:return {'decision':'UNCERTAIN_COMPUTATION_NOT_EFFICACY','patients':subjects,'missing_primary_slots':missing,'passed':False}
    candidate=np.array([rows[p]['arms'][CANDIDATE]['squared_error'] for p in subjects])
    comparisons={}
    for arm in PRIMARY:
        rival=np.array([rows[p]['arms'][arm]['squared_error'] for p in subjects]);delta=candidate-rival
        base=float(rival.mean());wins=int((delta<0).sum());needed=math.ceil(gate['minimum_win_fraction']*len(subjects))
        ok=base>0 and float(candidate.mean())<base and float(candidate.mean())<=(1-gate['minimum_relative_mse_gain'])*base and wins>=needed
        comparisons[arm]={'candidate_minus_rival_patient_losses':delta.tolist(),'mean_difference':float(delta.mean()),
            'candidate_mse':float(candidate.mean()),'rival_mse':base,'relative_mse_gain':(base-float(candidate.mean()))/base if base>0 else None,
            'strict_wins':wins,'required_wins':needed,'passed':bool(ok)}
    passed=all(r['passed'] for r in comparisons.values())
    return {'decision':'ADAPTIVE_ONE_SOURCE_SIGNAL' if passed else 'STOP_ABSORBED_ADAPTIVE',
            'passed':passed,'patients':subjects,'comparisons':comparisons,
            'inference':'Finite adaptive one-source development, known treatment transfer. No p-value, calibration, confirmation, CGL or comprehensive benchmark superiority.'}


def run(card_arg):
    from src.m1_bounded_partition_learner_v2 import prepare_fold,fit_arm,predict_arm,model_snapshot
    card_path,card=validate_card(card_arg)
    out=ROOT/card['output_dir'];out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'card_sha256':digest(card_path),'started_utc':datetime.now(timezone.utc).isoformat()},f)
    proc=psutil.Process();sampled=0;fit_log=[];selection_log=[];prediction_log={};rows={};preps={};models={};prep_log={}
    def counts():
        result={}
        sources=[p.counters for p in preps.values()]+[r.get('counters',{}) for r in prep_log.values() if r['status']=='FAILED']+[r.get('counters',{}) for r in fit_log]+[r.get('diagnostics',{}).get('counters',{}) for r in prediction_log.values()]
        for source in sources:
            for k,v in source.items():result[k]=result.get(k,0)+int(v)
        return result
    def guard():
        nonlocal sampled
        mem=proc.memory_info();sampled=max(sampled,mem.rss);peak=getattr(mem,'peak_wset',sampled)
        if time.monotonic()-START>card['wall_cap_seconds'] or time.process_time()-CPU_START>card['cpu_cap_seconds'] or peak>card['memory_cap_bytes']:
            raise RuntimeError('New bounded comparison resource cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>card['output_cap_bytes']:
            raise RuntimeError('New bounded comparison output cap exceeded')
        if len(fit_log)>card['unique_supervised_fit_cap'] or len(prep_log)>15:raise RuntimeError('New fit/preparation cap exceeded')
        for k,cap in card['numerical_call_caps'].items():
            if counts().get(k,0)>cap:raise RuntimeError('Numerical cap exceeded:'+k)
    try:
        with threadpool_limits(limits=1):
            guard();old=cached_records(card);images,geometry,reports=load_images(card);guard()
            truths,measurement=load_truths(card_path,card,geometry,reports)
            save(out/'measurement.json',measurement);verify_measurement(images,truths,measurement,old);guard()
            for p in card['sections']:
                rows[p]={'data_available':truths[p].primary_available,
                    'arms':{a:{**old['patient_losses'][p]['arms'][a],
                               'reuse':'Exact historical audited selection; no fresh fit'} for a in OLD_PRIMARY}}
            reuse={'old_card_sha256':digest(ROOT/card['reuse']['old_card']),
                   'old_output_dir':card['reuse']['old_output_dir'],'historical_unique_fits':310,
                   'historical_numerical_calls':old['summary']['actual_numerical_calls'],
                   'fresh_old_rival_fits':0,'array_inventory_locks':len(card['reuse']['cached_array_locks']),
                   'runtime_comparison':'Historical and fresh resources separate; no amortized/retuned-control timing superiority.'}
            save(out/'reuse.json',reuse);save(out/'patient_losses.json',rows)
            valid=[p for p,r in rows.items() if r['data_available']]
            if len(valid)<card['primary_gate']['minimum_available_patients']:
                save(out/'summary.json',{'status':'COMPLETE_ZERO_MODEL_SUPPORT_STOP','decision':'NOT_EVALUATED_MEASUREMENT',
                    'card_sha256':digest(card_path),'available_patients':valid,'fresh_unique_fits':0,'reuse':reuse,
                    'ncal':0,'untouched_confirmation':False});return
            def fitted(fitting,arm,config):
                key,signature=model_key(fitting,arm,config)
                if key in models:
                    if next(r['signature'] for r in fit_log if r['key']==key)!=signature:
                        raise ValueError('Truncated model key collision, semantic reuse rejected')
                    return key,models[key]
                group=tuple(sorted(fitting))
                if group not in preps:
                    prep_log[str(group)]={'fitting':list(group),'status':'STARTED'};save(out/'preparation_journal.json',prep_log)
                    guard()
                    try:preps[group]=prepare_fold({p:images[p] for p in group},{p:truths[p] for p in group})
                    except Exception as exc:
                        prep_log[str(group)].update(status='FAILED',counters=jsonable(getattr(exc,'diagnostics',{}).get('counters',{})),
                            details=jsonable(getattr(exc,'diagnostics',{})),internal_count_status='Returned exception diagnostics; absent internals unavailable')
                        save(out/'preparation_journal.json',prep_log);raise
                    prep_log[str(group)].update(status='RETURNED',counters=jsonable(preps[group].counters))
                    save(out/'preparation_journal.json',prep_log);guard()
                record={'key':key,'signature':signature,'status':'STARTED','counters':{}}
                fit_log.append(record);save(out/'fit_journal.json',fit_log);guard()
                model=fit_arm(preps[group],arm,signature['alpha'],signature['penalty'])
                prep_log[str(group)]['counters']=jsonable(preps[group].counters)
                save(out/'preparation_journal.json',prep_log)
                record.update(status=model.status,counters=jsonable(model.counters),diagnostics=jsonable(model.diagnostics))
                save(out/'fit_journal.json',fit_log);guard()
                if not model.accepted:raise RuntimeError('Required option failed:'+arm+':'+model.status)
                dest=out/f'{key}__model.npz';record['snapshot']=_snapshot(dest,model,model_snapshot)
                save(out/'fit_journal.json',fit_log);models[key]=model;guard();return key,model
            def predicted(key,model,recipient):
                cachekey=(key,recipient)
                if cachekey in prediction_log:return prediction_log[cachekey]
                record={'model_key':key,'recipient':recipient,'status':'STARTED','diagnostics':{'counters':{}}}
                prediction_log[cachekey]=record;save(out/'prediction_journal.json',list(prediction_log.values()));guard()
                packet=predict_arm(model,images[recipient]);record.update(status='RETURNED_PENDING_VALIDATION',diagnostics=jsonable(packet.get('diagnostics',{})))
                save(out/'prediction_journal.json',list(prediction_log.values()));guard()
                score=score_prediction(packet,images[recipient],truths[recipient])
                arrays={k:v for k,v in packet.items() if isinstance(v,np.ndarray) and v.shape==(len(images[recipient].embeddings),)}
                dest=out/f'{key}__{recipient}__fields.npz';np.savez_compressed(dest,**arrays)
                record.update(status='VALIDATED',score=score,fields_path=dest.relative_to(ROOT).as_posix(),fields_sha256=digest(dest))
                save(out/'prediction_journal.json',list(prediction_log.values()));guard();return record
            for arm in ARMS:
                menu=CE_MENU if arm=='CE16_NATIVE_ONLY' else SQUARE_MENU
                for held in card['sections']:
                    tune=card['tuning_recipient'][held];inner=sorted(set(card['sections'])-{held,tune});outer=sorted(set(card['sections'])-{held})
                    if not truths[tune].primary_available:raise RuntimeError('Fixed tuner unavailable')
                    options=[]
                    for index,config in enumerate(menu):
                        key,model=fitted(inner,arm,config);packet=predicted(key,model,tune)
                        options.append({'index':index,'config':config,'model_key':key,'tuning':packet})
                    chosen=min(options,key=lambda x:(x['tuning']['score']['squared_error'],x['index']))
                    key,model=fitted(outer,arm,chosen['config']);packet=predicted(key,model,held)
                    rows[held]['arms'][arm]=packet['score']
                    selection_log.append({'held':held,'tune':tune,'inner_fitting':inner,'outer_fitting':outer,'arm':arm,
                        'options':options,'selected_index':chosen['index'],'final_prediction':packet,
                        'deployment_snapshot':next(r['snapshot'] for r in fit_log if r['key']==key)})
                    save(out/'selection_journal.json',selection_log);save(out/'patient_losses.json',rows);guard()
                print(json.dumps({'arm_complete':arm,'fresh_unique_fits':len(fit_log)}),flush=True)
            if len(fit_log)!=252 or len(selection_log)!=56 or len(prediction_log)!=280 or len(preps)!=15:
                raise RuntimeError('Complete finite cache/task accounting mismatch')
            result=evaluate_gate(rows,card['primary_gate']);mem=proc.memory_info()
            result.update(status='COMPLETE',card_sha256=digest(card_path),measurement=measurement,
                requested_patients=card['sections'],fresh_unique_fits=len(fit_log),fresh_task_fit_slots=280,
                fresh_prediction_slots=len(prediction_log),inner_scored_options=224,outer_selections=len(selection_log),
                cached_preparation_groups=len(preps),actual_numerical_calls=counts(),reuse= reuse,
                startup_inclusive_wall_seconds=time.monotonic()-START,startup_inclusive_cpu_seconds=time.process_time()-CPU_START,
                max_sampled_rss_bytes=sampled,windows_peak_working_set_bytes=getattr(mem,'peak_wset',None),
                ncal=0,calibrated_claims=0,real_efficacy=False,untouched_confirmation=False,
                limits='One adaptive HER2ST source, external pathology, unknown encoder overlap/catalog/capture/spatial dependence. Pass is limited development signal, not innovation/fullN3.')
            guard();save(out/'summary.json',result);guard();print(json.dumps(jsonable(result),allow_nan=False),flush=True)
    except Exception as e:
        mem=proc.memory_info()
        save(out/'failure.json',{'status':'UNCERTAIN_COMPUTATION_NOT_EFFICACY','card_sha256':digest(card_path),
            'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'exception_diagnostics':jsonable(getattr(e,'diagnostics',{})),
            'started_unique_fits':len(fit_log),'completed_selections':len(selection_log),'partial_rows':rows,
            'fit_journal':fit_log,'preparation_journal':prep_log,'prediction_journal':list(prediction_log.values()),
            'actual_numerical_calls':counts(),'counter_scope':'Returned prep/model/prediction costs; interrupted STARTED internal work unavailable, not counted as zero scientific completion.',
            'startup_inclusive_wall_seconds':time.monotonic()-START,'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,
            'max_sampled_rss_bytes':sampled,'windows_peak_working_set_bytes':getattr(mem,'peak_wset',None),
            'output_bytes_before_failure_record':sum(p.stat().st_size for p in out.rglob('*') if p.is_file())})
        raise


if __name__=='__main__':run(sys.argv[1])
