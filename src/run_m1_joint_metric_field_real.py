"""Root-owned NEW finite joint-metric comparison; no automatic invocation.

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
from src.m1_joint_metric_field_data import (validate_card,cached_records,verify_measurement,
    load_images,load_truths,ARMS,FULL_ARMS,JOINT_ARMS,CONTROL_ARMS,QUERY_ARMS,OLD_PRIMARY,PRIMARY,menu_for,FUTILITY)
from src.m1_her2st_encoder import ROOT,digest
from src.run_m1_soft_reference_real import jsonable,save,_snapshot
CANDIDATE=ARMS[0]


def model_key(fitting,arm,config):
    signature={'fitting':sorted(fitting),'arm':arm,'alpha':float(config['alpha']),
               'configuration':dict(config)}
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
    raw=packet.get('raw_field')
    if raw is not None:
        raw=np.asarray(raw,float)
        if field is None or raw.shape!=field.shape or not np.isfinite(raw).all():
            raise ValueError('Invalid raw unrestricted diagnostic')
        if not np.array_equal(field,np.clip(raw,0,1)):
            raise ValueError('Raw/clipped must derive from same fitted field')
    if not truth.primary_available:
        return {'available':False,'reason':'data_defined_primary_unavailable',
                'prediction_available':a is not None,'native_field_available':field is not None}
    S=image.anchored_tumor & image.count_present
    if a is None or f is None or not truth.valid_native[S].all() or not np.isfinite(truth.fraction[S]).all():
        raise ValueError('Complete fixed S must be valid, including zero-a rows')
    obs=5000*float(a[S]@truth.fraction[S]);pred=5000*f
    result={'available':True,'prediction_available':True,'predicted_gradient':pred,
            'observed_gradient':obs,'squared_error':float((pred-obs)**2)}
    if raw is not None:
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
            'inference':'Finite adaptive one-source development, known treatment transfer. No p-value, calibration, confirmation or comprehensive benchmark superiority.'}


def partial_futility(rows,gate,contract=FUTILITY):
    valid=contract['valid_patients'];rival=contract['fixed_rival']
    if [p for p in rows if rows[p]['data_available']]!=valid:
        raise ValueError('Prospective common valid patient set changed')
    base=[rows[p]['arms'][rival]['squared_error'] for p in valid]
    if not np.isfinite(base).all() or min(base)<0:raise ValueError('Invalid fixed floor losses')
    observed=[p for p in valid if rows[p]['arms'].get(CANDIDATE,{}).get('available')]
    loss=[rows[p]['arms'][CANDIDATE]['squared_error'] for p in observed]
    if not np.isfinite(loss).all() or (loss and min(loss)<0):raise ValueError('Invalid candidate losses')
    lower=math.fsum(loss)/len(valid);floor=math.fsum(base)/len(valid)
    threshold=(1-gate['minimum_relative_mse_gain'])*floor
    wins=sum(rows[p]['arms'][CANDIDATE]['squared_error']<rows[p]['arms'][rival]['squared_error'] for p in observed)
    remaining=len(valid)-len(observed);needed=math.ceil(gate['minimum_win_fraction']*len(valid))
    reasons=[]
    if lower>threshold+contract['conservative_mse_buffer']:reasons.append('Nonnegative remaining losses cannot reach fixed ROW MSE gate')
    if wins+remaining<needed:reasons.append('Maximum possible strict ROW wins below required count')
    return {'stop':bool(reasons),'reasons':reasons,'observed_valid_patients':observed,'unprocessed_valid_patients':[p for p in valid if p not in observed],
            'nonnegative_full_mse_lowerbound':lower,'fixed_ROW_mse':floor,'threshold':threshold,
            'conservative_buffer':contract['conservative_mse_buffer'],'strict_wins_so_far':wins,'maximum_strict_wins':wins+remaining,'required_wins':needed,
            'uncomputed_rivals':'UNKNOWN; this is one mandatory-floor necessary gate, not full comparison',
            'numerical_failure_priority':True}


def run(card_arg):
    from src import m1_joint_metric_field as full
    from src import m1_joint_metric_controls as controls
    from src import m1_query_risk_affine as query
    from src import m1_bounded_partition_learner_v2 as bounded
    card_path,card=validate_card(card_arg)
    out=ROOT/card['output_dir'];out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'card_sha256':digest(card_path),'started_utc':datetime.now(timezone.utc).isoformat()},f)
    proc=psutil.Process();sampled=0;fit_log=[];selection_log=[];prediction_log={};rows={};preps={};models={};prep_log={}
    def counts():
        result={}
        # QUERY models return preparation deltas; immutable BND models return
        # fit-local work only, while partition costs stay in live prep counters.
        sources=[]
        for record in prep_log.values():
            prepkey=(record['family'],tuple(record['fitting']))
            cost=(preps[prepkey].counters if record['family'] in ('bounded','full') and prepkey in preps
                  else record.get('charged_counters',{}))
            sources.append((record['family'],cost))
        sources += [(r['family'],r.get('counters',{})) for r in fit_log]
        sources += [(r['family'],r.get('diagnostics',{}).get('counters',{})) for r in prediction_log.values()]
        for family,source in sources:
            for k,v in source.items():
                name=family+'_'+k
                result[name]=result.get(name,0)+int(v)
        return result
    def guard():
        nonlocal sampled
        mem=proc.memory_info();sampled=max(sampled,mem.rss);peak=getattr(mem,'peak_wset',sampled)
        if time.monotonic()-START>card['wall_cap_seconds'] or time.process_time()-CPU_START>card['cpu_cap_seconds'] or peak>card['memory_cap_bytes']:
            raise RuntimeError('New joint-metric comparison resource cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>card['output_cap_bytes']:
            raise RuntimeError('New joint-metric comparison output cap exceeded')
        if (len(fit_log)>card['unique_supervised_fit_cap'] or len(prep_log)>card['preparation_group_cap'] or
            len(prediction_log)>card['task_scoped_fit_cap'] or len(selection_log)>card['outer_selection_cap']):
            raise RuntimeError('New fit/preparation/prediction/selection cap exceeded')
        for k,cap in card['numerical_call_caps'].items():
            if counts().get(k,0)>cap:raise RuntimeError('Numerical cap exceeded:'+k)
    def finish(status,result):
        guard();mem=proc.memory_info()
        result.update(status=status,card_sha256=digest(card_path),requested_patients=card['sections'],
            fresh_unique_fits=len(fit_log),fresh_prediction_slots=len(prediction_log),
            inner_scored_options=sum(len(s['options']) for s in selection_log),outer_selections=len(selection_log),
            cached_preparation_groups=len(preps),actual_numerical_calls=counts(),
            startup_inclusive_wall_seconds=time.monotonic()-START,startup_inclusive_cpu_seconds=time.process_time()-CPU_START,
            max_sampled_rss_bytes=sampled,windows_peak_working_set_bytes=getattr(mem,'peak_wset',None),
            ncal=0,calibrated_claims=0,real_efficacy=False,untouched_confirmation=False,
            limits='One adaptive HER2ST source; external pathology and unknown encoder overlap/capture/dependence. No innovation/fullN3 claim; uncomputed slots remain unknown.')
        save(out/'summary.json',result);guard();print(json.dumps(jsonable(result),allow_nan=False),flush=True)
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
                   'runtime_comparison':'Historical and fresh resources separate; old7 only, no partial QR numerical cache reuse.'}
            save(out/'reuse.json',reuse);save(out/'patient_losses.json',rows)
            valid=[p for p,r in rows.items() if r['data_available']]
            if len(valid)<card['primary_gate']['minimum_available_patients']:
                save(out/'summary.json',{'status':'COMPLETE_ZERO_MODEL_SUPPORT_STOP','decision':'NOT_EVALUATED_MEASUREMENT',
                    'card_sha256':digest(card_path),'available_patients':valid,'fresh_unique_fits':0,'reuse':reuse,
                    'ncal':0,'untouched_confirmation':False});return
            def prepared(fitting,family):
                group=tuple(sorted(fitting));prepkey=(family,group);logkey=str(prepkey)
                if prepkey in preps:return preps[prepkey]
                prep_log[logkey]={'fitting':list(group),'family':family,'status':'STARTED','charged_counters':{}}
                save(out/'preparation_journal.json',prep_log);guard()
                module=full if family=='full' else query if family=='query' else bounded
                try:
                    prep=module.prepare_fitting_group({p:images[p] for p in group},{p:truths[p] for p in group}) if family in ('query','full') else module.prepare_fold({p:images[p] for p in group},{p:truths[p] for p in group})
                    if family=='query':prep_log[logkey]['alias']=query.alias_report(prep)
                except Exception as exc:
                    prep_log[logkey].update(status='FAILED',charged_counters=jsonable(getattr(exc,'diagnostics',{}).get('counters',{})),
                        details=jsonable(getattr(exc,'diagnostics',{})),internal_count_status='Returned exception diagnostics; absent interrupted internals unavailable')
                    save(out/'preparation_journal.json',prep_log);raise
                preps[prepkey]=prep
                prep_log[logkey].update(status='RETURNED',charged_counters=jsonable(dict(prep.counters)))
                save(out/'preparation_journal.json',prep_log);guard();return prep
            # All fifteen lawful F sets are checked before any supervised fit.
            groups=set()
            for held in card['sections']:
                tune=card['tuning_recipient'][held]
                groups.add(tuple(sorted(set(card['sections'])-{held,tune})))
                groups.add(tuple(sorted(set(card['sections'])-{held})))
            if len(groups)!=15:raise RuntimeError('Fitting-role group identity changed')
            full_entries={}
            for j,group in enumerate(sorted(groups)):
                prep=prepared(group,'full')
                dest=out/f'full_feature_entry_{j:02d}.npz'
                # Complete projected report vectors retained, not scalar-only flags.
                np.savez_compressed(dest,local_mean=prep.local_mean,local_rms=prep.local_rms,
                    local_mask=prep.local_mask,projected_reports=prep.A@prep.U_valid,
                    native_weights=prep.native_weights)
                full_entries[str(group)]={'fitting':list(group),'D':int(prep.D),'sigma':float(prep.sigma),
                    'c_F':float(prep.c_F),'path':dest.relative_to(ROOT).as_posix(),'sha256':digest(dest)}
                guard()
            save(out/'full_feature_entry.json',{'groups':full_entries,'before_first_supervised_fit':len(fit_log)==0,
                'claim':'F-only full-column mask/units/projected operators; no novelty or efficacy claim'})
            def fitted(fitting,arm,config):
                key,signature=model_key(fitting,arm,config)
                if key in models:
                    if next(r['signature'] for r in fit_log if r['key']==key)!=signature:
                        raise ValueError('Truncated model key collision, semantic reuse rejected')
                    return key,models[key]
                family='full' if arm in FULL_ARMS else 'query' if arm in QUERY_ARMS else 'bounded'
                prep=prepared(fitting,family);module=(full if arm in JOINT_ARMS else controls) if family=='full' else query if family=='query' else bounded
                record={'key':key,'signature':signature,'family':family,'status':'STARTED','counters':{}}
                fit_log.append(record);save(out/'fit_journal.json',fit_log);guard()
                try:
                    model=module.fit_arm(prep,arm,config['alpha']) if family=='full' else module.fit_arm(prep,arm,config['alpha'],config['component_weight'] if family=='query' else config['penalty'])
                except Exception as exc:
                    if family in ('bounded','full'):
                        prep_log[str((family,tuple(sorted(fitting))))]['charged_counters']=jsonable(dict(prep.counters))
                        save(out/'preparation_journal.json',prep_log)
                    record.update(status='FAILED_EXCEPTION',counters=jsonable(getattr(exc,'diagnostics',{}).get('counters',{})),
                        diagnostics=jsonable(getattr(exc,'diagnostics',{})))
                    save(out/'fit_journal.json',fit_log);raise
                if family in ('bounded','full'):
                    prep_log[str((family,tuple(sorted(fitting))))]['charged_counters']=jsonable(dict(prep.counters))
                    save(out/'preparation_journal.json',prep_log)
                record.update(status=model.status,counters=jsonable(model.counters),diagnostics=jsonable(model.diagnostics))
                save(out/'fit_journal.json',fit_log);guard()
                if not model.accepted:raise RuntimeError('Required option failed:'+arm+':'+model.status)
                dest=out/f'{key}__model.npz';record['snapshot']=_snapshot(dest,model,module.model_snapshot)
                save(out/'fit_journal.json',fit_log);models[key]=model;guard();return key,model
            def predicted(key,model,recipient):
                cachekey=(key,recipient)
                if cachekey in prediction_log:return prediction_log[cachekey]
                family='full' if model.arm in FULL_ARMS else 'query' if model.arm in QUERY_ARMS else 'bounded'
                module=(full if model.arm in JOINT_ARMS else controls) if family=='full' else query if family=='query' else bounded
                record={'model_key':key,'recipient':recipient,'family':family,'status':'STARTED','diagnostics':{'counters':{}}}
                prediction_log[cachekey]=record;save(out/'prediction_journal.json',list(prediction_log.values()));guard()
                try:
                    packet=module.predict_arm(model,images[recipient])
                except Exception as exc:
                    record.update(status='FAILED_EXCEPTION',diagnostics=jsonable(getattr(exc,'diagnostics',{})))
                    save(out/'prediction_journal.json',list(prediction_log.values()));raise
                record.update(status='RETURNED_PENDING_VALIDATION',diagnostics=jsonable(packet.get('diagnostics',{})))
                save(out/'prediction_journal.json',list(prediction_log.values()));guard()
                score=score_prediction(packet,images[recipient],truths[recipient])
                arrays={k:v for k,v in packet.items() if isinstance(v,np.ndarray) and v.shape==(len(images[recipient].embeddings),)}
                dest=out/f'{key}__{recipient}__fields.npz';np.savez_compressed(dest,**arrays)
                record.update(status='VALIDATED',score=score,fields_path=dest.relative_to(ROOT).as_posix(),fields_sha256=digest(dest))
                save(out/'prediction_journal.json',list(prediction_log.values()));guard();return record
            for arm in ARMS:
                menu=menu_for(arm)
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
                    if arm==CANDIDATE:
                        stop=partial_futility(rows,card['primary_gate'],card['futility'])
                        save(out/'futility_journal.json',stop)
                        if stop['stop']:
                            finish('STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE',{'decision':'STOP_NECESSARY_GATE_FUTILITY',
                                'futility':stop,'patients':valid,'uncomputed_rivals':list(PRIMARY),
                                'efficacy_evaluated':False});return
                print(json.dumps({'arm_complete':arm,'fresh_unique_fits':len(fit_log)}),flush=True)
            if len(fit_log)!=864 or len(selection_log)!=192 or len(prediction_log)!=960 or len(preps)!=45:
                raise RuntimeError('Complete finite cache/task accounting mismatch')
            finish('COMPLETE',evaluate_gate(rows,card['primary_gate']))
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
