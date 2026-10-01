"""One frozen adaptive patient-held-out comparison, with a root evaluator.

No automatic scientific invocation. Separate source locks, image/geometry,
numeric measurement, fitting roles, cached finite menus and signed results.
"""
import time
START=time.monotonic();CPU_START=time.process_time()
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,sys,traceback
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_soft_reference_data import validate_card,load_images,load_truths
from src.m1_her2st_encoder import ROOT,digest

CANDIDATE='SOFT_RESIDUAL'
PRIMARY=('ROW_RESIDUAL','HARD_RESIDUAL','LEARNED_GLOBAL_BIAS',
         'REFERENCE_CONTEXT','DIRECT_SEMANTIC_REPORT','PLAIN_CONTEXT','ZERO')
ARMS=('PLAIN_CONTEXT',CANDIDATE)+PRIMARY[:-2]+('NU_BOUNDED_MEAN_DIAGNOSTIC','Q_BOUNDED_MEAN_ABLATION')


def jsonable(x):
    if isinstance(x,np.generic):return jsonable(x.item())
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):
        return {'nonfinite_unavailable_diagnostic':'NaN' if math.isnan(x) else '+Infinity' if x>0 else '-Infinity'}
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,Path):return x.as_posix()
    return x


def save(path,obj):
    Path(path).write_text(json.dumps(jsonable(obj),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def model_key(fitting,arm,config):
    # Plain context has TWO unique lambda fits, FOUR unchanged scored slots.
    tau=.5 if arm=='PLAIN_CONTEXT' else float(config['tau'])
    payload={'fitting':sorted(fitting),'arm':arm,'tau':tau,'ridge':float(config['ridge'])}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:20],payload


def score_prediction(packet,image,truth):
    """Root report arithmetic; no candidate-supplied losses or evaluation labels."""
    a=image.operator
    direct=packet.get('direct_fraction_report')
    if direct is not None:
        if a is None:raise ValueError('Direct report requires its H&E operator')
        f=float(direct)
        if not np.isfinite(f) or f<sum(a[a<0])-1e-12 or f>sum(a[a>0])+1e-12:
            raise ValueError('Direct prediction violates declared fraction-slope range')
    elif packet.get('field') is not None:
        field=np.asarray(packet.get('field'),float)
        if field.shape!=(len(image.embeddings),) or not np.isfinite(field).all() or np.any(field<0) or np.any(field>1):
            raise ValueError('Finite bounded field on ALL native sites required')
        f=None if a is None else float(a@field)
    elif a is None and packet.get('diagnostics',{}).get('status')=='UNAVAILABLE_IMAGE_OPERATOR':
        f=None
    else:raise ValueError('Numerically missing prediction cannot hide behind missing truth')
    if not truth.primary_available:
        return {'available':False,'reason':'data_defined_primary_unavailable','prediction_available':a is not None,
                'native_field_available':packet.get('field') is not None}
    if a is None or f is None:raise ValueError('Available truth requires its H&E operator/prediction')
    need=a!=0
    if not np.isfinite(truth.fraction[need]).all():raise ValueError('Available report has missing needed truth')
    observed=float(a[need]@truth.fraction[need])
    prediction=5000*f;observed=5000*observed
    return {'available':True,'predicted_gradient':prediction,'observed_gradient':observed,
            'squared_error':float((prediction-observed)**2),'prediction_available':True}


def evaluate_gate(rows,gate):
    """Data-defined common patient set; every required rival must be complete."""
    subjects=[p for p,r in rows.items() if r['data_available']]
    if len(subjects)<gate['minimum_available_patients']:
        return {'decision':'NOT_EVALUATED_MEASUREMENT','patients':subjects,'passed':False}
    missing=[(p,a) for p in subjects for a in (CANDIDATE,)+PRIMARY
             if a not in rows[p]['arms'] or not rows[p]['arms'][a].get('available')]
    if missing:
        return {'decision':'UNCERTAIN_COMPUTATION_NOT_EFFICACY','patients':subjects,'missing_primary_slots':missing,'passed':False}
    candidate=np.array([rows[p]['arms'][CANDIDATE]['squared_error'] for p in subjects])
    contrasts={}
    for arm in PRIMARY:
        competitor=np.array([rows[p]['arms'][arm]['squared_error'] for p in subjects])
        delta=candidate-competitor
        base=float(competitor.mean());gain=(base-float(candidate.mean()))/base if base>0 else None
        wins=int((delta<0).sum());needed=math.ceil(gate['minimum_win_fraction']*len(subjects))
        ok=(base>0 and float(candidate.mean())<base and
            float(candidate.mean())<=(1-gate['minimum_relative_mse_gain'])*base and wins>=needed)
        contrasts[arm]={'candidate_minus_rival_patient_losses':delta.tolist(),
            'mean_difference':float(delta.mean()),'candidate_mse':float(candidate.mean()),
            'rival_mse':base,'relative_mse_gain':gain,'strict_wins':wins,'required_wins':needed,'passed':bool(ok)}
    passed=all(x['passed'] for x in contrasts.values())
    return {'decision':'ADAPTIVE_ONE_SOURCE_SIGNAL' if passed else 'STOP_ABSORBED_ADAPTIVE',
            'passed':passed,'patients':subjects,'comparisons':contrasts,
            'inference':'Finite adaptive one-source patient-equal development; no p-value/calibration/confirmation/general superiority.'}


def _snapshot(path,model,snapshot_fn):
    snap=snapshot_fn(model);arrays={};metadata={}
    for k,v in snap.items():
        if isinstance(v,np.ndarray):
            if v.dtype.kind in 'biufc' and not np.isfinite(v).all():raise ValueError('Nonfinite deployment snapshot:'+k)
            if v.dtype.kind not in 'biufcUS':raise ValueError('Object/nonstandard deployment snapshot:'+k)
            arrays[k]=v
        elif k=='kappa' and np.isposinf(v):metadata[k]='Infinity: equality-column control'
        else:metadata[k]=v
    np.savez_compressed(path,**arrays)
    return {'path':Path(path).relative_to(ROOT).as_posix(),'sha256':digest(path),'metadata':jsonable(metadata)}


def run(card_arg):
    from src.m1_soft_reference_learner import prepare_fold,fit_arm,predict_arm,model_snapshot
    card_path,card=validate_card(card_arg)
    if tuple(card['arms'])!=ARMS or tuple(card['primary_rivals'])!=PRIMARY:
        raise ValueError('Exact accepted candidate/comparator menu required')
    if card['tuning_recipient']!={p:('B1' if p=='A1' else 'A1') for p in card['sections']}:
        raise ValueError('Prospective known-available patient roles changed')
    menu=card['configurations']
    if menu!=[{'tau':.5,'ridge':.01},{'tau':.5,'ridge':1.},{'tau':2.,'ridge':.01},{'tau':2.,'ridge':1.}]:
        raise ValueError('Finite common configuration opportunities changed')
    out=ROOT/card['output_dir'];out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'card_sha256':digest(card_path),'started_utc':datetime.now(timezone.utc).isoformat()},f)
    proc=psutil.Process();sampled=0;fit_log=[];selection_log=[];rows={};prep_cache={};model_cache={};pred_cache={}
    def counts():
        result={}
        for source in [p.counters for p in prep_cache.values()]+[p['diagnostics'].get('counters',{}) for p in pred_cache.values()]:
            for k,v in source.items():result[k]=result.get(k,0)+int(v)
        return result
    def guard():
        nonlocal sampled
        mem=proc.memory_info();sampled=max(sampled,mem.rss);peak=getattr(mem,'peak_wset',None)
        if (time.monotonic()-START>card['wall_cap_seconds'] or time.process_time()-CPU_START>card['cpu_cap_seconds'] or
            (peak if peak is not None else sampled)>card['memory_cap_bytes']):raise RuntimeError('Real-comparison resource cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>card['output_cap_bytes']:raise RuntimeError('Real-comparison output cap exceeded')
        if len(fit_log)>card['unique_supervised_fit_cap']:raise RuntimeError('Supervised fit cap exceeded')
        actual=counts()
        for k,cap in card['numerical_call_caps'].items():
            if actual.get(k,0)>cap:raise RuntimeError('Numerical call cap exceeded:'+k)
    try:
        with threadpool_limits(limits=1):
            guard();images,geometry,operators=load_images(card);guard()
            truths,measurement=load_truths(card_path,card,geometry,operators)
            save(out/'measurement.json',measurement);guard()
            valid_patients=[p for p in card['sections'] if truths[p].primary_available]
            if len(valid_patients)<card['primary_gate']['minimum_available_patients']:
                mem=proc.memory_info()
                save(out/'summary.json',{'status':'COMPLETE_ZERO_MODEL_SUPPORT_STOP','decision':'NOT_EVALUATED_MEASUREMENT',
                    'card_sha256':digest(card_path),'available_patients':valid_patients,'measurement':measurement,
                    'supervised_fits':0,'real_efficacy':False,'actual_numerical_calls':counts(),
                    'startup_inclusive_wall_seconds':time.monotonic()-START,
                    'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,
                    'max_sampled_rss_bytes':sampled,'windows_peak_working_set_bytes':getattr(mem,'peak_wset',None),
                    'ncal':0,'untouched_confirmation':False})
                guard()
                return
            for held in card['sections']:
                available=truths[held].primary_available
                zero={'available':False,'prediction_available':images[held].operator is not None,'reason':'data_defined_primary_unavailable'}
                if available:
                    need=images[held].operator!=0
                    beta=5000*float(images[held].operator[need]@truths[held].fraction[need])
                    zero={'available':True,'prediction_available':True,'predicted_gradient':0.,'observed_gradient':beta,'squared_error':beta**2}
                rows[held]={'data_available':available,'arms':{'ZERO':zero}}
            save(out/'patient_losses.json',rows)
            def fitted(fitting,arm,config):
                key,signature=model_key(fitting,arm,config)
                if key in model_cache:return key,model_cache[key]
                group=tuple(sorted(fitting))
                if group not in prep_cache:
                    guard();prep_cache[group]=prepare_fold({p:images[p] for p in group},{p:truths[p] for p in group});guard()
                fit_log.append({'key':key,'signature':signature,'status':'STARTED'})
                save(out/'fit_journal.json',fit_log)
                guard();model=fit_arm(prep_cache[group],arm,signature['tau'],signature['ridge'])
                record=fit_log[-1];record.update(status=model.status,counters=jsonable(model.counters),
                    diagnostics=jsonable(model.diagnostics))
                # A returned attempt is charged and recorded before any guard
                # can interrupt it, including an unselected failed strong arm.
                save(out/'fit_journal.json',fit_log);guard()
                if not model.accepted:raise RuntimeError('Required finite learner failed:'+arm+':'+model.status)
                model_cache[key]=model
                return key,model
            def predicted(key,model,recipient):
                cachekey=(key,recipient)
                if cachekey in pred_cache:return pred_cache[cachekey]
                record={'model_key':key,'recipient':recipient,'status':'STARTED',
                    'diagnostics':{'counters':{}}}
                pred_cache[cachekey]=record
                save(out/'prediction_journal.json',list(pred_cache.values()))
                guard();packet=predict_arm(model,images[recipient])
                record.update(status='RETURNED_PENDING_VALIDATION',
                    diagnostics=jsonable(packet.get('diagnostics',{})))
                # Keep fresh calls even when the returned field is unavailable.
                save(out/'prediction_journal.json',list(pred_cache.values()));guard()
                if (packet.get('field') is None and packet.get('direct_fraction_report') is None and
                    not (model.arm=='DIRECT_SEMANTIC_REPORT' and images[recipient].operator is None and
                         packet.get('diagnostics',{}).get('status')=='UNAVAILABLE_IMAGE_OPERATOR')):
                    raise RuntimeError('Required prediction unavailable:'+recipient+':'+model.status)
                # Raw native fields/parameters remain local NPZ; no raw RNA saved.
                arrays={k:v for k,v in packet.items() if isinstance(v,np.ndarray) and v.shape==(len(images[recipient].embeddings),)}
                dest=out/f'{key}__{recipient}__fields.npz';np.savez_compressed(dest,**arrays)
                score=score_prediction(packet,images[recipient],truths[recipient])
                record.update(status='VALIDATED',score=score,
                    fields_path=dest.relative_to(ROOT).as_posix(),fields_sha256=digest(dest))
                save(out/'prediction_journal.json',list(pred_cache.values()));guard()
                return pred_cache[cachekey]
            # Finish pure-context diagnostics for all eight roles first. A later
            # bank failure preserves those plus the no-fit ZERO; never a win.
            for arm in ARMS:
                for held in card['sections']:
                    tune=card['tuning_recipient'][held]
                    inner=sorted(set(card['sections'])-{held,tune});outer=sorted(set(card['sections'])-{held})
                    if not truths[tune].primary_available:raise RuntimeError('Frozen tuning recipient unavailable')
                    options=[]
                    for index,config in enumerate(menu):
                        key,model=fitted(inner,arm,config);packet=predicted(key,model,tune)
                        options.append({'index':index,'config':config,'model_key':key,'tuning':packet})
                    chosen=min(options,key=lambda x:(x['tuning']['score']['squared_error'],x['index']))
                    key,model=fitted(outer,arm,chosen['config']);packet=predicted(key,model,held)
                    rows[held]['arms'][arm]=packet['score']
                    dest=out/f'{key}__deployment.npz'
                    snapshot=_snapshot(dest,model,model_snapshot)
                    selection_log.append({'held':held,'tune':tune,'inner_fitting':inner,'outer_fitting':outer,
                        'arm':arm,'options':options,'selected_index':chosen['index'],
                        'final_prediction':packet,'deployment_snapshot':snapshot})
                    save(out/'selection_journal.json',selection_log);save(out/'patient_losses.json',rows);guard()
                save(out/'patient_losses.json',rows)
                print(json.dumps({'arm_complete':arm,'actual_unique_supervised_fits':len(fit_log)}),flush=True)
            result=evaluate_gate(rows,card['primary_gate']);mem=proc.memory_info()
            result.update(status='COMPLETE',card_sha256=digest(card_path),measurement=measurement,
                requested_patients=card['sections'],actual_unique_supervised_fits=len(fit_log),
                task_scoped_fit_cap=card['task_scoped_fit_cap'],opportunity_slot_cap=card['opportunity_slot_cap'],
                cached_preparation_groups=len(prep_cache),startup_inclusive_wall_seconds=time.monotonic()-START,
                actual_numerical_calls=counts(),
                startup_inclusive_cpu_seconds=time.process_time()-CPU_START,max_sampled_rss_bytes=sampled,
                windows_peak_working_set_bytes=getattr(mem,'peak_wset',None),ncal=0,calibrated_claims=0,
                real_efficacy=False,untouched_confirmation=False,
                limits='Adaptive one-source finite development, external pathology, unknown pretraining overlap/catalog/capture/spatial dependence. A pass is pilot entry only.')
            guard();save(out/'summary.json',result);guard();print(json.dumps(jsonable(result),allow_nan=False),flush=True)
    except Exception as e:
        mem=proc.memory_info()
        save(out/'failure.json',{'status':'UNCERTAIN_COMPUTATION_NOT_EFFICACY','card_sha256':digest(card_path),
            'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),
            'started_unique_supervised_fits':len(fit_log),'completed_selections':len(selection_log),'partial_rows':rows,
            'fit_journal':fit_log,'prediction_journal':list(pred_cache.values()),
            'actual_numerical_calls':counts(),
            'counter_scope':'Prepared training work and returned deployment packets; a STARTED packet interrupted before return has unavailable internal counters.',
            'startup_inclusive_wall_seconds':time.monotonic()-START,
            'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,
            'max_sampled_rss_bytes':sampled,'windows_peak_working_set_bytes':getattr(mem,'peak_wset',None),
            'output_bytes_before_failure_record':sum(p.stat().st_size for p in out.rglob('*') if p.is_file())})
        raise


if __name__=='__main__':run(sys.argv[1])
