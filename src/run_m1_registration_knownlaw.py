"""One root-frozen artificial registration card; never reads real RNA."""
import time
START=time.monotonic();CPU_START=time.process_time()
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,hashlib,sys,traceback
from pathlib import Path
import numpy as np
import psutil
import torch
from src.m1_registration import RegistrationField,frozen_configs
from src.m1_registration_direct import DirectReports
from src import m1_registration_evaluator as ev

ROOT=Path(__file__).resolve().parents[1]
ARMS=('joint','site_mixture','expected_log','mean_field','pooled_feature','native','MAP','flex_context','direct_reports')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def pooled_bank(x,rho):
    mean=np.einsum('pk,pknd->pnd',rho,x)
    return np.repeat(mean[:,None,:,:],x.shape[1],axis=1)
def configs(arm):
    if arm=='direct_reports':return [{'ridge':v} for v in (.001,.01,.1,1.)]
    return list(frozen_configs('flex_context' if arm=='flex_context' else 'shared'))
def fit_arm(arm,config,view):
    if arm=='direct_reports':return DirectReports(config['ridge']).fit(view['features'],view['prior'],view['operators'],view['counts'],view['totals'])
    mode='mean_field' if arm=='flex_context' else ('native' if arm=='pooled_feature' else arm)
    model=RegistrationField(view['features'].shape[3],view['features'].shape[1],mode=mode,center_index=2,**config)
    x=pooled_bank(view['features'],view['prior']) if arm=='pooled_feature' else view['features']
    return model.fit(x,view['prior'],view['counts'],view['totals'],max_iter=80)
def predict_arm(arm,model,view,operators):
    if arm=='direct_reports':
        result=model.predict(view['features'],view['prior'],operators)
        if result.shape!=operators.shape[:2] or not np.isfinite(result).all():raise RuntimeError('Invalid direct report output')
        return result,None
    x=pooled_bank(view['features'],view['prior']) if arm=='pooled_feature' else view['features']
    field=model.predict(x,view['prior'])
    if field.shape!=(len(x),x.shape[2]) or not np.isfinite(field).all() or np.any(field<0) or np.any(field>1):raise RuntimeError('Invalid bounded native field')
    return np.einsum('pqn,pn->pq',operators,field),field
def primary_gate(losses,seed,draws=2000):
    candidate=np.asarray(losses['joint']); rivals=[a for a in ARMS if a!='joint']
    if candidate.ndim!=2 or candidate.shape[1]!=2:raise ValueError('Patient/query loss matrix required')
    rng=np.random.default_rng(seed);indices=rng.integers(0,len(candidate),(draws,len(candidate)))
    contrasts={};better=True;upper_negative=True;k=len(rivals)*2
    for arm in rivals:
        d=candidate-np.asarray(losses[arm]);bs=d[indices].mean(1)
        lo,hi=np.quantile(bs,[.05/(2*k),1-.05/(2*k)],axis=0)
        mean=d.mean(0);better=better and bool(np.all(mean<0));upper_negative=upper_negative and bool(np.all(hi<0))
        contrasts[arm]={'candidate_minus_control_mean':mean.tolist(),'descriptive_familywise_percentile_lower':lo.tolist(),'descriptive_familywise_percentile_upper':hi.tolist(),'patient_wins_by_query':(d<0).sum(0).tolist()}
    result='STOP_ARTIFICIAL_STRONG_CONTROL_ABSORPTION' if not better else ('ARTIFICIAL_SIGNAL' if upper_negative else 'UNCERTAIN_ARTIFICIAL')
    return {'decision':result,'contrasts':contrasts,'method':'2000 paired-patient bootstrap, Bonferroni percentile tails over16 differences; descriptive only','seed':seed,'all_supportive_means_strictly_better':better}

def main(card_argument):
    path=ROOT/card_argument;card=json.loads(path.read_text(encoding='utf-8-sig'))
    for rel,h in card['source_locks'].items():
        if sha(ROOT/rel)!=h:raise RuntimeError('Source lock mismatch:'+rel)
    if tuple(card['arms'])!=ARMS or card['max_fits']!=153:raise RuntimeError('Frozen arm/fit contract mismatch')
    out=path.parent/'run01';out.mkdir(exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:json.dump({'card_sha256':sha(path),'attempt':1,'new_real_RNA':False,'started_unix':time.time()},f,indent=2)
    proc=psutil.Process();sampled=proc.memory_info().rss;completed=0;tables={};journal=[];artifacts={}
    torch.set_num_threads(1)
    def guard():
        nonlocal sampled
        sampled=max(sampled,proc.memory_info().rss)
        if time.monotonic()-START>card['wall_cap_seconds'] or time.process_time()-CPU_START>card['cpu_cap_seconds'] or sampled>card['memory_cap_bytes']:raise RuntimeError('Resource cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>card['output_cap_bytes']:raise RuntimeError('Output cap exceeded')
    def evaluate_regime(regime,fresh=False,fixed_configs=None):
        nonlocal completed
        cfg=ev.EvaluatorConfig(12,0 if fresh else 6,24,32)
        packet=ev.generate_packet(regime,seed=card['seeds'][regime],config=cfg,fresh_main_signal=fresh)
        np.savez_compressed(out/(regime+'__packet.npz'),**{k:v for k,v in packet.items() if isinstance(v,np.ndarray)})
        fit=ev.supervision_view(packet,'fit');tune=None if fresh else ev.supervision_view(packet,'tune')
        selections={};models={};tuning={}
        for arm in ARMS:
            options=[fixed_configs[arm]] if fresh else configs(arm);best=None;tuning[arm]=[]
            for index,option in enumerate(options):
                guard();model=fit_arm(arm,option,fit);completed+=1
                if completed>card['max_fits']:raise RuntimeError('Fit count exceeded')
                if fresh:score=0.
                else:
                    pred,_=predict_arm(arm,model,tune,tune['operators'])
                    truth=np.einsum('pqn,pn->pq',tune['operators'],tune['counts']/tune['totals']);score=float(np.mean((pred-truth)**2))
                stat=model.fit_stats if isinstance(model,RegistrationField) else {'statistical_solve':'fit-only scaled ridge'}
                tuning[arm].append({'config':option,'score':score,'optimizer':stat})
                journal.append({'regime':regime,'arm':arm,'config_index':index,'completed_fit':completed})
                save(out/'fit_journal.json',journal);guard()
                if best is None or score<best[0]:best=(score,option,model)
            selections[arm]=best[1];models[arm]=best[2]
        # All fit/tune selections and model snapshots precede test target scoring.
        save(out/(regime+'__selection.json'),{'configs':selections,'tuning':tuning,'test_scored':False})
        for arm,model in models.items():
            if isinstance(model,RegistrationField):torch.save({'state':model.state_dict(),'config':selections[arm],'mode':model.mode,'field_type':model.field_type,'n_features':model.n_features,'n_shifts':model.n_shifts,'center_index':2},out/(regime+'__'+arm+'.pt'))
            else:np.savez_compressed(out/(regime+'__'+arm+'.npz'),coef=model.coef,mean=model.mean,scale=model.scale,q=model.q,ridge=model.ridge)
        view=ev.deployment_view(packet,'test');mask=packet['roles']=='test';operators=packet['operators'][mask]
        truth=np.einsum('pqn,pn->pq',operators,packet['counts'][mask]/packet['totals'][mask]);latent=np.einsum('pqn,pn->pq',operators,packet['truth_mean'][mask]);oracle=np.einsum('pqn,pn->pq',operators,packet['oracle_priorfield'][mask])
        data={'observed_reports':truth,'latent_reports':latent,'oracle_reports':oracle,'patient_ids':packet['patient_ids'][mask]};losses={};results={}
        for arm,model in models.items():
            pred,field=predict_arm(arm,model,view,operators);observed=(pred-truth)**2;losses[arm]=observed
            data[arm+'__predicted_reports']=pred;data[arm+'__observed_losses']=observed
            if field is not None:data[arm+'__native_field']=field
            results[arm]={'primary_observed_mse_by_query':observed.mean(0).tolist(),'secondary_latent_mse_by_query':((pred-latent)**2).mean(0).tolist(),'selected_config':selections[arm]}
        np.savez_compressed(out/(regime+'__predictions.npz'),**data)
        result={'arms':results,'secondary_oracle_observed_mse_by_query':((oracle-truth)**2).mean(0).tolist(),'primary_gate':primary_gate(losses,card['fresh_bootstrap_seed'] if fresh else card['bootstrap_seed']),'pseudo_patient_test_count':len(view['patient_ids']),'selected_configs':selections}
        guard();print(json.dumps({'regime':regime,'fits':completed,'supportive_gate_only_if_applicable':result['primary_gate']['decision']}),flush=True)
        return result
    try:
        for regime in ev.MAIN_REGIMES:tables[regime]=evaluate_regime(regime)
        gate=tables['shared_shift_piecewise']['primary_gate']['decision']
        if gate=='ARTIFICIAL_SIGNAL':tables[ev.FRESH_REGIME]=evaluate_regime(ev.FRESH_REGIME,True,tables['shared_shift_piecewise']['selected_configs'])
        final=gate if ev.FRESH_REGIME not in tables else ('ARTIFICIAL_SIGNAL_WITH_FRESH_CHECK' if tables[ev.FRESH_REGIME]['primary_gate']['decision']=='ARTIFICIAL_SIGNAL' else 'ARTIFICIAL_MAIN_SIGNAL_FRESH_NOT_PASSED')
        guard()
        for p in out.iterdir():
            if p.is_file():artifacts[p.name]={'bytes':p.stat().st_size,'sha256':sha(p)}
        summary={'status':'COMPLETE','decision':final,'completed_fits':completed,'main_fits':144,'fresh_released':ev.FRESH_REGIME in tables,'regimes':tables,'card_sha256':sha(path),'artifacts':artifacts,'startup_inclusive_wall_seconds':time.monotonic()-START,'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,'max_sampled_rss_bytes':sampled,'memory_note':'sampled at run/fit boundaries; not continuous peak','real_patients':0,'new_real_RNA_reads':0,'ncal':0,'calibrated_claims':0,'real_efficacy':False}
        save(out/'summary.json',summary);guard();print(json.dumps({'decision':final,'fits':completed,'wall':summary['startup_inclusive_wall_seconds'],'cpu':summary['startup_inclusive_cpu_seconds']}),flush=True)
    except Exception as e:
        save(out/'failure.json',{'status':'UNCERTAIN_COMPUTATION_NOT_EFFICACY','type':type(e).__name__,'message':str(e),'completed_fits':completed,'regimes_completed':list(tables),'startup_inclusive_wall_seconds':time.monotonic()-START,'startup_inclusive_cpu_seconds':time.process_time()-CPU_START,'max_sampled_rss_bytes':sampled,'traceback':traceback.format_exc()});raise

if __name__=='__main__':main(sys.argv[1])
