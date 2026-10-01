"""One bounded synthetic resource fixture; no real data readers or efficacy claim."""
import time
START=time.monotonic();CPU_START=time.process_time()
from pathlib import Path
import json,sys,traceback,hashlib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from src.m1_soft_reference_learner import ImagePatient,FitTruth
from src import m1_query_risk_affine as query
from src import m1_bounded_partition_learner_v2 as bounded
from src.run_m1_query_risk_affine_real import score_prediction,jsonable


def fixture(seed=20261001127):
    rng=np.random.default_rng(seed);images={};truths={}
    for j in range(8):
        p='P'+str(j);n=32;x=rng.normal(size=(n,768))+.05*j
        anchor=np.r_[np.ones(n-4,bool),np.zeros(4,bool)];tumor=anchor.copy();stroma=~tumor
        depth=np.full(n,np.nan);depth[anchor]=np.linspace(0,1,n-4)
        u=depth[anchor];a=np.zeros(n);a[anchor]=(u-u.mean())/np.sum((u-u.mean())**2)
        images[p]=ImagePatient(p,x,depth,anchor,tumor,stroma,np.ones(n,bool),a)
        y=np.clip(.1+.02*np.tanh(x[:,0])+.01*np.nan_to_num(depth)+rng.normal(0,.001,n),0,1)
        truths[p]=FitTruth(p,y,np.ones(n,bool),a,True)
    return {p:images[p] for p in images if p!='P7'},{p:truths[p] for p in truths if p!='P7'},images['P7'],truths['P7']


def run(folder):
    out=Path(folder).resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'invocation.json').open('x',encoding='utf-8') as f:
        json.dump({'fixture':'D127_SYNTHETIC_RESOURCE_ONLY','seed':20261001127,'maximum_fit_calls':8},f)
    proc=psutil.Process();records=[];preparation={};sampled=proc.memory_info().rss
    try:
        with threadpool_limits(limits=1):
            images,truths,recipient,truth=fixture()
            qprep=query.prepare_fitting_group(images,truths);alias=query.alias_report(qprep)
            preparation['query']={'counters':dict(qprep.counters),'alias':alias}
            bprep=bounded.prepare_fold(images,truths)
            preparation['bounded']={'counters':dict(bprep.counters)}
            for family,arm,alpha,weight in [('query',a,.001 if a in ('NATIVE_ONLY_AFFINE_OFFSET','REPORT_ONLY_AFFINE_OFFSET') else .01,
                None if a in ('NATIVE_ONLY_AFFINE_OFFSET','REPORT_ONLY_AFFINE_OFFSET') else 1.) for a in query.ARMS]+[
                ('bounded','BOX_NATIVE_REPORT',.75,.001),('bounded','CE16_NATIVE_ONLY',.75,.01)]:
                records.append({'family':family,'arm':arm,'status':'STARTED'})
                module=query if family=='query' else bounded;prep=qprep if family=='query' else bprep
                model=module.fit_arm(prep,arm,alpha,weight)
                records[-1].update(status=model.status,counters=model.counters,diagnostics=model.diagnostics)
                if not model.accepted:raise RuntimeError('Synthetic fixture option failed:'+arm)
                packet=module.predict_arm(model,recipient)
                score=score_prediction(packet,recipient,truth)
                if not score['available']:raise RuntimeError('Synthetic complete support unexpectedly unavailable')
                np.savez_compressed(out/(arm+'__model.npz'),**module.model_snapshot(model))
                np.savez_compressed(out/(arm+'__fields.npz'),**{k:v for k,v in packet.items() if isinstance(v,np.ndarray)})
                records[-1]['prediction_counters']=packet['diagnostics'].get('counters',{})
                records[-1]['numeric_field_validated']=True
                sampled=max(sampled,proc.memory_info().rss)
            if len(records)!=8:raise RuntimeError('Prospective eight-fit fixture count mismatch')
            preparation['query']['final_cumulative_diagnostic']=dict(qprep.counters)
            preparation['query']['count_convention']='Baseline counters plus returned model deltas; cumulative diagnostic is not added again'
            preparation['bounded']['counters']=dict(bprep.counters)
            preparation['bounded']['count_convention']='Final cumulative prep partition costs plus model fit-local counters'
        result={'status':'PASS_RESOURCE_FIXTURE_NOT_SCIENCE','seed':20261001127,'fit_calls':len(records),
            'records':records,'preparation':preparation,'wall_seconds':time.monotonic()-START,
            'cpu_seconds':time.process_time()-CPU_START,'max_sampled_rss_bytes':sampled,
            'windows_peak_working_set_bytes':getattr(proc.memory_info(),'peak_wset',None),
            'numeric_RNA_embedding_input_reads':0,'real_patients':0,'benefit_established':False,
            'output_bytes_before_record':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
            'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in out.rglob('*') if p.is_file()}}
        (out/'fixture.json').write_text(json.dumps(jsonable(result),indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps({k:result[k] for k in ['status','fit_calls','wall_seconds','cpu_seconds','max_sampled_rss_bytes','windows_peak_working_set_bytes','output_bytes_before_record']}),flush=True)
    except Exception as exc:
        failure={'status':'RESOURCE_FIXTURE_FAILED','records':records,'preparation':preparation,
            'error':str(exc),'traceback':traceback.format_exc(),'fit_calls_started':len(records)}
        (out/'failure.json').write_text(json.dumps(jsonable(failure),indent=2,allow_nan=False)+'\n',encoding='utf-8')
        raise


if __name__=='__main__':run(sys.argv[1])
