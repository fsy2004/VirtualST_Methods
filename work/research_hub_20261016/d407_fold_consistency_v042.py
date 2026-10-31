"""Locked B1 then D1 local consistency. Numerical method imports stay frozen."""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
from work.research_hub_20261016 import d407_minimum_fit_v042 as M
from work.research_hub_20261016.d407_safe_metadata_v042 import safe_metadata
ROOT=Q.ROOT;HERE=Q.HERE;CASES=('A1','B1','D1');ARMS=('C','C0','GU','G0','R')

def normalize(raw,train):
    import numpy as np
    mean=sum(raw[c].mean(0) for c in train)/len(train);second=sum((raw[c]**2).mean(0) for c in train)/len(train);return mean,np.sqrt(np.maximum(second-mean**2,1e-10))

def verify(card):
    Q.validate_identity(ROOT,card)
    if card['status']!='ROOT_FROZEN_LOCKED_LOCAL_FOLD' or card['query'] not in ('B1','D1') or card['train']!=[c for c in CASES if c!=card['query']]:raise ValueError('locked actual patient split')
    for p in card['source_pins']:
        if Q.sha(ROOT/p['path'])!=p['sha256']:raise ValueError('frozen method/fold source drift')
    if card['design']['panel_sha256']!=card['fixed_panel_sha256'] or card['design']['seed']!=405:raise ValueError('fixed panel/seed')


def prepare(card,directory):
    import numpy as np
    if Q.host_available_bytes()<2*Q.GIB:raise MemoryError('OS reserve before fold input')
    audit=json.loads((HERE/'d405_fitting_payload_v039.json').read_text(encoding='utf-8-sig'));design=card['design'];panel=design['panel'];fields={};inputs=[]
    def checked(x):
        p=ROOT/x['path']
        if Q.sha(p)!=x['sha256']:raise ValueError('audited input hash differs')
        inputs.append(dict(path=x['path'],sha256=x['sha256'],bytes=p.stat().st_size));return p
    for case in CASES:
        c=next(x for x in audit['cases'] if x['case_id']==case)
        with np.load(checked(c['files']['features']),allow_pickle=False) as ar:
            ids=ar['spot_ids'];raw=ar['embeddings'].astype(np.float64);pos=ar['pixel_xy'].astype(np.float64);grid=ar['grid_xy']
        region=design['regions'][case];low=np.asarray(region['grid_low']);high=np.asarray(region['grid_high']);inside=((grid>=low)&(grid<=high)).all(1);ids=tuple(ids[inside].tolist());raw=raw[inside];pos=pos[inside]
        if len(ids)!=region['retained_H'] or len(ids)!=36:raise ValueError('same complete locked ROI')
        f=dict(ids=ids,raw=raw,positions=pos);fields[case]=f
        if case==card['query']:continue
        assay=json.loads(checked(c['converted_assay']['metadata']).read_text(encoding='utf-8-sig'));ri={s:i for i,s in enumerate(assay['support_ids'])};gi={g:i for i,g in enumerate(assay['gene_ids'])};ix=np.ix_([ri[s] for s in ids],[gi[g] for g in panel]);values={}
        for role in ('counts','observed'):
            a=np.load(checked(c['converted_assay']['files'][role]),mmap_mode='r',allow_pickle=False);values[role]=np.array(a[ix],copy=True);del a
        y=values['counts'].astype(np.float64);mask=values['observed'];assert mask.dtype==np.bool_ and np.isfinite(y[mask]).all() and (y[mask]>=0).all() and np.equal(y[mask],np.floor(y[mask])).all();y[~mask]=np.nan;f.update(y=y,mask=mask)
    mean,scale=normalize({c:f['raw'] for c,f in fields.items()},card['train']);arrays=dict(mean=mean,scale=scale,panel=np.array(panel))
    for c,f in fields.items():
        pos=f['positions'];rel=pos-pos.mean(0);rel=(rel/max(1.,np.abs(rel).max())).astype(np.float32).astype(np.float64);x=np.concatenate(((f['raw']-mean)/scale,rel),1);arrays.update({c+'_ids':np.array(f['ids']),c+'_positions':pos,c+'_x':x})
        if c in card['train']:arrays.update({c+'_y':f['y'],c+'_mask':f['mask']})
    p=directory/'fold_input.npz'
    with p.open('xb') as stream:np.savez(stream,**arrays)
    record=dict(file=p.name,sha256=Q.sha(p),bytes=p.stat().st_size);Q.atomic_json(directory/'input_manifest.json',dict(status='TRAIN2_ONLY_INPUT',artifact=record,train=card['train'],query=card['query'],normalization_fitting_cases=card['train'],query_numeric_target_read=False,original_inputs=inputs));return record


def read_input(card,directory):
    import torch,numpy as np
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    rec=json.loads((directory/'input_manifest.json').read_text())['artifact'];p=directory/rec['file']
    if Q.sha(p)!=rec['sha256']:raise ValueError('fold input changed')
    fields=[]
    with np.load(p,allow_pickle=False) as a:
        panel=tuple(a['panel'].tolist())
        assert card['query']+'_y' not in a.files and card['query']+'_mask' not in a.files
        for case in card['train']:
            h=C.CoreH(tuple(a[case+'_ids'].tolist()),torch.from_numpy(a[case+'_positions'].copy()),torch.from_numpy(a[case+'_x'].copy()));fields.append(C.CoreCounts(h,'HER2ST_2021_'+case[0],torch.from_numpy(a[case+'_y'].copy()),torch.from_numpy(a[case+'_mask'].copy()),'roi6:'+case))
    return fields,panel


def worker(card,directory,phase,deadline):
    start=time.monotonic();ctrl=None
    try:
        if Q.host_available_bytes()<2*Q.GIB:raise MemoryError('OS reserve before runtime')
        import torch
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        from work.research_hub_20261016.d406_fit_control_v041 import FitControl
        from work.research_hub_20261016.d407_native_profile_solver_v042 import fit_native_profile
        from work.research_hub_20261016.d407_context_profile_solver_v042 import fit_context_profile
        torch.set_num_threads(1);ctrl=FitControl(deadline=min(deadline,time.monotonic()+card['phase_seconds'][phase]),memory_limit_bytes=3*Q.GIB,min_available_bytes=2*Q.GIB,memory_sample=Q.stdlib_memory,checkpoint_path=directory/(phase+'_accepted.pt'),identity=dict(card_sha=card['_sha'],query=card['query'],train=card['train'],phase=phase),event_sink=lambda e:Q.atomic_json(directory/'progress.json',dict(phase=phase,query=card['query'],event=safe_metadata(M.plain(e)),memory=Q.stdlib_memory())))
        ctrl.check('fold.runtime');fields,panel=read_input(card,directory);ts=C.CountFieldSpec(**card['count_spec']);gs=G.ContextSpec(**card['context_spec']);bundle=None
        if phase=='R':
            from work.research_hub_20261016.d405_full_descriptor_ridge_v040 import solve_masked_ridge
            value=solve_masked_ridge(torch.cat([f.h.x for f in fields]),torch.cat([f.y for f in fields]),torch.cat([f.mask for f in fields]),[f.source for f in fields for _ in f.h.ids],ridge=.01,gene_chunk=128);ctrl.check('ridge.return');okay=max(value['receipt']['max_slope_gradient'],value['receipt']['max_intercept_gradient'])<=1e-7;record=Q.save_new(directory/'R.pt',value);report=value['receipt']
        elif phase=='teacher':
            value=C.prepare_teacher_bundle(fields,panel,spec=ts,control=ctrl);ctrl.check('teacher.return');okay=value['teacher_report']['status'] in ('LOCAL_STATIONARY_DIAGNOSTICS','SUPPORTED_STATIONARY_INITIALIZATION');record=Q.save_new(directory/'teacher.pt',value);report=value['teacher_report']
        else:
            if phase in ('C','GU'):
                tr=json.loads((directory/'teacher_result.json').read_text());assert tr['status']=='QUALIFIED_RETURNED_MODEL';bundle=Q.load_private(directory,tr['state']);C.validate_teacher_bundle(bundle,fields,panel,ts)
            out=fit_native_profile(C,fields,panel,spec=ts,teacher_enabled=phase=='C',teacher_bundle=bundle,control=ctrl) if phase in ('C','C0') else fit_context_profile(C,G,fields,panel,teacher_spec=ts,spec=gs,mode='unconstrained' if phase=='GU' else 'clean',bundle=bundle,control=ctrl);ctrl.check('model.return');n=out['report']['native'];okay=n['certificate'].get('status')=='HEAD_ADEQUATE'
            okay=okay and n['minimum_local_probe']['feasible_trials']>0 and n['minimum_local_probe']['maximum_raw_risk_scaled_decrease']<=1e-4 if phase in ('C','C0') else okay and n['local_diagnostic']['raw_risk_scaled_descent']<=1e-4
            record=Q.save_new(directory/(phase+'.pt'),out['state']);report=out['report']
        Q.atomic_json(directory/(phase+'_result.json'),dict(status='QUALIFIED_RETURNED_MODEL' if okay else 'OPTIMIZATION_INCOMPLETE',phase=phase,query=card['query'],train=card['train'],state=record,report=safe_metadata(M.plain(report)),seconds=time.monotonic()-start,query_numeric_target_read=False));return 0 if okay else 2
    except BaseException as e:
        t=getattr(e,'terminal',None);status='RESOURCE_NOT_ADMITTED' if isinstance(e,MemoryError) or t=='RESOURCE_STOP' else 'OPTIMIZATION_INCOMPLETE' if t=='BUDGET_EXHAUSTED' else 'FAILED_EXECUTION';Q.atomic_json(directory/(phase+'_result.json'),dict(status=status,phase=phase,error=repr(e),seconds=time.monotonic()-start,query_numeric_target_read=False));return 2


def query_worker(card,directory,deadline):
    import torch,numpy as np
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016 import d405_countfield_context_v040 as G
    torch.set_num_threads(1)
    def nofit(*a,**kw):raise AssertionError('saved-only query forbids fitting')
    C.fit_core=C.prepare_teacher_bundle=G.fit_core=nofit
    with np.load(directory/'fold_input.npz',allow_pickle=False) as a:
        q=card['query'];h=C.CoreH(tuple(a[q+'_ids'].tolist()),torch.from_numpy(a[q+'_positions'].copy()),torch.from_numpy(a[q+'_x'].copy()))
    predictions={}
    for arm in ARMS:
        if time.monotonic()>=deadline or Q.host_available_bytes()<2*Q.GIB:raise MemoryError('query guard')
        v=json.loads((directory/(arm+'_result.json')).read_text());assert v['status']=='QUALIFIED_RETURNED_MODEL';s=Q.load_private(directory,v['state']);p=C.CountFieldNative(s).predict(h) if arm in ('C','C0') else G.ContextNative(s).predict(h) if arm in ('GU','G0') else (h.x@s['beta']+s['intercept']).clamp_min(0)
        if p.shape!=(36,256) or not torch.isfinite(p).all():raise ValueError('complete query predictions')
        predictions[arm]=p.numpy()
    with (directory/'sealed_predictions.npz').open('xb') as f:np.savez(f,**predictions,ids=np.array(h.ids),panel=np.array(card['design']['panel']))
    Q.atomic_json(directory/'prediction_seal.json',dict(status='ALL5_H_ONLY_PREDICTIONS_SEALED',query=q,arms=list(ARMS),sha256=Q.sha(directory/'sealed_predictions.npz'),card_sha=card['_sha'],query_numeric_target_read=False));return 0


def score(card,directory):
    import numpy as np
    seal=json.loads((directory/'prediction_seal.json').read_text());assert seal['query']==card['query'] and seal['arms']==list(ARMS) and Q.sha(directory/'sealed_predictions.npz')==seal['sha256']
    audit=json.loads((HERE/'d405_fitting_payload_v039.json').read_text(encoding='utf-8-sig'));case=next(x for x in audit['cases'] if x['case_id']==card['query']);m=case['converted_assay']['metadata'];assert Q.sha(ROOT/m['path'])==m['sha256'];a=json.loads((ROOT/m['path']).read_text(encoding='utf-8-sig'))
    with np.load(directory/'sealed_predictions.npz',allow_pickle=False) as pred:
        ri={s:i for i,s in enumerate(a['support_ids'])};gi={g:i for i,g in enumerate(a['gene_ids'])};ix=np.ix_([ri[s] for s in pred['ids'].tolist()],[gi[g] for g in pred['panel'].tolist()]);values={}
        for role in ('counts','observed'):
            x=case['converted_assay']['files'][role];assert Q.sha(ROOT/x['path'])==x['sha256'];v=np.load(ROOT/x['path'],mmap_mode='r',allow_pickle=False);values[role]=np.array(v[ix],copy=True);del v
        y=values['counts'];mask=values['observed'];assert mask.dtype==np.bool_ and np.isfinite(y[mask]).all() and (y[mask]>=0).all() and np.equal(y[mask],np.floor(y[mask])).all();risks={arm:float(((pred[arm][mask]-y[mask])**2).mean()) for arm in ARMS}
        with (directory/'saved_score_package.npz').open('xb') as f:np.savez(f,y=y,mask=mask,**{arm:pred[arm] for arm in ARMS})
    with np.load(directory/'saved_score_package.npz',allow_pickle=False) as z:
        checked={arm:math.fsum(float(e)*float(e) for e in z[arm][z['mask']]-z['y'][z['mask']])/int(z['mask'].sum()) for arm in ARMS}
    assert all(abs(checked[a]-risks[a])<=1e-12*max(1.,risks[a]) for a in ARMS)
    result=dict(status='ACTUAL_ADAPTIVE_SMALL_ROI_RESULT',query=card['query'],train=card['train'],risks=risks,observed_entries=int(mask.sum()),measured_zero_entries=int((y[mask]==0).sum()),H=36,genes=256,panel_sha=card['fixed_panel_sha256'],saved_only_fsum='PASS',scope='ONE_ADAPTIVE_SOURCE_INDIVIDUAL_SMALL_ROI_NOT_CONFIRMATION',full_goals='BOTH_ACTIVE_UNPROVEN');Q.atomic_json(directory/'score_result.json',result);return result


def execute(card,path,sha):
    directory=Q.owned(card['output']);assert not directory.exists();directory.mkdir(parents=True);deadline=time.monotonic()+card['hard_seconds'];prepare(card,directory);phases=[]
    for phase in ('R','teacher','C','C0','GU','G0','query'):
        if Q.host_available_bytes()<2*Q.GIB+476557312+64*1024**2:Q.atomic_json(directory/'supervisor_terminal.json',dict(status='RESOURCE_NOT_ADMITTED',phase=phase,phases=phases,query_numeric_target_read=False));return 2
        monitor=directory/('monitor_'+phase);monitor.mkdir();cap=45 if phase=='query' else card['phase_seconds'][phase]+15;end=min(deadline-5,time.monotonic()+cap)
        cmd=[sys.executable,'-B','-m','work.research_hub_20261016.d407_fold_consistency_v042','--card',path,'--sha',sha,'--worker',phase,'--deadline',str(end)]
        v=Q.supervise(cmd,monitor,end,3*Q.GIB,2*Q.GIB);phases.append(dict(phase=phase,**v))
        if v['status']!='CHILD_EXITED' or v['returncode']!=0:Q.atomic_json(directory/'supervisor_terminal.json',dict(status='TERMINAL_NO_NEXT_PHASE',phases=phases,query_numeric_target_read=False));return 2
    if Q.host_available_bytes()<2*Q.GIB or time.monotonic()>=deadline:Q.atomic_json(directory/'supervisor_terminal.json',dict(status='RESOURCE_NOT_ADMITTED_AT_SCORE',phases=phases,query_numeric_target_read=False));return 2
    result=score(card,directory);Q.atomic_json(directory/'supervisor_terminal.json',dict(status='COMPLETE_FROZEN_LOCAL_FOLD',phases=phases,result=result));print(json.dumps(result));return 0


def main():
    p=argparse.ArgumentParser();p.add_argument('--card',required=True);p.add_argument('--sha',required=True);p.add_argument('--worker',choices=['R','teacher','C','C0','GU','G0','query']);p.add_argument('--deadline',type=float);a=p.parse_args();path=Q.owned(a.card);assert Q.sha(path)==a.sha;card=json.loads(path.read_text(encoding='utf-8'));verify(card);card['_sha']=a.sha;directory=Q.owned(card['output'])
    return (query_worker(card,directory,a.deadline) if a.worker=='query' else worker(card,directory,a.worker,a.deadline)) if a.worker else execute(card,a.card,a.sha)
if __name__=='__main__':raise SystemExit(main())
