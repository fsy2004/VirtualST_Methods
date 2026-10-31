"""One local complete-ROI/256-gene utility discriminator; no server pathway."""
import argparse
import json
from pathlib import Path
import sys
import time
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
ROOT=Q.ROOT;HERE=Q.HERE
ARMS=('C','C0','GU','G0','R')

def plain(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist() if value.numel()<=64 else dict(shape=list(value.shape),dtype=str(value.dtype))
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def verify(card):
    Q.validate_identity(ROOT,card)
    if card['status']!='ROOT_FROZEN_LOCAL_MINIMUM' or card['minimum_id']!='D407_MINI_COUNT_HASH256_POOLED768_V042_ROI6':raise ValueError('exact local minimum card required')
    for p in card['source_pins']:
        if Q.sha(ROOT/p['path'])!=p['sha256']:raise ValueError('frozen minimum source differs')
    if Q.sha(ROOT/card['input']['path'])!=card['input']['sha256']:raise ValueError('minimum input differs')


def fit_worker(card,directory,deadline):
    stage='runtime';ctrl=None;started=time.monotonic();reports={}
    try:
        if Q.host_available_bytes()<2*Q.GIB:raise MemoryError('minimum before Torch OS reserve')
        import torch
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        from work.research_hub_20261016 import d405_full_descriptor_ridge_v040 as R
        from work.research_hub_20261016.d406_fit_control_v041 import FitControl
        import numpy as np
        torch.set_num_threads(1)
        def progress(e):Q.atomic_json(directory/'progress.json',dict(stage=stage,event=plain(e),memory=Q.stdlib_memory()))
        ctrl=FitControl(deadline=deadline,memory_limit_bytes=3*Q.GIB,min_available_bytes=2*Q.GIB,memory_sample=Q.stdlib_memory,event_sink=progress,checkpoint_path=directory/'latest_accepted.pt',identity=dict(card_sha=card['_sha'],minimum_id=card['minimum_id']))
        ctrl.check('after.runtime')
        fields=[]
        with np.load(ROOT/card['input']['path'],allow_pickle=False) as a:
            panel=tuple(a['panel'].tolist())
            for case in ('B1','D1'):
                h=C.CoreH(tuple(a[case+'_ids'].tolist()),torch.from_numpy(a[case+'_positions'].copy()),torch.from_numpy(a[case+'_x'].copy()))
                fields.append(C.CoreCounts(h,'HER2ST_2021_'+case[0],torch.from_numpy(a[case+'_y'].copy()),torch.from_numpy(a[case+'_mask'].copy()),'roi6:'+case))
        spec=C.CountFieldSpec(**card['count_spec']);gs=G.ContextSpec(**card['context_spec']);states={};bundle=None
        def setphase(name):
            nonlocal stage
            stage=name;ctrl.deadline=min(deadline-15,time.monotonic()+card['phase_seconds'][name]);ctrl.accepted_state=None;ctrl.check(name+'.start');progress(dict(status='STARTED'))
        def incomplete(reason,detail):
            Q.atomic_json(directory/'fit_result.json',dict(status='OPTIMIZATION_INCOMPLETE',phase=stage,reason=reason,detail=plain(detail),reports=reports,query_counts_opened=False,scientific_gain=None,seconds=time.monotonic()-started));return 2
        setphase('R')
        ridge=R.solve_masked_ridge(torch.cat([f.h.x for f in fields]),torch.cat([f.y for f in fields]),torch.cat([f.mask for f in fields]),[f.source for f in fields for _ in f.h.ids],ridge=.01,gene_chunk=64)
        ctrl.check('R.return');states['R']=Q.save_new(directory/'R.pt',dict(beta=ridge['beta'],intercept=ridge['intercept']));reports['R']=plain(ridge['receipt'])
        if max(ridge['receipt']['max_slope_gradient'],ridge['receipt']['max_intercept_gradient'])>1e-7:return incomplete('ridge residual',ridge['receipt'])
        setphase('teacher');bundle=C.prepare_teacher_bundle(fields,panel,spec=spec,control=ctrl);reports['teacher']=plain(bundle['teacher_report']);Q.atomic_json(directory/'teacher_report.json',reports['teacher']);Q.save_new(directory/'teacher_private.pt',bundle)
        if bundle['teacher_report'].get('status') not in ('LOCAL_STATIONARY_DIAGNOSTICS','SUPPORTED_STATIONARY_INITIALIZATION'):return incomplete('teacher fresh diagnostics',bundle['teacher_report'].get('diagnostics'))
        support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];rawscale=C.native_raw_risk_scale(fields,weights,ctrl)
        for arm in ('C','C0','GU','G0'):
            setphase(arm)
            out=C.fit_core(fields,panel,spec=spec,teacher_enabled=arm=='C',teacher_bundle=bundle if arm=='C' else None,control=ctrl) if arm in ('C','C0') else G.fit_core(fields,panel,teacher_spec=spec,spec=gs,mode='unconstrained' if arm=='GU' else 'clean',bundle=bundle if arm=='GU' else None,control=ctrl)
            ctrl.check(arm+'.return');reports[arm]=plain(out['report']);states[arm]=Q.save_new(directory/(arm+'.pt'),out['state']);Q.atomic_json(directory/(arm+'_report.json'),reports[arm])
            cert=out['report']['native']['certificate']
            if cert.get('status')!='HEAD_ADEQUATE':return incomplete(arm+' head incomplete',cert)
            if arm in ('GU','G0'):
                diag=out['report']['native']['local_diagnostic']
                if diag['raw_risk_scaled_descent']>1e-4:return incomplete(arm+' local feasible descent unresolved',diag)
            else:
                state=out['state'];active={k:v.detach().requires_grad_() for k,v in state['theta'].items()};loss=C.native_objective(fields,active,state['cN'],spec,trees,weights,control=ctrl)
                grads=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True);grads=[torch.zeros_like(v) if z is None else z for v,z in zip(active.values(),grads)];best=0.;feasible=0
                for trial in range(spec.backtracks):
                    proposal=C.project_theta({k:(state['theta'][k]-spec.native_h_step*.5**trial*z).detach() for k,z in zip(active,grads)},spec)
                    kl=sum(a*C.augmented_prior_kl(ref,f.h,proposal,spec,t) for a,ref,f,t in zip(support,bundle['full_H_prior'],fields,trees)) if arm=='C' else 0.
                    if arm=='C' and float(kl)>spec.native_kl_delta:continue
                    value=C.native_objective(fields,proposal,state['cN'],spec,trees,weights,control=ctrl);feasible+=1;best=max(best,float(loss.detach()-value.detach()))
                diag=dict(scope='finite fixed-head feasible projected backtracking directions only; no global convergence',feasible_trials=feasible,maximum_raw_risk_scaled_decrease=best/rawscale)
                reports[arm]['native']['minimum_local_probe']=diag
                if not feasible or best/rawscale>1e-4:return incomplete(arm+' local feasible descent unresolved',diag)
        Q.atomic_json(directory/'fit_result.json',dict(status='ALL_REQUIRED_ARMS_LOCALLY_QUALIFIED',states=states,reports=reports,panel=list(panel),fitting_cases=['B1','D1'],query_counts_opened=False,scientific_gain=None,seconds=time.monotonic()-started));return 0
    except BaseException as exc:
        terminal=getattr(exc,'terminal',None);status='RESOURCE_NOT_ADMITTED' if isinstance(exc,MemoryError) or terminal=='RESOURCE_STOP' else 'OPTIMIZATION_INCOMPLETE' if terminal=='BUDGET_EXHAUSTED' else 'FAILED_EXECUTION'
        Q.atomic_json(directory/'fit_result.json',dict(status=status,phase=stage,error=repr(exc),reports=reports,accepted_phase=ctrl.last_phase if ctrl else None,query_counts_opened=False,scientific_gain=None,seconds=time.monotonic()-started,memory=Q.stdlib_memory()));return 2


def query_worker(card,directory,deadline):
    if Q.host_available_bytes()<2*Q.GIB:raise MemoryError('query OS reserve')
    import torch,numpy as np
    from work.research_hub_20261016 import d405_countfield_whole_v040 as C
    from work.research_hub_20261016 import d405_countfield_context_v040 as G
    torch.set_num_threads(1)
    fit=json.loads((directory/'fit_result.json').read_text())
    if fit['status']!='ALL_REQUIRED_ARMS_LOCALLY_QUALIFIED':raise ValueError('all arms must qualify before query')
    def nofit(*a,**kw):raise AssertionError('saved-query process forbids refitting')
    C.fit_core=C.prepare_teacher_bundle=G.fit_core=nofit
    with np.load(ROOT/card['input']['path'],allow_pickle=False) as a:
        h=C.CoreH(tuple(a['A1_ids'].tolist()),torch.from_numpy(a['A1_positions'].copy()),torch.from_numpy(a['A1_x'].copy()))
    predictions={}
    for arm in ARMS:
        if Q.host_available_bytes()<2*Q.GIB or time.monotonic()>=deadline:raise MemoryError('query bounded resource/deadline')
        s=Q.load_private(directory,fit['states'][arm])
        p=C.CountFieldNative(s).predict(h) if arm in ('C','C0') else G.ContextNative(s).predict(h) if arm in ('GU','G0') else (h.x@s['beta']+s['intercept']).clamp_min(0)
        if p.shape!=(36,256) or not torch.isfinite(p).all():raise ValueError('complete query prediction shape')
        predictions[arm]=p.detach().cpu().numpy()
    target=directory/'sealed_predictions.npz'
    with target.open('xb') as f:np.savez(f,**predictions,ids=np.array(h.ids),panel=np.array(fit['panel']))
    Q.atomic_json(directory/'prediction_seal.json',dict(status='ALL5_H_ONLY_PREDICTIONS_SEALED',sha256=Q.sha(target),bytes=target.stat().st_size,arms=list(ARMS),query='A1',query_RNA_reads=0,refit_forbidden=True,card_sha=card['_sha']));return 0


def score(card,directory):
    import numpy as np
    seal=json.loads((directory/'prediction_seal.json').read_text());path=directory/'sealed_predictions.npz'
    if Q.sha(path)!=seal['sha256'] or seal['arms']!=list(ARMS):raise ValueError('all-arm seal required before query RNA')
    audit=json.loads((HERE/'d405_fitting_payload_v039.json').read_text(encoding='utf-8-sig'));c=next(x for x in audit['cases'] if x['case_id']=='A1');meta=c['converted_assay']['metadata'];p=ROOT/meta['path']
    if Q.sha(p)!=meta['sha256']:raise ValueError('query assay ancestry')
    a=json.loads(p.read_text(encoding='utf-8-sig'))
    with np.load(path,allow_pickle=False) as pred:
        ids=pred['ids'].tolist();panel=pred['panel'].tolist();ri={s:i for i,s in enumerate(a['support_ids'])};gi={g:i for i,g in enumerate(a['gene_ids'])};ix=np.ix_([ri[s] for s in ids],[gi[g] for g in panel]);values={}
        for role in ('counts','observed'):
            x=c['converted_assay']['files'][role];p=ROOT/x['path']
            if Q.sha(p)!=x['sha256']:raise ValueError('query count/mask ancestry')
            mapped=np.load(p,mmap_mode='r',allow_pickle=False);values[role]=np.array(mapped[ix],copy=True);del mapped
        y=values['counts'];mask=values['observed'];risks={arm:float(np.square(pred[arm][mask]-y[mask]).sum()/mask.sum()) for arm in ARMS}
        with (directory/'saved_score_package.npz').open('xb') as f:np.savez(f,y=y,mask=mask,**{arm:pred[arm] for arm in ARMS})
    envelope=min(risks[a] for a in ('GU','G0','R'));gain=1-risks['C']/envelope if envelope>0 else None;removal=1-risks['C']/risks['C0'] if risks['C0']>0 else None
    result=dict(status='ACTUAL_ADAPTIVE_SMALL_ROI_RESULT',risks=risks,reference_pool=['GU','G0','R'],conservative_reference=envelope,gain=gain,removal_gain=removal,advance=bool(gain is not None and gain>=.2 and removal is not None and removal>0),query='A1',genes=256,H=36,raw_observed_entries=int(mask.sum()),observed_zero_entries=int((y[mask]==0).sum()),scope='ONE adaptive patient-out complete small ROI and hash panel; no full-panel/independent confirmation',final_goals='BOTH_ACTIVE_UNPROVEN')
    # Independent saved-only arithmetic: no refit, model or original input access.
    with np.load(directory/'saved_score_package.npz',allow_pickle=False) as z:
        checked={arm:float(((z[arm][z['mask']]-z['y'][z['mask']])**2).mean()) for arm in ARMS}
    if any(abs(checked[a]-risks[a])>1e-10*max(1.,risks[a]) for a in ARMS):raise ValueError('saved-only raw MSE mismatch')
    result['saved_only_recheck']='PASS';Q.atomic_json(directory/'score_result.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--card',required=True);p.add_argument('--sha',required=True);p.add_argument('--worker',choices=('fit','query'));p.add_argument('--deadline',type=float);a=p.parse_args();path=Q.owned(a.card)
    if Q.sha(path)!=a.sha:raise ValueError('external minimum card SHA')
    card=json.loads(path.read_text());verify(card);card['_sha']=a.sha;directory=Q.owned(card['output'])
    if a.worker:return fit_worker(card,directory,a.deadline) if a.worker=='fit' else query_worker(card,directory,a.deadline)
    if directory.exists():raise ValueError('fresh minimum output; no restart')
    directory.mkdir(parents=True);deadline=time.monotonic()+600;phases=[]
    for phase in ('fit','query'):
        if Q.host_available_bytes()<2*Q.GIB:
            Q.atomic_json(directory/'supervisor_terminal.json',dict(status='RESOURCE_NOT_ADMITTED',phase=phase,memory=Q.stdlib_memory(),minimum_id=card['minimum_id']));return 2
        monitor=directory/('monitor_'+phase);monitor.mkdir();cmd=[sys.executable,'-B','-m','work.research_hub_20261016.d407_minimum_fit_v042','--card',a.card,'--sha',a.sha,'--worker',phase,'--deadline',str(deadline)]
        terminal=Q.supervise(cmd,monitor,deadline,3*Q.GIB,2*Q.GIB);phases.append(dict(phase=phase,**terminal))
        if terminal['status']!='CHILD_EXITED' or terminal['returncode']!=0:
            Q.atomic_json(directory/'supervisor_terminal.json',dict(status='TERMINAL_NO_NEXT_PHASE',minimum_id=card['minimum_id'],phases=phases,query_RNA_reads=0,scientific_gain=None));return 2
    result=score(card,directory);Q.atomic_json(directory/'supervisor_terminal.json',dict(status='COMPLETE_SMALL_REAL_COMPARISON',minimum_id=card['minimum_id'],phases=phases,result=result));print(json.dumps(result));return 0
if __name__=='__main__':raise SystemExit(main())
