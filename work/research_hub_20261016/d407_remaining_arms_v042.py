"""Finish only missing cold arms using fully returned source-verified dependencies.
Not trainer resume; no partial C0 state is loaded. Completed C/R/teacher are immutable.
"""
import argparse,json,shutil,sys,time
from pathlib import Path
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
from work.research_hub_20261016 import d407_minimum_fit_v042 as M
ROOT=Q.ROOT

def validate(card):
    Q.validate_identity(ROOT,card)
    if card['status']!='ROOT_FROZEN_REMAINING_COLD_ARMS' or card['remaining_arms']!=['C0','GU','G0']:raise ValueError('remaining cold arms only')
    for p in card['source_pins']:
        if Q.sha(ROOT/p['path'])!=p['sha256']:raise ValueError('source drift')
    for p in card['completed_dependencies'].values():
        f=ROOT/p['path']
        if Q.sha(f)!=p['sha256'] or f.stat().st_size!=p['bytes']:raise ValueError('completed dependency drift')
    original=json.loads(Q.owned(card['parent_card']['path']).read_text(encoding='utf-8'))
    if Q.sha(Q.owned(card['parent_card']['path']))!=card['parent_card']['sha256'] or original['count_spec']!=card['count_spec'] or original['context_spec']!=card['context_spec'] or original['input']!=card['input']:raise ValueError('same scientific operation/input required')
    if card['remaining_execution_seconds']>600-card['prior_execution_seconds']:raise ValueError('same600s active execution ceiling')


def one_arm(card,directory,arm,deadline):
    ctrl=None;start=time.monotonic()
    try:
        if Q.host_available_bytes()<2*Q.GIB:raise MemoryError('OS reserve before runtime')
        import torch,numpy as np
        from work.research_hub_20261016 import d405_countfield_whole_v040 as C
        from work.research_hub_20261016 import d405_countfield_context_v040 as G
        from work.research_hub_20261016.d406_fit_control_v041 import FitControl
        torch.set_num_threads(1);ctrl=FitControl(deadline=min(deadline,time.monotonic()+card['phase_seconds'][arm]),memory_limit_bytes=3*Q.GIB,min_available_bytes=2*Q.GIB,memory_sample=Q.stdlib_memory,checkpoint_path=directory/(arm+'_accepted.pt'),identity=dict(card_sha=card['_sha'],arm=arm,cold_seed405=True),event_sink=lambda e:Q.atomic_json(directory/'progress.json',dict(arm=arm,event=M.plain(e),memory=Q.stdlib_memory())))
        ctrl.check('remaining.runtime');fields=[]
        with np.load(ROOT/card['input']['path'],allow_pickle=False) as a:
            panel=tuple(a['panel'].tolist())
            for case in ('B1','D1'):
                h=C.CoreH(tuple(a[case+'_ids'].tolist()),torch.from_numpy(a[case+'_positions'].copy()),torch.from_numpy(a[case+'_x'].copy()))
                fields.append(C.CoreCounts(h,'HER2ST_2021_'+case[0],torch.from_numpy(a[case+'_y'].copy()),torch.from_numpy(a[case+'_mask'].copy()),'roi6:'+case))
        spec=C.CountFieldSpec(**card['count_spec']);gs=G.ContextSpec(**card['context_spec']);bundle=None
        if arm=='GU':
            dep=card['completed_dependencies']['teacher'];p=ROOT/dep['path'];bundle=Q.load_private(p.parent,dict(file=p.name,sha256=dep['sha256'],bytes=dep['bytes']));C.validate_teacher_bundle(bundle,fields,panel,spec)
        out=C.fit_core(fields,panel,spec=spec,teacher_enabled=False,teacher_bundle=None,control=ctrl) if arm=='C0' else G.fit_core(fields,panel,teacher_spec=spec,spec=gs,mode='unconstrained' if arm=='GU' else 'clean',bundle=bundle,control=ctrl)
        ctrl.check('remaining.return');record=Q.save_new(directory/(arm+'.pt'),out['state']);report=M.plain(out['report']);certificate=out['report']['native']['certificate'];okay=certificate.get('status')=='HEAD_ADEQUATE';reason='HEAD_INCOMPLETE'
        if arm=='C0':
            support,weights=C.source_weights(fields);trees=[C.geometry_trees(f.h,spec) for f in fields];rawscale=C.native_raw_risk_scale(fields,weights,ctrl);state=out['state'];active={k:v.detach().requires_grad_() for k,v in state['theta'].items()};loss=C.native_objective(fields,active,state['cN'],spec,trees,weights,control=ctrl);grads=torch.autograd.grad(loss,tuple(active.values()),allow_unused=True);grads=[torch.zeros_like(v) if g is None else g for v,g in zip(active.values(),grads)];best=0.
            for trial in range(spec.backtracks):
                proposal=C.project_theta({k:(state['theta'][k]-spec.native_h_step*.5**trial*z).detach() for k,z in zip(active,grads)},spec);value=C.native_objective(fields,proposal,state['cN'],spec,trees,weights,control=ctrl);best=max(best,float(loss.detach()-value.detach()))
            diag=dict(scope='same fixed-head finite projected backtracking diagnostic as parent card',feasible_trials=spec.backtracks,maximum_raw_risk_scaled_decrease=best/rawscale);report['native']['minimum_local_probe']=diag;okay=okay and best/rawscale<=1e-4;reason='LOCAL_FEASIBLE_DESCENT_UNRESOLVED'
        else:okay=okay and out['report']['native']['local_diagnostic']['raw_risk_scaled_descent']<=1e-4;reason='LOCAL_PROJECTED_DESCENT_UNRESOLVED'
        Q.atomic_json(directory/(arm+'_result.json'),dict(status='QUALIFIED_RETURNED_MODEL' if okay else 'OPTIMIZATION_INCOMPLETE',arm=arm,state=record,report=report,reason=None if okay else reason,cold_seed405=True,teacher_bundle_opened=arm=='GU',partial_prior_state_loaded=False,seconds=time.monotonic()-start,query_RNA_reads=0));return 0 if okay else 2
    except BaseException as exc:
        terminal=getattr(exc,'terminal',None);status='RESOURCE_NOT_ADMITTED' if isinstance(exc,MemoryError) or terminal=='RESOURCE_STOP' else 'OPTIMIZATION_INCOMPLETE' if terminal=='BUDGET_EXHAUSTED' else 'FAILED_EXECUTION';Q.atomic_json(directory/(arm+'_result.json'),dict(status=status,error=repr(exc),arm=arm,seconds=time.monotonic()-start,query_RNA_reads=0));return 2


def main():
    p=argparse.ArgumentParser();p.add_argument('--card',required=True);p.add_argument('--sha',required=True);p.add_argument('--worker',choices=['C0','GU','G0','query']);p.add_argument('--deadline',type=float);a=p.parse_args();path=Q.owned(a.card)
    if Q.sha(path)!=a.sha:raise ValueError('card differs')
    card=json.loads(path.read_text(encoding='utf-8'));validate(card);card['_sha']=a.sha;directory=Q.owned(card['output'])
    if a.worker:return M.query_worker(card,directory,a.deadline) if a.worker=='query' else one_arm(card,directory,a.worker,a.deadline)
    if directory.exists():raise ValueError('fresh isolated-phase job required; no restart')
    directory.mkdir(parents=True);deadline=time.monotonic()+card['remaining_execution_seconds'];phases=[]
    for arm in ('C0','GU','G0','query'):
        # Wait only within the explicitly remaining original600s ceiling.
        while Q.host_available_bytes()<2*Q.GIB+476557312+64*1024**2 and time.monotonic()<deadline-20:time.sleep(1)
        if Q.host_available_bytes()<2*Q.GIB+476557312+64*1024**2:
            Q.atomic_json(directory/'supervisor_terminal.json',dict(status='RESOURCE_NOT_ADMITTED',arm=arm,phases=phases,memory=Q.stdlib_memory(),query_RNA_reads=0));return 2
        if arm=='query':
            states={};reports=dict(card['completed_reports'])
            for label in ('C','R'):
                dep=card['completed_dependencies'][label];source=ROOT/dep['path'];target=directory/(label+'.pt');shutil.copyfile(source,target);states[label]=dict(file=target.name,sha256=dep['sha256'],bytes=dep['bytes'])
            for label in ('C0','GU','G0'):
                result=json.loads((directory/(label+'_result.json')).read_text());assert result['status']=='QUALIFIED_RETURNED_MODEL';states[label]=result['state'];reports[label]=result['report']
            Q.atomic_json(directory/'fit_result.json',dict(status='ALL_REQUIRED_ARMS_LOCALLY_QUALIFIED',states=states,reports=reports,panel=card['panel'],returned_dependency_reuse=True,parent_card=card['parent_card'],no_trainer_resume=True))
        monitor=directory/('monitor_'+arm);monitor.mkdir();cap=45 if arm=='query' else card['phase_seconds'][arm]+15;phase_deadline=min(deadline-5,time.monotonic()+cap)
        result=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_remaining_arms_v042','--card',a.card,'--sha',a.sha,'--worker',arm,'--deadline',str(phase_deadline)],monitor,phase_deadline,3*Q.GIB,2*Q.GIB);phases.append(dict(arm=arm,**result))
        if result['status']!='CHILD_EXITED' or result['returncode']!=0:
            Q.atomic_json(directory/'supervisor_terminal.json',dict(status='TERMINAL_NO_NEXT_PHASE',phases=phases,query_RNA_reads=0));return 2
    if Q.host_available_bytes()<2*Q.GIB or time.monotonic()>=deadline:raise MemoryError('score reserve/deadline')
    score=M.score(card,directory);Q.atomic_json(directory/'supervisor_terminal.json',dict(status='COMPLETE_SMALL_REAL_COMPARISON',phases=phases,result=score));print(json.dumps(score));return 0
if __name__=='__main__':raise SystemExit(main())
