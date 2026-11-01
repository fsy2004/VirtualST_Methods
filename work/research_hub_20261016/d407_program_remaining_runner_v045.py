"""Remaining-only SAME programme comparison; exact A1/C reuse without optimization."""
import argparse,json,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_scene_minimum_runner_v044c as C
R=C.R;Q=C.Q;D=C.D;CASES=C.CASES
from work.research_hub_20261016.d407_execution_identity_v045 import identity
from work.research_hub_20261016 import d407_program_report_io_v044d as IO
R.identity=identity

def checked(c):
    validate_reuse(c)
    R.identity(c);R.check_sources(c['source_pins'])
    R.require(c['status']=='ROOT_FROZEN_NATIVE_PROGRAM_V044D' and c['root_execution_approved'] is True and c['variant']=='EXACT_JOINT_NATIVE_PROGRAM_R2_FAST_V044D','new native-program release')
    R.require(c['cases']==list(CASES) and c['roi']==36 and len(c['panel'])==256 and c['seed']==405,'same scientific scope')
    R.require({a['id']:a['config']['mode'] for a in c['arms']}==dict(C='joint',G='mean_only',P='poisson',C0='no_nuisance',S='reference_scene_local',R='reference_count',F='reference_linear',M='mean'),'eight prespecified arms')
    required={'d407_program_minimum_runner_v044d.py','d407_native_program_v044d_fast.py','d407_native_program_v044d.py','d407_program_bounded_solver_v044d.py','d407_scene_minimum_runner_v044c.py','d407_scene_transfer_v044c_r5.py','d407_scene_transfer_v044c_r4.py','d407_scene_transfer_v044c_r3.py','d407_scene_transfer_v044c.py','d407_motif_minimum_runner_v044b.py','d407_execution_identity_v044a.py','d407_count_native_v044a.py','d407_count_native_v043g.py','d407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py'}
    R.require({'work/research_hub_20261016/'+p for p in required}|{'tools/research_hub_20261016/scientific_loop_graph.py'}<={p['path'] for p in c['source_pins']},'complete pinned programme/parent closure')
    R.require({'work/research_hub_20261016/d407_program_remaining_runner_v045.py','work/research_hub_20261016/d407_execution_identity_v045.py','work/research_hub_20261016/d407_program_report_io_v044d.py'}<={p['path'] for p in c['source_pins']},'fresh V045 source closure')
    for case in CASES:R.require(c['folds'][case]['train']==[x for x in CASES if x!=case] and len(c['ids'][case])==36,'fold patient boundaries')
    R.require(0<c['hard_seconds']<=3600 and 0<c['fit_seconds']<=300 and 0<c['query_seconds']<=30,'resource caps')


def validate_reuse(c):
    r=c['completed_model_reuse'];old=R.read_json(R.pin(r['original_card']));receipt=R.read_json(R.pin(r['qualification']))
    R.require(old['output']=='work/research_hub_20261016/d407_native_program_local_v044d/run01' and old['seed']==c['seed'] and old['panel']==c['panel'] and old['ids']==c['ids'] and old['folds']==c['folds'] and old['arms']==c['arms'],'same frozen scientific comparison')
    R.require(receipt['status']=='PASS' and receipt['worker']['no_optimizer_called'] and receipt['worker']['no_probe_adopted'] and receipt['worker']['raw_theta_exactly_preserved'] and receipt['worker']['decoded_model_parameters_bitwise_equal'] and all(receipt['worker']['source_preprocessing_bitwise_equal'].values()),'exact read-only recovered qualification')
    w=receipt['worker'];R.require(w['model_arrays']=={k:r['state_arrays'][k] for k in ('path','sha256')} and w['model_meta']=={k:r['state_meta'][k] for k in ('path','sha256')},'recovered seals')
    R.pin(r['state_arrays']);R.pin(r['state_meta']);R.require(w['recovered_report']['original_optimizer_trace_available'] is False and w['recovered_report']['original_worker_success'] is False,'missing history explicit')
    R.qualified(w['recovered_report'],next(a for a in c['arms'] if a['id']=='C'))
    return w['recovered_report']

def reference_scene(fields,config):
    from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as S
    p=config['parent'];card=R.read_json(R.pin(p['card']));meta=R.read_json(R.pin(p['state_meta']));r=R.read_json(R.pin(p['fit_result']));arrays=R.load_npz(R.pin(p['state_arrays']))
    source='work/research_hub_20261016/d407_scene_transfer_v044c_r5.py';expected='49b0619bd97a3773eacdef6b042d82b2ccc2df0f3988e30284e20e0174e192e3'
    R.require(Q.sha(ROOT/source)==expected==p['source_sha256'] and any(x['path']==source and x['sha256']==expected for x in card['source_pins']),'registered R5 source')
    R.require(card['status']=='ROOT_FROZEN_SCENE_TRANSFER_R5_V044C' and card['panel']==config['panel'] and card['seed']==405 and card['roi']==36,'registered scene card')
    case=p['outer_case'];R.require(card['folds'][case]['train']==[f['case'] for f in fields]==meta['source_cases'] and meta['source_ids']==[list(f['ids']) for f in fields],'scene fitting-only patient/ID ancestry')
    arm=next(x for x in card['arms'] if x['id']==p['arm_id']);R.require(p['arm_id']=='G' and arm['config']['mode']==meta['mode']=='local' and meta['fit_version']==S.VERSION,'exact strongest local variant')
    R.require(meta['schema']==S.S.SCHEMA and meta['panel']==config['panel'] and all(f['bank']==meta['bank'] for f in fields) and Q.sha(Path(meta['bank']))==meta['bank_sha256'],'scene sameH/panel')
    rr=r['report'];R.require(r['status']=='QUALIFIED_RETURNED_MODEL' and rr['status']=='QUALIFIED' and rr['learning_complete'] is True and rr['probe']['all_trials_completed'] is True and rr['probe']['maximum_relative_selection_decrease']<=1e-4 and rr['accepted_steps']<=100,'scene exact numerical qualification')
    R.require(r['arrays']['sha256']==p['state_arrays']['sha256'] and r['meta_sha256']==p['state_meta']['sha256'],'scene predictor seals')
    base=(ROOT/card['output']/case/'G_fit').resolve();R.require(all(R.pin(p[k]).parent==base for k in ('fit_result','state_arrays','state_meta')),'exact original local model paths')
    return dict(arrays=arrays,meta=meta),dict(status='QUALIFIED',reuse='EXACT_FROZEN_R5_LOCAL_G',parent=p,reference_validated=1,original_fitting_qualification=rr['qualification'])

def worker(sp,sha):
    R.require(Q.sha(sp)==sha,'ticket pin');s=R.read_json(sp);R.require(s['parent_pid']==os.getppid(),'owned child');R.identity(s);R.check_sources(s['source_pins'])
    import numpy as np
    from work.research_hub_20261016 import d407_native_program_v044d_fast as P
    from work.research_hub_20261016 import d407_count_native_v044a as G
    from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as S5
    H=P.H;F=G.F;directory=sp.parent;case=s['case'];config=dict(s['arm']['config'],panel=s['panel']);mode=config['mode'];bank=R.read_json(Path(s['bank']))
    def h(c):return dict(case=c,ids=tuple(s['ids'][c]),rows=[i for i,v in enumerate(bank['cases']) if v==c],bank=s['bank'])
    if s['phase']=='fit':
        with np.load(R.pin(s['packet']),allow_pickle=False) as a:
            R.require(case+'_y' not in a.files and a['panel'].tolist()==s['panel'],'train-only packet');fields=[]
            for c in s['train']:
                f=h(c);R.require(a[c+'_ids'].tolist()==list(f['ids']),'RNA/H IDs');f.update(y=a[c+'_y'].copy(),mask=a[c+'_mask'].copy());fields.append(f)
        if mode=='reference_scene_local':state,report=reference_scene(fields,dict(config,parent=s['parent']))
        elif mode=='reference_count':state,report=C.B.reference_count(fields,dict(config,parent=s['parent']))
        elif mode=='reference_linear':state,report=G.reference_state(fields,dict(config,parent=s['parent']))
        elif mode=='mean':state,report=F.fit_mean(fields,config)
        else:
            config['solver_seconds']=min(240.,s['deadline']-time.monotonic()-5.)
            if config['solver_seconds']<=30:
                Q.atomic_json(directory/'fit_result.json',dict(status='OPTIMIZATION_INCOMPLETE_TIME',reason='No time for required qualification reserve',query_numeric_target_read=False));return 2
            state,report=P.fit(fields,config)
        R.finite_json(report)
        report=IO.persist_report(report,directory/'full_fit_report.json.gz',private_root=directory,required_paths=[b['path'] for b in s['arm']['diagnostic_bounds']],provenance=dict(kind='NEW_REMAINING_COLD_WRAPPER',case=case,arm=s['arm']['id'],original_failure_disclosed=True)) if report['status']=='QUALIFIED' else IO.persist_report(report,directory/'full_fit_report.json.gz',private_root=directory,provenance=dict(kind='FAILED_REMAINING_WRAPPER'))
        if state is None or report['status']!='QUALIFIED':
            result=dict(status=report['status'],report=report,query_numeric_target_read=False)
            if state is not None:result['partial_arrays']=R.save_npz(directory/'partial_state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'partial_state_meta.json',state['meta'])
            Q.atomic_json(directory/'fit_result.json',result);return 2
        R.qualified(report,s['arm']);rec=R.save_npz(directory/'state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'state_meta.json',state['meta']);Q.atomic_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,arrays=rec,meta_sha256=Q.sha(directory/'state_meta.json')))
    else:
        def nofit(*a,**kw):raise RuntimeError('saved point query forbids fitting/likelihood/posterior/source RNA access')
        P.fit=P.evaluate=P.evaluate_value=P.likelihood_details=P.P.fit=P.P.prepare_problem=P.P.evaluate=P.P.likelihood_details=P.P.patient_marginal=nofit
        S5.fit=S5.optimize=S5.S.fit=S5.S.optimize=S5.S.prepare_training=S5.S.count_field=G.fit=G.optimize=G.count_head=G.compile_bank=F.fit=H.fit=H.fit_once=nofit
        state=dict(arrays=R.load_npz(R.pin(s['state_arrays'])),meta=R.read_json(R.pin(s['state_meta'])))
        module=S5 if mode=='reference_scene_local' else G if mode=='reference_count' else F if mode in ('reference_linear','mean') else P
        prediction=module.predict(state,h(case),config);R.require(prediction.shape==(36,256) and np.isfinite(prediction).all() and (prediction>=0).all(),'native mean H-only query')
        rec=R.save_npz(directory/'prediction.npz',prediction=prediction,ids=np.array(s['ids'][case]),panel=np.array(s['panel']));Q.atomic_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=s['arm']['id'],card_sha256=s['card_sha256'],artifact=rec))
    R.require(time.monotonic()<s['deadline'],'owned deadline');return 0

def execute(c):
    checked(c);out=R.path(c['output']);R.require(not out.exists(),'exclusive new programme output');out.mkdir(parents=True);deadline=time.monotonic()+c['hard_seconds'];phases=[]
    try:
        reuse=D.verify_bank_reuse(dict(c,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'));Q.atomic_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fd=out/case;fd.mkdir()
            for arm in c['arms']:
                for phase in ('fit','query'):
                    if case=='A1' and arm['id']=='C' and phase=='fit':
                        recovered=validate_reuse(c);pd=fd/'C_fit';pd.mkdir()
                        Q.atomic_json(pd/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=recovered,reuse=c['completed_model_reuse'],original_trace='MISSING_NOT_RECONSTRUCTED',optimizer_called=False))
                        phases.append(dict(case=case,arm='C',phase='REUSE_COMPLETED_MODEL',optimizer_calls=0));continue
                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();end=min(deadline,time.monotonic()+c['fit_seconds' if phase=='fit' else 'query_seconds']);R.require(end>time.monotonic() and Q.host_available_bytes()>=2*Q.GIB,'live resource admission')
                    spec={k:c[k] for k in ('owner','epoch','execution_identity','source_pins','ids','panel')};spec.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=c['_sha'])
                    key={'reference_scene_local':'scene_parents','reference_count':'count_parents','reference_linear':'parents'}.get(arm['config']['mode'])
                    if key:spec['parent']=c[key][case]
                    if phase=='fit':spec.update(train=c['folds'][case]['train'],packet=c['folds'][case]['packet'])
                    else:
                        f=fd/(arm['id']+'_fit');r=R.read_json(f/'fit_result.json');R.qualified(r['report'],arm);spec.update(state_arrays=c['completed_model_reuse']['state_arrays'],state_meta=c['completed_model_reuse']['state_meta']) if case=='A1' and arm['id']=='C' else spec.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))
                    sp=pd/'worker_spec.json';Q.atomic_json(sp,spec);v=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_program_remaining_runner_v045','--worker',sp.relative_to(ROOT).as_posix(),'--sha',Q.sha(sp)],pd,end,3*Q.GIB,2*Q.GIB);phases.append(dict(case=case,arm=arm['id'],phase=phase,**v));R.require(v['status']=='CHILD_EXITED' and v['returncode']==0,'terminal phase, no next action')
        seals=R.collect_seals(c);Q.atomic_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=c['_sha'],seals=seals));result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as exc:result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(exc))
    Q.atomic_json(out/'supervisor_terminal.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--sha',required=True);p.add_argument('--card');p.add_argument('--mode',choices=('run','score','recheck'),default='run');p.add_argument('--output');a=p.parse_args()
    if a.worker:return worker(R.path(a.worker),a.sha)
    if a.mode=='recheck':print(json.dumps(R.recheck(a.output)));return 0
    cp=R.path(a.card);R.require(Q.sha(cp)==a.sha,'prospective programme card');c=R.read_json(cp);c['_sha']=a.sha;checked(c);r=execute(c) if a.mode=='run' else R.score(c);print(json.dumps(r,allow_nan=False));return 2 if r['status']=='TERMINAL_NO_SCORE' else 0
if __name__=='__main__':raise SystemExit(main())
