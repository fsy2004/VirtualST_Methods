"""Single prospective minimum of the complete native molecular-scene operation."""
import argparse,json,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_motif_minimum_runner_v044b as B
R=B.R;Q=B.Q;D=B.D;CASES=B.CASES

def checked(c):
    R.identity(c);R.check_sources(c['source_pins'])
    R.require(c['status']=='ROOT_FROZEN_SCENE_TRANSFER_R5_V044C' and c['root_execution_approved'] is True and c['variant']=='DENOISED_MOLECULAR_FIELD_SCENE_R5_V044C','new complete scene R5 release')
    R.require(c['cases']==list(CASES) and c['roi']==36 and len(c['panel'])==256 and c['seed']==405,'same scientific input scope')
    R.require({a['id']:a['config']['mode'] for a in c['arms']}==dict(C='scene',G='local',C0='unsmoothed',P='reference_count',R='reference_linear',M='mean'),'six preregistered arms, no variant fallback')
    R.require(c['arms'][0]['id']=='C' and sum(a['role']=='candidate' for a in c['arms'])==1,'one candidate')
    required={'d407_scene_transfer_v044c.py','d407_scene_transfer_v044c_r3.py','d407_scene_transfer_v044c_r4.py','d407_scene_transfer_v044c_r5.py','d407_scene_minimum_runner_v044c.py','d407_motif_minimum_runner_v044b.py','d407_execution_identity_v044a.py','d407_count_native_v044a.py','d407_count_native_v043g.py','d407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py'}
    R.require({'work/research_hub_20261016/'+p for p in required}|{'tools/research_hub_20261016/scientific_loop_graph.py'}<={p['path'] for p in c['source_pins']},'pinned entire actual import closure')
    for case in CASES:R.require(c['folds'][case]['train']==[x for x in CASES if x!=case] and len(c['ids'][case])==36,'fold patient boundaries')
    R.require(0<c['hard_seconds']<=3600 and 0<c['fit_seconds']<=300 and 0<c['query_seconds']<=30,'resource limits')

def worker(sp,sha):
    R.require(Q.sha(sp)==sha,'ticket pin');s=R.read_json(sp);R.require(s['parent_pid']==os.getppid(),'owned child');R.identity(s);R.check_sources(s['source_pins'])
    import numpy as np
    from work.research_hub_20261016 import d407_scene_transfer_v044c_r5 as S5
    from work.research_hub_20261016 import d407_count_native_v044a as G
    S=S5.S;H=S.H;F=G.F;directory=sp.parent;case=s['case'];config=dict(s['arm']['config'],panel=s['panel']);mode=config['mode'];bank=R.read_json(Path(s['bank']))
    def h(c):return dict(case=c,ids=tuple(s['ids'][c]),rows=[i for i,v in enumerate(bank['cases']) if v==c],bank=s['bank'])
    if s['phase']=='fit':
        with np.load(R.pin(s['packet']),allow_pickle=False) as a:
            R.require(case+'_y' not in a.files and a['panel'].tolist()==s['panel'],'train-only counts packet');fields=[]
            for c in s['train']:
                f=h(c);R.require(a[c+'_ids'].tolist()==list(f['ids']),'H/count identity');f.update(y=a[c+'_y'].copy(),mask=a[c+'_mask'].copy());fields.append(f)
        if mode=='reference_count':state,report=B.reference_count(fields,dict(config,parent=s['parent']))
        elif mode=='reference_linear':state,report=G.reference_state(fields,dict(config,parent=s['parent']))
        elif mode=='mean':state,report=F.fit_mean(fields,config)
        else:
            config['solver_seconds']=min(240.,s['deadline']-time.monotonic()-5.)
            if config['solver_seconds']<=30:
                Q.atomic_json(directory/'fit_result.json',dict(status='OPTIMIZATION_INCOMPLETE',phase='NO_TIME_FOR_REQUIRED_PROBE_RESERVE',query_numeric_target_read=False));return 2
            state,report=S5.fit(fields,config)
            roots=[r['root'] for r in report.get('evaluation_receipts',[]) if r.get('root') is not None]
            report['maximum_gamma_root_tolerance_ratio']=max((r['residual']/r['tolerance'] for r in roots),default=0.)
        R.finite_json(report)
        if state is None or report['status']!='QUALIFIED':
            result=dict(status='OPTIMIZATION_INCOMPLETE',report=report,query_numeric_target_read=False)
            if state is not None:
                result['partial_arrays']=R.save_npz(directory/'partial_state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'partial_state_meta.json',state['meta'])
            Q.atomic_json(directory/'fit_result.json',result);return 2
        R.qualified(report,s['arm']);rec=R.save_npz(directory/'state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'state_meta.json',state['meta']);Q.atomic_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,arrays=rec,meta_sha256=Q.sha(directory/'state_meta.json')))
    else:
        def nofit(*a,**kw):raise RuntimeError('saved H-only query attempted fitting/source RNA reconstruction')
        S5.fit=S5.optimize=S.fit=S.optimize=S.prepare_training=S.count_field=S.source_fields=S._save_state=S._scaler=G.fit=G.optimize=G.count_head=G.compile_bank=F.fit=H.fit=H.fit_once=nofit
        state=dict(arrays=R.load_npz(R.pin(s['state_arrays'])),meta=R.read_json(R.pin(s['state_meta'])))
        module=G if mode=='reference_count' else F if mode in ('reference_linear','mean') else S5
        pred=module.predict(state,h(case),config);R.require(pred.shape==(36,256) and np.isfinite(pred).all() and (pred>=0).all(),'full scene raw native prediction')
        rec=R.save_npz(directory/'prediction.npz',prediction=pred,ids=np.array(s['ids'][case]),panel=np.array(s['panel']));Q.atomic_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=s['arm']['id'],card_sha256=s['card_sha256'],artifact=rec))
    R.require(time.monotonic()<s['deadline'],'owned deadline');return 0

def execute(c):
    checked(c);out=R.path(c['output']);R.require(not out.exists(),'exclusive new scientific output');out.mkdir(parents=True);deadline=time.monotonic()+c['hard_seconds'];phases=[]
    try:
        reuse=D.verify_bank_reuse(dict(c,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'));Q.atomic_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fd=out/case;fd.mkdir()
            for arm in c['arms']:
                for phase in ('fit','query'):
                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();end=min(deadline,time.monotonic()+c['fit_seconds' if phase=='fit' else 'query_seconds']);R.require(end>time.monotonic() and Q.host_available_bytes()>=2*Q.GIB,'live resource admission')
                    s={k:c[k] for k in ('owner','epoch','execution_identity','source_pins','ids','panel')};s.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=c['_sha'])
                    if arm['config']['mode']=='reference_count':s['parent']=c['count_parents'][case]
                    elif arm['config']['mode']=='reference_linear':s['parent']=c['parents'][case]
                    if phase=='fit':s.update(train=c['folds'][case]['train'],packet=c['folds'][case]['packet'])
                    else:
                        f=fd/(arm['id']+'_fit');r=R.read_json(f/'fit_result.json');R.qualified(r['report'],arm);s.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))
                    sp=pd/'worker_spec.json';Q.atomic_json(sp,s);v=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_minimum_runner_v044c','--worker',sp.relative_to(ROOT).as_posix(),'--sha',Q.sha(sp)],pd,end,3*Q.GIB,2*Q.GIB);phases.append(dict(case=case,arm=arm['id'],phase=phase,**v));R.require(v['status']=='CHILD_EXITED' and v['returncode']==0,'terminal phase, no next scientific action')
        seals=R.collect_seals(c);Q.atomic_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=c['_sha'],seals=seals));result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as exc:result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(exc))
    Q.atomic_json(out/'supervisor_terminal.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--sha',required=True);p.add_argument('--card');p.add_argument('--mode',choices=('run','score','recheck'),default='run');p.add_argument('--output');a=p.parse_args()
    if a.worker:return worker(R.path(a.worker),a.sha)
    if a.mode=='recheck':print(json.dumps(R.recheck(a.output)));return 0
    cp=R.path(a.card);R.require(Q.sha(cp)==a.sha,'prospective scientific card');c=R.read_json(cp);c['_sha']=a.sha;checked(c);r=execute(c) if a.mode=='run' else R.score(c);print(json.dumps(r,allow_nan=False));return 2 if r['status']=='TERMINAL_NO_SCORE' else 0
if __name__=='__main__':raise SystemExit(main())
