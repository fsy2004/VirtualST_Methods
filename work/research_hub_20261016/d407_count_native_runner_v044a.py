"""NEW G count-native patient-operator controller; reuse immutable H, never re-run image forward."""
import argparse,json,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_whole_histology_runner_v043d as D
R=D.R;Q=R.Q;CASES=R.CASES
from work.research_hub_20261016.d407_execution_identity_v044a import identity
R.identity=identity

def checked(c):
    R.identity(c);R.check_sources(c['source_pins'])
    R.require(c['status']=='ROOT_FROZEN_COUNT_NATIVE_V044A' and c['root_execution_approved'] is True and c['variant']=='SOFTPLUS_COUNT_PATIENT_BANK_V044A','NEW G count release')
    R.require(c['cases']==list(CASES) and c['roi']==36 and len(c['panel'])==256 and c['seed']==405,'same locked scientific scope')
    R.require(len(c['arms'])==5 and {a['config']['mode'] for a in c['arms']}=={'transfer','generic','frozen','reference','mean'},'G five prespecified count/control arms')
    R.require(len({a['id'] for a in c['arms']})==5 and sum(a['role']=='candidate' for a in c['arms'])==1,'explicit distinct arm roles')
    required={'work/research_hub_20261016/'+f for f in ('d407_count_native_v044a.py','d407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_count_native_runner_v044a.py','d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py')}
    required.add('work/research_hub_20261016/d407_execution_identity_v044a.py');required.add('tools/research_hub_20261016/scientific_loop_graph.py');R.require(required<={p['path'] for p in c['source_pins']},'pinned import closure')
    for case in CASES:R.require(c['folds'][case]['train']==[x for x in CASES if x!=case] and len(c['ids'][case])==36,'train2 split')
    R.require(c['truth_audit']['path']=='work/research_hub_20261016/d405_fitting_payload_v039.json','original truth source')
    R.require(0<c['hard_seconds']<=3600 and 0<c['fit_seconds']<=300 and 0<c['query_seconds']<=30,'finite resource caps')

def worker(sp,sha):
    R.require(Q.sha(sp)==sha,'ticket pin');s=R.read_json(sp);R.require(s['parent_pid']==os.getppid(),'owned child');R.identity(s);R.check_sources(s['source_pins'])
    import numpy as np
    from work.research_hub_20261016 import d407_count_native_v044a as E
    H=E.H;module=E
    bank=R.read_json(Path(s['bank']));directory=sp.parent;case=s['case'];config=dict(s['arm']['config'],panel=s['panel'])
    if config['mode'] =='reference':config['parent']=s['parent']
    def h(c):return dict(case=c,ids=tuple(s['ids'][c]),rows=[i for i,v in enumerate(bank['cases']) if v==c],bank=s['bank'])
    if s['phase']=='fit':
        with np.load(R.pin(s['packet']),allow_pickle=False) as a:
            R.require(case+'_y' not in a.files and a['panel'].tolist()==s['panel'],'train-only packet')
            fields=[]
            for c in s['train']:
                f=h(c);R.require(a[c+'_ids'].tolist()==list(f['ids']),'H/count IDs');f.update(y=a[c+'_y'].copy(),mask=a[c+'_mask'].copy());fields.append(f)
        config['solver_seconds']=min(config.get('solver_seconds',s['deadline']-time.monotonic()-5),s['deadline']-time.monotonic()-5)
        try:state,report=module.fit(fields,config)
        except E.HeadIncomplete as exc:
            Q.atomic_json(directory/'fit_result.json',dict(status='OPTIMIZATION_INCOMPLETE',phase='COUNT_HEAD_OR_ADJOINT',error=str(exc),query_numeric_target_read=False));return 2
        R.finite_json(report);rec=R.save_npz(directory/'state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'state_meta.json',state['meta']);Q.atomic_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL' if report['status']=='QUALIFIED' else 'OPTIMIZATION_INCOMPLETE',report=report,arrays=rec,meta_sha256=Q.sha(directory/'state_meta.json')))
        if report['status']!='QUALIFIED':return 2
        R.qualified(report,s['arm'])
    else:
        def nofit(*a,**kw):raise RuntimeError('saved query forbids fits/solves')
        E.fit=E.optimize=E.compile_bank=E.count_head=E.F.fit=E.E.fit=E.E.ridge=H.fit=H.fit_once=nofit
        state=dict(arrays=R.load_npz(R.pin(s['state_arrays'])),meta=R.read_json(R.pin(s['state_meta'])))
        p=module.predict(state,h(case),config);R.require(p.shape==(36,256) and np.isfinite(p).all() and (p>=0).all(),'native query')
        rec=R.save_npz(directory/'prediction.npz',prediction=p,ids=np.array(s['ids'][case]),panel=np.array(s['panel']));Q.atomic_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=s['arm']['id'],card_sha256=s['card_sha256'],artifact=rec))
    R.require(time.monotonic()<s['deadline'],'owned deadline');return 0

def execute(c):
    checked(c);out=R.path(c['output']);R.require(not out.exists(),'NEW exclusive G output');out.mkdir(parents=True);deadline=time.monotonic()+c['hard_seconds'];phases=[]
    try:
        reuse=D.verify_bank_reuse(dict(c,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'));Q.atomic_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fd=out/case;fd.mkdir()
            for arm in c['arms']:
                for phase in ('fit','query'):
                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();end=min(deadline,time.monotonic()+c['fit_seconds' if phase=='fit' else 'query_seconds'])
                    R.require(end>time.monotonic() and Q.host_available_bytes()>=2*Q.GIB,'live admission')
                    s={k:c[k] for k in ('owner','epoch','execution_identity','source_pins','ids','panel')};
                    if arm['config']['mode'] =='reference':s['parent']=c['parents'][case]
                    s.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=c['_sha'])
                    if phase=='fit':s.update(train=c['folds'][case]['train'],packet=c['folds'][case]['packet'],parent=c['parents'][case])
                    else:
                        f=fd/(arm['id']+'_fit');r=R.read_json(f/'fit_result.json');R.qualified(r['report'],arm);s.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))
                    sp=pd/'worker_spec.json';Q.atomic_json(sp,s);v=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_count_native_runner_v044a','--worker',sp.relative_to(ROOT).as_posix(),'--sha',Q.sha(sp)],pd,end,3*Q.GIB,2*Q.GIB);phases.append(dict(case=case,arm=arm['id'],phase=phase,**v));R.require(v['status']=='CHILD_EXITED' and v['returncode']==0,'terminal phase, no next action')
        seals=R.collect_seals(c);Q.atomic_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=c['_sha'],seals=seals));result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as exc:result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(exc))
    Q.atomic_json(out/'supervisor_terminal.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--sha',required=True);p.add_argument('--card');p.add_argument('--mode',choices=('run','score','recheck'),default='run');p.add_argument('--output');a=p.parse_args()
    if a.worker:return worker(R.path(a.worker),a.sha)
    if a.mode=='recheck':print(json.dumps(R.recheck(a.output)));return 0
    cp=R.path(a.card);R.require(Q.sha(cp)==a.sha,'prospective card pin');c=R.read_json(cp);c['_sha']=a.sha;checked(c)
    result=execute(c) if a.mode=='run' else R.score(c);print(json.dumps(result,allow_nan=False));return 2 if result['status']=='TERMINAL_NO_SCORE' else 0
if __name__=='__main__':raise SystemExit(main())
