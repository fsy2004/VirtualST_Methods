"""Prospective full-pooled motif/interface contrast, with frozen strong references."""
import argparse,json,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_whole_histology_runner_v043d as D
from work.research_hub_20261016.d407_execution_identity_v044a import identity
R=D.R;Q=R.Q;CASES=R.CASES;R.identity=identity

def checked(c):
    R.identity(c);R.check_sources(c['source_pins'])
    R.require(c['status']=='ROOT_FROZEN_MOTIF_INTERFACE_V044B' and c['root_execution_approved'] is True and c['variant']=='JOINT_MOTIF_INTERFACE_POOLED_V044B','new pooled motif release')
    R.require(c['cases']==list(CASES) and c['roi']==36 and len(c['panel'])==256 and c['seed']==405,'same scientific scope')
    R.require({a['id']:a['config']['mode'] for a in c['arms']}==dict(C='full_pooled',C0='abundance_context_pooled',K='motif_krr',P='reference_count',R='reference_linear',M='mean'),'six prespecified arms, no routed fallback')
    R.require(sum(a['role']=='candidate' for a in c['arms'])==1 and c['arms'][0]['id']=='C','one prospective candidate')
    required={'d407_motif_interface_v044b.py','d407_motif_krr_reference_v044b.py','d407_motif_minimum_runner_v044b.py','d407_execution_identity_v044a.py','d407_count_native_v044a.py','d407_count_native_v043g.py','d407_patient_operator_v043f.py','d407_joint_native_v043e.py','d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py'}
    R.require({'work/research_hub_20261016/'+f for f in required}|{'tools/research_hub_20261016/scientific_loop_graph.py'}<={p['path'] for p in c['source_pins']},'pinned import closure')
    for case in CASES:R.require(c['folds'][case]['train']==[x for x in CASES if x!=case] and len(c['ids'][case])==36,'train2 split')
    R.require(c['truth_audit']['path']=='work/research_hub_20261016/d405_fitting_payload_v039.json','original truth source')
    R.require(0<c['hard_seconds']<=3600 and 0<c['fit_seconds']<=300 and 0<c['query_seconds']<=30,'resource caps')

def reference_count(fields,config):
    from work.research_hub_20261016 import d407_count_native_v044a as G
    p=config['parent'];card=R.read_json(R.pin(p['card']));meta=R.read_json(R.pin(p['state_meta']));r=R.read_json(R.pin(p['fit_result']));arrays=R.load_npz(R.pin(p['state_arrays']))
    source='work/research_hub_20261016/d407_count_native_v044a.py'
    expected='83a1a90414ed12d9f344760d03e26fa81103e30cf28a56e1ded0848a1ba9d0d9'
    R.require(Q.sha(ROOT/source)==expected==p['source_sha256'] and any(x['path']==source and x['sha256']==expected for x in card['source_pins']),'frozen count source')
    R.require(card['status']=='ROOT_FROZEN_COUNT_NATIVE_V044A' and card['panel']==config['panel'] and card['seed']==405 and card['roi']==36,'registered count card')
    case=p['outer_case'];R.require(card['folds'][case]['train']==[f['case'] for f in fields]==meta['source_cases'] and meta['source_ids']==[list(f['ids']) for f in fields],'count patient and ID ancestry')
    arm=next(x for x in card['arms'] if x['id']==p['arm_id']);R.require(p['arm_id']=='C' and arm['config']['mode']==meta['mode']=='transfer','exact new G candidate strongest reference')
    R.require(meta['schema']=='d407.count_native.relative_baseline.v043g' and meta['panel']==config['panel'] and all(f['bank']==meta['bank'] for f in fields) and Q.sha(Path(meta['bank']))==meta['bank_sha256'],'count reference H/panel')
    R.require(r['status']=='QUALIFIED_RETURNED_MODEL' and r['report']['probe']['all_trials_completed'] is True and r['report']['probe']['maximum_raw_risk_scaled_decrease']<=1e-4,'qualified count reference')
    R.require(r['arrays']['sha256']==p['state_arrays']['sha256'] and r['meta_sha256']==p['state_meta']['sha256'],'count state seals')
    base=(ROOT/card['output']/case/'C_fit').resolve();R.require(all(R.pin(p[k]).parent==base for k in ('fit_result','state_arrays','state_meta')),'exact original count terminal paths')
    for k,v in arm['config'].items():R.require(meta['config'].get(k)==v,'frozen count config '+k)
    return dict(arrays=arrays,meta=meta),dict(status='QUALIFIED',reuse='EXACT_FROZEN_G_RUN02_C',parent=p,maximum_spd_residual=0.,final_head_residual=r['report']['final_head_residual'])

def worker(sp,sha):
    R.require(Q.sha(sp)==sha,'ticket pin');s=R.read_json(sp);R.require(s['parent_pid']==os.getppid(),'owned child');R.identity(s);R.check_sources(s['source_pins'])
    import numpy as np
    from work.research_hub_20261016 import d407_motif_interface_v044b as M
    from work.research_hub_20261016 import d407_motif_krr_reference_v044b as K
    from work.research_hub_20261016 import d407_count_native_v044a as G
    H=M.H;F=G.F;directory=sp.parent;case=s['case'];config=dict(s['arm']['config'],panel=s['panel']);mode=config['mode'];bank=R.read_json(Path(s['bank']))
    def h(c):return dict(case=c,ids=tuple(s['ids'][c]),rows=[i for i,v in enumerate(bank['cases']) if v==c],bank=s['bank'])
    if s['phase']=='fit':
        with np.load(R.pin(s['packet']),allow_pickle=False) as a:
            R.require(case+'_y' not in a.files and a['panel'].tolist()==s['panel'],'train-only packet');fields=[]
            for c in s['train']:
                f=h(c);R.require(a[c+'_ids'].tolist()==list(f['ids']),'H/count IDs');f.update(y=a[c+'_y'].copy(),mask=a[c+'_mask'].copy());fields.append(f)
        try:
            if mode=='reference_count':state,report=reference_count(fields,dict(config,parent=s['parent']))
            elif mode=='reference_linear':state,report=G.reference_state(fields,dict(config,parent=s['parent']))
            elif mode=='mean':state,report=F.fit_mean(fields,config)
            else:state,report=(K if mode=='motif_krr' else M).fit(fields,config)
        except (M.FitIncomplete,K.M.FitIncomplete) as exc:
            Q.atomic_json(directory/'fit_result.json',dict(status='OPTIMIZATION_INCOMPLETE',error=str(exc),query_numeric_target_read=False));return 2
        R.finite_json(report);rec=R.save_npz(directory/'state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'state_meta.json',state['meta']);Q.atomic_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL' if report['status']=='QUALIFIED' else 'OPTIMIZATION_INCOMPLETE',report=report,arrays=rec,meta_sha256=Q.sha(directory/'state_meta.json')));R.qualified(report,s['arm'])
    else:
        def nofit(*a,**kw):raise RuntimeError('saved query forbids fitting')
        M.fit=M._fit_fixed=M.solve_head=K.fit=K._fit_fixed=K.solve_head=G.fit=G.optimize=G.count_head=G.compile_bank=F.fit=H.fit=H.fit_once=nofit
        state=dict(arrays=R.load_npz(R.pin(s['state_arrays'])),meta=R.read_json(R.pin(s['state_meta'])))
        module=K if mode=='motif_krr' else G if mode=='reference_count' else F if mode in ('reference_linear','mean') else M
        pred=module.predict(state,h(case),config);R.require(pred.shape==(36,256) and np.isfinite(pred).all() and (pred>=0).all(),'native H-only query')
        rec=R.save_npz(directory/'prediction.npz',prediction=pred,ids=np.array(s['ids'][case]),panel=np.array(s['panel']));Q.atomic_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=s['arm']['id'],card_sha256=s['card_sha256'],artifact=rec))
    R.require(time.monotonic()<s['deadline'],'owned deadline');return 0

def execute(c):
    checked(c);out=R.path(c['output']);R.require(not out.exists(),'new exclusive output');out.mkdir(parents=True);deadline=time.monotonic()+c['hard_seconds'];phases=[]
    try:
        reuse=D.verify_bank_reuse(dict(c,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D'));Q.atomic_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        for case in CASES:
            fd=out/case;fd.mkdir()
            for arm in c['arms']:
                for phase in ('fit','query'):
                    R.identity(c);R.check_sources(c['source_pins']);pd=fd/(arm['id']+'_'+phase);pd.mkdir();end=min(deadline,time.monotonic()+c['fit_seconds' if phase=='fit' else 'query_seconds']);R.require(end>time.monotonic() and Q.host_available_bytes()>=2*Q.GIB,'live admission')
                    s={k:c[k] for k in ('owner','epoch','execution_identity','source_pins','ids','panel')}
                    s.update(bank=bank,arm=arm,case=case,phase=phase,parent_pid=os.getpid(),deadline=end,card_sha256=c['_sha'])
                    if arm['config']['mode']=='reference_count':s['parent']=c['count_parents'][case]
                    elif arm['config']['mode']=='reference_linear':s['parent']=c['parents'][case]
                    if phase=='fit':s.update(train=c['folds'][case]['train'],packet=c['folds'][case]['packet'])
                    else:
                        f=fd/(arm['id']+'_fit');r=R.read_json(f/'fit_result.json');R.qualified(r['report'],arm);s.update(state_arrays=dict(path=(f/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=r['arrays']['sha256']),state_meta=dict(path=(f/'state_meta.json').relative_to(ROOT).as_posix(),sha256=r['meta_sha256']))
                    sp=pd/'worker_spec.json';Q.atomic_json(sp,s);v=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_motif_minimum_runner_v044b','--worker',sp.relative_to(ROOT).as_posix(),'--sha',Q.sha(sp)],pd,end,3*Q.GIB,2*Q.GIB);phases.append(dict(case=case,arm=arm['id'],phase=phase,**v));R.require(v['status']=='CHILD_EXITED' and v['returncode']==0,'terminal phase, no next action')
        seals=R.collect_seals(c);Q.atomic_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=c['_sha'],seals=seals));result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as exc:result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(exc))
    Q.atomic_json(out/'supervisor_terminal.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--sha',required=True);p.add_argument('--card');p.add_argument('--mode',choices=('run','score','recheck'),default='run');p.add_argument('--output');a=p.parse_args()
    if a.worker:return worker(R.path(a.worker),a.sha)
    if a.mode=='recheck':print(json.dumps(R.recheck(a.output)));return 0
    cp=R.path(a.card);R.require(Q.sha(cp)==a.sha,'prospective card pin');c=R.read_json(cp);c['_sha']=a.sha;checked(c);r=execute(c) if a.mode=='run' else R.score(c);print(json.dumps(r,allow_nan=False));return 2 if r['status']=='TERMINAL_NO_SCORE' else 0
if __name__=='__main__':raise SystemExit(main())
