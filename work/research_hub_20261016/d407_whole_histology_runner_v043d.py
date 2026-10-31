"""NEW whole-H stream producer and fresh NumPy fitting/query controller.
No real computation is released by importing this source. Separate root score.
"""
import argparse,json,os,sys,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_minimum_runner_v043b as R
Q=R.Q;CASES=R.CASES

def checked(card):
    R.identity(card);R.check_sources(card['source_pins'])
    R.require(card['status']=='ROOT_FROZEN_WHOLE_H_V043D' and card['root_execution_approved'] is True,'prospective NEW full-H release')
    R.require(card['variant']=='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D' and card['cases']==list(CASES),'new fullH inventory')
    required={'work/research_hub_20261016/'+name for name in ('d407_whole_histology_v043d.py','d407_whole_histology_runner_v043d.py','d407_minimum_runner_v043b.py','d406_count_context_qualification_v041.py','d406_worker_contract_v042.py','d405_full_h_v039.py','d405_full_h_original14_v039.py')}
    required.update({'tools/research_hub_20261016/scientific_loop_graph.py','src/virtualst/native_image_learning/pretrained_tail.py','src/virtualst/native_image_learning/cache_io.py'})
    R.require(required<={p['path'] for p in card['source_pins']},'explicit source closure required')
    R.require(card['grid_order_assertion']=='ROWMAJOR_14x14_VERIFIED_CACHE_IO' and card['truth_audit']['path']=='work/research_hub_20261016/d405_fitting_payload_v039.json','explicit grid/source truth boundary')
    R.require(card['seed']==405 and card['roi']==36 and len(card['panel'])==256,'fixed same cohort/ROI/panel')
    R.require(0<card['hard_seconds']<=1200 and 0<card['fit_seconds']<=90 and 0<card['query_seconds']<=30,'unchanged global1200/fit90/query30 caps')
    R.require(len(card['arms'])==5 and len({a['id'] for a in card['arms']})==5 and sum(a['role']=='candidate' for a in card['arms'])==1,'distinct prespecified arms')
    R.require({a['config']['mode'] for a in card['arms']}=={'scattering','removal','moment','flattened','generic_pair'},'all matched wholeH arms')
    for c in CASES:
        R.require(card['folds'][c]['train']==[x for x in CASES if x!=c] and len(card['ids'][c])==36,'fixed train2/ROI36')
        R.pin(card['folds'][c]['packet'])

def verify_bank_reuse(card,constructed=False):
    """Validate a sealed H-only dependency, never a trainer/model resume."""
    import numpy as np
    rec=card['precomputed_H_bank'];bp=R.pin(rec)
    if not constructed:
        R.require(rec['path']=='work/research_hub_20261016/d407_whole_histology_local_v043d/run01/H_bank/bank.json','only exact preserved run01 producer bank')
    else:R.require(bp.is_relative_to(ROOT/'work/d407_whole_histology_constructed_v043d'),'constructed reuse namespace')
    m=R.read_json(bp);R.require(m['status']=='H_ONLY_BANK_SEALED' and m['variant']==card['variant'] and m['counts_read'] is False and m['parameters_unchanged'] is True,'sealed H-only producer state')
    R.require(m['original14_state_sha256']==rec['original14_state_sha256'],'original image-only state pin')
    expected_ids=[sid for c in CASES for sid in card['ids'][c]];expected_cases=[c for c in CASES for sid in card['ids'][c]]
    R.require(m['ids']==expected_ids and m['cases']==expected_cases,'exact ordered108 ID/case identity')
    R.require(m['context_weights']=='UNIFORM_196_IMAGE_GRID' and m['local_weights']=='PROVIDER_NORMALIZED_196' and m['grid']=='ROWMAJOR_14x14' and m['CLS']=='SEPARATE_FIRST_TOKEN','same role/weight/grid information')
    files={}
    for key in ('tokens','weights','positions'):
        r=m[key];p=bp.parent/r['file'];R.require(p.resolve().parent==bp.parent and Q.sha(p)==r['sha256'],'precomputed H member hash/path')
        a=np.load(p,mmap_mode='r',allow_pickle=False)
        if not constructed:
            shape={'tokens':(108,2,197,768),'weights':(108,196),'positions':(108,2)}[key]
            dtype={'tokens':np.dtype('float32'),'weights':np.dtype('float64'),'positions':np.dtype('float64')}[key]
            R.require(a.shape==shape and a.dtype==dtype,'precomputed H member shape/dtype')
        files[key]=dict(file=r['file'],sha256=r['sha256'],bytes=p.stat().st_size);del a
    R.require({p['case_id'] for p in m['provider_provenance']}==set(CASES),'all3 original provider ancestry')
    return dict(status='EXACT_SEALED_H_BANK_REUSED',path=str(bp),sha256=rec['sha256'],original14_state_sha256=m['original14_state_sha256'],files=files,producer_reexecuted=False,counts_read=False)


def producer(spec,directory):
    import numpy as np,torch
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_full_h_v039 import full_field_from_recovery
    from src.virtualst.native_image_learning.pretrained_tail import OriginalKaikoTail,tail_state_identity
    torch.set_num_threads(1)
    def guard():
        m=Q.stdlib_memory();R.require(time.monotonic()<spec['deadline'],'producer deadline')
        if m['private_bytes']>3*Q.GIB or m['available_bytes']<2*Q.GIB:raise MemoryError('private3GiB/OS2GiB')
    guard();state,origin,ancestry=load_original14();model=OriginalKaikoTail(attention_backend='manual');model.initialize_original(state,origin);model.eval();model.requires_grad_(False);del state
    initial=tail_state_identity(dict(model.named_parameters()));guard()
    n=sum(len(spec['ids'][c]) for c in CASES)
    tokens=np.lib.format.open_memmap(directory/'tokens.npy',mode='w+',dtype=np.float32,shape=(n,2,197,768))
    weights=np.lib.format.open_memmap(directory/'weights.npy',mode='w+',dtype=np.float64,shape=(n,196))
    positions=np.lib.format.open_memmap(directory/'positions.npy',mode='w+',dtype=np.float64,shape=(n,2))
    ids=[];cases=[];provenance=[];cursor=0
    recovery=spec['recovery'];audit=spec['H_audit'];R.pin(recovery);R.pin(audit)
    with torch.inference_mode():
        for case in CASES:
            f=full_field_from_recovery(repository_root=ROOT,recovery_path=recovery['path'],expected_recovery_sha256=recovery['sha256'],F_audit_path=audit['path'],expected_F_audit_sha256=audit['sha256'],case_id=case,target_manifest=spec['target_manifest'])
            for sid in spec['ids'][case]:
                guard();row=f.support_ids.index(sid);batch=f.provider.read_rows(row,row+1)
                w=batch['weights'][0].numpy();R.require(w.shape==(196,) and np.isfinite(w).all() and (w>=0).all() and w.sum()>0,'local196 lawful weights')
                weights[cursor]=w/w.sum();positions[cursor]=f.positions[row].numpy()
                for j,role in enumerate(('local','context')):
                    late=model(batch[role]);R.require(tuple(late.shape)==(1,197,768) and bool(torch.isfinite(late).all()),'complete ORIGINAL14 late roles');tokens[cursor,j]=late[0].numpy();del late;guard()
                ids.append(sid);cases.append(case);cursor+=1;del batch
            provenance.append(f.provider.ancestry)
    R.require(tail_state_identity(dict(model.named_parameters()))==initial,'frozen original14 state mutated')
    tokens.flush();weights.flush();positions.flush();del tokens,weights,positions,model
    def rec(name):p=directory/(name+'.npy');return dict(file=p.name,sha256=Q.sha(p))
    manifest=dict(status='H_ONLY_BANK_SEALED',variant=spec['variant'],ids=ids,cases=cases,tokens=rec('tokens'),weights=rec('weights'),positions=rec('positions'),original14_state_sha256=initial,original_ancestry=ancestry,provider_provenance=provenance,counts_read=False,context_weights='UNIFORM_196_IMAGE_GRID',local_weights='PROVIDER_NORMALIZED_196',grid='ROWMAJOR_14x14',CLS='SEPARATE_FIRST_TOKEN',parameters_unchanged=True)
    Q.atomic_json(directory/'bank.json',manifest)

def worker(sp,expected):
    R.require(Q.sha(sp)==expected,'specSHA');s=R.read_json(sp);R.require(s['parent_pid']==os.getppid(),'owned child');R.identity(s);R.check_sources(s['source_pins'])
    directory=sp.parent
    if s['phase']=='produce':producer(s,directory);return 0
    import numpy as np
    from work.research_hub_20261016 import d407_whole_histology_v043d as M
    bank=R.read_json(Path(s['bank']));panel=s['panel'];case=s['case']
    def h(c):return dict(case=c,ids=tuple(s['ids'][c]),rows=[i for i,v in enumerate(bank['cases']) if v==c],bank=s['bank'])
    if s['phase']=='fit':
        with np.load(R.pin(s['packet']),allow_pickle=False) as a:
            R.require(a['panel'].tolist()==panel and case+'_y' not in a.files,'fixed train-only packet')
            fields=[]
            for c in s['train']:
                f=h(c);R.require(a[c+'_ids'].tolist()==list(f['ids']),'same fullH/count support IDs');f.update(y=a[c+'_y'].copy(),mask=a[c+'_mask'].copy());fields.append(f)
        state,report=M.fit(fields,dict(s['arm']['config'],panel=panel));R.qualified(report,s['arm'])
        rec=R.save_npz(directory/'state_arrays.npz',**state['arrays']);Q.atomic_json(directory/'state_meta.json',state['meta']);Q.atomic_json(directory/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=report,arrays=rec,meta_sha256=Q.sha(directory/'state_meta.json')))
    else:
        def nofit(*a,**kw):raise RuntimeError('saved-only H query forbids fitting')
        M.fit=M.fit_once=nofit
        arrays=R.load_npz(R.pin(s['state_arrays']));meta=R.read_json(R.pin(s['state_meta']));pred=M.predict(dict(arrays=arrays,meta=meta),h(case),s['arm']['config'])
        R.require(pred.shape==(36,256) and np.isfinite(pred).all() and (pred>=0).all(),'complete native query')
        rec=R.save_npz(directory/'prediction.npz',prediction=pred,ids=np.array(s['ids'][case]),panel=np.array(panel));Q.atomic_json(directory/'prediction_seal.json',dict(status='H_ONLY_SEALED',case=case,arm=s['arm']['id'],card_sha256=s['card_sha256'],artifact=rec))
    R.require(time.monotonic()<s['deadline'],'worker deadline');return 0

def execute(card):
    checked(card);out=R.path(card['output']);R.require(not out.exists(),'exclusive NEW fullH output');out.mkdir(parents=True);deadline=time.monotonic()+card['hard_seconds'];phases=[]
    base={k:card[k] for k in ('owner','epoch','execution_identity','source_pins','ids','variant')};base.update(parent_pid=os.getpid(),card_sha256=card['_sha'])
    def launch(s,pd,seconds):
        R.identity(card);R.check_sources(card['source_pins']);pd.mkdir();s=dict(base,**s,deadline=min(deadline,time.monotonic()+seconds));sp=pd/'worker_spec.json';Q.atomic_json(sp,s)
        cmd=[sys.executable,'-B','-m','work.research_hub_20261016.d407_whole_histology_runner_v043d','--worker',sp.relative_to(ROOT).as_posix(),'--sha',Q.sha(sp)]
        R.require(time.monotonic()<s['deadline'] and Q.host_available_bytes()>=2*Q.GIB,'phase admission before spawn')
        v=Q.supervise(cmd,pd,s['deadline'],3*Q.GIB,2*Q.GIB);phases.append(dict(phase=s['phase'],**v));R.require(v['status']=='CHILD_EXITED' and v['returncode']==0,'terminal child failure; no next phase')
    try:
        if card.get('precomputed_H_bank'):
            reuse=verify_bank_reuse(card);Q.atomic_json(out/'H_bank_reuse.json',reuse);bank=reuse['path']
        else:
            launch(dict(phase='produce',recovery=card['recovery'],H_audit=card['H_audit'],target_manifest=card['target_manifest']),out/'H_bank',card['producer_seconds'])
            bank=str(out/'H_bank'/'bank.json')
        for case in CASES:
            fd=out/case;fd.mkdir()
            for arm in card['arms']:
                common=dict(bank=bank,case=case,panel=card['panel'],arm=arm)
                fitdir=fd/(arm['id']+'_fit');launch(dict(common,phase='fit',packet=card['folds'][case]['packet'],train=card['folds'][case]['train']),fitdir,card['fit_seconds'])
                fr=R.read_json(fitdir/'fit_result.json');R.qualified(fr['report'],arm)
                launch(dict(common,phase='query',state_arrays=dict(path=(fitdir/'state_arrays.npz').relative_to(ROOT).as_posix(),sha256=fr['arrays']['sha256']),state_meta=dict(path=(fitdir/'state_meta.json').relative_to(ROOT).as_posix(),sha256=fr['meta_sha256'])),fd/(arm['id']+'_query'),card['query_seconds'])
        seals=R.collect_seals(card);Q.atomic_json(out/'all_predictions_sealed.json',dict(status='ALL_ARMS_ALL3_SEALED',card_sha256=card['_sha'],seals=seals));result=dict(status='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ',phases=phases,variant=card['variant'],full_goals='BOTH_ACTIVE_UNPROVEN')
    except BaseException as e:result=dict(status='TERMINAL_NO_SCORE',phases=phases,error=repr(e))
    Q.atomic_json(out/'supervisor_terminal.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--sha',required=True);p.add_argument('--card');p.add_argument('--mode',choices=('run','score','recheck'),default='run');p.add_argument('--output');a=p.parse_args()
    if a.worker:return worker(R.path(a.worker),a.sha)
    if a.mode=='recheck':print(json.dumps(R.recheck(a.output)));return 0
    cp=R.path(a.card);R.require(Q.sha(cp)==a.sha,'external prospective cardSHA');card=R.read_json(cp);card['_sha']=a.sha;checked(card)
    result=execute(card) if a.mode=='run' else R.score(card);print(json.dumps(result,allow_nan=False));return 0 if result['status']!='TERMINAL_NO_SCORE' else 2
if __name__=='__main__':raise SystemExit(main())
