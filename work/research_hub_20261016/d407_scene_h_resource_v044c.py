"""Full retained H resource probe with INVENTED counts; no real RNA access/score."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_minimum_runner_v043b as R
Q=R.Q
from work.research_hub_20261016.d407_execution_identity_v044a import identity
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def write(p,v):Q.atomic_json(ROOT/p,v)
def pin(p,scope):return dict(E.metadata_pin(ROOT/p,scope=scope),artifact_id=p)
def worker(spec):
    import numpy as np,torch
    from work.research_hub_20261016 import d407_scene_transfer_v044c as S
    torch.set_num_threads(1);identity(spec);R.require(spec['parent_pid']==os.getppid(),'owned resource worker');R.check_sources(spec['source_pins'])
    start=time.monotonic();timing={};c=read('protocols/d407_motif_interface_minimum_v044b.json');bp=ROOT/c['precomputed_H_bank']['path'];meta=R.read_json(bp)
    R.require(Q.sha(bp)==c['precomputed_H_bank']['sha256'],'existing full H identity')
    def h(case):return dict(case=case,ids=tuple(c['ids'][case]),rows=[i for i,x in enumerate(meta['cases']) if x==case],bank=str(bp))
    fields=[];rng=np.random.default_rng(405)
    for case in ('B1','D1'):
        f=h(case);y=rng.poisson(.7,size=(len(f['rows']),256)).astype(float);mask=np.ones_like(y,bool)
        y[:,0]=0.;mask[:,1]=False;mask[0,::17]=False
        f.update(y=y,mask=mask);fields.append(f)
    bank,_=S.H.rows(fields);t=time.monotonic();problem=S.prepare_training(bank,fields);timing['prepare_fullH_and_cost_cache']=time.monotonic()-t
    theta=S.initialize().requires_grad_(True);t=time.monotonic();loss,local,joint,diagnostic=S.warm_objective(problem,theta,.01*problem['count_scale']);gradient=torch.autograd.grad(loss,theta)[0];timing['one_full_warm_gradient']=time.monotonic()-t
    R.require(bool(torch.isfinite(gradient).all()),'finite fullsize gradient')
    with torch.no_grad():
        hard=S.hard_candidate(local,joint,problem['target'],problem['weight'],.001*problem['count_scale'])
        t=time.monotonic();state=S._save_state(problem,fields,bank,theta.detach(),hard['gamma'],'scene',['RESOURCE_INVENTED_'+str(i) for i in range(256)]);timing['compile_private_fields_in_memory']=time.monotonic()-t
    def nofit(*a,**k):raise RuntimeError('resource saved query attempted fitting/count access')
    S.fit=S.optimize=S.prepare_training=S.count_field=nofit
    t=time.monotonic();prediction=S.predict(state,h('A1'),{});timing['full_newH_scene_query']=time.monotonic()-t
    R.require(prediction.shape==(36,256) and np.isfinite(prediction).all() and (prediction>=0).all(),'fullshape H-only prediction')
    result=dict(status='PASS',scope='RESOURCE_ONLY_REAL_RETAINED_H_INVENTED_COUNTS',real_H=True,real_RNA_read=False,scientific_evidence=False,query_truth_read=False,
        model_sha256=Q.sha(Path(S.__file__)),H_bank_sha256=Q.sha(bp),projected_H_shape=list(problem['merged']['tokens'].shape),input_H_channels=int(bank.data['tokens'].shape[-1]),
        cost_cache_bytes=int(problem['cache']['grid'].numel()*8),private_source_arrays_persisted=False,
        field_residual=diagnostic['maximum_field_residual'],gradient_finite=True,prediction_shape=list(prediction.shape),timing_seconds=timing,total_worker_seconds=time.monotonic()-start,
        limits='180s supervised worker, OSreserve2GiB/private3GiB; one gradient does NOT establish100step/240s fitting adequacy',count_provenance='rng405 Poisson(.7) constructed values, synthetic masks/zeros; never measured RNA')
    write(spec['output']+'/worker_receipt.json',result);return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');a=p.parse_args()
    if a.worker:
        spec=R.read_json(ROOT/a.worker)
        try:return worker(spec)
        except BaseException as exc:write(spec['output']+'/worker_receipt.json',dict(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),real_RNA_read=False,scientific_evidence=False));return 2
    out='work/d407_scene_h_resource_v044c/run01';(ROOT/out).mkdir(parents=True,exist_ok=False)
    c=read('protocols/d407_motif_interface_minimum_v044b.json');source=[p for p in c['source_pins'] if 'motif_minimum_runner' not in p['path']]
    source += [dict(path='work/research_hub_20261016/d407_scene_transfer_v044c.py',sha256=Q.sha(ROOT/'work/research_hub_20261016/d407_scene_transfer_v044c.py')),dict(path=Path(__file__).relative_to(ROOT).as_posix(),sha256=Q.sha(Path(__file__)))]
    spec=dict(owner=c['owner'],epoch=5,execution_identity=c['execution_identity'],source_pins=source,output=out,parent_pid=os.getpid())
    sp=out+'/worker_spec.json';write(sp,spec);g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_SCENE_R2_INTEGRATED_SOURCE_CHECK_V044C']]
    node={k:v for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    node.update(id='D407_SCENE_FULL_RETAINED_H_RESOURCE_V044C',action='RESOURCE_PROBE',route='CONSTRUCTION',status='OPEN',budget=dict(seconds=180,bytes=3*1024**3,fit_calls=0),
        permitted_information=dict(numeric_cases=['A1','B1','D1'],query_inputs=['REAL_EXISTING_H_INVENTED_RNA_ONLY']),
        unresolved_joint='Actual full197x768 H finite field/cache/gradient/query cost unknown; no measured RNA, fitting adequacy or scientific utility claim.',
        output_contract=dict(kind='RESOURCE',scope='FULL_RETAINED_H_ONE_NATIVE_FIELD_GRADIENT_QUERY_RESOURCE'),premise=dict(id='ActualFullHShapeWithInventedCountsNotScience',version_sha=Q.sha(Path(__file__))))
    node['source_pins']=[pin(p['path'],'FROZEN_H_ONLY_RESOURCE_SOURCE') for p in source]
    node['required_inputs']=[pin(sp,'EXACT_RESOURCE_WORKER_SPEC'),pin(c['precomputed_H_bank']['path'],'EXISTING_H_BANK_METADATA')];node['owner'].update(id=c['owner'],write_scope=[str(ROOT/out)])
    job=dict(card_sha=Q.sha(ROOT/sp),source_sha=E.digest(sorted(p['sha256'] for p in node['source_pins'])),input_sha=c['precomputed_H_bank']['sha256'],config_sha=E.digest(dict(seconds=180,real_RNA=False,genes=256,seed=405)))
    with g.writer(c['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044c.FULL_H_RESOURCE_NODE',expected_revision=s['revision'])
        ad=g.begin(node['id'],job,event_id='V044c.BEGIN_FULL_H_RESOURCE',expected_revision=s['revision'])
    R.require(ad['dispatch_allowed'],'exactly one actual resource operation');write(out+'/admission.json',ad)
    supervised=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_h_resource_v044c','--worker',sp],ROOT/out,time.monotonic()+180,3*Q.GIB,2*Q.GIB)
    receipt=dict(status='PASS' if supervised['status']=='CHILD_EXITED' and supervised['returncode']==0 else 'RESOURCE_INCOMPLETE',supervision=supervised,
        worker=read(out+'/worker_receipt.json') if (ROOT/out/'worker_receipt.json').exists() else None,real_RNA_read=False,scientific_evidence=False)
    write(out+'/receipt.json',receipt);rp=pin(out+'/receipt.json','ACTUAL_SUPERVISED_FULL_H_RESOURCE');rp.update(executor='Actual supervised V044 H-only resource worker',receipt_id='V044C_FULL_H_RESOURCE_ACTUAL')
    er=dict(summary='Full retained H and invented counts resource probe '+receipt['status']+'; no real RNA/score, no100step adequacy inference.',external_execution_receipt=rp)
    evidence=[]
    if receipt['status']=='PASS':evidence=[dict(id='EVIDENCE.V044C_FULL_H_RESOURCE',kind='RESOURCE',scope=node['output_contract']['scope'],source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=True,tool_receipt=rp,claims=['scoped_correctness'],outputs=[rp])]
    else:er['failure']='RESOURCE_NOT_ADMITTED'
    with g.writer(c['owner'],5):g.finish(ad['attempt']['id'],er,evidence,event_id='V044c.FULL_H_RESOURCE_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(receipt));return 0 if receipt['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
