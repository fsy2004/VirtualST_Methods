"""Whole native-program resource operation with real retained H, invented RNA."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_minimum_runner_v043b as R
from work.research_hub_20261016.d407_execution_identity_v044a import identity
from tools.research_hub_20261016 import scientific_loop_graph as E
Q=R.Q
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def write(p,v):Q.atomic_json(ROOT/p,v)
def pin(p,scope):return dict(E.metadata_pin(ROOT/p,scope=scope),artifact_id=p)
def worker(spec):
    import numpy as np,torch
    from work.research_hub_20261016 import d407_native_program_v044d as P
    torch.set_num_threads(1);identity(spec);R.require(spec['parent_pid']==os.getppid(),'owned resource process');R.check_sources(spec['source_pins'])
    start=time.monotonic();deadline=start+155.;c=read('protocols/d407_scene_transfer_minimum_v044c_r5.json');bp=ROOT/c['precomputed_H_bank']['path'];meta=R.read_json(bp)
    R.require(Q.sha(bp)==c['precomputed_H_bank']['sha256'],'retained H metadata pin')
    def h(case):return dict(case=case,ids=tuple(c['ids'][case]),rows=[i for i,x in enumerate(meta['cases']) if x==case],bank=str(bp))
    fields=[];rng=np.random.default_rng(405)
    for case in ('B1','D1'):
        f=h(case);y=rng.poisson(.7,size=(36,256)).astype(float);mask=np.ones_like(y,bool);mask[0,::17]=False;y[:,0]=0.
        f.update(y=y,mask=mask);fields.append(f)
    bank,_=P.H.rows(fields);t=time.monotonic();problem=P.prepare_problem(bank,fields,'joint',deadline);prepare=time.monotonic()-t
    setup=problem['parameters'];u=(setup['initial'][setup['active']]-setup['lower'][setup['active']])/(setup['upper'][setup['active']]-setup['lower'][setup['active']])
    t=time.monotonic();selected=P.evaluate(problem,u,deadline);evaluate=time.monotonic()-t
    state=P.save_state(problem,selected,dict(panel=['RESOURCE_INVENTED_'+str(i) for i in range(256)]),dict(status='RESOURCE_INITIAL_PARAMETERS_NOT_A_FIT',accepted_steps=0))
    q=h('A1');indices=q['rows'];field=P.make_Hfield(roi_id='RESOURCE_ONLY_A1',ids=q['ids'],complete_ids=q['ids'],
        tokens=np.array(bank.data['tokens'][indices],copy=True),weights=np.array(bank.data['weights'][indices],copy=True),encoding=P.encoding_contract(bank))
    def nofit(*a,**kw):raise RuntimeError('pure H resource query attempted bank/RNA/posterior/fitting')
    P.fit=P.prepare_problem=P.evaluate=P.likelihood_details=P.patient_marginal=P.H.rows=P.H.sha=nofit
    t=time.monotonic();prediction=P.predict_Hfield(state,field);query=time.monotonic()-t
    R.require(prediction.shape==(36,256) and np.isfinite(prediction).all() and (prediction>=0).all(),'fullsize pureH mean')
    result=dict(status='PASS',scope='RESOURCE_ONLY_FULL_RETAINED_H_NATIVE_PROGRAM_GENE256',real_H=True,real_RNA_read=False,query_truth_read=False,scientific_evidence=False,
        source_H_cases=['B1','D1'],query_H_case='A1',native_panel_size=256,predictive_parameter_count=len(selected['theta']),active_parameters=len(u),
        model_sha256=spec['model_sha256'],H_bank_sha256=c['precomputed_H_bank']['sha256'],
        preparation_seconds=prepare,one_complete_objective_and_all_gradient_seconds=evaluate,pure_newHfield_query_seconds=query,total_seconds=time.monotonic()-start,
        numerical_precision=selected['numerics'],gradient_finite=bool(np.isfinite(selected['g_J']).all()),prediction_shape=list(prediction.shape),
        point_model_state_contains_source_H_or_RNA=False,arrays_persisted=False,
        count_provenance='rng405 Poisson(.7), constructed masks and observed zero gene, no original RNA/cache packet opened',
        limitations='One objective/gradient and query do NOT certify100accepted/240s fitting or science; no parameter optimization occurred')
    write(spec['output']+'/worker_receipt.json',result);return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');a=p.parse_args()
    if a.worker:
        s=R.read_json(ROOT/a.worker)
        try:return worker(s)
        except BaseException as exc:write(s['output']+'/worker_receipt.json',dict(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),real_RNA_read=False,scientific_evidence=False));return 2
    out='work/d407_program_h_resource_v044d/run01';(ROOT/out).mkdir(parents=True,exist_ok=False)
    c=read('protocols/d407_scene_transfer_minimum_v044c_r5.json');source=list(c['source_pins'])
    for rel in ('work/research_hub_20261016/d407_native_program_v044d.py','work/research_hub_20261016/d407_program_bounded_solver_v044d.py',Path(__file__).relative_to(ROOT).as_posix()):source.append(dict(path=rel,sha256=Q.sha(ROOT/rel)))
    sp=out+'/worker_spec.json';spec=dict(owner=c['owner'],epoch=5,execution_identity=c['execution_identity'],source_pins=source,output=out,parent_pid=os.getpid(),model_sha256=Q.sha(ROOT/'work/research_hub_20261016/d407_native_program_v044d.py'));write(sp,spec)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_SCENE_FULL_RETAINED_H_RESOURCE_V044C']]
    n={k:v for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_NATIVE_PROGRAM_FULL_H_RESOURCE_V044D',status='OPEN',unresolved_joint='Actual full retained H/256gene joint96state objective gradient/Decimal/pureHquery resource unknown; no realRNA or fitting utility.',output_contract=dict(kind='RESOURCE',scope='NATIVE_PROGRAM_FULL_H_GENE256_ONE_OBJECTIVE_RESOURCE'),premise=dict(id='FullHGene256ExactCountProgramResourceNotScience',version_sha=Q.sha(Path(__file__))))
    n['source_pins']=[pin(x['path'],'EXACT_PROGRAMME_RESOURCE_SOURCE') for x in source];n['required_inputs']=[pin(sp,'EXACT_INVENTED_RNA_RESOURCE_SPEC'),pin(c['precomputed_H_bank']['path'],'REAL_RETAINED_H_BANK_METADATA')];n['owner'].update(write_scope=[str(ROOT/out)])
    job=dict(card_sha=Q.sha(ROOT/sp),source_sha=E.digest(sorted(x['sha256'] for x in n['source_pins'])),input_sha=c['precomputed_H_bank']['sha256'],config_sha=E.digest(dict(real_RNA=False,genes=256,seed=405,seconds=180)))
    with g.writer(c['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044d.FULL_PROGRAMME_H_RESOURCE_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044d.BEGIN_FULL_PROGRAMME_H_RESOURCE',expected_revision=s['revision'])
    R.require(a['dispatch_allowed'],'exclusive actual resource operation');write(out+'/admission.json',a)
    supervised=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_program_h_resource_v044d','--worker',sp],ROOT/out,time.monotonic()+180,3*Q.GIB,2*Q.GIB)
    rec=dict(status='PASS' if supervised['status']=='CHILD_EXITED' and supervised['returncode']==0 else 'RESOURCE_INCOMPLETE',supervision=supervised,worker=read(out+'/worker_receipt.json') if (ROOT/out/'worker_receipt.json').exists() else None,real_RNA_read=False,scientific_evidence=False);write(out+'/receipt.json',rec)
    rp=pin(out+'/receipt.json','ACTUAL_SUPERVISED_FULL_H_PROGRAMME_RESOURCE');rp.update(executor='Actual supervised V044 programme resource worker',receipt_id='V044D_ACTUAL_FULL_H_PROGRAMME_RESOURCE')
    receipt=dict(summary='Actual fullH/256gene programme resource '+rec['status']+' with inventedRNA; no fitting/score/benefit claim.',external_execution_receipt=rp);evidence=[]
    if rec['status']=='PASS':evidence=[dict(id='EVIDENCE.V044D_PROGRAMME_FULL_H_RESOURCE',kind='RESOURCE',scope=n['output_contract']['scope'],source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=True,tool_receipt=rp,claims=['scoped_correctness'],outputs=[rp])]
    else:receipt['failure']='RESOURCE_NOT_ADMITTED'
    with g.writer(c['owner'],5):g.finish(a['attempt']['id'],receipt,evidence,event_id='V044d.FULL_PROGRAMME_H_RESOURCE_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(rec));return 0 if rec['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
