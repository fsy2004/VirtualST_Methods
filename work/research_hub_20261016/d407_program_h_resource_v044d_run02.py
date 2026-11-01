"""Fresh resource opportunity after measured OS-memory recovery; reuse exact worker."""
import argparse,json,os,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_program_h_resource_v044d as O
R=O.R;Q=O.Q;E=O.E;read=O.read;write=O.write;pin=O.pin
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');a=p.parse_args()
    if a.worker:
        spec=R.read_json(ROOT/a.worker)
        try:return O.worker(spec)
        except BaseException as exc:
            import traceback
            write(spec['output']+'/worker_receipt.json',dict(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),real_RNA_read=False,scientific_evidence=False));return 2
    available=Q.host_available_bytes()
    if available<3*Q.GIB:print(json.dumps(dict(status='PRE_DISPATCH_NOT_ADMITTED',available_bytes=available,required_bytes=3*Q.GIB,no_worker=True)));return 3
    out='work/d407_program_h_resource_v044d/run02';(ROOT/out).mkdir(parents=True,exist_ok=False)
    previous=read('work/d407_program_h_resource_v044d/run01/worker_spec.json');spec=dict(previous,output=out,parent_pid=os.getpid());spec['source_pins']=list(previous['source_pins'])+[dict(path=Path(__file__).relative_to(ROOT).as_posix(),sha256=Q.sha(Path(__file__)))]
    sp=out+'/worker_spec.json';write(sp,spec)
    recovery=dict(status='MEASURED_LOCAL_OS_MEMORY_RECOVERY',available_bytes=available,prior_resource_terminal='work/d407_program_h_resource_v044d/run01/receipt.json',unchanged_worker='work/research_hub_20261016/d407_program_h_resource_v044d.py',unchanged_model_sha=spec['model_sha256'],real_RNA_read=False,no_apps_closed_by_agent=True,guard_OS_bytes=2*Q.GIB,preflight_bytes=3*Q.GIB)
    write(out+'/changed_resource_premise.json',recovery)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_NATIVE_PROGRAM_FULL_H_RESOURCE_V044D']]
    node={k:v for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    node.update(status='OPEN',premise=dict(id='MeasuredOSRecoveryAndStrongerPredispatchMemoryAdmission',version_sha=Q.sha(ROOT/(out+'/changed_resource_premise.json'))))
    node['source_pins']=[pin(x['path'],'UNCHANGED_WORKER_MODEL_PLUS_NEW_RESOURCE_CONTROLLER') for x in spec['source_pins']]
    node['required_inputs']=[pin(sp,'NEW_RESOURCE_WORKER_SPEC'),pin(out+'/changed_resource_premise.json','ACTUAL_CHANGED_PHYSICAL_RESOURCE_PREMISE'),pin('work/research_hub_20261016/d407_whole_histology_local_v043d/run01/H_bank/bank.json','UNCHANGED_EXISTING_H_METADATA')];node['owner'].update(write_scope=[str(ROOT/out)])
    job=dict(card_sha=Q.sha(ROOT/sp),source_sha=E.digest(sorted(x['sha256'] for x in node['source_pins'])),input_sha=base['required_inputs'][-1]['sha256'],config_sha=E.digest(dict(seconds=180,preflight=3*Q.GIB,guard=2*Q.GIB,changed_resource=True)))
    with g.writer(spec['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044d.MEASURED_RESOURCE_RECOVERY_OPPORTUNITY',expected_revision=s['revision'])
        ad=g.begin(node['id'],job,event_id='V044d.BEGIN_RESOURCE_RUN02_AFTER_OS_RECOVERY',expected_revision=s['revision'],ordinal=2)
    R.require(ad['dispatch_allowed'],'one new resource effect, not oldrun replay');write(out+'/admission.json',ad)
    supervised=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_program_h_resource_v044d_run02','--worker',sp],ROOT/out,time.monotonic()+180,3*Q.GIB,2*Q.GIB)
    rec=dict(status='PASS' if supervised['status']=='CHILD_EXITED' and supervised['returncode']==0 else 'RESOURCE_INCOMPLETE',supervision=supervised,worker=read(out+'/worker_receipt.json') if (ROOT/out/'worker_receipt.json').exists() else None,real_RNA_read=False,scientific_evidence=False);write(out+'/receipt.json',rec)
    rp=pin(out+'/receipt.json','ACTUAL_FRESH_RESOURCE_RUN02');rp.update(executor='Actual supervised V044 worker after measured OS recovery',receipt_id='V044D_PROGRAM_RESOURCE_RUN02_ACTUAL')
    receipt=dict(summary='Exact programme worker resource '+rec['status']+' after actual OS recovery; no realRNA/scientific fit/score.',external_execution_receipt=rp);evidence=[]
    if rec['status']=='PASS':evidence=[dict(id='EVIDENCE.V044D_PROGRAM_FULL_H_RESOURCE_RUN02',kind='RESOURCE',scope=node['output_contract']['scope'],source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=True,tool_receipt=rp,claims=['scoped_correctness'],outputs=[rp])]
    else:receipt['failure']='RESOURCE_NOT_ADMITTED'
    with g.writer(spec['owner'],5):g.finish(ad['attempt']['id'],receipt,evidence,event_id='V044d.RESOURCE_RUN02_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(rec));return 0 if rec['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
