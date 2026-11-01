"""Read-only terminal qualification of the exact model saved before metadata failure."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_program_minimum_runner_v044d as D
R=D.R;Q=R.Q
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return R.read_json(ROOT/p)
def write(p,v):Q.atomic_json(ROOT/p,v)
def pin(p,scope):return dict(E.metadata_pin(ROOT/p,scope=scope),artifact_id=p)
BASE='work/research_hub_20261016/d407_native_program_local_v044d/run01/A1/C_fit'
OUT='work/d407_program_saved_model_recovery_v044d/run03'
def worker(spec):
    import numpy as np,torch
    from work.research_hub_20261016 import d407_native_program_v044d_fast as P
    torch.set_num_threads(1);R.identity(spec);R.require(spec['parent_pid']==os.getppid(),'owned recovery');R.check_sources(spec['source_pins'])
    start=time.monotonic();deadline=start+100.;card=read('protocols/d407_native_program_minimum_v044d.json')
    arraypath=ROOT/BASE/'state_arrays.npz';metapath=ROOT/BASE/'state_meta.json';original_array_sha=Q.sha(arraypath);original_meta_sha=Q.sha(metapath)
    R.require(original_array_sha=='8ecf1bc92b5569e1490cb576f13de10ed1f792c0c3474d025377268d57b290a6' and original_meta_sha=='e2a0c56c045890e14e3ccc0b2f19e626b2c3c34c1ae83dfa8c3c8f64f148201b','exact preserved model/meta')
    R.require(not (ROOT/BASE/'fit_result.json').exists(),'original failure remains immutable')
    meta=R.read_json(metapath);arrays=R.load_npz(arraypath);R.require(meta['fitting']['status']=='QUALIFIED' and meta['fitting']['accepted_steps']==100 and meta['mode']=='joint' and meta['source_cases']==['B1','D1'],'original execution qualification evidence')
    R.require(all(P.P.S.array_sha(v)==meta['arrays_sha256'][k] for k,v in arrays.items()),'saved individual model-array integrity')
    bankpath=ROOT/card['precomputed_H_bank']['path'];bankmeta=R.read_json(bankpath);fields=[]
    with np.load(R.pin(card['folds']['A1']['packet']),allow_pickle=False) as a:
        R.require('A1_y' not in a.files and a['panel'].tolist()==meta['panel']==card['panel'],'only B1/D1 source labels, same panel')
        for case in ('B1','D1'):
            f=dict(case=case,ids=tuple(card['ids'][case]),rows=[i for i,c in enumerate(bankmeta['cases']) if c==case],bank=str(bankpath),y=a[case+'_y'].copy(),mask=a[case+'_mask'].copy())
            R.require(a[case+'_ids'].tolist()==list(f['ids']),'source IDs');fields.append(f)
    R.require(meta['source_ids']==[list(f['ids']) for f in fields],'original source ID order')
    R.require(meta['source_target_sha256']==[P.P.S.array_sha(f['y']) for f in fields] and meta['source_mask_sha256']==[P.P.S.array_sha(f['mask']) for f in fields],'source label/mask hashes')
    def nofit(*a,**kw):raise RuntimeError('recovery forbids optimization/fitting')
    P.fit=P.P.fit=P.B.solve=P.B.R5.optimize=nofit
    bank,_=P.H.rows(fields);problem=P.P.prepare_problem(bank,fields,'joint',deadline);setup=problem['parameters']
    checks={}
    for name,value in dict(projection=problem['projection'],channel_mean=problem['channel_mean'],channel_scale=problem['channel_scale'],channel_active=problem['channel_active'],mplus=problem['mplus'].numpy(),D=np.array(problem['D']),Q=np.array(problem['Q']),parameter_lower=setup['lower'],parameter_upper=setup['upper'],initial_theta=setup['initial'],active_parameters=setup['active'],source_observed_gene_counts=problem['source_observed_gene_counts']).items():
        np.testing.assert_array_equal(value,arrays[name]);checks[name]=True
    active=setup['active'];lower=setup['lower'][active];width=setup['upper'][active]-lower;target=arrays['theta'][active];unit=(target-lower)/width
    # Recover a floating affine preimage; only representations yielding the EXACT
    # same raw parameter bytes are allowed. This never changes/optimizes theta.
    adjusted=0
    for j in range(len(unit)):
        if lower[j]+width[j]*unit[j]==target[j]:continue
        low=high=unit[j];found=False
        for _ in range(8):
            low=np.nextafter(low,-np.inf);high=np.nextafter(high,np.inf)
            for candidate in (low,high):
                if lower[j]+width[j]*candidate==target[j]:unit[j]=candidate;found=True;adjusted+=1;break
            if found:break
        R.require(found,'exact stored-theta affine preimage required')
    np.testing.assert_array_equal(lower+width*unit,target)
    final=P.evaluate(problem,unit,deadline);np.testing.assert_array_equal(final['theta'],arrays['theta'])
    decoded=P.P.parameters(P.P.S.tensor(arrays['theta']),problem)
    for k,v in decoded.items():np.testing.assert_array_equal(v.detach().numpy(),arrays[k])
    steps=[];points=[]
    for k in range(12):
        step=256.*2.**(-k);u=np.clip(unit-step*final['g_J'],0,1);r=P.evaluate_value(problem,u,deadline);points.append(u)
        steps.append(dict(k=k,step=step,J=r['J'],R=r['R'],relative_decrease=(final['J']-r['J'])/max(1.,abs(final['J']))))
    decline=max(0.,max(s['relative_decrease'] for s in steps));R.require(decline<=1e-4,'saved original model must still qualify; no rescue')
    R.require(Q.sha(arraypath)==original_array_sha and Q.sha(metapath)==original_meta_sha,'preserved model bytes unchanged')
    vectors=R.save_npz(ROOT/OUT/'private_requalification_vectors.npz',raw_theta=arrays['theta'],canonical_unit=unit,gradient_J=final['g_J'],gradient_R=final['g_R'],probe_points=np.stack(points))
    recovered=dict(status='QUALIFIED',accepted_steps=100,learning_complete=True,learning_complete_evidence='Original QUALIFIED source controlflow and state metadata; original detailed trajectory unavailable',seconds=None,original_optimizer_trace_available=False,original_exact_elapsed_available=False,original_worker_success=False,
        selected_J=final['J'],selected_R=final['R'],final_projected_gradient_J_infinity=float(np.max(np.abs(unit-np.clip(unit-final['g_J'],0,1)))),
        probe=dict(planned_trials=12,completed_trials=12,feasible_trials=12,all_trials_completed=True,training_update=False,threshold=1e-4,maximum_relative_selection_decrease=decline,steps=steps),
        recovery_seconds=time.monotonic()-start,parameter_updates_during_recovery=0,source_train_only=['B1','D1'],held_A1_RNA_read=False)
    R.qualified(recovered,card['arms'][0])
    result=dict(status='PASS',scope='EXACT_COMPLETED_MODEL_READ_ONLY_TERMINAL_QUALIFICATION',model_arrays=dict(path=BASE+'/state_arrays.npz',sha256=original_array_sha),model_meta=dict(path=BASE+'/state_meta.json',sha256=original_meta_sha),old_card_sha256=spec['old_card_sha256'],source_preprocessing_bitwise_equal=checks,
        decoded_model_parameters_bitwise_equal=True,raw_theta_exactly_preserved=True,floating_affine_preimage_adjustments=adjusted,original_unit_vector_not_archived=True,canonical_requalification_only=True,
        recovered_report=recovered,private_vectors=vectors,no_optimizer_called=True,no_probe_adopted=True,scientific_gain_claimed=False,
        limitation='Original per-trial/accepted trajectory was not published and cannot be reconstructed. Original model passed controller diagnostic checks and model fit240s guard before metadata fault; original worker did not complete final publication/deadline success check. This is new read-only qualification, not fabricated original logs.')
    write(OUT+'/worker_receipt.json',result);return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');a=p.parse_args()
    if a.worker:
        s=R.read_json(ROOT/a.worker)
        try:return worker(s)
        except BaseException as exc:write(OUT+'/worker_receipt.json',dict(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),no_optimizer_called=True,scientific_gain_claimed=False));return 2
    (ROOT/OUT).mkdir(parents=True,exist_ok=False);card=read('protocols/d407_native_program_minimum_v044d.json');source=list(card['source_pins'])+[dict(path=Path(__file__).relative_to(ROOT).as_posix(),sha256=Q.sha(Path(__file__)))]
    sp=OUT+'/worker_spec.json';spec={k:card[k] for k in ('owner','epoch','execution_identity')};spec.update(source_pins=source,parent_pid=os.getpid(),old_card_sha256=Q.sha(ROOT/'protocols/d407_native_program_minimum_v044d.json'));write(sp,spec)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_NATIVE_PROGRAM_EQUIVALENT_FAST_CHECK_V044D']]
    node={k:v for k,v in base.items() if k not in ('version','semantic_key','premise_key')};node.update(id='D407_PROGRAM_COMPLETED_MODEL_ADMIN_RECOVERY_V044D',status='OPEN',budget=dict(seconds=120,bytes=3*Q.GIB,fit_calls=0),permitted_information=dict(numeric_cases=['B1','D1'],query_inputs=['TRAINING_H_AND_FIXED_SAVED_MODEL_ONLY']),
        unresolved_joint='Qualified model was saved before failed oversized metadata publication; restore terminal qualification without any optimizer/model selection/targetRNA.',output_contract=dict(kind='SOURCE_TEST',scope='EXACT_COMPLETED_PROGRAM_MODEL_ADMIN_QUALIFICATION_RECOVERY'),premise=dict(id='ReadOnlySavedQualifiedModelRecoveryAfter2MiBMetadataFault',version_sha=Q.sha(Path(__file__))))
    failure_text=OUT+'/publication_failure_exact.txt'
    with (ROOT/failure_text).open('xb') as f:f.write((ROOT/BASE/'worker.log').read_bytes())
    R.require(Q.sha(ROOT/failure_text)==Q.sha(ROOT/BASE/'worker.log'),'exact original log recovery copy')
    node['source_pins']=[pin(x['path'],'FROZEN_RECOVERY_SOURCE') for x in source];node['required_inputs']=[pin(sp,'EXACT_READ_ONLY_RECOVERY_SPEC'),pin(BASE+'/state_meta.json','ORIGINAL_QUALIFIED_MODEL_META'),pin(failure_text,'ACTUAL_PUBLICATION_FAILURE_STACK_EXACT_COPY')];node['owner'].update(id=card['owner'],write_scope=[str(ROOT/OUT)])
    job=dict(card_sha=Q.sha(ROOT/sp),source_sha=E.digest(sorted(x['sha256'] for x in node['source_pins'])),input_sha='8ecf1bc92b5569e1490cb576f13de10ed1f792c0c3474d025377268d57b290a6',config_sha=E.digest(dict(no_optimizer=True,probes=12,threshold=1e-4)))
    with g.writer(card['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044d.COMPLETED_MODEL_RECOVERY_NODE_'+OUT.split('/')[-1],expected_revision=s['revision']);ad=g.begin(node['id'],job,event_id='V044d.BEGIN_READ_ONLY_COMPLETED_MODEL_RECOVERY_'+OUT.split('/')[-1],expected_revision=s['revision'])
    R.require(ad['dispatch_allowed'],'exclusive actual read-only recovery');write(OUT+'/admission.json',ad)
    supervised=Q.supervise([sys.executable,'-B','-m','work.research_hub_20261016.d407_program_saved_model_recovery_v044d','--worker',sp],ROOT/OUT,time.monotonic()+120,3*Q.GIB,2*Q.GIB)
    result=dict(status='PASS' if supervised['status']=='CHILD_EXITED' and supervised['returncode']==0 else 'RECOVERY_INCOMPLETE',supervision=supervised,worker=read(OUT+'/worker_receipt.json') if (ROOT/OUT/'worker_receipt.json').exists() else None);write(OUT+'/receipt.json',result)
    rp=pin(OUT+'/receipt.json','ACTUAL_SAVED_MODEL_READ_ONLY_RECOVERY');rp.update(executor='Actual supervised V044 fixed-model qualification worker',receipt_id='V044D_COMPLETED_MODEL_RECOVERY_ACTUAL')
    rec=dict(summary='Fixed original model administrative recovery '+result['status']+'; no optimizer/targetRNA/changedweights/real score; original missing trace disclosed.',external_execution_receipt=rp);evidence=[]
    if result['status']=='PASS':evidence=[dict(id='EVIDENCE.V044D_COMPLETED_MODEL_RECOVERY',kind='SOURCE_TEST',scope=node['output_contract']['scope'],source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,tool_receipt=rp,claims=['scoped_correctness'],outputs=[rp])]
    else:rec['failure']='INVALID_EVALUATION'
    with g.writer(card['owner'],5):g.finish(ad['attempt']['id'],rec,evidence,event_id='V044d.READ_ONLY_MODEL_RECOVERY_TERMINAL_'+OUT.split('/')[-1],expected_revision=g.read()['revision'])
    print(json.dumps(dict(status=result['status'],qualification=result['worker']['recovered_report']['probe']['maximum_relative_selection_decrease'] if result['status']=='PASS' else result['worker'])));return 0 if result['status']=='PASS' else 2
if __name__=='__main__':raise SystemExit(main())
