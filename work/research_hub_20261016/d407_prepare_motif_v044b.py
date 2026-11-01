"""Freeze one full-pooled motif/interface comparison, never select a viewed mode."""
import copy,hashlib,json,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as engine
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p):
    f=ROOT/p;return dict(path=p,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def gp(p,scope):return dict(pin(p),path=str(ROOT/p),artifact_id=p,scope=scope)
def main():
    model='work/research_hub_20261016/d407_motif_interface_v044b.py';krr='work/research_hub_20261016/d407_motif_krr_reference_v044b.py'
    checks=['work/d407_motif_interface_constructed_v044b/check_dd66de2508fd/receipt.json','work/d407_motif_krr_constructed_v044b/check_61cedfb1d93d/receipt.json']
    for p in checks:assert read(p)['status']=='PASS'
    assert pin(model)['sha256']=='a005565707208b15cc2d15ee8a3ab7ad8d9954695f3df4bf674226d1cffd1f18'
    assert pin(krr)['sha256']=='2799eb92e75e926b090ae7ee02447a4be6b3e20ef4970d7f0b376baf5e3a72ce'
    c=read('protocols/d407_count_native_minimum_v044a_run02.json')
    c.update(status='ROOT_FROZEN_MOTIF_INTERFACE_V044B',variant='JOINT_MOTIF_INTERFACE_POOLED_V044B',output='work/research_hub_20261016/d407_motif_interface_local_v044b/run01')
    sources=[p['path'] for p in c['source_pins'] if not p['path'].endswith('d407_count_native_runner_v044a.py')]
    sources += [model,krr,'work/research_hub_20261016/d407_motif_minimum_runner_v044b.py','work/research_hub_20261016/d407_count_native_v043g.py']
    c['source_pins']=[pin(p) for p in sorted(set(sources))]
    c['arms']=[]
    for name,role,mode,module in [('C','candidate','full_pooled',model),('C0','removal','abundance_context_pooled',model),('K','reference','motif_krr',krr),('P','reference','reference_count','work/research_hub_20261016/d407_count_native_v044a.py'),('R','reference','reference_linear','work/research_hub_20261016/d407_patient_operator_v043f.py'),('M','reference','mean','work/research_hub_20261016/d407_patient_operator_v043f.py')]:
        bound='maximum_spd_residual' if name in ('C','C0','K') else 'final_head_residual'
        c['arms'].append(dict(id=name,role=role,module=module[:-3].replace('/','.'),config=dict(mode=mode,seed=405),accepted_statuses=['QUALIFIED'],diagnostic_bounds=[dict(path=bound,max=1e-10 if name!='R' else 1e-8)]))
    previous='protocols/d407_count_native_minimum_v044a_run02.json';old=read(previous);c['count_parents']={}
    for case in c['cases']:
        base=old['output']+'/'+case+'/C_fit'
        c['count_parents'][case]=dict(card=pin(previous),fit_result=pin(base+'/fit_result.json'),state_arrays=pin(base+'/state_arrays.npz'),state_meta=pin(base+'/state_meta.json'),outer_case=case,arm_id='C',source_sha256=pin('work/research_hub_20261016/d407_count_native_v044a.py')['sha256'])
    c['scientific_contract']=dict(study_id='D407_JOINT_MOTIF_INTERFACE_POOLED_V044B',version='FIRST_SINGLE_POOLED_CANDIDATE',
        hypothesis='A compact joint token-motif/interface/context response dictionary improves native-count mean estimation under few-patient supervision versus strong same-H alternatives.',
        candidate_choice='full_pooled fixed BEFORE any real motif fit; routed modes not fallback candidates',
        representation='Both late local/context196 patch tokens -> fixed32 joint projection -> fitting-only <=4motifs/20Lloyd -> abundance/symmetric grid interface/local-context outer product, <=35 basis dimensions',
        fitting='Raw patient-entry masked residual MSE+lambda finite-feature ridge; lambda[1e-4,1e-3,1e-2] source-LOO rebuilding ALL H transforms, then final2-source refit; residual<=1e-10; finite exact procedure',
        generic='Same full motif Gaussian KRR diag1, fitting-only medianpositive bandwidth/floor1e-3, same3lambda source-LOO/native units; no new grid',
        removal='abundance_context_pooled removes both interface and local-context interaction, whole structural-term removal not pure-interface causal test',
        strongest_pool='Aggregate strongest among K, exact frozen G_run02_C P, exact frozen F_generic R, exact constant M; no per-patient winner stitching',
        minimum_signal_gate='All6/all3 qualified and globally sealed before scoring; 1-mean_patientC/min_reference_mean_patient>=.20 and positive versus C0',
        opportunity='C/C0/K each6inner+1final exact fits per outer fold; reuse P/R without refit, charge original learning once; no fold/seed/panel changes',
        equality_check='Same expanded-design ridge is an exact numerical unit comparator, not a distinct reference',
        scientific_limits=['Six prior complete adaptive comparisons failed20%; one adaptive HER2ST cohort3patients/ROI36/hash256/conditional exportedQC panel','Motif joint capability is not exclusive: F/G jointtanh can distinguish analytic collision','No molecular/cell/capture identification; H-only motif measurement and finite variance assumptions unproven','Same late local/context197 bank subset, not full5-role H; no independent confirmation or SOTA claim'],server_authorized=False,retries=0,
        independent_checks=[pin(p) for p in checks],method_spec=pin('work/research_hub_20261016/d407_whole_next_v044.md'),independent_construction_challenge=pin('work/research_hub_20261016/d407_whole_next_challenge_v044.md'))
    c['work_inventory']=dict(wrapper_fits=18,fresh_queries=18,new_supervised_selection_wrappers=9,nested_inner_fits=54,final_new_model_fits=9,constant_fits=3,exact_registered_reference_loads=6,lambda_opportunities_per_new_wrapper=3)
    from work.research_hub_20261016 import d407_motif_minimum_runner_v044b as runner
    runner.checked(c)
    # Validate exact historical reference ancestry/seals before admission, without
    # fitting or generating query predictions/reading held numeric targets.
    from work.research_hub_20261016 import d407_count_native_v044a as G
    ancestry=[]
    for case in c['cases']:
        fields=[dict(case=f,ids=tuple(c['ids'][f]),bank=str(ROOT/c['precomputed_H_bank']['path'])) for f in c['folds'][case]['train']]
        _,a=runner.reference_count(fields,dict(panel=c['panel'],parent=c['count_parents'][case]));_,b=G.reference_state(fields,dict(panel=c['panel'],parent=c['parents'][case]));ancestry.append(dict(case=case,count=a['reuse'],linear=b['reuse']))
    cp='protocols/d407_motif_interface_minimum_v044b.json';write(cp,c)
    code="import json;from pathlib import Path;from work.research_hub_20261016 import d407_motif_minimum_runner_v044b as r;c=json.loads(Path('"+cp+"').read_text());r.checked(c);print(json.dumps(r.R.identity(c)))"
    child=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True,timeout=45);assert child.returncode==0,child.stderr
    closure=dict(status='PASS',scope='ACTUAL_FROZEN_CANDIDATE_AND_KRR_CHECKS_FRESH_CALLER_REFERENCE_ANCESTRY_NO_REAL_FIT',model=pin(model),krr=pin(krr),checks=[pin(p) for p in checks],identity=json.loads(child.stdout),ancestry=ancestry,card=pin(cp),scientific_evidence=False)
    write('work/research_hub_20261016/d407_motif_production_closure_v044b.json',closure)
    g=engine.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();oldnode=s['nodes'][s['current']['D407_RELATIVE_COUNT_NATIVE_LOCAL_REAL_V044A']]
    node={k:copy.deepcopy(v) for k,v in oldnode.items() if k not in ('version','semantic_key','premise_key')}
    node.update(id='D407_MOTIF_INTERFACE_LOCAL_REAL_V044B',status='OPEN',unresolved_joint='One prospectively selected full-pooled joint motif/interface native response versus strongest Gaussian kernel and frozen count/linear/mean controls, with complete structural-term removal.',premise=dict(id='JointTokenCoincidenceAndMotifInterfaceNativeResponseAfterSixNegatives',version_sha=pin('work/research_hub_20261016/d407_whole_next_v044.md')['sha256']))
    node['semantic'].update(learning_operation='TrainingOnlyJointMotifInterfaceExactNativeRidgeNestedPatientSelection',predictive_operation='PooledJointTissueMotifNativeConditionalMean')
    node['owner'].update(write_scope=[str(ROOT/c['output'])]);node['budget']['fit_calls']=66
    node['controls']=['SAME_MOTIF_GAUSSIAN_KRR','STRUCTURAL_TERM_REMOVAL','FROZEN_G_COUNT_CANDIDATE','FROZEN_F_LINEAR_GENERIC','EXACT_CONSTANT_M']
    node['source_pins']=[gp(p['path'],'EXACT_MOTIF_INTERFACE_IMPORT_CLOSURE') for p in c['source_pins']]
    node['required_inputs']=[gp(cp,'FROZEN_MOTIF_SCIENTIFIC_CARD'),gp('work/research_hub_20261016/d407_motif_production_closure_v044b.json','ACTUAL_NUMERICAL_AND_REFERENCE_CLOSURE')]
    node['output_contract']=dict(kind='REAL_DEVELOPMENT',scope='MOTIF_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT')
    job=dict(card_sha=pin(cp)['sha256'],source_sha=engine.digest(sorted(p['sha256'] for p in node['source_pins'])),input_sha=engine.digest(c['folds']),config_sha=engine.digest(c['arms']),protocol_id=c['scientific_contract']['study_id'])
    with g.writer(c['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044b.MOTIF_WHOLE_OPERATION_RELEASE',expected_revision=g.read()['revision'])
        admission=g.begin(node['id'],job,event_id='V044b.BEGIN_MOTIF_RUN01',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
    assert admission['dispatch_allowed'];write('work/research_hub_20261016/d407_motif_real_admission_v044b.json',admission)
    print(json.dumps(dict(card=pin(cp),closure='PASS',admitted=True)))
if __name__=='__main__':main()
