"""Freeze a new prospective real minimum only after actual fourmode closure."""
import copy,json,pathlib,sys,hashlib,subprocess
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf-8-sig'))
def pin(f):return dict(path=f,bytes=(ROOT/f).stat().st_size,sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest())
def gp(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2,allow_nan=False);h.write('\n')
def main():
 base='work/research_hub_20261016/';resource='work/d407_distribution_resource_v045/run02_cpu/receipt.json';r=read(resource);assert r['status']=='PASS' and r['real_RNA_read'] is False and r['scientific_scoring'] is False
 assert len(r['phases'])==8 and all(x['status']=='CHILD_EXITED' and x['returncode']==0 for x in r['phases'])
 from work.research_hub_20261016 import d407_distribution_minimum_runner_v045 as W
 c=copy.deepcopy(read('protocols/d407_program_remaining_minimum_v045.json'));c.pop('completed_model_reuse');c.pop('administrative_continuation');c.update(status='ROOT_FROZEN_DISTRIBUTION_RESPONSE_V045',variant='PAIRED_DISTRIBUTION_FIXED_EFFECTS_V045',output=base+'d407_distribution_native_local_v045/run01')
 rc=read(base+'d407_distribution_resource_contract_v045_cpu02.json');newarms=rc['arms'];c['arms']=newarms+[a for a in c['arms'] if a['id'] in ('S','R','F','M')]
 files={p['path'] for p in c['source_pins']}|{base+'d407_distribution_response_v045.py',base+'d407_distribution_minimum_runner_v045.py',base+'d407_encoded_Hfield_v045.py',base+'d407_whole_alternative_v045.md'};c['source_pins']=[pin(f) for f in sorted(files)]
 c['scientific_contract']=dict(study_id='D407_PAIRED_DISTRIBUTION_NATIVE_FIXED_EFFECTS_V045',version='FIRST_REAL_WHOLE_DISTRIBUTION_RESPONSE_NO_REPLAY',hypothesis='Source-only nonlinear local/context tissue distribution response learned from within-patient native count changes and anchored to composition-adjusted source intercepts may transfer better than pooled/superset generic/additive and exact strongest local predictors.',information='Same existing original14 late2role197x768H,196normalizedpatchweights/XYavailable. Newmethod uses196PATCH/noCLS/noXY;strongS/R/Fkeeporiginal input. No newimages/encoder/extraction/data/panel/patient/seed.',object='Two32RFF full768-input rolemeasure embeddings;source-only token/embedding scalers;spotwise product tensor;no guessed token registration or patientmarginal calibration.',learning='Mask-specific FE objective sum observed1/(P*Np)*centered_error_squared +(.01/G)sumB_squared; supported-patient equal composition-adjusted intercept; clippednative query. Sign unrestricted; no latentpositiveprogramme/no sourcecountconvexhull restriction.',finite='All12fresh newsource learners;oneexactdualSPD transaction<=100MAX,12newtriallimit,240totalincl30probe/save-sidecar,300worker;normal residualinf/max1rhsinf<=1e-10,all12B-G2^-k*gJ UNNORMALIZED probes sameJ relativethreshold1e-4;noclip/noadopt.',controls='Samepaired pooled native ridge G;literal superset2144featureFE GpolyP withsameleadingC/penalty;additiveFE removalC0;sameS strongestexactR5LOCALG plus R exactcountC,F exactFgeneric,M exactmean. SamepairedsameFE identical, not a distinct control.',minimum_signal_gate='ALL3/ALL8 adequate andgloballysealed before once-only realrawrisk. 1-mean_patientC/min_aggregate_referenceG/P/S/R/F/M>=.20 ANDmeanC<meanC0. No perpatientstitchedwinners,selection/filter/endpoint/seed/sourcechange.',limits=['NINEpriorcompleteadaptivecandidates failed20;thisisadaptive development,not independent confirmation','OneHER2ST3patients/ROI36/hash256/QCconditionalpanel/pretrainingoverlapunknown','32RFF finite nullspace/featureapproximation;full768inputdoesnotpreserveallinformation','Onlyspotlevel role cooccurrence;not registeredtoken/cellcoupling orbiologicalidentifiability','FElearns onlywithinpatientvariation;sourcecapture/biologyoffsetnotidentified;newpatientinvisibleoffsetmeanassumption explicit','Fixedridge/probe qualification numericalonly;response extrapolation canharm;Gpoly containsC;strongS maywin','No scientificgain/publication/SOTA/NatureMethodsgrade until actual evidence'],mathematics=pin(base+'d407_whole_alternative_v045.md'),integration=pin(base+'d407_distribution_integration_v045.json'),independent_check=pin('work/d407_distribution_constructed_v045/check_678d4d445824/receipt.json'),actual_fourmode_worker_resource=pin(resource),independent_runner_review=pin(base+'d407_distribution_runner_review_v045_cpu.json'),server_authorized=False,retries=0)
 c['work_inventory']=dict(wrapper_fits=24,fresh_queries=24,new_cold_response_learners=12,exact_registered_reference_loads=9,constant_fits=3,coefficient_dims=dict(C=1088,G=1088,P=2144,C0=64),maximum_dual_rows=72,maximum_accepted_steps=100)
 W.checked(c)
 # Reuse actual prior ancestry evidence, recheck all exact seals/metadata;
 # execution workers independently run original full validators again.
 prior=read(base+'d407_native_program_production_closure_v044d.json');assert prior['status']=='PASS'
 ancestry=[]
 for case in c['cases']:
  observed={}
  for label,kind,armid in [('S','scene_parents','G'),('R','count_parents','C'),('F','parents','G')]:
   parent=c[kind][case]
   for key in ('card','fit_result','state_arrays','state_meta'):W.R.pin(parent[key])
   meta=read(parent['state_meta']['path']);fr=read(parent['fit_result']['path']);pc=read(parent['card']['path'])
   assert parent['outer_case']==case and parent['arm_id']==armid and meta['source_cases']==c['folds'][case]['train'] and meta['source_ids']==[c['ids'][x] for x in c['folds'][case]['train']]
   assert meta['panel']==c['panel'] and pc['panel']==c['panel'] and pc['seed']==405 and pc['roi']==36
   assert fr['status']=='QUALIFIED_RETURNED_MODEL' and fr['arrays']['sha256']==parent['state_arrays']['sha256'] and fr['meta_sha256']==parent['state_meta']['sha256']
   observed[label]=dict(registered_card_sha=parent['card']['sha256'],arrays_sha=parent['state_arrays']['sha256'],meta_sha=parent['state_meta']['sha256'])
  ancestry.append(dict(case=case,live_seals=observed,original_actual_proof=pin(base+'d407_native_program_production_closure_v044d.json'),scope='Actual prior full ancestry validation reused at unchanged seals; worker original validators rerun before query'))
 cp='protocols/d407_distribution_minimum_v045.json';write(cp,c)
 code='import json;from pathlib import Path;from work.research_hub_20261016 import d407_distribution_minimum_runner_v045 as W;c=json.loads(Path('+repr(cp)+').read_text());W.checked(c);print(json.dumps(W.identity(c)))'
 child=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True,timeout=45);assert child.returncode==0,child.stderr
 closure=base+'d407_distribution_production_closure_v045.json';write(closure,dict(status='PASS',card=pin(cp),fresh_child_identity=json.loads(child.stdout),ancestry=ancestry,resource=pin(resource),real_fit_dispatched=False,scientific_gain_claimed=False))
 g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();old=s['nodes'][s['current']['D407_PROGRAM_REMAINING_ADMINISTRATIVE_V045']];n={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')}
 n.update(id='D407_DISTRIBUTION_FIRST_LOCAL_REAL_V045',status='OPEN',unresolved_joint='First complete distribution response all3/all8 raw-native increment against pooled/superset/removal/strongestlocal and prior exact references.',premise=dict(id='WholePairedTissueMeasureNativeResponseAfterNineNegatives',version_sha=pin(base+'d407_distribution_response_v045.py')['sha256']),source_pins=[gp(p['path'],'EXACT_DISTRIBUTION_REAL_IMPORT_CLOSURE') for p in c['source_pins']],required_inputs=[gp(cp,'EXACT_FROZEN_FIRST_DISTRIBUTION_CARD'),gp(closure,'ACTUAL_RESOURCE_SOURCE_CALLER_REFERENCE_CLOSURE')])
 n['output_contract']=dict(kind='REAL_DEVELOPMENT',scope='DISTRIBUTION_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT')
 n['semantic'].update(learning_operation='WithinPatientNativeFixedEffectsExactDualRidge',predictive_operation='PairedTissueMeasureSignedResponseWithNativeAnchor');n['owner'].update(id=c['owner'],write_scope=[str(ROOT/c['output'])]);n['budget'].update(seconds=3600,fit_calls=24);n['controls']=['SAMEPAIRED_POOLED','SUPERSET_GPOLY_FE','ADDITIVE_FE_REMOVAL','EXACT_R5LOCALG','EXACT_COUNT_C','EXACT_F_GENERIC','EXACT_MEAN']
 job=dict(card_sha=pin(cp)['sha256'],source_sha=E.digest(sorted(x['sha256'] for x in n['source_pins'])),input_sha=E.digest(c['folds']),config_sha=E.digest(c['arms']),protocol_id=c['scientific_contract']['study_id'])
 with g.writer(c['owner'],6):
  s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V045.FIRST_DISTRIBUTION_REAL_NODE',expected_revision=s['revision']);a=g.begin(n['id'],job,event_id='V045.FIRST_DISTRIBUTION_REAL_BEGIN',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
 assert a['dispatch_allowed'];write(base+'d407_distribution_real_admission_v045.json',a);print(json.dumps(dict(admitted=True,card=pin(cp),attempt=a['attempt']['id'])))
if __name__=='__main__':main()
