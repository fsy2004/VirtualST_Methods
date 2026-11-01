"""Prospectively freeze the first whole-scene minimum, not expanded validation."""
import copy,hashlib,json,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p):
    f=ROOT/p;return dict(path=p,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size)
def gp(p,scope):return dict(pin(p),path=str(ROOT/p),artifact_id=p,scope=scope)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    model='work/research_hub_20261016/d407_scene_transfer_v044c_r5.py'
    proof='work/d407_scene_transfer_r5_constructed_v044c/check_bb53fde94079/receipt.json'
    assert read(proof)['status']=='PASS' and pin(model)['sha256']=='49b0619bd97a3773eacdef6b042d82b2ccc2df0f3988e30284e20e0174e192e3'
    resource='work/d407_scene_h_resource_v044c/run01/receipt.json';assert read(resource)['status']=='PASS' and read(resource)['real_RNA_read'] is False
    c=read('protocols/d407_motif_interface_minimum_v044b.json');c.update(status='ROOT_FROZEN_SCENE_TRANSFER_R5_V044C',variant='DENOISED_MOLECULAR_FIELD_SCENE_R5_V044C',output='work/research_hub_20261016/d407_scene_transfer_local_v044c/run01')
    sources=[p['path'] for p in c['source_pins']]+[model,'work/research_hub_20261016/d407_scene_transfer_v044c.py','work/research_hub_20261016/d407_scene_transfer_v044c_r3.py','work/research_hub_20261016/d407_scene_transfer_v044c_r4.py','work/research_hub_20261016/d407_scene_minimum_runner_v044c.py']
    c['source_pins']=[pin(p) for p in sorted(set(sources))];c['arms']=[]
    for name,role,mode,module in [('C','candidate','scene',model),('G','reference','local',model),('C0','removal','unsmoothed',model),('P','reference','reference_count','work/research_hub_20261016/d407_count_native_v044a.py'),('R','reference','reference_linear','work/research_hub_20261016/d407_patient_operator_v043f.py'),('M','reference','mean','work/research_hub_20261016/d407_patient_operator_v043f.py')]:
        bounds=[dict(path='final_head_residual',max=1e-8 if name=='R' else 1e-10)]
        config=dict(mode=mode,seed=405)
        if name in ('C','G','C0'):
            config['solver_seconds']=240
            bounds=[dict(path='accepted_steps',max=100),dict(path='maximum_field_residual',max=1e-10),dict(path='maximum_saved_field_residual',max=1e-10),dict(path='maximum_gamma_root_tolerance_ratio',max=1.),dict(path='probe.completed_trials',min=12,max=12),dict(path='probe.feasible_trials',min=12,max=12),dict(path='probe.maximum_relative_selection_decrease',max=1e-4)]
        c['arms'].append(dict(id=name,role=role,module=module[:-3].replace('/','.'),config=config,accepted_statuses=['QUALIFIED'],diagnostic_bounds=bounds))
    c['scientific_contract']=dict(study_id='D407_NATIVE_MOLECULAR_SCENE_R5_MINIMUM_V044C',version='FIRST_REAL_R5_NO_REPLAY_NO_FALLBACK',
      hypothesis='Full retained encoded-token scene correspondence and H-graph-denoised centered molecular contrast transfer improve native-count means under cross-patient supervision, beyond strongest same-information local/reference operations.',
      candidate='Only R5 scene; immutable R2 predictor plus qualified R5 bounded finite learner; no routed/motif/R2/R3/R4 alternative fallback',
      information='Existing frozen ORIGINAL14 late local/context197 tokens+normalized localweights/uniformcontext+XY; fitting-only raw RNA/masks; no query RNA, no all5role claim',
      representation='Fixedseed405 projection32; all patch spatial arrangements+D4 marginal unary; null-state finite40rowFGW; source H-graph double-centered native contrast fields; exact patient-entry weighted native anchor',
      fitting='CPU64 genuine SciPy1.16.3 L-BFGS-B16 with auditedFG/NEW_X; coldtheta; warm10+10+10+hard70MAX100; projectedstationarityearlystop as specified; 240SECONDS fromfitentry inclcache/30SECONDSprobe reserve;300worker; max12newfulltrials peracceptedupdate',
      certificate='All12 unitbox probes u-step*gJ, step=panelcount*2^-k unnormalized; max relative REGULARIZED deployed J decrease<=1e-4; exact gamma chain, rootrelative1e-8 andfieldSPD1e-10; no global/multidirection/stationarity claim atphasecap',
      scientific_endpoint='UNPENALIZED native raw-count MSE. J penalty never enters scientific scoring.',
      minimum_signal_gate='All6/all3 qualified and globallysealed BEFORE one score; 1-mean_patientC/min_mean_referenceG/P/R/M>=.20 AND meanC<meanC0; no foldwinner stitching/patient/panel/seed/endpoint change',
      controls='G exact same fullH/denoisedfields/nativeanchor/sourcelearning but zero-iteration local map; C0 same scene but unsmoothed masked centered observed contrasts; P exact frozen countG_C, R exact frozen F_G, M exact constant',
      minimum_scope='First D407 discriminating adaptive minimum; corestronggeneric/removal complete for THIS contrast, not fullmechanism validation',
      deferred_expanded_controls=['same_orientation component','fixed versus learnedrelations','explicit XYregistration alternative','source centering component','additional full-context architectures and independent cohorts'],
      boundaries=['Seven prior complete adaptive candidates failed20percent; no current method has passed','One repeatedly adaptive HER2ST cohort3patients/ROI36/hash256/exportedQC conditionalpanel/pretraining limits','State explicitly retains PRIVATE sourceH/denoisedRNAderived fields/masks, all arrays remain outsideGit','Shared fittingH scaler is transductive for pseudoqueryH only, no pseudoqueryRNA in its reference memory; real query usesfrozen scaler','Two single-source episodes do not prove new-source ensemble cardinality calibration','No individual D4/XY/centering causal mechanism, independent confirmation, SOTA or NatureMethods-grade claim'],
      source_numerical_proofs=[pin(proof),pin('work/d407_scene_transfer_r4_constructed_v044c/check_6ebd15c2ebb8/receipt.json'),pin('work/d407_scene_transfer_constructed_v044c/check_82a525877ea1/receipt.json')],resource_probe=pin(resource),
      method_spec=pin('work/research_hub_20261016/d407_scene_reconstruction_v044.md'),independent_math_challenge=pin('work/research_hub_20261016/d407_scene_challenge_v044.md'),server_authorized=False,retries=0)
    c['work_inventory']=dict(wrapper_fits=18,fresh_queries=18,new_cold_learners=9,constant_fits=3,registered_reference_reloads=6,maximum_accepted_per_learner=100,maximum_complete_evaluations_per_learner=1217,source_episodes_per_evaluation=2,finite_scene_map_steps=40,field_batch_gene_dimension=256)
    from work.research_hub_20261016 import d407_scene_minimum_runner_v044c as runner
    runner.checked(c)
    # Verify frozen registered P/R identities and fitting-only ancestry, no fits
    # or query predictions/held numerical target access during this preparation.
    from work.research_hub_20261016 import d407_count_native_v044a as G
    ancestry=[]
    for case in c['cases']:
        fields=[dict(case=x,ids=tuple(c['ids'][x]),bank=str(ROOT/c['precomputed_H_bank']['path'])) for x in c['folds'][case]['train']]
        _,p=runner.B.reference_count(fields,dict(panel=c['panel'],parent=c['count_parents'][case]));_,r=G.reference_state(fields,dict(panel=c['panel'],parent=c['parents'][case]));ancestry.append(dict(case=case,P=p['reuse'],R=r['reuse']))
    cp='protocols/d407_scene_transfer_minimum_v044c_r5.json';write(cp,c)
    code="import json;from pathlib import Path;from work.research_hub_20261016 import d407_scene_minimum_runner_v044c as r;c=json.loads(Path('"+cp+"').read_text());r.checked(c);print(json.dumps(r.R.identity(c)))"
    child=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True,timeout=45);assert child.returncode==0,child.stderr
    closure=dict(status='PASS',scope='COMPLETE_NATIVE_SCENE_NUMERICAL_PROOFS_FULLH_RESOURCE_FRESH_CALLER_AND_REFERENCE_ANCESTRY',model=pin(model),proof=pin(proof),resource=pin(resource),identity=json.loads(child.stdout),ancestry=ancestry,card=pin(cp),real_scene_fit_dispatched=False,scientific_gain_claimed=False)
    fp='work/research_hub_20261016/d407_scene_production_closure_v044c_r5.json';write(fp,closure)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();old=s['nodes'][s['current']['D407_MOTIF_INTERFACE_LOCAL_REAL_V044B']]
    node={k:copy.deepcopy(v) for k,v in old.items() if k not in ('version','semantic_key','premise_key')}
    node.update(id='D407_NATIVE_MOLECULAR_SCENE_R5_LOCAL_REAL_V044C',status='OPEN',unresolved_joint='First full native molecular-scene minimum versus sameH samefield local generic and denoising removal plus strongest exact count/linear/mean references; no source-only adequacy promotion.',premise=dict(id='NativeMolecularSceneCountFieldAndBoundedLearningAfterSevenNegatives',version_sha=pin(model)['sha256']))
    node['semantic'].update(learning_operation='CrossPatientNativeDenoisedSceneFieldWarmHardJBoundedLBFGSB',predictive_operation='FullTokenNullSceneCorrespondenceCenteredNativeContrastMean')
    node['owner'].update(write_scope=[str(ROOT/c['output'])]);node['budget'].update(fit_calls=12,seconds=3600)
    node['controls']=['FULL_H_DENOISED_LOCAL_GENERIC','UNSMOOTHED_SCENE_REMOVAL','FROZEN_COUNT_G_C','FROZEN_F_G','EXACT_CONSTANT']
    node['source_pins']=[gp(p['path'],'EXACT_R5_SCENE_IMPORT_CLOSURE') for p in c['source_pins']]
    node['required_inputs']=[gp(cp,'EXACT_FROZEN_SCENE_MINIMUM_CARD'),gp(fp,'ACTUAL_SCOPED_SOURCE_RESOURCE_CALLER_CLOSURE')]
    node['output_contract']=dict(kind='REAL_DEVELOPMENT',scope='SCENE_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT')
    job=dict(card_sha=pin(cp)['sha256'],source_sha=E.digest(sorted(p['sha256'] for p in node['source_pins'])),input_sha=E.digest(c['folds']),config_sha=E.digest(c['arms']),protocol_id=c['scientific_contract']['study_id'])
    with g.writer(c['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=node)),event_id='V044c.R5_FIRST_SCENE_SCIENTIFIC_MINIMUM_NODE',expected_revision=s['revision'])
        a=g.begin(node['id'],job,event_id='V044c.BEGIN_FIRST_REAL_SCENE_MINIMUM',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_scene_real_admission_v044c_r5.json',a)
    print(json.dumps(dict(card=pin(cp),closure='PASS',admitted=True,scientific_gain_claimed=False)))
if __name__=='__main__':main()
