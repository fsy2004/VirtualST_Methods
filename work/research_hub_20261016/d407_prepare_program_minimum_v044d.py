"""Prospective first shared molecular-program minimum with all required controls."""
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
    model='work/research_hub_20261016/d407_native_program_v044d_fast.py';assert pin(model)['sha256']=='ec8db64b9e459eda76290df5f63f770ef1e11d00ba27fc25aee06bfd4a770b69'
    proofs=['work/d407_native_program_constructed_v044d/check_6923dceb28d2/receipt.json','work/d407_native_program_fast_constructed_v044d/check_4dcd27ea8920/receipt.json']
    for p in proofs:assert read(p)['status']=='PASS'
    resource='work/d407_program_h_resource_v044d/run02/receipt.json';assert read(resource)['status']=='PASS' and read(resource)['real_RNA_read'] is False
    previous='protocols/d407_scene_transfer_minimum_v044c_r5.json';old=read(previous);c=copy.deepcopy(old)
    c.update(status='ROOT_FROZEN_NATIVE_PROGRAM_V044D',variant='EXACT_JOINT_NATIVE_PROGRAM_R2_FAST_V044D',output='work/research_hub_20261016/d407_native_program_local_v044d/run01')
    sources=[p['path'] for p in c['source_pins']]+[model,'work/research_hub_20261016/d407_native_program_v044d.py','work/research_hub_20261016/d407_program_bounded_solver_v044d.py','work/research_hub_20261016/d407_program_minimum_runner_v044d.py']
    c['source_pins']=[pin(p) for p in sorted(set(sources))];c['scene_parents']={}
    for case in c['cases']:
        base=old['output']+'/'+case+'/G_fit';c['scene_parents'][case]=dict(card=pin(previous),fit_result=pin(base+'/fit_result.json'),state_arrays=pin(base+'/state_arrays.npz'),state_meta=pin(base+'/state_meta.json'),outer_case=case,arm_id='G',source_sha256=pin('work/research_hub_20261016/d407_scene_transfer_v044c_r5.py')['sha256'])
    c['arms']=[]
    for name,role,mode,module in [('C','candidate','joint',model),('G','reference','mean_only',model),('P','reference','poisson',model),('C0','removal','no_nuisance',model),('S','reference','reference_scene_local','work/research_hub_20261016/d407_scene_transfer_v044c_r5.py'),('R','reference','reference_count','work/research_hub_20261016/d407_count_native_v044a.py'),('F','reference','reference_linear','work/research_hub_20261016/d407_patient_operator_v043f.py'),('M','reference','mean','work/research_hub_20261016/d407_patient_operator_v043f.py')]:
        config=dict(mode=mode,seed=405);bounds=[dict(path='reference_validated',min=1,max=1)] if name=='S' else [dict(path='final_head_residual',max=1e-8 if name=='F' else 1e-10)]
        if name in ('C','G','P','C0'):
            config['solver_seconds']=240;bounds=[dict(path='accepted_steps',max=100),dict(path='probe.completed_trials',min=12,max=12),dict(path='probe.feasible_trials',min=12,max=12),dict(path='probe.maximum_relative_selection_decrease',max=1e-4)]
        c['arms'].append(dict(id=name,role=role,module=module[:-3].replace('/','.'),config=config,accepted_statuses=['QUALIFIED'],diagnostic_bounds=bounds))
    c['scientific_contract']=dict(study_id='D407_SHARED_NATIVE_PROGRAM_JOINT_LAW_V044D',version='FIRST_REAL_PROGRAMME_SINGLE_CANDIDATE_NO_REPLAY',
      hypothesis='H-visible shared nonnegative molecular programs with exact joint count nuisance marginalization improve H-only captured-panel means through joint supervision, without spending predictive slots on a dedicated invisible RNA fluctuation.',
      information='Same frozen late local/context197 tokens,normalizedweights,wholedeclaredH-ROI; original14encoder provenance/overlap limits; noRGB/input/cohort/gene/patient/seed expansion',
      model='K4 positive programs beforetokenpool; wholeHfield contextmean; normalized sharedV/b; fourlocalprogrambits plusoneindependentrelativeRNA-noisebit (32states), threepatient-amplitude nodes summedOUTSIDEsiteproducts; exactlaw not continuousquadrature',
      query='Unconditional H-only meanb+fV; noqueryRNA/capturecalibration/posteriors, no sourceRNA/H memory; wholefield beforeslicingrequestedIDs; currentpilotbankadapter identitypinned',
      objective='Patient-balanced R/Q + exact marginal negativecountlikelihood/Np + samepredictive unitboxridge + jointshape ridge + .01sum6variances/6; mean_only removesNLL/noiseparams, poisson usesindependentPoisson+sameR/Q; no_nuisance disablesdedicatedtau/W only',
      fitting='Coldseed405 samepredictiveinitialization/allmodes; genuineL-BFGS-Bmaxcor16/strictauditedNEW_X/max12newfulltrials; max100accepted;240SECONDSfitentryinclpreprocess/30reserve;300worker; source-onlysupport validity',
      numerics='Allpositive sharedvariance Decimalp/p+20<=512, abs1e-12+rel1e-10 agreement; exact0incllocalposteriorvariance; exactstablepaired localderivatives,currentfirstorderVJP (noautogradHessian); fastbatchedsameobjective/ALLgrad validated',
      qualification='All12 unitboxpanel*2^-k UNNORMALIZED gJ probes,maxrelativeJdecline1e-4,incumbentgradientFULL/candidatesvalue-only sameJ/precision; finiteprocedure not global/multidirectionstationarity. Science scoreunpenalizedRAW MSE.',
      minimum_signal_gate='All8/all3 qualified andgloballysealedbeforeONESCORE;1-mean_patientC/min_aggregate_referenceG/P/S/R/F/M>=.20 AND meanC<meanC0; nofoldwinner/genefilter/panel/seed/endpointchange',
      controls='SameFULL predictionclass HfieldMSE G and Poissonfactor P; C0sameclass/sharedprograms withdedicatednoisebitoff (capacitycompetitionremoval); exactfrozenR5LOCALG S, countG_C R,F_G F,meanM',
      limits=['Eightpriorcompleteadaptivecandidatesfailed20; sameoneHER2STcohort3patients/ROI36/hash256/QCconditionedpanel/pretrainingoverlaplimit','Onlymeanclasspreserved;jointlikelihoodcanstillharmmeanestimation ifnoise lawwrong; factors/populationamplitude notbiologicallyidentified','Hindependentnewpatientmultipliercannotbeestimatedfromquery; targetvisibleoracle scalars NEVERused','Positiveconditionalcovariancerestriction andK4canmissantagonistic/manyprogramsignals; no hiddenstaterescue','Noexternalconfirmation/SOTA/NatureMethodsgrade/geneprogramme/capturecausalityclaim; fullgoals remainopen'],
      source_proofs=[pin(p) for p in proofs],resource_probe=pin(resource),resource_scope='RealretainedH/inventedcounts only; oldfullobjective3.75s, source-equivalent syntheticfastfullobjective1.532s; doesnotguarantee100steprealadequacy',
      method_spec=pin('work/research_hub_20261016/d407_next_native_operation_v044d.md'),independent_math_challenge=pin('work/research_hub_20261016/d407_next_native_challenge_v044d.md'),server_authorized=False,retries=0)
    c['work_inventory']=dict(wrapper_fits=24,fresh_queries=24,new_cold_learners=12,constant_fits=3,exact_registered_reference_loads=9,maxaccepted_perlearner=100,localstates_joint=32,patientstates_joint=3,predictive_programs=4,maximum_programme_active_parameters=2181)
    from work.research_hub_20261016 import d407_program_minimum_runner_v044d as runner
    runner.checked(c);from work.research_hub_20261016 import d407_count_native_v044a as G
    ancestry=[]
    for case in c['cases']:
        fields=[dict(case=x,ids=tuple(c['ids'][x]),bank=str(ROOT/c['precomputed_H_bank']['path'])) for x in c['folds'][case]['train']]
        _,ss=runner.reference_scene(fields,dict(panel=c['panel'],parent=c['scene_parents'][case]));_,rr=runner.C.B.reference_count(fields,dict(panel=c['panel'],parent=c['count_parents'][case]));_,ff=G.reference_state(fields,dict(panel=c['panel'],parent=c['parents'][case]));ancestry.append(dict(case=case,S=ss['reuse'],R=rr['reuse'],F=ff['reuse']))
    cp='protocols/d407_native_program_minimum_v044d.json';write(cp,c)
    code="import json;from pathlib import Path;from work.research_hub_20261016 import d407_program_minimum_runner_v044d as r;c=json.loads(Path('"+cp+"').read_text());r.checked(c);print(json.dumps(r.R.identity(c)))"
    child=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True,timeout=45);assert child.returncode==0,child.stderr
    closure=dict(status='PASS',scope='PROGRAMME_COMPLETE_LAW_GRADIENT_PUBLIC_H_FAST_EQUIVALENCE_RESOURCE_REFERENCE_CALLER',model=pin(model),proofs=[pin(p) for p in proofs],resource=pin(resource),identity=json.loads(child.stdout),ancestry=ancestry,card=pin(cp),real_programme_fit_dispatched=False,scientific_gain_claimed=False)
    fp='work/research_hub_20261016/d407_native_program_production_closure_v044d.json';write(fp,closure)
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();base=s['nodes'][s['current']['D407_NATIVE_MOLECULAR_SCENE_R5_LOCAL_REAL_V044C']]
    n={k:copy.deepcopy(v) for k,v in base.items() if k not in ('version','semantic_key','premise_key')}
    n.update(id='D407_NATIVE_PROGRAM_FIRST_LOCAL_REAL_V044D',status='OPEN',unresolved_joint='First realH-to-sharedprogramme exactnativecountlaw vsFULLsame-meanMSE/Poisson andmeanpreservingnuisanceremoval plusstrongerfrozenlocal/count/linear/constant; allfoldssealedbeforeoutcomes.',premise=dict(id='SharedMolecularProgrammeMeanAndExactRNAFluctuationLawAfterEightNegatives',version_sha=pin(model)['sha256']))
    n['semantic'].update(learning_operation='ExactJointCapturedPanelProgrammeMEstimatorWithMeanPreservingRNAFluctuation',predictive_operation='WholeHDrivenPositiveSharedSignatureNativeMean')
    n['owner'].update(write_scope=[str(ROOT/c['output'])]);n['budget'].update(fit_calls=15,seconds=3600)
    n['controls']=['SAME_MEAN_NATIVE_MSE','SAME_MEAN_POISSON_FACTOR','DEDICATED_NUISANCE_REMOVAL','FROZEN_R5_LOCAL_G','FROZEN_COUNT_C','FROZEN_F_G','EXACT_MEAN']
    n['source_pins']=[gp(p['path'],'EXACT_PROGRAMME_IMPORT_CLOSURE') for p in c['source_pins']];n['required_inputs']=[gp(cp,'EXACT_FROZEN_PROGRAMME_CARD'),gp(fp,'ACTUAL_SOURCE_RESOURCE_CALLER_REFERENCE_CLOSURE')]
    n['output_contract']=dict(kind='REAL_DEVELOPMENT',scope='PROGRAMME_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT')
    job=dict(card_sha=pin(cp)['sha256'],source_sha=E.digest(sorted(p['sha256'] for p in n['source_pins'])),input_sha=E.digest(c['folds']),config_sha=E.digest(c['arms']),protocol_id=c['scientific_contract']['study_id'])
    with g.writer(c['owner'],5):
        s=g.apply(dict(op='NODE',payload=dict(node=n)),event_id='V044d.FIRST_PROGRAMME_REAL_MINIMUM_NODE',expected_revision=s['revision'])
        a=g.begin(n['id'],job,event_id='V044d.BEGIN_FIRST_REAL_PROGRAMME_MINIMUM',expected_revision=s['revision'],authorization=dict(real_fit_protocols=[job['protocol_id']],card_sha=job['card_sha']))
    assert a['dispatch_allowed'];write('work/research_hub_20261016/d407_native_program_real_admission_v044d.json',a)
    print(json.dumps(dict(card=pin(cp),closure='PASS',admitted=True,scientific_gain_claimed=False)))
if __name__=='__main__':main()
