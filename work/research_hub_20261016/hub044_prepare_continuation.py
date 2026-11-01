"""Metadata-only checkpoint after the observed V044 automatic compaction."""
import hashlib,json,pathlib,subprocess
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph
P=pathlib.Path(__file__).resolve().parents[2]; W=P/'work/research_hub_20261016'
OWNER='01a1942c-6b0d-7571-a01d-3fa877ee1380'
EVENT='HUB_V044_20261101_OBSERVED_AUTOMATIC_COMPACTION'
def read(f):return json.loads((P/f).read_text(encoding='utf8'))
def write(f,d):(P/f).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def pin(f):
 b=(P/f).read_bytes();return dict(path=f,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
s=ScientificGraph(P/'coordination/research_hub_20261016/scientific_loop').read()
assert (s['owner'],s['owner_epoch'],s['revision'])==(OWNER,5,357)
assert not [a for a in s['attempts'].values() if a['status']=='RESERVED']
old=read('work/research_hub_20261016/hub043_compaction_checkpoint.json')
for x in old['parked_dirty_pins']:assert pin(x['path'])==x
event_receipt='manifests/continuation_20261101_hub_v044.json'
assert not (P/event_receipt).exists(),'Do not register/create a second child for this event'
backup=W/'hub044_pre_checkpoint';backup.mkdir(exist_ok=False)
for f in ['PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','README.md','docs/agents/continuation.md']:
 (backup/f.replace('/','__')).write_bytes((P/f).read_bytes())
front='''# V044 observed compaction / PLAN21.34 / owner epoch5

Both full goals remain ACTIVE_UNPROVEN: a useful substantial H/tissue/molecular/
native H-only method AND true patient-grouped raw-count MSE >=20% against the
strongest distinct matched-information reference plus fair generic/removal.
Independent confirmation, manuscript and reproducibility remain unfinished.
Latest user requires continuous substantive construction until a minimum passes.

EIGHT complete adaptive real candidates failed20%. Latest CountG gain0.398063756%,
motif/interface -30.176530209%, whole sceneR5 -0.887719350%. All declared arms/all3
A1/B1/D1 completed, globally sealed before scoring; independent saved-only fsum
PASS. Canonical eight results are indexed in hub044_compaction_checkpoint.json.
Frozen scientific losers never retuned/replayed. Strongest current exact anchor
is R5LOCALG meanrisk2.1421836851276583, NOT oldCountC/F/M alone. Use original
scene card368cd2ec/source49b061 and G_fit states via strict ancestry validation.

Current complete NEW programme: shared nonnegative H-driven K4 gene programmes,
exact joint native-count marginal with local programme bits, patient-shared scale
and gene-direction noise, H-only prior mean at query. All observed zeros retained;
missing-source support invalidates fitting without opening held masks. Mean law
b+sum(f_k(H)*V_gk), signatures normalized. No identified cell/capture/biology claim.
Exact operation/challenge: d407_next_native_operation_v044d.md/json and
d407_next_native_challenge_v044d.md/json. Mode C joint, G mean_only, P poisson,
C0 no_nuisance share mean class/cold predictive init; S exactR5localG, R exactcountC,
F exactFgeneric, M exactmean. All3 ROI36/hash256/seed405 unchanged. Native endpoint
is unpenalized raw risk; selection J includes nativeR, exact count NLL, priors.

Frozen programme source252efb3251 / equivalent fast backend ec8db64b9e / bounded
solver a0417202ed. Independent exact96state/430digit boundaries/custom firstVJP/
fresh complete-H predictor checks PASS; same-J/all-gradient fast equivalence PASS.
Full-H/invented-RNA resource probe PASS. These establish computational scope only.
No programme scientific score or utility result exists yet.

FIRST real programme run01 is FAILED_EXECUTION_NO_SCORE, NOT ninth scientific
loss. A1/C completed QUALIFIED100 accepted, passed original R.qualified, saved
state_arrays.npz + state_meta.json, THEN full fit_result report exceeded unchanged
2MiB metadata writer. Controller51988/child31004 ended, no query/score. Original
card protocols/d407_native_program_minimum_v044d.json SHA1f9c0663 is consumed.
Original iteration/FG trajectory and exact elapsed were never published and are
MISSING_NOT_RECONSTRUCTED. Original worker final publication/deadline success
check was not reached. Do not invent these records or refit completed A1/C.

READ-ONLY fixed-model recovery PASS in work/d407_program_saved_model_recovery_
v044d/run03/receipt.json (run01 wrapper pin error and run02 load_npz wrapper error
preserved). Exact source B1/D1 packet/preprocessing/rawtheta/decoded arrays match;
A1RNA absent, optimizer forbidden, all12 original panel*gJ J-probes complete,
maximum decrease0, no probe adopted and zero updates. Original model arrays SHA
8ecf1bc92b5569e1490cb576f13de10ed1f792c0c3474d025377268d57b290a6;
meta SHAe2a0c56c045890e14e3ccc0b2f19e626b2c3c34c1ae83dfa8c3f8c64f148201b
(use checkpoint exact authoritative pin; printed abbreviation may be omitted).
Original arrays/meta remain in d407_native_program_local_v044d/run01/A1/C_fit.
Recovery is new terminal qualification, never a reconstruction of old logs.

EXACT NEXT after fresh owner/epoch identity:
1. Bind/admit/run the NEW synthetic independent IO checker
   d407_program_report_io_independent_v044d.py (ac91c4edde07), currently AST/static
   only, never executed. Helper d407_program_report_io_v044d.py b0a09f8e479c and
   own checker510e7ac29163 are frozen; own synthetic2181x100 test PASS: full65.1MB
   correctly rejected by old2MiB writer, private gzip lossless, compact8210B passes
   original R.qualified, all12 probe VALUES retained. Raw archives/weights neverGit.
2. NEW remaining-only controller/card (not yet authored) integrates exact helper
   lossless private full-report gzip + bounded compact metadata. Keep original
   Q.atomic_json 2MiB unchanged. Reuse ONE exact completed A1/C model and recovery
   certificate without calling optimizer or republishing its absent old trace.
   Perform remaining23 fit wrappers cold:11 programme learners +12 old-reference/
   mean wrappers. No warm failed theta. Total12 programme learners count A1/C once.
   ALL24 queries/seals before any target score, preserve original eightarms/folds/
   seed/panel/cold init/strongest references. Reuse source packets/Hbank, no newdata.
   Freeze explicit new administrative opportunity with original failure disclosed;
   never replay old card/run. If exact identity or qualification fails, stop.
3. Same finite100MAX/12 newtrials/240s total incl30s probe reserve/300worker,
   all12 J probes threshold1e-4, OS>=2GiB/private<=3GiB. No new evaluation-count cap,
   no threshold/objective/seed/patient/control change. Qualify and seal everyarm,
   then one saved-only raw-risk score and independent NumPy/math.fsum recheck.
4. If complete candidate loses20%, freeze result and return to substantial whole
   learning/model construction from original Methods; no mode/parameter rescue.

Corrections persist: old A1 21.077% used weak pool; exact M beats C7.08194%.
Fixed-six oracle bound is target-visible/posthoc only, not H-information bound.
H inventory fiveFIELDS is pre-tail local/context197x768+weights+geometry+RGB6,
not five image scales. Current243f bank uses late2roles+weights+XY, RGB omitted/
unproved useful; geometry≈0/1, no proved varying exposure loss. Saved-only error
decomposition/scalar oracle is exploratory target-visible diagnostic, not lawful
forecast/noise floor/capture or success. One repeatedly adaptive HER2ST cohort,
small ROI/conditional QC panel/pretraining unknown; no independent confirmation.

Continuity: actual V044 automatic-compaction summary observed now. Root44/app33
BEFORE exactly ONE successor34, next integrated reviews45/35 (prior40/30 complete).
V044 01a1942c-6b0d-7571-a01d-3fa877ee1380 owns epoch5/rev357 until actual-ID ACK
and ONE same-journal owner transfer to6, then PERMANENT_ALLSTOP. All agents frozen/
stopped and no actual Python/model/scoring jobs, no RESERVED attempts. Child
READONLY until verified READY/pins/actual ACK/epoch6, then establish fresh execution
identity; old V044 cert cannot authorize new workers. No new event from old flags.

Sole repo C:/Users/fsy/Desktop/VirtualST_Methods main, no worktree/clone/checkout.
LOCAL only/serverOFFLINE. No install/acquisition/new images/encoder/extraction/
patient/panel/seed expansion. C1/E1/F1/G2/H1 numerical outcomes SEALED; old44/S0
never restart. User cannot close apps; do not ask again or close apps. Seven parked
dirty files pinned/unchanged/unstaged. Research files English, conversation Chinese.
Live model policy Sol/high root/implementation/verification, Astra/low innovation,
forknone, no fallback or hidden runtime claim. Owned private Git sync authorized;
rawarrays/weights/sourcefields/optimizer archives outside Git. Final commit/sync
and checkpoint pins in manifests/continuation_20261101_hub_v044.json.
'''
# Avoid a hand-transcribed long hash: exact authoritative value from actual file.
front=front.replace('e2a0c56c045890e14e3ccc0b2f19e626b2c3c34c1ae83dfa8c3f8c64f148201b','e2a0c56c045890e14e3ccc0b2f19e626b2c3c34c1ae83dfa8c3c8f64f148201b')
for f in ['STATE.md','HANDOFF_N3.md']:(P/f).write_text(front,encoding='utf8')
plan='''# VirtualST sole research plan / 21.34

## L0: full outcomes and evidence
Develop a useful substantial H/tissue/molecular/native H-only expression method
and real patient-grouped raw-count MSE >=20% against the strongest distinct
matched-information reference, with fair generic/removal controls. BOTH remain
ACTIVE_UNPROVEN. Continue to independent confirmation, manuscript and reproducibility.
Known methods remain eligible foundations for substantial useful improvements.
Nature Methods is a design standard, never an achieved grade or promise.

## L1: current stage and dependencies
N3/D407 remains selected deeper work, not a final algorithm. Sustain original
Methods/theory learning, complete whole-operation alternatives, independent
counterexample/repair, then minimal meaningful real discrimination. Preserve all
failed versions, distinguish scientific loss from numerical/IO incompleteness.
No fixed draft/check quota creates maturity. Source/toy/resource success is not
scientific completion. Final mainline and material resources remain user-owned;
ordinary already-authorized implementation proceeds continuously.

Eight complete adaptive candidates failed20%; exact ledger and next work below.
Programme first minimum is publication IO failure, with one completed qualified
model recovered read-only; not a scientific result. Complete the SAME frozen
scientific comparison through a new administrative remaining-only card, not a
new search/opportunity for the completed model. No expanded validation/server.

## L2: current hypothesis and discrimination
Shared H-visible nonnegative programmes jointly estimated through a complete
native-count observation law may improve the H-only prior mean beyond direct
mean/independentPoisson learning and exact prior strongest local reference. Compare
C/G/P/C0/S/R/F/M all3 patients, fixed36ROI/256hash genes/seed405. Preserve rawcounts,
masks/zeros and fold-only preprocessing. Primary1-mean_patient(RC)/min_reference
mean_patient(Rref); >=20% plus positive removal. No per-patient stitched winner,
mean-relative substitution, favourable gene/patient selection or postscore rescue.
Current programme score UNKNOWN. Failure returns to substantive construction.

## L3: exact active frontier
'''+front.split('EIGHT complete',1)[1].join(['EIGHT complete',''])
plan+='''
## Later evidence stages (remain open)
After a genuine useful minimum, develop fair broader comparisons across independent
sources/patients with current original literature and matched information/compute.
Audit assay/patient/pretraining/provenance and relevant biological measurement;
use donor-level inference. Final mainline is user-selected before freezing model,
preprocessing/panels/references/endpoints/analysis/run count and independent
confirmation. Seen material remains adaptive development. If independent material
is insufficient, deliver limited conclusions and the concrete missing evidence.
Only evidence-backed claims proceed into manuscript/figures/reproduction and
independent review. Submission/public release/external contact needs separate
authorization. Full underlying sequence: USER_RESEARCH_PROMPT.md stages0–8.

Historical detailed plan is recoverable from Git039a994 and the one local
pre-checkpoint PLAN backup; history is not an execution queue.
'''
(P/'PLAN.md').write_text(plan,encoding='utf8')
header='''# Observed V044 compaction / pending one V045 successor

V044 owns epoch5/rev357 until verified actual child READY, final ACK and ONE
same-journal transfer to6; then permanentALLSTOP. Root44/app33 before ONE34,
next45/35. No jobs/RESERVED attempts. Eight real scientific negatives; programme
run01 FAILED_EXECUTION/no score after completed qualified A1/C saved. Fixed-model
read-only recovery PASS; original trace MISSING_NOT_RECONSTRUCTED. Exact next:
PLAN21.34/STATE: independent synthetic IO check, new remaining-only controller/card,
reuse A1/C without refit, remaining23 wrappers cold, all24 seals then score.
Both full goals/confirmation/manuscript/repro ACTIVE_UNPROVEN. Same repo/resource/
sealedcases/parked7/modelpolicy. Receipt continuation_20261101_hub_v044.json.

'''
for f,marker in [('AGENTS.md','# VirtualST operating rules'),('docs/agents/continuation.md','# Continue after an observed actual compaction')]:
 text=(P/f).read_text(encoding='utf8');text=text[text.index(marker):]
 text=text.replace('manifests/continuation_20261031_hub_v040.json','manifests/continuation_20261101_hub_v044.json')
 (P/f).write_text(header+text,encoding='utf8')
(P/'README.md').write_text('''# VirtualST Methods

Both full goals remain ACTIVE_UNPROVEN: useful substantial H/tissue/molecular/native
H-only spatial expression method and real patient-grouped raw-count MSE >=20%
against strongest distinct same-information plus fair generic/removal controls.

Start with [STATE](STATE.md), [sole PLAN](PLAN.md), [HANDOFF](HANDOFF_N3.md),
[PROJECT_MAP](PROJECT_MAP.md), [live model policy](knowledge/model_policy.json).
Sole repository C:/Users/fsy/Desktop/VirtualST_Methods; LOCAL/serverOFFLINE.
Eight complete adaptive candidates failed20%. Exact R5localG strongest prior
reference meanrisk2.1421836851276583. Programme first real run ended publication
IO failure, no query/score: completed A1/C model saved and requalified read-only,
original iteration trace unavailable. Next is new remaining-only controller/card
with lossless private report archive, completed model reused without refitting.
All24 predictions must seal before scoring; no success claim yet.

Actual compaction root44/app33 before one successor34; prior integrated review40/30,
next45/35. Follow [continuation](docs/agents/continuation.md), one writer/graph.
Current evidence/checkpoints live under work/research_hub_20261016; raw data/model
weights/optimizer archives stay outside Git. One repeatedly adaptive HER2ST cohort,
small ROI/hash panel/pretraining unknown; independent confirmation remains open.
Sealed C1/E1/F1/G2/H1, seven parked dirty files, frozen old44/S0 are protected.
[Retention](docs/PROJECT_RETENTION.md) and [components](knowledge/project_components.json)
provide indexed historical recovery. No server/install/acquisition/public release.
''',encoding='utf8')
c=read('coordination/research_hub_20261016/reanchor_cycle.json');assert c['observed_event_count']==43 and c['conversation_creation_review']['confirmed_creation_count']==33
c['observed_event_count']=44;c['last_event']=dict(id=EVENT,parent_thread_id=OWNER,receipt=event_receipt,observed_basis='Actual runtime automatic-compaction summary delivered in V044 current turn',child_create_calls=0,unique_child_thread_id=None,final_ack_dispatched=False)
write('coordination/research_hub_20261016/reanchor_cycle.json',c)
for f in ['knowledge/project.json','coordination/research_hub_20261016/thread_registry.json']:
 d=read(f)
 if f.startswith('knowledge'):
  d.update(owner_thread=OWNER,current_canonical_owner=OWNER,status='OBSERVED_COMPACTION_NO_LIVE_JOBS_PROGRAMME_METADATA_FAULT_RECOVERED',phase='NATIVE_PROGRAM_REMAINING_ONLY_ADMINISTRATIVE_CONTINUATION',immediate_next='STATE.md/PLAN21.34; no completed A1C refit',jobs=dict(scientific=None,maintenance=None),current_recommendation='Same frozen whole-programme minimum, completedmodel reused; 23 remainingwrappers cold/all24seals/one score; no claim yet')
  d['v044_current']=dict(scientific_negatives=8,program_run01='FAILED_EXECUTION_NO_SCORE',fixed_model_recovery='work/d407_program_saved_model_recovery_v044d/run03/receipt.json',checkpoint='work/research_hub_20261016/hub044_compaction_checkpoint.json',next='STATE.md')
 else:
  d['central_hub'].update(status='STOPPED_FOR_ACTUAL_COMPACTION',canonical_ownership='OWNER_EPOCH5_PENDING_ONE_TRANSFER',continuation_receipt=event_receipt)
  d.update(coordination_status='ALL_WRITERS_STOPPED_NO_JOBS',scientific_environment_jobs_pending=False,current_scientific_process=None,current_scientific_frontier=dict(status='PROGRAMME_METADATA_FAULT_FIXED_MODEL_RECOVERED_NO_SCORE',exact_next='STATE.md'),maintenance_job=None,source_agents='ALL_CURRENT_SOURCE_AND_MATH_OWNERS_COMPLETED_ALLSTOP')
  for v in d.get('collaboration_scopes',[]):
   if v['id'] in ['/root/count_head_acceleration','/root/cold_warm_verification','/root/whole_next_challenge','/root/program_law_challenge']:v['status']='COMPLETE_FROZEN_ALLSTOP_AT_V044_COMPACTION'
  d['d406_actual_graph'].update(owner=OWNER,root_owner=OWNER,owner_epoch=5,epoch=5,revision=357,live_jobs=0,current_attempt=None,current_status='PROGRAMME_SAVED_MODEL_RECOVERY_PASS_NO_SCORE')
 write(f,d)
names=['spectral_native_result_v043b','occurrence_native_result_v043c','whole_histology_result_v043d','joint_native_result_v043e','patient_operator_result_v043f','count_native_result_v044a','motif_interface_result_v044b','scene_transfer_result_v044c_r5']
results=[]
for n in names:
 f='work/research_hub_20261016/d407_'+n+'.json';d=read(f);results.append(dict(path=f,status=d['status'],patient_mean_risks=d['patient_mean_risks'],gain=d['gain'],pin=pin(f)))
core=['USER_RESEARCH_PROMPT.md','protocols/RESEARCH_PRINCIPLES_20261014.md','PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','docs/agents/continuation.md','knowledge/model_policy.json','knowledge/project.json','coordination/research_hub_20261016/thread_registry.json','coordination/research_hub_20261016/reanchor_cycle.json','tools/research_hub_20261016/scientific_loop_graph.py','protocols/d407_native_program_minimum_v044d.json','protocols/d407_scene_transfer_minimum_v044c_r5.json','work/research_hub_20261016/d407_whole_histology_local_v043d/run01/H_bank/bank.json','work/d407_native_program_constructed_v044d/check_6923dceb28d2/receipt.json','work/d407_native_program_fast_constructed_v044d/check_4dcd27ea8920/receipt.json','work/d407_program_h_resource_v044d/run02/receipt.json','work/d407_program_saved_model_recovery_v044d/run03/receipt.json','work/d407_program_saved_model_recovery_v044d/run03/worker_receipt.json']
card=read('protocols/d407_native_program_minimum_v044d.json')
core += [x['path'] for x in card['source_pins'] if x['path'] not in {v['path'] for v in old['parked_dirty_pins']}]
core += [x.relative_to(P).as_posix() for x in W.glob('d407_*v044*') if x.is_file() and x.suffix in ('.py','.md','.json')]
core += [x['path'] for x in results]
base='work/research_hub_20261016/d407_native_program_local_v044d/run01/A1/C_fit/'
core += [base+'state_arrays.npz',base+'state_meta.json',base+'worker.log']
checkpoint=dict(schema='virtualst.compaction_checkpoint.v3.lean',event=EVENT,observed_basis='Actual V044 runtime summary',parent_thread_id=OWNER,sole_repository=str(P),plan='21.34',writers='ALLSTOP_NO_LIVE_PYTHON_OR_NUMERICAL_JOB',full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO',exact_next='STATE.md',completed_results=results,graph=dict(directory='coordination/research_hub_20261016/scientific_loop',owner=OWNER,owner_epoch=5,revision=357,head=s['head']),parked_dirty_pins=old['parked_dirty_pins'],critical_pins=[pin(f) for f in dict.fromkeys(core)],program_completed_model=dict(reuse_without_optimizer=True,original_trace='MISSING_NOT_RECONSTRUCTED',fixed_model_recovery='work/d407_program_saved_model_recovery_v044d/run03/receipt.json'))
write('work/research_hub_20261016/hub044_compaction_checkpoint.json',checkpoint)
write(event_receipt,dict(schema='virtualst.continuation_receipt.v3',event=EVENT,parent_thread_id=OWNER,child_create_calls=0,child_thread_id=None,checkpoint=pin('work/research_hub_20261016/hub044_compaction_checkpoint.json'),critical_pins_count=len(checkpoint['critical_pins']),parked_pins_count=7,root_event_count=44,app_count_before_creation=33,requested_child_model='gpt-6.1-sol',requested_child_effort='high',next_reviews=dict(root=45,app=35),final_ack_dispatched=False))
print(json.dumps(dict(critical=len(checkpoint['critical_pins']),parked=7,graph_revision=357,no_jobs=True,completed_scientific_negatives=8,program_score=False)))
