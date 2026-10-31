"""Metadata-only checkpoint for the actual observed V043 compaction."""
import hashlib,json,pathlib,subprocess
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph
P=pathlib.Path(__file__).resolve().parents[2]
W=P/'work/research_hub_20261016'
OWNER='01a192cf-2fe8-7b32-b0df-0bfe778c0c84'
EVENT='HUB_V043_20261101_OBSERVED_AUTOMATIC_COMPACTION'
def read(f):return json.loads((P/f).read_text(encoding='utf-8'))
def write(f,d):(P/f).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pin(f):
 b=(P/f).read_bytes();return dict(path=f,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
s=ScientificGraph(P/'coordination/research_hub_20261016/scientific_loop').read()
assert s['owner']==OWNER and s['owner_epoch']==4
assert not [a for a in s['attempts'].values() if a['status']=='RESERVED']
old=read('work/research_hub_20261016/hub042_compaction_checkpoint.json')
for v in old['parked_dirty_pins']:assert pin(v['path'])==v
names=['spectral_native_result_v043b','occurrence_native_result_v043c','whole_histology_result_v043d','joint_native_result_v043e','patient_operator_result_v043f']
results=[]
for n in names:
 f='work/research_hub_20261016/d407_'+n+'.json';d=read(f)
 results.append(dict(path=f,status=d['status'],patient_mean_risks=d['patient_mean_risks'],gain=d['gain'],source_pin=pin(f)))
current='''# V043 actual compaction checkpoint / PLAN21.28 / epoch4

Latest user: continue sustained construction until a method passes minimum REAL
increment. No method has yet passed. Both original goals ACTIVE_UNPROVEN: useful
substantial H/tissue/molecular/native H-only method AND real patient-grouped raw
count MSE >=20% against strongest distinct matched-information reference and fair
generic/removal. Independent confirmation, manuscript and reproducibility remain.

Five completed adaptive all3 (A1/B1/D1), ROI36/hash256/seed405 comparisons:
B scale-specific sharing C2.634189910225365 vs K2.503712778349969, gain -5.21135%.
C occurrence-native C2.50378608308638 vs H2.4443517254017215, gain -2.43150%.
D spatial graph scattering C2.600174564062843 vs F2.3906404910734813, -8.76477%.
E implicit native-ridge token adaptation C2.780051954898307 vs F2.3906404910734813,
-16.28900%; frozen C0=2.3586351916549164 is also better.
F patient-specific operator bank C2.3188980130343313 vs same-bank generic
G2.2990074956873094, -0.86518%; exact constant M2.3105075828556743 also better.
All completed their declared finite fitting procedure, all arms/all3 globally
sealed before score, separate saved-only NumPy/math.fsum PASS. E/F qualification
is a finite 12-step projected-descent probe, NOT nonconvex stationarity/global
optimality. Preserve all negatives; never tune/retry the frozen scored versions.
Canonical results: work/research_hub_20261016/d407_*_result_v043[b-f].json.

Current G relative-baseline count head is scientifically different, selected
BEFORE its first fit: mu=max(source_train_mean,1e-5)/log(2)*softplus(D beta).
Strict convex penalized working Poisson head, observed Hessian and implicit VJP;
native raw-MSE outer patient-transfer learning versus same architecture generic.
All observed zeros retained; no target RNA or capture/cell-identification claim.
Same frozen token H subset, all3/ROI36/panel256/seed405. Five arms C/G/C0/R/M;
R is exact registered F generic per-fold terminal state, M exact constant mean.
Full operation/challenge: d407_count_native_operation_v043g.md/json and
d407_count_native_challenge_v043g.md/json under work/research_hub_20261016.

G FIRST actual run01 TERMINAL_NO_SCORE. A1 C qualified93 accepted, but G83
accepted stopped TIME_BUDGET_RESERVED_FOR_PROBE; all12 probe decrease
0.00016614332439608356 > 1e-4. Head residual9.36e-11 qualified; generic222.14s.
No global prediction seal, no query numerical targets/score read; no scientific
negative or positive inferred. Actual exec55347 closed, all three subprocesses
terminal/gone. Source/card/output immutable. Terminal record:
work/research_hub_20261016/d407_count_native_terminal_v043g.json.
Graph attempt8d8ed442b85a604403722d122fcfacf923cb05b155a06e588435175b29f43e0a
reconciled OPTIMIZATION_INCOMPLETE at revision305, no RESERVED attempts/jobs.

EXACT NEXT: inspect measured count-head cost. Prefer source-equivalent warm
initialization of the STRICTLY CONVEX beta solve within each worker/source branch
over its repeated nearby theta evaluations, retaining SAME objective, score<=1e-10,
native prediction error<=1e-5, adjoint<=1e-10. No such repair is implemented yet.
Preserve exact G_run01 snapshot before edits. Independent cold/warm unique-head,
prediction AND full implicit-gradient agreement (also tighter tolerance), cache
isolation/transactions and saved-only query checks must precede explicit newrun02.
Cold theta seed405 C/G remains; no warm failed terminal theta. Keep100accepted,
240total incl30probe/300worker/all12 finiteprobe1e-4; do not loosen thresholds or
drop generic. Potential zero-accepted qualification guard should be checked:
only accept zero steps with actual constrained stationarity; current C93/G83
do not exercise this issue. A numerical repair is not new method benefit.
If complete count G loses, return to substantive whole-method reconstruction
from original Methods and independent challenge, not endless solver maintenance.

Scientific corrections now controlling:
- Old A1 C1.489735617 is 21.077% better ONLY than its old GU/G0/R pool. Exact
  constant M1.391210903 is stronger: C is 7.08194% worse. Original frozen result
  retained, interpretation superseded. d407_A1_strong_reference_correction_v043g.json.
- Frozen F six-field coordinatewise convex-hull oracle risk1.93998455 permits
  at most16.0364% vsM EVEN WITH TARGET VISIBLE. Posthoc algebraic diagnostic
  only, not lawful prediction/validation/H-information bound. New learners outside
  these fixed fields are not bounded. d407_frozen_prediction_family_bound_v043g.json.
- Actual H bank uses frozen ORIGINAL14 late local/context197x768 tokens,
  normalized weights+XY, NOT complete all5-role H. Image geometry first column
  ~0 and second1; no observed varying exposure lost by renormalization. RGB6 vary
  and are omitted, not proved useful. d407_H_information_audit_v043g.json.
- One repeatedly adaptive HER2ST cohort/conditional exported-QC panel/small ROI;
  no independent confirmation/population/SOTA claim. Training-zero genes explain
  only .003594 mean risk here; no outcome-dependent gene filtering.

Active inputs: H-only bank work/research_hub_20261016/
d407_whole_histology_local_v043d/run01/H_bank/bank.json (108 spots); immutable
G protocol protocols/d407_count_native_minimum_v043g.json and source pins.
G model SHA4fb20e48476b2634db3c51eeddb75610187498bcf580be025350682aaaaa9685,
runner ec6b15c044d667eae1d33ce85777484ff8eb766c29603a4a17b4e0681c160322,
card b10df7975981653d00a0566016c8e86bc669f907a6e61f27e26032ffb574b4e8.
Constructed check work/d407_count_native_constructed_v043g/check_8e7f5dfc875c/
receipt.json PASS is mathematics/behavior only. Inverse-offset precursor preserved
as *_inverse_offset_constructed.py, never fit; no after-outcome link switching.

Sole repo C:/Users/fsy/Desktop/VirtualST_Methods main; no worktree/copy.
V043 01a192cf-2fe8-7b32-b0df-0bfe778c0c84 remains owner4 until actual-ID
FINAL_ACK plus ONE graph-only transfer to successor5. Then permanent ALLSTOP.
All3 scoped scientific agents completed/stopped, no source writers. All earlier
app chats permanently ALLSTOP. New child READONLY until ACK/pins/journal verified.
Actual V043 automatic-compaction summary observed now: root43/app32 BEFORE
exactly one successor33; next integrated reviews45/35, previous40/30 complete.
Follow docs/agents/continuation.md; reading historic flags creates no event.

Boundaries: LOCAL only, OSavailable>=2GiB/private<=3GiB. User cannot close apps;
do not ask again or close them. No server/install/acquisition/data expansion.
C1/E1/F1/G2/H1 numeric SEALED; old44/S0 never restart. Seven parked source/test
files unchanged and unstaged, pins hub042_compaction_checkpoint.json. Preserve
raw counts/masks/truezeros/patient structure; no panel/seed/threshold swapping.
Research files English, conversation Chinese. Current requested model policy:
Sol/high root/implementation/verification, Astra/low deep innovation, forknone;
no fallback or claim of hidden runtime identity.

Git before checkpoint: local2639d6599d3a749dd179ed928f1e809b2d38f398,
last actual private remote327985390dd502dcc7c5a159e293847fb465b2c2. Push/lsremote
failed network reset; never claim newer remote verified. D/E/F/G code/metadata
are now being reviewed for local commit. Raw arrays/data/weights never staged.
Exact final commit/private sync in continuation_20261101_hub_v043.json.
'''
(P/'STATE.md').write_text(current,encoding='utf-8');(P/'HANDOFF_N3.md').write_text(current,encoding='utf-8')
plan=(P/'PLAN.md').read_text(encoding='utf-8');cut=plan.index('### Historical scientific/construction checkpoint')
(P/'PLAN.md').write_text('# VirtualST research plan\n\n'+current.split('Current G relative-baseline')[0]+'\nCurrent G run01 is OPTIMIZATION_INCOMPLETE_NO_SCORE. Exact operation, numerical\nrepair before any explicit new opportunity, all corrections/limits and transfer\ncontract are in STATE.md/HANDOFF_N3.md. Both full goals unchanged.\n\n'+plan[cut:],encoding='utf-8')
for f in ['AGENTS.md','docs/agents/continuation.md']:
 t=(P/f).read_text(encoding='utf-8'); marker='# VirtualST operating rules' if f=='AGENTS.md' else '# Continue after an observed actual compaction'
 t=t[t.index(marker):]
 top='''# Current observed V043 compaction / 2026-11-01

V043 01a192cf-2fe8-7b32-b0df-0bfe778c0c84 sole owner epoch4 pending actual-ID
FINAL_ACK and one same-journal transfer to one actual successor epoch5; then V043
permanent ALLSTOP. Prior owners stay ALLSTOP. Root43/app32 before ONE successor33,
next reviews45/35. All writers/jobs stopped, graphrev305 no RESERVED attempts.
Five complete minimum comparisons failed20%; G run01 optimization incomplete,
NO score. Both full goals/confirmation/manuscript/repro ACTIVE_UNPROVEN.
Read current PLAN21.28/STATE/HANDOFF, which supersede old A1 weak-pool claims.
Receipt manifests/continuation_20261101_hub_v043.json. Historical flags do not
create another event. Same sole repo/local limits, parked7 and sealed cases persist.

'''
 (P/f).write_text(top+t,encoding='utf-8')
c=read('coordination/research_hub_20261016/reanchor_cycle.json');c['observed_event_count']=43
c['last_event']=dict(id=EVENT,parent_thread_id=OWNER,receipt='manifests/continuation_20261101_hub_v043.json',observed_basis='Actual runtime automatic-compaction summary delivered in V043 current turn',child_create_calls=0,unique_child_thread_id=None,final_ack_dispatched=False)
write('coordination/research_hub_20261016/reanchor_cycle.json',c)
for f in ['knowledge/project.json','coordination/research_hub_20261016/thread_registry.json']:
 d=read(f)
 if f.startswith('knowledge'):
  d.update(owner_thread=OWNER,current_canonical_owner=OWNER,status='OBSERVED_COMPACTION_HANDOFF_NO_LIVE_JOB',phase='COUNT_NATIVE_NUMERICAL_REPAIR_THEN_COMPLETE_FAIR_MINIMUM',immediate_next='STATE.md exact next; no score from G incomplete run01',jobs=dict(scientific=None,maintenance=None),current_priority='Sustained substantive useful construction; both full goals ACTIVE_UNPROVEN',current_recommendation='Preserve all five negatives; repair same count-head numerical cost before explicit new opportunity, no threshold weakening')
  d['v043_current']=dict(results=results,count_run01='OPTIMIZATION_INCOMPLETE_NO_SCORE',checkpoint='work/research_hub_20261016/hub043_compaction_checkpoint.json')
 else:
  d['central_hub'].update(thread_id=OWNER,status='STOPPED_FOR_ACTUAL_COMPACTION',canonical_ownership='OWNER_EPOCH4_PENDING_ATOMIC_TRANSFER',continuation_receipt='manifests/continuation_20261101_hub_v043.json')
  d.update(coordination_status='ALL_WRITERS_STOPPED_NO_JOBS',scientific_environment_jobs_pending=False,current_scientific_process=None,current_scientific_frontier=dict(status='COUNT_G_OPTIMIZATION_INCOMPLETE_NO_SCORE',exact_next='STATE.md'),maintenance_job=None)
  d['d406_actual_graph'].update(owner=OWNER,root_owner=OWNER,owner_epoch=4,epoch=4,revision=305,live_jobs=0,current_attempt=None,current_status='COUNT_G_RUN01_OPTIMIZATION_INCOMPLETE_NO_SCORE')
 write(f,d)
checkpoint=dict(schema='virtualst.compaction_checkpoint.v3.lean',event=EVENT,observed_basis='Actual automatic-compaction summary delivered in current V043 turn',parent_thread_id=OWNER,sole_repository=str(P),plan='21.28',scientific_writers='ALL_COMPLETED_STOPPED_NO_LIVE_NUMERIC_JOB_NO_RESERVED_ATTEMPT',completed_results=results,count_terminal=pin('work/research_hub_20261016/d407_count_native_terminal_v043g.json'),full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO',latest_user='Continue sustained work until method passes minimum real increment',exact_next='STATE.md',parked_dirty_pins=old['parked_dirty_pins'],graph=dict(directory='coordination/research_hub_20261016/scientific_loop',owner=OWNER,owner_epoch=4,revision=305,head=s['head']),critical_pins=[])
files=['USER_RESEARCH_PROMPT.md','PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','docs/agents/continuation.md','knowledge/model_policy.json','knowledge/project.json','coordination/research_hub_20261016/thread_registry.json','coordination/research_hub_20261016/reanchor_cycle.json','tools/research_hub_20261016/scientific_loop_graph.py','protocols/d407_count_native_minimum_v043g.json','protocols/d407_patient_operator_minimum_v043f.json','protocols/d407_joint_native_minimum_v043e_run03.json','work/research_hub_20261016/d407_count_native_local_v043g/run01/supervisor_terminal.json','work/research_hub_20261016/d407_whole_histology_local_v043d/run01/H_bank/bank.json','work/d407_count_native_constructed_v043g/check_8e7f5dfc875c/receipt.json']
card=read('protocols/d407_count_native_minimum_v043g.json')
files += [x['path'] for x in card['source_pins']]+[x['path'] for x in results]
files += ['work/research_hub_20261016/d407_'+n+'_v043g.json' for n in ['A1_strong_reference_correction','frozen_prediction_family_bound','H_information_audit','training_gene_support_audit']]
checkpoint['critical_pins']=[pin(f) for f in dict.fromkeys(files)]
write('work/research_hub_20261016/hub043_compaction_checkpoint.json',checkpoint)
write('work/research_hub_20261016/hub043_sustained_checkpoint.json',dict(owner=OWNER,epoch=4,plan='21.28',numeric_fit_live=False,completed_real_results=results,current_count_terminal=checkpoint['count_terminal'],event=EVENT,exact_next='STATE.md',full_goals='BOTH_ACTIVE_UNPROVEN',checkpoint='work/research_hub_20261016/hub043_compaction_checkpoint.json'))
write('manifests/continuation_20261101_hub_v043.json',dict(schema='virtualst.continuation_receipt.v3',event=EVENT,parent_thread_id=OWNER,child_create_calls=0,child_thread_id=None,checkpoint=pin('work/research_hub_20261016/hub043_compaction_checkpoint.json'),critical_pins_count=len(checkpoint['critical_pins']),parked_pins_count=7,root_event_count=43,app_count_before_creation=32,requested_child_model='gpt-6.1-sol',requested_child_effort='high',next_reviews=dict(root=45,app=35),final_ack_dispatched=False))
print(json.dumps(dict(critical=len(checkpoint['critical_pins']),parked=7,graph_revision=305,no_jobs=True)))
