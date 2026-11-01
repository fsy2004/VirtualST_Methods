"""Metadata-only recovery of the actually observed V045 automatic compaction."""
import hashlib,json,pathlib,subprocess
from tools.research_hub_20261016.scientific_loop_graph import ScientificGraph
P=pathlib.Path(__file__).resolve().parents[2]
W=P/'work/research_hub_20261016'
OWNER='01a19538-993b-7fd1-9b08-16114103927c'
EVENT='HUB_V045_20261101_OBSERVED_AUTOMATIC_COMPACTION'
def read(n):return json.loads((P/n).read_text(encoding='utf-8-sig'))
def write(n,d):(P/n).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def pin(n):
 b=(P/n).read_bytes();return dict(path=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
s=ScientificGraph(P/'coordination/research_hub_20261016/scientific_loop').read()
assert (s['owner'],s['owner_epoch'],s['revision'])==(OWNER,6,389)
assert not [a for a in s['attempts'].values() if a['status']=='RESERVED']
receipt='manifests/continuation_20261101_hub_v045.json'
assert not (P/receipt).exists(),'one child per observed event'
old=read('work/research_hub_20261016/hub044_compaction_checkpoint.json')
for x in old['parked_dirty_pins']:assert pin(x['path'])==x,x['path']
backup=W/'hub045_pre_checkpoint';backup.mkdir(exist_ok=True)
for n in ['PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','README.md','docs/agents/continuation.md']:
 target=backup/n.replace('/','__')
 if not target.exists():target.write_bytes((P/n).read_bytes())
front='''# V045 observed compaction / PLAN21.42 / epoch6

Both full scientific goals remain ACTIVE_UNPROVEN: a useful substantial H/tissue/
molecular H-only method AND patient-grouped native-count MSE >=20% versus the
strongest distinct matched-information reference, with fair generic/removal.
Confirmation, manuscript and reproducibility remain open. Continue construction
until a useful minimal real increment; no new phase-approval loop.

TEN complete adaptive real negatives, all frozen. First8 indexed hub044 checkpoint;
ninth d407_program_remaining_result_v045.json: C5.959147595361158 versus
S2.1421836851276583. Tenth d407_distribution_result_v045.json: C2.596214142460294,
S2.1421836851276583, gain -21.1947491004%; C02.5346980421379786 also better.
All3/all8 qualified, all24 sealed before score, independent saved fsum PASS.
No RFF mode/width/parameter/seed rescue. Original programme publication failure
and MISSING_NOT_RECONSTRUCTED old A1/C trace remain separate; model reused once.
Strong exact reference remains R5LOCALG (d407_scene_transfer_v044c_r5.py).

Current COMPLETE method successor: mask-pattern-group closed reduced-rank native
response with fold-local exact full768 local-patch distribution x context kernel,
source2LODO rank selection. Contract d407_kernel_sharing_calibration_v045.md
bd943b4673f88e93ce0e6d3b610e580d2f10a4c8b540381c0bd4fd14d5fee700.
Frozen model d407_rank_response_v045.py 4898cddc5e9bcdafc8f3370f25f042dabca536fc2d6a14d7e1f7ceff677baa63;
kernel d407_rank_kernel_v045.py 8a9d5271851339b2073b52abf75b2f1936c09e1da8df4a69fa621e81f531a028.
M=L^-1 Xc'DYc, B=L^-T M_r, ALL-observed-entry patient weights; lambda/256.
Nine rank labels0,1,2,4,8,12,16,24,FULL with lambda.01; nine full-ridge labels
.0001,.0003,.001,.003,.01,.03,.1,.3,1. No held-target tuning. Missing innergene
support invalidates whole panel. Joint all-group balanced-factor gradients/probes
and exact global decomposition certificate; fullB/G0 normal residual<=1e-10.
Source1 FE==pooled exact audit; rank selection does not identify donor FE benefit.
G0 fixedlambda.01 FULL is own-qualified mandatory strongest rank-removal reference.
C/G0 one archive, one decode/cross kernel, two predictions/hash/seals in ONE30s.
Ninearms C/G/P/C0/G0/S/R/F/M; all8 references in aggregate primary minimum; removal
G/P/G0 separately.27 outputs globally seal before once-only score/independentfsum.

Actual independent invented check PASS28.703s/private1126793216B at
work/d407_rank_response_constructed_v045/check_43f733351052/receipt.json.
Checker f04ef36ab7b9f4b8970b1115a6c20fc9d41ff3d57ec258df8fea70f664d8632d.
It uses disclosed mock geometry for complete nested fourmode fits; tiny exact
Gaussian independently checked. NOT actual-H runtime or scientific benefit.
Graph attempt8f042b10ad75f5e12ab3b9264be8688a5bd1478bf5ea790105a18ce390abe852 finished.
Preserve earlier unexecuted nuclear prototype e61eb576/250e68e (Git5245801);
root analytic weakfixedtau issue motivated this complete estimator replacement.

EXACT NEXT after atomic transfer/fresh epoch7 identity and due45/35 integrated review:
1. Finish ONLY new runner d407_rank_minimum_runner_v045.py (current26c6cc56ed812d53953e9cdc7754e2afa500ef1c77dc724260583bddb2078cfc), manifest same stem.
   Current source AST-only, UNEXECUTED, not in Git. Agent inventory now rootonly;
   earlier runner author/reviewer no longer live. Static review found blocker:
   final worker deadline check OUTSIDE query rollback; hardkill needs parent-owned
   rollback. Approved exact wrapper repair: bind only M.Budget to local subclass
   clamping deadline=min(public30,spec absolutedeadline), including reload+output;
   preserve frozen M source/TK/K geometry and all budgets/math. Move ALL query
   terminal checks inside rollback; parent execute after supervise, on badstatus
   or lateness, revoke only owned C/G0 builtin receipts/controller seals matched
   cardSHA/jointworker/transaction/path. Preserve all prediction bytes and unknown
   markers. Change small_json pregate8MiB to original2MiB (Q already2MiB).
   Independent Sol/high static review final source before resource admission.
2. New bounded SOURCE-ONLY resource driver, using this exact public runner.worker:
   existing sealed Hbank work/research_hub_20261016/d407_whole_histology_local_v043d/
   run01/H_bank/bank.json (243f3a73822a1844493324069d7bcfde213f14d59d40ab8453ec995626628a22)
   plus independently invented counts, no actualRNA/audit/score. A1 heldH; B1/D1
   source. Example count (row*(gene%3+1)+gene+sourceindex*3)%13; allmasktrue except
   gene0 rows::7 false. C/G/P/C0 fullfit-save-query plus derivedG0 fit/query,10phases.
   C query writes C/G0 in same30s. Include all3 fold/final kernels,2innercross,
   18 validations and finalpublication. Cmax20 others19 within100; unchanged
   internal240TOTAL incl30reserve/outer300/query30/private3GiB/OS2GiB.
   Fresh graph/card/admission each operation, no oldcard replay. FullactualH
   runtime UNKNOWN. Resource failure is computational incomplete, never negative.
3. Only if complete resourcequalified, freeze NEW prospective actual9arm27output
   card with existing A1/B1/D1 ROI36/hash256/seed405, strict original S/R/F ancestry,
   exact current worker/epoch7 identity. All27 seal before once-only native risk.
   >=20% against minimum aggregate ALL8 controls plus C<G/P/G0. Never tune failures.

No live scientific process/RESERVED attempt. All source writers absent/stopped.
Sole repo C:/Users/fsy/Desktop/VirtualST_Methods/main; no worktree/clone/copy.
LOCAL/serverOFFLINE; no installs/download/newimages/encoder/extraction/patient/
panel/seed expansion. User cannot close apps; do not ask or close any. Native
observed zeros/masks; allpreprocess foldonly; same original14 local/context197x768,
196patch measures/weights/XY. RGB unused; no guessed crossscale registration.
100MAX accepted TOTAL;12 NEWTRIALS PER COMMIT, not total evalcap; all12 original
panel-scaled unnormalizedJ probes<=1e-4, never adopt probes. C1/E1/F1/G2/H1 SEALED;
old44/S0 NEVER_RESTART; parked7 exact unchanged/unstaged.

One repeatedly adaptive HER2ST cohort, smallROI/QCpanel, pretrainingunknown.256genes
are not256donors. Old A1 21.077% usedweakpool; exactM beatsit. Targetvisible oracle
is no lawfulH predictor/noisebound. No scientificsuccess/confirmation claim.
Requested routing live knowledge/model_policy.json: Sol/high routine/implementation/
verification; Astra/low deepinnovation; forknone/no fallback/runtimeattestation.
Research English/conversation Chinese. Internal coordination/privateGit sync authorized.

Current localHEAD2749ffa61a450e992bd7afe139545353c205b5f7 includes frozen rankmethod,
math/checker/scopedPASS; remote last actuallyverified ad1823e29dfce57eaca2b4b270878fa5ea2201fe.
Later push failed connection; do not claim sync. RawH/arrays/weights/fullarchives
privateignored. Preserve seven parkedfiles. Actual V045 compaction requires exactly
one V046; current owner epoch6 until actual READY/FINAL_ACK/unique samejournal epoch7
transfer. Parent then permanentALLSTOP. Root45/app35 reviews become due; prior40/30.
'''
for n in ['STATE.md','HANDOFF_N3.md']:(P/n).write_text(front,encoding='utf8')
plan=(P/'PLAN.md').read_text(encoding='utf8');plan=plan.replace('21.41','21.42')
plan += '\n## Current executed prerequisite and next task (21.42 precedence)\nIndependent closedRRR check PASS28.703s with disclosed mockgeometry; no actualH or scientific gain. Frozen model4898/kernel8a9/checkerf04. Newrunner26c6cc is AST-only and BLOCKED on query absolute-clock/parent-owned rollback plus2MiB pregate repair. STATE/HANDOFF give exact authorized repair and source-only fullH resourceprofile before any realcard. ActualV045 compaction: oneV046 transfer; due integrated45/35 review before new scientific release. Preserve TEN negatives/unexecuted nuclearprototype/parked7.\n'
(P/'PLAN.md').write_text(plan,encoding='utf8')
ag=(P/'AGENTS.md').read_text(encoding='utf8');ag=ag[ag.index('# VirtualST operating rules'):]
(P/'AGENTS.md').write_text('# Active ownership and scientific frontier\n\nV045 '+OWNER+' owns SAME scientific_loop epoch6 pending one V046 transfer.\nPLAN21.42/STATE/HANDOFF current: TEN frozen scientific negatives; closedRRR4898\nindependent invented check PASS (mockgeometry nestedfits), actualH runtime unknown.\nRunner26c6cc AST-only blocked on absoluteclock/ownedrollback/2MiB patch.\nNo source/numerical work before atomic continuation; due integrated45/35 review.\nAll fullgoals ACTIVE_UNPROVEN; predecessor permanentALLSTOP after transfer.\n\n'+ag,encoding='utf8')
c=(P/'docs/agents/continuation.md').read_text(encoding='utf8');c=c[c.index('# Continue after an observed actual compaction'):]
(P/'docs/agents/continuation.md').write_text('# Current continuation\n\nV045 actual observed compaction; checkpoint hub045_compaction_checkpoint.json.\nOne V046 only, readonly READY then actualFINAL_ACK and samejournal epoch6->7.\nCurrent PLAN21.42/STATE/HANDOFF govern. TEN scientific negatives, rankmethod scoped\ninvented PASS, runner deadline/rollback repair pending; no live jobs or reservedrun.\nDue integrated45/35 after atomictransfer, before new scientific release.\n\n'+c,encoding='utf8')
names=['USER_RESEARCH_PROMPT.md','PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','docs/agents/continuation.md','knowledge/model_policy.json','protocols/RESEARCH_PRINCIPLES_20261014.md','tools/research_hub_20261016/scientific_loop_graph.py','manifests/d406_graph_owner_transfer_v044_v045.json','manifests/d407_worker_execution_identity_v045.json','protocols/d407_distribution_minimum_v045.json','work/d407_rank_response_constructed_v045/check_43f733351052/receipt.json']
for stem in ['d407_rank_response_v045.py','d407_rank_kernel_v045.py','d407_rank_response_check_v045.py','d407_rank_response_check_v045.json','d407_rank_response_implementation_v045.json','d407_rank_minimum_runner_v045.py','d407_rank_minimum_runner_implementation_v045.json','d407_kernel_sharing_calibration_v045.md','d407_kernel_sharing_calibration_v045.json','d407_kernel_response_v045.py','d407_kernel_response_check_v045.py','d407_encoded_Hfield_v045.py','d407_execution_identity_v045.py','d407_admit_rank_response_check_v045.py','d407_distribution_result_v045.json','d407_program_remaining_result_v045.json']:
 names.append('work/research_hub_20261016/'+stem)
cp=dict(schema='virtualst.active_checkpoint.v4',event=EVENT,observed_basis='Actual runtime automatic-compaction summary delivered in V045 current turn',parent_thread_id=OWNER,sole_repository=str(P),plan='21.42',writers='ROOT_ONLY_NO_LIVE_AGENTS_OR_SCIENTIFIC_PROCESS',full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO_OPEN',graph={k:s[k] for k in ['owner','owner_epoch','revision','head']},critical_pins=[pin(n) for n in names],parked_dirty_pins=old['parked_dirty_pins'],previous_eight_negative_index='work/research_hub_20261016/hub044_compaction_checkpoint.json',next='Due45/35 integrated review then runner absolute-clock/rollback repair and fullH+inventedcounts resource only',local_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),remote_last_actually_verified='ad1823e29dfce57eaca2b4b270878fa5ea2201fe')
write('work/research_hub_20261016/hub045_compaction_checkpoint.json',cp)
write(receipt,dict(schema='virtualst.continuation_receipt.v3',event=EVENT,parent_thread_id=OWNER,child_create_calls=0,child_thread_id=None,checkpoint=pin('work/research_hub_20261016/hub045_compaction_checkpoint.json'),critical_pins_count=len(cp['critical_pins']),parked_pins_count=7,root_event_count=45,app_count_before_creation=34,requested_child_model='gpt-6.1-sol',requested_child_effort='high',creation_status='VERIFIED_CHECKPOINT_BEFORE_ONE_CREATE_CALL',review_due='45/35_AFTER_ATOMIC_TRANSFER_BEFORE_SCIENTIFIC_RELEASE'))
cycle=read('coordination/research_hub_20261016/reanchor_cycle.json');cycle['observed_event_count']=45;cycle['last_event']=dict(id=EVENT,parent_thread_id=OWNER,receipt=receipt,observed_basis=cp['observed_basis'],child_create_calls=0,unique_child_thread_id=None);write('coordination/research_hub_20261016/reanchor_cycle.json',cycle)
for x in cp['critical_pins']+cp['parked_dirty_pins']:assert pin(x['path'])==x
print(json.dumps(dict(status='CHECKPOINT_VERIFIED',critical=len(cp['critical_pins']),parked=7,graph=cp['graph'])))
