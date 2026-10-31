"""Write the bounded result/frontier and observed-compaction checkpoint."""
import copy,hashlib,json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];H=Path(__file__).parent
sys.path.insert(0,str(R/'tools/research_hub_20261016'))
import scientific_loop_graph as E
OWNER='01a1917d-0459-71d1-9e6c-2128341ea36b'
EVENT='HUB_V042_20261101_OBSERVED_AUTOMATIC_COMPACTION'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pin(path):
 p=R/path;return dict(path=path,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def run():
 result=read(H/'d407_local_consistency_result_v042.json');assert result['three_patient_primary'] is None
 g=E.ScientificGraph(R/'coordination/research_hub_20261016/scientific_loop');s=g.read()
 assert s['owner']==OWNER and s['owner_epoch']==3 and not any(a['status']=='RESERVED' for a in s['attempts'].values())
 n=copy.deepcopy(s['nodes'][s['current']['D407_NATIVE_PROFILE_LEARNING_RECONSTRUCTION']])
 for k in ('version','semantic_key','premise_key','opportunity_authorization'):n.pop(k,None)
 n.update(id='D407_POST_CONSISTENCY_SUBSTANTIVE_RECONSTRUCTION',action='WHOLE_RECONSTRUCTION',route='CONSTRUCTION',status='OPEN',required=True,
  unresolved_joint='D1 gain4.14percent and incomplete B1 show A1 signal is not stable20percent. Construct useful whole H/tissue/native learning plus finite learner, preserve both frozen folds; no outcome-driven retry or server expansion.',
  owner=dict(id=OWNER,role='scientific_thinking',model='gpt-6-astra',effort='low',write_scope=[str(H)]),budget=dict(seconds=3600,bytes=268435456,fit_calls=0),
  output_contract=dict(kind='DERIVATION',scope='COMPLETE_USEFUL_OPERATION_AND_FINITE_LEARNING_RECONSTRUCTION'),
  premise=dict(id='IncompleteFrozenB1AndSmallD1GainRequireNewAdaptiveVersion',version_sha=pin('work/research_hub_20261016/d407_local_consistency_result_v042.json')['sha256']),
  permitted_information=dict(numeric_cases=[],query_inputs=['H']),
  semantic=dict(estimand='native_raw_count_MSE',information=['H_ONLY_QUERY','EXISTING_FROZEN_OUTCOME_METADATA_ONLY'],learning_operation='PostConsistencyWholeFiniteLearningReconstruction',predictive_operation='UsefulWholeHistologyNativeMean',truth_conditions=['B1_technical_NA_retained','D1_small_gain_retained','no_server_expansion','new_adaptive_version_not_frozen_study_retry']),
  required_inputs=[],source_pins=[])
 for path in ['USER_RESEARCH_PROMPT.md','protocols/d407_local_increment_requirement_v042.json','protocols/d407_B1_D1_joint_freeze_v042.json','work/research_hub_20261016/d407_local_consistency_result_v042.json']:
  n['required_inputs'].append(dict(E.metadata_pin(R/path,scope='CONTROLLING_REQUIREMENT_OR_ACTUAL_FROZEN_RESULT'),artifact_id=Path(path).name))
 for p in read(R/'protocols/d407_D1_local_consistency_v042.json')['source_pins']:
  n['source_pins'].append(dict(E.metadata_pin(R/p['path'],scope='FROZEN_OLD_METHOD_COMPARISON_NO_EDIT_OR_RETRY'),artifact_id=Path(p['path']).name))
 with g.writer(OWNER,3):g.apply(dict(op='NODE',payload=dict(node=n)),event_id='D407.post_consistency.reconstruction_open',expected_revision=s['revision'])
 revision=g.read()['revision']
 plan=(R/'PLAN.md').read_text(encoding='utf-8');tail=plan[plan.index('## L0'):]
 top=f'''# VirtualST research plan

Version21.19 / D407 frozen local consistency INCOMPLETE, no stable20percent claim.
Both full scientific goals/independent confirmation/manuscript/repro ACTIVE_UNPROVEN.
Same scientific_loop epoch3/revision{revision}; V042 sole owner pending atomic transfer.

## Current L3 frontier

Both B1 thenD1 cards were jointly frozen before outcomes. Same method bytes,
seed405, H-selected ROI36, hash256 genes, pooled768+XY770D, raw counts/masks/zeros,
five arms and finite thresholds; fold-specific train2 H-only scalers and teachers.
No source or hyperparameter change after B1. All consumed cards terminal, no retry.

A1 risks C1.48973561745/C0 5.71839275432/GU3.20157980332/G0 1.88758120821/R9.76360585289.
D1 risks C4.32911424848/C0 4.46854101434/GU4.51586901137/G0 4.84353193437/R5.14982303287.
A1 gain21.077percent (bestG0); D1 gain4.136percent (bestGU), removal3.120percent.
B1 teacher CALL_BUDGET_EXHAUSTED499993/500000,125.344s, freshgap115.6995 and
emissionrelative.013047; OPTIMIZATION_INCOMPLETE, query/score never entered.
No scientific loss imputed. Complete3patient primary is UNAVAILABLE.
Two available-case descriptive meanC2.90942493297 vs aggregate bestG0 3.36555657129,
gain13.5529percent. This is not full3 primary; no stitched per-case winner/mean gain.
Saved-only fsum independent recomputation PASS; all frozen source/parked7 hashes match.

NEXT D407_POST_CONSISTENCY_SUBSTANTIVE_RECONSTRUCTION: return to substantive
whole H/tissue/molecular/native learning and finite algorithm construction,
with original Methods and independent constructive challenge. Preserve useful
operations and actual B1/D1 evidence, build a NEW adaptive development version.
Do not tune/retry the frozen folds, swap panel/seed/patient/threshold or fill B1
from training loss. No data/server expansion; server stays OFFLINE/unapproved.
Memory question answered 'temporarily inconvenient'; do not repeat or close apps.
OS2GiB reserve/private3GiB cap unchanged. C1/E1/F1/G2/H1 SEALED; old44/S0 never restart.

This is one historically adaptive cohort, small ROI/conditional panel, not full
input/complete-patient risk/independent confirmation/population inference/SOTA proof.
Both useful substantial method and real grouped>=20percent strongest distinct
matched-information goals remain open, with manuscript/repro and independent
confirmation. Source/graph/tests/resource success does not prove these outcomes.
Result: work/research_hub_20261016/d407_local_consistency_result_v042.json.

Actual V042 runtime automatic compaction observed. Root42/app31 before exactly
one successor32; prior review40/30 complete, next45/35 unchanged. All writers/jobs
stopped for verified handoff; V043 READONLY until actual-ID ACK plus same-journal
owner epoch4. Historical sections below retain full mandate and earlier work.

'''
 (R/'PLAN.md').write_text(top+tail,encoding='utf-8')
 state=f'''# VirtualST state / V042 D407 / PLAN21.19

Sole repository C:/Users/fsy/Desktop/VirtualST_Methods main. Owner {OWNER},
same scientific_loop epoch3/revision{revision}; predecessors permanently ALLSTOP.
No numeric job or RESERVED graph attempt; seven parked files unchanged/not staged.
Actual automatic compaction observed in V042: root42/app31 before one successor32,
review40/30 complete and next45/35. Requested live policy Sol/high and Astra/low;
no hidden runtime attestation. No worktree/repository copy or server authorization.

## Frozen local consistency: incomplete, stable20percent UNPROVEN

Joint freeze protocols/d407_B1_D1_joint_freeze_v042.json preceded both outcomes.
Fold cards d407_B1_local_consistency_v042.json and d407_D1_local_consistency_v042.json.
Generic executor d407_fold_consistency_v042.py verifies exact original cases,
raw H ROI identities, train2-only source-equal scaler and actual train2 RNA.
Query packet contains H only; original query numerical target access follows
all5 qualified H-only predictions sealed. Both folds retain A1 method bytes,
seed405, complete H-selected6x6 ROI36, hash256 conditional-export/QC panel,
pooledKaiko768+relativeXY770D, FP64/rawcount/mask/truezeros/thresholds/pool.
No model/source/hyperparameter change between frozen B1 andD1.

| Case | C | C0 | GU | G0 | R | Gain vs pool best |
|---|---:|---:|---:|---:|---:|---:|
| A1 |1.48973561745|5.71839275432|3.20157980332|1.88758120821|9.76360585289|21.077percent|
| B1 |NA|NA|NA|NA|NA|NA optimization incomplete|
| D1 |4.32911424848|4.46854101434|4.51586901137|4.84353193437|5.14982303287|4.136percent|

B1 actual exec71829 exit1, teacher CALL_BUDGET_EXHAUSTED,499993/500000calls,
125.344s, freshgap115.699475 and emissionrelative.013047. R returned; C/C0/GU/G0,
query/target/score not entered. Retain OPTIMIZATION_INCOMPLETE, never scientific
loss/zero benefit. Fixed technical stop respected. D1 actual exec38744 exit0,
all6 fitting stages and all5 H-only predictions qualified/sealed;8960obs/6251zeros.
A1 9216obs/7295zeros; prior A1 history remains in its original result and Git.

Full3patient primary UNAVAILABLE due B1. Two available-case DESCRIPTIVE means:
C2.909424932965374,C0 5.093466884327539,GU3.8587244073448272,
G0 3.365556571288615,R7.456714442877296. Aggregate winnerG0;
1-meanRC/min_arm(meanRref)=.13552933330982342,13.5529percent.
Removal gain42.8793percent; D1removal3.1202percent. Never stitch per-case
winners or average relative gains. Current data do not support stable>=20percent.

Saved-only independent NumPy/math.fsum recomputation PASS, no originalinput
reads/modelimports/refits. Actual train2-only H scaler reconstruction PASS for
both folds; query H perturbation/AST checks are boundary checks only.
All frozen numerical source hashes and parked7 pins matched at closure.
Result work/research_hub_20261016/d407_local_consistency_result_v042.json;
graph D1 scoped REAL_DEVELOPMENT VERIFIED_SCOPED, no scientific-goal closure.
Raw .npz/.pt/predictions/truth protected outside Git; metadata/code/cards only sync.

## Exact next authorized action

D407_POST_CONSISTENCY_SUBSTANTIVE_RECONSTRUCTION OPEN, no fitting calls released.
Return to full H/tissue/molecular/native learning and finite-algorithm construction
as NEW adaptive version, using original Methods and independent challenge;
repair actual finite-work failure and useful transfer, rather than run until win.
Do not edit/retry the frozen study, change its seed/panel/threshold/ROI/patients,
fill B1 from training loss, or expand data/server. C1/E1/F1/G2/H1 remain SEALED;
old44/S0 never restart. No ordinary approval stage added for authorized local work.

User cannot close apps now. No repeated request/application closing. OS reserve
2GiB/private cap3GiB persist; memory availability is transient. Prior A1 minimum
did complete locally, so old server fallback is PARKED. No server connect,
transfers/compute/install/acquisition/publication/contact authorized.

## Both full scientific goals ACTIVE_UNPROVEN

Useful substantial H/tissue/molecular/native H-only method AND prospectively
frozen real patient-grouped rawMSE>=20percent versus strongest distinct matched-
information plus fair generic/removal. Original method construction, independent
confirmation, manuscript/repro remain open. Current one adaptive HER2ST cohort,
ROI36/hash256/pooled small-input result is not full197/13538/completepatient,
population significance, external confirmation or published-SOTA proof. Global
donor/pretrain/capture/missingness unknowns persist. Local fitting qualification
is not global nonconvex optimality or biological/causal/cell identification.

## Actual compaction and sole-writer transfer

Event {EVENT}; actual system automatic summary delivered to V042, not a history
flag or guessed context percentage. Stop all source/canonical/Git writers before
actual-ID FINAL_ACK. Prepare/verify checkpoint, create exactly ONE V043 using
current Sol/high policy. V042 retains epoch3 until ready ACK and one graph-only
OWNER_TRANSFER to actual successor epoch4; then permanent ALLSTOP. V043 verifies
final pins, ACK and same journal before any writes. Follow docs/agents/continuation.md.
'''
 for name in ('STATE.md','HANDOFF_N3.md'):(R/name).write_text(state,encoding='utf-8')
 agents=(R/'AGENTS.md').read_text(encoding='utf-8');suffix=agents[agents.index('# FINAL TRANSFER PREPARED V041'):]
 (R/'AGENTS.md').write_text(f'''# V042 current authority / D407 PLAN21.19

V042 {OWNER} sole owner, same scientific_loop epoch3/revision{revision};
V041 and all predecessors permanent ALLSTOP. Frozen B1/D1 local consistency
is INCOMPLETE: A1gain21.077percent,D1gain4.136percent,B1optimizationNA;
two-case descriptive13.5529percent, full3primary unavailable. Full goals unproven.
NEXT substantive whole-method/finite-learning reconstruction as NEW adaptive
version; no frozen-fold retry/tuning or server/data expansion. Exact STATE/PLAN.
D407 minimum LOCAL real increment first remains controlling; C1/EH sealed,
old44/S0 never restart; parked7 protected. User cannot close apps; do not repeat.

Actual V042 compaction observed: root42/app31 before ONE successor32, next45/35.
Prepare/verify checkpoint and exactly one V043 under docs/agents/continuation.md.
V043 READONLY until actual-ID FINAL_ACK plus same-journal owner epoch4; V042 then
permanent ALLSTOP. Historical ownership paragraphs below are provenance only.

'''+suffix,encoding='utf-8')
 for name in ('knowledge/project.json','coordination/research_hub_20261016/thread_registry.json'):
  p=R/name;d=read(p);d.update(current_priority='POST_CONSISTENCY_SUBSTANTIVE_METHOD_AND_FINITE_LEARNING_RECONSTRUCTION',current_resource_status=dict(no_live_numeric_jobs=True,server_authorized=False,frozen_B1_technical_NA=True),current_Count_development_result=result,current_local_consistency_result='work/research_hub_20261016/d407_local_consistency_result_v042.json')
  if 'v042_current' in d:d['v042_current'].update(status=result['status'],graph_revision=revision,plan='21.19',consistency_result=d['current_local_consistency_result'])
  if 'd406_actual_graph' in d:d['d406_actual_graph'].update(revision=revision,current_status=result['status'],current_attempt=None,owner=OWNER,epoch=3,next_node=n['id'])
  write(p,d)
 cycle=read(R/'coordination/research_hub_20261016/reanchor_cycle.json');assert cycle['observed_event_count']==41
 cycle['observed_event_count']=42;cycle['last_event']=dict(id=EVENT,parent_thread_id=OWNER,receipt='manifests/continuation_20261101_hub_v042.json',observed_basis='Actual runtime automatic-compaction summary delivered to V042',child_create_calls=0,unique_child_thread_id=None,final_ack_dispatched=False)
 write(R/'coordination/research_hub_20261016/reanchor_cycle.json',cycle)
 decision=b'\n\n## D407 frozen local consistency / 2026-11-01\n\nB1 and D1 jointly frozen before outcomes; no numerical method change between folds.\nB1 teacher call budget exhausted499993, freshgap115.6995, emissionrelative.013047;\nOPTIMIZATION_INCOMPLETE, no query/score. D1 complete gain4.1355percent vsGU,\nnot A1 magnitude21.077percent. Full3patient primary unavailable. Available2case\ndescriptive risk-ratio gain13.5529percent vs aggregateG0, no stitched winners.\nIndependent saved-only fsum PASS. Stable20percent remains unproven; no expansion/\nserver. Next substantive method and finite-learning reconstruction as new adaptive\nversion, preserving frozen failures/outcomes and all original goals.\nActual V042 automatic compaction observed, root42/app31 before exactly one32;\nnext reviews45/35 unchanged. User cannot close apps; no repeated memory request.\n'
 p=R/'DECISIONS.md';p.write_bytes(p.read_bytes()+decision)
 out=Path('C:/Users/fsy/Documents/Codex/2026-10-31/virtualst-central-hub-v042-20261031/outputs');out.mkdir(exist_ok=True)
 write(out/'minimum_local_result_v042.json',result)
 (out/'minimum_local_validation_v042.md').write_text('''# 最小本地验证：冻结一致性结果

当前未证明稳定达到20%改善；三患者主汇总因B1优化未完成而缺失。

| 查询患者 | 候选原始计数MSE | 参考池最佳 | MSE下降 |
|---|---:|---:|---:|
| A1 |1.489736|G0 1.887581|21.08%|
| B1 |未评分|未评分|教师优化未完成|
| D1 |4.329114|GU 4.515869|4.14%|

B1教师达到固定调用预算，499993/500000，未进入查询或读取数值目标。
B1与D1在结果前联合冻结，期间方法/种子/ROI/基因/阈值均未改变。
五个对照/候选臂的完整MSE向量保存在配套JSON。

仅两个已评分患者的描述性汇总：候选平均MSE2.909425，参考臂按整体
平均风险选择G0为3.365557，下降13.55%。这是缺失B1的描述性结果，不能
代替三患者主终点，也不是逐患者选最优后拼接或平均相对增益。

独立保存产物math.fsum复算通过，训练折预处理边界与冻结源码核对通过。
证据限于一个已适应性使用的HER2ST队列、每例36个位置与256基因的小输入
开发验证；不支持完整患者/独立确认/群体显著性/全部发表方法排名。

下一步回到实质方法和有限学习机制重构，保留这次冻结研究，形成新的开发
版本。当前不开服务器、不扩数据、不更换患者/基因/种子来寻找胜出。
用户暂不方便释放内存；保持2GiB系统保护线，不关闭应用、不重复要求。
''',encoding='utf-8')
 print(json.dumps(dict(graph_revision=revision,plan='21.19',result=result['status'],root=42,app_before=31)))
if __name__=='__main__':run()
