"""Lean checkpoint for one observed event; no scientific execution."""
import hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];H=Path(__file__).parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pin(path):
 p=R/path;return dict(path=path,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def run():
 event='HUB_V042_20261101_OBSERVED_AUTOMATIC_COMPACTION';receipt=R/'manifests/continuation_20261101_hub_v042.json'
 assert not receipt.exists(),'Deduplicate: inspect existing receipt before any create'
 parked=read(H/'hub041_compaction_checkpoint.json')['parked_dirty_pins']
 for row in parked:assert pin(row['path'])['sha256']==row['sha256']
 graph=read(R/'coordination/research_hub_20261016/scientific_loop/state.json');assert not any(a['status']=='RESERVED' for a in graph['attempts'].values())
 reg=R/'coordination/research_hub_20261016/thread_registry.json';d=read(reg)
 d['central_hub'].update(status='COMPACTION_PREPARATION_ALL_SCIENTIFIC_WRITERS_STOPPED',latest_decision='D407')
 d['pending_successor']=dict(thread_id=None,event=event,status='NOT_CREATED',requested_model='gpt-6.1-sol',effort='high')
 write(reg,d)
 paths=['USER_RESEARCH_PROMPT.md','PLAN.md','STATE.md','HANDOFF_N3.md','AGENTS.md','knowledge/model_policy.json','docs/agents/continuation.md','protocols/d407_local_increment_requirement_v042.json','protocols/d407_B1_D1_joint_freeze_v042.json','protocols/d407_B1_local_consistency_v042.json','protocols/d407_D1_local_consistency_v042.json','work/research_hub_20261016/d407_A1_ROI256_development_result_v042.json','work/research_hub_20261016/d407_local_consistency_result_v042.json','work/research_hub_20261016/d407_D1_fold_finish_v042.json','work/research_hub_20261016/d407_D1_real_machine_v042.json','work/research_hub_20261016/d407_consistency_saved_only_v042.py','work/research_hub_20261016/d407_B1_actual_input_boundary_v042.json','work/research_hub_20261016/d407_D1_actual_input_boundary_v042.json','work/research_hub_20261016/d407_fold_boundary_check_v042.py','work/research_hub_20261016/d407_fold_boundary_result_v042.json','coordination/research_hub_20261016/scientific_loop/events.jsonl','coordination/research_hub_20261016/scientific_loop/state.json']
 paths+= [p['path'] for p in read(R/'protocols/d407_D1_local_consistency_v042.json')['source_pins']]
 paths=list(dict.fromkeys(paths))
 head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
 checkpoint=dict(schema='virtualst.compaction_checkpoint.v3.lean',event=event,observed_basis='Actual runtime automatic-compaction summary delivered to V042 in this turn',parent_thread_id=graph['owner'],sole_repository=str(R),plan='21.19',head_before_checkpoint=head,scientific_writers='ALL_STOPPED_NO_LIVE_NUMERIC_JOB_NO_RESERVED_ATTEMPT',critical_pins=[pin(p) for p in paths],parked_dirty_pins=parked,
 full_goals='BOTH_ACTIVE_UNPROVEN: useful substantial H/tissue/molecular native H-only method; grouped rawMSE>=20percent strongest distinct matched-information plus generic/removal; independent confirmation/manuscript/repro',
 latest_user='Temporarily inconvenient to close apps; do not close or repeat memory question. D407 local real increment first remains.',
 result=dict(A1gain=.21077005271714444,D1gain=.041355221423324595,B1='OPTIMIZATION_INCOMPLETE_NOT_SCORED',three_patient_primary=None,available2_descriptive_gain=.13552933330982342),
 exact_next='After verified atomic ownership, full-mandate whole method and finite-learning reconstruction as NEW adaptive version; frozen B1/D1 retained unchanged; no retry/tuning/expansion/server. Next graph D407_POST_CONSISTENCY_SUBSTANTIVE_RECONSTRUCTION.',
 graph=dict(directory='coordination/research_hub_20261016/scientific_loop',owner=graph['owner'],epoch=3,revision=graph['revision'],head=graph['head']),
 counters=dict(root=42,app_before=31,app_after_one=32,next_reviews='45/35',prior_review='40/30 complete'),
 boundaries=['C1/E1/F1/G2/H1 sealed','old44/S0 never restart','OS2GiB reserve,private3GiB cap','no server/install/acquisition/data expansion/publication/contact','no worktree/copy','parked7 untouched/un-staged'])
 write(H/'hub042_compaction_checkpoint.json',checkpoint)
 write(receipt,dict(schema='virtualst.continuation.v3.lean',event=event,parent_thread_id=graph['owner'],sole_repository=str(R),status='PREPARED_BEFORE_SINGLE_CREATE',create_calls=0,child_thread_id=None,checkpoint=pin('work/research_hub_20261016/hub042_compaction_checkpoint.json'),critical_pins_count=len(paths),parked_pins_count=7,root_event_count=42,app_count_before_creation=31,requested_child_model='gpt-6.1-sol',requested_child_effort='high',next_reviews=dict(root=45,app=35),final_ack_dispatched=False))
 print(json.dumps(dict(critical=len(paths),parked=7,revision=graph['revision'],receipt=str(receipt))))
if __name__=='__main__':run()
