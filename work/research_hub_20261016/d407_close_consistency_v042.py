"""Close the actual locked D1 action; metadata only, no numerical imports."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/research_hub_20261016'))
import scientific_loop_graph as E
HERE=Path(__file__).parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pin(p,scope):return E.metadata_pin(p,scope=scope)
def run():
 a=read(HERE/'d407_D1_fold_admission_v042.json')['admission']['attempt'];job=a['job']
 card=read(ROOT/'protocols/d407_D1_local_consistency_v042.json')
 for row in card['source_pins']:assert sha(ROOT/row['path'])==row['sha256'],row['path']
 old=read(HERE/'hub041_compaction_checkpoint.json')
 for row in old['parked_dirty_pins']:assert sha(ROOT/row['path'])==row['sha256'],row['path']
 d=HERE/'d407_local_consistency_v042/D1/run01';s=read(d/'score_result.json');t=read(d/'supervisor_terminal.json')
 result=read(HERE/'d407_local_consistency_result_v042.json')
 assert t['status']=='COMPLETE_FROZEN_LOCAL_FOLD' and result['three_patient_primary'] is None
 assert result['rows']['B1']['query_numeric_target_read'] is False
 risks=s['risks'];winner=min(('GU','G0','R'),key=risks.get)
 comparison=dict(protocol_sha=job['card_sha'],panel_sha=s['panel_sha'],information_sha=job['input_sha'],reference_identity=E.digest(dict(pool=['GU','G0','R'],winner=winner,rule='minimum risk in predeclared distinct pool')),
 candidate_source_sha=card['source_pins'][0]['sha256'],reference_source_sha=E.digest(card['source_pins']),estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',
 candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',candidate_by_group={'HER2ST_D1_ROI6_HASH256':risks['C']},reference_by_group={'HER2ST_D1_ROI6_HASH256':risks[winner]},prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True)
 machine=HERE/'d407_D1_real_machine_v042.json'
 write(machine,dict(kind='REAL_DEVELOPMENT',synthetic=False,comparison=comparison,scope='Prospectively frozen local fold of historically adaptive cohort; finite local criteria only',score=pin(d/'score_result.json','raw count score'),seal=pin(d/'prediction_seal.json','H-only prediction seal'),verification=pin(HERE/'d407_local_consistency_result_v042.json','saved-only independent recomputation')))
 receipt=pin(machine,'actual local D1 result and independent saved-only recheck');receipt.update(executor='exec_command',receipt_id='D1 exec session38744 exit0; saved-only fsum independent recheck')
 evidence=dict(id='D407_LOCKED_D1_REAL_RESULT',kind='REAL_DEVELOPMENT',scope='LOCKED_LOCAL_FOLD_REAL_RESULT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,tool_receipt=receipt,claims=['scoped_correctness'],outputs=[pin(d/'score_result.json','score metadata'),pin(d/'prediction_seal.json','prediction metadata')],comparison=comparison)
 finish=dict(summary='D1 all5 qualified, sealed H-only predictions before target. Raw MSE C4.32911425 vs pool bestGU4.51586901, gain4.1355%; does not reproduce A1 magnitude. B1 missing after unchanged teacher call budget exhausted; full3 primary unavailable. No method/source change between frozen folds. Full goals active.',external_execution_receipt=pin(d/'supervisor_terminal.json','actual completed local supervisor'),delta=dict(kind='TRUTH_CONDITION',changed_load_bearing_prerequisite=True,before_sha=job['card_sha'],after_sha=sha(machine),consumer_consequence='No stable20percent claim or server expansion; return to substantive method and finite-learning reconstruction',discriminator='Actual locked D1 raw count outcomes plus saved-only aggregate and retained B1 technical NA'))
 g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop')
 with g.writer(card['owner'],3):
  state=g.read();assert state['attempts'][a['id']]['status']=='RESERVED'
  out=g.finish(a['id'],finish,[evidence],event_id='D407.locked_D1.measured_result',expected_revision=state['revision'])
 write(HERE/'d407_D1_fold_finish_v042.json',dict(result=out,revision=g.read()['revision'],source_freeze_verified=True,parked7_verified=True))
 print(json.dumps(dict(revision=g.read()['revision'],result=out)))
if __name__=='__main__':run()
