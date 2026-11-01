"""Record once-only distribution terminal/result; no fit or score dispatch."""
import pathlib,json,sys
sys.dont_write_bytecode=True;ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.research_hub_20261016 import scientific_loop_graph as E
read=lambda f:json.loads((ROOT/f).read_text(encoding='utf8'))
def pin(f,scope):return dict(E.metadata_pin(ROOT/f,scope=scope),artifact_id=f)
def write(f,v):
 with (ROOT/f).open('x',encoding='utf8') as h:json.dump(v,h,indent=2,allow_nan=False);h.write('\n')
def main():
 base='work/research_hub_20261016/';cp='protocols/d407_distribution_minimum_v045.json';c=read(cp);out=c['output'];terminal=read(out+'/supervisor_terminal.json');a=read(base+'d407_distribution_real_admission_v045.json')['attempt'];job=a['job']
 if terminal['status']=='TERMINAL_NO_SCORE':
  failure='FAILED_EXECUTION';reports={}
  for f in (ROOT/out).rglob('fit_result.json'):
   reports[f.relative_to(ROOT).as_posix()]=json.loads(f.read_text(encoding='utf8'))
  if any(x['status']=='HARD_RESOURCE_STOP' for x in terminal['phases']) or 'live phase admission' in terminal.get('error',''):failure='RESOURCE_NOT_ADMITTED'
  elif any('TIME' in x.get('report',{}).get('reason','') for x in reports.values()):failure='OPTIMIZATION_INCOMPLETE'
  path=base+'d407_distribution_terminal_v045.json';result=dict(status='TERMINAL_NO_SCORE',failure=failure,terminal=terminal,reports=reports,scientific_loss_inferred=False,full_goals='BOTH_ACTIVE_UNPROVEN');write(path,result);evidence=[];summary='First distribution real minimum '+failure+'; no complete score, exact artifacts retained, no scientific loss/replay.'
 else:
  assert terminal['status']=='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ';r=read(out+'/score/result.json');v=read(out+'/score/independent_fsum.json');assert v['status']=='SAVED_ONLY_FSUM_PASS' and r['card_sha256']==job['card_sha'];means=r['patient_mean_risks'];winner=r['strongest_reference'];passed=r['gain']>=.2 and means['C']<means['C0']
  arms={x['id']:x for x in c['arms']};parent=c['scene_parents'] if winner=='S' else c['count_parents'] if winner=='R' else c['parents'] if winner=='F' else None
  comp=dict(protocol_sha=job['card_sha'],panel_sha=E.digest(c['panel']),information_sha=E.digest(c['precomputed_H_bank']),reference_identity=E.digest(dict(arm=arms[winner],ancestry=parent)),candidate_source_sha=pin(arms['C']['module'].replace('.','/')+'.py','candidate')['sha256'],reference_source_sha=pin(arms[winner]['module'].replace('.','/')+'.py','reference')['sha256'],estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',candidate_by_group={x:r['risks'][x]['C'] for x in c['cases']},reference_by_group={x:r['risks'][x][winner] for x in c['cases']},prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True,qualification_scope='Native centered ridge exactdual residual<=1e-10,oneaccepted<=100MAX,all12unboundedpanelgJ<=1e-4; original references independently qualified; raw scientific risk separate.',reference_scope='Strongest aggregate pooled/supersetGpoly/strongestS/countR/F/M,additiveFEremoval; repeated adaptive cohort limits')
  E.compare_raw_count_metrics(comp);fitting={}
  for case in c['cases']:
   fitting[case]={}
   for arm in ('C','G','P','C0'):
    report=read(out+'/'+case+'/'+arm+'_fit/fit_result.json')['report'];fitting[case][arm]={k:report[k] for k in ('accepted_steps','numerical_trials','completed_gene_solves','seconds','J','R','maximum_relative_normal_residual','maximum_positive_relative_J_drop','peak_private_bytes','minimum_OS_available_bytes')}
  path=base+'d407_distribution_result_v045.json';result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='MINIMUM_ADAPTIVE_SIGNAL_PASS' if passed else 'COMPLETE_FINITE_PROCEDURE_REAL_NEGATIVE_NO_20PERCENT',comparison=comp,risks=r['risks'],patient_mean_risks=means,strongest_reference=winner,gain=r['gain'],removal_gain=1-means['C']/means['C0'],fitting=fitting,global_seal_before_score=True,independent_saved_fsum='PASS',wrapper_fits=24,new_cold_response_learners=12,fresh_queries=24,registered_reference_loads=9,constant_fits=3,limitations=c['scientific_contract']['limits'],full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO');write(path,result);failure=None if passed else 'SCIENTIFIC_LOSS';q=dict(pin(path,'ACTUAL_DISTRIBUTION_ALL3_ALL8_RAW_COUNT_RESULT'),executor='Actual allarm controller plus separate saved-only fsum process',receipt_id='V045.FIRST_DISTRIBUTION_ACTUAL_REAL_RESULT')
  evidence=[dict(id='V045.DISTRIBUTION_ACTUAL_REAL_EVIDENCE',kind='REAL_DEVELOPMENT',scope='DISTRIBUTION_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,comparison=comp,claims=['scoped_correctness'],tool_receipt=q,outputs=[q])];summary='First distribution all3/all8 qualified/sealed/raw-scored with independent fsum: '+('limited adaptive>=20signal PASS' if passed else 'minimum20percent failed')+'; original broader goals/confirmation remain open.'
 g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');s=g.read();receipt=dict(summary=summary,external_execution_receipt=pin(path,'ACTUAL_DISTRIBUTION_TERMINAL_OR_RESULT'))
 if failure:receipt['failure']=failure
 with g.writer(c['owner'],6):final=g.finish(a['id'],receipt,evidence,event_id='V045.FIRST_DISTRIBUTION_REAL_TERMINAL',expected_revision=s['revision'])
 print(json.dumps(dict(record=path,status=result['status'],graph=final)))
if __name__=='__main__':main()
