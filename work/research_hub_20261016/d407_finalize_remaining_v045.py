"""Persist actual programme terminal/result; never fit, replay or initiate scoring."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from tools.research_hub_20261016 import scientific_loop_graph as E
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p,scope):
    f=ROOT/p;return dict(path=str(f),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),scope=scope)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    out='work/research_hub_20261016/d407_program_remaining_local_v045/run01';t=read(out+'/supervisor_terminal.json');card=read('protocols/d407_program_remaining_minimum_v045.json');a=read('work/research_hub_20261016/d407_remaining_admission_v045.json');job=a['attempt']['job']
    if t['status']=='TERMINAL_NO_SCORE':
        reports={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/out).rglob('fit_result.json')};failure='FAILED_EXECUTION'
        statuses=[v['status'] for v in reports.values()]
        if any(v.startswith(('OPTIMIZATION_INCOMPLETE','NUMERICAL_INCOMPLETE')) for v in statuses):failure='OPTIMIZATION_INCOMPLETE'
        elif 'INVALID_FITTING_SUPPORT' in statuses:failure='INVALID_EVALUATION'
        elif 'resource admission' in t.get('error','') or any(v.get('status')=='HARD_RESOURCE_STOP' for v in t.get('phases',[])):failure='RESOURCE_NOT_ADMITTED'
        path='work/research_hub_20261016/d407_program_remaining_terminal_v045.json';result=dict(status='TERMINAL_NO_SCORE',failure=failure,terminal=t,fit_reports=reports,scientific_loss_inferred=False,query_score_entered=False,full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO');write(path,result);evidence=[];summary='First native-program minimum terminal '+failure+' without score. Exact traces retained; no scientific loss, no replay.'
    else:
        assert t['status']=='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ';r=read(out+'/score/result.json');v=read(out+'/score/independent_fsum.json');assert v['status']=='SAVED_ONLY_FSUM_PASS' and r['card_sha256']==job['card_sha']
        means=r['patient_mean_risks'];winner=r['strongest_reference'];passed=r['gain']>=.2 and means['C']<means['C0'];sources={x['id']:x['module'].replace('.','/')+'.py' for x in card['arms']}
        parent=card['scene_parents'] if winner=='S' else card['count_parents'] if winner=='R' else card['parents'] if winner=='F' else None
        comp=dict(protocol_sha=job['card_sha'],panel_sha=E.digest(card['panel']),information_sha=E.digest(card['precomputed_H_bank']),reference_identity=E.digest(dict(arm=next(x for x in card['arms'] if x['id']==winner),ancestry=parent)),candidate_source_sha=pin(sources['C'],'candidate')['sha256'],reference_source_sha=pin(sources[winner],'reference')['sha256'],
          estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',
          candidate_by_group={c:r['risks'][c]['C'] for c in card['cases']},reference_by_group={c:r['risks'][c][winner] for c in card['cases']},prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True,
          qualification_scope='Declared max100 bounded updates plus all12 sameJ directional probes/value-equivalent backend; no global/multidirection optimum claim. Science is rawR not J.',reference_scope='Strongest aggregate G/P/S/R/F/M, dedicated nuisance C0 removal')
        E.compare_raw_count_metrics(comp);path='work/research_hub_20261016/d407_program_remaining_result_v045.json';fitting={}
        for c in card['cases']:
            fitting[c]={}
            for arm in ('C','G','P','C0'):
                q=read(out+'/'+c+'/'+arm+'_fit/fit_result.json')['report'];fitting[c][arm]={k:q[k] for k in ('accepted_steps','seconds','selected_J','selected_R','final_projected_gradient_J_infinity')};fitting[c][arm]['maximum_J_probe_decrease']=q['probe']['maximum_relative_selection_decrease']
        result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='MINIMUM_ADAPTIVE_SIGNAL_PASS' if passed else 'COMPLETE_FINITE_PROCEDURE_REAL_NEGATIVE_NO_20PERCENT',comparison=comp,risks=r['risks'],patient_mean_risks=means,strongest_reference=winner,gain=r['gain'],removal_gain=1-means['C']/means['C0'],fitting=fitting,global_seal_before_score=True,saved_only_fsum='PASS',wrapper_fits=23,reused_completed_model=1,fresh_queries=24,new_cold_learners=11,total_programme_models=12,original_A1_C_trace='MISSING_NOT_RECONSTRUCTED',original_A1_C_worker_success=False,registered_reference_loads=9,constant_fits=3,limitations=card['scientific_contract']['limits'],full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO');write(path,result);failure=None if passed else 'SCIENTIFIC_LOSS'
        rp=pin(path,'ACTUAL_PROGRAMME_ALL3_ALL8_NATIVE_RAW_RESULT');rp.update(executor='Actual programme controller and independent saved-only fsum process',receipt_id='V045_ACTUAL_FIRST_PROGRAMME_REAL_MINIMUM')
        evidence=[dict(id='EVIDENCE.V045_NATIVE_PROGRAMME_REAL_MINIMUM',kind='REAL_DEVELOPMENT',scope='PROGRAMME_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,comparison=comp,tool_receipt=rp,claims=['scoped_correctness'],outputs=[rp])];summary='Same programme remaining-only all3/all8 complete/sealed/scored with independent fsum: '+('limited adaptive20percent signal PASS' if passed else 'minimum20percent failed')+'; original fullgoals/confirmation remain open.'
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');rec=dict(summary=summary,external_execution_receipt=pin(path,'ACTUAL_FIRST_PROGRAMME_TERMINAL_OR_RESULT'))
    if failure:rec['failure']=failure
    with g.writer(card['owner'],6):final=g.finish(a['attempt']['id'],rec,evidence,event_id='V045.REMAINING_PROGRAMME_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(dict(record=path,status=result['status'],graph=final)))
if __name__=='__main__':main()
