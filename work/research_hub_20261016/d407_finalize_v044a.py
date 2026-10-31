"""Reconcile the actual G run02 terminal. Never fit, restart or initiate scoring."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from tools.research_hub_20261016 import scientific_loop_graph as engine
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p,scope):
    f=ROOT/p
    return dict(path=str(f),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),scope=scope)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    out='work/research_hub_20261016/d407_count_native_local_v044a/run02'
    terminal=read(out+'/supervisor_terminal.json')
    cp='protocols/d407_count_native_minimum_v044a_run02.json';card=read(cp)
    admission=read('work/research_hub_20261016/d407_real_admission_v044a.json');job=admission['attempt']['job']
    if terminal['status']=='TERMINAL_NO_SCORE':
        reports={str(p.relative_to(ROOT)):json.loads(p.read_text(encoding='utf-8-sig')) for p in (ROOT/out).rglob('fit_result.json')}
        optimization=any(r.get('status')=='OPTIMIZATION_INCOMPLETE' for r in reports.values())
        failure='OPTIMIZATION_INCOMPLETE' if optimization else 'FAILED_EXECUTION'
        path='work/research_hub_20261016/d407_count_native_terminal_v044a.json'
        result=dict(status='TERMINAL_NO_SCORE',failure=failure,terminal=terminal,fit_reports=reports,query_score_entered=False,
                    full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO',scientific_loss_inferred=False)
        write(path,result);evidence=[]
        summary='G run02 terminal '+failure+'; no global seal/scoring. Preserve numerical terminal and full original goals; no replay.'
    else:
        assert terminal['status']=='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ'
        r=read(out+'/score/result.json');recheck=read(out+'/score/independent_fsum.json')
        assert recheck['status']=='SAVED_ONLY_FSUM_PASS' and r['card_sha256']==job['card_sha']
        means=r['patient_mean_risks'];winner=r['strongest_reference'];passed=r['gain']>=.2 and means['C']<means['C0']
        compare=dict(protocol_sha=job['card_sha'],panel_sha=engine.digest(card['panel']),information_sha=engine.digest(card['precomputed_H_bank']),
          reference_identity=engine.digest(dict(arm=next(a for a in card['arms'] if a['id']==winner),parents=card['parents'] if winner=='R' else None)),
          candidate_source_sha=hashlib.sha256((ROOT/'work/research_hub_20261016/d407_count_native_v044a.py').read_bytes()).hexdigest(),
          reference_source_sha=hashlib.sha256((ROOT/('work/research_hub_20261016/d407_patient_operator_v043f.py' if winner=='R' else 'work/research_hub_20261016/d407_count_native_v044a.py')).read_bytes()).hexdigest(),
          estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',
          candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',
          candidate_by_group={c:r['risks'][c]['C'] for c in card['cases']},reference_by_group={c:r['risks'][c][winner] for c in card['cases']},
          prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True,
          qualification_scope='Declared finite all12 projected-descent probes, unique convex count heads; not nonconvex/global stationarity',reference_scope='Strongest aggregate prespecified G/R/M; C0 removal')
        engine.compare_raw_count_metrics(compare)
        path='work/research_hub_20261016/d407_count_native_result_v044a.json'
        result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='MINIMUM_ADAPTIVE_SIGNAL_PASS' if passed else 'COMPLETE_FINITE_PROCEDURE_REAL_NEGATIVE_NO_20PERCENT',comparison=compare,
          risks=r['risks'],patient_mean_risks=means,gain=r['gain'],removal_gain=1-means['C']/means['C0'],strongest_reference=winner,
          global_seal_before_score=True,saved_only_fsum='PASS',wrapper_fits=15,fresh_queries=15,new_cold_theta_learning_wrappers=6,
          model_sha256=compare['candidate_source_sha'],card_sha256=job['card_sha'],
          full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO',
          limits=['Repeatedly adaptive one HER2ST cohort, three patients, ROI36/hash256/conditional exported QC panel','ORIGINAL14 late local/context197 token subset+normalized weights+XY; not full5role H','No independent confirmation/population/SOTA/molecular identification claim'])
        write(path,result);failure=None if passed else 'SCIENTIFIC_LOSS'
        actual=pin(path,'ACTUAL_ALL3_ALL5_RAW_NATIVE_COMPARISON');actual.update(executor='V044 actual runner score + separate saved-only fsum process',receipt_id='V044A_G_RUN02_ACTUAL_RESULT')
        evidence=[dict(id='EVIDENCE.V044A_COUNT_RUN02',kind='REAL_DEVELOPMENT',scope='G_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,comparison=compare,tool_receipt=actual,claims=['scoped_correctness'],outputs=[actual])]
        summary='G run02 all3 all5 qualified/sealed/scored with independent saved-only fsum; '+('adaptive limited20percent signal' if passed else 'failed minimum20percent increment')+'; full scientific goals remain active.'
    g=engine.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop')
    receipt=dict(summary=summary,external_execution_receipt=pin(path,'ACTUAL_RUN02_TERMINAL_OR_RESULT'))
    if failure:receipt['failure']=failure
    with g.writer(card['owner'],5):
        final=g.finish(admission['attempt']['id'],receipt,evidence,event_id='V044a.RUN02_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(dict(record=path,status=result['status'],graph=final),allow_nan=False))
if __name__=='__main__':main()
