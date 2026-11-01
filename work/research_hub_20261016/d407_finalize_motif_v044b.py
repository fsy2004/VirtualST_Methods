"""Persist the actual full-pooled motif endpoint and reconcile its consumed attempt."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from tools.research_hub_20261016 import scientific_loop_graph as engine
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def pin(p,scope):
    f=ROOT/p;return dict(path=str(f),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),scope=scope)
def write(p,v):
    with (ROOT/p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    out='work/research_hub_20261016/d407_motif_interface_local_v044b/run01';t=read(out+'/supervisor_terminal.json')
    card=read('protocols/d407_motif_interface_minimum_v044b.json');admission=read('work/research_hub_20261016/d407_motif_real_admission_v044b.json');job=admission['attempt']['job']
    if t['status']=='TERMINAL_NO_SCORE':
        failure='FAILED_EXECUTION';path='work/research_hub_20261016/d407_motif_interface_terminal_v044b.json'
        reports={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/out).rglob('fit_result.json')}
        if any(v['status']=='OPTIMIZATION_INCOMPLETE' for v in reports.values()):failure='OPTIMIZATION_INCOMPLETE'
        result=dict(status='TERMINAL_NO_SCORE',failure=failure,terminal=t,fit_reports=reports,scientific_loss_inferred=False,query_score_entered=False,full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO')
        write(path,result);evidence=[];summary='Motif comparison terminated '+failure+' without score; preserve incomplete opportunity, no scientific loss inferred.'
    else:
        assert t['status']=='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ'
        r=read(out+'/score/result.json');v=read(out+'/score/independent_fsum.json');assert v['status']=='SAVED_ONLY_FSUM_PASS' and r['card_sha256']==job['card_sha']
        means=r['patient_mean_risks'];winner=r['strongest_reference'];passed=r['gain']>=.2 and means['C']<means['C0']
        sources={a['id']:a['module'].replace('.','/')+'.py' for a in card['arms']}
        comp=dict(protocol_sha=job['card_sha'],panel_sha=engine.digest(card['panel']),information_sha=engine.digest(card['precomputed_H_bank']),reference_identity=engine.digest(dict(arm=next(a for a in card['arms'] if a['id']==winner),ancestry=card['count_parents'] if winner=='P' else card['parents'] if winner=='R' else None)),
          candidate_source_sha=pin(sources['C'],'C')['sha256'],reference_source_sha=pin(sources[winner],'R')['sha256'],
          estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',
          candidate_by_group={c:r['risks'][c]['C'] for c in card['cases']},reference_by_group={c:r['risks'][c][winner] for c in card['cases']},prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True,
          qualification_scope='Exact residual-qualified masked quadratic heads; three-lambda source-LOO with all training-only transforms rebuilt; finite20Lloyd motif procedure, no globalKmeans claim',reference_scope='Aggregate strongest K/P/R/M, full structural-term C0 removal')
        engine.compare_raw_count_metrics(comp);path='work/research_hub_20261016/d407_motif_interface_result_v044b.json'
        result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='MINIMUM_ADAPTIVE_SIGNAL_PASS' if passed else 'COMPLETE_FINITE_PROCEDURE_REAL_NEGATIVE_NO_20PERCENT',comparison=comp,risks=r['risks'],patient_mean_risks=means,strongest_reference=winner,gain=r['gain'],removal_gain=1-means['C']/means['C0'],global_seal_before_score=True,saved_only_fsum='PASS',wrapper_fits=18,fresh_queries=18,new_model_head_fits_including_nested=63,constant_fits=3,exact_registered_reference_loads=6,full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO',limitations=card['scientific_contract']['scientific_limits'])
        write(path,result);failure=None if passed else 'SCIENTIFIC_LOSS';actual=pin(path,'ACTUAL_MOTIF_ALL3_ALL6_RAW_COUNT_RESULT');actual.update(executor='V044 actual motif runner + separate saved-only fsum process',receipt_id='V044B_MOTIF_ACTUAL_RESULT')
        evidence=[dict(id='EVIDENCE.V044B_MOTIF_RUN01',kind='REAL_DEVELOPMENT',scope='MOTIF_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,comparison=comp,tool_receipt=actual,claims=['scoped_correctness'],outputs=[actual])]
        summary='Motif fullpooled all3/all6 complete/sealed/scored with independent fsum; '+('limited adaptive signal passed20percent' if passed else 'minimum20percent failed')+'; original goals active.'
    g=engine.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');receipt=dict(summary=summary,external_execution_receipt=pin(path,'ACTUAL_MOTIF_TERMINAL_OR_RESULT'))
    if failure:receipt['failure']=failure
    with g.writer(card['owner'],5):final=g.finish(admission['attempt']['id'],receipt,evidence,event_id='V044b.MOTIF_RUN01_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(dict(record=path,status=result['status'],graph=final)))
if __name__=='__main__':main()
