"""Reconcile the actual first R5 scene experiment, never fit/restart/initiate score."""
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
    out='work/research_hub_20261016/d407_scene_transfer_local_v044c/run01';t=read(out+'/supervisor_terminal.json')
    card=read('protocols/d407_scene_transfer_minimum_v044c_r5.json');a=read('work/research_hub_20261016/d407_scene_real_admission_v044c_r5.json');job=a['attempt']['job']
    if t['status']=='TERMINAL_NO_SCORE':
        reports={str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/out).rglob('fit_result.json')}
        failure='FAILED_EXECUTION'
        if any(v['status']=='OPTIMIZATION_INCOMPLETE' for v in reports.values()):failure='OPTIMIZATION_INCOMPLETE'
        elif 'resource admission' in t.get('error','') or any(v.get('status') in ('MEMORY_LIMIT','HOST_RESERVE','RESOURCE_NOT_ADMITTED') for v in t.get('phases',[])):failure='RESOURCE_NOT_ADMITTED'
        path='work/research_hub_20261016/d407_scene_transfer_terminal_v044c_r5.json';result=dict(status='TERMINAL_NO_SCORE',failure=failure,terminal=t,fit_reports=reports,scientific_loss_inferred=False,query_score_entered=False,full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO')
        write(path,result);evidence=[];summary='Scene R5 minimum terminal '+failure+' without score. Retain exact partials, no real scientific loss or replay.'
    else:
        assert t['status']=='ALL_PREDICTIONS_SEALED_NO_TRUTH_READ'
        r=read(out+'/score/result.json');v=read(out+'/score/independent_fsum.json');assert v['status']=='SAVED_ONLY_FSUM_PASS' and r['card_sha256']==job['card_sha']
        means=r['patient_mean_risks'];winner=r['strongest_reference'];passed=r['gain']>=.2 and means['C']<means['C0']
        sources={x['id']:x['module'].replace('.','/')+'.py' for x in card['arms']}
        comp=dict(protocol_sha=job['card_sha'],panel_sha=E.digest(card['panel']),information_sha=E.digest(card['precomputed_H_bank']),reference_identity=E.digest(dict(arm=next(x for x in card['arms'] if x['id']==winner),ancestry=card['count_parents'] if winner=='P' else card['parents'] if winner=='R' else None)),
          candidate_source_sha=pin(sources['C'],'candidate')['sha256'],reference_source_sha=pin(sources[winner],'reference')['sha256'],estimand='native_raw_count_MSE',units='raw_count_squared',direction='lower',aggregation='equal_independent_group_mean',group_unit='patient',target_transform='none',candidate_metric='native_raw_count_MSE',reference_metric='native_raw_count_MSE',candidate_units='raw_count_squared',reference_units='raw_count_squared',
          candidate_by_group={c:r['risks'][c]['C'] for c in card['cases']},reference_by_group={c:r['risks'][c][winner] for c in card['cases']},prospective=True,independent_groups=False,strongest_distinct_reference=False,matched_information=True,adequate_fitting=True,controls_complete=True,
          qualification_scope='Declared finite max100 warm/hard bounded updates and all12 regularized-J directional probes; no global/multidirection stationarity claim. Science metric is raw MSE.',reference_scope='Strongest aggregate acrossG/P/R/M; C0 denoising removal; expanded mechanism controls deferred')
        E.compare_raw_count_metrics(comp);path='work/research_hub_20261016/d407_scene_transfer_result_v044c_r5.json'
        fitting={}
        for c in card['cases']:
            fitting[c]={}
            for arm in ('C','G','C0'):
                f=read(out+'/'+c+'/'+arm+'_fit/fit_result.json')['report']
                fitting[c][arm]={k:f[k] for k in ('accepted_steps','seconds','gamma','final_projected_gradient_J_infinity')}
                fitting[c][arm]['maximum_J_probe_decrease']=f['probe']['maximum_relative_selection_decrease']
        result=dict(kind='REAL_DEVELOPMENT',synthetic=False,status='MINIMUM_ADAPTIVE_SIGNAL_PASS' if passed else 'COMPLETE_FINITE_PROCEDURE_REAL_NEGATIVE_NO_20PERCENT',comparison=comp,risks=r['risks'],patient_mean_risks=means,strongest_reference=winner,gain=r['gain'],removal_gain=1-means['C']/means['C0'],fitting=fitting,global_seal_before_score=True,saved_only_fsum='PASS',wrapper_fits=18,fresh_queries=18,new_cold_learners=9,registered_reference_reloads=6,constant_fits=3,
            deferred_expanded_controls=card['scientific_contract']['deferred_expanded_controls'],limitations=card['scientific_contract']['boundaries'],full_goals='BOTH_ACTIVE_UNPROVEN_CONFIRMATION_MANUSCRIPT_REPRO')
        write(path,result);failure=None if passed else 'SCIENTIFIC_LOSS';actual=pin(path,'ACTUAL_SCENE_ALL3_ALL6_RAW_NATIVE_COMPARISON');actual.update(executor='Actual R5 scene controller plus separate saved-only scalar fsum process',receipt_id='V044C_R5_ACTUAL_REAL_MINIMUM')
        evidence=[dict(id='EVIDENCE.V044C_R5_SCENE_REAL_MINIMUM',kind='REAL_DEVELOPMENT',scope='SCENE_ADAPTIVE_ALL3_NATIVE_COUNT_INCREMENT',source_sha=job['source_sha'],input_sha=job['input_sha'],config_sha=job['config_sha'],synthetic=False,comparison=comp,tool_receipt=actual,claims=['scoped_correctness'],outputs=[actual])]
        summary='First scene R5 real minimum all6/all3 complete/sealed/scored, independent fsum '+('limited adaptive20percent signal PASS' if passed else 'minimum20percent failed')+'; no independent confirmation/full-goal completion.'
    g=E.ScientificGraph(ROOT/'coordination/research_hub_20261016/scientific_loop');receipt=dict(summary=summary,external_execution_receipt=pin(path,'ACTUAL_SCENE_R5_TERMINAL_OR_RESULT'))
    if failure:receipt['failure']=failure
    with g.writer(card['owner'],5):final=g.finish(a['attempt']['id'],receipt,evidence,event_id='V044c.R5_FIRST_REAL_MINIMUM_TERMINAL',expected_revision=g.read()['revision'])
    print(json.dumps(dict(record=path,status=result['status'],graph=final)))
if __name__=='__main__':main()
