"""Saved-only fold vectors and honest incomplete-group aggregation."""
import hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;ARMS=('C','C0','GU','G0','R')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def verify(d,panel,query):
 seal=json.loads((d/'prediction_seal.json').read_text());score=json.loads((d/'score_result.json').read_text());assert seal['query']==query and seal['arms']==list(ARMS) and sha(d/'sealed_predictions.npz')==seal['sha256'];assert (d/'prediction_seal.json').stat().st_mtime_ns<=(d/'saved_score_package.npz').stat().st_mtime_ns
 with np.load(d/'saved_score_package.npz',allow_pickle=False) as a,np.load(d/'sealed_predictions.npz',allow_pickle=False) as pred:
  y=a['y'];mask=a['mask'];assert y.shape==(36,256) and mask.dtype==np.bool_ and np.isfinite(y[mask]).all() and (y[mask]>=0).all() and np.equal(y[mask],np.floor(y[mask])).all();assert pred['panel'].tolist()==panel and len(set(pred['ids'].tolist()))==36
  risk={}
  for arm in ARMS:
   assert np.array_equal(a[arm],pred[arm]) and np.isfinite(a[arm]).all() and (a[arm]>=0).all();risk[arm]=math.fsum(float(v)*float(v) for v in a[arm][mask]-y[mask])/int(mask.sum());assert abs(risk[arm]-score['risks'][arm])<=1e-12*max(1.,risk[arm])
  entries=int(mask.sum());zeros=int((y[mask]==0).sum())
 return dict(status='COMPLETE_SCORED_SAVED_ONLY_PASS',risks=risk,observed_entries=entries,measured_zeros=zeros,seal_sha=sha(d/'prediction_seal.json'),package_sha=sha(d/'saved_score_package.npz'))
def run():
 freeze=json.loads((ROOT/'protocols/d407_B1_D1_joint_freeze_v042.json').read_text());panel=freeze['panel'];rows={'A1':verify(HERE/'d407_minimum_local_v042/fit05_context_profile',panel,'A1')}
 b=HERE/'d407_local_consistency_v042/B1/run01';assert not (b/'score_result.json').exists() and not (b/'prediction_seal.json').exists();br=json.loads((b/'teacher_result.json').read_text());assert br['status']=='OPTIMIZATION_INCOMPLETE';rows['B1']=dict(status='OPTIMIZATION_INCOMPLETE_NOT_SCORED',risks={a:None for a in ARMS},stage='teacher',teacher_status=br['report']['status'],fresh_diagnostics=br['report']['diagnostics'],work=br['report']['solver_work'],seconds=br['seconds'],query_numeric_target_read=False)
 rows['D1']=verify(HERE/'d407_local_consistency_v042/D1/run01',panel,'D1');scored=['A1','D1'];means={a:math.fsum(rows[q]['risks'][a] for q in scored)/len(scored) for a in ARMS};winner=min(('GU','G0','R'),key=means.get);gain=1-means['C']/means[winner];removal=1-means['C']/means['C0'];percase={q:dict(reference_winner=min(('GU','G0','R'),key=rows[q]['risks'].get),gain=1-rows[q]['risks']['C']/min(rows[q]['risks'][a] for a in ('GU','G0','R')),removal_gain=1-rows[q]['risks']['C']/rows[q]['risks']['C0']) for q in scored}
 result=dict(status='FROZEN_CONSISTENCY_INCOMPLETE_NO_THREE_PATIENT_PRIMARY',order=['A1','B1','D1'],rows=rows,three_patient_primary=None,three_patient_missing=['B1'],available_case_descriptive_only=dict(cases=scored,arm_mean_risks=means,reference_winner_by_aggregate_mean=winner,gain=gain,removal_gain=removal,formula='1-mean_patient(RC)/min_reference_arm(mean_patient(Rref))',not_three_patient_primary=True,not_mean_relative_gains=True,not_stitched_percase_reference_minima=True),per_case_descriptive=percase,source_freeze_sha=sha(ROOT/'protocols/d407_B1_D1_joint_freeze_v042.json'),verification='Independent saved-only math.fsum, original_input_reads/modelimports/refits0; no method change between frozen folds',scope='ONE_ADAPTIVE_COHORT_SMALL_ROI_HASH256_NO_EXTERNAL_CONFIRMATION_OR_POPULATION_SIGNIFICANCE',full_goals='BOTH_ACTIVE_UNPROVEN',next='No expansion/server. Return to substantive method/finite-learning reconstruction as NEW adaptive development version; preserve this frozen study and never fill B1 with training loss.')
 (HERE/'d407_local_consistency_result_v042.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':run()
