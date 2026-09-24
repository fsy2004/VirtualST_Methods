"""D054 independent saved-result comparison and ordinary diagnostics; no raw inputs."""
from pathlib import Path
import json, math, hashlib, statistics
from datetime import datetime, timezone
HERE=Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(xs):
 xs=[x for x in xs if x is not None]
 return sum(xs)/len(xs) if xs else None
def label(x): return 1 if x>.5 else -1 if x<-.5 else 0
def dist(xs):
 xs=sorted(x for x in xs if x is not None)
 return {'n':len(xs),'min':min(xs) if xs else None,'median':statistics.median(xs) if xs else None,'max':max(xs) if xs else None}

runner=read(HERE/'run01_result.json'); verifier=read(HERE/'independent_recomputation.json')
raw=[json.loads(l) for l in (HERE/'run01_sections.jsonl').read_text().splitlines()]
assert runner['source_sha256']==sha(HERE/'run_thinning.py')
assert runner['registration_sha256']==sha(HERE/'registration.json')
assert runner['sections_sha256']==verifier['sections_sha256']==sha(HERE/'run01_sections.jsonl')
assert runner['status']=='complete' and runner['scientific_invocations']==1
compared=0; maximum_difference=0.; missing=[]
def compare(a,b,path=''):
 global compared,maximum_difference
 if isinstance(a,dict):
  for k,v in a.items():
   if k not in b: missing.append(path+'/'+k); continue
   compare(v,b[k],path+'/'+k)
 elif isinstance(a,list):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
 elif isinstance(a,(int,float)):
  assert isinstance(b,(int,float)) and math.isfinite(a) and math.isfinite(b),path
  delta=abs(a-b); assert delta <= 1e-12*max(1,abs(a)),(path,a,b)
  maximum_difference=max(maximum_difference,delta);compared+=1
 else: assert a==b,(path,a,b)
compare(verifier['cohort'],runner['cohort'],'cohort')
compare(verifier['patients'],runner['patients'],'patients')
vsections={r['section']:r for r in verifier['sections']}
rsections={r['section']:r for r in runner['sections']}
for name,v in vsections.items():compare({k:x for k,x in v.items() if k!='opposing_witnesses'},rsections[name],'section/'+name)
assert not missing,missing
assert verifier['opposing_witness_count']==runner['opposing_witness_count']
queries=[];controls=[]
for row in raw:
 full=row['full_delta'];aa=row['half_a_delta'];bb=row['half_b_delta']
 for i,summary in enumerate(row['allocation_summary']):
  pairs=[(aa[i][j][g],bb[i][j][g],full[j][g]) for j in range(3) for g in range(8)]
  ok=[(a,b,f) for a,b,f in pairs if a is not None and b is not None]
  a_full=[(a,f) for a,b,f in pairs if a is not None and f is not None]
  b_full=[(b,f) for a,b,f in pairs if b is not None and f is not None]
  both_full=[(a,b,f) for a,b,f in ok if f is not None]
  above=[(a,b,f) for a,b,f in pairs if f is not None and abs(f)>.5]
  above_ok=[(a,b,f) for a,b,f in above if a is not None and b is not None]
  expected={'requested':24,'available':len(ok),'unknown':24-len(ok),
   'opposing':sum(label(a)*label(b)==-1 for a,b,f in ok),
   'discordant':sum(label(a)!=label(b) for a,b,f in ok),
   'threshold_to_zero':sum((label(a)==0)!=(label(b)==0) for a,b,f in ok),
   'abs_paired_sum':sum(abs(a-b) for a,b,f in ok),
   'with_full_a':len(a_full),'with_full_b':len(b_full),'with_full_pair':len(both_full),
   'abs_a_full_sum':sum(abs(a-f) for a,f in a_full),'abs_b_full_sum':sum(abs(b-f) for b,f in b_full),
   'mean_half_minus_full_sum':sum((a+b)/2-f for a,b,f in both_full),
   'original_above_tau_requested':len(above),'original_above_tau_available':len(above_ok),
   'original_above_tau_opposing':sum(label(a)*label(b)==-1 for a,b,f in above_ok)}
  compare(expected,summary,row['section']+'/allocation/'+str(i))
 for j in range(3):
  for g in range(8):
   pairs=[(aa[i][j][g],bb[i][j][g]) for i in range(32)]
   ok=[(a,b) for a,b in pairs if a is not None and b is not None]
   rms=math.sqrt(mean([(a-b)**2 for a,b in ok])) if ok else None
   var=row['pair_delta_variance'][j][g]
   sd=math.sqrt(var) if var is not None else None
   ratio=rms/sd if rms is not None and sd is not None and sd>0 else None
   expected={'target_region':j+1,'gene_index':g,'requested':32,'available':len(ok),'unknown':32-len(ok),
    'opposing':sum(label(a)*label(b)==-1 for a,b in ok),'discordant':sum(label(a)!=label(b) for a,b in ok),
    'paired_abs_mean':mean([abs(a-b) for a,b in ok]),'paired_rms':rms,'delta_pair_sd_approx':sd,'rms_to_delta_sd':ratio}
   compare(expected,row['query_summary'][j*8+g],row['section']+'/query/'+str(j*8+g))
   f=full[j][g]; margin=abs(abs(f)-.5) if f is not None else None
   queries.append({'section':row['section'],'patient':row['patient'],'region':j+1,'gene':row['gene_ids'][g],
    'full_delta':f,'threshold_distance':margin,'available_pairs':len(ok),'unknown_pairs':32-len(ok),
    'paired_rms':rms,'delta_pair_sd_approx':sd,'rms_to_delta_sd':ratio,
    'threshold_distance_over_approx_single_half_sd':2*margin/sd if margin is not None and sd is not None and sd>0 else None})
 c=row['controls'];assert c['exact_nine_category_rejoin_all_32'] and c['exact_all_assay_library_rejoin_all_32']
 assert c['proportional_half_max_abs_delta_error']<=1e-12
 controls.append(c['proportional_half_max_abs_delta_error'])
for p,patient in runner['patients'].items():
 section=[s for s in rsections.values() if s['patient']==p]
 for subset in ('all','full_above_threshold'):
  for ep in ('absolute_pair_difference','absolute_half_a_full','absolute_half_b_full','mean_half_bias'):
   assert patient[subset][ep+'_available_sections']==sum(s[subset][ep] is not None for s in section)
assert not missing
binary_denominators={subset:{ep:sum(p[subset][ep]['available_rate'] is not None for p in runner['patients'].values()) for ep in ('opposing','discordant','threshold_to_zero')} for subset in ('all','full_above_threshold')}
section_diag={}
for row in raw:
 q=[x for x in queries if x['section']==row['section']]
 section_diag[row['section']]={'patient':row['patient'],'mean_rms_to_delta_sd':mean([x['rms_to_delta_sd'] for x in q])}
patient_approx={p:mean([v['mean_rms_to_delta_sd'] for v in section_diag.values() if v['patient']==p]) for p in runner['patients']}
report={'status':'passed','verified_at_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(Path(__file__)),
 'runner_source_sha256':sha(HERE/'run_thinning.py'),'runner_result_sha256':sha(HERE/'run01_result.json'),
 'independent_recomputation_sha256':sha(HERE/'independent_recomputation.json'),
 'raw_sections_sha256':sha(HERE/'run01_sections.jsonl'),'compared_numeric_fields':compared,'maximum_absolute_difference':maximum_difference,
 'scientific_reruns':0,'count_arrays_read':0,'prediction_arrays_read':0,
 'binary_available_patient_denominators':binary_denominators,
 'patient_distributions':{k:dist([p['all'][k] for p in runner['patients'].values()]) for k in ('absolute_pair_difference','absolute_half_a_full','absolute_half_b_full','mean_half_bias')},
 'missingness':{'requested_pairs':len(raw)*32*24,'unknown_pairs':sum(x['unknown_pairs'] for x in queries),'queries_with_any_unknown':sum(x['unknown_pairs']>0 for x in queries),'queries_with_all_pairs_unknown':sum(x['unknown_pairs']==32 for x in queries),'sections_with_any_unknown':len({x['section'] for x in queries if x['unknown_pairs']>0}),'patients_with_any_unknown':len({x['patient'] for x in queries if x['unknown_pairs']>0})},
 'controls':{'all_67_exact_rejoin_passed':True,'proportional_half_max_abs_error':max(controls),
 'rms_to_delta_sd_query_distribution_descriptive':dist([x['rms_to_delta_sd'] for x in queries]),
 'rms_to_delta_sd_patient_balanced_mean':mean(list(patient_approx.values())),
 'rms_to_delta_sd_patient_means':patient_approx,
 'limitation':'First-order variance is an untuned approximation; RMS ratios use available pairs and can be affected by allocation availability. No Gaussian probability, fitted correction or confidence coverage interpretation.'},
 'threshold_margin_diagnostic':'Frozen tau=.5 distance divided by approximate single-half SD; descriptive only, all queries retained, no selection or fitted correction.',
 'derived_queries':queries}
with (HERE/'numeric_validation.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({k:v for k,v in report.items() if k!='derived_queries'},indent=2))
