"""Read-only independent replay of frozen C9 artifacts; no fitting or outcome generation."""
from pathlib import Path
import hashlib,json,math,time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/C9_ORDER_REPORTS'
CONFIG=json.loads((OUT/'config.json').read_text())
ACTIONS=np.array(CONFIG['all_actions'])
EVAL=np.array([i for i,a in enumerate(ACTIONS.tolist()) if a in CONFIG['banks']['evaluation_actions']])
ARMS=['ORDER-PL','PAIR-PL','GAUSS-PROBIT','GAUSS-SHRINK','NATIVE-SOFTMAX','QUERY-SOFTMAX','KERNEL-NATIVE','ORACLE']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
 if not ok:raise AssertionError(msg)
def truth(y,ids):
 a=ACTIONS[ids]-1;r=np.arange(len(y))
 return np.column_stack([y[r,a[:,0]]>y[r,a[:,1]],y[r,a[:,1]]>y[r,a[:,2]]])
def run():
 t=time.perf_counter();rows=[]
 check(CONFIG['all_actions']==sorted(CONFIG['all_actions']),'nonlexical action bank')
 for p in sorted(OUT.glob('*_result.json')):
  r=json.loads(p.read_text());seed=r['seed'];proc=r['process'];out={'block':r['block'],'arms':{},'comparisons':{},'sha256':sha(p)}
  for f in r['files'].values():check(sha(ROOT/f['path'])==f['sha256'],'artifact hash '+f['path'])
  roles=np.load(ROOT/r['files']['roles']['path'],allow_pickle=False);arrays=np.load(ROOT/r['files']['artifacts']['path'],allow_pickle=False)
  for i,name in enumerate(['fit','tune','calibration','evaluation']):
   n=CONFIG['role_sizes'][name];y=roles[name+'_y'];order=roles[name+'_order']
   check(len(y)==n and np.all(roles[name+'_role_id']==i),'role size/id')
   check(np.array_equal(roles[name+'_patient_id'],np.arange(n)),'patient ids')
   check(np.array_equal(order,np.argsort(-y,axis=1)+1),'native order')
   check(np.all(np.diff(np.sort(y,axis=1),axis=1)>0),'no unexplained ties')
   check(np.array_equal(roles[name+'_x'],np.asarray(CONFIG['context_grid'])[roles[name+'_context']]),'context feature')
  utils={}
  for arm in ARMS:
   k=arm.lower().replace('-','_');p_good=arrays[k+'_context_pgood'];secondary=arrays[k+'_context_secondary']
   chosen=np.array([min(EVAL,key=lambda a:(-p_good[i,a],-secondary[i,a],int(a))) for i in range(81)])
   c=p_good[np.arange(81),chosen]
   check(np.array_equal(chosen,arrays[k+'_context_action']),'frozen choice '+arm)
   check(np.array_equal(c,arrays[k+'_context_score']),'frozen confidence '+arm)
   ci=roles['calibration_context'];ei=roles['evaluation_context']
   ct=truth(roles['calibration_y'],chosen[ci]);bad=~ct.all(axis=1);T=np.where(bad,c[ci],-math.inf)
   q=np.sort(T)[949];emitted=c[ei]>q;et=truth(roles['evaluation_y'],chosen[ei]);selected=np.where(emitted,chosen[ei],-1)
   check(np.array_equal(T,arrays[k+'_cal_T']),'calibration T '+arm)
   check(np.array_equal(selected,arrays[k+'_eval_action']),'selected action '+arm)
   check(np.array_equal(et,arrays[k+'_eval_truth']),'atomic truth '+arm)
   util=emitted*et.sum(axis=1);wrong=emitted*(2-et.sum(axis=1));evbad=emitted&~et.all(axis=1);cost=emitted*3
   mask=np.array([sum(1<<(int(v)-1) for v in ACTIONS[a]) if a>=0 else 0 for a in selected])
   for field,value in [('utility',util),('wrong',wrong),('bad',evbad),('cost',cost),('support_mask',mask),('emitted',emitted)]:
    check(np.array_equal(value,arrays[k+'_eval_'+field]),'replay '+field+' '+arm)
   s=r['arms'][arm]['summary'];check(s['mean_correct_atomic_claims']==float(util.mean()),'summary utility')
   check(s['any_wrong_count']==int(evbad.sum()) and s['max_footprint']==int(cost.max()),'risk/cost summary')
   sq=float(s['q']);check(sq==q,'threshold summary')
   utils[arm]=util;out['arms'][arm]={'utility':float(util.mean()),'risk':float(evbad.mean()),'nonempty':float(emitted.mean()),'mean_footprint':float(cost.mean())}
  if proc=='SUPPORTIVE':
   for arm in ARMS[1:-1]:
    d=utils['ORDER-PL']-utils[arm];counts=np.bincount(d+2,minlength=5).tolist();v=r['comparisons'][arm]
    check(counts==v['counts_minus2_to_plus2'] and float(d.mean())==v['mean'],'paired counts '+arm)
    out['comparisons'][arm]={'gap':v['mean'],'lower':v['lower_bonferroni'],'minimum_effect_met':v['mean']>=.05,'lower_positive':v['lower_bonferroni']>0}
  rows.append(out)
 return {'kind':'read-only independent saved-array replay; no generation/fit/new evaluation cohort','config_sha256':sha(OUT/'config.json'),'source_hashes':CONFIG['source_hashes'],'all_checks_passed':True,'blocks':rows,'elapsed_seconds':time.perf_counter()-t}

if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
