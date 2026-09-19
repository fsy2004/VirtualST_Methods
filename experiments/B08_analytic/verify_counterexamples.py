"""Reproduce exact arithmetic in B08; not a scientific experiment."""
from fractions import Fraction as F
from pathlib import Path
import datetime, hashlib, json, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
start = time.perf_counter()
config_bytes = (HERE / 'config.json').read_bytes()
config = json.loads(config_bytes)
out = HERE / 'result.json'
if out.exists():
    raise FileExistsError('Preserve the original run; choose a separate replay directory')

t, h, c = (1, 1), (1, -1), (0, 1)
se = lambda v: sum((F(x)-F(y))**2 for x, y in zip(v, t))
risk = {'shared': se(h), 'context': se(c), 'right_projection': se((h[0], c[1])), 'wrong_projection': se((c[0], h[1]))}
assert list(risk.values()) == [4, 1, 0, 5]
var = {'common_errors': F(1)+F(1)-2*F(1), 'opposite_errors': F(1)+F(1)-2*F(-1)}
assert list(var.values()) == [0, 4]

scores = [F(0)]*24+[F(25)]
symmetrized = [sum(scores)/len(scores)]*25
def upper_cvar(v, alpha):
    v = sorted(v)
    result = F(0)
    for i, x in enumerate(v):
        width = max(F(0), F(i+1,len(v))-max(alpha,F(i,len(v))))
        result += x*width
    return result/(1-alpha)
alpha = F(19,20)
qindex = (alpha.numerator*25+alpha.denominator-1)//alpha.denominator-1
ecp = {'base_mean': sum(scores)/25, 'sym_mean': sum(symmetrized)/25,
       'base_q95': sorted(scores)[qindex], 'sym_q95': sorted(symmetrized)[qindex],
       'base_cvar95': upper_cvar(scores,alpha), 'sym_cvar95': upper_cvar(symmetrized,alpha)}
ecp['gap'] = ecp['base_cvar95']-ecp['sym_cvar95']
ecp['published_upper_bound_in_example'] = (ecp['base_mean']-ecp['sym_mean'])/(1-alpha)
assert ecp['base_q95']==0 and ecp['sym_q95']==1
assert ecp['gap']==19 and ecp['published_upper_bound_in_example']==0
elapsed = time.perf_counter()-start
assert elapsed < config['cpu_wall_limit_seconds']
result = {'status':'exact_arithmetic_matches_written_examples', 'run_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'elapsed_seconds':elapsed, 'scientific_training':False, 'parameter_search':False,
          'config_sha256':hashlib.sha256(config_bytes).hexdigest(),
          'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'n1_squared_error':risk,'n3_contrast_error_variance':var,'ecp_counterexample':ecp,
          'scope':'Algebraic examples only; eCP conclusion concerns the specified v1 bound, not all results of that paper'}
cached = ROOT/'work/b08_n3/ecp.html'
if cached.exists(): result['ecp_cached_source_sha256']=hashlib.sha256(cached.read_bytes()).hexdigest()
out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
print(json.dumps({'status':result['status'],'elapsed_seconds':elapsed,'scientific_training':False}))
