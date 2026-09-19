"""Exact review examples only. Preserve the original independent result."""
from fractions import Fraction as F
from pathlib import Path
import datetime
import hashlib
import json
import time

HERE = Path(__file__).resolve().parent
out = HERE / 'review_result.json'
if out.exists():
    raise FileExistsError('Preserve the original; replay in a separate directory')
started = time.perf_counter()
raw = (HERE / 'review_config.json').read_bytes()
config = json.loads(raw)

# Each contrast improves, but the two independent rows protect the whole plane.
v1, v2 = (F(1), F(1, 20)), (F(1), F(-1, 20))
h, c = (F(0), F(10)), (F(1), F(0))
dot = lambda x, y: sum(a*b for a, b in zip(x, y))
row_gains = [dot(v, h)**2-dot(v, c)**2 for v in (v1, v2)]
assert row_gains == [F(-3,4), F(-3,4)]
assert v1[0]*v2[1]-v1[1]*v2[0] != 0
full_risks = {'H': dot(h,h), 'C': dot(c,c)}
assert full_risks == {'H': F(100), 'C': F(1)}

# Current-forward stopgrad is bypassed next step through a shared scalar.
theta, lr = F(1), F(1,4)
theta_next = theta-lr*(2*theta)  # second-coordinate squared point loss
assert theta_next == F(1,2) and theta_next != theta

# L=(1,1), yhat=(1,-1), signed directions (+,-), truth=(-1,1).
# Both errors require xi <= -1 and xi >= 1, hence no feasible xi.
xi_upper, xi_lower = F(-1), F(1)
residual = (F(-2), F(2))
assert xi_lower > xi_upper and residual[0] != residual[1]
pinv_projection = ((residual[0]+residual[1])/2,)*2
assert pinv_projection == (0,0) and pinv_projection != residual

# One margin=1, L=1. Global minimum attack cost is 1;
# no attack exists inside q=1/4, so radius problem is infeasible, not a global LB.
q, global_j = F(1,4), F(1)
assert q < global_j

# A true bad weight only 1e-7 above eta is wrongly removed by +1e-6.
eta, bad_weight, arbitrary_epsilon = F(1,2), F(1,2)+F(1,10_000_000), F(1,1_000_000)
assert eta < bad_weight < eta+arbitrary_epsilon

# Homogeneous linear queries at zero field and tau=0 all fail (ties count).
zero = (F(0), F(0))
assert all(dot(a,zero) <= 0 for a in (v1,v2))
elapsed = time.perf_counter()-started
assert elapsed < config['cpu_wall_limit_seconds']
result = {
    'status': 'all_exact_review_counterexamples_verified',
    'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'elapsed_seconds': elapsed,
    'config_sha256': hashlib.sha256(raw).hexdigest(),
    'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'row_risk_differences': row_gains, 'full_field_risks': full_risks,
    'shared_parameter_before_after': [theta,theta_next],
    'low_rank_attack_feasible': False, 'pinv_projection': pinv_projection,
    'radius_q': q, 'global_attack_cost': global_j,
    'strict_bad_weight': bad_weight, 'eta': eta,
    'scientific_training': False, 'parameter_search': False,
    'scope': 'Checks the written counterexamples only; no algorithm performance or novelty claim'
}
out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
print(json.dumps({'status':result['status'],'elapsed_seconds':elapsed}))
