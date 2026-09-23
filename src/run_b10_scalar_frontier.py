"""Registered artificial B10 comparisons; no patient fitting or speed claim."""
import argparse
from dataclasses import asdict
from fractions import Fraction as F
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import time

from .n3_field_oracle import exact_report, exact_family_score
from .n3_joint_field import QuerySystem, ReportFamily, calibration_upper, verified_primal
from .n3_generic_qp import GenericQP
from .n3_scalar_frontier import ScalarFrontier

ROOT = Path(__file__).resolve().parents[1]


def encode(x):
    if isinstance(x, F):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return 'infinity' if x > 0 else 'nonfinite'
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [encode(v) for v in x]
    return x


def timed(call):
    w, c = time.perf_counter(), time.process_time()
    value = call()
    return value, {'wall_seconds': time.perf_counter()-w, 'cpu_seconds': time.process_time()-c}


def system_for(g, ell, margins, name, reports=None):
    n = len(g)
    design = hashlib.sha256(('B10 artificial '+name).encode()).hexdigest()
    B = tuple(tuple([g[i]]+[ell[i] if i == j else 0 for j in range(n)]) for i in range(n))
    system = QuerySystem(B, tuple(margins), (F(1),)*n, tuple('q'+str(i) for i in range(n)), design)
    family = ReportFamily(tuple(reports or [tuple(range(n))]),
                          tuple(('roi'+str(i), 'reference') for i in range(n)),
                          tuple([('roi'+str(i), F(1)) for i in range(n)]+[('reference', F(1))]),
                          F(n+1), design)
    return system, family


def fixture(name, g, ell, margins, eta, q, expected=None):
    s, family = system_for(g, ell, margins, name)
    report = family.reports[0]
    oracle, oracle_time = timed(lambda: exact_report(s.B, s.margins, s.weights, eta, report))
    frontier, compile_time = timed(lambda: ScalarFrontier(s))
    candidate, candidate_time = timed(lambda: frontier.report_score(report, eta, query_ids=s.query_ids))
    direct, setup_time = timed(lambda: GenericQP(s))
    baseline, baseline_time = timed(lambda: direct.report(s.weights, eta, report, q))
    assert candidate.energy == oracle.energy
    assert verified_primal(s, candidate.failed_indices, candidate.witness) == candidate.energy
    assert baseline['lower'] <= candidate.energy <= baseline['upper']
    if expected is not None:
        assert candidate.energy == expected
    actual_errors = (True,)*len(s.B)
    exact_t = exact_family_score(s.B, s.margins, s.weights, eta, family.reports, actual_errors)
    candidate_t = frontier.family_score(family, actual_errors, eta, query_ids=s.query_ids)
    old = calibration_upper(s, family, actual_errors, eta, max_nodes=1)
    assert candidate_t == exact_t and candidate_t <= old.upper
    return {'name':name, 'B':s.B, 'margins':s.margins, 'eta':eta, 'q':q,
            'oracle_J':oracle.energy, 'candidate':asdict(candidate),
            'candidate_released':candidate.energy > q, 'generic':baseline,
            'calibration':{'mask':actual_errors,'exact_T':exact_t,'candidate_T':candidate_t,'B09_union_UB':old.upper},
            'timing':{'oracle':oracle_time,'candidate_compile':compile_time,'candidate_score':candidate_time,
                      'generic_setup':setup_time,'generic_queries':baseline_time}}


def repeated_reports():
    n = 8
    reports = tuple(combinations(range(n),4))+tuple(combinations(range(n),6))+(tuple(range(n)),)
    s, family = system_for([F(i%5-2,3) for i in range(n)],
                           [F(i%3+1,2) for i in range(n)],
                           [F(i%4+1,3) for i in range(n)], 'repeated', reports)
    eta, q = F(1,2), F(1)
    frontier, compile_time = timed(lambda:ScalarFrontier(s))
    values, query_time = timed(lambda:[frontier.report_score(r,eta,query_ids=s.query_ids) for r in reports])
    direct, setup_time = timed(lambda:GenericQP(s))
    baselines, direct_time = timed(lambda:[direct.report(s.weights,eta,r,q) for r in reports])
    for a,b in zip(values,baselines):
        assert b['lower'] <= a.energy <= b['upper']
        assert verified_primal(s,a.failed_indices,a.witness) == a.energy
        assert not b['released'] or a.energy > q
    return {'queries':n,'reports':len(reports),'eta':eta,'q':q,
            'candidate_energies':[x.energy for x in values],
            'candidate_released':sum(x.energy > q for x in values),
            'generic_released':sum(x['released'] for x in baselines),
            'generic_bounds':baselines,'generic_unique_QPs':direct.solve_calls,
            'timing':{'candidate_compile':compile_time,'candidate_queries':query_time,
                      'generic_setup':setup_time,'generic_queries':direct_time},
            'boundary':'99 reports in one artificial geometry; no independent patient or mature MIO comparison'}


def scaling(n):
    s,_ = system_for([F(i%7-3,5) for i in range(n)],
                     [F(i%5+1,3) for i in range(n)],
                     [F(i+1,7) for i in range(n)], 'scale_'+str(n))
    frontier, setup_time = timed(lambda:ScalarFrontier(s))
    result, query_time = timed(lambda:frontier.report_score(tuple(range(n)),F(1,2),query_ids=s.query_ids))
    assert verified_primal(s,result.failed_indices,result.witness) == result.energy
    return {'n':n,'energy':result.energy,'regions_checked':result.regions_checked,
            'setup':setup_time,'score':query_time,
            'generic_comparison':'not_run; existing explicit generic interface limits report size to 10',
            'boundary':'single artificial execution; original witness verifies UB, analytic coverage supports equality'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    path = Path(args.output).resolve()
    if path.exists():
        raise FileExistsError(path)
    config_path = ROOT/'experiments/B10_scalar_frontier/config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    assert config['scaling_queries'] == [8,16,24] and config['mechanism_limit'] == 1
    wall, cpu = time.perf_counter(), time.process_time()
    fixtures = [
        ('heteroscedastic_six',[0]*6,[2]+[1]*5,[1]*6,F(1,3),F(2),F(9,4)),
        ('calibration_leaf_six',[0]*6,[1]*6,[1]*6,F(1,3),F(2),F(3)),
        ('same_sign_shared_four',[1]*4,[1]*4,[1]*4,F(1,2),F(1,2),F(3,4)),
        ('mixed_sign_margins_four',[1,-1,2,-2],[1,2,1,2],[1,-1,2,0],F(1,2),F(1),None)]
    result = {'scope':config['scope'],'scientific_training':False,'fixtures':[],'scaling':[]}
    for f in fixtures:
        result['fixtures'].append(fixture(*f))
    result['repeated_reports'] = repeated_reports()
    for n in config['scaling_queries']:
        if time.process_time()-cpu >= config['root_runner_cpu_limit_seconds']:
            result['scaling'].append({'n':n,'status':'not_run_cpu_budget'})
            break
        result['scaling'].append(scaling(n))
    result['timing_total'] = {'wall_seconds':time.perf_counter()-wall,'cpu_seconds':time.process_time()-cpu}
    result['within_runner_cpu_limit'] = result['timing_total']['cpu_seconds'] <= config['root_runner_cpu_limit_seconds']
    result['runtime'] = {'python':platform.python_version(),'platform':platform.platform()}
    result['source_sha256'] = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
        'src/n3_field_oracle.py','src/n3_joint_field.py','src/n3_generic_qp.py',
        'src/n3_scalar_frontier.py','src/run_b10_scalar_frontier.py','experiments/B10_scalar_frontier/config.json')}
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(encode(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(encode({'output':str(path),'timing':result['timing_total'],
                            'J':{x['name']:x['candidate']['energy'] for x in result['fixtures']},
                            'repeated':{k:result['repeated_reports'][k] for k in ('candidate_released','generic_released','timing')},
                            'scaling':result['scaling']}),ensure_ascii=False))


if __name__ == '__main__':
    main()
