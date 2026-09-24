"""Registered finite B11 comparison; reports negative results without selecting a winner."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
import time

from .n3_completion_search import CompletionSearch, FairQP
from .n3_field_oracle import exact_report
from .n3_joint_field import QuerySystem

ROOT = Path(__file__).resolve().parents[1]


def panel():
    diag = [[int(i == j) * (2 if i == 0 else 1) for j in range(6)] for i in range(6)]
    ident = [[int(i == j) for j in range(6)] for i in range(6)]
    corr = [[F(int(i == j)) + (F(1,3) if (i+1)%6 == j else F(0))
             for j in range(6)] for i in range(6)]
    mixed = [[2,1,0],[1,2,1],[-1,1,2],[0,-1,2],[1,0,-1],[-2,1,1]]
    specs = [
        ('diagonal6',diag,None,None,F(1,3)),
        ('calibration_leaf6',ident,None,None,F(1,3)),
        ('cross_local2',[[1,0],[F(3,5),F(4,5)]],None,None,F(1,2)),
        ('antipodal4',[[1,0],[-1,0],[0,1],[0,-1]],None,None,F(1,2)),
        ('correlated6',corr,None,None,F(1,3)),
        ('mixed_sign6',mixed,[1,F(1,2),1,F(1,2),-F(1,4),1],None,F(1,3)),
        ('unequal6',mixed,[1,F(1,2),1,F(1,2),-F(1,4),1],[1,2,1,3,2,1],F(1,3)),
        ('nearly_collinear6',[[1,F(i-2,20),F((-1)**i,20)] for i in range(6)],None,None,F(1,3)),
    ]
    out=[]
    for name,B,m,w,eta in specs:
        n=len(B)
        system=QuerySystem(tuple(map(tuple,B)),tuple(m or [1]*n),tuple(w or [1]*n),
                           tuple(f'q{i}' for i in range(n)),'b'*64)
        size=max(1,n//2)
        reports=tuple(dict.fromkeys([tuple(range(n))]+[tuple(range(i,i+size)) for i in range(n-size+1)]))
        out.append((name,system,eta,reports))
    return out


def portable(value):
    """Keep rational/infinite bounds explicit while emitting strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN result cannot be exported")
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k:portable(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [portable(v) for v in value]
    return str(value) if isinstance(value,F) else value


def main(output=None):
    # Imports are common runtime setup and excluded from both arms' solver costs.
    import numpy, scipy, osqp
    start_cpu=time.process_time()
    start_wall=time.perf_counter()
    config_path=ROOT/'experiments/B11_completion_search/config.json'
    cfg=json.loads(config_path.read_text())
    target=Path(output).resolve() if output else ROOT/'work/b11_reproduction'
    target.mkdir(parents=True,exist_ok=False)
    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in [
        'src/n3_completion_search.py','src/run_b11_completion_search.py',
        'src/n3_joint_field.py','src/n3_generic_qp.py','src/n3_field_oracle.py',
        'experiments/B11_completion_search/config.json',
        'experiments/B11_completion_search/run02_amendment.md']}
    result={'started_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'sources':sources,'runtime':{'numpy':numpy.__version__,'scipy':scipy.__version__,'osqp':osqp.__version__},
            'panel':[],'records':[],'errors':[],
            'timing_scope':'Construction, shared exact pair preprocessing, report search and rational verification included. Common module import excluded. Wall times are exploratory local paired repetitions.',
            'memory_scope':'Peak native memory was not instrumented; no memory improvement claim.'}
    def save():
        result['cpu_seconds']=time.process_time()-start_cpu
        result['wall_seconds']=time.perf_counter()-start_wall
        (target/'result.json').write_text(json.dumps(portable(result),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    def check_budget():
        if time.process_time()-start_cpu>cfg['cpu_seconds_total_ceiling']-10:
            result['status']='budget_stop_incomplete';save();raise SystemExit('B11 budget stop')
    for name,s,eta,reports in panel():
        truths=[]
        for report in reports:
            check_budget()
            truths.append(exact_report(s.B,s.margins,s.weights,eta,report).energy)
        result['panel'].append(dict(case=name,B=s.B,margins=s.margins,weights=s.weights,eta=eta,
                                    reports=reports,exact_J=truths,fingerprint=s.fingerprint))
        modes=['generic_energy','conditioned_energy','direct_enumeration']
        for repetition in range(cfg['paired_repetitions']):
            for mode in modes[repetition:]+modes[:repetition]:
                check_budget();begin=time.perf_counter()
                solver=FairQP(s) if mode=='direct_enumeration' else CompletionSearch(s,mode=='conditioned_energy')
                setup=time.perf_counter()-begin
                per_report=[]
                for report,truth in zip(reports,truths):
                    t=time.perf_counter()
                    if mode=='direct_enumeration':
                        r=solver.report(s.weights,eta,report,F(1))
                    else:
                        r=solver.report(report,eta,F(1),cfg['max_nodes_per_report'])
                    per_report.append(dict(report=report,seconds=time.perf_counter()-t,**r))
                    if not r['lower']<=truth<=r['upper']:
                        result['errors'].append(f'Invalid interval {name}/{mode}/{report}')
                    if any(r['lower']>q and not truth>q for q in [F(0),F(1),F(2)]):
                        result['errors'].append(f'False release {name}/{mode}/{report}')
                duration=time.perf_counter()-begin
                qp=solver if mode=='direct_enumeration' else solver.qp
                result['records'].append(dict(case=name,mode=mode,repetition=repetition,total_seconds=duration,
                    setup_seconds=setup,cold_first_report_seconds=per_report[0]['seconds'],
                    remaining_reports_seconds=sum(x['seconds'] for x in per_report[1:]),qp_calls=qp.solve_calls,
                    reports=per_report))
                save()
    result['summary']=[]
    for name,_,_,_ in panel():
        row={'case':name}
        for mode in ['generic_energy','conditioned_energy','direct_enumeration']:
            recs=[r for r in result['records'] if r['case']==name and r['mode']==mode]
            row[mode]={'median_total_seconds':statistics.median(r['total_seconds'] for r in recs),
                       'qp_calls':[r['qp_calls'] for r in recs],
                       'exact_bounds_count':[sum(x['lower']==x['upper'] for x in r['reports']) for r in recs]}
        row['candidate_to_generic_time_ratio']=row['conditioned_energy']['median_total_seconds']/row['generic_energy']['median_total_seconds']
        row['candidate_to_direct_time_ratio']=row['conditioned_energy']['median_total_seconds']/row['direct_enumeration']['median_total_seconds']
        result['summary'].append(row)
    result['status']='failed_safety' if result['errors'] else 'completed_computational_comparison'
    result['finished_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat();save()
    print(json.dumps({k:result[k] for k in ['status','errors','cpu_seconds','wall_seconds','summary']},indent=2))
    if result['errors']:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',help='New output directory; existing evidence is never overwritten')
    main(parser.parse_args().output)
