"""Fixed artificial B09 comparison, refusing to overwrite an existing run.

No model fitting, patient observations, hyperparameter search, or WSI claims.
"""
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
from .n3_joint_field import (QuerySystem, ReportFamily, conflict_bank, cover_capacity,
                             spectral_capacity, certify_report, calibration_upper,
                             calibrate_patients, deploy_calibrated)
from .n3_generic_qp import GenericQP


ROOT = Path(__file__).resolve().parents[1]


def encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return 'infinity' if value > 0 else 'nonfinite'
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def identity(n, first=1):
    return [[(first if i == 0 else 1) if i == j else 0 for j in range(n)] for i in range(n)]


def make_system(B, name, reports=None):
    n = len(B)
    design = hashlib.sha256(('B09 artificial '+name).encode()).hexdigest()
    system = QuerySystem(tuple(map(tuple, B)), (F(1),)*n, (F(1),)*n,
                         tuple('Q'+str(i) for i in range(n)), design)
    family = ReportFamily(tuple(reports or [tuple(range(n))]),
                          tuple(('roi'+str(i), 'reference') for i in range(n)),
                          tuple([('roi'+str(i), F(1)) for i in range(n)]+[('reference', F(1))]),
                          F(n+1), design)
    return system, family


def timed(call):
    w, c = time.perf_counter(), time.process_time()
    result = call()
    return result, {'wall_seconds': time.perf_counter()-w, 'cpu_seconds': time.process_time()-c}


def compare_fixture(name, B, q, eta):
    system, family = make_system(B, name)
    report = family.reports[0]
    exact, exact_time = timed(lambda: exact_report(system.B, system.margins, system.weights, eta, report))
    qp, setup_time = timed(lambda: GenericQP(system))
    direct, direct_time = timed(lambda: qp.report(system.weights, eta, report, q))
    pair, pair_time = timed(lambda: conflict_bank(system, q, max_order=2, max_subsets=256))
    triples, triple_time = timed(lambda: conflict_bank(system, q, max_order=3, max_subsets=256))
    pair_upper, _ = cover_capacity(system, report, pair)
    triple_upper, _ = cover_capacity(system, report, triples)
    energy, energy_info = spectral_capacity(system, report, q)
    final, final_time = timed(lambda: certify_report(system, family, report, eta, q, bank=triples))
    if final.released and not exact.energy > q:
        raise AssertionError('False candidate release')
    if direct['released'] and not exact.energy > q:
        raise AssertionError('False generic release')
    return {'name': name, 'B': system.B, 'margins': system.margins, 'q': q, 'eta': eta,
            'exact_J': exact.energy, 'exact_releasable': exact.energy > q,
            'generic': direct, 'generic_solves': qp.solve_calls,
            'pair_only_upper': pair_upper, 'order3_cover_upper': triple_upper,
            'energy_upper': energy, 'energy_info': energy_info, 'candidate': asdict(final),
            'pair_cuts': len(pair.cuts), 'order3_cuts': len(triples.cuts),
            'timing': {'exact': exact_time, 'generic_setup': setup_time, 'generic': direct_time,
                       'pair_bank': pair_time, 'order3_bank': triple_time, 'candidate_report': final_time}}


def calibration_fixture():
    system, family = make_system([[1], [-1]], 'union_failure', reports=[(0,), (1,)])
    eta = F(0)
    exact = exact_family_score(system.B, system.margins, system.weights, eta, family.reports, [True, True])
    coarse = calibration_upper(system, family, [True, True], eta, max_nodes=1)
    refined = calibration_upper(system, family, [True, True], eta, max_nodes=3)
    ids = ['synthetic_cal_'+str(i) for i in range(19)]
    cal_inf = calibrate_patients([coarse]*19, ids, ['synthetic_fit'], F(1, 20))
    cal = calibrate_patients([refined]*19, ids, ['synthetic_fit'], F(1, 20))
    less = calibrate_patients([refined]*18, ids[:18], ['synthetic_fit'], F(1, 20))
    release = deploy_calibrated(system, family, (0,), cal, patient_id='synthetic_eval')
    return {'exact_T': exact, 'root_upper': coarse.upper, 'split_upper': refined.upper,
            'q_19_root': cal_inf.q, 'q_19_refined': cal.q, 'q_18_refined': less.q,
            'tie_release': asdict(release),
            'warning': 'Repeated fixed artificial scores demonstrate quantile arithmetic only; these are not observed patients.'}


def repeated_reports_fixture():
    # Same frozen bank, q, eta and geometry for both algorithms. The direct
    # solver gets warm starts, common factorization AND subset-result caching.
    n = 8
    reports = list(combinations(range(n), 4))+list(combinations(range(n), 6))+[tuple(range(n))]
    system, family = make_system(identity(n), 'cached_direct_comparison', reports)
    eta, q = F(1, 2), F(2)
    generic, setup = timed(lambda: GenericQP(system))
    direct, direct_time = timed(lambda: [generic.report(system.weights, eta, s, q) for s in reports])
    candidates, candidate_time = timed(lambda: [certify_report(system, family, s, eta, q) for s in reports])
    # Here I(E)=|E| analytically; this is an independent exact closed form,
    # not a costly rerun of all active sets or a scientific data result.
    true_release = [math.floor(eta*len(s))+1 > q for s in reports]
    if any(x.released and not truth for x, truth in zip(candidates, true_release)):
        raise AssertionError('False candidate release')
    if any(x['released'] and not truth for x, truth in zip(direct, true_release)):
        raise AssertionError('False generic release')
    return {'queries': n, 'reports': len(reports), 'eta': eta, 'q': q,
            'exact_releasable': sum(true_release), 'candidate_released': sum(x.released for x in candidates),
            'generic_released': sum(x['released'] for x in direct), 'generic_unique_QP_solves': generic.solve_calls,
            'generic_cache_entries': len(generic.cache),
            'timing': {'generic_setup': setup, 'generic_queries': direct_time, 'candidate_queries': candidate_time},
            'boundary': 'Single tiny orthogonal artificial geometry; not evidence of realistic or whole-slide speed superiority.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    wall, cpu = time.perf_counter(), time.process_time()
    config = json.loads((ROOT/'experiments/B09_joint_field/config.json').read_text(encoding='utf-8'))
    fixtures = [
        ('orthogonal_triple_pair_failure', identity(3), F(2), F(2, 3)),
        ('orthogonal_six_hyperedge_gap', identity(6), F(2), F(1, 3)),
        ('heteroscedastic_joint_failure', identity(6, first=2), F(2), F(1, 3)),
        ('opposite_query_energy_failure', [[1], [-1]], F(1), F(1, 2)),
        ('collinear_no_gain', [[1], [1], [1]], F(1), F(2, 3)),
        ('strict_radius_tie', identity(3), F(3), F(2, 3)),
        ('cycle_five_lattice', [[int(i == j)-int((i+1)%5 == j) for j in range(5)] for i in range(5)], F(1), F(2, 5))]
    result = {'scope': config['scope'], 'scientific_training': False,
              'fixtures': [compare_fixture(*f) for f in fixtures],
              'calibration': calibration_fixture(), 'repeated_reports': repeated_reports_fixture()}
    import numpy, scipy, osqp
    result['runtime'] = {'python': platform.python_version(), 'numpy': numpy.__version__,
                         'scipy': scipy.__version__, 'osqp': osqp.__version__, 'platform': platform.platform()}
    result['timing_total'] = {'wall_seconds': time.perf_counter()-wall, 'cpu_seconds': time.process_time()-cpu}
    result['source_sha256'] = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
        'src/n3_joint_field.py', 'src/n3_generic_qp.py', 'src/n3_field_oracle.py',
        'src/run_b09_joint_field.py', 'experiments/B09_joint_field/config.json')}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(encode(result), indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'timing': result['timing_total'],
                      'candidate_release': {r['name']: r['candidate']['released'] for r in result['fixtures']},
                      'repeated_reports': encode(result['repeated_reports'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
