"""Exact deterministic B12 surrogate falsifier and one correction check.

No random draws, fitted image model, timing comparison or coverage experiment.
Each role has the declared same 19 common and one rare artificial field. Roles
have distinct IDs. The fixture checks arithmetic, not an exchangeability claim.
"""
from datetime import datetime, timezone
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time


def singleton_energy(metric, coordinate, margin):
    # Direct original-coordinate KKT solution for diagonal positive M.
    witness = [F(0), F(0)]
    witness[coordinate] = F(margin)
    energy = sum(metric[j] * x * x for j, x in enumerate(witness))
    dual = metric[coordinate] * margin
    assert dual >= 0 and witness[coordinate] >= margin
    dual_value = 2 * dual * margin - dual * dual / metric[coordinate]
    assert dual_value == energy
    return energy


def h(score):
    return score / (1 + score)


def run():
    start = time.process_time()
    metrics = {'A': (F(2), F(1, 2)), 'B': (F(1, 2), F(2))}
    types = [('common', 0, F(1), F(2), F(3, 2), 19),
             ('rare', 1, F(3), F(4), F(7, 2), 1)]
    results = {}
    for name, metric in metrics.items():
        assert metric[0] * metric[1] == 1
        assert max(metric) / min(metric) == 4
        rows, scores = [], []
        for kind, c, bad_margin, good_margin, observed, count in types:
            assert bad_margin <= observed < good_margin
            bad = singleton_energy(metric, c, bad_margin)
            good = singleton_energy(metric, c, good_margin)
            loss = max(F(0), F(1, 4) + h(bad) - h(good))
            rows.append({'type': kind, 'coordinate': c, 'count': count,
                         'bad_J_and_T': bad, 'good_J': good, 'within_hinge': loss})
            scores.extend([bad] * count)
        # ceil((20+1)*(1-1/20)) = 20; strict release requires J > q.
        rank_fraction = (len(scores) + 1) * (1 - F(1, 20))
        rank = -(-rank_fraction.numerator // rank_fraction.denominator)
        assert rank == 20
        fit_q = sorted(scores)[rank - 1]
        final_q = sorted(scores)[rank - 1]
        within = sum(r['count'] * r['within_hinge'] for r in rows) / 20
        corrected = sum(r['count'] * max(F(0), F(1, 4) + h(fit_q) - h(r['good_J'])) for r in rows) / 20
        good_releases = sum(r['count'] for r in rows if r['good_J'] > final_q)
        bad_releases = sum(r['count'] for r in rows if r['bad_J_and_T'] > final_q)
        results[name] = {'metric_diagonal': metric, 'determinant': F(1), 'condition_number': F(4),
                         'rows': rows, 'within_patient_hinge': within,
                         'fit_role_quantile': fit_q, 'selection_cross_patient_hinge': corrected,
                         'independent_final_role_quantile': final_q,
                         'correct_releases_of_20': good_releases, 'bad_releases': bad_releases}
    selected = min(results, key=lambda k: results[k]['within_patient_hinge'])
    repaired = min(results, key=lambda k: results[k]['selection_cross_patient_hinge'])
    direct = max(results, key=lambda k: results[k]['correct_releases_of_20'])
    assert results['A']['within_patient_hinge'] == F(7, 198)
    assert results['B']['within_patient_hinge'] == F(571, 50160)
    assert selected == 'B' and repaired == direct == 'A'
    assert results['A']['correct_releases_of_20'] == 20
    assert results['B']['correct_releases_of_20'] == 1
    assert all(r['bad_releases'] == 0 for r in results.values())
    return {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope': 'Deterministic exact-rational counterexample, not efficacy or coverage validation',
            'design': {'dimensions': 2, 'metrics': 2, 'roles': ['fit', 'selection', 'final_calibration', 'evaluation'],
                       'fields_per_role': 20, 'common_per_role': 19, 'rare_per_role': 1,
                       'reports_per_field': 2, 'report_size': 1, 'report_cost': 1,
                       'alpha': F(1, 20), 'kappa': F(1, 4), 's': F(1)},
            'metrics': results, 'original_hinge_selects': selected,
            'cross_patient_hinge_selects': repaired, 'direct_utility_selects': direct,
            'original_surrogate_gain_implication': 'falsified on this fixture',
            'correction_gain_over_direct': 'none; equal decisions and utility',
            'calibration_labels_used_for_selection': False,
            'cpu_seconds': time.process_time() - start, 'passed_arithmetic_checks': True}


if __name__ == '__main__':
    output = Path(__file__).with_name('result.json')
    if output.exists():
        raise ValueError('Refusing to overwrite an earlier analytic receipt')
    result = run()
    output.write_text(json.dumps(result, indent=2, default=lambda x: str(x), allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ['original_hinge_selects', 'cross_patient_hinge_selects', 'direct_utility_selects', 'cpu_seconds', 'passed_arithmetic_checks']}))
