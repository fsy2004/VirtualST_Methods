"""Three registered exact controls; independent generic loss calculation."""
from fractions import Fraction as F
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
from check_counterexample import singleton_energy, h


def evaluate(coordinate_swap=False, homogeneous=False, cap=F(1)):
    metrics = {'A': (F(2), F(1, 2)), 'B': (F(1, 2), F(2))}
    spec = [(0, 1, 2, F(3, 2))] * (20 if homogeneous else 19)
    if not homogeneous:
        spec += [(1, 3, 4, F(7, 2))]
    roles = {role: [(f'{role}-{i:02d}', 1-c if coordinate_swap else c, F(m1), F(m2), observed)
                    for i, (c, m1, m2, observed) in enumerate(spec)]
             for role in ['fit', 'selection', 'final_calibration', 'evaluation']}
    assert len({x[0] for rows in roles.values() for x in rows}) == 80
    result = {}
    for name, metric in metrics.items():
        tables = {}
        for role, rows in roles.items():
            tables[role] = [(singleton_energy(metric, c, m1), singleton_energy(metric, c, m2))
                            for _, c, m1, m2, _ in rows]
        # Both finite role quantiles are calculated from their own full T tables.
        fit_q = max(x[0] for x in tables['fit'])
        final_q = max(x[0] for x in tables['final_calibration'])
        if cap < 1:
            within = corrected = generic = F(0)
            inner_utility = correct = bad = 0
        else:
            within = sum(max(F(0), F(1, 4)+h(t)-h(j)) for t, j in tables['fit']) / 20
            corrected = sum(max(F(0), F(1, 4)+h(fit_q)-h(j)) for t, j in tables['selection']) / 20
            # Separately written ordinary objective evaluation, no special solver.
            generic = F(0)
            for _, useful_score in tables['selection']:
                margin = F(1, 4) + fit_q/(1+fit_q) - useful_score/(1+useful_score)
                generic += max(F(0), margin) / len(tables['selection'])
            inner_utility = sum(j > fit_q for t, j in tables['selection'])
            correct = bad = 0
            for t, j in tables['evaluation']:
                # Frozen first-index tie break. The policy sees scores, never masks.
                passing = [i for i, score in enumerate((t, j)) if score > final_q]
                chosen = passing[0] if passing else None
                correct += chosen == 1
                bad += chosen == 0
        assert generic == corrected
        result[name] = dict(within_loss=within, corrected_loss=corrected, generic_corrected_loss=generic,
                            fit_q=fit_q, final_q=final_q, inner_correct_utility=inner_utility,
                            evaluation_correct_utility=correct, evaluation_bad_releases=bad)
    original = min(result, key=lambda k: (result[k]['within_loss'], k))
    repaired = min(result, key=lambda k: (result[k]['corrected_loss'], k))
    generic = min(result, key=lambda k: (result[k]['generic_corrected_loss'], k))
    direct = min(result, key=lambda k: (-result[k]['inner_correct_utility'], k))
    assert repaired == generic
    assert result[repaired]['evaluation_correct_utility'] == result[direct]['evaluation_correct_utility']
    assert all(r['evaluation_bad_releases'] == 0 for r in result.values())
    if cap < 1:
        assert all(r['evaluation_correct_utility'] == 0 for r in result.values())
    elif not homogeneous:
        assert original != repaired
        assert result[original]['evaluation_correct_utility'] == 1
        assert result[repaired]['evaluation_correct_utility'] == 20
    else:
        assert all(r['evaluation_correct_utility'] == 20 for r in result.values())
    return dict(cost_cap=cap, metrics=result, original=original, repaired=repaired,
                generic_corrected=generic, direct=direct, passed=True)


if __name__ == '__main__':
    folder = Path(__file__).parent
    output = folder / 'repair_result.json'
    if output.exists():
        raise ValueError('Preserve previous repair receipt')
    start = time.process_time()
    results = []
    for name, swap, homogeneous in [('common19_rare1', False, False), ('coordinate_swapped', True, False), ('homogeneous_common20', False, True)]:
        for cap in (F(1, 2), F(1)):
            results.append(dict(case=name, **evaluate(swap, homogeneous, cap)))
    cpu = time.process_time()-start
    assert cpu <= 5
    receipt = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'cpu_seconds': cpu,
               'sources': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), folder/'check_counterexample.py', folder/'repair_design.json']},
               'results': results, 'all_checks_passed': True,
               'decision': 'Repair matches direct utility and generic corrected objective. Close this repair; retain direct CRC baseline.',
               'scientific_efficacy_or_coverage_claim': False}
    text = json.dumps(receipt, indent=2, default=str, allow_nan=False)+'\n'
    assert len(text.encode()) < 1048576
    output.write_text(text)
    print(json.dumps({'checks': len(results), 'cpu_seconds': cpu, 'decision': receipt['decision']}))
