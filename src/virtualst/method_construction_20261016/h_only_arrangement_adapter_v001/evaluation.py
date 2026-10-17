"""Exact original-ROI product-risk accounting, with explicit unscored gaps."""
from math import fsum
import numpy as np

ARMS = ('field', 'mean_only', 'direct_pair', 'ppml_mean')


def score_case(design, counts, observed, predictions):
    """Masks are eligibility, never unknown-zero observations or new weights.

    No incomplete ROI/case has a scalar risk.  Partial observed contributions are
    labeled diagnostics under the original denominator and cannot pass a screen.
    """
    design.validate_binding()
    counts, observed = np.asarray(counts), np.asarray(observed)
    image = design.image
    if (counts.shape != (len(image.support_ids), 6) or observed.shape != counts.shape
            or observed.dtype != bool or set(predictions) != set(ARMS)):
        raise ValueError('Original native six-count/mask shapes and all four arm keys required')
    sites, genes = {v: i for i, v in enumerate(image.support_ids)}, {v: g for g, v in enumerate(image.gene_ids)}
    indices = np.asarray([(sites[q.i], sites[q.j], genes[q.g], genes[q.h])
                          for q in design.quartets], dtype=np.int64).reshape(-1, 4)
    i, j, g, h = indices.T
    eligible = observed[i, g] & observed[j, h] & observed[i, h] & observed[j, g]
    valid = np.flatnonzero(eligible)
    # Index eligible cells before arithmetic; a NaN outside that mask is never
    # used in a sum/product or replaced with a biological/scientific zero.
    y = np.column_stack((counts[i[valid], g[valid]], counts[j[valid], h[valid]],
                         counts[i[valid], h[valid]], counts[j[valid], g[valid]]))
    if (y.dtype.kind not in 'iuf' or not np.isfinite(y).all() or np.any(y < 0)
            or np.any(y != np.floor(y)) or np.any(y > 2 ** 53)):
        raise ValueError('Observed scoring cells must be exact finite nonnegative raw integers')
    A, B = y[:, 0] * y[:, 1], y[:, 2] * y[:, 3]
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise FloatingPointError('Raw product overflow; no clipping/reweighting')
    values = {arm: None for arm in ARMS}
    for arm, prediction in predictions.items():
        if prediction is None:
            continue
        T = np.asarray(prediction)
        if T.shape != (len(indices),) or not np.isfinite(T).all():
            raise ValueError('Persisted H-only T must cover every declared original quartet')
        with np.errstate(over='raise', invalid='raise'):
            losses = A * np.logaddexp(0, -T[valid]) + B * np.logaddexp(0, T[valid])
        if not np.isfinite(losses).all():
            raise FloatingPointError('Product-score arithmetic overflow')
        by_query = dict(zip((int(x) for x in valid), (float(x) for x in losses)))
        rows = []
        for roi in design.rois:
            positions = tuple(int(x) for x in roi.quartet_indices)
            if roi.status != 'AVAILABLE':
                rows.append({'roi_id': roi.roi_id, 'status': roi.status, 'risk': None,
                             'n_declared': 0, 'n_observed': 0, 'n_zero_product': 0})
                continue
            known = [x for x in positions if eligible[x]]
            complete = len(known) == len(positions) and bool(positions)
            partial = fsum(by_query[x] for x in known) / len(positions) if positions else None
            rows.append({'roi_id': roi.roi_id, 'status': 'SCORED' if complete else 'UNOBSERVED',
                'risk': partial if complete else None,
                'observed_partial_contribution_original_denominator': partial,
                'n_declared': len(positions), 'n_observed': len(known),
                'n_zero_product': int(sum(A[np.searchsorted(valid, x)] == 0 and B[np.searchsorted(valid, x)] == 0 for x in known))})
        available = [r for r in rows if r['status'] in ('SCORED', 'UNOBSERVED')]
        complete = bool(available) and all(r['status'] == 'SCORED' for r in available)
        risk = fsum(r['risk'] for r in available) / len(available) if complete else None
        values[arm] = {'status': 'SCORED' if complete else 'UNOBSERVED', 'risk': risk,
                      'rois': rows, 'n_original_available_rois': len(available)}
    declared_positions = [int(x) for roi in design.rois if roi.status == 'AVAILABLE' for x in roi.quartet_indices]
    return {'case_id': design.case_id, 'source_group': image.source_group,
        'status': 'SCORED' if all(v is not None and v['status'] == 'SCORED' for v in values.values()) else 'UNOBSERVED',
        'n_unique_quartets': len(indices), 'n_declared_quartets': len(declared_positions),
        'n_observed_quartets': sum(bool(eligible[x]) for x in declared_positions),
        'n_unobserved_quartets': sum(not bool(eligible[x]) for x in declared_positions),
        'n_observed_zero_product_quartets': int(sum(A[np.searchsorted(valid, x)] == 0 and B[np.searchsorted(valid, x)] == 0
            for x in declared_positions if eligible[x])),
        'arms': values, 'risk_units': 'raw_native_count_squared_product_softplus',
        'mask_rule': 'unobserved riskNone; original ROI/quartet denominators retained'}


def summarize(cases):
    """D203 prospective20% vs EACH3 controls and strict ALL4 source directions."""
    cases = dict(cases)
    complete = (len(cases) == 4 and all(c['status'] == 'SCORED' for c in cases.values())
                and len({c['source_group'] for c in cases.values()}) == 4)
    if not complete:
        return {'status': 'FAIL_INCOMPLETE_EVALUATION', 'screen': 'UNASSESSED',
                'primary': {arm: None for arm in ARMS}, 'source_risks': cases,
                'reason': 'Every declared evaluation source/quartet/comparator must have score'}
    primary = {arm: fsum(c['arms'][arm]['risk'] for c in cases.values()) / 4 for arm in ARMS}
    comparisons = {}
    for arm in ARMS[1:]:
        baseline = primary[arm]
        reduction = (baseline - primary['field']) / baseline if baseline > 0 else None
        all_sources = all(c['arms']['field']['risk'] < c['arms'][arm]['risk'] for c in cases.values())
        comparisons[arm] = {'relative_reduction': reduction, 'all_four_strictly_better': all_sources,
                            'pass': reduction is not None and reduction >= .20 and all_sources}
    passed = all(v['pass'] for v in comparisons.values())
    return {'status': 'COMPLETE', 'screen': 'PASS' if passed else 'FAIL', 'primary': primary,
        'source_risks': cases, 'comparisons': comparisons,
        'threshold_status': 'D203 prospective operational development screen; not clinical/statistical significance'}
