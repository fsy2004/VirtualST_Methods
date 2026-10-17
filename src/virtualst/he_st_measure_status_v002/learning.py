"""Reconcile only the terminal nonaccepted line-search status after v001 GEM.

An interrupted search has fewer actual trials than the declared maximum. A fully
rejected search has exhausted that maximum, even if the clock expires just after
its last candidate. Ordinary outer timeouts have no such final search row and
remain unchanged. No mathematical step, parameter, input, budget or cost changes.
"""
from ..he_st_measure_v001 import learning as _base

FitOptions = _base.FitOptions
FitResult = _base.FitResult


def _reconcile_status(result, options):
    if (result.status not in ('TIME_LIMIT', 'STALLED_LINE_SEARCH') or not result.history
            or result.history[-1].get('status') != 'STALLED_LINE_SEARCH'):
        return result
    last = result.history[-1]
    trials = last.get('line_trials')
    if type(trials) is not int or not 0 <= trials <= options.max_line_trials:
        raise ValueError('Cannot classify a nonaccepted search with invalid actual trial count')
    status = 'STALLED_LINE_SEARCH' if trials == options.max_line_trials else 'TIME_LIMIT'
    if result.status == status and result.fit_info.get('status') == status and last['status'] == status:
        return result
    history = list(result.history)
    history[-1] = dict(last, status=status)
    info = dict(result.fit_info, status=status, history=history)
    return FitResult(result.model, status, history, result.cost, info)


def fit_gem(record, model, *, initial_neural_state=None, options=None,
            allowed_fit_sources, held_sources=()):
    """Use the immutable v001 fit, then align final search/top/fit-info statuses.

Returned model and cost objects are exactly those returned by v001. Only the
metadata copies needed to repair a mismatched terminal search are constructed.
"""
    result = _base.fit_gem(record, model, initial_neural_state=initial_neural_state,
        options=options, allowed_fit_sources=allowed_fit_sources, held_sources=held_sources)
    effective_options = FitOptions() if options is None else options
    return _reconcile_status(result, effective_options)
