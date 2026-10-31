"""Adaptive SAME-law conditional native head; no model, data loader or I/O.

Original frozen reference: Git 1ad65b5d51652b9d38cbeb6e5b4e93ed2165a41d,
d405_countfield_whole_v040.py, refit_native. All acceptance thresholds retained.
Only a complete HEAD_ADEQUATE result returns. This is conditional optimization,
not joint/model adequacy or scientific validation.
"""
import math
from collections.abc import Mapping
import torch
from work.research_hub_20261016.d405_native_certificates_v040 import quadratic_box_certificate


class HeadIncomplete(RuntimeError):
    def __init__(self, summary):
        super().__init__('HEAD_INCOMPLETE')
        self.summary = summary


def _check(control, phase):
    if control is not None:
        control.check(phase)


def _tensor(name, value, dtype, ndim):
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype
            or value.device.type != 'cpu' or value.layout != torch.strided
            or value.ndim != ndim or min(value.shape) < 1):
        raise ValueError(name + ' requires nonempty CPU strided tensor with declared dtype/shape')


def _scalar(name, value, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a scalar number')
    value = float(value)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(name + ' must be finite and ' + ('positive' if positive else 'nonnegative'))
    return value


def _inputs(features, counts, masks, source_ids, source_weights):
    if not isinstance(source_weights, Mapping):
        raise ValueError('source_weights must map original source IDs to entry weights')
    if not (len(features) == len(counts) == len(masks) == len(source_ids) > 0):
        raise ValueError('aligned nonempty field sequences required')
    G = K = None
    weights = []
    for z, y, m, source in zip(features, counts, masks, source_ids):
        _tensor('features', z, torch.float64, 2)
        _tensor('counts', y, torch.float64, 2)
        _tensor('masks', m, torch.bool, 2)
        if G is None:
            K, G = z.shape[1], y.shape[1]
        if z.shape != (y.shape[0], K) or y.shape != m.shape or y.shape[1] != G:
            raise ValueError('field dimensions disagree')
        if not bool(torch.isfinite(z).all()) or bool((z < 0).any()) or not bool(torch.allclose(z.sum(1), torch.ones(z.shape[0], dtype=z.dtype), atol=1e-10, rtol=0)):
            raise ValueError('features must be finite nonnegative simplex rows')
        if bool(torch.isinf(y).any()) or not bool(torch.isfinite(y[m]).all()) or bool((y[m] < 0).any()):
            raise ValueError('observed counts must be finite nonnegative; infinity forbidden')
        if source not in source_weights:
            raise ValueError('missing original source entry weight')
        weights.append(_scalar('source entry weight', source_weights[source], True))
    return K, G, weights


@torch.no_grad()
def _risk_scale(counts, masks, weights, G, gene_block, control):
    # Direct residual SSE avoids c-num^2/den cancellation. Block memory bounded.
    risk = 0.
    for begin in range(0, G, gene_block):
        _check(control, 'native.risk_scale.block.before')
        end = min(G, begin + gene_block)
        num = torch.zeros(end-begin, dtype=torch.float64)
        den = torch.zeros_like(num)
        for y, m, w in zip(counts, masks, weights):
            mask = m[:, begin:end]
            num += (torch.where(mask, y[:, begin:end], 0.) * w).sum(0)
            den += mask.sum(0) * w
        if bool((den == 0).any()):
            raise ValueError('every reported native gene needs measurements')
        mean = num / den
        for y, m, w in zip(counts, masks, weights):
            risk += w * float(torch.where(m[:, begin:end], y[:, begin:end]-mean, 0.).square().sum())
        _check(control, 'native.risk_scale.block.after')
    if not math.isfinite(risk):
        raise ValueError('nonfinite raw risk arithmetic')
    return max(1., risk)


@torch.no_grad()
def refit_native_head(features, counts, masks, source_ids, source_weights, *,
                      ridge, upper, gene_block=64, initial=None, warm=None,
                      max_sweeps=4096, control=None, raw_risk_scale=None):
    """Return (coefficients[K,G], compact summary) after all original criteria.

    ridge is ORIGINAL native_ridge; effective penalty is ridge/G. Bounds [0,upper].
    Sequences align fields, source_weights are original source-entry weights;
    shared source IDs retain exactly the same supplied weight without renormalizing.
    Missing masked entries may be NaN, observed zero is a real observation.
    initial/warm are mutually exclusive feasible [K,G] CPU64 tensors, never mutated.
    raw_risk_scale, if supplied, must equal original weighted constant-predictor
    SSE max1; it is recomputed and checked, never used to relax thresholds.
    controller has check(phase), stop(status,phase,summary). Any exception propagates.
    A returning stop callback cannot authorize incomplete coefficients.
    """
    _check(control, 'native.head.before')
    ridge = _scalar('ridge', ridge)
    upper = _scalar('upper', upper, True)
    if isinstance(gene_block, bool) or not isinstance(gene_block, int) or gene_block < 1:
        raise ValueError('gene_block must be positive integer')
    if isinstance(max_sweeps, bool) or not isinstance(max_sweeps, int) or not 0 <= max_sweeps <= 4096:
        raise ValueError('max_sweeps must be integer in [0,4096]')
    K, G, weights = _inputs(features, counts, masks, source_ids, source_weights)
    if initial is not None and warm is not None:
        raise ValueError('initial/warm are mutually exclusive')
    incumbent = warm if warm is not None else initial
    if incumbent is not None:
        _tensor('initial/warm', incumbent, torch.float64, 2)
        if incumbent.shape != (K, G) or not bool(torch.isfinite(incumbent).all()) or bool(((incumbent < 0) | (incumbent > upper)).any()):
            raise ValueError('initial/warm must be feasible [K,G]')
    raw_scale = _risk_scale(counts, masks, weights, G, gene_block, control)
    if raw_risk_scale is not None:
        supplied = _scalar('raw_risk_scale', raw_risk_scale, True)
        if supplied < 1 or not math.isclose(supplied, raw_scale, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError('raw_risk_scale differs from original weighted constant-predictor SSE max1')
    lam = ridge / G
    coefficients = torch.zeros(K, G, dtype=torch.float64)
    blocks = []
    for begin in range(0, G, gene_block):
        _check(control, 'native.head.gene.before')
        end = min(G, begin+gene_block)
        B = end-begin
        H = lam * torch.eye(K, dtype=torch.float64).repeat(B, 1, 1)
        rhs = torch.zeros(B, K, dtype=torch.float64)
        constant = torch.zeros(B, dtype=torch.float64)
        observed = torch.zeros(B, dtype=torch.int64)
        for z, y, m, weight in zip(features, counts, masks, weights):
            _check(control, 'native.head.field.before')
            mask = m[:, begin:end]
            values = torch.where(mask, y[:, begin:end], 0.)
            w = mask.double() * weight
            H += torch.einsum('ng,ni,nj->gij', w, z, z)
            rhs += torch.einsum('ng,ni->gi', w*values, z)
            constant += (w*values.square()).sum(0)
            observed += mask.sum(0)
            _check(control, 'native.head.field.after')
        if bool((observed == 0).any()):
            raise ValueError('every reported native gene needs measurements')
        a = coefficients[:, begin:end].T.clone() if incumbent is None else incumbent[:, begin:end].T.clone()
        def quad(x):
            return torch.einsum('gi,gij,gj->g', x, H, x)-2*(rhs*x).sum(1)+constant
        solved, info = torch.linalg.solve_ex(H, rhs[:, :, None], check_errors=False)
        solved = solved.squeeze(-1)
        feasible = (info == 0) & torch.isfinite(solved).all(1) & (solved >= 0).all(1) & (solved <= upper).all(1)
        take = feasible & (quad(solved) <= quad(a))
        a = torch.where(take[:, None], solved, a)
        direct_count = int(take.sum())
        largest = torch.linalg.eigvalsh(H)[:, -1]
        if not bool(torch.isfinite(largest).all()) or bool((largest < 0).any()):
            raise ValueError('invalid quadratic arithmetic')
        alpha = 1 / (2*largest.clamp_min(torch.finfo(torch.float64).tiny))
        probes = []
        next_probe = 4
        sweeps = 0
        accepted_updates = 0
        while True:
            _check(control, 'native.head.certificate.before')
            cert = quadratic_box_certificate(a, H, rhs, constant, 0., upper,
                reference_amplitude=1., observed_entries=observed,
                ridge_lower_bound=torch.full((B,), lam, dtype=torch.float64))
            ps = cert['summary']
            probes.append(sweeps)
            adequate = (float(ps['normalized_sum']) <= 1e-4
                and float(ps['maximum_output_normalized']) <= 1e-3
                and float(ps['numerator_sum']) <= 1e-3*raw_scale*B/G)
            _check(control, 'native.head.certificate.after')
            if adequate or sweeps == max_sweeps:
                break
            target = min(next_probe, max_sweeps)
            while sweeps < target:
                _check(control, 'native.head.sweep.before')
                gradient = 2*(torch.einsum('gij,gj->gi', H, a)-rhs)
                candidate = (a-alpha[:, None]*gradient).clamp(0, upper)
                accept = quad(candidate) <= quad(a)
                accepted_updates += int(accept.sum())
                a = torch.where(accept[:, None], candidate, a)
                sweeps += 1
                _check(control, 'native.head.sweep.after')
            next_probe *= 2
        ratio = cert['guarded_excess_upper_bound']/cert['reference_energy'].clamp_min(torch.finfo(torch.float64).tiny)
        worst = int(ratio.argmax())
        raw_worst = int(cert['guarded_excess_upper_bound'].argmax())
        blocks.append(dict(begin=begin, end=end, outputs=B,
            observed_entries=int(observed.sum()), sweeps=sweeps, certificate_probes=probes,
            direct_candidates_selected=direct_count, accepted_gene_updates=accepted_updates,
            guarded_excess_upper_bound=float(ps['numerator_sum']),
            reference_energy=float(ps['reference_energy_sum']),
            aggregate_normalized=float(ps['normalized_sum']),
            maximum_output_normalized=float(ps['maximum_output_normalized']),
            worst_gene_index=begin+worst, worst_gene_upper_bound=float(cert['guarded_excess_upper_bound'][worst]),
            worst_gene_reference_energy=float(cert['reference_energy'][worst]),
            maximum_raw_upper_bound_gene_index=begin+raw_worst,
            maximum_raw_upper_bound=float(cert['guarded_excess_upper_bound'][raw_worst]),
            block_adequate=adequate))
        coefficients[:, begin:end] = a.T
        _check(control, 'native.head.gene.after')
    U = sum(b['guarded_excess_upper_bound'] for b in blocks)
    E = sum(b['reference_energy'] for b in blocks)
    worst_block = max(blocks, key=lambda b: b['maximum_output_normalized'])
    aggregate = U/max(E, torch.finfo(torch.float64).tiny)
    adequate = aggregate <= 1e-4 and worst_block['maximum_output_normalized'] <= 1e-3 and U <= 1e-3*raw_scale
    summary = dict(outputs=G, observed_entries=sum(b['observed_entries'] for b in blocks),
        guarded_excess_upper_bound=U, reference_energy=E,
        maximum_output_normalized=worst_block['maximum_output_normalized'],
        aggregate_normalized=aggregate, effective_penalty=lam, raw_risk_scale=raw_scale,
        worst_gene_index=worst_block['worst_gene_index'], blocks=blocks,
        worst_blocks=[dict(gene_index=b['worst_gene_index'], ratio=b['maximum_output_normalized']) for b in blocks],
        sweeps=[b['sweeps'] for b in blocks], declared_sweep_cap=max_sweeps,
        total_sweeps=sum(b['sweeps'] for b in blocks),
        certificate_calls=sum(len(b['certificate_probes']) for b in blocks),
        direct_solve_batches=len(blocks), quadratic_gene_sweeps=sum(b['sweeps']*b['outputs'] for b in blocks),
        status='HEAD_ADEQUATE' if adequate else 'HEAD_INCOMPLETE',
        scope='fixed current H-only gamma bounded convex raw-native coefficient solve')
    if not adequate:
        if control is not None:
            control.stop('HEAD_INCOMPLETE', 'native.head', summary)
        raise HeadIncomplete(summary)
    _check(control, 'native.head.after')
    return coefficients, summary


# Adapter spelling for later root-owned Count/G integration; no model import.
adaptive_native_head = refit_native_head
