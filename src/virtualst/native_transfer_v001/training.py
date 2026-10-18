"""Patient-predictive outer learning through the immutable hierarchical solve.

Only permitted fitting cases are accepted. Episode panels and statistical spans
are rebuilt inside their fitting boundary; deployment receives composed B only.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
import time

import torch

from virtualst.fused_native_v001.contracts import validate_cases
from .context import make_context
from .preprocessing import build_boundary, select_panel
from .model import NativeTransferModel
from .solver import solve_hierarchical


_now = time.perf_counter
_LOG_LOW = (math.log(.25), math.log(.25), math.log(.01), math.log(.01))
_LOG_HIGH = (math.log(4.), math.log(4.), math.log(10.), math.log(10.))


@dataclass
class FitResult:
    model: NativeTransferModel | None
    report: dict

    def __iter__(self):
        yield self.model
        yield self.report


class _Expired(RuntimeError):
    pass


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False, ensure_ascii=True).encode()).hexdigest()


def _initial_loadings(gene_ids, *, seed=20261018, device='cpu', costs=None):
    """Whole lexical union hash -> full numerical rank -> positive-diagonal QR."""
    ids = tuple(gene_ids)
    if ids != tuple(sorted(set(ids))) or len(ids) < 4:
        raise ValueError('L initialization needs a lexical unique union of at least four genes')
    values = [struct.unpack('<4i', hashlib.sha256(
        f'native-transfer-L-v001|{seed}|{gene}'.encode()).digest()[:16]) for gene in ids]
    raw = torch.tensor(values, dtype=torch.float64, device=device) / (2 ** 31)
    if costs is not None:
        costs['initialization_svds'] += 1
    singular = torch.linalg.svdvals(raw)
    tolerance = max(raw.shape) * torch.finfo(torch.float64).eps * float(singular[0])
    rank = int((singular > tolerance).sum())
    if rank != 4:
        raise ValueError('deterministic gene hash matrix lacks numerical column rank four')
    if costs is not None:
        costs['initialization_qrs'] += 1
    q, r = torch.linalg.qr(raw, mode='reduced')
    signs = torch.where(torch.diagonal(r) > 0, 1., -1.)
    q = q * signs
    return q.detach(), dict(hash_protocol='native-transfer-L-v001', seed=seed,
        gene_order=list(ids), rank=rank, rank_tolerance=tolerance,
        hash_matrix_singular_values=singular.tolist(), qr_positive_diagonal=True,
        qr_absolute_diagonal=torch.diagonal(r).abs().tolist(),
        restricted_rows_reorthogonalized=False)


def _spectrum(loadings, costs):
    genes, programs = loadings.shape
    costs['geometry_gram_products'] += 1
    gram = loadings.T @ loadings
    if programs:
        costs['geometry_eigendecompositions'] += 1
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0) if programs else loadings.new_empty(0)
    effective = min(genes, programs)
    omega = [1.] * (genes - effective) + ((1 + eigenvalues[-effective:]).tolist() if effective else [])
    covariance = None
    if genes <= 32:
        costs['geometry_covariance_products'] += 1
        covariance = (torch.eye(genes, dtype=loadings.dtype, device=loadings.device) + loadings @ loadings.T).tolist()
    return dict(gene_count=genes, program_columns=programs,
                omega_eigenvalues=omega, spectral_norm=math.sqrt(float(eigenvalues[-1])) if programs else 0.,
                frobenius_norm=float(torch.linalg.vector_norm(loadings)),
                omega_min=min(omega), omega_max=max(omega), gram=gram.tolist(),
                actual_omega=covariance,
                actual_omega_status='materialized_G_owned_le32' if genes <= 32 else 'not_materialized_G_owned_gt32; exact_Gram_and_spectrum_recorded',
                loading_identity=_identity(loadings.tolist()))


def _project(logs, loadings, costs, *, project_loadings=True):
    low = logs.new_tensor(_LOG_LOW)
    high = logs.new_tensor(_LOG_HIGH)
    logs = torch.maximum(low, torch.minimum(high, logs))
    if project_loadings and loadings.shape[1]:
        costs['projection_svds'] += 1
        u, s, vh = torch.linalg.svd(loadings, full_matrices=False)
        loadings = (u * s.clamp_max(2.)) @ vh
    return logs.detach(), loadings.detach()


def _directions(logs, loadings, gradients, *, learn_loadings=True):
    gs, gl = gradients
    sn = float(torch.linalg.vector_norm(gs))
    ln = float(torch.linalg.vector_norm(gl))
    ds = gs / sn if sn >= 1e-12 else torch.zeros_like(gs)
    dl = (max(1., float(torch.linalg.vector_norm(loadings))) * gl / ln
          if learn_loadings and ln >= 1e-12 else torch.zeros_like(gl))
    return ds, dl, dict(log_scalar_gradient_norm=sn, loading_gradient_norm=ln,
                        zero_scalar_block=sn < 1e-12,
                        zero_loading_block=(not learn_loadings or ln < 1e-12))


def _queries(cases, boundary, contexts, gene_lookup, cost):
    queries = []
    indices = [gene_lookup[gene] for gene in boundary.gene_ids]
    for case in cases:
        mass, between, within = boundary.preprocessor.query_components(case, contexts[case.case_id], cost=cost)
        index = torch.tensor(indices, dtype=torch.int64, device=case.features.device)
        y = case.targets.index_select(1, index).to(dtype=torch.float64).detach()
        observed = case.observed.index_select(1, index).detach()
        if not bool(observed.any()):
            raise ValueError('outer query has no observed entries on its S-only panel')
        queries.append(dict(case_id=case.case_id, patient_id=case.patient_id,
                            mass=mass, between=between, within=within,
                            y=y, observed=observed))
    return queries


def _prediction_risks(query, coefficients, q, scalars, costs=None):
    if costs is not None:
        costs['native_risk_evaluations'] += 1
    x = torch.cat((query['mass'][:, None], scalars[0] * query['between'],
                   scalars[1] * query['within']), dim=1)
    signed = query['mass'][:, None] * q + x @ coefficients
    projected = torch.relu(signed)  # PyTorch ReLU's derivative is zero at exactly zero.
    mask = query['observed']
    y = query['y'][mask]
    risk = (projected[mask] - y).square().mean()
    signed_risk = (signed[mask] - y).square().mean()
    return risk, dict(case_id=query['case_id'], patient_id=query['patient_id'],
        projected_raw_mse=float(risk.detach()), signed_raw_mse=float(signed_risk.detach()),
        q_only_raw_mse=float((torch.relu(query['mass'][:, None] * q)[mask] - y).square().mean()),
        rectified_fraction=float((signed <= 0).double().mean()), observed_entries=int(mask.sum()))


def _work(boundary, programs):
    n, genes = boundary.targets.shape
    k = 1 + boundary.preprocessor.between_basis.shape[1] + boundary.preprocessor.within_basis.shape[1]
    p = boundary.nuisance.shape[1]
    d = k + p
    return float(genes * (d ** 3 + n*d*d + d*d*k + k*k*programs*programs) + (k*programs) ** 3)


def _new_costs():
    keys = ('wrapper_fit_calls', 'context_calls', 'support_aggregation_calls', 'panel_calls',
        'boundary_calls', 'preprocessing_calls', 'preprocessing_svd_calls',
        'core_solve_calls', 'core_solve_returns', 'core_solve_failures',
        'local_cholesky_factorizations_completed', 'shared_cholesky_factorizations_completed',
        'objective_evaluations', 'gradient_evaluations', 'autograd_backward_calls',
        'trial_evaluations', 'projection_svds', 'accepted_proposals', 'rejected_proposals',
        'expired_proposals', 'expired_objectives', 'expired_final_heads',
        'final_head_calls', 'final_compositions', 'model_constructions',
        'initialization_svds', 'initialization_qrs', 'geometry_eigendecompositions',
        'native_risk_evaluations', 'geometry_gram_products', 'geometry_covariance_products')
    return dict.fromkeys(keys, 0)


def fit_model(cases, all_gene_ids, *, mode='meta', panel_size=128, context_size=16,
              max_steps=20, seconds=60., seed=20261018, geometry='learned',
              final_reserve_seconds=2.0):
    """Fit meta/ERM/ridge within one complete, deadline-checked theta transaction.

    ``fixed_qr`` and ``identity`` are explicit constructed mechanism controls;
    neither is selected using data. The normal meta/ERM default is ``learned``.
    An explicit reserve can be frozen from a prior constructed final-shape
    measurement. During this invocation observed core wall times can only raise
    that reserve, scaled by the declared final/observed algebra-work ratio.
    """
    began = _now()
    if mode not in ('meta', 'erm', 'ridge') or geometry not in ('learned', 'fixed_qr', 'identity'):
        raise ValueError('invalid mode or geometry')
    if type(max_steps) is not int or not 0 <= max_steps <= 20:
        raise ValueError('max_steps must be an integer in [0,20]')
    if type(seed) is not int or type(panel_size) is not int or panel_size < 1:
        raise ValueError('integer seed and positive panel_size required')
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(final_reserve_seconds) or final_reserve_seconds < 0:
        raise ValueError('positive finite seconds and nonnegative final reserve required')
    cases = validate_cases(cases, require_truth=True)
    if len({case.patient_id for case in cases}) != len(cases):
        raise ValueError('one case per patient required; multi-case weighting extension unavailable')
    if mode != 'ridge' and len(cases) < 2:
        raise ValueError('meta/ERM panel nesting requires at least two patients')
    if any(case.n_supports != context_size for case in cases):
        raise ValueError('fitting support inventory must equal fixed context_size')
    genes = tuple(all_gene_ids)
    if not genes or len(set(genes)) != len(genes) or any(not isinstance(g, str) or not g for g in genes):
        raise ValueError('full permitted all_gene_ids must be unique nonempty strings')
    if any(case.targets.shape[1] != len(genes) for case in cases):
        raise ValueError('full permitted assay arrays must align with all_gene_ids')
    if mode == 'ridge':
        geometry = 'identity'
    deadline = began + seconds
    costs = _new_costs()
    costs['wrapper_fit_calls'] = 1
    records, trace, failures = [], [], []
    report = dict(schema='virtualst.native_transfer.fit.v001', status='NO_COMPLETE_PREDICTOR',
        mode=mode, geometry=geometry, seed=seed,
        training_case_ids=[c.case_id for c in cases], training_patient_ids=[c.patient_id for c in cases],
        panel_size=panel_size, context_size=context_size, max_steps=max_steps, seconds=seconds,
        scalar_bounds=dict(beta=[.25, 4.], ridge=[.01, 10.], nuisance_ridge=[.01, 10.]),
        loading_spectral_bound=2., eta=.1, halving_trials=6, armijo=1e-4,
        final_reserve_seconds_requested=final_reserve_seconds,
        all_fitting_gene_ids=list(genes), all_fitting_gene_union_identity=_identity(list(genes)),
        costs=costs, core_solve_records=records, optimization_trace=trace, failures=failures,
        contexts=[], episode_panels=[], boundaries=[],
        final_head_complete=False, final_predictor_complete=False,
        deployment_nuisance=False, backbone_adapted=False,
        output_units='expected_observed_native_count',
        partial_failed_core_factorization_counts='unknown; each failed call is retained separately',
        autograd_backward_kernel_solve_counts=None,
        autograd_backward_kernel_solve_count_status='not instrumented; backward invocations counted, forward factorizations exact',
        cost_units=dict(wrapper_fit_calls='one public fit_model invocation',
            context_calls='one fixed H-only context construction',
            panel_calls='one full-assay S/T-only panel ranking',
            boundary_calls='one complete panel/preprocessor/q/nuisance boundary build',
            preprocessing_calls='one fitting-only two-branch H span construction',
            core_solve_calls='one immutable solve_hierarchical invocation including failure/expiry',
            core_solve_returns='one successfully returned immutable solve_hierarchical result, including later expiry',
            core_solve_failures='one immutable core call raising before result; partial primitive work unknown',
            local_cholesky_factorizations_completed='one returned gene-local SPD factor per selected gene',
            shared_cholesky_factorizations_completed='one returned kr-by-kr factor when r>0',
            preprocessing_svd_calls='one thin SVD per between/within branch',
            projection_svds='one whole-union spectral-ball thin SVD per attempted loading projection',
            initialization_svds='one whole-union hash-matrix rank SVD',
            initialization_qrs='one whole-union thin QR',
            geometry_eigendecompositions='one actual r-by-r Gram eigendecomposition per nonempty-r spectrum',
            geometry_gram_products='one r-by-r loading Gram multiplication per reported geometry',
            geometry_covariance_products='one actual G-by-G I+LL-transpose multiplication for G<=32',
            native_risk_evaluations='one native projected/signed/q-only patient risk computation',
            support_aggregation_calls='one exact support-vector/mass pooling operation',
            objective_evaluations='one started complete all-episode or all-T objective, including expiry',
            gradient_evaluations='one requested complete objective autograd gradient',
            autograd_backward_calls='one actual torch.autograd.grad invocation through all completed inner solves',
            trial_evaluations='one actual projected Armijo candidate; up to six per iteration',
            accepted_proposals='one fully objective/clock-verified atomic theta commit',
            rejected_proposals='one started trial rejected for direction/Armijo/numerical failure',
            expired_proposals='one started trial expiring before atomic theta commit',
            expired_objectives='one started objective expiring before full clock verification',
            expired_final_heads='one final all-T head/composition/model transaction expiring before predictor verification',
            final_head_calls='one final all-T solve attempt; no initialization calibration fit',
            final_compositions='one completed B/q-to-predictor composition transaction entered after a returned final head',
            model_constructions='one composed prediction-state constructor call',
            elapsed_seconds='wall perf_counter including preparation, reporting and failed/expired work'))
    state = dict(logs=None, loadings=None)
    measured_reserve = 0.
    final_boundary = None

    def check(reserve=False):
        if _now() >= deadline - (max(final_reserve_seconds, measured_reserve) if reserve else 0.):
            raise _Expired('outer deadline including final-head reserve' if reserve else 'fit deadline')

    def finish(model, reason):
        report['termination_reason'] = reason
        report['elapsed_seconds'] = _now() - began
        report['deadline_met'] = report['elapsed_seconds'] < seconds
        report['final_reserve_seconds_effective'] = max(final_reserve_seconds, measured_reserve)
        report['measured_core_reserve_seconds'] = measured_reserve
        report['reserve_basis'] = 'max(explicit prospective final-shape reserve, 2*observed core wall time*final/observed declared algebra-work ratio)'
        report['accepted_updates'] = costs['accepted_proposals']
        if state['logs'] is not None:
            report['final_log_scalars'] = state['logs'].tolist()
            report['final_scalars'] = dict(zip(('beta_between','beta_within','ridge','nuisance_ridge'),
                                              state['logs'].exp().tolist()))
            report['final_theta_identity'] = _identity(dict(logs=state['logs'].tolist(), loadings=state['loadings'].tolist()))
        return FitResult(model, report)

    def solve(boundary, logs, loadings, phase, reserve):
        nonlocal measured_reserve
        check(reserve)
        costs['core_solve_calls'] += 1
        entry = dict(phase=phase, boundary_case_ids=list(boundary.case_ids),
                     panel_identity=boundary.panel_metadata['identity'],
                     local_factorizations_completed=None, shared_factorizations_completed=None)
        started = _now()
        try:
            scalars = logs.exp()
            x = boundary.design(scalars[0], scalars[1])
            idx = torch.tensor([owned_lookup[g] for g in boundary.gene_ids], dtype=torch.int64, device=x.device)
            selected = loadings.index_select(0, idx)
            result = solve_hierarchical(x, boundary.targets, boundary.weights, selected,
                None if mode == 'ridge' else boundary.nuisance,
                ridge=scalars[2], nuisance_ridge=scalars[3])
            costs['core_solve_returns'] += 1
            costs['local_cholesky_factorizations_completed'] += result.report['local_factorizations']
            costs['shared_cholesky_factorizations_completed'] += result.report['shared_factorizations']
            entry.update(status='RETURNED', report=result.report,
                local_factorizations_completed=result.report['local_factorizations'],
                shared_factorizations_completed=result.report['shared_factorizations'])
        except Exception as exc:
            costs['core_solve_failures'] += 1
            entry.update(status='FAILED_PARTIAL_COUNTS_UNKNOWN', exception_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            entry['wall_seconds'] = _now() - started
            records.append(entry)
        ratio = _work(final_boundary, loadings.shape[1]) / _work(boundary, loadings.shape[1])
        measured_reserve = max(measured_reserve, 2. * entry['wall_seconds'] * max(1., ratio))
        entry['final_algebra_work_ratio'] = ratio
        check(reserve)
        return result

    try:
        check()
        contexts = {}
        for case in cases:
            check()
            contexts[case.case_id] = make_context(case, context_size=context_size, seed=seed, cost=costs)
            report['contexts'].append(contexts[case.case_id].metadata())
            check()
        final_boundary = build_boundary(cases, genes, contexts, panel_size=panel_size, cost=costs)
        report['final_panel'] = final_boundary.panel_metadata
        report['boundaries'].append(final_boundary.report)
        check()
        panels, episodes = [], []
        if mode != 'ridge':
            for query in cases:
                check()
                support = tuple(case for case in cases if case.patient_id != query.patient_id)
                if mode == 'meta':
                    boundary = build_boundary(support, genes, contexts, panel_size=panel_size, cost=costs)
                    panel, metadata = boundary.gene_ids, boundary.panel_metadata
                    report['boundaries'].append(boundary.report)
                    queries = _queries((query,), boundary, contexts, {g:i for i,g in enumerate(genes)}, costs)
                    episodes.append((boundary, queries))
                else:
                    panel, metadata = select_panel(support, genes, panel_size=panel_size, cost=costs)
                panels.extend(panel)
                report['episode_panels'].append(dict(query_case_id=query.case_id,
                    query_patient_id=query.patient_id, training_case_ids=[c.case_id for c in support],
                    training_patient_ids=[c.patient_id for c in support], panel_metadata=metadata,
                    preprocessing_fitted=(mode == 'meta')))
                check()
        owned = tuple(sorted(set(panels) | set(final_boundary.gene_ids)))
        owned_lookup = {g:i for i,g in enumerate(owned)}
        report['owned_gene_ids'] = list(owned)
        report['owned_gene_union_identity'] = _identity(list(owned))
        if geometry == 'identity':
            initial = final_boundary.q.new_empty((len(owned), 0))
            report['initialization'] = dict(protocol='identity', rank=0, restricted_rows_reorthogonalized=False)
        else:
            initial, report['initialization'] = _initial_loadings(owned, seed=seed,
                device=final_boundary.q.device, costs=costs)
        logs = final_boundary.q.new_zeros(4)
        loadings = initial.clone()
        state.update(logs=logs, loadings=loadings)
        report['initial_geometry'] = _spectrum(initial, costs)
        report['initial_theta_identity'] = _identity(dict(logs=logs.tolist(), loadings=loadings.tolist()))
        report['initial_episode_geometry'] = []
        for episode in report['episode_panels']:
            rows = [owned_lookup[g] for g in episode['panel_metadata']['gene_ids']]
            report['initial_episode_geometry'].append(dict(panel_identity=episode['panel_metadata']['identity'],
                **_spectrum(initial[rows], costs)))
        final_queries = _queries(cases, final_boundary, contexts, {g:i for i,g in enumerate(genes)}, costs)
        scale = max(1., sum(float(query['y'][query['observed']].square().mean()) for query in final_queries) / len(cases))
        report['outer_supervised_scale_squared'] = scale
        report['outer_scale_scope'] = 'T-only final-panel observed Y squared; outer normalization only'
        if mode == 'erm':
            episodes = [(final_boundary, final_queries)]
        report['preparation_elapsed_seconds'] = _now() - began
        check()

        def evaluate(s, l, phase):
            check(True)
            costs['objective_evaluations'] += 1
            began_eval = _now()
            risks, diagnostics = [], []
            try:
                for boundary, queries in episodes:
                    check(True)
                    result = solve(boundary, s, l, phase, True)
                    for query in queries:
                        risk, diagnostic = _prediction_risks(query, result.coefficients, boundary.q, s.exp(), costs)
                        risks.append(risk)
                        diagnostics.append(diagnostic)
                    check(True)
                raw = torch.stack(risks).mean()
                regularizer = s.square().mean() + (l-initial).square().sum() / max(1, initial.numel())
                value = raw / scale + 1e-3 * regularizer
                if not bool(torch.isfinite(value)):
                    raise FloatingPointError('nonfinite complete outer objective')
                check(True)
                return value, dict(objective=float(value.detach()), raw_projected_risk=float(raw.detach()),
                    raw_signed_risk=sum(d['signed_raw_mse'] for d in diagnostics)/len(diagnostics),
                    regularizer=float(regularizer.detach()), queries=diagnostics,
                    elapsed_seconds=_now()-began_eval)
            except _Expired:
                costs['expired_objectives'] += 1
                raise

        termination = 'RIDGE_NO_OUTER' if mode == 'ridge' else 'MAX_STEPS'
        if mode != 'ridge':
            for iteration in range(max_steps):
                try:
                    check(True)
                    s = logs.detach().requires_grad_(True)
                    l = loadings.detach().requires_grad_(True)
                    costs['gradient_evaluations'] += 1
                    value, current = evaluate(s, l, 'outer_gradient')
                    check(True)
                    costs['autograd_backward_calls'] += 1
                    gradients = torch.autograd.grad(value, (s, l))
                    check(True)
                    if not all(bool(torch.isfinite(g).all()) for g in gradients):
                        raise FloatingPointError('nonfinite complete outer gradient')
                    ds, dl, norms = _directions(logs, loadings, gradients, learn_loadings=geometry == 'learned')
                    update = dict(iteration=iteration, theta_before_identity=_identity(dict(logs=logs.tolist(), loadings=loadings.tolist())),
                                  incumbent=current, **norms, trials=[])
                    trace.append(update)
                    report['latest_verified_objective'] = current
                    if norms['zero_scalar_block'] and norms['zero_loading_block']:
                        termination = 'ZERO_GRADIENT_BLOCKS'
                        break
                    accepted = False
                    for trial in range(6):
                        check(True)
                        costs['trial_evaluations'] += 1
                        eta = .1 * (2. ** -trial)
                        proposal = dict(trial=trial, eta=eta, status='STARTED')
                        update['trials'].append(proposal)
                        proposed_s = logs - eta * ds
                        proposed_l = loadings - eta * dl
                        candidate_s, candidate_l = _project(proposed_s, proposed_l, costs,
                            project_loadings=geometry == 'learned')
                        check(True)
                        delta_s, delta_l = logs-candidate_s, loadings-candidate_l
                        directional = float((gradients[0]*delta_s).sum() + (gradients[1]*delta_l).sum())
                        proposal.update(directional=directional,
                            scalar_displacement=float(torch.linalg.vector_norm(delta_s)),
                            loading_displacement=float(torch.linalg.vector_norm(delta_l)),
                            proposed_scalar_displacement=float(torch.linalg.vector_norm(eta*ds)),
                            proposed_loading_displacement=float(torch.linalg.vector_norm(eta*dl)))
                        if directional <= 0.:
                            proposal['status'] = 'ZERO_PROJECTED_DIRECTION'
                            costs['rejected_proposals'] += 1
                            termination = 'ZERO_PROJECTED_DIRECTION'
                            break
                        try:
                            with torch.no_grad():
                                candidate_value, candidate = evaluate(candidate_s, candidate_l, 'armijo_trial')
                            check(True)
                            proposal['candidate'] = candidate
                            threshold = float(value.detach()) - 1e-4 * directional
                            proposal['armijo_threshold'] = threshold
                            if float(candidate_value) <= threshold:
                                # Last clock read before the only atomic theta replacement.
                                check(True)
                                logs, loadings = candidate_s, candidate_l
                                state.update(logs=logs, loadings=loadings)
                                costs['accepted_proposals'] += 1
                                proposal['status'] = 'ACCEPTED'
                                report['latest_verified_objective'] = candidate
                                accepted = True
                                break
                            proposal['status'] = 'REJECTED_ARMIJO'
                            costs['rejected_proposals'] += 1
                        except _Expired:
                            proposal['status'] = 'EXPIRED_NO_COMMIT'
                            costs['expired_proposals'] += 1
                            raise
                        except (RuntimeError, FloatingPointError) as exc:
                            proposal.update(status='FAILED_NO_COMMIT', error=str(exc), exception_type=type(exc).__name__)
                            costs['rejected_proposals'] += 1
                            failures.append(dict(phase='trial', exception_type=type(exc).__name__, error=str(exc)))
                    if not accepted:
                        if termination != 'ZERO_PROJECTED_DIRECTION':
                            termination = 'EXHAUSTED_ARMIJO_TRIALS'
                        break
                except _Expired:
                    if trace and trace[-1]['iteration'] == iteration and trace[-1]['trials']:
                        pending = trace[-1]['trials'][-1]
                        if pending.get('status') == 'STARTED':
                            pending['status'] = 'EXPIRED_NO_COMMIT'
                            costs['expired_proposals'] += 1
                    termination = 'OUTER_DEADLINE_RESERVED_FINAL'
                    break
                except (RuntimeError, FloatingPointError) as exc:
                    if trace and trace[-1]['iteration'] == iteration and trace[-1]['trials']:
                        pending = trace[-1]['trials'][-1]
                        if pending.get('status') == 'STARTED':
                            pending.update(status='FAILED_NO_COMMIT', exception_type=type(exc).__name__, error=str(exc))
                            costs['rejected_proposals'] += 1
                    failures.append(dict(phase='outer_gradient', exception_type=type(exc).__name__, error=str(exc)))
                    termination = 'OUTER_NUMERICAL_FAILURE'
                    break
        check()
        report['final_geometry'] = _spectrum(loadings, costs)
        report['final_episode_geometry'] = []
        for episode in report['episode_panels']:
            check()
            rows = [owned_lookup[g] for g in episode['panel_metadata']['gene_ids']]
            report['final_episode_geometry'].append(dict(panel_identity=episode['panel_metadata']['identity'],
                **_spectrum(loadings[rows], costs)))
        report['final_panel_geometry'] = _spectrum(loadings[[owned_lookup[g] for g in final_boundary.gene_ids]], costs)
        check()
        report['loading_movement_from_initial'] = float(torch.linalg.vector_norm(loadings-initial))
        report['scalar_movement_from_initial'] = float(torch.linalg.vector_norm(logs))
        report['final_head_theta_identity'] = _identity(dict(logs=logs.tolist(), loadings=loadings.tolist()))
        costs['final_head_calls'] += 1
        with torch.no_grad():
            result = solve(final_boundary, logs, loadings, 'final_all_T_head', False)
            check()
            costs['final_compositions'] += 1
            beta = logs.exp()
            diagnostics = [_prediction_risks(query, result.coefficients, final_boundary.q, beta, costs)[1] for query in final_queries]
            report['final_training_diagnostics'] = diagnostics
            report['final_head'] = result.report
            report['final_head_complete'] = True
            check()
            costs['model_constructions'] += 1
            model = NativeTransferModel(final_boundary.preprocessor, final_boundary.gene_ids,
                final_boundary.q, result.coefficients, beta_between=float(beta[0]), beta_within=float(beta[1]),
                mode=mode, training_metadata=dict(status='COMPLETE', mode=mode, geometry=geometry,
                    panel_metadata=final_boundary.panel_metadata,
                    training_case_ids=report['training_case_ids'], training_patient_ids=report['training_patient_ids'],
                    context_identities=[c['identity'] for c in report['contexts']],
                    owned_gene_union_identity=report['owned_gene_union_identity'],
                    final_head_theta_identity=report['final_head_theta_identity']))
            check()
        report['final_predictor_complete'] = True
        report['status'] = 'COMPLETE'
        return finish(model, termination)
    except _Expired as exc:
        if costs['final_head_calls']:
            costs['expired_final_heads'] += 1
        failures.append(dict(phase='fit', exception_type=type(exc).__name__, error=str(exc)))
        return finish(None, 'NO_COMPLETE_PREDICTOR_DEADLINE')
    except (RuntimeError, FloatingPointError) as exc:
        failures.append(dict(phase='fit', exception_type=type(exc).__name__, error=str(exc)))
        return finish(None, 'NO_COMPLETE_PREDICTOR_NUMERICAL_FAILURE')
