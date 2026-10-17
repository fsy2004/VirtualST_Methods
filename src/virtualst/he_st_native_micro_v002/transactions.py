"""Budgeted v002 acceptance envelopes around unchanged v001 mathematics.

The ten-second audit/export reserve is inside the caller's deadline.  Parameter
snapshots are selected-state only: a corrupt live prefix cannot be repaired by
rolling them back and must be replaced from a trusted base by the caller.
"""
from copy import deepcopy
import hashlib
import math

import numpy as np
import torch

from virtualst.he_st_native_execution_v001.contracts import canonical, digest
from virtualst.he_st_native_learner_v001.contracts import BudgetExceeded, charge
from virtualst.he_st_native_learner_v001.streaming import collect, objective, penalty, two_pass_gradients
from virtualst.he_st_native_learner_v001.training import (
    StepOutcome, _apply_head, _head_state, _numeric_budget, _record_numeric, _status,
    references,
)


AUDIT_RESERVE_SECONDS = 10.
FUSION_RATE, LATE_RATE = .001, .00001
COMMIT_SCHEMA = 'virtualst.native_micro_verified_commit.v002'


class _WorkBudget:
    """A shorter deadline with the original primitive counters and limits."""
    def __init__(self, original):
        self.original = original
        self.seconds = original.seconds - AUDIT_RESERVE_SECONDS

    def __getattr__(self, name):
        return getattr(self.original, name)

    def check(self, bytes_used=None):
        self.original.check(bytes_used)
        if self.clock() - self.started >= self.seconds:
            raise BudgetExceeded('TIME_LIMIT', 'v002 audit/export reserve reached')

    def consume(self, key, amount=1):
        self.check()
        self.original.consume(key, amount)


class _CommitFailure(RuntimeError):
    def __init__(self, status, phase, error):
        self.status, self.phase = status, phase
        super().__init__(phase + ': ' + str(error))


def selected_arrays_digest(arrays):
    """Canonical selected archive digest without constructing a torch model."""
    if not isinstance(arrays, dict) or not arrays:
        raise ValueError('A nonempty named selected array dictionary is required')
    if any(not isinstance(name, str) or not isinstance(array, np.ndarray) for name, array in arrays.items()):
        raise ValueError('Selected state requires named numpy arrays')
    result = hashlib.sha256(b'virtualst.native_micro_selected_state.v002')
    for name, array in sorted(arrays.items()):
        if array.dtype.kind != 'f' or array.dtype.itemsize not in (4, 8) or not np.isfinite(array).all():
            raise ValueError('Selected state requires finite float32/float64 tensors')
        result.update(canonical([name, array.dtype.name, list(array.shape)]))
        result.update(np.asarray(array, dtype=array.dtype.newbyteorder('<'), order='C').tobytes(order='C'))
    return result.hexdigest()


def selected_state_digest(learner):
    """Canonical selected tensor digest, independent of deployment metadata."""
    arrays = {}
    for name, value in learner.selected_state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise ValueError('Selected state requires named tensors')
        arrays[name] = value.detach().cpu().numpy()
    return selected_arrays_digest(arrays)


def _commit(learner, kind, step, budget, ledger, callback):
    """No candidate is accepted until fence, digest and callback all finish."""
    budget.check()
    try:
        fence = learner.encoder.commit_fence(kind, budget=budget, ledger=ledger)
        budget.check()
        fields = {'schema', 'fence_id', 'kind', 'epoch', 'verified', 'frozen_prefix_sha256',
                  'source_identity_sha256', 'input_identity_sha256', 'cache_identity_sha256'}
        if (not isinstance(fence, dict) or set(fence) != fields
                or fence['schema'] != 'virtualst.native_micro_fence.v002' or fence['kind'] != kind
                or fence['verified'] is not True or type(fence['epoch']) is not int or fence['epoch'] < 0
                or any(not isinstance(fence[key], str) or len(fence[key]) != 64
                       or any(c not in '0123456789abcdef' for c in fence[key])
                       for key in fields if key.endswith('_sha256') or key == 'fence_id')
                or fence['fence_id'] != digest({key: val for key, val in fence.items() if key != 'fence_id'})):
            raise ValueError('Invalid completed v002 commit fence')
    except BaseException as exc:
        if isinstance(exc, BudgetExceeded):
            raise
        raise _CommitFailure(getattr(exc, 'status', 'COMMIT_FENCE_FAILED'), 'commit_fence', exc) from exc
    began = budget.clock()
    charge(ledger, 'verified_commit_selected_hash_calls')
    try:
        selected_digest = selected_state_digest(learner)
    finally:
        charge(ledger, 'verified_commit_selected_hash_seconds', budget.clock() - began)
    commit = {'schema': COMMIT_SCHEMA, 'kind': kind, 'step': step,
              'verified': True, 'selected_state_sha256': selected_digest, 'fence': fence}
    budget.check()
    commit['commit_id'] = digest(commit)
    if callback is not None:
        charge(ledger, 'commit_callback_attempts')
        prepared = None
        try:
            # A None result preserves the ordinary callback API. An exporter
            # can instead stage immutable files and return publish()/rollback()
            # so even a deadline crossed during publication is reversible.
            prepared = callback(learner, deepcopy(commit), budget, ledger)
            budget.check()
            if prepared is not None:
                if not callable(getattr(prepared, 'publish', None)) or not callable(getattr(prepared, 'rollback', None)):
                    raise TypeError('Prepared commit callback result requires publish() and rollback()')
                charge(ledger, 'commit_publication_attempts')
                prepared.publish()
                budget.check()
                charge(ledger, 'commit_publications_completed')
        except BaseException as exc:
            if prepared is not None and callable(getattr(prepared, 'rollback', None)):
                charge(ledger, 'commit_publication_rollbacks_attempted')
                try:
                    # Metadata-only cleanup remains charged wall time, even
                    # when the original deadline has already been crossed.
                    prepared.rollback()
                    charge(ledger, 'commit_publication_rollbacks_completed')
                except BaseException as rollback_error:
                    charge(ledger, 'commit_publication_rollbacks_failed')
                    exc.add_note('Prepared publication rollback failed: ' + str(rollback_error))
            if isinstance(exc, BudgetExceeded):
                raise
            raise _CommitFailure(getattr(exc, 'status', 'COMMIT_CALLBACK_FAILED'), 'commit_callback', exc) from exc
        charge(ledger, 'commit_callbacks_completed')
    return commit


def _diagnostics():
    return {'verified_commits': [], 'candidate_status': 'REJECTED',
            'audit_reserve_seconds': int(AUDIT_RESERVE_SECONDS),
            'executed_bp_updates': 0, 'committed_bp_updates': 0,
            'committed_head_updates': 0, 'committed_image_updates': 0,
            'rollback_scope': 'selected tensors only; frozen prefix is never restored'}


def _failure_diagnostics(diagnostics, exc):
    diagnostics['candidate_status'] = 'UNVERIFIED_CAP' if _status(exc) == 'TIME_LIMIT' else 'REJECTED'
    diagnostics['error_type'] = type(exc).__name__
    diagnostics['error_status'] = _status(exc)
    diagnostics['error_reason'] = str(exc)
    if isinstance(exc, _CommitFailure):
        diagnostics['error_phase'] = exc.phase


def _step_index(value):
    if type(value) is not int or value < 1:
        raise ValueError('Transaction step_index must be a positive integer')


def bp_step(learner, batch, *, budget, optimizer, caches=None, ledger=None,
            kappa=2., beta=.01, image_ridge=0., head_ridge=0., references=None,
            gene_chunk=32, commit_callback=None, step_index=1):
    """One shared BP update; failed global verification restores Adam state too.

    commit_callback(learner, commit, original_budget, ledger) may return None,
    or a staged publication object with no-argument publish() and rollback().
    Its rollback must be metadata-only and safe after a deadline is exhausted.
    """
    _step_index(step_index)
    ledger = {} if ledger is None else ledger
    history, diagnostics = [], _diagnostics()
    work = _WorkBudget(budget)
    try:
        work.check()
    except BudgetExceeded as exc:
        _failure_diagnostics(diagnostics, exc)
        diagnostics['state'] = 'unmodified; no snapshot, optimizer or model work started'
        return StepOutcome(exc.status, False, False, None,
            [{'stage': 'entry', 'status': exc.status, 'accepted': False}], ledger, diagnostics, caches)
    before, optimizer_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
    value = None
    try:
        work.check()
        work.consume('outer')
        learner.encoder.bind_batch(batch, budget=work, ledger=ledger)
        gradients = two_pass_gradients(learner, batch, budget=work, caches=caches,
            ledger=ledger, kappa=kappa, beta=beta, image_ridge=image_ridge,
            head_ridge=head_ridge, references=references, gene_chunk=gene_chunk)
        caches = gradients['caches']
        value = gradients['objective']
        work.consume('updates')
        charge(ledger, 'optimizer_step_attempts')
        optimizer.step()
        charge(ledger, 'optimizer_steps')
        charge(ledger, 'executed_bp_updates')
        diagnostics['executed_bp_updates'] = 1
        fresh = collect(learner, batch, caches, budget=work, ledger=ledger, gene_chunk=gene_chunk)
        new_value = float(objective(learner, batch, fresh, kappa=kappa, beta=beta,
            references=references, image_ridge=image_ridge, head_ridge=head_ridge, budget=work, ledger=ledger))
        work.check()
        commit = _commit(learner, 'BP_VERIFIED', step_index, budget, ledger, commit_callback)
        diagnostics['verified_commits'].append(commit)
        diagnostics.update(candidate_status='VERIFIED', committed_bp_updates=1,
            gradient_point='pre_update', gradient_norms=gradients['gradient_norms'],
            fresh_objective_point='post_update', monotone_claim=False)
        charge(ledger, 'committed_bp_updates')
        history.append({'stage': 'shared_BP', 'status': 'COMPLETE_UPDATE', 'accepted': True,
                        'global_optimizer_steps': 1, 'all_examples_complete_before_update': True,
                        'commit_id': commit['commit_id']})
        return StepOutcome('COMPLETE_UPDATE', False, True, new_value, history, ledger,
                           diagnostics, caches, fresh)
    except BaseException as exc:
        learner.load_selected_state_dict(before)
        optimizer.load_state_dict(optimizer_before)
        learner.zero_grad(set_to_none=True)
        charge(ledger, 'rolled_back_BP_transactions')
        _failure_diagnostics(diagnostics, exc)
        diagnostics['state'] = 'entry selected tensors and optimizer restored; frozen prefix unchanged by rollback'
        history.append({'stage': 'shared_BP', 'status': _status(exc), 'accepted': False,
                        'error_type': type(exc).__name__, 'reason': str(exc)})
        if _status(exc) == 'IMPLEMENTATION_ERROR':
            raise
        return StepOutcome(_status(exc), False, False, value, history, ledger, diagnostics, caches)


def _block_rate(name):
    if name.startswith('fusion.'):
        return FUSION_RATE, 'fusion'
    if name.startswith(('backbone.blocks.11.', 'backbone.norm.')):
        return LATE_RATE, 'late'
    raise ValueError('Unrecognized selected image block: ' + name)


def _install_trial(image_params, original_phi, gradients, rates, step):
    """Restore original FP32 values, install candidate, then measure FP64 delta."""
    slope = displacement = 0.
    blocks = {'fusion': 0., 'late': 0.}
    finite = True
    with torch.no_grad():
        for name, parameter in image_params:
            if parameter.dtype != torch.float32:
                raise ValueError('Selected image trial parameters must remain FP32')
            parameter.copy_(original_phi[name])
            parameter.add_(gradients[name], alpha=-step * rates[name][0])
            installed64 = parameter.detach().to(device='cpu', dtype=torch.float64)
            old64 = original_phi[name].detach().to(device='cpu', dtype=torch.float64)
            delta = installed64 - old64
            gradient64 = gradients[name].detach().to(device='cpu', dtype=torch.float64)
            finite = finite and bool(torch.isfinite(delta).all()) and bool(torch.isfinite(installed64).all())
            norm = float(delta.square().sum())
            displacement += norm
            blocks[rates[name][1]] += norm
            slope += float((gradient64 * delta).sum())
    return slope, displacement, blocks, finite and math.isfinite(slope) and math.isfinite(displacement)


def observed_step(learner, batch, *, budget, solver_budget, solver_api=None,
                  caches=None, ledger=None, references=None, kappa=2., beta=.01,
                  image_ridge=0., head_ridge=0., gene_chunk=32,
                  initial_image_step=1., image_backtrack=.5, image_armijo=1e-4,
                  max_image_trials=4, loss_atol=1e-10, loss_rtol=1e-12,
                  commit_callback=None, step_index=1):
    """Independently verified numeric head, then fixed block-metric FP32 image."""
    _step_index(step_index)
    if (not math.isfinite(initial_image_step) or initial_image_step <= 0 or not 0 < image_backtrack < 1
            or not 0 < image_armijo < 1 or type(max_image_trials) is not int or max_image_trials < 0
            or any(not math.isfinite(x) or x < 0 for x in (image_ridge, head_ridge, loss_atol, loss_rtol))):
        raise ValueError('Finite prospective image line-search/penalty options required')
    ledger = {} if ledger is None else ledger
    history, diagnostics = [], _diagnostics()
    work = _WorkBudget(budget)
    try:
        work.check()
    except BudgetExceeded as exc:
        _failure_diagnostics(diagnostics, exc)
        diagnostics['fresh_joint_diagnostics'] = 'UNAVAILABLE_ENTRY_BUDGET_EXPIRED'
        return StepOutcome(exc.status, False, False, None,
            [{'stage': 'entry', 'status': exc.status, 'accepted': False}], ledger, diagnostics, caches)
    if solver_api is None:
        import virtualst.he_st_native_solver_v001 as solver_api
    if learner.arm != 'profile':
        raise ValueError('Use strong MIL ordinary BP separately')
    if head_ridge and references is None:
        raise ValueError('Original head ridge reference must be explicit')
    image_params = list(learner.encoder.selected_named_parameters())
    accepted_phi = {name: p.detach().clone() for name, p in image_params}
    accepted_q = _head_state(learner, solver_api)
    rates = {name: _block_rate(name) for name, _ in image_params}
    accepted_head = accepted_image = False
    forward = value = damping = None

    def restore_phi():
        with torch.no_grad():
            for name, p in image_params:
                p.copy_(accepted_phi[name])

    def finish(status):
        return StepOutcome(status, accepted_head, accepted_image, value, history, ledger,
                           diagnostics, caches, forward, damping)

    try:
        work.check()
        work.consume('outer')
        learner.encoder.bind_batch(batch, budget=work, ledger=ledger)
        caches = learner.make_caches(batch, budget=work, ledger=ledger) if caches is None else caches
        first = collect(learner, batch, caches, budget=work, ledger=ledger, retain_h=True, gene_chunk=gene_chunk)
        forward = first
        reference = _head_state(learner, solver_api, references) if references is not None else accepted_q
        problem = solver_api.HeadProblem(first.h, batch.operator, batch.targets, batch.observed,
            batch.weights, kappa, beta, ridge_alpha=head_ridge, ridge_W=head_ridge,
            reference=reference, max_array_bytes=work.max_bytes)
        phi_penalty = float(penalty(learner, references, image_ridge, 0.).detach())
        work.check()
        result = solver_api.solve_head(problem, accepted_q,
            budget=_numeric_budget(work, solver_budget), clock=work.clock)
        _record_numeric(work, ledger, result)
        history.extend(result.history)
        damping = result.damping
        diagnostics['head_status'] = result.status
        if result.accepted:
            # The numeric solver may return its last completed accepted head
            # exactly at the work deadline. The reserved original-budget tail
            # exists to audit/export that state; no image work starts in it.
            budget.check()
            _apply_head(learner, result.state)
            budget.check()
            commit = _commit(learner, 'HEAD_VERIFIED', step_index, budget, ledger, commit_callback)
            accepted_q = result.state
            accepted_head, forward = True, None
            value = None if result.objective is None else float(result.objective + phi_penalty)
            diagnostics['verified_commits'].append(commit)
            diagnostics.update(candidate_status='VERIFIED', committed_head_updates=1)
            charge(ledger, 'committed_head_updates')
            charge(ledger, 'accepted_head_updates')
        elif result.objective is not None:
            value = float(result.objective + phi_penalty)
        if result.status in ('TIME_LIMIT', 'NONFINITE', 'LINEAR_SOLVE_FAILED', 'STALLED_LINE_SEARCH',
                             'SCALE_UNIDENTIFIED', 'SCALE_BOUNDARY_NO_FINITE_ROOT', 'ROOT_DECREASE_FAILED'):
            history.append({'stage': 'image', 'status': result.status, 'attempted': False})
            if result.status == 'TIME_LIMIT':
                diagnostics['candidate_status'] = 'UNVERIFIED_CAP'
            diagnostics['fresh_joint_diagnostics'] = 'UNAVAILABLE_INTERRUPTED_BEFORE_FRESH_CHECK'
            return finish(result.status)
        work.check()
        if result.evaluation is not None:
            diagnostics['head_at_current_phi'] = problem.diagnostics(accepted_q, result.evaluation)
            charge(ledger, 'numeric_diagnostic_gradient_calls')
            charge(ledger, 'numeric_profile_KKT_calls')
            work.check()
        current_evaluation = problem.evaluate(accepted_q)
        charge(ledger, 'fresh_numeric_observed_evaluations')
        work.check()
        cotangent = problem.image_cotangent(accepted_q, current_evaluation)
        charge(ledger, 'fresh_numeric_image_cotangent_calls')
        work.check()
        learner.zero_grad(set_to_none=True)
        for cols, h in learner.iter_chunks(batch, caches, grad=True, budget=work, ledger=ledger):
            expected = torch.tensor(first.h[cols].copy(), dtype=torch.float64)
            if not torch.allclose(h.detach(), expected, atol=work.replay_atol, rtol=work.replay_rtol):
                raise BudgetExceeded('REPLAY_MISMATCH')
            upstream = torch.tensor(cotangent[cols, :-1].copy(), dtype=torch.float64)
            scalar = (h[:, :-1] * upstream).sum()
            work.consume('backwards'); charge(ledger, 'image_replay_backwards')
            scalar.backward()
        regularizer = penalty(learner, references, image_ridge, 0.)
        if regularizer.requires_grad:
            work.consume('backwards'); charge(ledger, 'image_penalty_backwards')
            regularizer.backward()
        charge(ledger, 'global_image_penalty_contributions')
        gradients, raw_norm, metric_norm, direction_norm = {}, 0., 0., 0.
        for name, p in image_params:
            gradients[name] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
            g = gradients[name].to(device='cpu', dtype=torch.float64)
            if not bool(torch.isfinite(g).all()):
                raise ValueError('Nonfinite image gradient')
            squared = float(g.square().sum())
            raw_norm += squared
            metric_norm += rates[name][0] * squared
            direction_norm += rates[name][0] ** 2 * squared
        diagnostics.update(image_gradient_squared_norm_at_head_checkpoint=raw_norm,
            image_metric_gradient_squared_norm_at_head_checkpoint=metric_norm,
            image_direction_squared_norm_at_head_checkpoint=direction_norm,
            image_nominal_slope_at_head_checkpoint=-metric_norm,
            image_metric={'fusion': FUSION_RATE, 'late_including_final_norm': LATE_RATE})
        if raw_norm == 0:
            return finish('IMAGE_GRADIENT_ZERO')
        if not math.isfinite(metric_norm) or metric_norm <= 0:
            raise ValueError('Image metric direction is not finite strict descent')
        base_value = float(current_evaluation.objective + phi_penalty)
        all_zero = max_image_trials > 0
        for index in range(max_image_trials):
            work.consume('trials')
            step = initial_image_step * image_backtrack ** index
            charge(ledger, 'image_line_trials')
            slope, displacement, block_displacement, finite = _install_trial(
                image_params, accepted_phi, gradients, rates, step)
            trial_record = {'stage': 'image_armijo', 'trial': index + 1, 'step': step,
                'base_objective': base_value, 'raw_gradient_squared_norm': raw_norm,
                'metric_gradient_squared_norm': metric_norm, 'nominal_slope': -metric_norm,
                'actual_slope': slope if math.isfinite(slope) else None,
                'displacement_squared_norm': displacement if math.isfinite(displacement) else None,
                'block_displacement_squared_norm': {key: val if math.isfinite(val) else None
                                                   for key, val in block_displacement.items()},
                'accepted': False}
            all_zero = all_zero and finite and displacement == 0
            if not finite or displacement == 0 or slope >= 0:
                trial_record['status'] = ('NONFINITE' if not finite else
                    'PRECISION_LIMITED' if displacement == 0 else 'NON_DESCENT')
                history.append(trial_record)
                charge(ledger, 'rejected_image_trials')
                charge(ledger, 'image_trials_skipped_objective')
                restore_phi()
                continue
            try:
                trial = collect(learner, batch, caches, budget=work, ledger=ledger,
                                retain_h=True, gene_chunk=gene_chunk)
                candidate_value = float(objective(learner, batch, trial, kappa=kappa, beta=beta,
                    references=references, image_ridge=image_ridge, head_ridge=head_ridge,
                    budget=work, ledger=ledger))
                if not math.isfinite(candidate_value):
                    raise ValueError('Nonfinite image trial objective')
                work.check()
            except (ValueError, FloatingPointError, OverflowError) as exc:
                # CacheIntegrityError is a ValueError with an explicit status;
                # an invalid live session must stop, not become eight numeric
                # rejections or permit another call on the corrupt base.
                if isinstance(getattr(exc, 'status', None), str):
                    raise
                trial_record.update(status='NONFINITE', reason=str(exc))
                history.append(trial_record)
                charge(ledger, 'rejected_image_trials')
                restore_phi()
                continue
            tolerance = loss_atol + loss_rtol * abs(base_value)
            armijo_bound = base_value + image_armijo * slope + tolerance
            accepted = candidate_value <= armijo_bound
            trial_record.update(objective=candidate_value, armijo_bound=armijo_bound,
                status='NUMERICAL_PLATEAU' if accepted and candidate_value >= base_value else
                       'ACCEPTED' if accepted else 'REJECTED')
            if accepted:
                work.consume('updates')
                commit = _commit(learner, 'IMAGE_VERIFIED', step_index, budget, ledger, commit_callback)
                accepted_phi = {name: p.detach().clone() for name, p in image_params}
                accepted_image, forward, value = True, trial, candidate_value
                trial_record.update(accepted=True, commit_id=commit['commit_id'])
                history.append(trial_record)
                diagnostics['verified_commits'].append(commit)
                diagnostics.update(candidate_status='VERIFIED', committed_image_updates=1)
                charge(ledger, 'committed_image_updates')
                charge(ledger, 'accepted_image_updates')
                break
            history.append(trial_record)
            charge(ledger, 'rejected_image_trials')
            restore_phi()
        if not accepted_image:
            restore_phi()
            diagnostics['candidate_status'] = 'REJECTED'
            return finish('PRECISION_LIMITED' if all_zero else 'STALLED_LINE_SEARCH')
        final = two_pass_gradients(learner, batch, budget=work, caches=caches, ledger=ledger,
            kappa=kappa, beta=beta, references=references, image_ridge=image_ridge,
            head_ridge=head_ridge, gene_chunk=gene_chunk)
        value, forward = final['objective'], final['forward']
        final_h = collect(learner, batch, caches, budget=work, ledger=ledger,
                          retain_h=True, gene_chunk=gene_chunk)
        final_problem = solver_api.HeadProblem(final_h.h, batch.operator, batch.targets, batch.observed,
            batch.weights, kappa, beta, ridge_alpha=head_ridge, ridge_W=head_ridge,
            reference=reference, max_array_bytes=work.max_bytes)
        work.check()
        fresh_diagnostics = final_problem.diagnostics(_head_state(learner, solver_api))
        charge(ledger, 'fresh_numeric_observed_evaluations')
        charge(ledger, 'numeric_diagnostic_gradient_calls')
        charge(ledger, 'numeric_profile_KKT_calls')
        work.check()
        fresh_diagnostics['full_gradient_norms'] = final['gradient_norms']
        fresh_diagnostics['point'] = learner.state_identity(ledger)
        work.check()
        diagnostics['fresh_final'] = fresh_diagnostics
        diagnostics['joint_stationarity_claim'] = False
        return finish('COMPLETE_BLOCK')
    except BaseException as exc:
        restore_phi()
        _apply_head(learner, accepted_q)
        learner.zero_grad(set_to_none=True)
        _failure_diagnostics(diagnostics, exc)
        history.append({'stage': 'observed_cycle', 'status': _status(exc), 'reason': str(exc),
                        'accepted_head_checkpoint_retained': accepted_head,
                        'accepted_image_checkpoint_retained': accepted_image})
        diagnostics['fresh_joint_diagnostics'] = 'UNAVAILABLE_INTERRUPTED_BEFORE_FRESH_CHECK'
        if _status(exc) == 'IMPLEMENTATION_ERROR':
            raise
        return finish(_status(exc))
