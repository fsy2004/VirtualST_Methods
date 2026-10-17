"""Finite shared updates and separate accepted head/image transactions.

These are source-level operations, not a released learning campaign. A caller
must supply a finite LearnerBudget and, for observed blocks, a SolverBudget.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import numpy as np
import torch
from .contracts import BudgetExceeded, charge
from .streaming import collect, objective, penalty, two_pass_gradients


@dataclass
class StepOutcome:
    status: str
    accepted_head: bool
    accepted_image: bool
    objective: object
    history: list
    ledger: dict
    diagnostics: dict
    caches: object = None
    feature_pass: object = None
    damping: object = None


def references(learner):
    """Capture ONCE at initialization; callers retain the original ridge anchor."""
    return {name: p.detach().cpu().clone() for name, p in learner.named_parameters() if p.requires_grad}


def _status(exc):
    if isinstance(getattr(exc, 'status', None), str):
        return exc.status
    if isinstance(exc, BudgetExceeded):
        return exc.status
    if 'REPLAY_MISMATCH' in str(exc) or 'replay' in str(exc).lower():
        return 'REPLAY_MISMATCH'
    if 'cache' in str(exc).lower() or 'stale' in str(exc).lower():
        return 'STALE_CACHE'
    if isinstance(exc, (ValueError, FloatingPointError, OverflowError)):
        return 'NONFINITE'
    return 'IMPLEMENTATION_ERROR'


def _cost(ledger, key, value):
    charge(ledger, key, value)


def bp_step(learner, batch, *, budget, optimizer, caches=None, ledger=None,
            kappa=2., beta=.01, image_ridge=0., head_ridge=0., references=None,
            gene_chunk=32):
    """One shared optimizer step only after all image/window gradients complete.

    A failed/incomplete transaction restores selected tensors AND optimizer
    state. Ordinary BP need not decrease the objective; a completed fresh score
    is the transaction checkpoint, not a monotonicity claim.
    """
    ledger = {} if ledger is None else ledger
    history = []
    try:
        budget.check()
    except BudgetExceeded as exc:
        return StepOutcome(exc.status, False, False, None,
            [{'stage': 'entry', 'status': exc.status, 'accepted': False}], ledger,
            {'state': 'unmodified; no snapshot, optimizer or model work started'}, caches)
    before, optimizer_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
    accepted, forward, value = False, None, None
    try:
        budget.consume('outer')
        gradients = two_pass_gradients(learner, batch, budget=budget, caches=caches,
            ledger=ledger, kappa=kappa, beta=beta, image_ridge=image_ridge,
            head_ridge=head_ridge, references=references, gene_chunk=gene_chunk)
        caches = gradients['caches']
        value = gradients['objective']
        budget.consume('updates')
        charge(ledger, 'optimizer_step_attempts')
        optimizer.step()
        charge(ledger, 'optimizer_steps')
        fresh = collect(learner, batch, caches, budget=budget, ledger=ledger, gene_chunk=gene_chunk)
        new_value = float(objective(learner, batch, fresh, kappa=kappa, beta=beta,
            references=references, image_ridge=image_ridge, head_ridge=head_ridge, budget=budget, ledger=ledger))
        budget.check()
        accepted, forward, value = True, fresh, new_value
        history.append({'stage': 'shared_BP', 'status': 'COMPLETE_UPDATE',
                        'global_optimizer_steps': 1, 'all_examples_complete_before_update': True})
        return StepOutcome('COMPLETE_UPDATE', False, True, value, history, ledger,
                           {'gradient_point': 'pre_update', 'gradient_norms': gradients['gradient_norms'],
                            'fresh_objective_point': 'post_update', 'monotone_claim': False}, caches, forward)
    except BaseException as exc:
        learner.load_selected_state_dict(before)
        optimizer.load_state_dict(optimizer_before)
        learner.zero_grad(set_to_none=True)
        charge(ledger, 'rolled_back_BP_transactions')
        history.append({'stage': 'shared_BP', 'status': _status(exc), 'accepted': False,
                        'error_type': type(exc).__name__, 'reason': str(exc)})
        if _status(exc) == 'IMPLEMENTATION_ERROR':
            raise
        return StepOutcome(_status(exc), False, False, value, history, ledger,
                           {'state': 'entry parameters and optimizer restored'}, caches)


def _head_state(learner, api, anchor=None):
    if learner.arm != 'profile':
        raise ValueError('Observed numeric solver requires the profile family')
    values = []
    for name in ('alpha', 'W', 'eta'):
        tensor = getattr(learner.head, name) if anchor is None else anchor['head.' + name]
        values.append(tensor.detach().cpu().numpy().copy())
    return api.HeadState(*values)


def _apply_head(learner, state):
    values = {'alpha': state.alpha, 'W': state.W, 'eta': state.eta}
    for name, value in values.items():
        p = getattr(learner.head, name)
        if (p.dtype != torch.float64 or p.device.type != 'cpu' or value.dtype != np.float64
                or value.shape != tuple(p.shape) or not np.isfinite(value).all()):
            raise ValueError('Numeric CPU64 head result differs from the actual head')
    with torch.no_grad():
        for name, value in values.items():
            getattr(learner.head, name).copy_(torch.tensor(value.copy(), dtype=torch.float64))


def _numeric_budget(budget, solver_budget):
    """Allocate conservative remaining work before entering the numeric solver."""
    budget.check()
    remaining = {key: budget.limits[key] - budget.counts[key] for key in budget.limits}
    heads = min(solver_budget.max_head_steps, remaining['head'])
    repeats = max(1, heads * solver_budget.max_damping_attempts)
    return replace(solver_budget,
        time_limit_seconds=min(solver_budget.time_limit_seconds, budget.seconds - (budget.clock() - budget.started)),
        max_head_steps=heads,
        max_root_evaluations=min(solver_budget.max_root_evaluations, remaining['root']),
        max_cg_iterations=min(solver_budget.max_cg_iterations, remaining['cg'] // repeats),
        max_line_trials=min(solver_budget.max_line_trials, remaining['trials'] // max(1, heads)))


def _record_numeric(budget, ledger, result):
    # Record already completed bounded work even when its cooperative deadline
    # has just elapsed; do not discard its latest accepted state to charge it.
    keys = {'root': 'root_evaluations', 'cg': 'cg_iterations',
            'head': 'head_gradient_evaluations', 'trials': 'armijo_trials'}
    for target, source in keys.items():
        amount = int(result.ledger.get(source, 0))
        budget.counts[target] += amount
        if budget.counts[target] > budget.limits[target]:
            raise RuntimeError('Numeric package exceeded preallocated aggregate cap: ' + target)
    for name, amount in result.ledger.items():
        charge(ledger, 'numeric_' + name, amount)


def observed_step(learner, batch, *, budget, solver_budget, solver_api=None,
                  caches=None, ledger=None, references=None, kappa=2., beta=.01,
                  image_ridge=0., head_ridge=0., gene_chunk=32,
                  initial_image_step=1., image_backtrack=.5, image_armijo=1e-4,
                  max_image_trials=4, loss_atol=1e-10, loss_rtol=1e-12):
    """Observed head/GGN block, then checked ordinary-gradient image block.

    Accepted numeric q is a checkpoint of its own. TIME_LIMIT/linear failures
    after such acceptance keep that q. Image rejection restores only phi and the
    corresponding valid feature state, never the previous head.
    """
    if (not math.isfinite(initial_image_step) or initial_image_step <= 0 or not 0 < image_backtrack < 1
            or not 0 < image_armijo < 1 or type(max_image_trials) is not int or max_image_trials < 0
            or any(not math.isfinite(x) or x < 0 for x in (image_ridge, head_ridge, loss_atol, loss_rtol))):
        raise ValueError('Finite prospective image line-search/penalty options required')
    ledger = {} if ledger is None else ledger
    try:
        budget.check()
    except BudgetExceeded as exc:
        return StepOutcome(exc.status, False, False, None,
            [{'stage': 'entry', 'status': exc.status, 'accepted': False}], ledger,
            {'fresh_joint_diagnostics': 'UNAVAILABLE_ENTRY_BUDGET_EXPIRED'}, caches)
    if solver_api is None:
        import virtualst.he_st_native_solver_v001 as solver_api
    if learner.arm != 'profile':
        raise ValueError('Use strong MIL ordinary BP separately')
    if head_ridge and references is None:
        raise ValueError('Original head ridge reference must be explicit')
    history, diagnostics = [], {}
    entry = learner.selected_state_dict()
    image_params = list(learner.encoder.selected_named_parameters())
    accepted_phi = {name: p.detach().clone() for name, p in image_params}
    accepted_q = _head_state(learner, solver_api)
    accepted_head = accepted_image = False
    forward = None
    value = None
    damping = None

    def restore_phi():
        with torch.no_grad():
            for name, p in image_params:
                p.copy_(accepted_phi[name])

    def finish(status):
        return StepOutcome(status, accepted_head, accepted_image, value, history, ledger,
                           diagnostics, caches, forward, damping)

    try:
        budget.consume('outer')
        caches = learner.make_caches(batch, budget=budget, ledger=ledger) if caches is None else caches
        first = collect(learner, batch, caches, budget=budget, ledger=ledger, retain_h=True, gene_chunk=gene_chunk)
        forward = first
        reference = _head_state(learner, solver_api, references) if references is not None else accepted_q
        problem = solver_api.HeadProblem(first.h, batch.operator, batch.targets, batch.observed,
            batch.weights, kappa, beta, ridge_alpha=head_ridge, ridge_W=head_ridge,
            reference=reference, max_array_bytes=budget.max_bytes)
        phi_penalty = float(penalty(learner, references, image_ridge, 0.).detach())
        budget.check()
        result = solver_api.solve_head(problem, accepted_q, budget=_numeric_budget(budget, solver_budget), clock=budget.clock)
        # This state is already a COMPLETE accepted numeric checkpoint, including
        # accepted bias steps when the final solver status is a later failure.
        accepted_q = result.state
        _apply_head(learner, accepted_q)
        accepted_head, damping = bool(result.accepted), result.damping
        if accepted_head:
            # h remains useful at unchanged phi, but its old mu/state binding is
            # invalid after q changes. Never return it as an accepted cache.
            forward = None
        _record_numeric(budget, ledger, result)
        history.extend(result.history)
        value = None if result.objective is None else float(result.objective + phi_penalty)
        diagnostics['head_status'] = result.status
        if result.status in ('TIME_LIMIT', 'NONFINITE', 'LINEAR_SOLVE_FAILED', 'STALLED_LINE_SEARCH',
                             'SCALE_UNIDENTIFIED', 'SCALE_BOUNDARY_NO_FINITE_ROOT', 'ROOT_DECREASE_FAILED'):
            history.append({'stage': 'image', 'status': result.status, 'attempted': False})
            diagnostics['fresh_joint_diagnostics'] = 'UNAVAILABLE_INTERRUPTED_BEFORE_FRESH_CHECK'
            return finish(result.status)
        budget.check()
        if result.evaluation is not None:
            diagnostics['head_at_current_phi'] = problem.diagnostics(accepted_q, result.evaluation)
            charge(ledger, 'numeric_diagnostic_gradient_calls')
            charge(ledger, 'numeric_profile_KKT_calls')
            budget.check()
        # Fresh cotangent after the accepted head, at unchanged current phi/h.
        current_evaluation = problem.evaluate(accepted_q)
        charge(ledger, 'fresh_numeric_observed_evaluations')
        budget.check()
        cotangent = problem.image_cotangent(accepted_q, current_evaluation)
        charge(ledger, 'fresh_numeric_image_cotangent_calls')
        budget.check()
        learner.zero_grad(set_to_none=True)
        for cols, h in learner.iter_chunks(batch, caches, grad=True, budget=budget, ledger=ledger):
            expected = torch.tensor(first.h[cols].copy(), dtype=torch.float64)
            if not torch.allclose(h.detach(), expected, atol=budget.replay_atol, rtol=budget.replay_rtol):
                raise BudgetExceeded('REPLAY_MISMATCH')
            upstream = torch.tensor(cotangent[cols, :-1].copy(), dtype=torch.float64)
            scalar = (h[:, :-1] * upstream).sum()
            budget.consume('backwards'); charge(ledger, 'image_replay_backwards')
            scalar.backward()
        regularizer = penalty(learner, references, image_ridge, 0.)
        if regularizer.requires_grad:
            budget.consume('backwards'); charge(ledger, 'image_penalty_backwards')
            regularizer.backward()
        charge(ledger, 'global_image_penalty_contributions')
        gradients = {}
        for name, p in image_params:
            gradients[name] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
            if not bool(torch.isfinite(gradients[name]).all()):
                raise ValueError('Nonfinite image gradient')
        gd = -sum(float(g.to(device='cpu', dtype=torch.float64).square().sum()) for g in gradients.values())
        diagnostics['image_gradient_squared_norm_at_head_checkpoint'] = -gd
        if gd == 0:
            return finish('IMAGE_GRADIENT_ZERO')  # never a joint/global optimum assertion
        if not math.isfinite(gd) or gd >= 0:
            raise ValueError('Image direction is not finite strict descent')
        base_value = float(current_evaluation.objective + phi_penalty)
        for index in range(max_image_trials):
            budget.consume('trials')
            step = initial_image_step * image_backtrack ** index
            restore_phi()
            with torch.no_grad():
                for name, p in image_params:
                    p.add_(gradients[name], alpha=-step)
            charge(ledger, 'image_line_trials')
            try:
                trial = collect(learner, batch, caches, budget=budget, ledger=ledger, retain_h=True, gene_chunk=gene_chunk)
                candidate_value = float(objective(learner, batch, trial, kappa=kappa, beta=beta,
                    references=references, image_ridge=image_ridge, head_ridge=head_ridge, budget=budget, ledger=ledger))
                budget.check()
                tolerance = loss_atol + loss_rtol * abs(base_value)
                accepted = candidate_value <= base_value + image_armijo * step * gd + tolerance
                history.append({'stage': 'image_armijo', 'trial': index + 1, 'step': step,
                    'objective': candidate_value, 'base_objective': base_value, 'descent': gd,
                    'accepted': accepted, 'status': 'NUMERICAL_PLATEAU' if accepted and candidate_value >= base_value else ('ACCEPTED' if accepted else 'REJECTED')})
                if accepted:
                    budget.consume('updates')
                    accepted_phi = {name: p.detach().clone() for name, p in image_params}
                    accepted_image, forward, value = True, trial, candidate_value
                    charge(ledger, 'accepted_image_updates')
                    break
                charge(ledger, 'rejected_image_trials')
            except (ValueError, FloatingPointError, OverflowError) as exc:
                history.append({'stage': 'image_armijo', 'trial': index + 1, 'step': step,
                                'accepted': False, 'status': 'NONFINITE', 'reason': str(exc)})
                charge(ledger, 'rejected_image_trials')
            restore_phi()
        if not accepted_image:
            restore_phi()
            return finish('STALLED_LINE_SEARCH')
        # Fresh whole-state observed diagnostics; any cap retains the COMPLETE
        # accepted q/phi checkpoint and labels the interrupted diagnostic state.
        final = two_pass_gradients(learner, batch, budget=budget, caches=caches, ledger=ledger,
            kappa=kappa, beta=beta, references=references, image_ridge=image_ridge,
            head_ridge=head_ridge, gene_chunk=gene_chunk)
        value, forward = final['objective'], final['forward']
        final_h = collect(learner, batch, caches, budget=budget, ledger=ledger, retain_h=True, gene_chunk=gene_chunk)
        final_problem = solver_api.HeadProblem(final_h.h, batch.operator, batch.targets, batch.observed,
            batch.weights, kappa, beta, ridge_alpha=head_ridge, ridge_W=head_ridge,
            reference=reference, max_array_bytes=budget.max_bytes)
        budget.check()
        fresh_diagnostics = final_problem.diagnostics(_head_state(learner, solver_api))
        charge(ledger, 'fresh_numeric_observed_evaluations')
        charge(ledger, 'numeric_diagnostic_gradient_calls')
        charge(ledger, 'numeric_profile_KKT_calls')
        budget.check()
        fresh_diagnostics['full_gradient_norms'] = final['gradient_norms']
        fresh_diagnostics['point'] = learner.state_identity(ledger)
        budget.check()
        diagnostics['fresh_final'] = fresh_diagnostics
        diagnostics['joint_stationarity_claim'] = False
        return finish('COMPLETE_BLOCK')
    except BaseException as exc:
        restore_phi()
        _apply_head(learner, accepted_q)
        learner.zero_grad(set_to_none=True)
        history.append({'stage': 'observed_cycle', 'status': _status(exc),
                        'reason': str(exc), 'accepted_head_checkpoint_retained': accepted_head,
                        'accepted_image_checkpoint_retained': accepted_image})
        diagnostics['fresh_joint_diagnostics'] = 'UNAVAILABLE_INTERRUPTED_BEFORE_FRESH_CHECK'
        if _status(exc) == 'IMPLEMENTATION_ERROR':
            raise
        return finish(_status(exc))
