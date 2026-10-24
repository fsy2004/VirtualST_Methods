"""Patient-excluded representation training; outer loss is a training criterion."""
from dataclasses import dataclass
import time
import hashlib
import copy
import torch
from .head import HeadConfig, solve_head


class ProjectionTrainingError(RuntimeError):
    def __init__(self, message, receipt, latest_accepted_state):
        super().__init__(message)
        self.receipt = receipt
        self.latest_accepted_state = latest_accepted_state


@dataclass
class ProjectionPredictor:
    features: object
    config: object
    scaler: tuple
    B: torch.Tensor
    receipt: dict

    def predict_h(self, scene, support_indices=None, gene_indices=None):
        with torch.no_grad():
            value = self.config.epsilon + self.features.basis(scene, self.scaler) @ self.B
            if not bool(torch.isfinite(value).all()) or not bool((value > 0).all()):
                raise FloatingPointError('invalid full-scene prediction')
            if support_indices is not None:
                value = value[support_indices]
            if gene_indices is not None:
                value = value[:, gene_indices]
            return value


def fit_native(features, cases, config=None, *, deadline=None, frozen_representation=False):
    """Deadline is an absolute time.monotonic timestamp. Every head starts at zero."""
    config = features.config if config is None else config
    if config != features.config:
        raise ValueError('feature/config mismatch')
    cases = tuple(cases)
    for case in cases:
        case.validate(config)
    if len({c.scene.case_id for c in cases}) != len(cases):
        raise ValueError('duplicate case IDs')
    groups = tuple(dict.fromkeys(c.patient_id for c in cases))
    if len(groups) < 2:
        raise ValueError('at least two patient groups required')
    denoms = {p: sum(int(c.observed.sum()) for c in cases if c.patient_id == p) for p in groups}
    if any(n == 0 for n in denoms.values()):
        raise ValueError('each patient needs observed entries')
    params = tuple(p for p in features.parameters() if p.requires_grad)
    anchor = tuple(p.detach().clone() for p in params)
    accepted = anchor
    receipt = {'status': 'RUNNING', 'criterion': 'TRAINING_OUTER_LOSS', 'work': {},
               'folds': [], 'trials': [], 'final_refit': None, 'terminal_objective': None}
    receipt['patient_observed_entry_denominators'] = dict(denoms)
    receipt['fit_roster'] = []
    for c in cases:
        bank = c.scene.bank
        with bank._source.lease([c.scene.case_id]):
            hcase = bank._source.require_lease(c.scene.case_id)
            receipt['fit_roster'].append({
                'case_id': c.scene.case_id, 'patient_id': c.patient_id,
                'source_id': getattr(hcase, 'source_id', None),
                'support_ids': tuple(c.scene.support_ids),
                'H_identity': copy.deepcopy(bank.case_identity(c.scene.case_id))})
    receipt['fold_metadata'] = []
    receipt['final_scaler_identity'] = None

    def scaler_identity(scaler):
        return [{'shape': list(t.shape), 'dtype': str(t.dtype),
                 'sha256': hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
                for t in scaler]

    def charge(kind):
        work = receipt['work']
        work[kind] = work.get(kind, 0) + 1
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('projection training deadline')

    def restore(state):
        with torch.no_grad():
            for p, v in zip(params, state):
                p.copy_(v)

    def basis(case, scaler):
        charge('feature_pass')
        return features.basis(case.scene, scaler)

    def scaler_for(subset):
        charge('scaler_calls')
        for _ in subset:
            charge('initial_descriptor_pass')
        return features.scaler([c.scene for c in subset])

    hc = HeadConfig(config.ridge, config.epsilon, config.head_steps,
                    config.head_backtracks, config.head_tolerance)

    def head(subset, scaler):
        charge('head_calls')
        n = len({c.patient_id for c in subset})
        phi = torch.cat([basis(c, scaler) for c in subset])
        y = torch.cat([c.counts for c in subset])
        mask = torch.cat([c.observed for c in subset])
        weights = torch.cat([torch.full_like(c.counts, 1 / (n * denoms[c.patient_id])) for c in subset])
        return solve_head(phi, y, mask, weights, hc, charge=charge)

    def summary(result):
        return {'status': result.status, 'objective': float(result.objective.detach()),
                'residual': float(result.residual.detach()), 'trace': result.trace}

    try:
        folds = []
        for p in groups:
            included = tuple(c for c in cases if c.patient_id != p)
            fixed_scaler = scaler_for(included)
            folds.append((p, included, fixed_scaler))
            receipt['fold_metadata'].append({
                'excluded_patient': p,
                'included_case_ids': [c.scene.case_id for c in included],
                'excluded_case_ids': [c.scene.case_id for c in cases if c.patient_id == p],
                'scaler_identity': scaler_identity(fixed_scaler)})

        def objective():
            charge('outer_objectives')
            loss = torch.zeros((), dtype=torch.float64)
            records = []
            for p, included, scaler in folds:
                result = head(included, scaler)
                records.append({'excluded_patient': p, **summary(result)})
                for c in cases:
                    if c.patient_id == p:
                        prediction = config.epsilon + basis(c, scaler) @ result.B
                        error = prediction[c.observed] - c.counts[c.observed]
                        loss = loss + 0.5 * error.square().sum() / (len(groups) * denoms[p])
            for p, initial in zip(params, anchor):
                loss = loss + config.trust * 0.5 * (p - initial).square().sum()
            if not bool(torch.isfinite(loss).detach()):
                raise FloatingPointError('nonfinite outer objective')
            return loss, records

        receipt['status'] = 'FROZEN_REPRESENTATION' if frozen_representation else 'OUTER_MAX_STEPS'
        for iteration in range(0 if frozen_representation else config.outer_steps):
            charge('outer_boundaries')
            loss, records = objective()
            charge('outer_baseline_admission')
            if not params or not loss.requires_grad:
                receipt['status'] = 'NO_OUTER_GRADIENT'
                break
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            grads = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(params, grads))
            norm = torch.sqrt(sum(g.square().sum() for g in grads))
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError('nonfinite outer gradient')
            factor = min(config.step_size, config.max_step_norm / max(float(norm), config.epsilon))
            committed = False
            for trial in range(config.outer_backtracks):
                charge('outer_trials')
                restore(tuple(v - factor * (0.5 ** trial) * g for v, g in zip(accepted, grads)))
                candidate, candidate_records = objective()
                charge('outer_candidate_admission')
                committed = float(candidate.detach()) < float(loss.detach())
                receipt['trials'].append({'iteration': iteration, 'trial': trial,
                                          'baseline_objective': float(loss.detach()),
                                          'objective': float(candidate.detach()), 'accepted': committed})
                if committed:
                    accepted = tuple(p.detach().clone() for p in params)
                    break
                restore(accepted)
            if not committed:
                receipt['status'] = 'OUTER_BACKTRACK_LIMIT'
                break
        restore(accepted)
        terminal, receipt['folds'] = objective()
        receipt['terminal_objective'] = float(terminal.detach())
        final_scaler = scaler_for(cases)
        receipt['final_scaler_identity'] = scaler_identity(final_scaler)
        final = head(cases, final_scaler)
        receipt['final_refit'] = summary(final)
        if final.status not in ('CONVERGED', 'MAX_STEPS'):
            raise RuntimeError('final head refit failed: ' + final.status)
        predictor = ProjectionPredictor(features, config, final_scaler, final.B.detach().clone(), receipt)
        charge('final_return_admission')
        return predictor
    except Exception as exc:
        restore(accepted)
        receipt['status'] = 'FAILED'
        receipt['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise ProjectionTrainingError(str(exc), receipt, accepted) from exc
