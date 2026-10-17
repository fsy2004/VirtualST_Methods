"""Thin real micro backend; frozen fitting transactions remain unchanged."""
import gc
import json
from pathlib import Path
import time

from virtualst.he_st_native_execution_v001.backend import RealBackend, _arm
from virtualst.he_st_native_execution_v001.contracts import ExecutionError
from virtualst.he_st_native_execution_v001.runtime import require_real, ActualRuntime


def initial_objective(context, arm, proposal):
    """Analytic initialized constant-mean score, not a new image forward pass.

    The accepted initializer sets the same q on each atom, with row-normalized
    supports. Ridge anchors follow initialization, so their initial penalty is0.
    Preserve the provenance distinction from an actual forward-evaluated score.
    """
    import numpy as np
    q = context.means + proposal['initialization']['epsilon_initialization_only']
    batch = context.batch
    Y = np.where(batch.observed, batch.targets, 0.)
    mu = np.broadcast_to(q, Y.shape)
    total = np.where(batch.observed, mu, 0.).sum(1)
    n = Y.sum(1)
    kappa = proposal['fit_objective_proposal']['kappa']
    row = (kappa+n)*np.log(kappa+total) - (Y*np.log(mu)).sum(1)
    data = float(np.sum(batch.weights*np.where(batch.observed.any(1), row, 0.)))
    prior = 0.
    if arm['arm'] == 'profile':
        K = proposal['model_proposal']['K']
        pi = np.arange(1, K+1, dtype=np.float64); pi /= pi.sum()
        b = q/q.sum()
        r = np.random.default_rng(proposal['model_proposal']['seed']).normal(size=(K, len(q)))
        r -= (r*b).sum(1)[:, None]
        r -= (pi[:, None]*r).sum(0)[None, :]
        bound = float(np.abs(r).max())
        if bound:
            r *= proposal['initialization']['profile_perturbation']/bound
        B = b[None, :]*(1+r)
        B /= B.sum(1)[:, None]  # Same simplex normalization as softmax(log B).
        prior = -proposal['fit_objective_proposal']['beta']*float(np.log(B).sum())
    return dict(value=data+prior, data_only=data, profile_prior=prior,
        ridge_penalty=0., kind='ANALYTIC_INITIALIZED_CONSTANT_MEAN',
        runtime_forward_evaluated=False,
        qualification='Initialization identity in real arithmetic; actual CPU64 forward may differ by roundoff')


class MicroBackend(RealBackend):
    def cuda_interface(self, permit, output, ledger):
        require_real(permit, 'cuda_interface')
        if self.runtime is not None:
            raise ExecutionError('CUDA_STAGE_RETRY_FORBIDDEN')
        # require() validates the external PASSED receipt before cold runtime or
        # model access. This process starts a runtime, never repeats the proof.
        self.runtime = ActualRuntime(permit, output, ledger, started=self.started)
        ledger.event('PASSED_STAGE0_REUSED', stage0=permit.card['stage0'])
        return dict(status='PASS', evidence_kind='REUSED_PASSED_STAGE0',
            stage0=permit.card['stage0'], new_stage0_model_calls=0,
            prior_stage0_seconds=permit.card['stage0']['cuda']['elapsed_seconds'])

    def load_fitting(self, permit, ledger):
        require_real(permit, 'fit_predict_score')
        if self.runtime is None or self._fit_data is not None:
            raise ExecutionError('FITTING_ORDER')
        from .adapter import load_fitting
        self.runtime.stage('micro_fit_input_once')
        self._fit_data = load_fitting(permit, ledger=ledger)
        return self._fit_data

    def fit(self, arm, context, permit, output, ledger):
        require_real(permit, 'fit_predict_score')
        _arm(permit, arm)
        began = time.monotonic()
        initial = initial_objective(context, arm, permit.card['proposal'])
        ledger.add('analytic_initialized_objective_calls')
        ledger.add('analytic_initialized_objective_seconds', time.monotonic()-began)
        result = super().fit(arm, context, permit, output, ledger)
        history_path = Path(output)/'fit_work'/arm['id']/'history.jsonl'
        if history_path.exists() and history_path.stat().st_size > permit.card['limits']['max_json_bytes']:
            raise ExecutionError('FIT_HISTORY_CAP')
        rows = [json.loads(line) for line in history_path.read_text().splitlines()] if history_path.exists() else []
        details = result['details']
        details.update(initial_training_objective=initial,
            final_recorded_training_objective=rows[-1]['objective'] if rows else None,
            final_objective_provenance='Last frozen StepOutcome objective; may be unavailable/stale on a cap, see history/status',
            accepted_head_steps=sum(bool(row['accepted_head']) for row in rows),
            accepted_image_steps=sum(bool(row['accepted_image']) for row in rows),
            optimizer_steps_attempted=details['costs'].get('optimizer_step_attempts', 0),
            optimizer_steps_executed=details['costs'].get('optimizer_steps', 0),
            gradient_diagnostics=[dict(step=row['step'], diagnostics=row['diagnostics']) for row in rows],
            geometry=dict(supports=[len(example.image.geometry.support_ids) for example in context.batch.examples],
                windows=[len(example.image.geometry.windows) for example in context.batch.examples]),
            experiment_kind='three_arm_sampled_support_adaptive_micro_only')
        return result

    def predict(self, arm, model_result, case_id, permit, output, ledger):
        require_real(permit, 'fit_predict_score')
        _arm(permit, arm)
        from virtualst.he_st_native_learner_v001.persistence import load_h_only
        from virtualst.he_st_native_learner_v001.contracts import LearnerBudget
        from .adapter import load_image
        self.runtime.stage('micro_prediction_'+arm['id']+'_'+case_id)
        if self._prediction_arm != arm['id']:
            self._prediction = None
            self.runtime.release()
            self._prediction = load_h_only(model_result['artifact_dir'],
                backbone_factory=lambda ref: self.runtime.load_base(), device='cuda:0',
                expected_base_reference=self.runtime.loader.base_reference(),
                expected_gene_ids=permit.card['panel']['gene_ids'], ledger={})
            self._prediction_arm = arm['id']
            config = permit.card['proposal']['model_proposal']
            if (self._prediction.arm != arm['arm'] or self._prediction.encoder.token_retention != arm['token_retention']
                    or self._prediction.encoder.adapt_late is not arm['adapt_late']
                    or self._prediction.encoder.hidden != config['hidden'] or self._prediction.K != config['K']
                    or self._prediction.seed != config['seed']):
                raise ExecutionError('MODEL_ARM_CONFIG_MISMATCH')
        began = time.monotonic()
        case = load_image(permit, case_id, ledger=ledger)
        W = len(case.image.geometry.windows)
        budget = LearnerBudget(seconds=permit.card['limits']['prediction_seconds'],
            max_bytes=permit.card['limits']['process_RSS_bytes'], max_prefix_calls=W, max_late_calls=W,
            max_backwards=0, max_updates=0, max_trials=0, max_outer=0, max_head=0, max_root=0, max_cg=0)
        budget.started = began
        cost = {}
        mean = self._prediction.predict(case.image, budget=budget, ledger=cost)
        self.runtime.check()
        result = dict(mean=mean, support_ids=case.support_ids, gene_ids=case.gene_ids,
            source_key=case.source_key, input_identity=case.input_identity, image_identity=case.image_identity,
            geometry_identity=case.geometry_identity, neighbor_pairs=case.neighbor_pairs,
            cost={'budget': budget.report(), 'operations': cost})
        del case
        gc.collect()
        return result
