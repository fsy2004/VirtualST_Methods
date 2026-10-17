"""Actual backend SOURCE. Every heavy call requires a validated real permit."""
from dataclasses import dataclass
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import time
from .contracts import ExecutionError, FIT_CASES, json_write, file_pin, OPTIMIZATION_LIMITED_STATES
from .runtime import require_real, ActualRuntime

VALID_LIMITS = OPTIMIZATION_LIMITED_STATES
SUCCESS_STEPS = frozenset(('COMPLETE_UPDATE', 'COMPLETE_BLOCK', 'NUMERICAL_PLATEAU'))


def initialize_and_anchor(learner, means, *, initialize, capture, seed, epsilon, profile_perturbation):
    metadata = initialize(learner, means, seed=seed, epsilon=epsilon, profile_perturbation=profile_perturbation)
    return metadata, capture(learner)


def _arm(permit, arm):
    matches = [value for value in permit.card['proposal']['arms'] if value['id'] == arm.get('id')]
    if len(matches) != 1 or matches[0] != arm:
        raise ExecutionError('ARM_CONFIG_MISMATCH')


@dataclass
class LoopResult:
    status: str
    steps: int
    accepted_checkpoints: int
    last_outcome: object


def finite_steps(step, *, maximum, budget, checkpoint, ledger, default_status):
    """A testable orchestration seam; no tensor or optimizer construction here.

    A cooperative interrupted outcome already contains the dependency's latest
    complete q/phi. Checkpoint it before stopping; never restore call-entry q.
    """
    if type(maximum) is not int or maximum < 1:
        raise ExecutionError('INVALID_FIT_BUDGET')
    checkpoint(None, 0)
    completed, last, status, saves = 0, None, default_status, 1
    for index in range(maximum):
        try:
            budget.check()
        except BaseException as exc:
            if getattr(exc, 'status', None) not in VALID_LIMITS:
                raise
            status = exc.status
            break
        last = step(index)
        completed += 1
        # State returned by accepted dependency is checkpointed even if its last
        # numerical status was a later limit/failure. A failure never becomes a score.
        checkpoint(last, completed); saves += 1
        ledger.event('FIT_STEP', step=completed, status=last.status,
            accepted_head=bool(last.accepted_head), accepted_image=bool(last.accepted_image))
        if last.status not in SUCCESS_STEPS:
            status = last.status
            break
    return LoopResult(status, completed, saves, last)


def _clean_slot(slot, root):
    """Only the two known files of an inactive rolling deployment slot."""
    candidate = Path(slot)
    if candidate.is_symlink() or (hasattr(candidate, 'is_junction') and candidate.is_junction()):
        raise ExecutionError('UNSAFE_CHECKPOINT_PATH')
    slot, root = candidate.resolve(), Path(root).resolve()
    if not slot.is_relative_to(root) or slot == root or slot.is_symlink():
        raise ExecutionError('UNSAFE_CHECKPOINT_PATH')
    if not slot.exists():
        return
    if not slot.is_dir() or any(p.name not in ('metadata.json', 'state.npz') or not p.is_file() or p.is_symlink() for p in slot.iterdir()):
        raise ExecutionError('UNEXPECTED_CHECKPOINT_CONTENTS')
    for name in ('metadata.json', 'state.npz'):
        path = slot/name
        if path.exists():
            path.unlink()
    slot.rmdir()


class RealBackend:
    constructed_backend = False

    def __init__(self, *, started=None):
        self.started = time.monotonic() if started is None else started
        self.runtime = None
        self._prediction = None
        self._prediction_arm = None
        self._fit_data = None
        self._fitted = set()

    def cuda_interface(self, permit, output, ledger):
        require_real(permit, 'cuda_interface')
        if self.runtime is not None:
            raise ExecutionError('CUDA_STAGE_RETRY_FORBIDDEN')
        self.runtime = ActualRuntime(permit, output, ledger, started=self.started)
        from .cuda_stage import run_cuda_interface
        return run_cuda_interface(permit, Path(output)/'cuda_interface', ledger, self.runtime)

    def load_fitting(self, permit, ledger):
        require_real(permit, 'fit_predict_score')
        if self.runtime is None or self._fit_data is not None:
            raise ExecutionError('FITTING_ORDER')
        from .adapter import load_fitting
        self.runtime.stage('fit_input_once')
        self._fit_data = load_fitting(permit, ledger=ledger)
        return self._fit_data

    def fit(self, arm, context, permit, output, ledger):
        require_real(permit, 'fit_predict_score')
        _arm(permit, arm)
        if self.runtime is None or context is not self._fit_data or arm['id'] in self._fitted:
            raise ExecutionError('FITTING_ORDER')
        card, start = permit.card, time.monotonic()
        proposal, limits = card['proposal'], card['limits']
        from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
        from virtualst.he_st_native_learner_v001.model import NativeLearner
        from virtualst.he_st_native_learner_v001.contracts import LearnerBudget
        from virtualst.he_st_native_learner_v001 import training, persistence
        from virtualst.he_st_native_initialization_v001 import initialize_fit_means
        import virtualst.he_st_native_solver_v001 as numeric
        torch = self.runtime.torch
        observed = arm['id'] == 'adapted_profile_observed'
        count = proposal['observed_proposal']['max_outer'] if observed else proposal['bp_proposal']['max_updates']
        windows = sum(len(e.image.geometry.windows) for e in context.batch.examples)
        # All finite work opportunities are derived before fitting and bounded
        # additionally by the per-arm wall/known-buffer and outer RSS limits.
        max_trials = count * (proposal['observed_proposal']['max_head_trials'] + proposal['observed_proposal']['max_image_trials'])
        budget = LearnerBudget(seconds=limits['fit_wall_seconds_per_arm'], max_bytes=limits['process_RSS_bytes'],
            max_prefix_calls=windows, max_late_calls=windows*(count*20+4),
            max_backwards=count*(windows*max(1, (len(context.batch.gene_ids)+31)//32)+4),
            max_updates=count, max_trials=max_trials, max_outer=count,
            max_head=count*proposal['observed_proposal']['head_steps_per_outer'],
            max_root=count*proposal['observed_proposal']['existing_bias_root_max_evaluations'],
            max_cg=count*proposal['observed_proposal']['max_CG_iterations_per_solve']*proposal['observed_proposal']['max_damping_attempts'])
        budget.started = start
        self.runtime.stage('fit_' + arm['id'])
        backbone = self.runtime.load_base()
        model_config = proposal['model_proposal']
        encoder = WindowEncoder(backbone, hidden=model_config['hidden'], device='cuda:0', seed=model_config['seed'],
            base_reference=self.runtime.loader.base_reference(), token_retention=arm['token_retention'], adapt_late=arm['adapt_late'])
        learner = NativeLearner(encoder, context.batch.gene_ids, arm=arm['arm'], K=model_config['K'], seed=model_config['seed'])
        init = proposal['initialization']
        init_metadata, anchor = initialize_and_anchor(learner, context.means,
            initialize=initialize_fit_means, capture=training.references, seed=model_config['seed'],
            epsilon=init['epsilon_initialization_only'], profile_perturbation=init['profile_perturbation'])
        ledger.add('fit_mean_initializations')
        ledger.add('original_ridge_anchors_after_initialization')
        fit_dir = Path(output)/'fit_work'/arm['id']
        fit_dir.mkdir(parents=True, exist_ok=False)
        latest, costs, caches = {}, {}, None
        optimizer = None
        if not observed:
            p = proposal['bp_proposal']
            groups = [{'params': list(learner.head.parameters()), 'lr': p['head_lr']},
                      {'params': list(encoder.fusion.parameters()), 'lr': p['fusion_lr']}]
            late = [v for n, v in encoder.named_parameters() if n.startswith('backbone.') and v.requires_grad]
            if late:
                groups.append({'params': late, 'lr': p['late_lr']})
            optimizer = torch.optim.AdamW(groups, weight_decay=p['weight_decay'])
            ledger.add('actual_optimizer_constructors')
        obj = proposal['fit_objective_proposal']
        options = dict(kappa=obj['kappa'], beta=obj['beta'], image_ridge=obj['image_ridge'],
                       head_ridge=obj['head_ridge'], references=anchor)

        def checkpoint(outcome, index):
            slot = fit_dir/('accepted_slot' + str(index % 2))
            _clean_slot(slot, fit_dir)
            began = time.monotonic()
            metadata = persistence.save_h_only(learner, slot, fit_ancestry={
                'fit_id': arm['id'], 'run_id': permit.card_id, 'method_id': 'native_execution_v001',
                'evidence_kind': 'adaptive_engineering', 'config_sha256': permit.card_id,
                'source_ids': [permit.case(c)['source_key'] for c in FIT_CASES], 'seed': model_config['seed']})
            latest.update(artifact_dir=slot, metadata=file_pin(metadata), step=index)
            json_write(fit_dir/'latest_accepted.json', {
                'card_id': permit.card_id, 'arm_id': arm['id'], 'step': index,
                'metadata': latest['metadata'], 'status': 'INITIALIZED' if outcome is None else outcome.status,
                'storage_policy': 'Two rolling slots; publish pointer only after complete H-only save; no trainer-resume claim'}, exclusive=False)
            ledger.add('accepted_checkpoint_exports')
            ledger.add('checkpoint_export_seconds', time.monotonic()-began)
            if outcome is not None:
                record = dict(step=index, status=outcome.status, objective=outcome.objective,
                    accepted_head=outcome.accepted_head, accepted_image=outcome.accepted_image,
                    history=outcome.history, diagnostics=outcome.diagnostics)
                with (fit_dir/'history.jsonl').open('ab') as stream:
                    stream.write(json.dumps(record, allow_nan=False).encode()+b'\n')
            self.runtime.check()

        def step(index):
            nonlocal caches
            self.runtime.stage('fit_' + arm['id'] + '_step' + str(index+1))
            if observed:
                p = proposal['observed_proposal']
                solver_budget = numeric.SolverBudget(time_limit_seconds=max(.001, budget.seconds-(time.monotonic()-start)),
                    max_root_evaluations=p['existing_bias_root_max_evaluations'], max_cg_iterations=p['max_CG_iterations_per_solve'],
                    max_damping_attempts=p['max_damping_attempts'], max_line_trials=p['max_head_trials'],
                    max_head_steps=p['head_steps_per_outer'], initial_tau=p['initial_tau'], cg_rtol=p['cg_rtol'])
                class PersistentLedger(numeric.WorkLedger):
                    def add(inner, name, amount=1):
                        super().add(name, amount)
                        json_write(fit_dir/'numeric_partial_cost.json', {
                            'card_id': permit.card_id, 'arm_id': arm['id'], 'outer': index+1,
                            'counts': inner.snapshot(), 'last_disk_checkpoint_step': latest.get('step'),
                            'hard_interrupt_note': 'Latest committed H-only checkpoint retained; in-flight inner q is not advertised as saved'}, exclusive=False)
                def solve(problem, state, **kwargs):
                    return numeric.solve_head(problem, state, ledger=PersistentLedger(), **kwargs)
                api = SimpleNamespace(HeadState=numeric.HeadState, HeadProblem=numeric.HeadProblem, solve_head=solve)
                result = training.observed_step(learner, context.batch, budget=budget, solver_budget=solver_budget,
                    solver_api=api, caches=caches, ledger=costs, max_image_trials=p['max_image_trials'], **options)
            else:
                result = training.bp_step(learner, context.batch, budget=budget, optimizer=optimizer,
                    caches=caches, ledger=costs, **options)
            caches = result.caches
            json_write(fit_dir/'cost_latest.json', {'card_id': permit.card_id, 'budget': budget.report(), 'costs': costs}, exclusive=False)
            return result

        try:
            loop = finite_steps(step, maximum=count, budget=budget, checkpoint=checkpoint, ledger=ledger,
                                default_status='MAX_OUTER' if observed else 'MAX_STEPS')
            valid = loop.status in VALID_LIMITS or loop.status in SUCCESS_STEPS or loop.status == 'PASS'
            details = {'loop_status': loop.status, 'steps': loop.steps, 'initialized': init_metadata,
                'original_anchors_after_initialization': True, 'fitting_case_ids': list(FIT_CASES),
                'budget': budget.report(), 'costs': costs, 'fit_total_seconds': time.monotonic()-start,
                'optimization_limited': loop.status in VALID_LIMITS, 'joint_optimum_claim': False,
                'trainer_continuation_demonstrated': False, 'rolling_checkpoint_retention': 'Latest two complete accepted H-only states plus full objective/cost history'}
            return {'artifact_dir': latest['artifact_dir'], 'status': loop.status, 'state_valid': valid, 'details': details}
        finally:
            self._fitted.add(arm['id'])
            caches = optimizer = anchor = learner = encoder = backbone = None
            gc.collect(); self.runtime.release()

    def close_fitting(self, context):
        self._fit_data = None
        gc.collect()

    def predict(self, arm, model_result, case_id, permit, output, ledger):
        require_real(permit, 'fit_predict_score')
        _arm(permit, arm)
        from virtualst.he_st_native_learner_v001.persistence import load_h_only
        from virtualst.he_st_native_learner_v001.contracts import LearnerBudget
        from .adapter import load_image
        self.runtime.stage('prediction_' + arm['id'] + '_' + case_id)
        if self._prediction_arm != arm['id']:
            self._prediction = None; self.runtime.release()
            self._prediction = load_h_only(model_result['artifact_dir'],
                backbone_factory=lambda ref: self.runtime.load_base(), device='cuda:0',
                expected_base_reference=self.runtime.loader.base_reference(), expected_gene_ids=permit.card['panel']['gene_ids'],
                ledger={})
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

    def load_held(self, case_id, prediction_metadata, permit, gate, ledger):
        require_real(permit, 'fit_predict_score')
        from .adapter import bind_prediction, load_counts
        binding = bind_prediction(permit, case_id, prediction_metadata)
        return load_counts(permit, binding, purpose='score', gate=gate, ledger=ledger)

    def close(self):
        self._prediction = self._fit_data = None
        self._prediction_arm = None
        gc.collect()
        if self.runtime is not None and not self.runtime.closed:
            self.runtime.release(); self.runtime.close()
