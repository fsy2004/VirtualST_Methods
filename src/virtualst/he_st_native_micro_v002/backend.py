"""Explicit v002 construction/transactions; frozen count objective and solver reused."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import time

from virtualst.he_st_native_micro_v001.backend import MicroBackend as FrozenMicroBackend, initial_objective
from virtualst.he_st_native_execution_v001.backend import _arm, initialize_and_anchor
from virtualst.he_st_native_execution_v001.contracts import ExecutionError, json_write
from virtualst.he_st_native_execution_v001.runtime import require_real
from . import METHOD_ID, AUDIT_RESERVE_SECONDS
from .artifacts import VALID_STATES
from .export import save_verified, finalize_provenance, load_verified


def _clean_slot(slot, root):
    slot, root = Path(slot), Path(root).resolve()
    if (slot.is_symlink() or (hasattr(slot, 'is_junction') and slot.is_junction())
            or not slot.resolve().is_relative_to(root) or slot.resolve() == root):
        raise ExecutionError('UNSAFE_CHECKPOINT_PATH')
    if not slot.exists():
        return
    allowed = {'metadata.json', 'state.npz', 'training_provenance.json', 'training_provenance.json.tmp'}
    if any(path.name not in allowed or not path.is_file() or path.is_symlink() for path in slot.iterdir()):
        raise ExecutionError('UNEXPECTED_CHECKPOINT_CONTENTS')
    for path in slot.iterdir():
        path.unlink()
    slot.rmdir()


class MicroBackend(FrozenMicroBackend):
    def fit(self, arm, context, permit, output, ledger):
        require_real(permit, 'fit_predict_score'); _arm(permit, arm)
        if self.runtime is None or context is not self._fit_data or arm['id'] in self._fitted:
            raise ExecutionError('FITTING_ORDER')
        from virtualst.he_st_native_learner_v001.model import NativeLearner
        from virtualst.he_st_native_learner_v001.contracts import LearnerBudget
        from virtualst.he_st_native_learner_v001.training import references
        from virtualst.he_st_native_initialization_v001 import initialize_fit_means
        import virtualst.he_st_native_solver_v001 as numeric
        from .cache import SafeWindowEncoder
        from . import transactions
        proposal, limits = permit.card['proposal'], permit.card['limits']
        began = time.monotonic()
        observed = arm['id'] == 'adapted_profile_observed'
        maximum = proposal['observed_proposal']['max_outer'] if observed else proposal['bp_proposal']['max_updates']
        W = sum(len(example.image.geometry.windows) for example in context.batch.examples)
        p = proposal['observed_proposal']
        budget = LearnerBudget(seconds=limits['fit_wall_seconds_per_arm'], max_bytes=limits['process_RSS_bytes'],
            max_prefix_calls=W, max_late_calls=W*(maximum*20+4),
            max_backwards=maximum*(W*max(1, (len(context.batch.gene_ids)+31)//32)+4),
            max_updates=maximum, max_trials=maximum*(p['max_head_trials']+p['max_image_trials']),
            max_outer=maximum, max_head=maximum*p['head_steps_per_outer'],
            max_root=maximum*p['existing_bias_root_max_evaluations'],
            max_cg=maximum*p['max_CG_iterations_per_solve']*p['max_damping_attempts'])
        budget.started = began
        self.runtime.stage('v002_fit_'+arm['id'])
        backbone = self.runtime.load_base()
        model = proposal['model_proposal']
        encoder = SafeWindowEncoder(backbone, hidden=model['hidden'], device='cuda:0', seed=model['seed'],
            base_reference=self.runtime.loader.base_reference(), token_retention=arm['token_retention'], adapt_late=arm['adapt_late'])
        learner = NativeLearner(encoder, context.batch.gene_ids, arm=arm['arm'], K=model['K'], seed=model['seed'])
        initial, anchor = initialize_and_anchor(learner, context.means, initialize=initialize_fit_means,
            capture=references, seed=model['seed'], epsilon=proposal['initialization']['epsilon_initialization_only'],
            profile_perturbation=proposal['initialization']['profile_perturbation'])
        ledger.add('fit_mean_initializations'); ledger.add('original_ridge_anchors_after_initialization')
        fit_dir = Path(output)/'fit_work'/arm['id']; fit_dir.mkdir(parents=True, exist_ok=False)
        costs, latest, caches = {}, {}, None
        optimizer = None
        if not observed:
            bp = proposal['bp_proposal']
            groups = [dict(params=list(learner.head.parameters()), lr=bp['head_lr']),
                dict(params=list(encoder.fusion.parameters()), lr=bp['fusion_lr'])]
            late = [value for name, value in encoder.named_parameters() if name.startswith('backbone.') and value.requires_grad]
            if late:
                groups.append(dict(params=late, lr=bp['late_lr']))
            optimizer = self.runtime.torch.optim.AdamW(groups, weight_decay=bp['weight_decay'])
            ledger.add('actual_optimizer_constructors')
        counts = dict(executed_bp_updates=0, committed_bp_updates=0, committed_head_updates=0, committed_image_updates=0)
        def execution(status, candidate='VERIFIED', retained=None, counter=None):
            return dict(final_status=status, candidate_status=candidate,
                retained_verified_step=latest.get('step', 0) if retained is None else retained,
                audit_reserve_seconds=int(AUDIT_RESERVE_SECONDS), **(counts if counter is None else counter))
        def checkpoint(current, commit, original_budget, local_ledger):
            original_budget.check()
            number = latest.get('sequence', -1)+1
            slot = fit_dir/('accepted_slot'+str(number % 2)); _clean_slot(slot, fit_dir)
            proposed_counts = dict(counts)
            kind = commit['kind']
            key = {'BP_VERIFIED': 'committed_bp_updates', 'HEAD_VERIFIED': 'committed_head_updates',
                'IMAGE_VERIFIED': 'committed_image_updates'}.get(kind)
            if key:
                proposed_counts[key] += 1
            proposed_counts['executed_bp_updates'] = int(costs.get('executed_bp_updates', 0))
            saved = save_verified(current, slot, permit, arm['id'], commit,
                execution(kind, retained=commit['step'], counter=proposed_counts), budget=original_budget, ledger=local_ledger)
            original_budget.check()
            pointer = dict(card_id=permit.card_id, arm_id=arm['id'], sequence=number, step=commit['step'],
                commit=saved['commit'], artifact_dir=slot.relative_to(Path(output)).as_posix())
            previous_latest, previous_counts = dict(latest), dict(counts)
            pointer_path = fit_dir/'latest_accepted.json'
            previous_pointer = json.loads(pointer_path.read_text()) if pointer_path.exists() else None
            class PreparedCheckpoint:
                def publish(inner):
                    json_write(pointer_path, pointer, exclusive=False)
                    counts.update(proposed_counts)
                    latest.update(saved, step=commit['step'], sequence=number)
                    with (fit_dir/'commit_history.jsonl').open('ab') as stream:
                        stream.write(json.dumps(dict(event='PUBLISHED_PENDING_FINAL_BUDGET_CHECK', **pointer), allow_nan=False).encode()+b'\n')
                    ledger.add('accepted_checkpoint_export_publications')
                def rollback(inner):
                    latest.clear(); latest.update(previous_latest)
                    counts.clear(); counts.update(previous_counts)
                    if previous_pointer is None:
                        if pointer_path.exists():
                            pointer_path.unlink()
                    else:
                        json_write(pointer_path, previous_pointer, exclusive=False)
                    with (fit_dir/'commit_history.jsonl').open('ab') as stream:
                        stream.write(json.dumps(dict(event='PUBLICATION_ROLLED_BACK', commit_id=pointer['commit']['commit_id']), allow_nan=False).encode()+b'\n')
                    ledger.add('checkpoint_publication_rollbacks')
            return PreparedCheckpoint()
        obj = proposal['fit_objective_proposal']
        options = dict(kappa=obj['kappa'], beta=obj['beta'], image_ridge=obj['image_ridge'], head_ridge=obj['head_ridge'], references=anchor)
        status, candidate, outcome, steps = 'MAX_OUTER' if observed else 'MAX_STEPS', 'VERIFIED', None, 0
        initial_score = initial_objective(context, arm, proposal)
        try:
            budget.check()
            encoder.bind_batch(context.batch, budget=budget, ledger=costs)
            fence = encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=costs)
            commit = dict(schema='virtualst.native_micro_verified_commit.v002', kind='INITIAL_VERIFIED', step=0,
                verified=True, selected_state_sha256=transactions.selected_state_digest(learner), fence=fence)
            from virtualst.he_st_native_execution_v001.contracts import digest
            commit['commit_id'] = digest(commit)
            prepared = checkpoint(learner, commit, budget, costs)
            try:
                budget.check(); prepared.publish(); budget.check()
            except BaseException:
                prepared.rollback()
                raise
            for index in range(maximum):
                if budget.seconds-(budget.clock()-budget.started) <= AUDIT_RESERVE_SECONDS:
                    status, candidate = 'TIME_LIMIT', 'UNVERIFIED_CAP'; break
                self.runtime.stage('v002_fit_'+arm['id']+'_step'+str(index+1))
                if observed:
                    solver_budget = numeric.SolverBudget(time_limit_seconds=max(.001, budget.seconds-(budget.clock()-budget.started)-10.),
                        max_root_evaluations=p['existing_bias_root_max_evaluations'], max_cg_iterations=p['max_CG_iterations_per_solve'],
                        max_damping_attempts=p['max_damping_attempts'], max_line_trials=p['max_head_trials'],
                        max_head_steps=p['head_steps_per_outer'], initial_tau=p['initial_tau'], cg_rtol=p['cg_rtol'])
                    class PersistentLedger(numeric.WorkLedger):
                        def add(inner, name, amount=1):
                            super().add(name, amount)
                            json_write(fit_dir/'numeric_partial_cost.json', dict(card_id=permit.card_id, arm_id=arm['id'],
                                outer=index+1, counts=inner.snapshot(), last_verified_step=latest.get('step')), exclusive=False)
                    def solve(problem, state, **kwargs):
                        return numeric.solve_head(problem, state, ledger=PersistentLedger(), **kwargs)
                    api = SimpleNamespace(HeadState=numeric.HeadState, HeadProblem=numeric.HeadProblem, solve_head=solve)
                    outcome = transactions.observed_step(learner, context.batch, budget=budget, solver_budget=solver_budget,
                        solver_api=api, caches=caches, ledger=costs, max_image_trials=p['max_image_trials'],
                        commit_callback=checkpoint, step_index=index+1, **options)
                else:
                    outcome = transactions.bp_step(learner, context.batch, budget=budget, optimizer=optimizer,
                        caches=caches, ledger=costs, commit_callback=checkpoint, step_index=index+1, **options)
                caches, steps = outcome.caches, index+1
                counts['executed_bp_updates'] = int(costs.get('executed_bp_updates', 0))
                candidate = outcome.diagnostics.get('candidate_status', 'VERIFIED')
                json_write(fit_dir/'cost_latest.json', dict(card_id=permit.card_id, budget=budget.report(), costs=costs), exclusive=False)
                with (fit_dir/'history.jsonl').open('ab') as stream:
                    stream.write(json.dumps(dict(step=steps, status=outcome.status, objective=outcome.objective,
                        accepted_head=outcome.accepted_head, accepted_image=outcome.accepted_image,
                        history=outcome.history, diagnostics=outcome.diagnostics), allow_nan=False).encode()+b'\n')
                ledger.event('FIT_STEP', step=steps, status=outcome.status,
                    accepted_head=outcome.accepted_head, accepted_image=outcome.accepted_image)
                if outcome.status not in ('COMPLETE_UPDATE', 'COMPLETE_BLOCK', 'NUMERICAL_PLATEAU'):
                    status = outcome.status; break
            if status not in VALID_STATES or not latest or not encoder.is_valid:
                raise ExecutionError('INVALID_FINAL_VERIFIED_STATE', status)
            terminal = execution(status, candidate)
            provenance = finalize_provenance(latest['artifact_dir'], terminal)
            details = dict(loop_status=status, steps=steps, initialized=initial, fitting_case_ids=list(('A1','B1','C1','D1')),
                original_anchors_after_initialization=True, budget=budget.report(), costs=costs,
                fit_total_seconds=time.monotonic()-began, training_method_id=METHOD_ID,
                last_verified_commit_id=provenance['last_verified']['commit_id'],
                last_verified_commit=provenance['last_verified'], last_verified_step=latest['step'],
                candidate_status=candidate, audit_reserve_seconds=10, execution_counts=terminal,
                cap_explanation='Only fenced/exported state is retained; work reserves10s within300s; unverified candidate discarded',
                initial_training_objective=initial_score,
                final_recorded_training_objective=None if outcome is None else outcome.objective,
                final_objective_provenance='Last StepOutcome; unavailable/stale after interruption is not refreshed',
                geometry=dict(supports=[len(e.image.geometry.support_ids) for e in context.batch.examples],
                    windows=[len(e.image.geometry.windows) for e in context.batch.examples]),
                optimization_limited=status not in ('PASS','CONVERGED'), joint_optimum_claim=False,
                trainer_continuation_demonstrated=False)
            return dict(artifact_dir=latest['artifact_dir'], status=status, state_valid=True, details=details)
        finally:
            self._fitted.add(arm['id'])
            caches = optimizer = anchor = learner = encoder = backbone = None
            gc.collect(); self.runtime.release()

    def predict(self, arm, model_result, case_id, permit, output, ledger):
        require_real(permit, 'fit_predict_score'); _arm(permit, arm)
        from virtualst.he_st_native_learner_v001.contracts import LearnerBudget
        from virtualst.he_st_native_micro_v001.adapter import load_image
        self.runtime.stage('v002_prediction_'+arm['id']+'_'+case_id)
        if self._prediction_arm != arm['id']:
            self._prediction = None; self.runtime.release()
            self._prediction = load_verified(model_result['artifact_dir'], permit, arm['id'],
                Path(output)/'deployment_v001_views'/arm['id'],
                backbone_factory=lambda ref: self.runtime.load_base(), device='cuda:0', ledger={},
                expected_base_reference=self.runtime.loader.base_reference())
            self._prediction_arm = arm['id']
            cfg = permit.card['proposal']['model_proposal']
            if (self._prediction.arm != arm['arm'] or self._prediction.encoder.token_retention != arm['token_retention']
                    or self._prediction.encoder.adapt_late is not arm['adapt_late']
                    or self._prediction.encoder.hidden != cfg['hidden'] or self._prediction.K != cfg['K']
                    or self._prediction.seed != cfg['seed']):
                raise ExecutionError('MODEL_ARM_CONFIG_MISMATCH')
        began = time.monotonic()
        case = load_image(permit, case_id, ledger=ledger); W = len(case.image.geometry.windows)
        budget = LearnerBudget(seconds=permit.card['limits']['prediction_seconds'], max_bytes=permit.card['limits']['process_RSS_bytes'],
            max_prefix_calls=W, max_late_calls=W, max_backwards=0, max_updates=0, max_trials=0,
            max_outer=0, max_head=0, max_root=0, max_cg=0); budget.started = began
        costs = {}; mean = self._prediction.predict(case.image, budget=budget, ledger=costs)
        self.runtime.check()
        return dict(mean=mean, support_ids=case.support_ids, gene_ids=case.gene_ids, source_key=case.source_key,
            input_identity=case.input_identity, image_identity=case.image_identity, geometry_identity=case.geometry_identity,
            neighbor_pairs=case.neighbor_pairs, cost=dict(budget=budget.report(), operations=costs))
