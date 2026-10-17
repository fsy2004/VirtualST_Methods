"""Finite fake integration: shared updates, accepted checkpoints and deadlines."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import virtualst.he_st_native_solver_v001 as numeric
from virtualst.he_st_native_learner_v001.contracts import Example, GlobalBatch, BudgetExceeded
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
from virtualst.he_st_native_learner_v001 import training
from virtualst.he_st_native_learner_v001.streaming import collect, objective, two_pass_gradients, SelectedStateMismatch
from virtualst.he_st_native_learner_v001 import persistence
from test_encoder import make_encoder, make_image, make_budget, COUNTS as ENCODER_COUNTS

COUNTS = {'fake_learners': 0, 'optimizer_constructors': 0, 'optimizer_step_calls': 0,
          'stub_solver_calls': 0, 'actual_numeric_solver_calls': 0}
OUTCOMES = []
BUDGETS = []


def fixture(arm='profile'):
    image1 = make_image(image_id='section1', source_id='source1')
    image2 = make_image(image_id='section2', source_id='source2', width=35, height=28,
                        centers_xy=[[3., 4.], [30., 10.]])
    y1 = np.array([[3., 0., 1.], [1., np.nan, 2.]])
    y2 = np.array([[0., 2., 1.], [2., 1., 0.]])
    batch = GlobalBatch((Example(image1, y1, np.isfinite(y1), np.array([.2, .3])),
                         Example(image2, y2, np.isfinite(y2), np.array([.1, .4]))), ('g1', 'g2', 'g3'))
    COUNTS['fake_learners'] += 1
    learner = NativeLearner(make_encoder(seed=71, hidden=3), batch.gene_ids, arm=arm, seed=101)
    budget = make_budget(seconds=45., max_late_calls=300, max_prefix_calls=100,
                         max_backwards=150, max_updates=10, max_trials=50,
                         max_root=256, max_cg=256, max_head=16)
    BUDGETS.append(budget)
    return learner, batch, budget


def solver_options():
    return numeric.SolverBudget(time_limit_seconds=10., max_root_evaluations=24,
        max_root_iterations=12, max_cg_iterations=24, max_damping_attempts=1,
        max_line_trials=5, max_head_steps=1, fallback_gradient=True)


def record(outcome, budget):
    OUTCOMES.append({'status': outcome.status, 'accepted_head': outcome.accepted_head,
                     'accepted_image': outcome.accepted_image, 'ledger': copy.deepcopy(outcome.ledger),
                     'budget': budget.report(), 'history': outcome.history})


class SharedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_global_batch_offsets_fixed_weights_and_single_update_both_arms(self):
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                learner, batch, budget = fixture(arm)
                np.testing.assert_array_equal(batch.weights, [.2, .3, .1, .4])
                self.assertEqual(batch.operator.n_supports, 4)
                self.assertEqual(batch.offsets[1][1], batch.examples[0].image.geometry.operator.n_atoms)
                COUNTS['optimizer_constructors'] += 1
                optimizer = torch.optim.SGD([p for p in learner.parameters() if p.requires_grad], lr=.01)
                original_step, original_features = optimizer.step, learner.encoder.features
                seen_images = []

                def features(image, *args, **kwargs):
                    if kwargs.get('grad'):
                        seen_images.append(image.geometry.image_id)
                    return original_features(image, *args, **kwargs)

                def step(*args, **kwargs):
                    self.assertEqual(set(seen_images), {'section1', 'section2'})
                    COUNTS['optimizer_step_calls'] += 1
                    return original_step(*args, **kwargs)

                ledger = {}
                with patch.object(learner.encoder, 'features', features), patch.object(optimizer, 'step', step):
                    out = training.bp_step(learner, batch, budget=budget, optimizer=optimizer,
                                           ledger=ledger, gene_chunk=1)
                record(out, budget)
                self.assertEqual(out.status, 'COMPLETE_UPDATE')
                self.assertEqual(ledger['optimizer_steps'], 1)
                self.assertEqual(budget.counts['updates'], 1)
                self.assertGreaterEqual(budget.counts['backwards'], len(seen_images))

    def test_incomplete_BP_restores_optimizer_and_all_shared_parameters(self):
        learner, batch, budget = fixture()
        anchor = learner.selected_state_dict()
        COUNTS['optimizer_constructors'] += 1
        optimizer = torch.optim.SGD([p for p in learner.parameters() if p.requires_grad], lr=.02, momentum=.9)
        optimizer_before = copy.deepcopy(optimizer.state_dict())
        original_step = optimizer.step

        def interrupted(*args, **kwargs):
            COUNTS['optimizer_step_calls'] += 1
            original_step(*args, **kwargs)
            raise BudgetExceeded('TIME_LIMIT', 'injected after optimizer mutation')

        with patch.object(optimizer, 'step', interrupted):
            out = training.bp_step(learner, batch, budget=budget, optimizer=optimizer)
        record(out, budget)
        self.assertEqual(out.status, 'TIME_LIMIT')
        self.assertFalse(out.accepted_image)
        self.assertEqual(optimizer.state_dict(), optimizer_before)
        for name, value in learner.selected_state_dict().items():
            torch.testing.assert_close(value, anchor[name], rtol=0, atol=0)

    def test_numeric_CPU64_head_and_checked_image_block_integration(self):
        learner, batch, budget = fixture()
        anchor = training.references(learner)
        caches = learner.make_caches(batch, budget=budget)
        first = collect(learner, batch, caches, budget=budget, retain_h=True)
        start = objective(learner, batch, first, beta=.01)
        COUNTS['actual_numeric_solver_calls'] += 1
        out = training.observed_step(learner, batch, budget=budget, solver_budget=solver_options(),
            caches=caches, references=anchor, initial_image_step=.02, max_image_trials=3)
        record(out, budget)
        self.assertTrue(out.accepted_head)
        self.assertIn(out.status, ('COMPLETE_BLOCK', 'STALLED_LINE_SEARCH', 'IMAGE_GRADIENT_ZERO', 'NUMERICAL_PLATEAU'))
        self.assertLessEqual(out.objective, start + 1e-8)
        self.assertGreater(out.ledger.get('numeric_root_evaluations', 0), 0)
        self.assertEqual(learner.head.alpha.dtype, torch.float64)
        self.assertEqual(learner.head.alpha.device.type, 'cpu')
        if out.status == 'COMPLETE_BLOCK':
            self.assertIn('fresh_final', out.diagnostics)
            self.assertFalse(out.diagnostics['joint_stationarity_claim'])

    def test_post_numeric_deadline_keeps_accepted_q_without_fresh_work(self):
        learner, batch, budget = fixture()
        now = [0.]
        budget.clock, budget.started = lambda: now[0], 0.
        before = learner.selected_state_dict()
        real_penalty = training.penalty
        calls = {'penalty': 0, 'diagnostics': 0}

        def counted_penalty(*args, **kwargs):
            if now[0] >= budget.seconds:
                self.fail('No fresh penalty may run after numeric TIME_LIMIT')
            calls['penalty'] += 1
            return real_penalty(*args, **kwargs)

        def solve(problem, state, **kwargs):
            COUNTS['stub_solver_calls'] += 1
            alpha = state.alpha.copy(); alpha[-1] += .1
            accepted = numeric.HeadState(alpha, state.W, state.eta)
            evaluation = problem.evaluate(accepted)
            now[0] = 100.
            return numeric.StepResult(accepted, 'TIME_LIMIT', evaluation.objective, (),
                {'accepted_bias_updates': 1}, evaluation, .1, True)

        api = SimpleNamespace(HeadState=numeric.HeadState, HeadProblem=numeric.HeadProblem, solve_head=solve)
        with patch.object(training, 'penalty', counted_penalty), \
             patch.object(numeric.HeadProblem, 'diagnostics', side_effect=AssertionError('post-deadline diagnostic')):
            out = training.observed_step(learner, batch, budget=budget, solver_budget=solver_options(), solver_api=api)
        record(out, budget)
        self.assertEqual(out.status, 'TIME_LIMIT')
        self.assertTrue(out.accepted_head)
        self.assertEqual(calls['penalty'], 1)
        torch.testing.assert_close(learner.head.alpha[-1], before['head.alpha'][-1] + .1, rtol=0, atol=0)
        for name, value in learner.selected_state_dict().items():
            if name.startswith('encoder.'):
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertNotIn('fresh_final', out.diagnostics)
        self.assertIsNone(out.feature_pass)

    def test_rejected_image_trial_preserves_new_head_and_old_phi(self):
        learner, batch, budget = fixture()
        before = learner.selected_state_dict()
        real_collect = training.collect
        calls = [0]

        def solve(problem, state, **kwargs):
            COUNTS['stub_solver_calls'] += 1
            alpha = state.alpha.copy(); alpha[-1] += .1
            accepted = numeric.HeadState(alpha, state.W, state.eta)
            evaluation = problem.evaluate(accepted)
            return numeric.StepResult(accepted, 'MAX_HEAD', evaluation.objective, (), {}, evaluation, .1, True)

        def fail_trial(*args, **kwargs):
            calls[0] += 1
            if calls[0] > 1:
                raise ValueError('injected nonfinite trial only')
            return real_collect(*args, **kwargs)

        api = SimpleNamespace(HeadState=numeric.HeadState, HeadProblem=numeric.HeadProblem, solve_head=solve)
        with patch.object(training, 'collect', fail_trial):
            out = training.observed_step(learner, batch, budget=budget, solver_budget=solver_options(),
                solver_api=api, max_image_trials=1)
        record(out, budget)
        self.assertEqual(out.status, 'STALLED_LINE_SEARCH')
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        self.assertIsNone(out.feature_pass)
        torch.testing.assert_close(learner.head.alpha[-1], before['head.alpha'][-1] + .1, rtol=0, atol=0)
        for name, value in learner.selected_state_dict().items():
            if name.startswith('encoder.'):
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_H_only_prediction_equals_shared_native_collection_without_examples(self):
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                learner, batch, budget = fixture(arm)
                caches = learner.make_caches(batch, budget=budget)
                native = collect(learner, batch, caches, budget=budget, gene_chunk=1).mu.numpy()
                predicted = np.concatenate([learner.predict(e.image, budget=budget, gene_chunk=1) for e in batch.examples])
                np.testing.assert_allclose(native, predicted, rtol=1e-13, atol=1e-13)

    def test_final_profile_and_MIL_selected_reload_on_NEW_image_geometry(self):
        scratch = Path(__file__).resolve().parents[2] / 'work/method_construction_20261016/he_st_native_learner_v001/root_checks/tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory(dir=scratch) as temp:
                learner, batch, budget = fixture(arm)
                before_calls = ENCODER_COUNTS['fake_full_forwards']
                persistence.save_h_only(learner, Path(temp) / 'selected', fit_ancestry={
                    'fit_id': 'constructed_no_fit_' + arm, 'evidence_kind': 'primitive_fake_check', 'seed': 101})

                def factory(base_reference):
                    self.assertEqual(base_reference, learner.encoder.base_reference)
                    return make_encoder(seed=71, hidden=3).backbone

                loaded = persistence.load_h_only(Path(temp) / 'selected', backbone_factory=factory,
                    expected_base_reference=learner.encoder.base_reference, expected_gene_ids=batch.gene_ids)
                self.assertEqual(ENCODER_COUNTS['fake_full_forwards'], before_calls)
                new_image = make_image(image_id='NEW_unseen_constructed_geometry', source_id='NEW_source',
                    width=42, height=35, centers_xy=[[2., 2.], [37., 30.]])
                fresh_budget = make_budget(max_late_calls=100, max_prefix_calls=100)
                BUDGETS.append(fresh_budget)
                left = learner.predict(new_image, budget=fresh_budget, gene_chunk=1)
                right = loaded.predict(new_image, budget=fresh_budget, gene_chunk=1)
                np.testing.assert_array_equal(left, right)
                self.assertFalse(right.flags.writeable)
                self.assertEqual(loaded.head.D.dtype if arm == 'mil' else loaded.head.alpha.dtype, torch.float64)

    def test_replay_byte_hash_work_constant_in_window_count_and_raw_mutation_rejected(self):
        learner, batch, budget = fixture()
        ledger = {}
        two_pass_gradients(learner, batch, budget=budget, ledger=ledger)
        self.assertLessEqual(ledger['selected_state_hash_calls'], 6)
        self.assertGreaterEqual(ledger['selected_state_version_checks'], len(batch.examples))
        original_fields = learner.head.fields
        mutated = [False]

        def changed_fields(h, *args, **kwargs):
            result = original_fields(h, *args, **kwargs)
            if h.requires_grad and not mutated[0]:
                learner.head.alpha.data[-1] += .1  # deliberately bypass Tensor._version
                mutated[0] = True
            return result

        fresh = make_budget(max_backwards=100, max_late_calls=100)
        BUDGETS.append(fresh)
        with patch.object(learner.head, 'fields', changed_fields):
            with self.assertRaises(SelectedStateMismatch):
                two_pass_gradients(learner, batch, budget=fresh)

    def test_CPU64_head_rejects_accidental_parameter_recast(self):
        for arm in ('profile', 'mil'):
            learner, _, _ = fixture(arm)
            learner.head.float()
            with self.assertRaisesRegex(ValueError, 'CPU64'):
                learner.head.fields(torch.ones((2, learner.encoder.feature_width), dtype=torch.float64))

    def test_frozen_pooled_and_frozen_unpooled_controls_and_selected_reload(self):
        image = make_image(image_id='control_image')
        scratch = Path(__file__).resolve().parents[2] / 'work/method_construction_20261016/he_st_native_learner_v001/root_checks/tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        for retention in ('patch', 'cls_broadcast'):
            with self.subTest(retention=retention), tempfile.TemporaryDirectory(dir=scratch) as temp:
                original = make_encoder(seed=71, hidden=3)
                encoder = WindowEncoder(original.backbone, hidden=3, seed=71,
                    token_retention=retention, adapt_late=False)
                budget, ledger = make_budget(max_backwards=20), {}
                BUDGETS.append(budget)
                cache = encoder.prefix_cache(image, budget=budget, ledger=ledger)
                window = image.geometry.windows[0]
                h = encoder.features(image, window, cache, grad=True, budget=budget, ledger=ledger)
                if retention == 'cls_broadcast':
                    torch.testing.assert_close(h, h[0:1].expand_as(h), rtol=0, atol=0)
                else:
                    self.assertGreater(float((h.detach() - h.detach()[0]).abs().max()), 1e-8)
                budget.consume('backwards')
                ledger['control_backwards'] = 1
                h[:, :-1].sum().backward()
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in encoder.backbone.parameters()))
                self.assertGreater(float(encoder.fusion[0].weight.grad.abs().sum()), 0.)
                self.assertTrue(all(name.startswith('fusion.') for name, _ in encoder.selected_named_parameters()))
                COUNTS['fake_learners'] += 1
                learner = NativeLearner(encoder, ('g1', 'g2', 'g3'), seed=101)
                persistence.save_h_only(learner, Path(temp) / 'control', fit_ancestry={'fit_id': 'constructed_control_no_fit'})
                loaded = persistence.load_h_only(Path(temp) / 'control',
                    backbone_factory=lambda ref: make_encoder(seed=71, hidden=3).backbone)
                self.assertEqual(loaded.encoder.token_retention, retention)
                self.assertIs(loaded.encoder.adapt_late, False)
                self.assertTrue(all(not p.requires_grad for p in loaded.encoder.backbone.parameters()))
                new_image = make_image(image_id='NEW_control_geometry', width=35, height=35,
                                       centers_xy=[[1., 1.], [30., 30.]])
                np.testing.assert_array_equal(learner.predict(new_image, budget=budget), loaded.predict(new_image, budget=budget))
                OUTCOMES.append({'status': 'CONTROL_CHECK_PASS', 'retention': retention,
                                 'budget': budget.report(), 'ledger': ledger,
                                 'accepted_head': False, 'accepted_image': False, 'history': []})

    def test_fresh_observed_evaluation_deadline_blocks_new_image_derivative(self):
        learner, batch, budget = fixture()
        now, solved, calls = [0.], [False], {'cotangent': 0}
        budget.clock, budget.started = lambda: now[0], 0.

        class TimedProblem(numeric.HeadProblem):
            def evaluate(self, state):
                value = super().evaluate(state)
                if solved[0]:
                    now[0] = 100.
                return value

            def image_cotangent(self, *args, **kwargs):
                calls['cotangent'] += 1
                return super().image_cotangent(*args, **kwargs)

        def solve(problem, state, **kwargs):
            COUNTS['stub_solver_calls'] += 1
            alpha = state.alpha.copy(); alpha[-1] += .1
            accepted = numeric.HeadState(alpha, state.W, state.eta)
            evaluation = problem.evaluate(accepted)
            solved[0] = True
            return numeric.StepResult(accepted, 'MAX_HEAD', evaluation.objective, (), {}, evaluation, .1, True)

        api = SimpleNamespace(HeadState=numeric.HeadState, HeadProblem=TimedProblem, solve_head=solve)
        out = training.observed_step(learner, batch, budget=budget, solver_budget=solver_options(), solver_api=api)
        record(out, budget)
        self.assertEqual(out.status, 'TIME_LIMIT')
        self.assertTrue(out.accepted_head)
        self.assertEqual(calls['cotangent'], 0)
        self.assertEqual(budget.counts['backwards'], 0)
        self.assertIsNone(out.feature_pass)

    def test_expired_entry_does_not_snapshot_or_touch_optimizer(self):
        learner, batch, budget = fixture()
        budget.clock, budget.started = lambda: 100., 0.
        optimizer = SimpleNamespace(state_dict=lambda: self.fail('Expired entry touched optimizer'))
        with patch.object(learner, 'selected_state_dict', side_effect=AssertionError('expired snapshot')):
            bp = training.bp_step(learner, batch, budget=budget, optimizer=optimizer)
            observed = training.observed_step(learner, batch, budget=budget, solver_budget=solver_options())
        self.assertEqual(bp.status, 'TIME_LIMIT')
        self.assertEqual(observed.status, 'TIME_LIMIT')
        self.assertFalse(bp.accepted_image or observed.accepted_head)


if __name__ == '__main__':
    unittest.main(verbosity=2)
