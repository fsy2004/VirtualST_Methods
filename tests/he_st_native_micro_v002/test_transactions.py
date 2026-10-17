"""Literal CPU transaction seams; no actual data, weights or fit campaign."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from virtualst.he_st_native_execution_v001.contracts import canonical, digest
from virtualst.he_st_native_learner_v001.contracts import BudgetExceeded, LearnerBudget
from virtualst.he_st_native_learner_v001 import training as old
from virtualst.he_st_native_micro_v002 import transactions as tx


def budget(now=None, **overrides):
    options = dict(seconds=300., max_bytes=10**6, max_prefix_calls=100,
        max_late_calls=100, max_backwards=100, max_updates=100, max_trials=100,
        max_outer=100, max_head=100, max_root=100, max_cg=100)
    options.update(overrides)
    if now is not None:
        options['clock'] = lambda: now[0]
    return LearnerBudget(**options)


class LiteralEncoder(nn.Module):
    def __init__(self, value=1.):
        super().__init__()
        self.fusion = nn.Linear(1, 1, bias=False)
        self.backbone = nn.Module()
        self.backbone.blocks = nn.ModuleList([nn.Identity() for _ in range(11)] + [nn.Linear(1, 1, bias=False)])
        self.backbone.norm = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.fill_(value)
        self.epoch, self.binds, self.fences = 0, [], []
        self.on_fence = None

    def selected_named_parameters(self):
        return iter(self.named_parameters())

    def bind_batch(self, batch, *, budget, ledger=None):
        budget.check()
        self.binds.append(budget)
        return self

    def commit_fence(self, kind, *, budget, ledger=None):
        self.fences.append((kind, budget))
        budget.check()
        if self.on_fence is not None:
            self.on_fence(kind, budget)
        budget.check()
        self.epoch += 1
        result = dict(schema='virtualst.native_micro_fence.v002', kind=kind, epoch=self.epoch,
            verified=True, frozen_prefix_sha256='a'*64, source_identity_sha256='b'*64,
            input_identity_sha256='c'*64, cache_identity_sha256='d'*64)
        result['fence_id'] = digest(result)
        return result


class LiteralLearner(nn.Module):
    arm = 'profile'

    def __init__(self, value=1.):
        super().__init__()
        self.encoder = LiteralEncoder(value)
        self.head = nn.Module()
        self.head.alpha = nn.Parameter(torch.tensor([1.], dtype=torch.float64))
        self.head.W = nn.Parameter(torch.tensor([[1.]], dtype=torch.float64))
        self.head.eta = nn.Parameter(torch.tensor([[1.]], dtype=torch.float64))
        self.snapshots = 0

    def selected_state_dict(self):
        self.snapshots += 1
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters()}

    def load_selected_state_dict(self, state):
        with torch.no_grad():
            for name, p in self.named_parameters():
                p.copy_(state[name])

    def state_identity(self, ledger=None):
        return tx.selected_state_digest(self)

    def make_caches(self, batch, *, budget, ledger=None):
        budget.check()
        return ()

    def iter_chunks(self, batch, caches, *, grad, budget, ledger=None):
        budget.check()
        total = sum(p.reshape(-1)[0].double() for p in self.encoder.parameters())
        h = torch.stack((total, torch.ones((), dtype=torch.float64)))[None]
        yield np.array([0], dtype=np.int64), h if grad else h.detach()


@dataclass
class State:
    alpha: np.ndarray
    W: np.ndarray
    eta: np.ndarray


@dataclass
class SolverOptions:
    time_limit_seconds: float = 100.
    max_head_steps: int = 1
    max_damping_attempts: int = 1
    max_root_evaluations: int = 8
    max_cg_iterations: int = 8
    max_line_trials: int = 8


BATCH = SimpleNamespace(operator=None, targets=None, observed=None, weights=None)


def solver_api(gradient=1., *, accepted=True, after_solve=None):
    class Problem:
        def __init__(self, h, *args, **kwargs):
            self.h = h

        def evaluate(self, state):
            return SimpleNamespace(objective=1.)

        def diagnostics(self, *args):
            return {'literal_diagnostics': True}

        def image_cotangent(self, *args):
            return np.array([[gradient, 0.]], dtype=np.float64)

    def solve(problem, state, *, budget, clock):
        result_state = State(state.alpha.copy() + (.1 if accepted else 0.), state.W.copy(), state.eta.copy())
        result = SimpleNamespace(state=result_state, status='MAX_HEAD', objective=1.,
            evaluation=problem.evaluate(result_state), damping=.1, accepted=accepted,
            history=[], ledger={'head_gradient_evaluations': 1, 'root_evaluations': 1})
        if after_solve is not None:
            after_solve()
        return result

    return SimpleNamespace(HeadState=State, HeadProblem=Problem, solve_head=solve)


def literal_collect(learner, batch, caches, *, budget, ledger=None, **kwargs):
    budget.check()
    h = next(learner.iter_chunks(batch, caches, grad=False, budget=budget, ledger=ledger))[1].numpy().copy()
    return SimpleNamespace(h=h, literal=True)


def literal_gradients(learner, batch, *, budget, caches=None, ledger=None, **kwargs):
    budget.check()
    for index, p in enumerate(learner.parameters()):
        p.grad = torch.full_like(p, .2 + index * .01)
    return dict(caches=(), objective=1., forward=literal_collect(learner, batch, (), budget=budget),
                gradient_norms={name: float(p.grad.norm()) for name, p in learner.named_parameters()})


@contextmanager
def seams(*, trial_value=.5, collect=literal_collect):
    with patch.object(tx, 'collect', collect), \
         patch.object(tx, 'objective', side_effect=lambda *args, **kwargs: trial_value), \
         patch.object(tx, 'penalty', return_value=torch.tensor(0., dtype=torch.float64)), \
         patch.object(tx, 'two_pass_gradients', literal_gradients):
        yield


def assert_tree_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_tree_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_tree_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class TransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_optimizer_step_raise_is_attempted_not_executed_and_restores_state(self):
        learner = LiteralLearner()
        optimizer = torch.optim.AdamW(learner.parameters(), lr=.01)
        # Handwritten existing Adam state: no warmup/learning step is needed.
        for parameter in learner.parameters():
            optimizer.state[parameter] = dict(step=torch.tensor(3.),
                exp_avg=torch.ones_like(parameter)*.2, exp_avg_sq=torch.ones_like(parameter)*.3)
        before = learner.selected_state_dict()
        opt_before = deepcopy(optimizer.state_dict())
        calls, ledger = [], {}
        def raising_step():
            calls.append('attempt')
            parameter = next(learner.parameters())
            with torch.no_grad():
                parameter.add_(7.)
                optimizer.state[parameter]['exp_avg'].add_(5.)
                optimizer.state[parameter]['step'].add_(100.)
            optimizer.param_groups[0]['lr'] = .5
            raise ValueError('literal optimizer failure before successful return')
        with seams(), patch.object(optimizer, 'step', raising_step):
            outcome = tx.bp_step(learner, BATCH, budget=budget(), optimizer=optimizer, ledger=ledger)
        self.assertEqual(calls, ['attempt'])
        self.assertEqual(ledger['optimizer_step_attempts'], 1)
        self.assertEqual(ledger.get('optimizer_steps', 0), 0)
        self.assertEqual(ledger.get('executed_bp_updates', 0), 0)
        self.assertEqual(ledger.get('committed_bp_updates', 0), 0)
        self.assertEqual(outcome.diagnostics['executed_bp_updates'], 0)
        self.assertEqual(outcome.diagnostics['committed_bp_updates'], 0)
        self.assertEqual(outcome.diagnostics['verified_commits'], [])
        self.assertFalse(outcome.accepted_head or outcome.accepted_image)
        assert_tree_equal(self, before, learner.selected_state_dict())
        assert_tree_equal(self, opt_before, optimizer.state_dict())

    def test_selected_digest_exact_canonical_not_architecture(self):
        learner = LiteralLearner()
        expected = hashlib.sha256(b'virtualst.native_micro_selected_state.v002')
        state = learner.selected_state_dict()
        for name, tensor in sorted(state.items()):
            array = tensor.numpy()
            expected.update(canonical([name, array.dtype.name, list(array.shape)]))
            expected.update(array.astype(array.dtype.newbyteorder('<')).tobytes())
        self.assertEqual(tx.selected_state_digest(learner), expected.hexdigest())
        arrays = {name: tensor.numpy() for name, tensor in state.items()}
        self.assertEqual(tx.selected_arrays_digest(arrays), expected.hexdigest())
        self.assertEqual(tx.selected_arrays_digest({name: value.astype(value.dtype.newbyteorder('>'))
                                                   for name, value in arrays.items()}), expected.hexdigest())

    def test_entry_reserve_no_snapshot_hash_or_optimizer(self):
        learner, now = LiteralLearner(), [0.]
        cap = budget(now)
        now[0] = 290.
        optimizer = SimpleNamespace(state_dict=lambda: self.fail('entry touched optimizer'))
        with patch.object(learner, 'selected_state_dict', side_effect=AssertionError('entry snapshot')), \
             patch.object(tx, 'selected_state_digest', side_effect=AssertionError('entry digest')):
            a = tx.bp_step(learner, BATCH, budget=cap, optimizer=optimizer)
            b = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions())
        for out in (a, b):
            self.assertEqual(out.status, 'TIME_LIMIT')
            self.assertEqual(out.diagnostics['candidate_status'], 'UNVERIFIED_CAP')
            self.assertEqual(out.diagnostics['verified_commits'], [])
        self.assertEqual(learner.encoder.binds, [])
        self.assertEqual(learner.encoder.fences, [])
        self.assertEqual(sum(cap.counts.values()), 0)

    def test_bp_matches_frozen_optimizer_envelope_and_callback_original_budget(self):
        left, right = LiteralLearner(), LiteralLearner()
        a = torch.optim.AdamW(left.parameters(), lr=.003)
        b = torch.optim.AdamW(right.parameters(), lr=.003)
        old_cap, new_cap = budget(), budget()
        seen = []

        def callback(learner, commit, actual_budget, ledger):
            self.assertIs(actual_budget, new_cap)
            self.assertEqual(commit['kind'], 'BP_VERIFIED')
            self.assertEqual(commit['step'], 7)
            self.assertEqual(commit['selected_state_sha256'], tx.selected_state_digest(learner))
            self.assertEqual(len(learner.encoder.fences), 1)
            seen.append(commit)

        with seams(), patch.object(old, 'two_pass_gradients', literal_gradients), \
             patch.object(old, 'collect', literal_collect), patch.object(old, 'objective', return_value=.5):
            old_out = old.bp_step(left, BATCH, budget=old_cap, optimizer=a)
            out = tx.bp_step(right, BATCH, budget=new_cap, optimizer=b,
                             commit_callback=callback, step_index=7)
        self.assertIsInstance(out, old.StepOutcome)
        self.assertEqual(out.status, old_out.status)
        assert_tree_equal(self, left.selected_state_dict(), right.selected_state_dict())
        assert_tree_equal(self, a.state_dict(), b.state_dict())
        self.assertEqual(new_cap.counts, old_cap.counts)
        self.assertEqual(out.diagnostics['executed_bp_updates'], 1)
        self.assertEqual(out.diagnostics['committed_bp_updates'], 1)
        self.assertEqual(out.diagnostics['verified_commits'], seen)
        self.assertEqual(right.encoder.binds[0].seconds, 290.)
        self.assertIs(right.encoder.binds[0].counts, new_cap.counts)
        self.assertIs(right.encoder.binds[0].limits, new_cap.limits)
        self.assertIs(right.encoder.fences[0][1], new_cap)
        commit = seen[0].copy(); commit_id = commit.pop('commit_id')
        self.assertEqual(commit_id, digest(commit))

    def test_actual_native_multimage_BP_selected_and_Adam_state_equal_frozen(self):
        from test_cache import make_batch, make_encoder, make_budget
        from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
        from virtualst.he_st_native_learner_v001.model import NativeLearner
        batch = make_batch()
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                left = NativeLearner(make_encoder(WindowEncoder), batch.gene_ids, arm=arm, seed=101)
                right = NativeLearner(make_encoder(), batch.gene_ids, arm=arm, seed=101)
                a = torch.optim.AdamW([p for p in left.parameters() if p.requires_grad], lr=.001)
                b = torch.optim.AdamW([p for p in right.parameters() if p.requires_grad], lr=.001)
                old_cap, cap = make_budget(), make_budget()
                old_out = old.bp_step(left, batch, budget=old_cap, optimizer=a, gene_chunk=1)
                out = tx.bp_step(right, batch, budget=cap, optimizer=b, gene_chunk=1)
                self.assertEqual(old_out.status, 'COMPLETE_UPDATE')
                self.assertEqual(out.status, old_out.status)
                self.assertEqual(out.objective, old_out.objective)
                assert_tree_equal(self, left.selected_state_dict(), right.selected_state_dict())
                assert_tree_equal(self, a.state_dict(), b.state_dict())
                self.assertEqual(cap.counts, old_cap.counts)
                self.assertEqual(out.ledger['prefix_calls'], 3)
                self.assertEqual(out.ledger['frozen_prefix_hash_calls'], 2)  # bind + global commit
                self.assertEqual(out.diagnostics['verified_commits'][0]['selected_state_sha256'],
                                 tx.selected_state_digest(right))

    def test_persistent_raw_prefix_mutation_invalidates_live_base_without_false_full_restore(self):
        from test_cache import make_batch, make_encoder, make_budget
        from virtualst.he_st_native_learner_v001.model import NativeLearner
        batch = make_batch()
        learner = NativeLearner(make_encoder(), batch.gene_ids, seed=101)
        optimizer = torch.optim.AdamW([p for p in learner.parameters() if p.requires_grad], lr=.001)
        before, opt_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
        prefix = learner.encoder.backbone.patch_embed.projection.weight
        prefix_before = prefix.detach().clone()
        actual_step = optimizer.step
        seen = []

        def corrupt_after_step(*args, **kwargs):
            result = actual_step(*args, **kwargs)
            prefix.data.add_(.01)  # deliberately bypass Tensor._version
            return result

        with patch.object(optimizer, 'step', corrupt_after_step):
            out = tx.bp_step(learner, batch, budget=make_budget(), optimizer=optimizer,
                             commit_callback=lambda *args: seen.append('invalid callback'))
        self.assertEqual(out.status, 'CACHE_INTEGRITY_FAILURE')
        self.assertFalse(out.accepted_image)
        self.assertFalse(learner.encoder.is_valid)
        self.assertFalse(torch.equal(prefix, prefix_before))
        self.assertEqual(seen, [])
        self.assertEqual(out.diagnostics['verified_commits'], [])
        assert_tree_equal(self, before, learner.selected_state_dict())
        assert_tree_equal(self, opt_before, optimizer.state_dict())
        self.assertEqual(out.ledger['executed_bp_updates'], 1)
        self.assertEqual(out.ledger.get('committed_bp_updates', 0), 0)

    def test_bp_fence_or_callback_failure_restores_parameters_adam_moments_and_counts_stay(self):
        for phase in ('fence', 'callback'):
            with self.subTest(phase=phase):
                learner, cap = LiteralLearner(), budget()
                optimizer = torch.optim.AdamW(learner.parameters(), lr=.01)
                for p in learner.parameters():
                    p.grad = torch.ones_like(p)
                optimizer.step()  # Populate actual moments/counters before the tested transaction.
                before, opt_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
                callback = None
                if phase == 'fence':
                    learner.encoder.on_fence = lambda *a: (_ for _ in ()).throw(ValueError('persistent prefix mutation'))
                else:
                    def callback(model, commit, actual_budget, ledger):
                        with torch.no_grad():
                            model.head.alpha.add_(5.)
                        raise OSError('literal export failure')
                with seams():
                    out = tx.bp_step(learner, BATCH, budget=cap, optimizer=optimizer, commit_callback=callback)
                self.assertEqual(out.status, 'COMMIT_FENCE_FAILED' if phase == 'fence' else 'COMMIT_CALLBACK_FAILED')
                self.assertFalse(out.accepted_image)
                self.assertEqual(out.diagnostics['verified_commits'], [])
                assert_tree_equal(self, before, learner.selected_state_dict())
                assert_tree_equal(self, opt_before, optimizer.state_dict())
                self.assertEqual(cap.counts['updates'], 1)
                self.assertEqual(out.ledger['executed_bp_updates'], 1)
                self.assertEqual(out.ledger.get('committed_bp_updates', 0), 0)

    def test_bp_work_cap_and_fence_overrun_rollback(self):
        for phase in ('before_audit', 'fence', 'callback'):
            with self.subTest(phase=phase):
                now, learner = [0.], LiteralLearner()
                cap = budget(now)
                optimizer = torch.optim.AdamW(learner.parameters(), lr=.01)
                before, opt_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
                callback = None
                counted = [0]

                def collect(*args, **kwargs):
                    result = literal_collect(*args, **kwargs)
                    counted[0] += 1
                    if phase == 'before_audit' and counted[0] == 2:
                        now[0] = 291.
                    return result

                if phase == 'fence':
                    learner.encoder.on_fence = lambda *args: now.__setitem__(0, 301.)
                elif phase == 'callback':
                    callback = lambda *args: now.__setitem__(0, 301.)
                with seams(collect=collect):
                    # literal_gradients calls its own collect; the post-step one is the first patched call.
                    if phase == 'before_audit':
                        counted[0] = 1
                    out = tx.bp_step(learner, BATCH, budget=cap, optimizer=optimizer, commit_callback=callback)
                self.assertEqual(out.status, 'TIME_LIMIT')
                self.assertEqual(out.diagnostics['candidate_status'], 'UNVERIFIED_CAP')
                self.assertEqual(out.diagnostics['verified_commits'], [])
                assert_tree_equal(self, before, learner.selected_state_dict())
                assert_tree_equal(self, opt_before, optimizer.state_dict())
                self.assertEqual(cap.counts['updates'], 1)
                if phase == 'before_audit':
                    self.assertEqual(learner.encoder.fences, [])

    def test_prepared_publication_success_and_stage_publish_postpublish_failures(self):
        for phase in ('success', 'staged_cap', 'publish_error', 'published_cap'):
            with self.subTest(phase=phase):
                learner, now, events = LiteralLearner(), [0.], []
                cap = budget(now)
                optimizer = torch.optim.AdamW(learner.parameters(), lr=.01)
                before, opt_before = learner.selected_state_dict(), deepcopy(optimizer.state_dict())
                pointer = {'commit_id': 'previous_verified'}

                class Prepared:
                    def publish(inner):
                        events.append('publish')
                        pointer['commit_id'] = 'new_candidate'
                        if phase == 'publish_error':
                            raise OSError('publication interrupted after pointer change')
                        if phase == 'published_cap':
                            now[0] = 301.

                    def rollback(inner):
                        events.append('rollback')
                        pointer['commit_id'] = 'previous_verified'

                def callback(model, commit, original_budget, ledger):
                    self.assertIs(original_budget, cap)
                    events.append('stage')
                    if phase == 'staged_cap':
                        now[0] = 301.
                    return Prepared()

                with seams():
                    out = tx.bp_step(learner, BATCH, budget=cap, optimizer=optimizer, commit_callback=callback)
                if phase == 'success':
                    self.assertEqual(out.status, 'COMPLETE_UPDATE')
                    self.assertEqual(pointer['commit_id'], 'new_candidate')
                    self.assertEqual(events, ['stage', 'publish'])
                    self.assertEqual(len(out.diagnostics['verified_commits']), 1)
                else:
                    self.assertEqual(out.status, 'COMMIT_CALLBACK_FAILED' if phase == 'publish_error' else 'TIME_LIMIT')
                    self.assertEqual(pointer['commit_id'], 'previous_verified')
                    self.assertEqual(events, ['stage', 'rollback'] if phase == 'staged_cap' else
                                     ['stage', 'publish', 'rollback'])
                    self.assertEqual(out.diagnostics['verified_commits'], [])
                    assert_tree_equal(self, before, learner.selected_state_dict())
                    assert_tree_equal(self, opt_before, optimizer.state_dict())
                    self.assertEqual(out.ledger['commit_publication_rollbacks_completed'], 1)
                self.assertEqual(cap.counts['updates'], 1)

    def test_observed_head_failure_and_later_image_failure_keep_exact_verified_state(self):
        for fail_kind in ('HEAD_VERIFIED', 'IMAGE_VERIFIED'):
            with self.subTest(fail_kind=fail_kind):
                learner, cap = LiteralLearner(), budget()
                before = learner.selected_state_dict()

                def fence(kind, budget):
                    if kind == fail_kind:
                        raise ValueError('literal changed prefix')

                learner.encoder.on_fence = fence
                with seams():
                    out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                           solver_api=solver_api(), max_image_trials=8)
                self.assertEqual(out.status, 'COMMIT_FENCE_FAILED')
                self.assertEqual(out.accepted_head, fail_kind == 'IMAGE_VERIFIED')
                self.assertFalse(out.accepted_image)
                for name, actual in learner.selected_state_dict().items():
                    expected = before[name] + (.1 if name == 'head.alpha' and out.accepted_head else 0.)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual([x['kind'] for x in out.diagnostics['verified_commits']],
                                 ['HEAD_VERIFIED'] if out.accepted_head else [])
                self.assertGreaterEqual(cap.counts['head'], 1)
                if out.accepted_head:
                    self.assertEqual(cap.counts['updates'], 1)

    def test_observed_callback_failure_retains_head_but_not_image(self):
        learner, cap, seen = LiteralLearner(), budget(), []
        before = learner.selected_state_dict()

        def callback(model, commit, actual_budget, ledger):
            seen.append(commit['kind'])
            self.assertIs(actual_budget, cap)
            if commit['kind'] == 'IMAGE_VERIFIED':
                raise OSError('literal image save failure')

        with seams():
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                solver_api=solver_api(), max_image_trials=8, commit_callback=callback)
        self.assertEqual(out.status, 'COMMIT_CALLBACK_FAILED')
        self.assertEqual(seen, ['HEAD_VERIFIED', 'IMAGE_VERIFIED'])
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        torch.testing.assert_close(learner.head.alpha, before['head.alpha'] + .1, rtol=0, atol=0)
        for name, p in learner.encoder.named_parameters():
            torch.testing.assert_close(p, before['encoder.' + name], rtol=0, atol=0)
        self.assertEqual(out.ledger['commit_callback_attempts'], 2)
        self.assertEqual(out.ledger['commit_callbacks_completed'], 1)

    def test_observed_trial_integrity_error_stops_immediately_with_verified_head(self):
        from virtualst.he_st_native_micro_v002.cache import CacheIntegrityError
        learner, cap, calls = LiteralLearner(), budget(), [0]

        def corrupt_trial(*args, **kwargs):
            calls[0] += 1
            if calls[0] > 1:
                raise CacheIntegrityError('literal persistent image/prefix corruption')
            return literal_collect(*args, **kwargs)

        with seams(collect=corrupt_trial):
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                   solver_api=solver_api(), max_image_trials=8)
        self.assertEqual(out.status, 'CACHE_INTEGRITY_FAILURE')
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        self.assertEqual(calls[0], 2)
        self.assertEqual(cap.counts['trials'], 1)
        self.assertEqual([commit['kind'] for commit in out.diagnostics['verified_commits']], ['HEAD_VERIFIED'])

    def test_observed_cap_after_numeric_does_not_fence_or_accept_head(self):
        now, learner = [0.], LiteralLearner()
        cap = budget(now)
        before = learner.selected_state_dict()
        with seams():
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                solver_api=solver_api(after_solve=lambda: now.__setitem__(0, 301.)))
        self.assertEqual(out.status, 'TIME_LIMIT')
        self.assertFalse(out.accepted_head)
        self.assertEqual(out.diagnostics['candidate_status'], 'UNVERIFIED_CAP')
        self.assertEqual(learner.encoder.fences, [])
        assert_tree_equal(self, before, learner.selected_state_dict())
        self.assertEqual(cap.counts['head'], 1)
        self.assertEqual(cap.counts['backwards'], 0)

    def test_observed_head_and_image_fence_deadline_failure_never_advance_unverified_state(self):
        for kind in ('HEAD_VERIFIED', 'IMAGE_VERIFIED'):
            with self.subTest(kind=kind):
                learner, now = LiteralLearner(), [0.]
                cap = budget(now)
                before = learner.selected_state_dict()

                def fence(actual_kind, original_budget):
                    self.assertIs(original_budget, cap)
                    if actual_kind == kind:
                        now[0] = 301.

                learner.encoder.on_fence = fence
                with seams():
                    out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                           solver_api=solver_api(), max_image_trials=8)
                self.assertEqual(out.status, 'TIME_LIMIT')
                self.assertEqual(out.diagnostics['candidate_status'], 'UNVERIFIED_CAP')
                self.assertEqual(out.accepted_head, kind == 'IMAGE_VERIFIED')
                self.assertFalse(out.accepted_image)
                self.assertEqual(len(out.diagnostics['verified_commits']), int(out.accepted_head))
                for name, p in learner.selected_state_dict().items():
                    expected = before[name] + (.1 if out.accepted_head and name == 'head.alpha' else 0.)
                    torch.testing.assert_close(p, expected, rtol=0, atol=0)

    def test_accepted_numeric_at_work_deadline_uses_reserve_without_new_image_work(self):
        now, learner = [0.], LiteralLearner()
        cap = budget(now)
        learner.encoder.on_fence = lambda *args: now.__setitem__(0, 295.)
        with seams():
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                solver_api=solver_api(after_solve=lambda: now.__setitem__(0, 290.)), max_image_trials=8)
        self.assertEqual(out.status, 'TIME_LIMIT')
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        self.assertEqual(cap.counts['backwards'], 0)
        self.assertEqual(cap.counts['trials'], 0)
        self.assertEqual(out.diagnostics['verified_commits'][0]['kind'], 'HEAD_VERIFIED')

    def test_identity_metric_seam_same_observed_decision_as_frozen_envelope(self):
        left, right = LiteralLearner(), LiteralLearner()
        api = solver_api()
        old_cap, new_cap = budget(), budget()
        with seams(), patch.object(old, 'collect', literal_collect), \
             patch.object(old, 'objective', return_value=.5), \
             patch.object(old, 'penalty', return_value=torch.tensor(0., dtype=torch.float64)), \
             patch.object(old, 'two_pass_gradients', literal_gradients), \
             patch.object(tx, '_block_rate', side_effect=lambda name: (1., 'fusion' if name.startswith('fusion.') else 'late')):
            old_out = old.observed_step(left, BATCH, budget=old_cap, solver_budget=SolverOptions(),
                                        solver_api=api, max_image_trials=8)
            out = tx.observed_step(right, BATCH, budget=new_cap, solver_budget=SolverOptions(),
                                  solver_api=api, max_image_trials=8)
        self.assertEqual((out.status, out.accepted_head, out.accepted_image),
                         (old_out.status, old_out.accepted_head, old_out.accepted_image))
        assert_tree_equal(self, left.selected_state_dict(), right.selected_state_dict())
        self.assertEqual(new_cap.counts, old_cap.counts)

    def test_actual_FP32_delta_slope_and_block_rates_include_final_norm(self):
        learner = LiteralLearner(value=100000000.)
        params = list(learner.encoder.selected_named_parameters())
        phi = {name: p.detach().clone() for name, p in params}
        gradients = {name: torch.ones_like(p) for name, p in params}
        rates = {name: tx._block_rate(name) for name, _ in params}
        slope, displacement, blocks, finite = tx._install_trial(params, phi, gradients, rates, 10000.)
        expected_slope = sum(float((p.detach().double() - phi[name].double()).sum()) for name, p in params)
        self.assertTrue(finite)
        self.assertEqual(slope, expected_slope)
        self.assertEqual(slope, -8.)
        self.assertEqual(displacement, 64.)
        self.assertEqual(blocks, {'fusion': 64., 'late': 0.})
        self.assertEqual(rates['backbone.norm.weight'][0], .00001)

    def test_actual_FP32_overflow_is_finite_guarded_and_skips_objective(self):
        maximum = torch.finfo(torch.float32).max
        learner, cap = LiteralLearner(value=maximum), budget()
        with seams(), patch.object(tx, 'objective', side_effect=AssertionError('overflow trial objective')):
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                solver_api=solver_api(gradient=-maximum), initial_image_step=1000., max_image_trials=1)
        self.assertEqual(out.status, 'STALLED_LINE_SEARCH')
        self.assertEqual(out.history[0]['status'], 'NONFINITE')
        self.assertEqual(cap.counts['trials'], 1)
        self.assertEqual(out.ledger['image_trials_skipped_objective'], 1)
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)

    def test_eight_rejections_fixed_original_phi_no_extra_objectives_or_backwards(self):
        learner, cap = LiteralLearner(), budget()
        before = learner.selected_state_dict()
        with seams(trial_value=10.), patch.object(tx, 'objective', return_value=10.) as score:
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                   solver_api=solver_api(), max_image_trials=8)
        self.assertEqual(out.status, 'STALLED_LINE_SEARCH')
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        self.assertEqual(score.call_count, 8)
        self.assertEqual(cap.counts['trials'], 8)
        self.assertEqual(cap.counts['backwards'], 1)
        self.assertEqual(out.ledger['image_line_trials'], 8)
        records = [h for h in out.history if h['stage'] == 'image_armijo']
        self.assertEqual([r['step'] for r in records], [2.**-i for i in range(8)])
        for record in records:
            self.assertLess(record['actual_slope'], 0.)
            self.assertAlmostEqual(record['metric_gradient_squared_norm'], .00102)
            self.assertAlmostEqual(record['armijo_bound'], 1. + 1e-4 * record['actual_slope'] + 1e-10 + 1e-12)
        for name, p in learner.encoder.named_parameters():
            torch.testing.assert_close(p, before['encoder.' + name], rtol=0, atol=0)

    def test_allzero_FP32_displacement_precision_limited_skips_all_eight_objectives(self):
        learner, cap = LiteralLearner(value=1e8), budget()
        with seams(), patch.object(tx, 'objective', side_effect=AssertionError('nonmoving trial objective')):
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                   solver_api=solver_api(), max_image_trials=8)
        self.assertEqual(out.status, 'PRECISION_LIMITED')
        self.assertTrue(out.accepted_head)
        self.assertFalse(out.accepted_image)
        self.assertEqual(cap.counts['trials'], 8)
        self.assertEqual(cap.counts['backwards'], 1)
        self.assertEqual(out.ledger['image_trials_skipped_objective'], 8)
        self.assertTrue(all(h['status'] == 'PRECISION_LIMITED' for h in out.history))

    def test_nondescent_and_nonfinite_trials_count_but_skip_objective(self):
        for case in ('NON_DESCENT', 'NONFINITE'):
            with self.subTest(case=case):
                learner, cap = LiteralLearner(), budget()
                result = (1., 1., {'fusion': 1., 'late': 0.}, True) if case == 'NON_DESCENT' else \
                         (float('nan'), float('inf'), {'fusion': float('inf'), 'late': 0.}, False)
                with seams(), patch.object(tx, '_install_trial', return_value=result), \
                     patch.object(tx, 'objective', side_effect=AssertionError('invalid trial objective')):
                    out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                           solver_api=solver_api(), max_image_trials=8)
                self.assertEqual(out.status, 'STALLED_LINE_SEARCH')
                self.assertEqual(cap.counts['trials'], 8)
                self.assertEqual(out.ledger['image_trials_skipped_objective'], 8)
                self.assertTrue(all(h['status'] == case for h in out.history))

    def test_plateau_tolerance_preserved_and_one_nonmoving_block_still_accepts(self):
        learner, cap = LiteralLearner(), budget()
        with seams(trial_value=1.):
            out = tx.observed_step(learner, BATCH, budget=cap, solver_budget=SolverOptions(),
                                   solver_api=solver_api(gradient=1e-4), max_image_trials=8)
        self.assertEqual(out.status, 'COMPLETE_BLOCK')
        self.assertTrue(out.accepted_head and out.accepted_image)
        record = next(h for h in out.history if h['stage'] == 'image_armijo')
        self.assertEqual(record['status'], 'NUMERICAL_PLATEAU')
        self.assertLess(record['actual_slope'], 0.)
        self.assertGreater(record['block_displacement_squared_norm']['fusion'], 0.)
        self.assertEqual(record['block_displacement_squared_norm']['late'], 0.)
        self.assertEqual(cap.counts['trials'], 1)
        self.assertEqual([c['kind'] for c in out.diagnostics['verified_commits']], ['HEAD_VERIFIED', 'IMAGE_VERIFIED'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
