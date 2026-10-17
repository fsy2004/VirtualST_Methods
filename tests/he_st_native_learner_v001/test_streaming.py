"""Constructed primitive checks only: no biological data, fit or real encoder."""
import hashlib
import json
import os
from pathlib import Path
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from virtualst.he_st_native_geometry_v001 import build_geometry
from virtualst.he_st_native_learner_v001.contracts import (
    BudgetExceeded, Example, GlobalBatch, ImageInput, LearnerBudget, charge,
)
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001.streaming import (
    ReplayMismatch, SelectedStateMismatch, collect, objective, penalty, two_pass_gradients,
)
from virtualst.he_st_measure_v001.score import masked_score


COUNTS = dict(fake_encoder_constructions=0, fake_prefix_forwards=0,
              fake_late_forwards=0, fake_late_graph_forwards=0, dense_backwards=0)
LEDGERS = []


def fresh_ledger():
    ledger = {}
    LEDGERS.append(ledger)
    return ledger


def budget(**overrides):
    values = dict(seconds=30., max_bytes=32 * 1024**2, max_prefix_calls=64,
                  max_late_calls=256, max_backwards=256, max_updates=0,
                  max_trials=0, max_outer=0, max_head=0, max_root=0, max_cg=0,
                  replay_atol=1e-12, replay_rtol=1e-12)
    values.update(overrides)
    return LearnerBudget(**values)


class FakeEncoder(nn.Module):
    """Tiny selected image and fusion path, with counted prefix/late primitives."""
    feature_width = 4

    def __init__(self, dtype=torch.float64):
        super().__init__()
        COUNTS['fake_encoder_constructions'] += 1
        self.late = nn.Parameter(torch.tensor([[.13, .02, -.05], [.04, -.07, .12], [.08, .02, .06]], dtype=dtype))
        self.fusion = nn.Parameter(torch.tensor([[.2, -.03, .04], [.02, .15, -.02], [-.03, .04, .17]], dtype=dtype))

    def architecture(self):
        return dict(kind='constructed_fake_streaming_only', dtype=str(self.late.dtype))

    def selected_state_dict(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters()}

    def load_selected_state_dict(self, state):
        with torch.no_grad():
            for name, p in self.named_parameters():
                p.copy_(state[name])

    def prefix_cache(self, image, *, budget, ledger=None):
        budget.consume('prefix_calls')
        COUNTS['fake_prefix_forwards'] += 1
        charge(ledger, 'fake_prefix_forward_calls')
        raw = np.array([[a.global_yx[0] / 5., a.global_yx[1] / 7., float(image.rgb.mean()) / 255.]
                        for a in image.geometry.atoms], dtype=np.float64)
        value = torch.tensor(raw, dtype=self.late.dtype)
        return SimpleNamespace(image_identity=image.identity, value=value, nbytes=value.numel() * value.element_size())

    def validate_cache(self, image, cache):
        if cache.image_identity != image.identity:
            raise ValueError('Stale fake image cache')

    def features(self, image, window, cache, *, grad, budget, ledger=None):
        self.validate_cache(image, cache)
        budget.consume('late_calls')
        COUNTS['fake_late_forwards'] += 1
        COUNTS['fake_late_graph_forwards'] += int(grad)
        charge(ledger, 'fake_late_forward_calls')
        with torch.set_grad_enabled(grad):
            indices = torch.tensor(window.global_cols, dtype=torch.int64)
            value = torch.nn.functional.silu(cache.value.index_select(0, indices) @ self.late) @ self.fusion
            value = value.to(dtype=torch.float64, device='cpu')
            return torch.cat((value, torch.ones((len(indices), 1), dtype=torch.float64)), dim=1)


def examples(two=True, *, all_zero_weights=False):
    result = []
    for index in range(2 if two else 1):
        geometry = build_geometry(source_id='invented-source-' + str(index), image_id='image-' + str(index),
            image_width=8, image_height=5, support_ids=('edge', 'overlap', 'empty-mask'),
            centers_xy=((.5, .5), (3., 2.), (6.5, 3.5)), window_side=4, tokens_per_side=2)
        rgb = np.full((5, 8, 3), 50 + 30 * index, dtype=np.uint8)
        image = ImageInput(rgb, geometry)
        targets = np.array([[0., 2. + index, 1., np.nan], [3., np.nan, 0., np.nan],
                            [np.nan, np.nan, np.nan, np.nan]], dtype=np.float64)
        observed = ~np.isnan(targets)
        weights = np.zeros(3, dtype=np.float64) if all_zero_weights else np.array([.7, 1.1, .4], dtype=np.float64)
        result.append(Example(image, targets, observed, weights))
    return GlobalBatch(tuple(result), ('g0', 'g1', 'g2', 'unseen-g3'))


def learner(arm, dtype=torch.float64, cls=NativeLearner):
    return cls(FakeEncoder(dtype), ('g0', 'g1', 'g2', 'unseen-g3'), arm=arm, K=2, seed=17)


def anchors(model, shift=.03):
    return {name: p.detach().cpu().clone() - shift for name, p in model.named_parameters() if p.requires_grad}


def dense_reference(model, batch, caches, references=None, image_ridge=0., head_ridge=0., beta=.01):
    model.zero_grad(set_to_none=True)
    rows = []
    for cols, h in model.iter_chunks(batch, caches, grad=True, budget=budget(), ledger=fresh_ledger()):
        rows.append((torch.tensor(cols.copy()), h))
    # Sorting is independent of window order and preserves the complete graph.
    indices = torch.cat([pair[0] for pair in rows])
    h = torch.cat([pair[1] for pair in rows])[torch.argsort(indices)]
    if model.arm == 'profile':
        B = model.head.profiles()
        mu = batch.operator.forward(model.head.fields(h)) @ B
    else:
        B = None
        mu = batch.operator.forward(model.head.fields(h))
    loss = masked_score(mu, batch, beta=beta if B is not None else 0., B=B,
        neural_penalty=penalty(model, references, image_ridge, head_ridge))
    loss.backward()
    COUNTS['dense_backwards'] += 1
    return float(loss.detach()), mu.detach().clone(), {name: p.grad.detach().clone()
        for name, p in model.named_parameters() if p.requires_grad}


class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_gradients(self, model, expected, atol=3e-12, rtol=3e-12):
        self.assertEqual(set(expected), {name for name, p in model.named_parameters() if p.requires_grad})
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, name)
                torch.testing.assert_close(p.grad, expected[name], atol=atol, rtol=rtol, msg=name)

    def test_profile_dense_equality_one_and_two_images_all_parameters(self):
        for two in (False, True):
            with self.subTest(two_images=two):
                model, batch = learner('profile'), examples(two)
                refs = anchors(model)
                caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
                expected, mu, gradients = dense_reference(model, batch, caches, refs, .12, .07)
                state = model.state_identity()
                ledger, caps = fresh_ledger(), budget()
                result = two_pass_gradients(model, batch, caches=caches, budget=caps, ledger=ledger,
                    references=refs, image_ridge=.12, head_ridge=.07, gene_chunk=1)
                self.assertAlmostEqual(result['objective'], expected, places=12)
                torch.testing.assert_close(result['forward'].mu, mu, atol=2e-15, rtol=2e-15)
                self.assert_gradients(model, gradients)
                self.assertEqual(model.state_identity(), state)
                self.assertEqual(ledger['gradient_clear_calls'], 1)
                self.assertEqual(ledger['global_penalty_terms'], 1)
                self.assertEqual(ledger['backward_calls'], len(result['forward'].chunks) + 1)
                self.assertEqual(caps.counts['backwards'], ledger['backward_calls'])
                self.assertEqual(ledger['native_sparse_edges_collect'], batch.operator.nnz)
                self.assertEqual(ledger['native_sparse_edges_replay'], batch.operator.nnz)

    def test_mil_dense_equality_streamed_gene_blocks_two_shared_images(self):
        model, batch = learner('mil'), examples()
        refs = anchors(model)
        caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
        expected, mu, gradients = dense_reference(model, batch, caches, refs, .12, .07)
        field_calls, original = [], model.head.fields
        def counted(h, gene_slice=None):
            self.assertIsNotNone(gene_slice, 'streaming must not request a full unrestricted atom field')
            value = original(h, gene_slice)
            field_calls.append(tuple(value.shape))
            return value
        model.head.fields = counted
        ledger, caps = fresh_ledger(), budget()
        result = two_pass_gradients(model, batch, caches=caches, budget=caps, ledger=ledger,
            references=refs, image_ridge=.12, head_ridge=.07, gene_chunk=1)
        self.assertAlmostEqual(result['objective'], expected, places=12)
        torch.testing.assert_close(result['forward'].mu, mu, atol=2e-15, rtol=2e-15)
        self.assert_gradients(model, gradients)
        self.assertTrue(all(shape[1] == 1 for shape in field_calls))
        self.assertEqual(ledger['backward_calls'], 4 * len(result['forward'].chunks) + 1)
        self.assertEqual(caps.counts['backwards'], ledger['backward_calls'])
        self.assertIsNone(result['forward'].S)

    def test_cpu32_image_gradient_conversion_preserves_graph(self):
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                model, batch = learner(arm, torch.float32), examples(False)
                refs = anchors(model)
                caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
                expected, _, gradients = dense_reference(model, batch, caches, refs, .12, .07)
                result = two_pass_gradients(model, batch, caches=caches, budget=budget(), ledger=fresh_ledger(),
                    references=refs, image_ridge=.12, head_ridge=.07, gene_chunk=2)
                self.assertAlmostEqual(result['objective'], expected, places=12)
                self.assert_gradients(model, gradients, atol=2e-8, rtol=2e-7)
                self.assertEqual(model.encoder.fusion.grad.dtype, torch.float32)

    def test_global_penalty_once_and_eta_excluded(self):
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                model, batch = learner(arm), examples(all_zero_weights=True)
                refs = anchors(model, shift=.11)
                ledger = fresh_ledger()
                result = two_pass_gradients(model, batch, budget=budget(), ledger=ledger, references=refs,
                    image_ridge=.31, head_ridge=.23, beta=0., gene_chunk=2)
                self.assertEqual(result['data_loss'], 0.)
                self.assertEqual(ledger['global_penalty_terms'], 1)
                for name, p in model.named_parameters():
                    coefficient = .31 if name.startswith('encoder.') else 0. if name == 'head.eta' else .23
                    torch.testing.assert_close(p.grad, 2 * coefficient * (p.detach() - refs[name]), atol=2e-15, rtol=2e-15)
                with torch.no_grad():
                    expected = float(penalty(model, refs, .31, .23))
                self.assertAlmostEqual(result['objective'], expected, places=14)

    def test_collect_retained_h_unique_atoms_partial_sparse_rows(self):
        model, batch, ledger = learner('profile'), examples(), fresh_ledger()
        caches = model.make_caches(batch, budget=budget(), ledger=ledger)
        forward = collect(model, batch, caches, budget=budget(), ledger=ledger, retain_h=True)
        cols = np.concatenate([cols for cols, _ in forward.chunks])
        np.testing.assert_array_equal(np.sort(cols), np.arange(batch.operator.n_atoms))
        self.assertFalse(forward.h.flags.writeable)
        with self.assertRaises(ValueError):
            forward.h.setflags(write=True)
        self.assertFalse(forward.mu.requires_grad)
        self.assertFalse(forward.S.requires_grad)
        for cols, h in forward.chunks:
            np.testing.assert_array_equal(forward.h[cols], h.numpy())
            self.assertIsNone(h.grad_fn)
        self.assertTrue(any(len(np.unique(w.coo_rows)) < e.image.geometry.operator.n_supports
            for e in batch.examples for w in e.image.geometry.windows))
        self.assertGreater(float(forward.mu.min()), 0.)
        forward2 = collect(model, batch, caches, budget=budget(), ledger=fresh_ledger())
        self.assertIsNone(forward2.h)
        torch.testing.assert_close(forward.mu, forward2.mu, atol=0., rtol=0.)

    def test_mil_gene_chunk_invariance_full_field_reference(self):
        model, batch = learner('mil'), examples(False)
        caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
        _, dense_mu, _ = dense_reference(model, batch, caches)
        for size in (1, 3, 100):
            result = collect(model, batch, caches, budget=budget(), ledger=fresh_ledger(), gene_chunk=size)
            torch.testing.assert_close(result.mu, dense_mu, atol=2e-15, rtol=2e-15)

    def test_missing_and_duplicate_atom_ownership_rejected(self):
        class Broken(NativeLearner):
            mode = 'missing'
            def iter_chunks(self, *args, **kwargs):
                original = list(super().iter_chunks(*args, **kwargs))
                yield from original[:-1] if self.mode == 'missing' else original + original[:1]
        model, batch = learner('profile', cls=Broken), examples(False)
        caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
        for mode in ('missing', 'duplicate'):
            model.mode = mode
            with self.assertRaisesRegex(ValueError, 'Missing global atoms|exactly once'):
                collect(model, batch, caches, budget=budget(), ledger=fresh_ledger())

    def test_replay_mismatch_and_selected_state_change_rejected(self):
        class Broken(NativeLearner):
            mode = 'feature'
            def iter_chunks(self, *args, **kwargs):
                for cols, h in super().iter_chunks(*args, **kwargs):
                    if kwargs['grad']:
                        if self.mode == 'feature':
                            h = torch.cat((h[:, :-1] + .001, h[:, -1:]), 1)
                        else:
                            with torch.no_grad():
                                self.head.alpha.add_(.001)
                    yield cols, h
        for mode, error in (('feature', ReplayMismatch), ('state', SelectedStateMismatch)):
            model, batch = learner('profile', cls=Broken), examples(False)
            model.mode = mode
            with self.assertRaises(error):
                two_pass_gradients(model, batch, budget=budget(), ledger=fresh_ledger())

    def test_stale_forward_original_anchors_and_stale_cache_rejected(self):
        model, batch = learner('profile'), examples(False)
        caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
        forward = collect(model, batch, caches, budget=budget(), ledger=fresh_ledger())
        with torch.no_grad():
            model.head.W.add_(.01)
        with self.assertRaises(SelectedStateMismatch):
            objective(model, batch, forward)
        with self.assertRaisesRegex(ValueError, 'anchor required'):
            two_pass_gradients(model, batch, budget=budget(), image_ridge=.1, ledger=fresh_ledger())
        caches[0].image_identity = 'wrong-image'
        with self.assertRaisesRegex(ValueError, 'Stale fake image cache'):
            collect(model, batch, caches, budget=budget(), ledger=fresh_ledger())

    def test_finite_memory_backward_and_time_caps(self):
        model, batch = learner('profile'), examples(False)
        caches = model.make_caches(batch, budget=budget(), ledger=fresh_ledger())
        with self.assertRaises(BudgetExceeded) as failure:
            collect(model, batch, caches, budget=budget(max_bytes=1), ledger=fresh_ledger())
        self.assertEqual(failure.exception.status, 'MEMORY_LIMIT')
        ledger, caps = fresh_ledger(), budget(max_backwards=0)
        with self.assertRaises(BudgetExceeded) as failure:
            two_pass_gradients(model, batch, caches=caches, budget=caps, ledger=ledger)
        self.assertEqual(failure.exception.status, 'WORK_LIMIT')
        self.assertEqual(caps.counts['backwards'], 0)
        self.assertEqual(ledger.get('backward_calls', 0), 0)
        times = iter((0., 31.))
        caps = budget(clock=lambda: next(times))
        with self.assertRaises(BudgetExceeded) as failure:
            collect(model, batch, caches, budget=caps, ledger=fresh_ledger())
        self.assertEqual(failure.exception.status, 'TIME_LIMIT')

    def test_interrupted_actual_backward_is_charged(self):
        model, batch = learner('profile'), examples(False)
        def fail_during_backward(gradient):
            raise RuntimeError('constructed backward interruption')
        hook = model.head.alpha.register_hook(fail_during_backward)
        ledger, caps = fresh_ledger(), budget()
        try:
            with self.assertRaisesRegex(RuntimeError, 'constructed backward interruption'):
                two_pass_gradients(model, batch, budget=caps, ledger=ledger)
        finally:
            hook.remove()
        self.assertEqual(caps.counts['backwards'], 1)
        self.assertEqual(ledger['backward_calls'], 1)
        self.assertEqual(ledger['profile_replay_field_calls'], 1)
        ledger['constructed_interrupted_backward_calls'] = 1


if __name__ == '__main__':
    started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StreamingTests))
    summary = dict(status='PASSED' if result.wasSuccessful() else 'FAILED', checks=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), elapsed_seconds=time.perf_counter() - started,
        counts={**COUNTS, 'streaming_backwards': sum(l.get('backward_calls', 0) for l in LEDGERS),
                'total_backwards': COUNTS['dense_backwards'] + sum(l.get('backward_calls', 0) for l in LEDGERS)},
        ledgers=LEDGERS, versions=dict(torch=torch.__version__, numpy=np.__version__),
        source_only=True, actual_encoder_calls=0, biological_payloads=0)
    path = os.environ.get('VIRTUALST_STREAMING_SUMMARY')
    if path:
        Path(path).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'ledgers'}, sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
