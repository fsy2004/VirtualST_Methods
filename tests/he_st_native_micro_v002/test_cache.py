"""Deterministic invented CPU checks; no actual backbone, RNA or fit campaign."""
import copy
from dataclasses import replace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.he_st_native_geometry_v001 import build_geometry
from virtualst.he_st_native_learner_v001.contracts import (
    BudgetExceeded, Example, GlobalBatch, ImageInput, LearnerBudget, identity)
from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001.streaming import collect, objective, two_pass_gradients
from virtualst.he_st_native_micro_v002.cache import CacheIntegrityError, POLICY_ID, SafeWindowEncoder


class TinyPatch(nn.Module):
    num_patches = 196

    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(3, dim)

    def forward(self, views):
        return self.projection(F.avg_pool2d(views, 16).flatten(2).transpose(1, 2))


class TinyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(dim, dim)

    def forward(self, x):
        # Includes all tokens, CLS and both complete contexts in ordinary FP32.
        return x+.025*torch.tanh(self.projection(x+x.mean(dim=1, keepdim=True)))


class TinyBackbone(nn.Module):
    constructed_fake = True
    fake_id = 'native_micro_v002_invented_tiny_mean_context'
    num_prefix_tokens = 1
    embed_dim = 3

    def __init__(self):
        super().__init__()
        self.patch_embed = TinyPatch(self.embed_dim)
        self.cls_token = nn.Parameter(torch.linspace(-.3, .4, self.embed_dim)[None, None])
        self.pos_embed = nn.Parameter(torch.randn(1, 197, self.embed_dim)*.02)
        self.patch_drop = nn.Dropout(.2)
        self.norm_pre = nn.LayerNorm(self.embed_dim)
        self.blocks = nn.ModuleList([TinyBlock(self.embed_dim) for _ in range(12)])
        self.norm = nn.LayerNorm(self.embed_dim)

    def _pos_embed(self, x):
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)+self.pos_embed

    def forward_features(self, views):
        x = self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(views))))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def make_encoder(cls=SafeWindowEncoder):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        backbone = TinyBackbone()
    return cls(backbone, hidden=3, seed=71, device='cpu')


def make_image(image_id='image1', *, width=28, centers=((1., 1.), (9., 9.))):
    height = 28
    yy, xx = np.indices((height, width))
    rgb = np.stack(((17*xx+3*yy)%256, (11*yy+xx)%256, (7*xx+13*yy)%256), -1).astype(np.uint8)
    geometry = build_geometry(source_id='invented_source_'+image_id, image_id=image_id,
        image_width=width, image_height=height, support_ids=('bag0', 'bag1'),
        centers_xy=centers, window_side=28, tokens_per_side=14)
    return ImageInput(rgb, geometry)


def make_batch():
    image1 = make_image()
    image2 = make_image('image2', width=35, centers=((3., 4.), (30., 10.)))
    y1 = np.array([[3., 0., 1.], [1., np.nan, 2.]])
    y2 = np.array([[0., 2., 1.], [2., 1., 0.]])
    return GlobalBatch((Example(image1, y1, np.isfinite(y1), np.array([.2, .3])),
                        Example(image2, y2, np.isfinite(y2), np.array([.1, .4]))), ('g1', 'g2', 'g3'))


def make_budget(**changes):
    options = dict(seconds=45., max_bytes=64*1024**2, max_prefix_calls=100,
        max_late_calls=200, max_backwards=100, max_updates=10, max_trials=10,
        max_outer=10, max_head=10, max_root=100, max_cg=100)
    options.update(changes)
    return LearnerBudget(**options)


def single():
    encoder, image, budget, ledger = make_encoder(), make_image(), make_budget(), {}
    cache = encoder.prefix_cache(image, budget=budget, ledger=ledger)
    return encoder, image, cache, budget, ledger


class SafeCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_multimage_full_sequences_mu_objective_and_all_selected_gradients_equal_v001(self):
        batch = make_batch()
        for arm in ('profile', 'mil'):
            with self.subTest(arm=arm):
                old = NativeLearner(make_encoder(WindowEncoder), batch.gene_ids, arm=arm, seed=101)
                new = NativeLearner(make_encoder(), batch.gene_ids, arm=arm, seed=101)
                old_budget, budget, ledger = make_budget(), make_budget(), {}
                new.encoder.bind_batch(batch, budget=budget, ledger=ledger)
                oc = old.make_caches(batch, budget=old_budget)
                nc = new.make_caches(batch, budget=budget, ledger=ledger)
                for example, old_cache, cache in zip(batch.examples, oc, nc):
                    for window in example.image.geometry.windows:
                        torch.testing.assert_close(cache.sequences[window.window_yx],
                            old_cache.sequences[window.window_yx], rtol=0, atol=0)
                        oh = old.encoder.features(example.image, window, old_cache, grad=False, budget=old_budget)
                        nh = new.encoder.features(example.image, window, cache, grad=False, budget=budget)
                        torch.testing.assert_close(oh, nh, rtol=0, atol=0)
                of = collect(old, batch, oc, budget=old_budget, retain_h=True)
                nf = collect(new, batch, nc, budget=budget, ledger=ledger, retain_h=True)
                torch.testing.assert_close(of.mu, nf.mu, rtol=0, atol=0)
                np.testing.assert_array_equal(of.h, nf.h)
                self.assertEqual(float(objective(old, batch, of)), float(objective(new, batch, nf)))
                two_pass_gradients(old, batch, caches=oc, budget=old_budget)
                two_pass_gradients(new, batch, caches=nc, budget=budget, ledger=ledger)
                op = dict(old.named_parameters())
                compared = []
                for name, parameter in new.named_parameters():
                    if parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, name)
                        torch.testing.assert_close(parameter.grad, op[name].grad, rtol=0, atol=0)
                        compared.append(name)
                self.assertTrue(any(name.startswith('encoder.backbone.blocks.11.') for name in compared))
                self.assertTrue(any(name.startswith('encoder.backbone.norm.') for name in compared))
                self.assertTrue(any(name.startswith('encoder.fusion.') for name in compared))
                new.encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=ledger)

    def test_full_hashes_scale_with_global_fences_and_prefix_forward_is_once_per_window(self):
        batch, budget, ledger = make_batch(), make_budget(), {}
        learner = NativeLearner(make_encoder(), batch.gene_ids)
        encoder = learner.encoder
        encoder.bind_batch(batch, budget=budget, ledger=ledger)
        caches = learner.make_caches(batch, budget=budget, ledger=ledger)
        windows = sum(len(example.image.geometry.windows) for example in batch.examples)
        self.assertEqual(ledger['prefix_calls'], windows)
        self.assertEqual(ledger['frozen_prefix_hash_calls'], 1)
        self.assertEqual(ledger['encoder_source_hash_calls'], 1)
        pixel_bytes = sum(example.image.rgb.nbytes for example in batch.examples)
        self.assertEqual(ledger['source_pixel_hash_bytes'], pixel_bytes)
        for _ in range(3):
            encoder.bind_batch(batch, budget=budget, ledger=ledger)
            self.assertEqual(learner.make_caches(batch, budget=budget), caches)
            collect(learner, batch, caches, budget=budget, ledger=ledger)
        self.assertEqual(ledger['prefix_calls'], windows)
        self.assertEqual(ledger['frozen_prefix_hash_calls'], 1)
        self.assertEqual(ledger['encoder_source_hash_calls'], 1)
        self.assertEqual(ledger['source_pixel_hash_bytes'], pixel_bytes)
        required = {'schema', 'fence_id', 'kind', 'epoch', 'verified', 'frozen_prefix_sha256',
                    'source_identity_sha256', 'input_identity_sha256', 'cache_identity_sha256'}
        for epoch, kind in enumerate(('INITIAL_VERIFIED', 'BP_VERIFIED'), 1):
            fence = encoder.commit_fence(kind, budget=budget, ledger=ledger)
            self.assertEqual(set(fence), required)
            self.assertEqual(fence['fence_id'], identity({k: v for k, v in fence.items() if k != 'fence_id'}))
            self.assertEqual(fence['epoch'], epoch)
            self.assertEqual(ledger['frozen_prefix_hash_calls'], 1+epoch)
            self.assertEqual(ledger['encoder_source_hash_calls'], 1+epoch)
            self.assertEqual(ledger['source_pixel_hash_bytes'], pixel_bytes*(1+epoch))
        self.assertEqual(budget.counts['prefix_calls'], windows)
        self.assertEqual(ledger['safe_image_bindings'], 2)

    def test_public_numpy_alias_and_owned_replay_scratch_cannot_write_canonical_bytes(self):
        encoder, image, cache, budget, ledger = single()
        window = image.geometry.windows[0]
        expected = encoder.features(image, window, cache, grad=False, budget=budget)
        public = cache.sequences[window.window_yx]
        public.numpy()[:] = 900.
        public.data.zero_()
        held = []
        hook = encoder.backbone.blocks[11].register_forward_pre_hook(lambda module, inputs: held.append(inputs[0]))
        try:
            for _ in range(2):
                actual = encoder.features(image, window, cache, grad=False, budget=budget, ledger=ledger)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            hook.remove()
        self.assertNotEqual(held[0].data_ptr(), held[1].data_ptr())
        self.assertIsNone(held[0]._base)
        self.assertIsNone(held[1]._base)
        self.assertGreater(ledger['safe_cache_owned_copy_bytes'], 0)
        self.assertGreater(ledger['safe_cache_peak_estimated_bytes'], cache.nbytes)
        encoder.commit_fence('INITIAL_VERIFIED', budget=budget)

    def test_initial_empty_cache_fence_is_valid_but_partial_and_later_empty_are_rejected(self):
        encoder, batch, budget, ledger = make_encoder(), make_batch(), make_budget(), {}
        encoder.bind_batch(batch, budget=budget, ledger=ledger)
        initial = encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=ledger)
        self.assertEqual(initial['cache_identity_sha256'], identity([]))
        self.assertEqual(initial['epoch'], 1)
        self.assertEqual(budget.counts['prefix_calls'], 0)
        with self.assertRaisesRegex(CacheIntegrityError, 'complete caches'):
            encoder.commit_fence('BP_VERIFIED', budget=budget)
        encoder.prefix_cache(batch.examples[0].image, budget=budget)
        with self.assertRaisesRegex(CacheIntegrityError, 'complete caches'):
            encoder.commit_fence('INITIAL_VERIFIED', budget=budget)
        self.assertEqual(encoder.session_epoch, 1)
        encoder.prefix_cache(batch.examples[1].image, budget=budget)
        final = encoder.commit_fence('BP_VERIFIED', budget=budget)
        self.assertEqual(final['epoch'], 2)
        self.assertNotEqual(final['cache_identity_sha256'], identity([]))

    def test_ordinary_replacement_storage_stride_and_topology_mutations_invalidate(self):
        def ordinary(e):
            with torch.no_grad():
                e.backbone.pos_embed.add_(.2)
        def replacement(e):
            e.backbone.pos_embed = nn.Parameter(e.backbone.pos_embed.detach().clone(), requires_grad=False)
        def storage(e):
            e.backbone.pos_embed.data = e.backbone.pos_embed.data.clone()
        def stride(e):
            parameter = e.backbone.blocks[0].projection.weight
            parameter.data = parameter.data.t()
        def offset_shape(e):
            e.backbone.pos_embed.data = e.backbone.pos_embed.data[:, 1:]
        def dtype(e):
            e.backbone.pos_embed.data = e.backbone.pos_embed.data.to(torch.float64)
        def topology(e):
            e.backbone.blocks[0] = copy.deepcopy(e.backbone.blocks[0])
        def grad_flag(e):
            e.backbone.pos_embed.requires_grad_(True)
        for mutation in (ordinary, replacement, storage, stride, offset_shape, dtype, topology, grad_flag):
            with self.subTest(mutation=mutation.__name__):
                encoder, image, cache, budget, _ = single()
                snapshot = encoder.selected_state_dict()
                mutation(encoder)
                with self.assertRaises(CacheIntegrityError):
                    encoder.features(image, image.geometry.windows[0], cache, grad=False, budget=budget)
                self.assertFalse(encoder.is_valid)
                encoder.load_selected_state_dict(snapshot)  # rollback remains available
                for operation in (encoder.architecture, encoder._prefix_identity,
                                  lambda: encoder.prefix_cache(image, budget=budget),
                                  lambda: encoder.commit_fence('BP_VERIFIED', budget=budget)):
                    with self.assertRaisesRegex(CacheIntegrityError, 'Permanently invalidated'):
                        operation()

    def test_persistent_prefix_data_write_is_detected_at_global_commit_not_image_exit(self):
        encoder, image, cache, budget, ledger = single()
        previous = encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=ledger)
        version = encoder.backbone.pos_embed._version
        with encoder.controlled_pass(image, cache, budget=budget, ledger=ledger) as token:
            encoder.backbone.pos_embed.data.add_(.2)
            encoder.features(image, image.geometry.windows[0], cache, grad=False,
                budget=budget, ledger=ledger, validation_token=token)
        self.assertEqual(encoder.backbone.pos_embed._version, version)
        self.assertEqual(ledger['frozen_prefix_hash_calls'], 2)
        with self.assertRaisesRegex(CacheIntegrityError, 'raw-storage'):
            encoder.commit_fence('BP_VERIFIED', budget=budget, ledger=ledger)
        self.assertEqual(encoder.session_epoch, previous['epoch'])
        self.assertFalse(encoder.is_valid)
        with self.assertRaises(CacheIntegrityError):
            _ = cache.sequences

    def test_selected_raw_pass_mutation_and_wrong_expired_token_rejected(self):
        encoder, image, cache, budget, _ = single()
        window = image.geometry.windows[0]
        snapshot = encoder.selected_state_dict()
        with self.assertRaisesRegex(CacheIntegrityError, 'raw-storage'):
            with encoder.controlled_pass(image, cache, budget=budget):
                encoder.fusion[0].weight.data.add_(.1)
        self.assertTrue(encoder.is_valid)
        encoder.load_selected_state_dict(snapshot)
        with encoder.controlled_pass(image, cache, budget=budget) as token:
            with self.assertRaises(CacheIntegrityError):
                encoder.features(image, window, cache, budget=budget, validation_token=object())
            other = make_image('unbound')
            with self.assertRaises(CacheIntegrityError):
                encoder.features(other, other.geometry.windows[0], cache, budget=budget, validation_token=token)
            with self.assertRaises(CacheIntegrityError):
                encoder.features(image, replace(window), cache, budget=budget, validation_token=token)
        with self.assertRaisesRegex(CacheIntegrityError, 'expired'):
            encoder.features(image, window, cache, budget=budget, validation_token=token)
        foreign, _, foreign_cache, _, _ = single()
        with self.assertRaisesRegex(CacheIntegrityError, 'ancestry'):
            foreign.features(image, window, cache, budget=budget)
        self.assertTrue(encoder.is_valid)
        self.assertTrue(foreign.is_valid)
        self.assertIsNot(cache, foreign_cache)

    def test_unsafe_readonly_input_and_geometry_aliases_get_global_raw_validation(self):
        for target in ('pixels', 'geometry', 'batch'):
            with self.subTest(target=target):
                encoder, batch, budget = make_encoder(), make_batch(), make_budget()
                encoder.bind_batch(batch, budget=budget)
                caches = tuple(encoder.prefix_cache(e.image, budget=budget) for e in batch.examples)
                encoder.commit_fence('INITIAL_VERIFIED', budget=budget)
                image = batch.examples[0].image
                array = image.rgb if target == 'pixels' else (
                    image.geometry.windows[0].coo_values if target == 'geometry' else batch.weights)
                self.assertFalse(array.flags.writeable)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    unsafe = torch.from_numpy(array)
                unsafe.reshape(-1)[0] += 1
                encoder.features(image, image.geometry.windows[0], caches[0], grad=False, budget=budget)
                with self.assertRaisesRegex(CacheIntegrityError, 'raw bytes'):
                    encoder.commit_fence('BP_VERIFIED', budget=budget)
                self.assertFalse(encoder.is_valid)
                self.assertEqual(encoder.session_epoch, 1)

    def test_private_cache_raw_corruption_and_handle_tamper_are_rejected(self):
        encoder, image, cache, budget, _ = single()
        record = encoder._records[id(cache)]
        raw = record.entries[0][1]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.frombuffer(raw, dtype=torch.float32)[0] += 1
        with self.assertRaisesRegex(CacheIntegrityError, 'canonical cache raw bytes'):
            encoder.commit_fence('INITIAL_VERIFIED', budget=budget)
        self.assertFalse(encoder.is_valid)
        encoder, image, cache, budget, _ = single()
        object.__setattr__(cache, '_metadata_json', '{}')
        with self.assertRaisesRegex(CacheIntegrityError, 'handle'):
            encoder.features(image, image.geometry.windows[0], cache, budget=budget)

    def test_source_change_at_fence_invalidates_and_architecture_declares_new_policy(self):
        encoder, image, cache, budget, ledger = single()
        architecture = encoder.architecture()
        self.assertEqual(architecture['schema'], 'virtualst.native_micro.encoder.v002')
        self.assertEqual(architecture['source_identity']['schema'], 'virtualst.native_micro.encoder_source.v002')
        self.assertEqual(architecture['execution_policy'], POLICY_ID)
        calls = ledger['encoder_source_hash_calls']
        encoder.architecture()
        self.assertEqual(ledger['encoder_source_hash_calls'], calls)
        changed = copy.deepcopy(encoder._source_identity())
        changed['files']['safe_encoder']['sha256'] = '0'*64
        with patch.object(encoder, '_raw_source_identity', return_value=changed):
            with self.assertRaisesRegex(CacheIntegrityError, 'source bytes'):
                encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=ledger)
        self.assertFalse(encoder.is_valid)

    def test_budget_entry_and_post_hash_cap_do_not_create_verified_epoch(self):
        now = [0.]
        encoder, batch = make_encoder(), make_batch()
        budget = make_budget(seconds=1., clock=lambda: now[0])
        now[0] = 1.
        with self.assertRaises(BudgetExceeded):
            encoder.bind_batch(batch, budget=budget)
        self.assertEqual(encoder.session_counts, {})
        self.assertEqual(encoder.session_epoch, 0)
        encoder, image, cache, budget, ledger = single()
        budget.clock = lambda: now[0]
        budget.started, now[0] = 0., 0.
        raw_prefix = encoder._raw_prefix_identity
        def expire_after_hash(costs=None):
            result = raw_prefix(costs)
            now[0] = budget.seconds
            return result
        with patch.object(encoder, '_raw_prefix_identity', side_effect=expire_after_hash):
            with self.assertRaises(BudgetExceeded):
                encoder.commit_fence('INITIAL_VERIFIED', budget=budget, ledger=ledger)
        self.assertEqual(encoder.session_epoch, 0)
        self.assertTrue(encoder.is_valid)
        self.assertEqual(ledger['frozen_prefix_hash_calls'], 2)
        self.assertEqual(ledger['safe_global_fence_attempts'], 1)
        self.assertEqual(ledger['safe_global_fence_failures'], 1)
        self.assertGreater(ledger['safe_global_fence_host_seconds'], 0.)
        encoder, image = make_encoder(), make_image()
        budget = make_budget(max_bytes=1024)
        with self.assertRaises(BudgetExceeded):
            encoder.prefix_cache(image, budget=budget)
        self.assertEqual(budget.counts['prefix_calls'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
