"""Only invented CPU32 12-block encoders; never load actual model weights."""
import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.he_st_native_geometry_v001 import build_geometry
from virtualst.he_st_native_learner_v001.contracts import ImageInput, LearnerBudget, BudgetExceeded
from virtualst.he_st_native_learner_v001.encoder import WindowEncoder, PrefixCache
from virtualst.he_st_native_learner_v001.render import render_window, transform_metadata


COUNTS = {'fake_backbone_constructions': 0, 'fake_full_forwards': 0,
          'fake_patch_embed_calls': 0, 'fake_block_calls': 0, 'fake_late_block_calls': 0,
          'backwards': 0, 'actual_model_constructions': 0, 'actual_base_loads': 0,
          'actual_weight_reads': 0, 'optimizer_updates': 0}
LEDGERS = []
BUDGETS = []


class FakePatch(nn.Module):
    num_patches = 196

    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(3, dim)

    def forward(self, views):
        COUNTS['fake_patch_embed_calls'] += 1
        return self.projection(F.avg_pool2d(views, 16).flatten(2).transpose(1, 2))


class FakeAttentionBlock(nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = index
        self.qkv = nn.Linear(dim, 3*dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2*dim), nn.SiLU(), nn.Linear(2*dim, dim))

    def forward(self, x):
        COUNTS['fake_block_calls'] += 1
        COUNTS['fake_late_block_calls'] += int(self.index == 11)
        q, k, v = self.qkv(x).chunk(3, -1)
        weights = (q @ k.transpose(-1, -2) / x.shape[-1]**0.5).softmax(-1)
        x = x + .12*self.out(weights @ v)
        return x + .08*self.mlp(x)


class FakeBackbone(nn.Module):
    constructed_fake = True
    fake_id = 'native_encoder_constructed_full_attention_12block_v001'
    num_prefix_tokens = 1

    def __init__(self, dim=4):
        super().__init__()
        COUNTS['fake_backbone_constructions'] += 1
        self.embed_dim = dim
        self.patch_embed = FakePatch(dim)
        self.cls_token = nn.Parameter(torch.linspace(-.3, .4, dim)[None, None, :])
        self.pos_embed = nn.Parameter(torch.randn(1, 197, dim)*.035)
        self.patch_drop = nn.Dropout(.35)
        self.norm_pre = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([FakeAttentionBlock(dim, i) for i in range(12)])
        self.norm = nn.LayerNorm(dim)

    def _pos_embed(self, x):
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed

    def forward_features(self, views):
        COUNTS['fake_full_forwards'] += 1
        x = self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(views))))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def make_encoder(*, seed=71, hidden=4, dim=4, device='cpu'):
    """Reusable honest fake factory; caller controls no actual base weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        backbone = FakeBackbone(dim)
    return WindowEncoder(backbone, hidden=hidden, seed=seed, device=device)


def make_image(*, image_id='invented_image', source_id='invented_source',
               width=28, height=28, window_side=28, centers_xy=None):
    centers = [[1., 1.], [9., 9.]] if centers_xy is None else centers_xy
    yy, xx = np.indices((height, width))
    rgb = np.stack(((17*xx+3*yy)%256, (11*yy+xx)%256, (7*xx+13*yy)%256), -1).astype(np.uint8)
    geometry = build_geometry(source_id=source_id, image_id=image_id,
        image_width=width, image_height=height, support_ids=[f'bag{i}' for i in range(len(centers))],
        centers_xy=centers, window_side=window_side, tokens_per_side=14)
    return ImageInput(rgb, geometry)


def make_budget(**changes):
    values = dict(seconds=40., max_bytes=64*1024**2, max_prefix_calls=100,
                  max_late_calls=100, max_backwards=20, max_updates=10, max_trials=20,
                  max_outer=20, max_head=100, max_root=100, max_cg=100)
    values.update(changes)
    result = LearnerBudget(**values)
    BUDGETS.append(result)
    return result


def new_ledger():
    result = {}
    LEDGERS.append(result)
    return result


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_forward_equals_cached_late_and_intercept(self):
        encoder, image, ledger, budget = make_encoder(), make_image(), new_ledger(), make_budget()
        cache = encoder.prefix_cache(image, budget=budget, ledger=ledger)
        for window in image.geometry.windows:
            actual = encoder.features(image, window, cache, grad=False, budget=budget, ledger=ledger)
            with torch.no_grad():
                seq = encoder.backbone.forward_features(render_window(image, window, ledger=ledger))
                local = seq[0, torch.tensor(window.local_token_indices)+1]
                context = seq[1, torch.tensor(window.context_token_indices)+1]
                fused = encoder.fusion(torch.cat((local, context), 1)).to(torch.float64)
                expected = torch.cat((fused, torch.ones((fused.shape[0], 1), dtype=torch.float64)), 1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual.dtype, torch.float64)
            self.assertEqual(actual.device.type, 'cpu')
            self.assertFalse(actual.requires_grad)
            self.assertTrue(torch.equal(actual[:, -1], torch.ones_like(actual[:, -1])))
        self.assertEqual(cache.nbytes, len(image.geometry.windows)*2*197*encoder.embed_dim*4)
        self.assertEqual(ledger['prefix_calls'], budget.counts['prefix_calls'])
        self.assertEqual(ledger['late_calls'], budget.counts['late_calls'])
        self.assertEqual(ledger['local_views_rendered'], ledger['context_views_rendered'])

    def test_full_sequence_cls_and_unselected_spatial_attention_dependence(self):
        encoder = make_encoder()
        image = make_image(centers_xy=[[1., 1.]])
        cache = encoder.prefix_cache(image, budget=make_budget())
        window = image.geometry.windows[0]
        sequence = cache.sequences[window.window_yx]
        selected = torch.tensor(window.local_token_indices)+1
        unselected = next(i for i in range(1, 197) if i not in selected)
        with torch.no_grad():
            expected = encoder.backbone.norm(encoder.backbone.blocks[11](sequence))[0, selected]
            for branch in (0, 1):
                for token in (0, unselected):
                    perturbed = sequence.clone()
                    perturbed[branch, token] += torch.tensor([4., -3., 2., -1.])
                    late = encoder.backbone.norm(encoder.backbone.blocks[11](perturbed))
                    gather = selected if branch == 0 else torch.tensor(window.context_token_indices)+1
                    baseline = encoder.backbone.norm(encoder.backbone.blocks[11](sequence))[branch, gather]
                    self.assertGreater(float((late[branch, gather]-baseline).abs().max()), 1e-7)
            reduced = encoder.backbone.norm(encoder.backbone.blocks[11](sequence[:, selected]))[0]
            self.assertGreater(float((reduced-expected).abs().max()), 1e-6)

    def test_gradients_both_views_selected_only_and_eval_rng(self):
        encoder, image, ledger, budget = make_encoder(), make_image(), new_ledger(), make_budget()
        cache = encoder.prefix_cache(image, budget=budget, ledger=ledger)
        window = image.geometry.windows[0]
        captured = []
        handle = encoder.backbone.blocks[11].register_forward_hook(lambda module, args, out: (out.retain_grad(), captured.append(out)) and None)
        state = torch.random.get_rng_state().clone()
        encoder.train(True)
        h = encoder.features(image, window, cache, grad=True, budget=budget, ledger=ledger)
        first = h.detach().clone()
        budget.consume('backwards'); COUNTS['backwards'] += 1
        h[:, :-1].square().sum().backward()
        handle.remove()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertFalse(any(module.training for module in encoder.modules()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for name, p in encoder.backbone.named_parameters()
                            if not name.startswith(('blocks.11.', 'norm.'))))
        for prefix in ('backbone.blocks.11.', 'backbone.norm.', 'fusion.'):
            grads = [p.grad for name, p in encoder.selected_named_parameters() if name.startswith(prefix)]
            self.assertTrue(grads)
            self.assertTrue(all(g is not None and bool(torch.isfinite(g).all()) for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 1e-8)
        for branch in (0, 1):
            self.assertGreater(float(captured[0].grad[branch].abs().sum()), 1e-8)
        torch.testing.assert_close(first, encoder.features(image, window, cache, grad=False, budget=budget), rtol=0, atol=0)

    def test_cache_sealed_copy_stale_image_source_geometry_and_prefix(self):
        encoder, image, budget = make_encoder(), make_image(), make_budget()
        cache = encoder.prefix_cache(image, budget=budget)
        snapshot = cache.sequences
        snapshot[next(iter(snapshot))].zero_()
        metadata = cache.metadata
        metadata['boundary'] = 'wrong'
        encoder.validate_cache(image, cache)
        with self.assertRaises(TypeError):
            snapshot[(99, 99)] = torch.zeros(1)
        with self.assertRaises(Exception):
            cache.nbytes = 0
        for other in (make_image(image_id='other'), make_image(source_id='other'),
                      make_image(centers_xy=[[2., 1.], [9., 9.]]),
                      ImageInput(np.zeros_like(image.rgb), image.geometry)):
            with self.assertRaisesRegex(ValueError, 'Stale'):
                encoder.validate_cache(other, cache)
        with torch.no_grad():
            encoder.backbone.patch_embed.projection.weight[0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'Stale'):
            encoder.validate_cache(image, cache)

    def test_cache_selected_update_is_valid_but_reference_transform_and_tamper_rejected(self):
        encoder, image = make_encoder(), make_image()
        cache = encoder.prefix_cache(image, budget=make_budget())
        with torch.no_grad():
            next(iter(encoder.selected_named_parameters()))[1].add_(.01)
        encoder.validate_cache(image, cache)
        with patch('virtualst.he_st_native_learner_v001.encoder.transform_metadata', return_value={'changed': True}):
            with self.assertRaisesRegex(ValueError, 'Stale'):
                encoder.validate_cache(image, cache)
        with patch.object(encoder, '_source_identity', return_value={'changed_source': True}):
            with self.assertRaisesRegex(ValueError, 'Stale'):
                encoder.validate_cache(image, cache)
        other = make_encoder()
        other._base_reference_json = '{"kind":"different"}'
        with self.assertRaisesRegex(ValueError, 'Stale'):
            other.validate_cache(image, cache)
        cache._entries[0][1][0, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'Mutated'):
            encoder.validate_cache(image, cache)

    def test_inference_prefix_or_inference_cache_rejected(self):
        encoder, image = make_encoder(), make_image()
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, 'inference'):
                encoder.prefix_cache(image, budget=make_budget())
        cache = encoder.prefix_cache(image, budget=make_budget())
        with torch.inference_mode():
            bad = cache._entries[0][1].clone()
        forged = replace(cache, _entries=((cache._entries[0][0], bad),))
        with self.assertRaisesRegex(ValueError, 'Ordinary'):
            encoder.validate_cache(image, forged)

    def test_state_roundtrip_and_all_validation_before_mutation(self):
        encoder = make_encoder()
        state = encoder.selected_state_dict()
        self.assertTrue(all(name.startswith(('backbone.blocks.11.', 'backbone.norm.', 'fusion.')) for name in state))
        self.assertTrue(all(value.device.type == 'cpu' and value.dtype == torch.float32 for value in state.values()))
        clone = make_encoder(seed=99)
        clone.load_selected_state_dict(state)
        for name, value in state.items():
            self.assertTrue(torch.equal(value, clone.selected_state_dict()[name]))
        before = encoder.selected_state_dict()
        for variation in ('shape', 'dtype', 'nonfinite', 'missing', 'extra'):
            invalid = {name: value.clone() for name, value in state.items()}
            last = list(invalid)[-1]
            if variation == 'shape': invalid[last] = torch.zeros(123)
            if variation == 'dtype': invalid[last] = invalid[last].to(torch.float64)
            if variation == 'nonfinite': invalid[last].view(-1)[0] = float('nan')
            if variation == 'missing': invalid.pop(last)
            if variation == 'extra': invalid['unexpected'] = torch.zeros(1)
            with self.assertRaises(ValueError): encoder.load_selected_state_dict(invalid)
            self.assertTrue(all(torch.equal(value, encoder.selected_state_dict()[name]) for name, value in before.items()))

    def test_incompatible_and_nonnominal_token_backbone_rejected(self):
        for field, value in (('num_prefix_tokens', 2), ('embed_dim', None), ('blocks', nn.ModuleList([nn.Identity()]*11)),
                             ('forward_features', None)):
            with torch.random.fork_rng(devices=[]):
                backbone = FakeBackbone()
            setattr(backbone, field, value)
            with self.assertRaises(ValueError): WindowEncoder(backbone)
        with torch.random.fork_rng(devices=[]):
            backbone = FakeBackbone()
        backbone.patch_embed.num_patches = 49
        with self.assertRaises(ValueError): WindowEncoder(backbone)
        with torch.random.fork_rng(devices=[]):
            backbone = FakeBackbone()
        backbone.blocks[11] = backbone.blocks[0]
        with self.assertRaisesRegex(ValueError, 'alias'): WindowEncoder(backbone)

    def test_finite_work_and_memory_budget_guards(self):
        encoder, image = make_encoder(), make_image()
        with self.assertRaises(BudgetExceeded):
            encoder.prefix_cache(image, budget=make_budget(max_prefix_calls=0))
        with self.assertRaises(BudgetExceeded):
            encoder.prefix_cache(image, budget=make_budget(max_bytes=32))
        cache = encoder.prefix_cache(image, budget=make_budget())
        with self.assertRaises(BudgetExceeded):
            encoder.features(image, image.geometry.windows[0], cache, budget=make_budget(max_late_calls=0))
        clock = iter([0., 2.])
        budget = make_budget(seconds=1., clock=lambda: next(clock))
        with self.assertRaises(BudgetExceeded): budget.check()

    def test_initialization_deterministic_without_caller_rng_mutation(self):
        state = torch.random.get_rng_state().clone()
        first, second = make_encoder(), make_encoder()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(first.architecture(), second.architecture())
        self.assertTrue(all(torch.equal(v, second.selected_state_dict()[k]) for k, v in first.selected_state_dict().items()))
        self.assertEqual(first.architecture()['execution_kind'], 'constructed_cpu')

    def test_controlled_pass_validation_bytes_linear_and_expired_token(self):
        encoder = make_encoder()
        image = make_image(width=91, height=28, centers_xy=[[1., 1.], [35., 1.], [85., 1.]])
        budget, ledger = make_budget(), new_ledger()
        cache = encoder.prefix_cache(image, budget=budget)
        self.assertGreaterEqual(len(image.geometry.windows), 3)
        with encoder.controlled_pass(image, cache, budget=budget, ledger=ledger) as token:
            for window in image.geometry.windows:
                actual = encoder.features(image, window, cache, grad=False, budget=budget,
                                          ledger=ledger, validation_token=token)
                reference = encoder.features(image, window, cache, grad=False, budget=budget)
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertEqual(ledger['frozen_prefix_hash_calls'], 2)
        self.assertEqual(ledger['encoder_source_hash_calls'], 2)
        self.assertEqual(ledger['prefix_cache_validation_read_bytes'], 2*cache.nbytes)
        self.assertEqual(ledger['controlled_pass_window_hash_bytes'], cache.nbytes)
        self.assertEqual(ledger['controlled_pass_window_checks'], len(image.geometry.windows))
        self.assertEqual(ledger['controlled_pass_completions'], 1)
        with self.assertRaisesRegex(ValueError, 'expired'):
            encoder.features(image, image.geometry.windows[0], cache, budget=budget, validation_token=token)

    def test_controlled_pass_mutation_midpass_rejected(self):
        for mutation in ('cache_raw_storage', 'prefix_raw_storage', 'selected_version', 'selected_raw_storage', 'source'):
            encoder, image, budget, ledger = make_encoder(), make_image(), make_budget(), new_ledger()
            cache = encoder.prefix_cache(image, budget=budget)
            manager = patch.object(encoder, '_source_identity', return_value={'source_changed': True})
            with self.assertRaises(ValueError):
                with encoder.controlled_pass(image, cache, budget=budget, ledger=ledger) as token:
                    encoder.features(image, image.geometry.windows[0], cache, grad=False, budget=budget,
                                     validation_token=token, ledger=ledger)
                    if mutation == 'cache_raw_storage':
                        cache._entries[0][1].numpy()[0, 0, 0] += .125
                    if mutation == 'prefix_raw_storage':
                        encoder.backbone.patch_embed.projection.weight.data[0, 0] += .125
                    if mutation == 'selected_version':
                        with torch.no_grad(): next(iter(encoder.selected_named_parameters()))[1].add_(.125)
                    if mutation == 'selected_raw_storage':
                        next(iter(encoder.selected_named_parameters()))[1].data[0, 0] += .125
                    if mutation == 'source': manager.start()
            if mutation == 'source': manager.stop()
            self.assertEqual(ledger['controlled_pass_interruptions'], 1)
            self.assertFalse(token.active)

    def test_fusion_precision_does_not_follow_global_default(self):
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            encoder = make_encoder()
        finally:
            torch.set_default_dtype(old)
        self.assertTrue(all(p.dtype == torch.float32 for p in encoder.parameters()))


class RendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_pixel_centers_bilinear_and_white_before_normalize(self):
        image = make_image(width=2, height=2, window_side=2, centers_xy=[[0., 0.]])
        rgb = np.array([[[0, 64, 128], [255, 192, 128]], [[100, 200, 250], [10, 20, 30]]], dtype=np.uint8)
        image = ImageInput(rgb, image.geometry)
        window = replace(image.geometry.windows[0], nominal_box=(0., 0., 224., 224.),
                         context_box=(-.5, -.5, 223.5, 223.5))
        ledger = new_ledger()
        out = render_window(image, window, ledger=ledger)
        # Output(0,0) local is source center(.5,.5); context(0,0) is (0,0),
        # which has one-quarter corner weight and three-quarters white taps.
        torch.testing.assert_close(out[0, :, 0, 0], torch.tensor(rgb[0, 0]/255.*2-1, dtype=torch.float32), atol=1e-6, rtol=0)
        expected = (rgb[0, 0]/255.*.25+.75)*2-1
        torch.testing.assert_close(out[1, :, 0, 0], torch.tensor(expected, dtype=torch.float32), atol=1e-6, rtol=0)
        # Local output(0,1) samples source(1.5,.5), preserving a source center.
        torch.testing.assert_close(out[0, :, 0, 1], torch.tensor(rgb[0, 1]/255.*2-1, dtype=torch.float32), atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(out[:, :, -1, -1], torch.ones((2, 3))))
        self.assertEqual(tuple(out.shape), (2, 3, 224, 224))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(ledger['source_rgb_read_bytes'], rgb.nbytes)

    def test_fractional_partial_nominal_box_and_metadata(self):
        image = make_image(width=2, height=2, window_side=2, centers_xy=[[0., 0.]])
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        image = ImageInput(rgb, image.geometry)
        window = replace(image.geometry.windows[0], nominal_box=(-1., -1., 223., 223.), context_box=(.5, .5, 224.5, 224.5))
        out = render_window(image, window)
        self.assertTrue(torch.equal(out[0, :, 0, 0], torch.ones(3)))
        self.assertTrue(torch.equal(out[0, :, 1, 1], -torch.ones(3)))
        self.assertTrue(torch.equal(out[1, :, 0, 0], -torch.ones(3)))
        torch.testing.assert_close(out[1, :, 1, 1], torch.full((3,), .5), rtol=0, atol=1e-6)
        meta = transform_metadata()
        self.assertEqual(meta['interpolation'], 'bilinear')
        self.assertFalse(meta['align_corners'])
        self.assertEqual(meta['backend_version'], torch.__version__)
        self.assertIn('BEFORE', meta['white_padding_rule'])

    def test_roi_equals_full_reference_and_avoids_whole_image_float_copy(self):
        image = make_image(width=320, height=256, centers_xy=[[201., 103.]])
        window = image.geometry.windows[0]
        ledger = new_ledger()
        actual = render_window(image, window, ledger=ledger)
        # Independent full-frame implementation of the frozen nominal sampling law.
        source = torch.tensor(image.rgb.copy(), dtype=torch.float64).permute(2, 0, 1)/255.
        centers = torch.arange(224, dtype=torch.float64)+.5
        grids = []
        for x0, y0, x1, y1 in (window.nominal_box, window.context_box):
            x = (x0+centers*(x1-x0)/224.)*2/image.geometry.image_width-1
            y = (y0+centers*(y1-y0)/224.)*2/image.geometry.image_height-1
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            grids.append(torch.stack((xx, yy), -1))
        expected = 2*(F.grid_sample((source-1.)[None].expand(2, -1, -1, -1), torch.stack(grids),
                     mode='bilinear', padding_mode='zeros', align_corners=False)+1.)-1.
        error = float((actual.to(torch.float64)-expected).abs().max())
        ledger['ROI_vs_full64_reference_max_abs_error'] = error
        self.assertLess(error, 2e-5)
        self.assertLess(ledger['source_rgb_read_bytes'], image.rgb.nbytes/10)
        self.assertIn('bilinear taps', transform_metadata()['roi_rule'])
        # Fully exterior boxes must allocate no source ROI and return exact white.
        exterior = replace(window, nominal_box=(400., 400., 428., 428.), context_box=(386., 386., 442., 442.))
        outside_ledger = new_ledger()
        white = render_window(image, exterior, ledger=outside_ledger)
        self.assertTrue(torch.equal(white, torch.ones_like(white)))
        self.assertEqual(outside_ledger['source_rgb_read_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
