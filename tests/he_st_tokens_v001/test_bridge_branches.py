"""Constructed-only CPU checks of the token/native-score autograd boundary.

No timm, checkpoint, biological payload, optimizer, or scientific fitting is used.
The fake has twelve actual attention/MLP blocks so shared late gradients cannot
stand in for the separately retained local and mapped-context branch gradients.
"""
from collections import Counter
import math
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.score import masked_score, masked_score_gradient
from virtualst.he_st_tokens_v001.checks import validate_native_connectivity
from virtualst.he_st_tokens_v001.contract import NativeScoreRecord, TokenHOnlyInputs
from virtualst.he_st_tokens_v001.geometry import TokenGeometry
from virtualst.he_st_tokens_v001.model import NativeTokenAdapter


COUNTS = Counter()
EVIDENCE = {}
EMBEDDING_DIM = 8
B_INIT = ((.70, .20, .10), (.10, .25, .65))


class FakeAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attention = ((q @ k.transpose(-1, -2)) / math.sqrt(x.shape[-1])).softmax(dim=-1)
        return self.proj(attention @ v)


class FakeBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = FakeAttention(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        x = x + .1 * self.attn(self.norm1(x))
        return x + .1 * self.mlp(self.norm2(x))


class FakeTokenBackbone(nn.Module):
    """A tiny real nn graph, deliberately unrelated to any stored base model."""
    def __init__(self, width=EMBEDDING_DIM):
        super().__init__()
        COUNTS['fake_backbone_constructors'] += 1
        self.patch_embed = nn.Linear(3, width)
        self.cls_token = nn.Parameter(torch.linspace(-.2, .2, width).reshape(1, 1, width))
        self.blocks = nn.ModuleList(FakeBlock(width) for _ in range(12))
        self.norm = nn.LayerNorm(width)
        position = torch.arange(197, dtype=torch.float32).reshape(197, 1)
        channel = torch.arange(1, width + 1, dtype=torch.float32).reshape(1, width)
        self.register_buffer('position', .03 * (position * channel / 197.).sin().unsqueeze(0))
        self.perturb_branch = None

    def forward_features(self, views):
        COUNTS['fake_backbone_forward_features_calls'] += 1
        if tuple(views.shape) != (2, 3, 224, 224) or views.dtype != torch.float32 or views.device.type != 'cpu':
            raise AssertionError('The fake receives one local/context CPU32 batch of two')
        patches = F.avg_pool2d(views, kernel_size=16, stride=16).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(2, -1, -1), self.patch_embed(patches)), dim=1) + self.position
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if self.perturb_branch is not None:
            # Change patch tokens only, before adapter fusion; leave both CLS
            # vectors and the other view exactly unchanged. Unequal channel and
            # position shifts avoid a LayerNorm-invariant constant direction.
            row = {'local': 0, 'context': 1}[self.perturb_branch]
            shift = .4 * F.one_hot(torch.arange(196) % x.shape[-1], x.shape[-1]).to(x.dtype)
            shift = shift + .1 * torch.arange(x.shape[-1], dtype=x.dtype).reshape(1, -1)
            x = x.clone()
            x[row, 1:] = x[row, 1:] + shift
        return x

    def forward(self, _):
        COUNTS['forbidden_fake_legacy_forward_calls'] += 1
        raise AssertionError('Adapter must call forward_features directly once')


def branch_gradient_summary(comp):
    result = {}
    for name in ('local_tokens', 'mapped_context_tokens'):
        grad = comp[name].grad
        result[name] = {'present': grad is not None,
                        'finite': grad is not None and bool(torch.isfinite(grad).all()),
                        'l1': float(grad.abs().sum()) if grad is not None else 0.}
    return result


def require_behavior_change(before, after, branch):
    delta = float((after - before).abs().max())
    if not math.isfinite(delta) or delta <= 1e-8:
        raise AssertionError(f'{branch}: patch-token perturbation must change native mu')
    return delta


class NativeBridgeBranchesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(20261017)
        cls.geometry = TokenGeometry.standard448()
        y, x = np.indices((448, 448), dtype=np.int32)
        cls.canvas = np.stack(((3*x + y) % 256, (x + 5*y) % 256, (7*x + 11*y) % 256), axis=-1).astype(np.uint8)
        cls.image = TokenHOnlyInputs(cls.canvas, cls.geometry, input_id='fake_asymmetric448_rgb',
                                    source_group='constructed_fake_only', section_id='fake_section')
        targets = np.array([[3., 0., 1.], [1., np.nan, 2.], [0., 2., 1.], [2., 1., 0.]], dtype=np.float64)
        cls.record = NativeScoreRecord(cls.image, targets, np.isfinite(targets),
                                       np.array([.1, .2, .3, .4], dtype=np.float64),
                                       evidence_kind='constructed_integer', truth_input_id='handwritten_fake_integer_targets')
        cls.backbone = FakeTokenBackbone()
        COUNTS['native_adapter_constructors'] += 1
        cls.model = NativeTokenAdapter(cls.backbone, embedding_dim=EMBEDDING_DIM, hidden=6,
                                       geometry=cls.geometry, device='cpu', seed=20261017, B_init=B_INIT)
        COUNTS['seeded_linear_head_constructors'] += 3
        EVIDENCE['parameter_report'] = cls.model.parameter_report()
        EVIDENCE['image_identity'] = cls.image.identity
        EVIDENCE['score_record_identity'] = cls.record.identity
        EVIDENCE['geometry_identity'] = cls.geometry.identity
        EVIDENCE['scope'] = {'fake_only': True, 'cpu_threads': torch.get_num_threads(),
                             'cpu_interop_threads': torch.get_num_interop_threads(),
                             'backbone_and_head_dtype': 'torch.float32', 'native_dtype': 'torch.float64',
                             'native_device': 'cpu', 'kappa': 2., 'beta': 0., 'lambda_R': 0.}

    def setUp(self):
        self.model.zero_grad(set_to_none=True)
        self.backbone.perturb_branch = None

    def forward_once(self, *, gradients=True):
        before = COUNTS['fake_backbone_forward_features_calls']
        with torch.set_grad_enabled(gradients):
            comp = self.model(self.image, retain_branches=True)
        COUNTS['native_adapter_forward_calls'] += 1
        self.assertEqual(COUNTS['fake_backbone_forward_features_calls'] - before, 1)
        return comp

    def backward_native(self, comp):
        loss = masked_score(comp['mu'], self.record, kappa=2., beta=0., B=comp['B_cpu'], neural_penalty=0.)
        self.assertEqual(loss.dtype, torch.float64)
        self.assertEqual(loss.device.type, 'cpu')
        self.assertTrue(bool(torch.isfinite(loss)))
        COUNTS['native_score_backward_calls'] += 1
        loss.backward()
        return float(loss.detach())

    def shared_group_gradients(self):
        result = {}
        for group, prefix in (('late_attention', 'blocks.11.attn.'),
                              ('late_mlp', 'blocks.11.mlp.'), ('final_norm', 'norm.')):
            params = [p for name, p in self.backbone.named_parameters() if name.startswith(prefix)]
            self.assertTrue(params, prefix)
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params), prefix)
            total = sum(float(p.grad.abs().sum()) for p in params)
            self.assertGreater(total, 0., prefix)
            result[group] = {'l1': total, 'parameter_tensors': len(params)}
        for name, p in self.backbone.named_parameters():
            allowed = name.startswith('blocks.11.') or name.startswith('norm.')
            self.assertEqual(p.requires_grad, allowed, name)
            if not allowed:
                self.assertIsNone(p.grad, name)
        return result

    def test_01_native_score_bridge_and_separate_branch_gradients(self):
        self.assertIsInstance(self.geometry.operator, SupportOperator)
        self.assertEqual(self.geometry.operator.shape, (4, 196))
        dense = self.geometry.operator.to_dense()
        np.testing.assert_array_equal(np.count_nonzero(dense, axis=1), [49, 49, 49, 49])
        np.testing.assert_allclose(dense[dense > 0], np.full(196, 1./49.), rtol=0, atol=0)
        np.testing.assert_allclose(dense.sum(axis=0), np.full(196, 1./49.), rtol=0, atol=0)
        expected_mapping = tuple(14*((120 + 16*r)//32) + (120 + 16*c)//32 for r in range(14) for c in range(14))
        self.assertEqual(self.geometry.local_to_context, expected_mapping)
        self.assertEqual(len(set(expected_mapping)), 64)
        views = self.geometry.views(self.canvas)
        self.assertEqual(tuple(views.shape), (2, 3, 224, 224))
        expected_local = (torch.tensor(self.canvas[112:336, 112:336].copy(), dtype=torch.float32).permute(2, 0, 1)/255. - .5)/.5
        torch.testing.assert_close(views[0], expected_local, rtol=0, atol=0)

        comp = self.forward_once()
        self.assertEqual(tuple(comp['sequence'].shape), (2, 197, EMBEDDING_DIM))
        for key in ('local_tokens', 'context_tokens', 'mapped_context_tokens'):
            self.assertEqual(tuple(comp[key].shape), (196, EMBEDDING_DIM))
        self.assertEqual(tuple(comp['V_device'].shape), (196, 2))
        self.assertEqual(comp['V_device'].dtype, torch.float32)
        for key in ('V_cpu', 'B_cpu', 'mu'):
            self.assertEqual(comp[key].dtype, torch.float64, key)
            self.assertEqual(comp[key].device.type, 'cpu', key)
            self.assertTrue(bool(torch.isfinite(comp[key]).all() & (comp[key] > 0).all()), key)
        self.assertEqual(tuple(comp['mu'].shape), (4, 3))
        torch.testing.assert_close(comp['B_cpu'], torch.tensor(B_INIT, dtype=torch.float64), rtol=0, atol=1e-15)
        self.assertEqual(self.model.profile_logits.dtype, torch.float64)
        self.assertTrue(all(p.dtype == torch.float32 for layer in (self.model.fusion, self.model.amplitude, self.model.gate) for p in layer.parameters()))
        for key in ('V_device', 'V_cpu', 'mu'):
            comp[key].retain_grad()
        score = self.backward_native(comp)
        # Native analytic derivatives and the sparse adjoint identify the exact
        # accepted CPU64 score/operator path before checking the dtype bridge.
        analytic_mu = masked_score_gradient(comp['mu'].detach().numpy(), self.record, kappa=2.)
        torch.testing.assert_close(comp['mu'].grad, torch.tensor(analytic_mu), rtol=1e-12, atol=1e-14)
        self.assertEqual(float(comp['mu'].grad[1, 1]), 0.)
        self.assertNotEqual(float(comp['mu'].grad[0, 1]), 0.)  # observed zero contributes
        expected_v_grad = self.geometry.operator.adjoint(comp['mu'].grad @ comp['B_cpu'].detach().T)
        torch.testing.assert_close(comp['V_cpu'].grad, expected_v_grad, rtol=1e-12, atol=1e-14)
        self.assertGreater(float(comp['V_device'].grad.abs().sum()), 0.)
        torch.testing.assert_close(comp['V_device'].grad, comp['V_cpu'].grad.to(torch.float32), rtol=0, atol=0)
        COUNTS['canonical_connectivity_validator_calls'] += 1
        connectivity = validate_native_connectivity(comp, self.model)
        COUNTS['canonical_connectivity_validator_accepts'] += 1
        branches = branch_gradient_summary(comp)
        groups = self.shared_group_gradients()
        context_grad = comp['context_tokens'].grad
        self.assertIsNotNone(context_grad)
        self.assertTrue(bool(torch.isfinite(context_grad).all()))
        unmapped = sorted(set(range(196)) - set(expected_mapping))
        torch.testing.assert_close(context_grad[unmapped], torch.zeros_like(context_grad[unmapped]), rtol=0, atol=0)
        self.assertGreater(float(context_grad[list(set(expected_mapping))].abs().sum()), 0.)
        EVIDENCE['intact_native_backward'] = {'score': score, 'branch_gradients': branches,
            'canonical_connectivity_validation': connectivity,
            'shared_group_gradients': groups, 'bridge_gradient_l1': float(comp['V_device'].grad.abs().sum()),
            'masked_native_gradient': 0., 'observed_zero_gradient': float(comp['mu'].grad[0, 1]),
            'unique_mapped_context_tokens': 64, 'exact_cpu64_to_float32_gradient_cast': True,
            'frozen_prefix_gradients': 'all None', 'forward_cost': dict(self.model.last_cost)}

    def test_02_each_patch_branch_changes_native_mu_before_fusion(self):
        baseline = self.forward_once(gradients=False)
        deltas = {}
        for branch, row in (('local', 0), ('context', 1)):
            with self.subTest(branch=branch):
                self.backbone.perturb_branch = branch
                try:
                    changed = self.forward_once(gradients=False)
                finally:
                    self.backbone.perturb_branch = None
                torch.testing.assert_close(changed['sequence'][1-row], baseline['sequence'][1-row], rtol=0, atol=0)
                torch.testing.assert_close(changed['sequence'][row, 0], baseline['sequence'][row, 0], rtol=0, atol=0)
                self.assertGreater(float((changed['sequence'][row, 1:] - baseline['sequence'][row, 1:]).abs().sum()), 0.)
                deltas[branch] = require_behavior_change(baseline['mu'], changed['mu'], branch)
        EVIDENCE['intact_behavior_max_native_mu_change'] = deltas

    def test_03_adversarial_ignored_or_detached_branch_is_detected(self):
        faults = []
        for branch in ('local', 'context'):
            for mode in ('ignored', 'detached'):
                with self.subTest(branch=branch, mode=mode):
                    self.model.zero_grad(set_to_none=True)

                    def broken_fusion_input(_, args):
                        local, context = args[0].split(EMBEDDING_DIM, dim=1)
                        value = local if branch == 'local' else context
                        replacement = torch.zeros_like(value) if mode == 'ignored' else value.detach()
                        return (torch.cat((replacement, context), dim=1) if branch == 'local'
                                else torch.cat((local, replacement), dim=1),)

                    handle = self.model.fusion.register_forward_pre_hook(broken_fusion_input)
                    try:
                        comp = self.forward_once()
                        score = self.backward_native(comp)
                        shared = self.shared_group_gradients()
                        # Shared block/norm gradients are nonzero even though
                        # the selected branch cannot propagate a score gradient.
                        COUNTS['canonical_connectivity_validator_calls'] += 1
                        expected_branch = 'local tokens' if branch == 'local' else '(context tokens|mapped context tokens)'
                        with self.assertRaisesRegex(ValueError, expected_branch + '.*native-score gradient') as rejection:
                            validate_native_connectivity(comp, self.model)
                        COUNTS['canonical_connectivity_validator_rejections'] += 1
                        summary = branch_gradient_summary(comp)
                        bad_key = 'local_tokens' if branch == 'local' else 'mapped_context_tokens'
                        other_key = 'mapped_context_tokens' if branch == 'local' else 'local_tokens'
                        self.assertEqual(summary[bad_key]['l1'], 0.)
                        self.assertGreater(summary[other_key]['l1'], 0.)
                        self.backbone.perturb_branch = branch
                        changed = self.forward_once(gradients=False)
                        delta = float((changed['mu'] - comp['mu'].detach()).abs().max())
                        if mode == 'ignored':
                            with self.assertRaisesRegex(AssertionError, 'must change native mu'):
                                require_behavior_change(comp['mu'].detach(), changed['mu'], branch)
                            self.assertEqual(delta, 0.)
                        else:
                            require_behavior_change(comp['mu'].detach(), changed['mu'], branch)
                        faults.append({'branch': branch, 'fault': mode, 'native_score': score,
                                       'shared_group_gradients_remain_nonzero': shared,
                                       'branch_gradients': summary, 'branch_gradient_guard_rejected': True,
                                       'canonical_connectivity_rejection': str(rejection.exception),
                                       'behavior_max_native_mu_change': delta,
                                       'behavior_guard_rejected': mode == 'ignored'})
                    finally:
                        self.backbone.perturb_branch = None
                        handle.remove()
        EVIDENCE['adversarial_faults'] = faults


if __name__ == '__main__':
    unittest.main(verbosity=2)
