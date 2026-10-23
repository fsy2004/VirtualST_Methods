"""Independent mathematical contracts for the dense context-measure reference.

Authored without executing project imports or numerical work. Execute only after
the root releases the bounded runner. Invented CPU-float64 cases establish
computational behavior, not biological resolution or scientific efficacy.
"""
import copy
import dataclasses
import math
import unittest

import torch

from virtualst.native_context_measure_v001 import (
    MeasureSpec, HOnlyCase, TrainingCase, MolecularMeasure,
    marginal_loss, allocation_loss,
)


OBSERVATIONS = {}
DTYPE = torch.float64


def _spec(mode='dynamic'):
    return MeasureSpec(
        feature_dim=2, genes=('G0', 'G1', 'G2', 'G3'), programs=2,
        rank=2, width=2, mode=mode, seed=2803, assay_id='invented-math',
        feature_provenance='deterministic invented math features',
        area_unit='invented area unit',
    )


def _cases(spec):
    """Two slides from A and one from B; observed counts per patient are 9/6."""
    neighbors = torch.tensor(
        [[.2, .7, .1], [.1, .25, .65], [.55, .15, .3]], dtype=DTYPE,
    )
    rows = [
        ('A', [[.3, -.7], [1.1, .2], [-.8, .9]],
         [[1., .25, 0.], [.2, .3, .8]],
         [[2., 0., math.nan, 4.], [1., math.nan, 3., 2.]]),
        ('A', [[-.4, .5], [.7, -.2], [1.2, .8]],
         [[.15, .7, .35]], [[0., 2., 5., math.nan]]),
        ('B', [[.9, -.1], [-.6, 1.3], [.25, -.45]],
         [[.4, 0., 1.1], [.1, .45, .15]],
         [[3., math.nan, 0., 1.], [math.nan, 4., 2., 0.]]),
    ]
    cases = []
    for slide, (patient, features, overlap, counts) in enumerate(rows):
        y = torch.tensor(counts, dtype=DTYPE)
        image = HOnlyCase(
            features=torch.tensor(features, dtype=DTYPE),
            overlap=torch.tensor(overlap, dtype=DTYPE),
            neighbors=neighbors.clone(),
            support_ids=tuple(f'slide{slide}-support{n}' for n in range(len(overlap))),
            assay_id=spec.assay_id, feature_provenance=spec.feature_provenance,
            area_unit=spec.area_unit,
        )
        cases.append(TrainingCase(image, y, torch.isfinite(y), patient))
    return cases


def _nondegenerate_model(spec):
    """Explicit small parameters avoid relying on a fortunate random draw."""
    model = MolecularMeasure(spec)
    assignments = {
        'encoder.0.weight': [[.8, -.35], [-.25, .6]],
        'encoder.0.bias': [.15, -.1],
        'amplitude.weight': [[.3, -.15, .45, .2, -.25, .35],
                             [-.25, .4, -.2, .3, .4, -.15]],
        'amplitude.bias': [.15, -.2],
        'modulation.weight': [[.5, -.3, .25, .4, -.2, .15],
                              [-.4, .2, .35, -.25, .3, .5]],
        'modulation.bias': [.1, -.15],
        'V': [[.25, -.4, .1, .6], [-.35, .3, .5, -.1]],
        'S': [[.6, -.35], [-.25, .5]],
        'D': [[.8, -.4, .25, -.65], [-.3, .7, -.6, .2]],
    }
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in assignments:
                parameter.copy_(torch.tensor(assignments[name], dtype=DTYPE))
    return model


def _hand_weights():
    # Mean of the 9 observed entries for patient A and 6 for B, then mean patients.
    return (1. / 18., 1. / 18., 1. / 12.)


def _scalar_penalty(model, strength):
    terms = []
    for row in model.D.detach().tolist():
        center = math.fsum(row) / len(row)
        terms.extend((value - center) ** 2 for value in row)
    terms.extend(value ** 2 for row in model.S.detach().tolist() for value in row)
    return strength * math.fsum(terms)


def _scalar_auxiliary(model, old_model, cases, penalty):
    """Literal support/tile/component/gene sum, independent of tensor contractions."""
    totals = [_scalar_penalty(model, penalty)]
    with torch.no_grad():
        for case, weight in zip(cases, _hand_weights()):
            old = old_model.components(case.image)
            now = model.components(case.image)
            oa, ob = old['a'].tolist(), old['B'].tolist()
            na, nb = now['a'].tolist(), now['B'].tolist()
            overlap = case.image.overlap.tolist()
            terms = []
            for n, support in enumerate(overlap):
                for g in range(len(model.spec.genes)):
                    if not bool(case.observed[n, g]):
                        continue
                    old_mean = math.fsum(
                        support[t] * oa[t][k] * ob[t][k][g]
                        for t in range(len(support)) for k in range(model.spec.programs)
                    )
                    y = float(case.counts[n, g])
                    for t, area in enumerate(support):
                        for k in range(model.spec.programs):
                            responsibility_count = y * area * oa[t][k] * ob[t][k][g] / old_mean
                            current_rate = na[t][k] * nb[t][k][g]
                            terms.append(area * current_rate - responsibility_count * math.log(current_rate))
            totals.append(weight * math.fsum(terms))
    return math.fsum(totals)


class GradientContracts(unittest.TestCase):
    def test_01_patient_native_poisson_matches_hand_arithmetic(self):
        spec = _spec('fixed')
        model = MolecularMeasure(spec)
        profiles = [[.5, .25, .125, .125], [.1, .2, .3, .4]]
        with torch.no_grad():
            model.amplitude.weight.zero_()
            model.amplitude.bias.copy_(torch.tensor(
                [math.log(math.expm1(.75)), math.log(math.expm1(1.25))], dtype=DTYPE,
            ))
            model.V.copy_(torch.tensor([[math.log(p) for p in row] for row in profiles], dtype=DTYPE))
        cases = _cases(spec)
        # The two captured-panel amplitudes are .75 and 1.25. Every tile has
        # this known gene intensity; unequal unnormalized support areas scale it.
        intensity = (.5, .4375, .46875, .59375)
        totals = []
        zero_terms = []
        for case, weight in zip(cases, _hand_weights()):
            native = model.native_mean(case.image).detach()
            slide_terms = []
            for n, support in enumerate(case.image.overlap.tolist()):
                area = math.fsum(support)
                for g, gene_intensity in enumerate(intensity):
                    mu = area * gene_intensity
                    self.assertAlmostEqual(float(native[n, g]), mu, delta=5e-12)
                    if bool(case.observed[n, g]):
                        y = float(case.counts[n, g])
                        slide_terms.append(mu - y * math.log(mu))
                        if y == 0.:
                            zero_terms.append(weight * mu)
            totals.append(weight * math.fsum(slide_terms))
        expected = math.fsum(totals)
        actual = float(marginal_loss(model, cases).detach())
        self.assertAlmostEqual(actual, expected, delta=2e-10)
        self.assertEqual([int(c.observed.sum()) for c in cases], [6, 3, 6])
        self.assertEqual(len(zero_terms), 4)
        self.assertGreater(math.fsum(zero_terms), .01)
        filled = [dataclasses.replace(c, counts=torch.where(
            c.observed, c.counts, torch.full_like(c.counts, 10. ** 6),
        )) for c in cases]
        self.assertEqual(float(marginal_loss(model, filled).detach()), actual)
        OBSERVATIONS['hand_poisson'] = {
            'expected': expected, 'actual': actual,
            'patient_observed_denominators': {'A': 9, 'B': 6},
            'entry_weights': list(_hand_weights()), 'observed_zero_terms': zero_terms,
            'missing_NaN_replacement_invariant': True,
        }

    def test_02_nonzero_profile_path_gradients_match_centered_differences(self):
        spec = _spec()
        model = _nondegenerate_model(spec)
        cases = _cases(spec)
        # Constant abundance removes the abundance route into the encoder.
        # Encoder sensitivity below therefore travels through dynamic profiles.
        with torch.no_grad():
            model.amplitude.weight.zero_()
        names = ('D', 'S', 'modulation.weight', 'encoder.0.weight')
        named = dict(model.named_parameters())
        loss = marginal_loss(model, cases, penalty=0.)
        derivatives = torch.autograd.grad(loss, [named[name] for name in names])
        results = {}
        step = 1e-5
        for name, derivative in zip(names, derivatives):
            parameter = named[name]
            if name == 'modulation.weight':
                # Only the explicit context columns, excluding local/interaction.
                region = derivative[:, spec.width:2 * spec.width]
                flat_index = int(region.abs().argmax())
                index = (flat_index // spec.width, spec.width + flat_index % spec.width)
            else:
                flat_index = int(derivative.abs().argmax())
                index = (flat_index // parameter.shape[1], flat_index % parameter.shape[1])
            analytic = float(derivative[index])
            self.assertGreater(abs(analytic), 1e-9, name + ' data gradient must be nonzero')
            original = float(parameter[index].detach())
            try:
                with torch.no_grad():
                    parameter[index] = original + step
                    plus = float(marginal_loss(model, cases, penalty=0.))
                    parameter[index] = original - step
                    minus = float(marginal_loss(model, cases, penalty=0.))
            finally:
                with torch.no_grad():
                    parameter[index] = original
            finite_difference = (plus - minus) / (2. * step)
            error = abs(analytic - finite_difference)
            self.assertLessEqual(error, 2e-7 + 2e-5 * abs(analytic), name)
            results[name] = {
                'index': list(index), 'autograd': analytic,
                'centered_difference': finite_difference, 'absolute_error': error,
            }
        OBSERVATIONS['profile_path_finite_differences'] = {
            'step': step, 'penalty': 0., 'abundance_encoder_route_zeroed': True,
            'derivatives': results,
        }

    def test_03_all_active_gradients_equal_exact_old_state_auxiliary(self):
        spec = _spec()
        model = _nondegenerate_model(spec)
        old_model = copy.deepcopy(model)
        cases = _cases(spec)
        penalty = .07
        active = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        old_active = [(name, p) for name, p in old_model.named_parameters() if p.requires_grad]
        # Preexisting old-state gradients must be preserved, and absent gradients
        # must stay absent. Do not disable old requires_grad: test detachment itself.
        for i, (_, parameter) in enumerate(old_active):
            if i % 2 == 0:
                parameter.grad = torch.full_like(parameter, .03125 * (i + 1))
        old_values = {name: p.detach().clone() for name, p in old_model.named_parameters()}
        old_grads = {name: None if p.grad is None else p.grad.detach().clone()
                     for name, p in old_model.named_parameters()}
        marginal = marginal_loss(model, cases, penalty)
        marginal_grads = torch.autograd.grad(marginal, [p for _, p in active])
        auxiliary = allocation_loss(model, old_model, cases, penalty)
        self.assertTrue(bool(torch.isfinite(auxiliary)))
        self.assertAlmostEqual(float(auxiliary.detach()),
                               _scalar_auxiliary(model, old_model, cases, penalty), delta=2e-11)
        old_derivatives = torch.autograd.grad(
            auxiliary, [p for _, p in old_active], allow_unused=True, retain_graph=True,
        )
        self.assertTrue(all(g is None for g in old_derivatives), 'old snapshot remains in graph')
        model.zero_grad(set_to_none=True)
        auxiliary.backward()
        errors = {}
        norms = {}
        for (name, parameter), expected in zip(active, marginal_grads):
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(parameter.grad, expected, rtol=2e-10, atol=2e-11, msg=name)
            errors[name] = float((parameter.grad - expected).abs().max())
            norms[name] = float(expected.abs().sum())
            self.assertGreater(norms[name], 1e-10, name + ' fixture must exercise active group')
        # A displaced proposal still uses old responsibilities, not current ones.
        with torch.no_grad():
            model.D[0, 1].add_(.08)
            displaced = float(allocation_loss(model, old_model, cases, penalty))
        self.assertAlmostEqual(displaced, _scalar_auxiliary(model, old_model, cases, penalty), delta=2e-11)
        for name, parameter in old_model.named_parameters():
            torch.testing.assert_close(parameter, old_values[name], rtol=0., atol=0.)
            if old_grads[name] is None:
                self.assertIsNone(parameter.grad, name)
            else:
                torch.testing.assert_close(parameter.grad, old_grads[name], rtol=0., atol=0.)
        OBSERVATIONS['old_state_first_order_equality'] = {
            'penalty': penalty, 'active_parameter_names': [name for name, _ in active],
            'max_absolute_errors': errors, 'marginal_gradient_l1': norms,
            'old_graph_disconnected': True, 'old_parameters_and_gradients_unchanged': True,
            'off_snapshot_auxiliary_matches_literal_sum': True,
        }

    def test_04_softmax_logit_derivative_and_full_panel_normalization(self):
        spec = _spec()
        model = _nondegenerate_model(spec)
        cases = _cases(spec)
        components = [model.components(case.image) for case in cases]
        means = [case.image.overlap @ co['field'] for case, co in zip(cases, components)]
        # Explicit observed-entry arithmetic forms the differentiable count loss;
        # the residual contraction below is evaluated independently as scalars.
        objective = sum(
            weight * (mu[case.observed] - case.counts[case.observed] * mu[case.observed].log()).sum()
            for case, co, mu, weight in zip(cases, components, means, _hand_weights())
        )
        actual = torch.autograd.grad(objective, [co['logits'] for co in components])
        errors = []
        for case, co, mu, weight, derivative in zip(cases, components, means, _hand_weights(), actual):
            a, logits = co['a'].detach().tolist(), co['logits'].detach().tolist()
            profile = []
            for tile in logits:
                tile_profiles = []
                for row in tile:
                    maximum = max(row)
                    exponentials = [math.exp(v - maximum) for v in row]
                    denominator = math.fsum(exponentials)
                    tile_profiles.append([v / denominator for v in exponentials])
                profile.append(tile_profiles)
            expected_profile = torch.tensor(profile, dtype=DTYPE)
            torch.testing.assert_close(co['B'], expected_profile, rtol=1e-13, atol=1e-14)
            torch.testing.assert_close(co['B'].sum(-1), torch.ones_like(co['a']), rtol=0., atol=3e-15)
            # A selected pair retains its full-panel probability, which is <1.
            self.assertTrue(bool((co['B'][:, :, [0, 3]].sum(-1) < .95).all()))
            overlap = case.image.overlap.tolist()
            scalar_mu = [[math.fsum(
                area * a[t][k] * profile[t][k][g]
                for t, area in enumerate(support) for k in range(spec.programs)
            ) for g in range(len(spec.genes))] for support in overlap]
            torch.testing.assert_close(mu, torch.tensor(scalar_mu, dtype=DTYPE), rtol=1e-13, atol=1e-14)
            torch.testing.assert_close(
                model.native_mean(case.image, gene_indices=[0, 3]),
                torch.tensor(scalar_mu, dtype=DTYPE)[:, [0, 3]], rtol=1e-13, atol=1e-14,
            )
            expected = torch.zeros_like(derivative)
            for t in range(len(a)):
                residual = [math.fsum(
                    weight * overlap[n][t] * (1. - float(case.counts[n, g]) / scalar_mu[n][g])
                    for n in range(len(overlap)) if bool(case.observed[n, g])
                ) for g in range(len(spec.genes))]
                for k in range(spec.programs):
                    average = math.fsum(profile[t][k][g] * residual[g] for g in range(len(spec.genes)))
                    for g in range(len(spec.genes)):
                        expected[t, k, g] = a[t][k] * profile[t][k][g] * (residual[g] - average)
            torch.testing.assert_close(derivative, expected, rtol=2e-11, atol=2e-12)
            self.assertGreater(float(expected.abs().max()), 1e-6)
            torch.testing.assert_close(derivative.sum(-1), torch.zeros_like(co['a']), rtol=0., atol=2e-14)
            errors.append(float((derivative - expected).abs().max()))
        OBSERVATIONS['softmax_count_chain_rule'] = {
            'full_panel_genes': list(spec.genes), 'selected_genes': ['G0', 'G3'],
            'per_slide_max_absolute_errors': errors,
            'constant_logit_shift_derivative_zero': True,
            'gene_subset_keeps_global_normalizer': True,
        }
