"""Independent tiny references for the native conditional operator solver."""
import math
import unittest

import torch

from virtualst.operator_solver import OperatorBlock, NativeOperatorRisk, fit_operator


torch.set_num_threads(1)
DTYPE = torch.float64


def tensor(x):
    return torch.tensor(x, dtype=DTYPE)


def block(phi, y, source, case, mask=None, eta=None):
    y = tensor(y)
    if mask is None:
        mask = torch.isfinite(y)
    else:
        mask = torch.tensor(mask, dtype=torch.bool)
    return OperatorBlock(tensor(phi), torch.zeros_like(y) if eta is None else tensor(eta),
                         y, mask, source, case)


def examples():
    return [
        block([[1., .2], [.3, -.8]], [[0, 3, 1], [2, float('nan'), 0]], 'A', 'A1',
              eta=[[.1, -.2, .3], [.4, -.1, .2]]),
        block([[-.3, .7]], [[4, 0, 1]], 'A', 'A2', eta=[[.2, .1, -.3]]),
        block([[.8, -.2], [-.5, .9]], [[1, 2, 0], [0, 1, 5]], 'B', 'B1',
              eta=[[.3, .2, -.1], [.1, -.2, .4]])]


def reference(blocks, b, aggregation, temperature, ridge):
    # Deliberately explicit observed-cell loops and independent autograd;
    # no source statistics, analytic gradients or Hessian formulas are reused.
    sources = sorted({x.source_group for x in blocks})
    changes = []
    for source in sources:
        sections = [x for x in blocks if x.source_group == source]
        terms = []
        for section in sections:
            native = []
            for i in range(len(section.features)):
                for g in range(section.counts.shape[1]):
                    if section.observed[i, g]:
                        correction = section.features[i] @ b[:, g]
                        eta = section.base_log_mean[i, g]
                        y = section.counts[i, g]
                        native.append(torch.exp(eta+correction)-torch.exp(eta)-y*correction)
            terms.append(torch.stack(native).mean())
        changes.append(torch.stack(terms).mean())
    changes = torch.stack(changes)
    if aggregation == 'mean':
        risk = changes.mean()
    else:
        risk = temperature*(torch.logsumexp(changes/temperature, 0)-math.log(len(sources)))
    return risk+ridge*b.square().sum()/2


class OperatorSolverTests(unittest.TestCase):
    def test_exact_risk_gradient_hessian_and_directional_against_autograd(self):
        blocks = examples()
        b = tensor([[.13, -.2, .07], [.08, .05, -.16]])
        d = tensor([[.1, -.4, .3], [.2, .1, -.2]])
        for aggregation in ('mean', 'entropic'):
            with self.subTest(aggregation=aggregation):
                risk = NativeOperatorRisk(blocks, aggregation=aggregation, temperature=.7, ridge=.09)
                v, g, details = risk.value_gradient(b)
                wanted = b.clone().requires_grad_()
                value = reference(blocks, wanted, aggregation, .7, .09)
                gradient, = torch.autograd.grad(value, wanted)
                h = torch.autograd.functional.hessian(
                    lambda x: reference(blocks, x, aggregation, .7, .09), b)
                hv = torch.einsum('pgqh,qh->pg', h, d)
                self.assertAlmostEqual(v, float(value), places=13)
                torch.testing.assert_close(g, gradient, rtol=2e-12, atol=2e-13)
                torch.testing.assert_close(risk.hessian_apply(b, d), hv, rtol=3e-12, atol=3e-13)
                alpha = tensor(.23).requires_grad_()
                curve = reference(blocks, b+alpha*d, aggregation, .7, .09)
                first, = torch.autograd.grad(curve, alpha, create_graph=True)
                second, = torch.autograd.grad(first, alpha)
                actual, derivative, curvature, _ = risk.directional(b, d, .23)
                self.assertAlmostEqual(actual, float(curve), places=13)
                self.assertAlmostEqual(derivative, float(first), places=13)
                self.assertAlmostEqual(curvature, float(second), places=13)
                self.assertAlmostEqual(sum(details['source_weights'].values()), 1.)

    def test_observed_zero_missing_and_equal_source_section_cell_weights(self):
        blocks = [block([[1], [1]], [[0], [2]], 'A', 'A1'),
                  block([[1], [1]], [[4], [4]], 'A', 'A2'),
                  block([[1]], [[6]], 'B', 'B1')]
        risk = NativeOperatorRisk(blocks, aggregation='mean', temperature=1, ridge=0)
        zero = tensor([[0.]])
        value, gradient, detail = risk.value_gradient(zero)
        self.assertEqual(value, 0.)
        self.assertAlmostEqual(float(gradient), -13/4)
        self.assertEqual(detail['source_weights'], {'A': .5, 'B': .5})
        repeated = blocks[0]
        repeated = OperatorBlock(repeated.features.repeat_interleave(3, 0),
            repeated.base_log_mean.repeat_interleave(3, 0), repeated.counts.repeat_interleave(3, 0),
            repeated.observed.repeat_interleave(3, 0), 'A', 'A1')
        other = NativeOperatorRisk([repeated]+blocks[1:], aggregation='mean', temperature=1, ridge=0)
        torch.testing.assert_close(other.value_gradient(zero)[1], gradient, rtol=0, atol=0)
        missing = block([[1], [2]], [[0], [float('nan')]], 'A', 'zero')
        observed = block([[1], [2]], [[0], [0]], 'A', 'zero')
        a = NativeOperatorRisk([missing], temperature=1, ridge=0)
        b = NativeOperatorRisk([observed], temperature=1, ridge=0)
        self.assertEqual(float(a.value_gradient(zero)[1]), 1.)
        self.assertEqual(float(b.value_gradient(zero)[1]), 1.5)
        self.assertEqual(float(a.hessian_apply(zero, tensor([[1.]]))), 1.)
        self.assertEqual(float(b.hessian_apply(zero, tensor([[1.]]))), 2.5)

    def test_feasible_factorized_fit_true_risk_monotonicity_and_exact_gap(self):
        blocks = examples()
        for aggregation in ('mean', 'entropic'):
            with self.subTest(aggregation=aggregation):
                fitted = fit_operator(blocks, radius=1.3, steps=7, aggregation=aggregation,
                    temperature=.4, ridge=.02, correction_steps=2, inner_steps=8)
                values = [entry['objective'] for entry in fitted.history]
                self.assertTrue(all(b <= a+2e-13 for a, b in zip(values, values[1:])))
                self.assertLess(values[-1], values[0]-.01)
                self.assertTrue(torch.all(fitted.coefficients >= 0))
                self.assertLessEqual(float(fitted.coefficients.sum()), 1+1e-12)
                self.assertLessEqual(float(torch.linalg.svdvals(fitted.matrix).sum()), 1.3+1e-12)
                torch.testing.assert_close(fitted.matrix,
                    (fitted.left_atoms.T*fitted.coefficients) @ fitted.right_atoms, rtol=0, atol=0)
                risk = NativeOperatorRisk(blocks, aggregation=aggregation, temperature=.4, ridge=.02)
                value, gradient, _ = risk.value_gradient(fitted.matrix)
                gap = float((gradient*fitted.matrix).sum()+1.3*torch.linalg.svdvals(gradient)[0])
                self.assertAlmostEqual(fitted.last_gap, gap, places=12)
                self.assertAlmostEqual(values[-1], value, places=12)
                self.assertEqual(fitted.source_groups, ('A', 'B'))
                self.assertEqual(fitted.fit_case_ids, ('A1', 'A2', 'B1'))
                self.assertTrue(any(x['block'] == 'correction' for x in fitted.history))

    def test_scalar_optimum_zero_gradient_and_training_regret_bound(self):
        bounded = fit_operator([block([[1], [1]], [[0], [4]], 'A', 'A1')],
            radius=.4, steps=3, aggregation='mean', temperature=1., ridge=0.)
        self.assertAlmostEqual(float(bounded.matrix), .4, places=10)  # log(2) lies outside ball.
        stationary = fit_operator([block([[1]], [[1]], 'A', 'A1')], radius=1., steps=3,
            aggregation='entropic', temperature=.1, ridge=0.)
        self.assertEqual(float(stationary.matrix), 0.)
        self.assertEqual(stationary.last_gap, 0.)
        self.assertEqual(stationary.completed_steps, 0)
        blocks = [block([[1]], [[0]], 'A', 'A1'), block([[1]], [[4]], 'B', 'B1')]
        # Independent scalar derivative root, including ridge and source weights.
        low, high = 0., .7
        for _ in range(80):
            b = (low+high)/2
            q_b = 1/(1+math.exp(4*b/.4))
            derivative = math.exp(b)-4*q_b+.05*b
            if derivative < 0:
                low = b
            else:
                high = b
        fitted = fit_operator(blocks, radius=.7, steps=3, aggregation='entropic',
            temperature=.4, ridge=.05)
        self.assertAlmostEqual(float(fitted.matrix), (low+high)/2, places=8)
        detail = NativeOperatorRisk(blocks, temperature=.4, ridge=.05).value_gradient(fitted.matrix)[2]
        self.assertLessEqual(max(detail['source_excess'].values()), .4*math.log(2)+1e-12)

    def test_overflow_trial_repaired_by_line_search_and_invalid_inputs_fail(self):
        fitted = fit_operator([block([[1]], [[2]], 'A', 'A1')], radius=1000., steps=1,
            aggregation='mean', temperature=1., ridge=0., correction_steps=0)
        self.assertAlmostEqual(float(fitted.matrix), math.log(2), places=8)
        self.assertGreater(sum(x.get('line_failures', 0) for x in fitted.history), 0)
        good = block([[1]], [[1]], 'A', 'A1')
        for kwargs in ({'temperature': 0}, {'temperature': float('nan')}, {'ridge': -1},
                       {'aggregation': 'worst'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NativeOperatorRisk([good], **kwargs)
        invalid = [[], [good, good], [block([[1]], [[-.5]], 'A', 'bad')],
                   [block([[1]], [[float('nan')]], 'A', 'bad')],
                   [block([[float('nan')]], [[1]], 'A', 'bad')],
                   [block([[1]], [[1]], 'A', 'bad', eta=[[1000.]])]]
        for blocks in invalid:
            with self.subTest(blocks=blocks), self.assertRaises((ValueError, FloatingPointError)):
                NativeOperatorRisk(blocks)

    def test_current_curvature_corrections_and_input_snapshot_are_preserved(self):
        blocks = examples()
        zero_steps = fit_operator(blocks[::-1], radius=1.3, steps=0, aggregation='entropic',
            temperature=.4, ridge=.02)
        self.assertEqual(zero_steps.left_atoms.shape, (0, 2))
        self.assertEqual(zero_steps.right_atoms.shape, (0, 3))
        self.assertEqual(zero_steps.coefficients.shape, (0,))
        self.assertEqual(zero_steps.fit_case_ids, ('B1', 'A2', 'A1'))
        self.assertEqual(zero_steps.completed_steps, 0)
        self.assertTrue(torch.equal(zero_steps.matrix, torch.zeros((2, 3), dtype=DTYPE)))
        self.assertGreater(zero_steps.last_gap, 0.)
        original = [tuple(t.clone() for t in (x.features, x.base_log_mean, x.counts, x.observed))
                    for x in blocks]
        fitted = fit_operator(blocks, radius=1.3, steps=7, aggregation='entropic',
            temperature=.4, ridge=.02, correction_steps=2, inner_steps=8)
        entries = fitted.history
        self.assertTrue(any(entry['block'] == 'correction' and
            entry['objective'] < entries[i-1]['objective']-1e-10
            for i, entry in enumerate(entries) if i))
        for current, old in zip(blocks, original):
            for now, before in zip((current.features, current.base_log_mean, current.counts,
                                    current.observed), old):
                torch.testing.assert_close(now, before, rtol=0, atol=0, equal_nan=True)
        risk = NativeOperatorRisk(blocks, aggregation='entropic', temperature=.4, ridge=.02)
        b = tensor([[.1, .2, -.1], [.2, -.1, .3]])
        first = risk.value_gradient(b)
        blocks[0].counts[0, 0] = 50.  # Risk takes its own immutable fitting snapshot.
        second = risk.value_gradient(b)
        self.assertEqual(first[0], second[0])
        torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
