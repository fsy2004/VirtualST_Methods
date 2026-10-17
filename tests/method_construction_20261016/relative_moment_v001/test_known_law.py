"""Exact constructed mathematics only: no optimizers or six-fit invocation."""
import numpy as np
import unittest
from unittest import mock
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch

from virtualst.method_construction_20261016.relative_moment_v001.balance import (
    BalanceOptions, balance_log, implicit_project)
from virtualst.method_construction_20261016.relative_moment_v001.contract import (
    ExpectedMomentSection, RawMomentSection, oracle_margins, perturbed_oracle_margins)
from virtualst.method_construction_20261016.relative_moment_v001.known_law import (
    build_known_law, enumerate_law, interaction_from_moments, program_association,
    report_metrics, wrong_margin_counterexample)
from virtualst.method_construction_20261016.h_only_arrangement_v001.kernel import prepare_overlap_kernel


def check_exact_four_state_enumeration_and_old_orientation_null(c):
    law = enumerate_law(c); k = .8 * c
    assert np.isclose(law.probabilities.sum(), 1)
    assert (law.probabilities > 0).all()
    np.testing.assert_array_equal(law.first_moments, np.full((2, 2), 2.))
    expected = np.array([[4 + k, 4 - k], [4 - k, 4 + k]])
    np.testing.assert_allclose(law.expected_table, expected, rtol=0, atol=1e-15)
    assert law.expected_table.sum() == 16
    assert law.counts.dtype.kind in 'iu'
    assert law.expected_table[0, 1] / (law.expected_table[0, 1] + law.expected_table[1, 0]) == .5
    np.testing.assert_allclose(float(program_association(expected)), 2 * np.log((4 + k) / (4 - k)), atol=1e-15)
    np.testing.assert_allclose(interaction_from_moments(expected.T), interaction_from_moments(expected).T)


def check_fixture_uses_typed_expectations_and_predeclared_negative_representability():
    records, programs, info = build_known_law()
    assert [r.image.features[0, 2] for r in records] == [1, -1, 0]
    assert info['evidence_kind'] == 'constructed_oracle' and not info['cross_fitted']
    np.testing.assert_array_equal(programs[0].weights, [1, -1])
    for record in records:
        assert type(record) is ExpectedMomentSection and not hasattr(record, 'counts')
        np.testing.assert_array_equal(record.image.features[:, :2], np.eye(2))
        kernel = prepare_overlap_kernel(record.image)
        np.testing.assert_allclose(kernel.values(np.array([0]), np.array([1])), [1], atol=1e-15)
        margin = oracle_margins(record)
        np.testing.assert_array_equal(margin.row, [[.5, .5]])
        np.testing.assert_array_equal(margin.column, [[.5, .5]])
        assert margin.evidence_kind == 'constructed_oracle'


def check_fixed_separable_capture_cancels_but_pooled_donor_mixture_changes():
    M = enumerate_law(1).expected_table
    capture = (2.3 * .7) * np.diag([.2, 3.]) @ M @ np.diag([.2, 3.])
    np.testing.assert_allclose(interaction_from_moments(capture), interaction_from_moments(M), atol=2e-15)
    # Each donor has rank-one moments and D=0. Their pooled moments can have
    # association, which donor-specific fixed capture changes by reweighting.
    A, B = np.array([1., 9.]), np.array([9., 1.])
    first, second = np.outer(A, A), np.outer(B, B)
    np.testing.assert_allclose(interaction_from_moments(first), 0, atol=1e-15)
    np.testing.assert_allclose(interaction_from_moments(second), 0, atol=1e-15)
    pooled = (first + second) / 2
    captured_A, captured_B = A * [9, 1], B * [1, 9]
    pooled_captured = (np.outer(captured_A, captured_A) + np.outer(captured_B, captured_B)) / 2
    assert float(program_association(pooled)) > 3
    assert abs(float(program_association(pooled_captured))) < 1e-14


def check_population_score_has_first_order_nuisance_orthogonality():
    P = torch.tensor([[.31, .12], [.18, .39]], dtype=torch.float64)
    row, column = P.sum(1), P.sum(0)
    B = torch.log(P)
    direction = torch.tensor([[.8, -.3], [.1, .6]], dtype=torch.float64)
    options = BalanceOptions(tolerance=1e-13, solve_tolerance=1e-10)
    h = implicit_project(P, P * direction, row, column, options=options) / P
    dr = torch.tensor([.7, -.7], dtype=torch.float64)
    ds = torch.tensor([-.4, .4], dtype=torch.float64)
    eps = 1e-4
    plus = balance_log(B, row + eps * dr, column + eps * ds, options=options)
    minus = balance_log(B, row - eps * dr, column - eps * ds, options=options)
    log_tangent = (plus.logP - minus.logP) / (2 * eps)
    # dE(score)/deta = tau <additive log-margin tangent,h>_P.
    assert abs(float((P * log_tangent * h).sum())) < 1e-9
    np.testing.assert_allclose((P * h).sum(0).numpy(), 0, atol=1e-15)
    np.testing.assert_allclose((P * h).sum(1).numpy(), 0, atol=1e-15)
    # The actual finite perturbation retains quadratic score error.
    gradients = []
    for delta in (1e-3, 5e-4):
        r, s = row + delta * dr, column + delta * ds
        Q = balance_log(B, r, s, options=options).P
        gradients.append(float((implicit_project(Q, -P, r, s, options=options) * direction).sum()))
    np.testing.assert_allclose(gradients[0] / gradients[1], 4, rtol=.01)


def check_finite_wrong_margin_analytic_optimum_has_spurious_positive_S(q):
    answer = wrong_margin_counterexample(q); x = answer['x']; Q = answer['table']
    assert x > q * q and answer['S'] > 0
    np.testing.assert_allclose(Q.sum(0), [q, 1 - q], atol=1e-15)
    np.testing.assert_allclose(Q.sum(1), [q, 1 - q], atol=1e-15)
    derivative = -.25 * (1 / x - 2 / (q - x) + 1 / (1 - 2 * q + x))
    assert abs(derivative) < 1e-12
    ce = lambda y: -.25 * np.log([y, q-y, q-y, 1-2*q+y]).sum()
    assert ce(x) < ce(q * q)
    assert ce(x) < ce(x + 1e-4) and ce(x) < ce(x - 1e-4)
    assert answer['CE_derivative_at_independence'] < 0


def check_wrong_margin_bias_has_retained_second_order_coefficient():
    for delta in (.01, .005):
        answer = wrong_margin_counterexample(.5 + delta)
        np.testing.assert_allclose((answer['x'] - (.5 + delta)**2) / delta**2, 1, rtol=.002)
        np.testing.assert_allclose(answer['S'] / delta**2, 16, rtol=.002)


def check_empirical_rank_one_profile_collapses_and_zero_products_stay():
    record = build_known_law()[0][0]
    for counts in (np.array([[1, 3], [3, 1]]), np.array([[0, 0], [3, 1]])):
        raw = RawMomentSection(record.image, counts, np.ones((2, 2), dtype=bool), record.edge_pairs, record.input_ancestry)
        assert raw.eligible.tolist() == [True] and len(raw.tables) == 1
        X = raw.tables[0]
        assert np.linalg.matrix_rank(X) <= 1
        try:
            oracle_margins(raw)
        except TypeError:
            pass
        else:
            raise AssertionError('Empirical product was incorrectly accepted as population oracle')
        if X.sum() == 0:
            assert (X == 0).all()
        else:
            probability = X / X.sum()
            np.testing.assert_allclose(probability, np.outer(probability.sum(1), probability.sum(0)))
            np.testing.assert_allclose(interaction_from_moments(probability), 0, atol=1e-15)


def check_exact_metrics_match_tau_KL_and_keep_all_contexts_unresolved_models():
    records, programs, _ = build_known_law()
    margins = tuple(oracle_margins(r) for r in records)
    result = report_metrics(records, {'unresolved': None}, margins, programs=programs)
    assert len(result['rows']) == 9
    assert sum(row['status'] == 'FIT_UNRESOLVED' for row in result['rows']) == 3
    for row in result['rows']:
        if row['status'] != 'SCORED':
            continue
        metric = row['metrics']
        if row['model'] == 'oracle':
            assert abs(metric['KL_true_to_balanced_prediction'][0]) < 1e-14
            assert metric['signed_S_recovered'] == [True]
        np.testing.assert_allclose(metric['raw_expected_CE'][0] - 16 * metric['entropy'][0], metric['expected_excess_CE_tau_KL'][0], atol=1e-13)
    perturbed = tuple(perturbed_oracle_margins(r, [[.6, .4]], [[.6, .4]],
        {'fixed_prospective_q': .6}) for r in records)
    changed = report_metrics(records, {}, perturbed, programs=programs)
    for row in changed['rows']:
        if row['model'] == 'oracle':
            assert row['metrics']['KL_true_to_balanced_prediction'][0] > 0
            assert row['metrics']['S_error'] == [0.]


class KnownLawMathTests(unittest.TestCase):
    def test_exact_four_state_enumeration_and_old_orientation_null(self):
        for c in (1., -1., 0.):
            with self.subTest(context=c):
                check_exact_four_state_enumeration_and_old_orientation_null(c)

    def test_fixture_uses_typed_expectations_and_predeclared_negative_representability(self):
        check_fixture_uses_typed_expectations_and_predeclared_negative_representability()

    def test_fixed_separable_capture_cancels_but_pooled_donor_mixture_changes(self):
        check_fixed_separable_capture_cancels_but_pooled_donor_mixture_changes()

    def test_population_score_has_first_order_nuisance_orthogonality(self):
        check_population_score_has_first_order_nuisance_orthogonality()

    def test_finite_wrong_margin_analytic_optimum_has_spurious_positive_S(self):
        for q in (.4, .6):
            with self.subTest(q=q):
                check_finite_wrong_margin_analytic_optimum_has_spurious_positive_S(q)

    def test_wrong_margin_bias_has_retained_second_order_coefficient(self):
        check_wrong_margin_bias_has_retained_second_order_coefficient()

    def test_empirical_rank_one_profile_collapses_and_zero_products_stay(self):
        check_empirical_rank_one_profile_collapses_and_zero_products_stay()

    def test_exact_metrics_match_tau_KL_and_keep_all_contexts_unresolved_models(self):
        check_exact_metrics_match_tau_KL_and_keep_all_contexts_unresolved_models()

    def test_runner_seams_with_six_mock_dispatches_and_zero_optimizer_calls(self):
        from virtualst.method_construction_20261016.relative_moment_v001 import known_law, learning
        from virtualst.method_construction_20261016.relative_moment_v001.model import (
            CenteredKernelNet, EndpointTransposeDirectNet, LearnedConstantAssociation)
        calls = []

        def initialized_only(records, margins, *, scaler, kind, allowed_fit_sources, evidence_kind, options):
            # Six mocked dispatches initialize ordinary state for persistence;
            # neither the real fit function nor an optimizer is invoked.
            calls.append(kind)
            kwargs = {'input_dim': scaler.descriptor_dim, 'n_genes': 2}
            if kind == 'field':
                network = CenteredKernelNet(**kwargs)
            elif kind == 'direct':
                network = EndpointTransposeDirectNet(**kwargs)
            else:
                network = LearnedConstantAssociation(2)
            cost = {'association_fit_attempts': 0, 'initialized_models': 1,
                    'AdamW_updates': 0, 'gradient_evaluations': 0, 'seconds': 0., 'balancing': {}}
            info = {'options': asdict(options), 'cost': cost, 'status': 'MAX_STEPS',
                    'evidence_kind': evidence_kind, 'allowed_fit_sources': list(allowed_fit_sources),
                    'held_sources': [], 'H_identities': [r.image.identity for r in records],
                    'mock_dispatch': True, 'no_optimizer_or_actual_fit': True}
            return learning.AssociationFit(network, scaler, 'MAX_STEPS', info, cost)

        actual_metrics = known_law.report_metrics
        with TemporaryDirectory(prefix='relative_moment_runner_seam_') as temporary:
            destination = Path(temporary) / 'mock_only'

            def after_all_sealed(*args, **kwargs):
                self.assertEqual(len(calls), 6)
                self.assertEqual(len(list(destination.glob('*/*/sealed_H_only_predictions.json'))), 6)
                return actual_metrics(*args, **kwargs)

            with mock.patch.object(learning, 'fit_association', side_effect=initialized_only) as dispatch, \
                    mock.patch.object(torch.optim, 'AdamW', side_effect=AssertionError('No optimizer permitted')), \
                    mock.patch.object(known_law, 'report_metrics', side_effect=after_all_sealed):
                result = known_law.run_discriminator(output_dir=destination)
            self.assertEqual(dispatch.call_count, 6)
            self.assertEqual(calls, ['field', 'direct', 'constant'] * 2)
            self.assertEqual(result['totals']['AdamW_updates'], 0)
            self.assertEqual(result['totals']['scaler_fits'], 1)
            self.assertEqual(result['totals']['scientific_fits'], 0)
            self.assertEqual(result['totals']['nuisance_fits'], 0)
            saved = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(len(saved['conditions']), 2)
            for condition in saved['conditions']:
                self.assertEqual(len(condition['metrics']['rows']), 15)
                self.assertTrue(all(r['deployment_status'] == 'EXACT_RELOAD_VERIFIED'
                                    for r in condition['fit_receipts']))
            self.assertEqual(len(list(destination.glob('*/*/fit_receipt.json'))), 6)


if __name__ == '__main__':
    unittest.main()
