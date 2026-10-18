"""NEW outer-estimator checks; the accepted primitive's five tests are not run.

All inputs are invented. ACTIVITY retains every fitted wrapper and direct core
call for the bounded evidence driver; no scientific input or persistence here.
"""
import hashlib
import json
import struct
import unittest
from unittest.mock import patch

import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_transfer_v001.context import make_context
from virtualst.native_transfer_v001.preprocessing import build_boundary
from virtualst.native_transfer_v001 import training as tr


ACTIVITY = dict(fits=[], direct_core_reports=[], direct_costs=tr._new_costs(),
                direct_native_model_constructions=0, finite_difference_objectives=0,
                failures=[], tests=[])


def invented_cases():
    generator = torch.Generator().manual_seed(20261018)
    base = torch.tensor([[60, 50, 1, 1, 20, 15], [1, 1, 60, 50, 20, 15],
                         [25, 25, 25, 25, 80, 70]], dtype=torch.float64)
    cases = []
    for i in range(3):
        h = torch.randn(3, 5, generator=generator, dtype=torch.float64) + .4*i
        target = base[i][None, :].repeat(3, 1) + torch.tensor([0, 1, 3], dtype=torch.float64)[:, None]
        observed = torch.ones_like(target, dtype=torch.bool)
        if i == 0:
            target[0, 1] = torch.nan
            observed[0, 1] = False
        cases.append(AtomicCase(f'case{i}', f'patient{i}', h,
            torch.arange(3), torch.arange(3), torch.tensor([1., 2., .75], dtype=torch.float64),
            3, target, observed, feature_identity='invented-training-v001'))
    return tuple(cases), tuple(f'g{i}' for i in range(6))


def fitted(cases, genes, **kwargs):
    result = tr.fit_model(cases, genes, context_size=3, panel_size=4, seconds=20.,
                          final_reserve_seconds=.1, **kwargs)
    ACTIVITY['fits'].append(result.report)
    return result


def direct_solve(*args, **kwargs):
    result = tr.solve_hierarchical(*args, **kwargs)
    ACTIVITY['direct_core_reports'].append(result.report)
    return result


class TrainingChecks(unittest.TestCase):
    def tearDown(self):
        ACTIVITY['tests'].append(self.id())

    def test_whole_union_QR_matches_meta_erm_and_ridge_is_plain(self):
        cases, genes = invented_cases()
        meta = fitted(cases, genes, mode='meta', max_steps=0)
        erm = fitted(cases, genes, mode='erm', max_steps=0)
        ridge = fitted(cases, genes, mode='ridge', max_steps=0)
        for result in (meta, erm, ridge):
            self.assertEqual(result.report['status'], 'COMPLETE')
            self.assertIsNotNone(result.model)
            self.assertEqual(set(result.report['costs']), set(result.report['cost_units']) - {'elapsed_seconds'})
            self.assertEqual(result.report['costs']['core_solve_calls'], 1)
            self.assertEqual(result.report['costs']['local_cholesky_factorizations_completed'], 4)
            self.assertEqual(result.report['costs']['model_constructions'], 1)
            self.assertEqual(result.report['final_theta_identity'], result.report['final_head_theta_identity'])
            self.assertEqual(result.report['final_panel']['gene_ids'], list(result.model.gene_ids))
        self.assertEqual(meta.report['owned_gene_ids'], erm.report['owned_gene_ids'])
        self.assertGreater(len(meta.report['owned_gene_ids']), 4)
        self.assertEqual(meta.report['initialization'], erm.report['initialization'])
        self.assertEqual(meta.report['initial_geometry'], erm.report['initial_geometry'])
        self.assertEqual(meta.report['costs']['initialization_qrs'], 1)
        self.assertEqual(erm.report['costs']['initialization_qrs'], 1)
        self.assertEqual(meta.report['costs']['preprocessing_calls'], 4)
        self.assertEqual(erm.report['costs']['preprocessing_calls'], 1)
        self.assertEqual(meta.report['costs']['panel_calls'], erm.report['costs']['panel_calls'])
        self.assertAlmostEqual(meta.report['initial_geometry']['spectral_norm'], 1., places=12)
        self.assertAlmostEqual(meta.report['initial_geometry']['frobenius_norm'], 2., places=12)
        for episode in meta.report['episode_panels']:
            self.assertNotIn(episode['query_case_id'], episode['panel_metadata']['training_case_ids'])
            boundary = next(b for b in meta.report['boundaries'] if b['panel_identity'] == episode['panel_metadata']['identity'])
            self.assertNotIn(episode['query_case_id'], boundary['case_ids'])
            self.assertEqual(boundary['full_assay_inventory']['gene_ids'], list(genes))
        self.assertEqual(ridge.report['geometry'], 'identity')
        self.assertEqual(ridge.report['costs']['shared_cholesky_factorizations_completed'], 0)
        self.assertEqual(ridge.report['final_head']['nuisance_columns'], 0)
        self.assertEqual(ridge.report['final_head']['program_columns'], 0)
        self.assertEqual(ridge.report['final_scalars'], dict(beta_between=1., beta_within=1., ridge=1., nuisance_ridge=1.))
        for result in (meta, erm, ridge):
            self.assertFalse(any(key in vars(result.model) for key in ('D', 'L', 'nuisance', 'targets')))
            query = cases[0].without_truth()
            cost = ACTIVITY['direct_costs']
            context = make_context(query, context_size=3, cost=cost)
            self.assertTrue(bool((result.model.predict_mean(query, context=context) >= 0).all()))
            with self.assertRaises(TypeError):
                result.model.predict_mean(query, context=context, nuisance=torch.zeros(3, 1))

    def test_complete_outer_gradient_matches_FD_through_solve_away_from_ReLU_kinks(self):
        cases, genes = invented_cases()
        cost = ACTIVITY['direct_costs']
        contexts = {case.case_id: make_context(case, context_size=3, cost=cost) for case in cases}
        boundary = build_boundary(cases[:2], genes, contexts, panel_size=4, cost=cost)
        queries = tr._queries(cases[2:], boundary, contexts, {g:i for i,g in enumerate(genes)}, cost)
        initial, _ = tr._initial_loadings(tuple(sorted(genes)), costs=cost)
        indices = [genes.index(gene) for gene in boundary.gene_ids]
        s = torch.tensor([.12, -.08, .2, -.15], dtype=torch.float64, requires_grad=True)
        l = initial.clone().requires_grad_()

        def objective(logs, loadings):
            beta = logs.exp()
            result = direct_solve(boundary.design(beta[0], beta[1]), boundary.targets,
                boundary.weights, loadings[indices], boundary.nuisance,
                ridge=beta[2], nuisance_ridge=beta[3])
            risk, _ = tr._prediction_risks(queries[0], result.coefficients, boundary.q, beta, cost)
            x = torch.cat((queries[0]['mass'][:, None], beta[0]*queries[0]['between'], beta[1]*queries[0]['within']), 1)
            signed = queries[0]['mass'][:, None]*boundary.q + x@result.coefficients
            self.assertGreater(float(signed.detach().abs().min()), 1e-3)
            return risk / 1000 + .001*(logs.square().mean() + (loadings-initial).square().mean())

        value = objective(s, l)
        gs, gl = torch.autograd.grad(value, (s, l))
        self.assertGreater(float(gl.norm()), 1e-8)
        self.assertGreater(float(gs[2:].norm()), 1e-8)
        epsilon = 1e-5
        for column in range(4):
            step = torch.zeros_like(s); step[column] = epsilon
            with torch.no_grad():
                estimate = (objective(s+step, l)-objective(s-step, l))/(2*epsilon)
            ACTIVITY['finite_difference_objectives'] += 2
            torch.testing.assert_close(gs[column], estimate, rtol=2e-5, atol=2e-7)
        direction = torch.arange(1, l.numel()+1, dtype=torch.float64).reshape_as(l)
        direction /= direction.norm()
        with torch.no_grad():
            estimate = (objective(s, l+epsilon*direction)-objective(s, l-epsilon*direction))/(2*epsilon)
        ACTIVITY['finite_difference_objectives'] += 2
        torch.testing.assert_close((gl*direction).sum(), estimate, rtol=2e-5, atol=2e-7)
        zero = torch.zeros((), dtype=torch.float64, requires_grad=True)
        torch.relu(zero).backward()
        self.assertEqual(float(zero.grad), 0.)

    def test_relative_projected_step_recomputes_complete_objective_and_ERM_omits_D(self):
        cases, genes = invented_cases()
        result = fitted(cases, genes, mode='erm', max_steps=1)
        self.assertEqual(result.report['status'], 'COMPLETE')
        self.assertEqual(result.report['costs']['gradient_evaluations'], 1)
        self.assertEqual(result.report['costs']['autograd_backward_calls'], 1)
        self.assertGreater(result.report['costs']['objective_evaluations'], 1)
        self.assertEqual(result.report['costs']['core_solve_calls'], result.report['costs']['objective_evaluations']+1)
        step = result.report['optimization_trace'][0]
        self.assertGreater(step['loading_gradient_norm'], 0.)
        proposal = step['trials'][0]
        self.assertAlmostEqual(proposal['proposed_loading_displacement'], .2, places=12)
        for proposal in step['trials']:
            if proposal['status'] == 'ACCEPTED':
                self.assertGreater(proposal['directional'], 0.)
                self.assertLessEqual(proposal['candidate']['objective'], proposal['armijo_threshold'])
        final = result.report['final_training_diagnostics']
        self.assertEqual([row['patient_id'] for row in final], [c.patient_id for c in cases])
        # Independently evaluate the public deployed predictor, which has no D.
        for case, diagnostic in zip(cases, final):
            context = make_context(case, context_size=3, cost=ACTIVITY['direct_costs'])
            mu = result.model.predict_mean(case.without_truth(), context=context)
            columns = [genes.index(g) for g in result.model.gene_ids]
            target, mask = case.targets[:, columns], case.observed[:, columns]
            self.assertAlmostEqual(float((mu[mask]-target[mask]).square().mean()), diagnostic['projected_raw_mse'], places=10)
        self.assertLessEqual(result.report['final_geometry']['spectral_norm'], 2.+1e-12)
        self.assertGreater(result.report['loading_movement_from_initial'], 0.)

    def test_expired_candidate_rolls_back_whole_theta_and_preserves_complete_final_head(self):
        cases, genes = invented_cases()
        clock = {'time': 0., 'calls': 0}
        original = tr.solve_hierarchical

        def delayed(*args, **kwargs):
            result = original(*args, **kwargs)
            clock['calls'] += 1
            if clock['calls'] == 4:  # three complete meta-gradient heads, then first trial head
                clock['time'] = 9.
            return result

        with patch.object(tr, '_now', lambda: clock['time']), patch.object(tr, 'solve_hierarchical', delayed):
            result = tr.fit_model(cases, genes, mode='meta', context_size=3, panel_size=4,
                                  seconds=10., final_reserve_seconds=2., max_steps=1)
        ACTIVITY['fits'].append(result.report)
        self.assertEqual(result.report['status'], 'COMPLETE')
        self.assertEqual(result.report['costs']['accepted_proposals'], 0)
        self.assertEqual(result.report['costs']['expired_proposals'], 1)
        self.assertEqual(result.report['initial_theta_identity'], result.report['final_theta_identity'])
        self.assertEqual(result.report['final_head_theta_identity'], result.report['final_theta_identity'])
        self.assertEqual(result.report['loading_movement_from_initial'], 0.)
        self.assertEqual(result.report['costs']['core_solve_calls'], 5)
        self.assertEqual(result.report['termination_reason'], 'OUTER_DEADLINE_RESERVED_FINAL')

    def test_deadline_or_expired_final_solve_never_returns_a_partial_predictor(self):
        cases, genes = invented_cases()
        none = tr.fit_model(cases, genes, mode='ridge', context_size=3, panel_size=4,
                            seconds=1e-15, max_steps=0)
        ACTIVITY['fits'].append(none.report)
        self.assertIsNone(none.model)
        self.assertEqual(none.report['status'], 'NO_COMPLETE_PREDICTOR')
        self.assertEqual(none.report['costs']['core_solve_calls'], 0)
        clock = {'time': 0.}
        original = tr.solve_hierarchical

        def delayed(*args, **kwargs):
            result = original(*args, **kwargs)
            clock['time'] = 11.
            return result

        with patch.object(tr, '_now', lambda: clock['time']), patch.object(tr, 'solve_hierarchical', delayed):
            result = tr.fit_model(cases, genes, mode='ridge', context_size=3, panel_size=4,
                                  seconds=10., max_steps=0)
        ACTIVITY['fits'].append(result.report)
        self.assertIsNone(result.model)
        self.assertEqual(result.report['status'], 'NO_COMPLETE_PREDICTOR')
        self.assertFalse(result.report['final_predictor_complete'])
        self.assertEqual(result.report['costs']['expired_final_heads'], 1)
        self.assertEqual(result.report['costs']['core_solve_returns'], 1)
        self.assertEqual(result.report['costs']['local_cholesky_factorizations_completed'], 4)
        self.assertEqual(result.report['costs']['model_constructions'], 0)

    def test_hash_QR_relative_directions_and_fixed_geometry_controls(self):
        costs = ACTIVITY['direct_costs']
        genes = tuple(f'g{i}' for i in range(6))
        q, report = tr._initial_loadings(genes, costs=costs)
        raw = torch.tensor([struct.unpack('<4i', hashlib.sha256(
            f'native-transfer-L-v001|20261018|{gene}'.encode()).digest()[:16]) for gene in genes], dtype=torch.float64)/(2**31)
        self.assertTrue(bool((torch.diagonal(q.T@raw) > 0).all()))
        torch.testing.assert_close(q.T@q, torch.eye(4, dtype=torch.float64), atol=2e-15, rtol=2e-15)
        self.assertFalse(report['restricted_rows_reorthogonalized'])
        restricted = tr._spectrum(q[:4], costs)
        self.assertLess(restricted['omega_min'], 2.)
        with self.assertRaisesRegex(ValueError, 'at least four'):
            tr._initial_loadings(genes[:3], costs=costs)
        with patch.object(tr.hashlib, 'sha256') as mocked:
            mocked.return_value.digest.return_value = b'\x01' * 32
            with self.assertRaisesRegex(ValueError, 'numerical column rank'):
                tr._initial_loadings(genes, costs=costs)
        s = torch.tensor(tr._LOG_HIGH, dtype=torch.float64)
        g = torch.tensor([-3., -4., 0., 0.], dtype=torch.float64)
        ds, dl, info = tr._directions(s, q, (g, torch.ones_like(q)))
        self.assertAlmostEqual(float(ds.norm()), 1.)
        self.assertAlmostEqual(float(dl.norm()), 2.)
        projected_s, projected_l = tr._project(s-.1*ds, q-.1*dl, costs)
        self.assertEqual(float((g*(s-projected_s)).sum()), 0.)
        cases, all_genes = invented_cases()
        fixed = fitted(cases, all_genes, mode='erm', geometry='fixed_qr', max_steps=1)
        self.assertEqual(fixed.report['loading_movement_from_initial'], 0.)
        self.assertEqual(fixed.report['costs']['projection_svds'], 0)
        self.assertEqual(fixed.report['initial_geometry'], fixed.report['final_geometry'])


if __name__ == '__main__':
    unittest.main()
