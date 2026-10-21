"""Independent invented tensor geometry contracts; authored source only.

ROOT alone executes these tests after every source writer reports ALLSTOP.
Dense G appears only in tiny independent references, never production code.
"""
import copy
from dataclasses import replace
from fractions import Fraction
import math
import time
import unittest

import numpy as np
import torch

from _tensor_fixtures import tensor_fixture, new_ledger
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_tensor_metric_v001.metric import (
    _Work, _accumulate_marginals, _cholesky, _factor, _factor_product, _mul, _norm,
    _outward_dot, _permutation, _solve_limits, _tangent_proposal, _two_sided, build_tensor_proposal,
    preflight_tensor_resources, validate_tensor_proof)
from virtualst.native_response_optimized_v001.contracts import (
    IncompleteFit, stable_id, tensor_record)


def _work(bound=100000000):
    return _Work(new_ledger(), time.monotonic()+120, bound)


def _arguments(x, **changes):
    value = dict(tensor_config=x['tensor_config'], config=x['config'], limits=x['limits'],
        ledger=x['ledger'], deadline=x['deadline'])
    value.update(changes)
    return value


def _set_covector(x):
    model = x['model']; c = x['field_spec'].morphotypes
    with torch.no_grad():
        model.context_weight.copy_(torch.linspace(.27, -.39, c, dtype=torch.float64))
        model.context_bias.fill_(.18)
    model.U.grad = .03*torch.sin(torch.arange(model.U.numel(), dtype=torch.float64)*.23+.2)


def _frames(inventory, S, k):
    """Independent NumPy principal root; no production local_frames helper."""
    result = []
    for row in inventory:
        mixed = np.einsum('a,ark->rk', row, S)
        eigenvalues, basis = np.linalg.eigh(np.eye(k)+mixed.T@mixed)
        inverse = (basis/np.sqrt(eigenvalues)[None, :])@basis.T
        result.append(np.vstack((np.eye(k), mixed))@inverse)
    return np.asarray(result)


def _dense(x, *, receiver_frames=False, feature_scale=1.):
    spec, model = x['field_spec'], x['model']
    c, d, k = spec.morphotypes, spec.global_dim, spec.local_dim
    f = c+3*c*c; G = np.zeros((f*d, f*d))
    for cid in model.prep.B_case_ids:
        pc = x['prepared'][cid]; inventory = pc.inventory.numpy()
        F = _frames(inventory, model.S.detach().numpy(), k)
        context = 1.+.25*np.tanh(np.sum(inventory.mean(0)*model.context_weight.detach().numpy())
            +float(model.context_bias.detach()))
        denominator = len(model.prep.B_patient_ids)*model.prep.patient_N[pc.patient_id]*k
        for j in range(pc.n_supports):
            phi = np.zeros(f); phi[:c] = inventory[j]*feature_scale
            block = np.kron(phi[:, None], F[j]); G += block@block.T/denominator
        for edge, (i, j) in enumerate(zip(pc.graph['receiver'].tolist(), pc.graph['sender'].tolist())):
            phi = np.zeros(f)
            for a in range(c):
                for b in range(c):
                    for kernel in range(3):
                        phi[c+(a*c+b)*3+kernel] = (feature_scale*context*inventory[i, a]
                            *inventory[j, b]*float(pc.graph['kernels'][edge, kernel]))
            block = np.kron(phi[:, None], F[i if receiver_frames else j])
            G += block@block.T/denominator
    return G


def _partials(G, f, d):
    four = G.reshape(f, d, f, d)
    return np.trace(four, axis1=1, axis2=3), np.trace(four, axis1=0, axis2=2), np.trace(G)


def _factors(G, f, d):
    A, B, T = _partials(G, f, d)
    return (f*A/T+np.eye(f))/2., (d*B/T+np.eye(d))/2.


def _algebra(u, g, P, Q, *, eta=.03):
    P, Q = np.asarray(P), np.asarray(Q)
    f, d = len(P), len(Q)
    u = torch.tensor(np.asarray(u).reshape(-1, f, d), dtype=torch.float64)
    g = torch.tensor(np.asarray(g).reshape(-1, f, d), dtype=torch.float64)
    work = _work(); config = TensorMetricConfig(100000000, 100000000, 1000)
    CP = _cholesky(torch.tensor(P, dtype=torch.float64), work)
    CQ = _cholesky(torch.tensor(Q, dtype=torch.float64), work)
    actual_P, actual_Q = _factor_product(CP, work), _factor_product(CQ, work)
    return _tangent_proposal(u, g, CP, CQ, actual_P, actual_Q,
        eta=eta, tensor_config=config, work=work), work


class TensorGeometryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_source_feature_channel_D_permutation_and_roundtrip(self):
        x = tensor_fixture('tgperm')
        try:
            spec = x['field_spec']; forward, reverse = _permutation(spec)
            c, m, d = spec.morphotypes, spec.channels, spec.global_dim
            source = torch.arange((c+3*c*c)*m*d, dtype=torch.float64)
            expected = []
            for channel in range(m):
                for feature in range(c+3*c*c):
                    for coordinate in range(d):
                        expected.append(source[(feature*m+channel)*d+coordinate])
            self.assertTrue(torch.equal(source[forward], torch.stack(expected)))
            self.assertTrue(torch.equal(source[forward][reverse], source))
            self.assertEqual(len(set(forward.tolist())), source.numel())
        finally:
            x['engine'].close()

    def test_compensated_marginals_match_independent_dense_sender_partial_traces(self):
        x = tensor_fixture('tgtrace')
        try:
            _set_covector(x)
            preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x))
            work = _work(); A, B, T = _accumulate_marginals(x['model'], x['prepared'], work)
            spec = x['field_spec']; f, d = spec.morphotypes+3*spec.morphotypes**2, spec.global_dim
            expected_A, expected_B, expected_T = _partials(_dense(x), f, d)
            np.testing.assert_allclose(A.numpy(), expected_A, atol=2e-13, rtol=2e-12)
            np.testing.assert_allclose(B.numpy(), expected_B, atol=2e-13, rtol=2e-12)
            self.assertAlmostEqual(T, expected_T, delta=2e-13)
            self.assertAlmostEqual(float(A.trace()), T, delta=2e-13)
            self.assertAlmostEqual(float(B.trace()), T, delta=2e-13)
            n = sum(pc.n_supports for pc in x['prepared'].values())
            self.assertEqual(work.values['B_triangular_updates'], n*d*(d+1)//2)
            self.assertEqual(work.values['H_triangular_updates'], n*d*(d+1)//2)
            self.assertEqual(work.values['charts'], n)
            self.assertEqual(sum(x['prep'].patient_N.values()), n)
        finally:
            x['engine'].close()

    def test_public_tensor_proposal_matches_dense_global_KKT_and_preserves_old_state(self):
        x = tensor_fixture('tgprop')
        try:
            _set_covector(x); model, spec = x['model'], x['field_spec']
            f, m, d = spec.morphotypes+3*spec.morphotypes**2, spec.channels, spec.global_dim
            before = {name: tensor_record(value) for name, value in model.named_parameters()}
            P, Q = _factors(_dense(x), f, d); M = np.kron(P, Q)
            u = model.U.detach().numpy().reshape(f, m, d).transpose(1, 0, 2).reshape(m, -1)
            g = model.U.grad.numpy().reshape(f, m, d).transpose(1, 0, 2).reshape(m, -1)
            h = np.linalg.solve(M, g.T).T; b = np.linalg.solve(M, u.T).T
            direction = -h+np.sum(u*h)/np.sum(u*b)*b
            expected = u+x['config'].operator_learning_rate*direction
            expected /= np.linalg.norm(expected)
            expected = expected.reshape(m, f, d).transpose(1, 0, 2).reshape(-1)
            trial, proof = build_tensor_proposal(model, x['prepared'], **_arguments(x))
            np.testing.assert_allclose(trial.numpy(), expected, atol=5e-13, rtol=5e-12)
            self.assertEqual(before, {name: tensor_record(value) for name, value in model.named_parameters()})
            self.assertEqual(proof['old_state']['native_covector'], tensor_record(model.U.grad))
            self.assertEqual(proof['work']['factor_returns'], 2)
            self.assertEqual(proof['work']['triangular_rhs'], 4*m*(f+d))
            self.assertEqual(proof['work']['triangular_solves'], 4*m*(f+d))
            for family in ('g', 'u'):
                for stage in ('P', 'Q', 'full'):
                    self.assertLessEqual(proof['solve'][family][stage+'_residual'], proof['solve'][family][stage+'_limit'])
            self.assertTrue(validate_tensor_proof(proof, tensor_config=x['tensor_config'],
                config=x['config'], field_spec=spec, ledger=x['ledger'], deadline=x['deadline']))
        finally:
            x['engine'].close()

    def test_two_sided_solves_global_constraint_energy_and_radial_covector_cancellation(self):
        P = np.array([[2., .3], [.3, .8]]); Q = np.array([[1.2, -.2], [-.2, .9]])
        u = np.arange(1., 9.).reshape(2, 2, 2); u /= np.linalg.norm(u)
        g = np.array([1., -.4, .1, .3, -.2, .7, .5, -.8]).reshape(2, 2, 2)
        (trial, solves, report, stationary), work = _algebra(u, g, P, Q)
        M = np.kron(P, Q); U = u.reshape(2, -1); G = g.reshape(2, -1)
        h, b = np.linalg.solve(M, G.T).T, np.linalg.solve(M, U.T).T
        d = -h+np.sum(U*h)/np.sum(U*b)*b
        expected = U+.03*d; expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(trial.numpy().reshape(2, -1), expected, atol=4e-14, rtol=4e-14)
        self.assertFalse(stationary); self.assertLess(report['g_dot_d_upper'], 0.)
        self.assertAlmostEqual(report['metric_energy'], np.sum((d@M)*d), delta=3e-13)
        self.assertAlmostEqual(np.sum(G*d), -report['metric_energy'], delta=3e-13)
        self.assertLess(abs(np.sum(U*d)), 3e-15)
        self.assertGreater(abs(float(U[0]@d[0])), 1e-5)
        radial = _algebra(u, g+4.7*u, P, Q)[0][0]
        np.testing.assert_allclose(radial.numpy(), trial.numpy(), atol=4e-14, rtol=4e-14)
        self.assertEqual(work.values['triangular_rhs'], 4*2*(2+2))
        for family in solves.values():
            self.assertLessEqual(family['full_residual'], family['full_limit'])

    def test_stationary_U_branch_keeps_exact_U_and_complete_two_factor_work(self):
        u = np.array([.6, .8]).reshape(1, 1, 2)
        (trial, _, direction, stationary), work = _algebra(u, 3.*u, np.eye(1), np.array([[2., .7], [.7, 1.3]]))
        self.assertTrue(stationary); self.assertEqual(direction['direction_norm'], 0.)
        self.assertTrue(torch.equal(trial, torch.tensor(u, dtype=torch.float64)))
        self.assertEqual(work.values['factor_returns'], 2)
        self.assertEqual(work.values['triangular_solves'], 4*(1+2))

    def test_exact_zero_RHS_has_exact_zero_solve_residuals(self):
        u = np.array([.6, .8]).reshape(1, 1, 2)
        (trial, solves, direction, stationary), _ = _algebra(u, np.zeros_like(u), np.eye(1), np.eye(2))
        self.assertTrue(stationary); self.assertEqual(direction['metric_energy'], 0.)
        self.assertTrue(torch.equal(trial, torch.tensor(u, dtype=torch.float64)))
        self.assertTrue(all(value == 0 for value in solves['g'].values()))

    def test_global_metric_projection_descends_when_post_inverse_Euclidean_projection_ascends(self):
        u, g = np.array([1., 0.]), np.array([-10., 1.])
        inverse = np.array([[1., .8], [.8, 1.]])
        wrong = -(np.eye(2)-np.outer(u, u))@inverse@g
        self.assertGreater(g@wrong, 0.)
        (_, _, report, stationary), _ = _algebra(u, g, np.eye(1), np.linalg.inv(inverse))
        self.assertFalse(stationary); self.assertLess(report['g_dot_d_upper'], 0.)

    def test_scaled_retraction_with_finite_components_and_overflowing_unscaled_norm(self):
        root = math.sqrt(.5)
        (trial, _, direction, stationary), _ = _algebra([root, root], [.8, -.8], np.eye(1), np.eye(2), eta=1.7e308)
        self.assertFalse(stationary); self.assertLess(direction['g_dot_d_upper'], 0.)
        np.testing.assert_allclose(trial.numpy().reshape(-1), [-root, root], atol=3e-15, rtol=3e-15)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(trial)), 1., delta=3e-15)

    def test_exact_separable_raw_identity_and_regularized_full_difference(self):
        X = np.array([[2., .4], [.4, 1.]])
        Y = np.array([[1., -.2], [-.2, 3.]])
        G = np.kron(X, Y); A, B, T = _partials(G, 2, 2)
        np.testing.assert_allclose(np.kron(A, B)/T, G, atol=3e-15, rtol=3e-15)
        abar, bbar = 2*A/T, 2*B/T
        P, Q = _factors(G, 2, 2)
        tensor = np.kron(P, Q); full = (4*G/T+np.eye(4))/2.
        np.testing.assert_allclose(tensor-full, -.25*np.kron(abar-np.eye(2), bbar-np.eye(2)), atol=3e-16, rtol=3e-15)
        self.assertGreater(np.linalg.norm(tensor-full), .01)
        # The frozen full source has twice the mean-normalized full scale.
        np.testing.assert_allclose(4*G/T+np.eye(4), 2*full, atol=0., rtol=0.)

    def test_lawful_same_marginals_different_full_geometry_and_added_null_energy(self):
        c, d, s = 2, 2, .4; f = c+3*c*c
        plus = np.array([1., s])/math.sqrt(1+s*s)
        minus = np.array([1., -s])/math.sqrt(1+s*s)
        Hplus, Hminus = np.outer(plus, plus), np.outer(minus, minus)
        G = np.zeros((f*d, f*d)); swapped = np.zeros_like(G)
        G[:2, :2] = .5*Hplus; G[2:4, 2:4] = .5*Hminus
        swapped[:2, :2] = .5*Hminus; swapped[2:4, 2:4] = .5*Hplus
        A, B, T = _partials(G, f, d); A2, B2, T2 = _partials(swapped, f, d)
        np.testing.assert_allclose(A, A2, atol=0., rtol=0.)
        np.testing.assert_allclose(B, B2, atol=0., rtol=0.)
        self.assertEqual(T, T2); self.assertGreater(np.linalg.norm(G-swapped), .1)
        v = np.zeros(f*d); v[:2] = np.array([-s, 1.])/math.sqrt(1+s*s)
        self.assertLess(abs(v@G@v), 1e-16)
        self.assertGreater(v@np.kron(A, B)@v/T, .01)
        u = np.zeros(f*d); u[0] = 1.
        self.assertGreater(u@G@u, 0.)  # lawful positive response with Q0=I

    def test_positive_units_and_product_orthogonal_coordinate_covariance(self):
        rng = np.random.default_rng(271)
        V = rng.normal(size=(4, 3)); G = V@V.T
        P, Q = _factors(G, 2, 2); P2, Q2 = _factors(49.*G, 2, 2)
        np.testing.assert_allclose(P, P2, atol=3e-16, rtol=3e-16)
        np.testing.assert_allclose(Q, Q2, atol=3e-16, rtol=3e-16)
        R = np.array([[.6, -.8], [.8, .6]]); V = np.array([[0., 1.], [-1., 0.]])
        change = np.kron(R, V); moved = change@G@change.T
        RP, VQ = _factors(moved, 2, 2)
        np.testing.assert_allclose(RP, R@P@R.T, atol=4e-16, rtol=4e-16)
        np.testing.assert_allclose(VQ, V@Q@V.T, atol=4e-16, rtol=4e-16)
        u = np.arange(1., 5.); u /= np.linalg.norm(u); g = np.array([.8, -.5, .1, .7])
        original = _algebra(u, g, P, Q)[0][0].numpy().reshape(-1)
        changed = _algebra(change@u, change@g, RP, VQ)[0][0].numpy().reshape(-1)
        np.testing.assert_allclose(changed, change@original, atol=3e-14, rtol=3e-14)

    def test_strict_arithmetic_rejects_underflow_overflow_and_indefinite_factor(self):
        with self.assertRaises(FloatingPointError):
            _mul(1e-250, 1e-250)
        with self.assertRaises(FloatingPointError):
            _mul(1e250, 1e250)
        with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_FACTOR'):
            _cholesky(torch.tensor([[1., 2.], [2., 1.]], dtype=torch.float64), _work())
        self.assertEqual(_norm(torch.zeros(4, dtype=torch.float64)), 0.)

    def test_factor_trace_and_intermediate_solve_failures_are_named_incomplete(self):
        config = TensorMetricConfig(100000000, 100000000, 1000)
        with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_TRACE'):
            _factor(torch.eye(2, dtype=torch.float64), 1., _work(), config)
        rhs = torch.tensor([[[1., 2.], [3., 4.]]], dtype=torch.float64)
        identity = torch.eye(2, dtype=torch.float64)
        with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_SOLVE'):
            _two_sided(identity, identity, 2.*identity, identity, rhs, _work(), config)

    def test_outward_dot_encloses_exact_stored_binary64_products(self):
        a = torch.tensor([1., 1e-250, 1., -1.], dtype=torch.float64)
        b = torch.tensor([1., -1e-250, -1., 1e-17], dtype=torch.float64)
        lower, upper = _outward_dot(a, b, _work())
        exact = sum((Fraction.from_float(float(x))*Fraction.from_float(float(y)) for x, y in zip(a, b)), Fraction(0))
        self.assertLessEqual(Fraction.from_float(lower), exact)
        self.assertGreaterEqual(Fraction.from_float(upper), exact)

    def test_compact_admission_passes_when_full_shared_gram_per_array_would_fail(self):
        x = tensor_fixture('tgsmall', compact=True)
        try:
            resource = preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x))
            spec = x['field_spec']; f = spec.morphotypes+3*spec.morphotypes**2; t = f*spec.global_dim
            self.assertLessEqual(resource['max_array_payload_bytes'], x['limits'].max_array_bytes)
            self.assertGreater(8*t*t, x['limits'].max_array_bytes)
            expected = 8*(12*(f*f+spec.global_dim**2)+16*x['model'].U.numel()
                +6*spec.global_dim*spec.local_dim+8*f+8*spec.global_dim+4*spec.local_dim**2)+16*x['model'].U.numel()
            self.assertEqual(resource['metric_workspace_bytes'], expected)
        finally:
            x['engine'].close()

    def test_resource_exact_edges_and_failures_precede_guard_hash_backward(self):
        x = tensor_fixture('tgcap')
        try:
            resource = preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x))
            exact = replace(x['tensor_config'], max_resident_bytes=resource['total_reserved_bytes'],
                max_operations=resource['operation_bound'])
            self.assertEqual(preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x, tensor_config=exact)), resource)
            for config in (replace(exact, max_resident_bytes=exact.max_resident_bytes-1),
                    replace(exact, max_operations=exact.max_operations-1),
                    replace(exact, external_reserved_bytes=0)):
                with self.subTest(config=config), self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_BUDGET'):
                    build_tensor_proposal(x['model'], x['prepared'], **_arguments(x, tensor_config=config))
            self.assertEqual(x['ledger'].counts.get('tensor_metric_original_guard_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('tensor_metric_proposal_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('tensor_metric_hash_bytes', 0), 0)
        finally:
            x['engine'].close()

    def test_receiver_nuisance_gather_cap_rejects_before_original_guard(self):
        x = tensor_fixture('tggather', config_changes={'learned_channels': 30}, max_array_bytes=50000)
        try:
            m = x['config'].m
            max_edges = max(pc.graph['sender'].numel() for pc in x['prepared'].values())
            self.assertGreater(8*max_edges*m*(m+3), x['limits'].max_array_bytes)
            self.assertLessEqual(max(pc.nuisance.numel()*pc.nuisance.element_size()
                for pc in x['prepared'].values()), x['limits'].max_array_bytes)
            with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_BUDGET'):
                preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x))
            with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_BUDGET'):
                build_tensor_proposal(x['model'], x['prepared'], **_arguments(x))
            self.assertEqual(x['ledger'].counts.get('tensor_metric_original_guard_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('tensor_metric_proposal_attempts', 0), 0)
            self.assertEqual(x['ledger'].counts.get('B_energy_prepasses', 0), 0)
        finally:
            x['engine'].close()

    def test_known_adaptive_embedding_and_hidden_sizes_are_admitted_before_values(self):
        x = tensor_fixture('tgembed')
        try:
            old = x['model'].prep.image_spec
            x['model'].prep.image_spec = dict(old, embedding_dim=1000000000)
            with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_BUDGET'):
                preflight_tensor_resources(x['model'], x['prepared'], **_arguments(x))
            x['model'].prep.image_spec = old
            self.assertEqual(x['ledger'].counts.get('tensor_metric_original_guard_attempts', 0), 0)
        finally:
            x['engine'].close()

    def test_duplicate_graph_or_incomplete_patient_roster_is_rejected(self):
        x = tensor_fixture('tgroster')
        try:
            partial = dict(x['prepared']); partial.pop(next(iter(partial)))
            with self.assertRaisesRegex(ValueError, 'B prepared mapping'):
                preflight_tensor_resources(x['model'], partial, **_arguments(x))
            pc = max(x['prepared'].values(), key=lambda value: value.graph['sender'].numel())
            graph, identity = pc.graph, pc._identity
            self.assertGreater(graph['sender'].numel(), 0)
            bad = dict(graph)
            for key in ('receiver', 'sender', 'kernels'):
                bad[key] = torch.cat((graph[key], graph[key][:1]), dim=0)
            pc.graph = bad; pc._identity = stable_id(pc._record())
            with self.assertRaisesRegex(ValueError, 'Unique directed self-free'):
                _accumulate_marginals(x['model'], x['prepared'], _work())
            pc.graph, pc._identity = graph, identity
        finally:
            x['engine'].close()

    def test_public_stationary_proof_and_nonfinite_native_covector_rejection(self):
        x = tensor_fixture('tgstation')
        try:
            x['model'].U.grad = 3.*x['model'].U.detach().clone()
            trial, proof = build_tensor_proposal(x['model'], x['prepared'], **_arguments(x))
            self.assertEqual(proof['status'], 'U_BLOCK_SMALL_COVECTOR')
            self.assertTrue(torch.equal(trial, x['model'].U.detach()))
            self.assertEqual(proof['work']['factor_returns'], 2)
            x['model'].U.grad[0] = float('nan')
            with self.assertRaisesRegex(ValueError, 'complete native tensor U covector'):
                build_tensor_proposal(x['model'], x['prepared'], **_arguments(x))
        finally:
            x['engine'].close()

    def test_original_all_B_nu_floor_remains_mandatory(self):
        x = tensor_fixture('tgnufloor')
        try:
            _set_covector(x)
            with torch.no_grad():
                x['model'].S.zero_(); x['model'].U.zero_(); x['model'].U[1] = 1.
            with self.assertRaisesRegex(FloatingPointError, 'B-global field energy') as raised:
                build_tensor_proposal(x['model'], x['prepared'], **_arguments(x))
            self.assertEqual(x['ledger'].counts.get('tensor_metric_proposal_returns', 0), 0)
            self.assertEqual(raised.exception.tensor_metric_receipt['phase'], 'original_domain')
            failure = x['ledger'].events[-1]
            self.assertEqual(failure['phase'], 'tensor_metric_proposal_incomplete')
            self.assertEqual(failure['failure_phase'], 'original_domain')
        finally:
            x['engine'].close()

    def test_scaled_residual_limits_avoid_premature_overflow(self):
        limits = _solve_limits(1e-10, 1., 2., 2., 1e308, 1e-200)
        self.assertTrue(all(math.isfinite(value) for value in limits))
        self.assertAlmostEqual(limits[0]/1e298, 2., delta=2e-15)
        self.assertGreater(limits[2], 0.)

    def test_closed_proof_derived_limits_sign_trace_and_work_tamper_rejected(self):
        x = tensor_fixture('tgproof')
        try:
            _set_covector(x); _, proof = build_tensor_proposal(x['model'], x['prepared'], **_arguments(x))
            changes = [lambda p: p.update(extra=True),
                lambda p: p['geometry']['P'].update(limit=p['geometry']['P']['limit']+1.),
                lambda p: p['geometry'].update(trace_limit=p['geometry']['trace_limit']+1.),
                lambda p: p['solve']['g'].update(P_limit=p['solve']['g']['P_limit']+1.),
                lambda p: p['solve']['u'].update(Q_limit=p['solve']['u']['Q_limit']+1.),
                lambda p: p['solve']['g'].update(full_limit=p['solve']['g']['full_limit']+1.),
                lambda p: p['direction'].update(tangent_limit=p['direction']['tangent_limit']+1.),
                lambda p: p['direction'].update(g_dot_d_upper=0.),
                lambda p: p['direction'].update(gradient_norm=True),
                lambda p: p['permutation']['forward'].update(sha256='0'*64),
                lambda p: p['old_state']['patient_N'].update({next(iter(p['old_state']['patient_N'])): 1}),
                lambda p: p['resources'].update(total_reserved_bytes=1),
                lambda p: p['work'].update(factor_attempts=1),
                lambda p: p['work'].update(triangular_rhs=4*x['field_spec'].channels),
                lambda p: p['geometry'].update(T=float('nan'))]
            for change in changes:
                bad = copy.deepcopy(proof); change(bad)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    validate_tensor_proof(bad, tensor_config=x['tensor_config'], config=x['config'], field_spec=x['field_spec'])
            for key in ('geometry', 'solve', 'direction', 'resources', 'work', 'old_state', 'permutation'):
                bad = copy.deepcopy(proof); bad[key]['extra'] = 0
                with self.subTest(closed=key), self.assertRaises(ValueError):
                    validate_tensor_proof(bad, tensor_config=x['tensor_config'], config=x['config'], field_spec=x['field_spec'])
            cap = replace(x['tensor_config'], max_resident_bytes=x['tensor_config'].external_reserved_bytes)
            bad = copy.deepcopy(proof); bad['tensor_config'] = cap.to_dict()
            ledger = new_ledger()
            with self.assertRaisesRegex(ValueError, 'resource admission'):
                validate_tensor_proof(bad, tensor_config=cap, config=x['config'], field_spec=x['field_spec'], ledger=ledger)
            self.assertEqual(ledger.counts.get('metric_proof_permutation_hash_bytes', 0), 0)
        finally:
            x['engine'].close()

    def test_deadline_and_operations_fail_before_further_metric_work(self):
        work = _work(1)
        with self.assertRaisesRegex(IncompleteFit, 'INCOMPLETE_TENSOR_BUDGET'):
            _cholesky(torch.eye(2, dtype=torch.float64), work)
        self.assertEqual(work.values['factor_returns'], 0)
        x = tensor_fixture('tgdeadline')
        try:
            with self.assertRaises(TimeoutError):
                build_tensor_proposal(x['model'], x['prepared'], **_arguments(x, deadline=time.monotonic()-1))
            self.assertEqual(x['ledger'].counts.get('tensor_metric_operations', 0), 0)
        finally:
            x['engine'].close()


if __name__ == '__main__':
    unittest.main()
