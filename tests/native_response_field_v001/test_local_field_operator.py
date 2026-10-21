"""Independent invented local-field arithmetic; authored, NOT executed here.

NumPy references assemble tiny dense A/Q0 and principal-root frames without
calling the field/optimized production builders. These are computational
contracts, not scientific fits or measured method benefits.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from virtualst.native_response_field_v001.contracts import FieldSpec
from virtualst.native_response_field_v001.operator import (
    effective_blocks, field_raw_blocks, global_field_scale)
from virtualst.native_response_v002.operator import apply_response, adjoint_response


def _graph(n, edges=None):
    if edges is None:
        edges = [(i, (i+1) % n) for i in range(n)] if n > 1 else []
        if n > 2:
            edges.extend([(0, 2), (1, 0)])
    return dict(n_supports=n,
        receiver=torch.tensor([i for i, j in edges], dtype=torch.int64),
        sender=torch.tensor([j for i, j in edges], dtype=torch.int64),
        kernels=torch.tensor([[.43+.04*h, -.21+.03*h, .12-.02*h]
                              for h in range(len(edges))], dtype=torch.float64).reshape(-1, 3))


def _numpy_nuisance(stain, channels):
    n = len(stain)
    raw = np.concatenate((np.broadcast_to(np.eye(channels), (n, channels, channels)),
                          np.broadcast_to(stain[:, None, :], (n, channels, 3))), axis=2).copy()
    norm = np.sqrt(np.sum(raw*raw, axis=(0, 1)))
    return raw/np.where(norm == 0., 1., norm)[None, None, :]


class _Prepared:
    """Explicit invented complete H-only metadata, without original-file access."""
    def __init__(self, cid, patient, n, shift=0.):
        self.case_id = cid
        self.hcase = SimpleNamespace(case_id=cid)
        self.patient_id = patient
        self.n_supports = n
        probability = np.linspace(.12+shift, .72+shift, n)
        self.inventory = torch.tensor(np.column_stack((probability, 1.-probability)), dtype=torch.float64)
        self.graph = _graph(n)
        stain = np.column_stack((np.arange(n)+1.+shift, np.zeros(n), np.arange(n)*.19-shift))
        self.nuisance = torch.tensor(_numpy_nuisance(stain, 3), dtype=torch.float64)
        self.invalid = False
        self.validations = 0

    def validate(self):
        self.validations += 1
        if self.invalid:
            raise ValueError('Invented frozen prepared case invalidated')


def _fixture():
    spec = FieldSpec(6, 3, 2, 2, 3)
    prepared = {'a':_Prepared('a', 'patient1', 2, .00),
                'b':_Prepared('b', 'patient2', 3, .07),
                'c':_Prepared('c', 'patient1', 4, .14)}
    length = spec.morphotypes*spec.channels*spec.global_dim*(1+3*spec.morphotypes)
    S = torch.tensor([[[.23, -.17]], [[-.31, .38]]], dtype=torch.float64)
    U = torch.tensor(np.sin(np.arange(length)*.27+.2)*.23+
                     np.cos(np.arange(length)*.11)*.07, dtype=torch.float64)
    weight = torch.tensor([.17, -.26], dtype=torch.float64)
    bias = torch.tensor(.13, dtype=torch.float64)
    return spec, prepared, S, U, weight, bias


def _numpy_frames(inventory, S, spec):
    result = []
    for c in inventory:
        chart = sum(c[a]*S[a] for a in range(spec.morphotypes))
        gram = np.eye(spec.local_dim)+chart.T@chart
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        inverse_root = (eigenvectors*(1./np.sqrt(eigenvalues))[None, :])@eigenvectors.T
        result.append(np.concatenate((np.eye(spec.local_dim), chart), axis=0)@inverse_root)
    return np.stack(result)


def _numpy_blocks(pc, S, U, weight, bias, spec, *, receiver_frame=False):
    c = pc.inventory.detach().numpy()
    frames = _numpy_frames(c, S, spec)
    m, d, C = spec.channels, spec.global_dim, spec.morphotypes
    split = C*m*d
    own_coeff = U[:split].reshape(C, m, d)
    edge_coeff = U[split:].reshape(C, C, 3, m, d)
    context = 1.+.25*np.tanh(np.sum(c.mean(axis=0)*weight.reshape(C))+np.asarray(bias).reshape(()))
    own_raw = np.stack([sum(c[i, a]*own_coeff[a] for a in range(C)) for i in range(len(c))])
    own = np.stack([own_raw[i]@frames[i] for i in range(len(c))])
    edges = []
    for h, (i, j) in enumerate(zip(pc.graph['receiver'].tolist(), pc.graph['sender'].tolist())):
        block = sum(c[i, a]*c[j, b]*float(pc.graph['kernels'][h, t])*edge_coeff[a, b, t]
                    for a in range(C) for b in range(C) for t in range(3))
        edges.append(context*block@frames[i if receiver_frame else j])
    edge = np.stack(edges) if edges else np.empty((0, m, spec.local_dim))
    return own, edge, frames


def _numpy_dense(own, edge, graph):
    n, m, k = own.shape
    A = np.zeros((n*m, n*k))
    for i in range(n):
        A[i*m:(i+1)*m, i*k:(i+1)*k] += own[i]
    for h, (i, j) in enumerate(zip(graph['receiver'].tolist(), graph['sender'].tolist())):
        A[i*m:(i+1)*m, j*k:(j+1)*k] += edge[h]
    return A


def _numpy_scale(prepared, S, U, weight, bias, patient_N, spec):
    total = 0.
    for cid in sorted(prepared):
        pc = prepared[cid]
        own, edge, _ = _numpy_blocks(pc, S, U, weight, bias, spec)
        A = _numpy_dense(own, edge, pc.graph)
        nuisance = pc.nuisance.detach().numpy().reshape(pc.n_supports*spec.channels, -1)
        Q0 = np.eye(len(nuisance))-nuisance@np.linalg.solve(
            np.eye(nuisance.shape[1])+nuisance.T@nuisance, nuisance.T)
        total += np.sum(A*(Q0@A))/(len(patient_N)*patient_N[pc.patient_id]*spec.local_dim)
    return np.sqrt(total)


class LocalFieldOperatorContracts(unittest.TestCase):
    def test_composite_blocks_dense_forward_adjoint_use_directed_sender_frames(self):
        spec, prepared, S, U, weight, bias = _fixture()
        pc = prepared['b']
        own, edge, frames = field_raw_blocks(pc, S, U, weight, bias, spec=spec)
        expected_own, expected_edge, expected_frames = _numpy_blocks(
            pc, S.numpy(), U.numpy(), weight.numpy(), bias.numpy(), spec)
        np.testing.assert_allclose(frames.detach().numpy(), expected_frames, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(own.detach().numpy(), expected_own, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(edge.detach().numpy(), expected_edge, atol=2e-13, rtol=2e-13)
        _, wrong_receiver, _ = _numpy_blocks(pc, S.numpy(), U.numpy(), weight.numpy(), bias.numpy(),
                                             spec, receiver_frame=True)
        self.assertGreater(float(np.max(np.abs(expected_edge-wrong_receiver))), 1e-5)
        dense = _numpy_dense(expected_own, expected_edge, pc.graph)
        z = np.array([[.2, -.7], [.6, .1], [-.3, .9]])
        v = np.arange(pc.n_supports*spec.channels).reshape(pc.n_supports, spec.channels)*.17-.4
        actual_forward = apply_response(own, edge, pc.graph, torch.tensor(z, dtype=torch.float64))
        actual_adjoint = adjoint_response(own, edge, pc.graph, torch.tensor(v, dtype=torch.float64))
        np.testing.assert_allclose(actual_forward.detach().numpy().reshape(-1), dense@z.reshape(-1),
                                   atol=3e-13, rtol=3e-13)
        np.testing.assert_allclose(actual_adjoint.detach().numpy().reshape(-1), dense.T@v.reshape(-1),
                                   atol=3e-13, rtol=3e-13)
        self.assertGreaterEqual(pc.validations, 1)

    def test_complete_B_unit_matches_independent_principal_root_dense_Q0(self):
        spec, prepared, S, U, weight, bias = _fixture()
        patient_N = {'patient1':6, 'patient2':3}
        actual = global_field_scale(prepared, S, U, weight, bias,
            B_case_ids=('c', 'a', 'b'), patient_N=patient_N, spec=spec)
        expected = _numpy_scale(prepared, S.numpy(), U.numpy(), weight.numpy(), bias.numpy(), patient_N, spec)
        self.assertAlmostEqual(float(actual), float(expected), delta=2e-13)
        self.assertTrue(all(pc.validations >= 1 for pc in prepared.values()))
        # K_LOCAL belongs in the denominator; raw D-width energy is a different unit.
        self.assertGreater(abs(float(actual)-float(expected)*np.sqrt(spec.local_dim/spec.global_dim)), 1e-3)

    def test_all_B_S_U_context_derivatives_match_independent_numpy_central_difference(self):
        spec, prepared, S, U, weight, bias = _fixture()
        patient_N = {'patient1':6, 'patient2':3}
        leaves = [value.clone().requires_grad_() for value in (S, U, weight, bias)]
        actual = global_field_scale(prepared, *leaves,
            B_case_ids=('a', 'b', 'c'), patient_N=patient_N, spec=spec)
        gradients = torch.autograd.grad(actual, leaves)
        base = [value.detach().numpy().copy() for value in leaves]
        step = 2e-6
        for member, gradient in enumerate(gradients):
            expected = np.empty_like(base[member])
            for index in np.ndindex(base[member].shape):
                plus = [value.copy() for value in base]
                minus = [value.copy() for value in base]
                plus[member][index] += step
                minus[member][index] -= step
                expected[index] = (_numpy_scale(prepared, *plus, patient_N, spec)
                                   -_numpy_scale(prepared, *minus, patient_N, spec))/(2*step)
            np.testing.assert_allclose(gradient.detach().numpy(), expected, atol=2e-8, rtol=4e-6)
            self.assertGreater(float(np.max(np.abs(expected))), 1e-6)

    def test_zero_chart_repeated_spectrum_keeps_composite_scale_S_gradient(self):
        spec, prepared, S, U, weight, bias = _fixture()
        charts = torch.zeros_like(S).requires_grad_()
        patient_N = {'patient1':6, 'patient2':3}
        nu = global_field_scale(prepared, charts, U, weight, bias,
            B_case_ids=tuple(prepared), patient_N=patient_N, spec=spec)
        derivative, = torch.autograd.grad(nu, (charts,))
        expected = np.zeros(tuple(charts.shape))
        for index in np.ndindex(expected.shape):
            plus = np.zeros_like(expected)
            minus = np.zeros_like(expected)
            plus[index] = 2e-6
            minus[index] = -2e-6
            expected[index] = (_numpy_scale(prepared, plus, U.numpy(), weight.numpy(), bias.numpy(), patient_N, spec)
                               -_numpy_scale(prepared, minus, U.numpy(), weight.numpy(), bias.numpy(), patient_N, spec))/4e-6
        np.testing.assert_allclose(derivative.numpy(), expected, atol=2e-8, rtol=4e-6)
        self.assertGreater(float(np.max(np.abs(expected))), 1e-6)

    def test_effective_edge_frame_workspace_bound_precedes_sender_indexing(self):
        spec = FieldSpec(4, 4, 2, 1, 1, max_array_bytes=256)
        graph = _graph(3, [(i, j) for i in range(3) for j in range(3) if i != j])
        own = torch.ones((3, 1, 4), dtype=torch.float64)
        edge = torch.ones((6, 1, 4), dtype=torch.float64)
        frames = torch.eye(4, 2, dtype=torch.float64)[None].repeat(3, 1, 1)
        # All supplied tensor payloads fit256B; E*D*K*8 is384B.
        with patch.object(torch.Tensor, 'index_select', side_effect=AssertionError('must reject before gather')):
            with self.assertRaisesRegex(MemoryError, 'sender local-frame gather'):
                effective_blocks(own, edge, frames, graph, spec=spec)

    def test_raw_D_intermediate_bound_precedes_unchanged_contraction(self):
        spec, prepared, S, U, weight, bias = _fixture()
        small = replace(spec, max_array_bytes=1200)
        # Case c has6edges; E*3*m*D*8=1296B while U is1008B.
        with patch('virtualst.native_response_field_v001.operator._raw_blocks',
                   side_effect=AssertionError('must reject before raw contraction')):
            with self.assertRaisesRegex(MemoryError, 'raw coefficient and kernel intermediates'):
                field_raw_blocks(prepared['c'], S, U, weight, bias, spec=small)

    def test_complete_B_roster_and_whole_patient_denominators_are_mandatory(self):
        spec, prepared, S, U, weight, bias = _fixture()
        options = dict(B_case_ids=('a', 'b', 'c'), patient_N={'patient1':6, 'patient2':3}, spec=spec)
        for mapping, ids in (({'a':prepared['a'], 'b':prepared['b']}, ('a', 'b', 'c')),
                             (prepared, ('a', 'b')), (prepared, ('a', 'b', 'b'))):
            with self.assertRaisesRegex(ValueError, 'Complete exact declared B'):
                global_field_scale(mapping, S, U, weight, bias, **dict(options, B_case_ids=ids))
        for denominators in ({'patient1':2, 'patient2':3}, {'patient1':6},
                             {'patient1':6., 'patient2':3}, {'patient1':6, 'patient2':0}):
            with self.assertRaisesRegex(ValueError, 'whole-patient'):
                global_field_scale(prepared, S, U, weight, bias,
                                   **dict(options, patient_N=denominators))
        prepared['c'].n_supports = 2
        with self.assertRaisesRegex(ValueError, 'inventory/support roster'):
            global_field_scale(prepared, S, U, weight, bias, **options)

    def test_case_validation_identity_and_fixed_nuisance_are_enforced(self):
        spec, prepared, S, U, weight, bias = _fixture()
        options = dict(B_case_ids=tuple(prepared), patient_N={'patient1':6, 'patient2':3}, spec=spec)
        prepared['b'].invalid = True
        with self.assertRaisesRegex(ValueError, 'invalidated'):
            global_field_scale(prepared, S, U, weight, bias, **options)
        prepared['b'].invalid = False
        prepared['b'].hcase.case_id = 'wrong'
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            global_field_scale(prepared, S, U, weight, bias, **options)
        prepared['b'].hcase.case_id = 'b'
        prepared['b'].nuisance.requires_grad_()
        with self.assertRaisesRegex(ValueError, 'nuisance must be fixed'):
            global_field_scale(prepared, S, U, weight, bias, **options)

    def test_zero_and_below_threshold_field_energy_reject_without_clamp(self):
        spec, prepared, S, U, weight, bias = _fixture()
        for coefficients in (torch.zeros_like(U), U*1e-20):
            with self.assertRaisesRegex(FloatingPointError, 'energy below'):
                global_field_scale(prepared, S, coefficients, weight, bias,
                    B_case_ids=tuple(prepared), patient_N={'patient1':6, 'patient2':3}, spec=spec)

    def test_empty_edges_remain_finite_and_duplicate_or_self_edges_reject(self):
        spec, prepared, S, U, weight, bias = _fixture()
        pc = prepared['a']
        pc.graph = _graph(pc.n_supports, [])
        own, edge, _ = field_raw_blocks(pc, S, U, weight, bias, spec=spec)
        self.assertEqual(tuple(edge.shape), (0, spec.channels, spec.local_dim))
        expected, _, _ = _numpy_blocks(pc, S.numpy(), U.numpy(), weight.numpy(), bias.numpy(), spec)
        np.testing.assert_allclose(own.detach().numpy(), expected, atol=2e-13, rtol=2e-13)
        for edges in (((0, 1), (0, 1)), ((0, 0),)):
            pc.graph = _graph(pc.n_supports, list(edges))
            with self.assertRaisesRegex(ValueError, 'Duplicate|self-free'):
                field_raw_blocks(pc, S, U, weight, bias, spec=spec)


if __name__ == '__main__':
    unittest.main()
