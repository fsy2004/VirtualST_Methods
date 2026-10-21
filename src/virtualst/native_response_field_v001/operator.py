"""Local molecular-frame response blocks and the complete declared B unit.

The inverse coordinates have width K. Raw response coefficients have width D,
and each directed edge is composed with its SENDER'S D-by-K frame. No dense
whole-case response or nD inverse is constructed here. This component supplies
neither a solver, a learner nor a deployment/state contract.
"""
from __future__ import annotations

import torch

from .atlas import local_frames
from .contracts import FieldSpec, bounded, cpu64
from virtualst.native_response_optimized_v001.operator import (
    _graph as _original_graph,
    raw_blocks as _raw_blocks,
    reference_energy as _reference_energy,
)


def _spec(spec):
    if type(spec) is not FieldSpec:
        raise TypeError('Owned FieldSpec required')


def _graph_size(graph, n, spec):
    """Shape/bound preflight precedes graph validation and every edge gather."""
    if (type(graph) is not dict or type(graph.get('n_supports')) is not int
            or graph['n_supports'] != n):
        raise ValueError('Complete original field graph required')
    receiver, sender = graph.get('receiver'), graph.get('sender')
    if (any(type(value) is not torch.Tensor or value.dtype != torch.int64
            or value.device.type != 'cpu' or value.ndim != 1
            or value.requires_grad for value in (receiver, sender))
            or receiver.shape != sender.shape):
        raise ValueError('Fixed equally-sized CPU int64 field graph indices required')
    e = sender.numel()
    bounded((e,), spec, 'edge index validation', itemsize=8)
    bounded((e, 3), spec, 'fixed graph kernels')
    return e


def _composition_bounds(n, e, spec):
    m, d, k = spec.channels, spec.global_dim, spec.local_dim
    for shape, name in (
            ((n, m, d), 'raw self response'),
            ((e, m, d), 'raw edge response'),
            ((n, d, k), 'local molecular frames'),
            ((n, m, k), 'effective self response'),
            ((e, m, k), 'effective edge response'),
            ((e, d, k), 'sender local-frame gather')):
        bounded(shape, spec, name)


def _raw_bounds(n, e, spec):
    """Bounds the intermediates of the UNCHANGED staged raw contraction."""
    c, m, d = spec.morphotypes, spec.channels, spec.global_dim
    length = c*m*d+c*c*3*m*d
    for shape, name in (
            ((n, c), 'complete frozen inventory'),
            ((length,), 'D-coordinate coefficient vector'),
            ((c,), 'context weight'),
            ((e, c), 'receiver/sender inventory gather'),
            ((e, c, c), 'crossed inventory pairs'),
            ((e, 3, m, d), 'raw coefficient and kernel intermediates')):
        bounded(shape, spec, name)
    _composition_bounds(n, e, spec)


def _energy_bounds(n, e, spec):
    """Known sparse reference-energy workspaces, not an aggregate RSS claim."""
    m, k = spec.channels, spec.local_dim
    q = m+3
    for shape, name in (
            ((n, m, q), 'complete fixed nuisance'),
            ((q, q), 'reference Schur and Cholesky factor'),
            ((e, m, q), 'receiver nuisance gather'),
            ((e, q, k), 'reference edge sender messages'),
            ((n, q, k), 'reference sender table'),
            ((q, n*k), 'reference RHS and solution')):
        bounded(shape, spec, name)


def effective_blocks(self_raw, edge_raw, frames, graph, *, spec):
    """Return Bself_i F_i and Bedge_(i<-j) F_j, preserving all derivatives.

This composition accepts structurally valid finite frame tensors. The chart
and orthonormal-frame admission is supplied by ``local_frames`` in the complete
field route. In particular, a receiver frame is never substituted on an edge.
All input/output payloads and the E-by-D-by-K gather are bounded BEFORE that
gather or either effective-block multiplication is allocated.
"""
    _spec(spec)
    if (type(self_raw) is not torch.Tensor or self_raw.ndim != 3
            or self_raw.shape[0] < 1):
        raise ValueError('Complete raw self response[N,m,D] required')
    n = self_raw.shape[0]
    e = _graph_size(graph, n, spec)
    _composition_bounds(n, e, spec)
    cpu64(self_raw, (n, spec.channels, spec.global_dim), 'raw self response')
    cpu64(edge_raw, (e, spec.channels, spec.global_dim), 'raw edge response')
    cpu64(frames, (n, spec.global_dim, spec.local_dim), 'local molecular frames')
    _, sender = _original_graph(graph, n)
    sender_frames = frames.index_select(0, sender)
    own = torch.bmm(self_raw, frames)
    edge = torch.bmm(edge_raw, sender_frames)
    if not (bool(torch.isfinite(own.detach()).all())
            and bool(torch.isfinite(edge.detach()).all())):
        raise FloatingPointError('Nonfinite composite field response')
    return own, edge


def _prepared_shape(pc, spec):
    if not callable(getattr(pc, 'validate', None)):
        raise ValueError('Validated complete prepared field case required')
    pc.validate()
    n = getattr(pc, 'n_supports', None)
    if type(n) is not int or n < 1:
        raise ValueError('Positive original full-case support count required')
    inventory = getattr(pc, 'inventory', None)
    if (type(inventory) is not torch.Tensor or inventory.ndim != 2
            or tuple(inventory.shape) != (n, spec.morphotypes)):
        raise ValueError('Complete original frozen inventory/support roster required')
    if inventory.requires_grad:
        raise ValueError('Field inventory must be fixed detached H-only state')
    return n


def field_raw_blocks(pc, S, U, context_weight, context_bias, *, spec):
    """Compose the genuine D-width raw response with H-only local frames.

The original coefficient/signed-kernel/context recipe is reused unchanged;
only its coordinate width is D and its resulting blocks are composed with F.
Returns ``(effective_self, effective_edge, frames)``. W is absent by definition.
"""
    _spec(spec)
    n = _prepared_shape(pc, spec)
    e = _graph_size(pc.graph, n, spec)
    _raw_bounds(n, e, spec)
    frames = local_frames(pc.inventory, S, spec=spec)
    own_raw, edge_raw = _raw_blocks(pc.inventory, pc.graph, U,
        context_weight, context_bias, m=spec.channels, k=spec.global_dim)
    own, edge = effective_blocks(own_raw, edge_raw, frames, pc.graph, spec=spec)
    return own, edge, frames


def global_field_scale(prepared, S, U, context_weight, context_bias, *,
                       B_case_ids, patient_N, spec):
    """sqrt(sum_B tr(Araw' Q0 Araw)/(P*N_patient*K_LOCAL)).

The explicit case roster must equal the complete supplied mapping. Patient
denominators must equal the sum of full original support counts across ALL
declared B cases, including multiple cases from one patient. Each case is
validated before any response is evaluated. S/U/context remain differentiable
through every B case; no case-local scale, clamp, detach or retry is used.
The caller owns the authority declaring which cases constitute complete B.
"""
    _spec(spec)
    if type(B_case_ids) not in (tuple, list):
        raise ValueError('Explicit complete declared B case sequence required')
    ids = tuple(B_case_ids)
    if (not ids or any(type(cid) is not str or not cid or len(cid) > 512 for cid in ids)
            or len(set(ids)) != len(ids) or type(prepared) is not dict
            or set(prepared) != set(ids)):
        raise ValueError('Complete exact declared B prepared-case mapping required')
    if type(patient_N) is not dict or not patient_N:
        raise ValueError('Complete whole-patient support denominators required')
    actual = {}
    for cid in sorted(ids):
        pc = prepared[cid]
        n = _prepared_shape(pc, spec)
        if (getattr(pc, 'case_id', None) != cid
                or getattr(getattr(pc, 'hcase', None), 'case_id', None) != cid):
            raise ValueError('Original prepared-B case identity mismatch')
        patient = getattr(pc, 'patient_id', None)
        if type(patient) is not str or not patient or len(patient) > 512:
            raise ValueError('Conservative original B patient identity required')
        actual[patient] = actual.get(patient, 0)+n
        e = _graph_size(pc.graph, n, spec)
        _raw_bounds(n, e, spec)
        _energy_bounds(n, e, spec)
        cpu64(pc.nuisance, (n, spec.channels, spec.channels+3), 'fixed complete nuisance')
        if pc.nuisance.requires_grad:
            raise ValueError('Reference nuisance must be fixed detached H-only state')
        _original_graph(pc.graph, n)
    if (set(patient_N) != set(actual)
            or any(type(value) is not int or value < 1 for value in patient_N.values())
            or patient_N != actual):
        raise ValueError('Complete original whole-patient support denominators required')
    total = None
    p = len(patient_N)
    for cid in sorted(ids):
        pc = prepared[cid]
        own, edge, _ = field_raw_blocks(pc, S, U, context_weight, context_bias, spec=spec)
        # The original sparse sender-table energy sees the EFFECTIVE K blocks.
        # It never evaluates the D-width raw blocks as the inverse operator.
        energy = _reference_energy(own, edge, pc.graph, pc.nuisance)
        term = energy/(p*patient_N[pc.patient_id]*spec.local_dim)
        total = term if total is None else total+term
    if not bool(torch.isfinite(total.detach())) or float(total.detach()) < 1e-16:
        raise FloatingPointError('B-global field energy below nu>=1e-8; no clamp or retry')
    nu = torch.sqrt(total)
    if not bool(torch.isfinite(nu.detach())) or float(nu.detach()) < 1e-8:
        raise FloatingPointError('Invalid B-global field response unit')
    return nu
