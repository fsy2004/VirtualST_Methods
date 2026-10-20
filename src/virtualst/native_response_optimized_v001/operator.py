"""Owned complete-case response geometry, reference units and finite projections.

The reference trace uses an N*q*K sender table and a q-square Schur factor;
no dense (N*m)-square precision or (N*m)-by-(N*K) response is assembled.
All admitted edges identify distinct off-diagonal blocks before any squaring.
"""
from __future__ import annotations

import math
import torch

from .contracts import stable_id, tensor_record
from virtualst.native_response_v002.operator import response_blocks


def _cpu64(value, name):
    if (type(value) not in (torch.Tensor,torch.nn.Parameter) or value.dtype != torch.float64
            or value.device.type != 'cpu' or not bool(torch.isfinite(value.detach()).all())):
        raise ValueError('Finite CPU64 '+name+' required')
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError('Positive integer '+name+' required')
    return value


def _graph(graph, n):
    if type(graph) is not dict or graph.get('n_supports') != n or type(graph.get('n_supports')) is not int:
        raise ValueError('Complete original support graph required')
    receiver, sender = graph.get('receiver'), graph.get('sender')
    if any(type(v) is not torch.Tensor or v.dtype != torch.int64 or v.device.type != 'cpu'
           or v.ndim != 1 or v.requires_grad for v in (receiver, sender)) or receiver.shape != sender.shape:
        raise ValueError('Fixed equally-sized CPU int64 graph indices required')
    if receiver.numel():
        if (bool((receiver < 0).any()) or bool((receiver >= n).any())
                or bool((sender < 0).any()) or bool((sender >= n).any())
                or bool((receiver == sender).any())):
            raise ValueError('Unique self-free full-roster edges required')
        # Python pairs avoid integer n*n encoding overflow; this is charged
        # O(E) validation, not an O(1) graph guard.
        pairs = list(zip(receiver.tolist(), sender.tolist()))
        if len(set(pairs)) != len(pairs):
            raise ValueError('Duplicate receiver/sender blocks must be combined before squaring')
    kernels = _cpu64(graph.get('kernels'), 'three graph kernels')
    if tuple(kernels.shape) != (receiver.numel(), 3) or kernels.requires_grad:
        raise ValueError('Fixed three-kernel edge inventory required')
    return receiver, sender


def normalize_nuisance(stain, m):
    """Normalize each channel-constant/stain column on the COMPLETE case.

Scaled sums of squares avoid overflow/underflow in the norm itself. Exact zero
columns remain exact zero, including an all-zero stain channel.
    """
    _positive_int(m, 'response channels'); _cpu64(stain, 'fixed stain')
    if stain.ndim != 2 or stain.shape[0] < 1 or stain.shape[1] != 3 or stain.requires_grad:
        raise ValueError('Detached whole-case stain[N,3] required')
    n = stain.shape[0]
    raw = torch.cat((torch.eye(m, dtype=torch.float64)[None].expand(n, -1, -1),
                     stain[:, None, :].expand(-1, m, -1)), dim=2)
    maximum = raw.abs().amax(dim=(0, 1))
    nonzero = maximum != 0
    divisor = torch.where(nonzero, maximum, torch.ones_like(maximum))
    scaled = raw / divisor[None, None, :]
    norm = torch.sqrt(scaled.square().sum(dim=(0, 1)))
    norm = torch.where(nonzero, norm, torch.ones_like(norm))
    result = scaled / norm[None, None, :]
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('Unresolved normalized nuisance arithmetic')
    return result.contiguous()


def build_graph(centers_pitch, components, *, radius, max_edges, max_candidates):
    """Original-order directed radius graph; offsets are radius-normalized xy."""
    _cpu64(centers_pitch, 'global pitch centers')
    if centers_pitch.ndim != 2 or centers_pitch.shape[0] < 1 or centers_pitch.shape[1] != 2 or centers_pitch.requires_grad:
        raise ValueError('Detached complete global centers[N,2] required')
    if type(radius) not in (int, float) or not math.isfinite(radius) or radius <= 0:
        raise ValueError('Finite positive radius required')
    _positive_int(max_edges, 'edge cap'); _positive_int(max_candidates, 'candidate cap')
    n = centers_pitch.shape[0]
    if type(components) is torch.Tensor:
        if (components.dtype!=torch.int64 or components.device.type!='cpu'
                or components.shape!=(n,) or bool((components<0).any())):
            raise ValueError('Complete CPUint64 nonnegative component axis required')
        components=tuple(str(v) for v in components.tolist())
    if (type(components) not in (tuple, list) or len(components) != n
            or any(type(v) is not str or not v or len(v) > 512 for v in components)):
        raise ValueError('One bounded declared component per original support required')
    normalized = centers_pitch / float(radius)
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError('Center/radius ratios exceed CPU64 domain')
    values = normalized.tolist(); bins = {}; keys = []
    for i, (x, y) in enumerate(values):
        key = (components[i], math.floor(x), math.floor(y)); keys.append(key)
        bins.setdefault(key, []).append(i)
    receiver, sender, kernels = [], [], []; candidates = 0
    for i, (x, y) in enumerate(values):
        component, bx, by = keys[i]; neighbors = []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for j in bins.get((component, bx+ox, by+oy), ()):
                    if j == i: continue
                    candidates += 1
                    if candidates > max_candidates:
                        raise ValueError('Full-case graph candidate cap exceeded')
                    dx, dy = values[j][0]-x, values[j][1]-y
                    distance = math.hypot(dx, dy)
                    if distance <= 1.:
                        neighbors.append((j, math.exp(-distance*distance), dx, dy))
        neighbors.sort(key=lambda row: row[0])
        denominator = math.fsum(row[1] for row in neighbors)
        if len(sender)+len(neighbors) > max_edges:
            raise ValueError('Full-case graph edge cap exceeded')
        for j, weight, dx, dy in neighbors:
            weight /= denominator
            receiver.append(i); sender.append(j); kernels.append((weight, weight*dx, weight*dy))
    result = dict(n_supports=n, receiver=torch.tensor(receiver, dtype=torch.int64),
                  sender=torch.tensor(sender, dtype=torch.int64),
                  kernels=torch.tensor(kernels, dtype=torch.float64).reshape(-1, 3))
    result['identity'] = stable_id(dict(recipe='owned_original_radius_three_kernels_v001',
        centers=tensor_record(centers_pitch), components=list(components), radius=radius,
        max_edges=max_edges, max_candidates=max_candidates,
        receiver=tensor_record(result['receiver']), sender=tensor_record(result['sender']),
        kernels=tensor_record(result['kernels'])))
    result['costs'] = dict(candidate_distance_checks=candidates, graph_edges=len(sender),
        graph_rows=n, graph_tensor_bytes=8*(2*len(sender)+3*len(sender)),
        units='declared_image_pitch_no_measured_contact_claim')
    return result


def raw_blocks(inventory, graph, U, context_weight, context_bias, *, m, k):
    """Signed self/edge contractions from ONE flattened coefficient sphere.

Sphere admissibility belongs to the model; accepting a finite nonunit U here
also exposes the positive-global-scale identity to independent numeric checks.
    """
    _cpu64(inventory, 'frozen inventory'); _cpu64(U, 'raw coefficients')
    _cpu64(context_weight, 'context weight'); _cpu64(context_bias, 'context bias')
    _positive_int(m, 'channels'); _positive_int(k, 'coordinates')
    if inventory.ndim != 2 or inventory.shape[0] < 1 or inventory.shape[1] < 1:
        raise ValueError('Complete inventory[N,C] required')
    n, c = inventory.shape; _graph(graph, n)
    own_size = c*m*k; total = own_size+c*c*3*m*k
    if U.ndim != 1 or U.numel() != total:
        raise ValueError('Exact concatenated self and edge coefficient vector required')
    if context_weight.shape not in ((c,), (1, c)) or context_bias.shape not in ((), (1,)):
        raise ValueError('One C-vector context weight and scalar bias required')
    scale = 1.+.25*torch.tanh((inventory.mean(0)*context_weight.reshape(c)).sum()+context_bias.reshape(()))
    own = U[:own_size].reshape(c, m, k)
    edge = U[own_size:].reshape(c, c, 3, m, k)
    return response_blocks(inventory, graph, own, edge, scale)


def reference_energy(self_blocks, edge_blocks, graph, nuisance):
    """Exact sparse-block trace(A' Q0 A) with explicit finite-domain checks.

Q0=I-N(I+N'N)^-1N'. N has zero or unit columns, hence Q0 >=
I/(q+1). A failed cancellation/eigenbound check is an incomplete numerical
state, including tiny negative results; there is no clamp or fallback metric.
    """
    _cpu64(self_blocks, 'self blocks'); _cpu64(edge_blocks, 'edge blocks')
    _cpu64(nuisance, 'normalized nuisance')
    if self_blocks.ndim != 3 or min(self_blocks.shape) < 1:
        raise ValueError('Complete self blocks[N,m,K] required')
    n, m, k = self_blocks.shape; receiver, sender = _graph(graph, n)
    q = m+3
    if edge_blocks.shape != (receiver.numel(), m, k) or nuisance.shape != (n, m, q):
        raise ValueError('Exact full-case response/nuisance dimensions required')
    norms = nuisance.detach().square().sum(dim=(0, 1))
    if not bool(((norms == 0) | ((norms-1.).abs() <= 2e-10)).all()):
        raise ValueError('Nuisance columns must be normalized on the complete case')
    design = nuisance.reshape(n*m, q)
    schur = torch.eye(q, dtype=torch.float64)+design.T@design
    factor = torch.linalg.cholesky(schur)
    sender_table = torch.einsum('nmq,nmk->nqk', nuisance, self_blocks)
    messages = torch.einsum('emq,emk->eqk', nuisance.index_select(0, receiver), edge_blocks)
    sender_table = sender_table.index_add(0, sender, messages)
    rhs = sender_table.permute(1, 0, 2).reshape(q, n*k)
    solution = torch.cholesky_solve(rhs, factor)
    raw = self_blocks.square().sum()+edge_blocks.square().sum()
    correction = (rhs*solution).sum()
    energy = raw-correction
    if not all(bool(torch.isfinite(v.detach())) for v in (raw, correction, energy)):
        raise FloatingPointError('Nonfinite sparse profiled energy')
    magnitude = float(raw.detach()); removed = float(correction.detach()); value = float(energy.detach())
    tolerance = torch.finfo(torch.float64).eps*128.*(q+1)*max(magnitude, abs(removed))
    if magnitude == 0.:
        if bool((self_blocks.detach() != 0).any()) or bool((edge_blocks.detach() != 0).any()):
            raise FloatingPointError('Unresolved underflow in nonzero response energy')
        if value != 0.: raise FloatingPointError('Zero response energy mismatch')
    elif (value <= 0. or removed < -tolerance or value > magnitude+tolerance
            or value < magnitude/(q+1)-tolerance):
        raise FloatingPointError('Profiled energy cancellation/eigenvalue bound unresolved')
    return energy


def global_scale(prepared, U, context_weight, context_bias, *, patient_N, k):
    """B-global reference unit with ALL case paths left differentiable."""
    _positive_int(k, 'coordinates')
    if type(prepared) is not dict or not prepared or type(patient_N) is not dict or not patient_N:
        raise ValueError('Complete prepared-B mapping and patient support totals required')
    actual = {}
    for cid, pc in prepared.items():
        if type(cid) is not str or pc.hcase.case_id != cid:
            raise ValueError('Original prepared-B case identity mismatch')
        patient = pc.patient_id
        if type(patient) is not str or not patient:
            raise ValueError('Conservative original patient group required')
        n = pc.inventory.shape[0]
        actual[patient] = actual.get(patient, 0)+n
    if set(actual) != set(patient_N) or any(type(v) is not int or v < 1 for v in patient_N.values()) or actual != patient_N:
        raise ValueError('Complete original patient support denominators required')
    total = U.sum()*0.
    for cid in sorted(prepared):
        pc = prepared[cid]; m = pc.nuisance.shape[1]
        own, edge = raw_blocks(pc.inventory, pc.graph, U, context_weight, context_bias, m=m, k=k)
        total = total+reference_energy(own, edge, pc.graph, pc.nuisance)/(len(patient_N)*patient_N[pc.patient_id]*k)
    if not bool(torch.isfinite(total.detach())) or float(total.detach()) < 1e-16:
        raise FloatingPointError('B-global energy below admitted nu>=1e-8; no clamp or retry')
    result = torch.sqrt(total)
    if not bool(torch.isfinite(result.detach())) or float(result.detach()) < 1e-8:
        raise FloatingPointError('Invalid B-global response unit')
    return result


def project_frame(V, grad, lr):
    """One plain tangent step and reduced QR with positive R diagonal."""
    _cpu64(V, 'molecular frame'); _cpu64(grad, 'frame gradient')
    if V.ndim != 2 or V.shape[0] < V.shape[1] or V.shape[1] < 1 or grad.shape != V.shape:
        raise ValueError('Matching tall frame/gradient required')
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Finite positive frame step required')
    identity = torch.eye(V.shape[1], dtype=torch.float64)
    if not torch.allclose(V.detach().T@V.detach(), identity, atol=1e-8, rtol=1e-8):
        raise ValueError('Original frame must be orthonormal')
    cross = V.T@grad
    tangent = grad-V@((cross+cross.T)/2.)
    trial = V-float(lr)*tangent
    if not bool(torch.isfinite(trial.detach()).all()): raise FloatingPointError('Nonfinite frame trial')
    Q, R = torch.linalg.qr(trial, mode='reduced'); diagonal = torch.diagonal(R)
    scale = float(diagonal.detach().abs().max())
    if not bool(torch.isfinite(diagonal.detach()).all()) or bool((diagonal.detach().abs() <= torch.finfo(V.dtype).eps*max(V.shape)*scale).any()):
        raise FloatingPointError('Rank-deficient QR trial')
    Q = Q*torch.where(diagonal >= 0, torch.ones_like(diagonal), -torch.ones_like(diagonal))[None, :]
    if not torch.allclose(Q.detach().T@Q.detach(), identity, atol=1e-10, rtol=1e-10):
        raise FloatingPointError('Finite QR frame failed orthonormality')
    return Q


def project_sphere(U, grad, lr):
    """One plain Euclidean-sphere tangent step, without Adam moments."""
    _cpu64(U, 'coefficient sphere'); _cpu64(grad, 'sphere gradient')
    if U.ndim != 1 or U.numel() < 1 or grad.shape != U.shape:
        raise ValueError('Matching flattened sphere/gradient required')
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Finite positive sphere step required')
    if abs(float(U.detach().square().sum())-1.) > 1e-8:
        raise ValueError('Original coefficient vector must lie on the unit sphere')
    trial = U-float(lr)*(grad-U*(U*grad).sum())
    if not bool(torch.isfinite(trial.detach()).all()): raise FloatingPointError('Nonfinite sphere trial')
    scale = trial.abs().max()
    if float(scale.detach()) == 0.: raise FloatingPointError('Zero sphere trial')
    scaled = trial/scale; norm = scaled.square().sum().sqrt()
    result = scaled/norm
    if not bool(torch.isfinite(result.detach()).all()) or abs(float(result.detach().square().sum())-1.) > 1e-10:
        raise FloatingPointError('Finite sphere normalization failed')
    return result
