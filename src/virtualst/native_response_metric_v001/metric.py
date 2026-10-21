"""Detached old-state response geometry; no targets or image forward are used.

The arithmetic metric is the stored positive-diagonal scalar Cholesky factor
times its transpose. Admission covers known payload plus a REQUIRED caller
reservation for opaque inherited/native/engine/allocator resources. It is not
a proof of RSS or of the native autograd peak. No p-by-p object is formed.
"""
import math
from hashlib import sha256
import struct
import time

import torch

from .contracts import MetricConfig
from virtualst.native_response_field_v001.atlas import local_frames
from virtualst.native_response_field_v001.contracts import FieldSpec, cpu64
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, IncompleteFit, check_deadline, stable_id, tensor_record)
from virtualst.native_response_optimized_v001.preparation import PreparedCase


SCHEMA = 'virtualst.metric.proof.v001'
PERMUTATION = 'feature_channel_D_TO_channel_feature_D_v001'
QUALIFICATIONS = [
    'RAW_RESPONSE_GEOMETRY_NOT_NATIVE_HESSIAN_OR_FISHER',
    'U_ONLY_FIRST_ORDER_ON_SMOOTH_STABLE_FINITE_TRACE_AND_ACTIVE_SET',
    'ZERO_RHS_FIRST_ORDER_CONVENTION_DETACHED_STOPPING_AND_RELU_KINKS',
    'NO_COMBINED_JOINT_OR_FINITE_STEP_DESCENT_GUARANTEE',
    'KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION_NOT_RSS_CERTIFICATE',
    'OPAQUE_NATIVE_GRAPH_FRAME_EIGH_BLAS_ENGINE_BANK_ALLOCATOR_CALLER_RESERVED',
    'MAX_OPERATIONS_BOUNDS_NEW_EXPLICIT_METRIC_ARITHMETIC_ONLY',
    'INHERITED_NU_FRAME_GUARD_HASH_WORK_SEPARATELY_COUNTED_NOT_FLOP_CERTIFIED',
]
_RESOURCE_KEYS = {
    'meaning', 'known_model_bytes', 'known_prepared_bytes', 'live_gradient_bytes',
    'upcoming_gradient_bytes', 'adam_and_snapshot_bytes', 'manifold_proposal_bytes',
    'inherited_workspace_bytes', 'metric_workspace_bytes', 'metadata_bytes',
    'hash_copy_bytes', 'external_reserved_bytes', 'total_reserved_bytes',
    'max_array_payload_bytes', 'array_limit_bytes', 'operation_bound',
    'cases', 'supports', 'edges', 'opaque_reservation_is_caller_declared',
}
_WORK_KEYS = {
    'operations', 'operation_bound', 'elapsed_seconds', 'hash_bytes',
    'inherited_guard_payload_upper_bytes', 'charts', 'context_evaluations',
    'graph_blocks', 'gram_scalar_updates', 'factor_attempts', 'factor_returns',
    'triangular_rhs', 'triangular_solves', 'residual_products',
    'old_nu_prepasses', 'retraction_attempts', 'retraction_returns',
}


class _ArithmeticError(FloatingPointError):
    pass


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise _ArithmeticError('Nonfinite metric '+name)
    return value


def _number(value, name, *, nonnegative=False, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite metric proof '+name+' required')
    if (nonnegative and value < 0) or (positive and value <= 0):
        raise ValueError('Metric proof '+name+' outside domain')
    return value


def _closed(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError('Closed metric proof '+name+' required')


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Integer metric proof '+name+' required')
    return value


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Canonical SHA256 metric identity required')


def _record(value, shape, *, dtype='float64'):
    _closed(value, {'dtype', 'shape', 'sha256'}, 'tensor record')
    if (value['dtype'] != dtype or type(value['shape']) is not list or value['shape'] != list(shape)
            or any(type(v) is not int for v in value['shape'])):
        raise ValueError('Metric proof tensor shape/dtype mismatch')
    _sha(value['sha256'])


def _dimensions(spec):
    c, d, k, m = spec.morphotypes, spec.global_dim, spec.local_dim, spec.channels
    features = c+3*c*c
    return dict(C=c, D=d, K=k, m=m, L=features, t=d*features, p=m*d*features)


class _Work:
    def __init__(self, ledger, deadline, bound):
        self.ledger, self.deadline, self.started = ledger, deadline, time.monotonic()
        self.values = {key: 0 for key in _WORK_KEYS}
        self.values['operation_bound'] = bound

    def add(self, key, count=1, operations=0):
        check_deadline(self.deadline)
        self.values[key] += count
        self.values['operations'] += operations
        self.ledger.add('metric_'+key, count)
        if operations:
            self.ledger.add('metric_operations', operations)
        if self.values['operations'] > self.values['operation_bound']:
            raise IncompleteFit('INCOMPLETE_METRIC_BUDGET', self.snapshot())

    def snapshot(self):
        result = dict(self.values)
        result['elapsed_seconds'] = time.monotonic()-self.started
        return result


def _dot(values_a, values_b, work=None, *, residual=False):
    """Fixed-order fsum of scalar binary64 products, without vector temporary."""
    n = len(values_a)
    if len(values_b) != n:
        raise ValueError('Metric dot dimensions differ')
    if work is not None:
        work.add('residual_products' if residual else 'operations', n if residual else 0,
                 operations=2*n)
    return _finite(math.fsum(_finite(float(values_a[i])*float(values_b[i]), 'dot product')
                             for i in range(n)), 'dot sum')


def _norm(values, work=None):
    """Scaled Euclidean norm, including the exact zero case."""
    if work is not None:
        work.add('operations', 0, operations=4*len(values)+4)
    maximum = max((abs(float(v)) for v in values), default=0.)
    _finite(maximum, 'norm scale')
    if maximum == 0:
        return 0.
    return _finite(maximum*math.sqrt(math.fsum((float(v)/maximum)**2 for v in values)), 'norm')


def _flat(tensor):
    return tensor.reshape(-1)


def _outward_dot(a, b, work):
    """Interval encloses the exact real dot of the stored binary64 vectors.

    Each rounded product and addition receives one nextafter in each
    direction. This includes subnormals; any overflow is rejected.
    """
    lo = hi = 0.
    work.add('operations', 0, operations=8*a.numel())
    for i in range(a.numel()):
        product = _finite(float(a[i])*float(b[i]), 'outward product')
        lower = math.nextafter(product, -math.inf)
        upper = math.nextafter(product, math.inf)
        lo = math.nextafter(_finite(lo+lower, 'outward lower sum'), -math.inf)
        hi = math.nextafter(_finite(hi+upper, 'outward upper sum'), math.inf)
    return _finite(lo, 'dot lower bound'), _finite(hi, 'dot upper bound')


def _tensor_bytes(value):
    if type(value) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError('Known tensor payload required')
    return value.numel()*value.element_size()


def preflight_metric_resources(model, prepared, *, metric_config, config, limits,
                               ledger, deadline):
    """Shape/size-only admission BEFORE snapshots, hashes and native backward.

    Repeated admissions are intentional; each anticipates full gradients,
    Adam slots and rollback, even when these do not exist yet. No tensor clone,
    preparation state_dict, value hash or numerical guard runs before admission.
    The supplied external reservation must bound caller-owned opaque resources.
    """
    if (type(model) is not FieldResidualPredictor or type(metric_config) is not MetricConfig
            or type(config) is not FitConfig or type(limits) is not Limits or type(ledger) is not Ledger):
        raise TypeError('Owned native metric resource contracts required')
    check_deadline(deadline)
    ledger.add('metric_resource_preflight_attempts')
    spec = model.field_spec
    if type(spec) is not FieldSpec or config.to_dict() != model.config.to_dict():
        raise ValueError('Exact original field/fit resource contract required')
    if limits.to_dict() != model._engine.limits.to_dict() or spec.max_array_bytes != limits.max_array_bytes:
        raise ValueError('Original admitted metric array/execution limits changed')
    dims = _dimensions(spec)
    c, d, k, m, f, t, p = (dims[x] for x in ('C', 'D', 'K', 'm', 'L', 't', 'p'))
    ids = model.prep.B_case_ids
    if type(prepared) is not dict or not ids or set(prepared) != set(ids):
        raise ValueError('Complete exact original B mapping required')
    model_bytes = grads = trainable = euclidean = 0
    largest = 8*t*t
    for name, parameter in model.named_parameters():
        size = _tensor_bytes(parameter)
        model_bytes += size
        largest = max(largest, size)
        if parameter.requires_grad:
            trainable += size
            if name not in ('U', 'W', 'S') and not name.startswith('baseline.'):
                euclidean += size
        if parameter.grad is not None:
            size = _tensor_bytes(parameter.grad)
            grads += size
            largest = max(largest, size)
    for value in model.buffers():
        size = _tensor_bytes(value)
        model_bytes += size
        largest = max(largest, size)
    prepared_bytes = 0
    for value in model.prep._state.values():
        size = _tensor_bytes(value);prepared_bytes += size;largest = max(largest,size)
    n_total = e_total = max_n = max_e = 0
    patient_N = {}
    for cid in ids:
        pc = prepared[cid]
        if type(pc) is not PreparedCase or pc.case_id != cid or type(pc.n_supports) is not int:
            raise TypeError('Owned full-roster PreparedCase required')
        n = pc.n_supports
        graph = pc.graph
        if (n < 1 or n > limits.max_supports or type(graph) is not dict
                or type(graph.get('n_supports')) is not int or graph['n_supports'] != n):
            raise ValueError('Bounded full original B support roster required')
        sender, receiver = graph.get('sender'), graph.get('receiver')
        if (type(sender) is not torch.Tensor or type(receiver) is not torch.Tensor
                or sender.ndim != 1 or receiver.shape != sender.shape):
            raise ValueError('Original graph index shapes required')
        e = sender.numel()
        if e > limits.max_edges:
            raise IncompleteFit('INCOMPLETE_METRIC_BUDGET', dict(edges=e))
        n_total += n; e_total += e; max_n = max(max_n, n); max_e = max(max_e, e)
        patient_N[pc.patient_id] = patient_N.get(pc.patient_id, 0)+n
        for key in ('fixed', 'inventory', 'stain', 'summary', 'nuisance'):
            size = _tensor_bytes(getattr(pc, key)); prepared_bytes += size; largest = max(largest, size)
        for value in graph.values():
            if type(value) is torch.Tensor:
                size = _tensor_bytes(value); prepared_bytes += size; largest = max(largest, size)
    if (patient_N != model.prep.patient_N or set(patient_N) != set(model.prep.B_patient_ids)
            or any(type(v) is not int or v < 1 for v in model.prep.patient_N.values())):
        raise ValueError('Exact full original patient support denominators required')
    q = m+3
    embedding = model.prep.image_spec.get('embedding_dim')
    if type(embedding) is not int or embedding<1:
        raise ValueError('Original image embedding dimension required for admission')
    # Includes original all-B scale response/frame tables, Schur/RHS copies,
    # field guards, possible original native scalar/solver work and W/S QR
    # payload. Opaque workspaces themselves are explicitly caller-reserved.
    inherited = 8*(32*max_n*(m*d+d*k+m*k+q*k+q*m)
                   +32*max_e*(c*c+3*m*d+d*k+q*k+q*m)
                   +32*(q*q+d*d+spec.gene_count*d)
                   +32*max_n*(2*embedding+config.width+m+k)
                   +64*limits.row_block*limits.gene_block)
    manifold = 8*(12*p+12*spec.gene_count*d+12*c*(d-k)*k)
    metric = 8*(8*t*t+12*p+d*k+5*d*d+4*f)+16*p
    # Python adjacency/sorted edge/pair metadata and scalar accumulation are
    # bounded with a deliberately conservative per-item payload reservation.
    metadata = 4096+512*(n_total+e_total+len(ids)+p+t)
    snapshots = model_bytes+grads+trainable+8*euclidean+65536
    operations = (32*(n_total+e_total)*t*t+24*t*t*t+96*m*t*t
                  +4096*(p+n_total*c*c+e_total*c*c+d*d*k+len(ids)))
    max_inherited = 8*max(max_n*m*d, max_e*3*m*d, max_e*c*c,
                          max_n*d*k, max_n*q*k, max_e*q*k, q*q,
                          max_n*2*embedding,max_n*config.width,
                          limits.row_block*limits.gene_block,spec.gene_count*d,t*t,p)
    largest = max(largest, max_inherited)
    hash_copy = 4*largest
    total = (model_bytes+prepared_bytes+grads+trainable+snapshots+manifold
             +inherited+metric+metadata+hash_copy+metric_config.external_reserved_bytes)
    result = dict(meaning='KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION',
        known_model_bytes=model_bytes, known_prepared_bytes=prepared_bytes,
        live_gradient_bytes=grads, upcoming_gradient_bytes=trainable,
        adam_and_snapshot_bytes=snapshots, manifold_proposal_bytes=manifold,
        inherited_workspace_bytes=inherited, metric_workspace_bytes=metric,
        metadata_bytes=metadata, hash_copy_bytes=hash_copy,
        external_reserved_bytes=metric_config.external_reserved_bytes,
        total_reserved_bytes=total, max_array_payload_bytes=largest,
        array_limit_bytes=limits.max_array_bytes, operation_bound=operations,
        cases=len(ids), supports=n_total, edges=e_total,
        opaque_reservation_is_caller_declared=True)
    ledger.add('metric_resource_shape_items', len(ids)+n_total+e_total)
    if (metric_config.external_reserved_bytes == 0 or largest > limits.max_array_bytes
            or total > metric_config.max_resident_bytes or operations > metric_config.max_operations):
        ledger.event('metric_resource_rejected', resources=result)
        raise IncompleteFit('INCOMPLETE_METRIC_BUDGET', dict(resources=result))
    ledger.add('metric_resource_preflight_returns')
    ledger.event('metric_resource_admitted', resources=result)
    return result


def _permutation(spec):
    dims = _dimensions(spec); m, d, f, p = (dims[x] for x in ('m', 'D', 'L', 'p'))
    forward = torch.empty(p, dtype=torch.int64)
    reverse = torch.empty(p, dtype=torch.int64)
    for channel in range(m):
        for feature in range(f):
            for coordinate in range(d):
                channel_index = (channel*f+feature)*d+coordinate
                source_index = (feature*m+channel)*d+coordinate
                forward[channel_index] = source_index
                reverse[source_index] = channel_index
    return forward, reverse


def _permutation_digests(spec, *, ledger=None, deadline=math.inf):
    """Pure streamed little-endian CPU int64 recipe, with no p-array."""
    dims = _dimensions(spec);m,d,f = (dims[x] for x in ('m','D','L'))
    forward,reverse = sha256(),sha256()
    pending=0
    for channel in range(m):
        for feature in range(f):
            for coordinate in range(d):
                if pending==0:check_deadline(deadline)
                forward.update(struct.pack('<q',(feature*m+channel)*d+coordinate))
                pending+=8
                if pending==8192:
                    if ledger is not None:ledger.add('metric_proof_permutation_hash_bytes',pending)
                    pending=0
    for feature in range(f):
        for channel in range(m):
            for coordinate in range(d):
                if pending==0:check_deadline(deadline)
                reverse.update(struct.pack('<q',(channel*f+feature)*d+coordinate))
                pending+=8
                if pending==8192:
                    if ledger is not None:ledger.add('metric_proof_permutation_hash_bytes',pending)
                    pending=0
    if ledger is not None and pending:ledger.add('metric_proof_permutation_hash_bytes',pending)
    check_deadline(deadline)
    return forward.hexdigest(),reverse.hexdigest()


def _cholesky(matrix, work):
    n = matrix.shape[0]
    work.add('factor_attempts')
    result = torch.zeros_like(matrix)
    for i in range(n):
        check_deadline(work.deadline)
        for j in range(i+1):
            value = _finite(float(matrix[i, j])-_dot(result[i, :j], result[j, :j], work), 'Cholesky subtraction')
            if i == j:
                if value <= 0:
                    raise IncompleteFit('INCOMPLETE_METRIC_FACTOR', work.snapshot())
                result[i, j] = math.sqrt(value)
            else:
                result[i, j] = _finite(value/float(result[j, j]), 'Cholesky quotient')
            work.add('operations', 0, operations=3)
    work.add('factor_returns')
    return result


def _factor_metric(factor, work):
    n = factor.shape[0]
    result = torch.empty_like(factor)
    for i in range(n):
        check_deadline(work.deadline)
        for j in range(i+1):
            value = _dot(factor[i, :min(i, j)+1], factor[j, :min(i, j)+1], work, residual=True)
            result[i, j] = value; result[j, i] = value
    return result


def _solve(factor, rhs, work):
    m, n = rhs.shape
    result = torch.zeros_like(rhs)
    for channel in range(m):
        work.add('triangular_rhs', 2)
        # The result row holds forward substitution, then backward substitution.
        for i in range(n):
            value = float(rhs[channel, i])-_dot(factor[i, :i], result[channel, :i], work)
            result[channel, i] = _finite(value/float(factor[i, i]), 'forward solve')
        work.add('triangular_solves')
        for i in range(n-1, -1, -1):
            value = float(result[channel, i])-_dot(factor[i+1:, i], result[channel, i+1:], work)
            result[channel, i] = _finite(value/float(factor[i, i]), 'backward solve')
        work.add('triangular_solves')
        work.add('operations', 0, operations=4*n)
    return result


def _solve_residual(actual, solution, rhs, work):
    m, t = rhs.shape
    # A single p residual array is included in the vector workspace envelope.
    residual = torch.empty_like(rhs)
    for channel in range(m):
        check_deadline(work.deadline)
        for i in range(t):
            residual[channel, i] = _finite(_dot(actual[i], solution[channel], work, residual=True)
                                           -float(rhs[channel, i]), 'solve residual')
    return _norm(_flat(residual), work)


def _tangent_proposal(u, g, factor, actual, *, eta, metric_config, work):
    """Shared solves and genuine metric KKT projection; source layout excluded."""
    h, b = _solve(factor, g, work), _solve(factor, u, work)
    matrix_norm = _norm(_flat(actual), work)
    gnorm, unorm = _norm(_flat(g), work), _norm(_flat(u), work)
    g_residual = _solve_residual(actual, h, g, work)
    u_residual = _solve_residual(actual, b, u, work)
    hnorm,bnorm = _norm(_flat(h),work),_norm(_flat(b),work)
    g_limit = _finite(metric_config.metric_rtol*(gnorm+matrix_norm*hnorm), 'g solve bound')
    u_limit = _finite(metric_config.metric_rtol*(unorm+matrix_norm*bnorm), 'u solve bound')
    if g_residual > g_limit or u_residual > u_limit:
        raise IncompleteFit('INCOMPLETE_METRIC_FACTOR', work.snapshot())
    uu = _dot(_flat(u), _flat(u), work)
    ug = _dot(_flat(u), _flat(g), work)
    if uu <= 0:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    projected = g-u*(ug/uu)
    projected_norm = _norm(_flat(projected), work)
    threshold = _finite(metric_config.stationary_atol+metric_config.stationary_rtol*gnorm, 'stationary bound')
    denominator = _dot(_flat(u), _flat(b), work)
    if denominator <= 0:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    beta = _finite(_dot(_flat(u), _flat(h), work)/denominator, 'metric multiplier')
    stationary = projected_norm <= threshold
    direction = torch.zeros_like(u) if stationary else -h+beta*b
    before_norm = _norm(_flat(direction), work)
    radial = _dot(_flat(u), _flat(direction), work)/uu
    correction_norm = abs(radial)*unorm
    correction_limit = metric_config.tangent_rtol*max(1., before_norm)
    if correction_norm > correction_limit:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    direction -= u*radial
    dnorm = _norm(_flat(direction), work)
    tangent_residual = abs(_dot(_flat(u), _flat(direction), work))
    tangent_limit = _finite(metric_config.tangent_rtol*unorm*dnorm, 'tangent bound')
    lo, hi = (0., 0.) if stationary else _outward_dot(_flat(g), _flat(direction), work)
    gd = _dot(_flat(g), _flat(direction), work)
    if (tangent_residual > tangent_limit or (not stationary and (dnorm == 0 or hi >= 0))):
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    energy = 0.
    for channel in range(u.shape[0]):
        # ||C^T d||^2 computes the stored SPD metric energy directly.
        column = torch.empty(u.shape[1], dtype=torch.float64)
        for j in range(u.shape[1]):
            column[j] = _dot(factor[j:, j], direction[channel, j:], work, residual=True)
        energy = _finite(energy+_dot(column, column, work), 'direction metric energy')
    if energy < 0:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    work.add('retraction_attempts')
    trial = u.clone() if stationary else u+eta*direction
    maximum = _finite(float(trial.abs().max()),'retraction maximum')
    if maximum <= 0:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    if not stationary:
        # Normalize the scaled vector directly: the unscaled norm can overflow
        # even when EVERY proposal component and its unit direction are finite.
        trial /= maximum
        scaled_length = _norm(_flat(trial),work)
        if scaled_length<=0:
            raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION',work.snapshot())
        trial /= scaled_length
    trial_norm = _norm(_flat(trial), work)
    if abs(trial_norm-1.) > 2e-9:
        raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
    work.add('operations', 0, operations=32*u.numel())
    work.add('retraction_returns')
    return trial, dict(g_residual=g_residual, g_limit=g_limit,
        u_residual=u_residual, u_limit=u_limit,g_solution_norm=hnorm,
        u_solution_norm=bnorm,actual_metric_norm=matrix_norm), dict(
        gradient_norm=gnorm, projected_covector_norm=projected_norm,
        unit_norm=unorm,before_direction_norm=before_norm,
        stationary_threshold=threshold, u_dot_g=ug, beta=beta,
        denominator=denominator, correction_norm=correction_norm,
        correction_limit=correction_limit, tangent_residual=tangent_residual,
        tangent_limit=tangent_limit, direction_norm=dnorm, g_dot_d=gd,
        g_dot_d_lower=lo, g_dot_d_upper=hi, metric_energy=energy,
        identity_discrepancy=abs(gd+energy), trial_norm=trial_norm), stationary


def _old_identity(model, prepared, work):
    records = {}
    for key, value in (('U', model.U), ('S', model.S),
            ('context_weight', model.context_weight), ('context_bias', model.context_bias),
            ('native_covector', model.U.grad)):
        work.add('hash_bytes', _tensor_bytes(value))
        records[key] = tensor_record(value)
    cases = []
    for cid in model.prep.B_case_ids:
        pc = prepared[cid]
        # identity validation/hash work is inherited and separately charged by
        # its conservative payload envelope, not claimed as physical I/O.
        cases.append(dict(case_id=cid, patient_id=pc.patient_id, supports=pc.n_supports,
            edges=pc.graph['sender'].numel(),
            identity=pc.identity, graph=stable_id({key:tensor_record(value)
                if type(value) is torch.Tensor else value for key,value in pc.graph.items()}),
            inventory=tensor_record(pc.inventory)))
        work.add('hash_bytes', _tensor_bytes(pc.inventory)+sum(_tensor_bytes(value)
            for value in pc.graph.values() if type(value) is torch.Tensor))
    return dict(preparation=model.prep.identity, B_case_ids=list(model.prep.B_case_ids),
        patient_N=dict(model.prep.patient_N), prepared=cases, **records)


def _accumulate_gram(model, prepared, work):
    spec = model.field_spec
    c, d, k, f, t = (_dimensions(spec)[x] for x in ('C', 'D', 'K', 'L', 't'))
    gram = torch.zeros((t, t), dtype=torch.float64)
    compensation = torch.zeros_like(gram)
    for cid in model.prep.B_case_ids:
        pc = prepared[cid]
        n = pc.n_supports
        cpu64(pc.inventory, (n, c), 'metric inventory')
        if pc.inventory.requires_grad or pc.inventory.grad_fn is not None:
            raise ValueError('Metric inventory is fixed H-only state')
        context = float(1.+.25*torch.tanh((pc.inventory.mean(0)*model.context_weight.detach()).sum()
                                        +model.context_bias.detach()))
        _finite(context, 'context')
        work.add('context_evaluations',operations=2*n*c+3*c+4)
        receiver, sender, kernels = (pc.graph[key] for key in ('receiver', 'sender', 'kernels'))
        # Fixed deterministic sender -> receiver -> original edge order. The
        # sorted metadata is included in admission; duplicate blocks reject.
        edges = sorted(range(sender.numel()), key=lambda e:(int(sender[e]),int(receiver[e]),e))
        for e in range(sender.numel()):
            if (sender.dtype != torch.int64 or receiver.dtype != torch.int64
                    or sender.device.type != 'cpu' or receiver.device.type != 'cpu'
                    or sender.requires_grad or receiver.requires_grad
                    or int(sender[e]) < 0 or int(sender[e]) >= n
                    or int(receiver[e]) < 0 or int(receiver[e]) >= n
                    or int(sender[e]) == int(receiver[e])):
                raise ValueError('Unique self-free original CPU int64 graph required')
        if any((int(sender[edges[e]]),int(receiver[edges[e]])) ==
               (int(sender[edges[e-1]]),int(receiver[edges[e-1]])) for e in range(1,len(edges))):
            raise ValueError('Duplicate response block before squaring')
        cpu64(kernels, (sender.numel(), 3), 'metric fixed signed graph kernels')
        if kernels.requires_grad:
            raise ValueError('Metric graph kernels must be fixed')
        weight = 1./(len(model.prep.B_patient_ids)*model.prep.patient_N[pc.patient_id]*k)
        cursor = 0
        for j in range(n):
            check_deadline(work.deadline)
            frames = local_frames(pc.inventory[j:j+1], model.S.detach(), spec=spec)[0]
            work.add('charts')
            H = torch.empty((d, d), dtype=torch.float64)
            for a in range(d):
                for b in range(d):
                    H[a,b] = _dot(frames[a], frames[b], work)
            # Self first; then every original outgoing directed block once.
            outgoing = [-1]
            while cursor < len(edges) and int(sender[edges[cursor]]) == j:
                outgoing.append(edges[cursor]); cursor += 1
            for edge in outgoing:
                phi = torch.zeros(f, dtype=torch.float64)
                if edge == -1:
                    phi[:c] = pc.inventory[j]
                else:
                    i = int(receiver[edge])
                    for a in range(c):
                        for b in range(c):
                            for kernel in range(3):
                                phi[c+(a*c+b)*3+kernel] = _finite(context*float(pc.inventory[i,a])
                                    *float(pc.inventory[j,b])*float(kernels[edge,kernel]), 'edge feature')
                    work.add('operations', 0, operations=12*c*c)
                work.add('graph_blocks')
                # Fixed 16-coordinate tiles; no full block Kronecker temporary.
                for r0 in range(0,t,16):
                    for s0 in range(0,t,16):
                        check_deadline(work.deadline)
                        for row in range(r0,min(t,r0+16)):
                            pr = float(phi[row//d])
                            for col in range(s0,min(t,s0+16)):
                                pcv = float(phi[col//d])
                                value = _finite(weight*pr*pcv*float(H[row%d,col%d]), 'Gram contribution')
                                if value == 0 and weight != 0 and pr != 0 and pcv != 0 and float(H[row%d,col%d]) != 0:
                                    raise _ArithmeticError('Unresolved nonzero metric Gram underflow')
                                corrected = _finite(value-float(compensation[row,col]), 'Gram compensated increment')
                                total = _finite(float(gram[row,col])+corrected, 'Gram compensated sum')
                                compensation[row,col] = (total-float(gram[row,col]))-corrected
                                gram[row,col] = total
                        updates = min(16,t-r0)*min(16,t-s0)
                        work.add('gram_scalar_updates', updates, operations=8*updates)
    return gram


def build_metric_proposal(model, prepared, *, metric_config, config, limits, ledger, deadline):
    resources = preflight_metric_resources(model, prepared, metric_config=metric_config,
        config=config, limits=limits, ledger=ledger, deadline=deadline)
    work = _Work(ledger, deadline, resources['operation_bound'])
    ledger.add('metric_proposal_attempts')
    phase = 'original_domain'
    try:
        with torch.no_grad():
            inherited_hash_bound = 128*(resources['known_model_bytes']+resources['known_prepared_bytes'])
            work.add('inherited_guard_payload_upper_bytes', inherited_hash_bound)
            ledger.add('metric_original_guard_attempts');model._field_guard();ledger.add('metric_original_guard_returns')
            ledger.add('metric_original_guard_attempts');model._prepared_B(prepared);ledger.add('metric_original_guard_returns')
            spec = model.field_spec; dims = _dimensions(spec)
            p, m, t = (dims[x] for x in ('p','m','t'))
            cpu64(model.U.grad, (p,), 'full actual native U covector')
            # No replay of native gradient, image backbone, RNA or teachers.
            # This is the exact ORIGINAL all-B Q0 unit and its original guard.
            work.add('old_nu_prepasses')
            old_nu = _finite(model.scale(prepared), 'old actual B unit')
            if old_nu < 1e-8:
                raise IncompleteFit('INCOMPLETE_FIELD_RESPONSE_SCALE', work.snapshot())
            phase = 'factor'
            old_state = _old_identity(model, prepared, work)
            forward, reverse = _permutation(spec)
            work.add('operations',0,operations=32*p)
            u = model.U.detach().index_select(0,forward).reshape(m,t)
            g = model.U.grad.detach().index_select(0,forward).reshape(m,t)
            if (not torch.equal(_flat(u).index_select(0,reverse),model.U.detach())
                    or not torch.equal(_flat(g).index_select(0,reverse),model.U.grad.detach())):
                raise IncompleteFit('INCOMPLETE_METRIC_DIRECTION', work.snapshot())
            gram = _accumulate_gram(model,prepared,work)
            symmetry = 0.
            for i in range(t):
                for j in range(i):
                    symmetry = max(symmetry,abs(float(gram[i,j])-float(gram[j,i])))
            gram_norm = _norm(_flat(gram),work)
            work.add('operations',0,operations=16*t*t+4*t)
            symmetry_limit = metric_config.metric_rtol*max(1.,gram_norm)
            if symmetry > symmetry_limit:
                raise IncompleteFit('INCOMPLETE_METRIC_FACTOR',work.snapshot())
            for i in range(t):
                for j in range(i):
                    value = _finite(.5*float(gram[i,j])+.5*float(gram[j,i]),'symmetric Gram')
                    gram[i,j]=value;gram[j,i]=value
            trace = _finite(math.fsum(float(gram[i,i]) for i in range(t)),'Gram trace')
            s0 = _finite(trace/t,'trace scale');delta = _finite(metric_config.tau*s0,'metric shift')
            if trace <= 0 or s0 <= 0 or delta <= 0:
                raise IncompleteFit('INCOMPLETE_METRIC_FACTOR',work.snapshot())
            metric = gram/s0
            for i in range(t):metric[i,i] = _finite(float(metric[i,i])+metric_config.tau,'metric diagonal')
            cpu64(metric,(t,t),'normalized metric')
            factor = _cholesky(metric,work)
            actual = _factor_metric(factor,work)
            residual = _norm(_flat(actual-metric),work)
            metric_norm = _norm(_flat(metric),work)
            factor_limit = _finite(metric_config.metric_rtol*max(1.,metric_norm),'factor bound')
            if residual > factor_limit:
                raise IncompleteFit('INCOMPLETE_METRIC_FACTOR',work.snapshot())
            phase = 'direction'
            trial, solve, direction, stationary = _tangent_proposal(u,g,factor,actual,
                eta=config.operator_learning_rate,metric_config=metric_config,work=work)
            result = _flat(trial).index_select(0,reverse)
            # Detect mutation during all inherited guards/metric passes.
            if _old_identity(model,prepared,work) != old_state:
                raise ValueError('Native metric old-state identity changed during construction')
            records = {}
            for name,value in (('gram',gram),('metric',metric),('factor',factor)):
                records[name]=tensor_record(value);work.add('hash_bytes',_tensor_bytes(value))
            permutation = dict(recipe=PERMUTATION,roundtrip=True,
                forward=tensor_record(forward),reverse=tensor_record(reverse))
            work.add('hash_bytes',16*p)
            proof = dict(schema=SCHEMA,complete=True,
                status='U_BLOCK_SMALL_COVECTOR' if stationary else 'METRIC_DIRECTION',
                dimensions=dims,field_spec=spec.to_dict(),metric_config=metric_config.to_dict(),
                eta=config.operator_learning_rate,permutation=permutation,old_state=old_state,
                geometry=dict(trace=trace,s0=s0,delta=delta,symmetry_error=symmetry,
                    symmetry_limit=symmetry_limit,gram_norm=gram_norm,metric_norm=metric_norm,
                    factor_residual=residual,factor_limit=factor_limit,
                    minimum_factor_diagonal=min(float(factor[i,i]) for i in range(t)),
                    old_nu=old_nu,**records),solve=solve,direction=direction,
                resources=resources,work=work.snapshot(),qualifications=list(QUALIFICATIONS))
            validate_metric_proof(proof,metric_config=metric_config,config=config,field_spec=spec,
                                  ledger=ledger,deadline=deadline)
            ledger.add('metric_proposal_returns')
            ledger.event('metric_proposal_complete',status=proof['status'],work=proof['work'])
            return result.detach(),proof
    except Exception as error:
        if isinstance(error,(_ArithmeticError,OverflowError)) and phase!='original_domain':
            reason='INCOMPLETE_METRIC_FACTOR' if phase=='factor' else 'INCOMPLETE_METRIC_DIRECTION'
            error=IncompleteFit(reason,dict(arithmetic_error=str(error)))
        partial = dict(resources=resources,work=work.snapshot(),complete=False,
                       reason=getattr(error,'reason',type(error).__name__))
        ledger.add('metric_proposal_failures');ledger.event('metric_proposal_incomplete',**partial)
        # Preserve original source/domain/deadline errors and any original
        # receipt; attach the metric work instead of relabeling them.
        error.metric_receipt = partial
        if isinstance(error,IncompleteFit):
            error.receipt = dict(error.receipt,metric=partial)
        raise error


def validate_metric_proof(proof, *, metric_config, config, field_spec, ledger=None, deadline=math.inf):
    """Pure strict closed-schema validation; no model/factory/source access.

    It verifies internal finite diagnostics and their prospective tolerances,
    not the truth of arbitrary user-created digests or an empirical RSS peak.
    The outer full report/source envelope authenticates persisted provenance.
    """
    if type(metric_config) is not MetricConfig or type(config) is not FitConfig or type(field_spec) is not FieldSpec:
        raise TypeError('Owned prospective metric/fit/field contracts required')
    if ledger is not None and type(ledger) is not Ledger:raise TypeError('Owned optional metric proof ledger required')
    check_deadline(deadline)
    if ledger is not None:ledger.add('metric_proof_validation_attempts')
    _closed(proof,{'schema','complete','status','dimensions','field_spec','metric_config','eta',
        'permutation','old_state','geometry','solve','direction','resources','work','qualifications'},'root')
    if (proof['schema'] != SCHEMA or proof['complete'] is not True
            or proof['status'] not in ('U_BLOCK_SMALL_COVECTOR','METRIC_DIRECTION')
            or proof['qualifications'] != QUALIFICATIONS or proof['field_spec'] != field_spec.to_dict()
            or proof['metric_config'] != metric_config.to_dict()
            or type(proof['eta']) not in (int,float) or proof['eta'] != config.operator_learning_rate):
        raise ValueError('Metric proof prospective contract/qualification changed')
    for key,expected in (('metric_config',metric_config.to_dict()),('field_spec',field_spec.to_dict())):
        _closed(proof[key],expected,key)
        if any(type(proof[key][name]) is not type(value) for name,value in expected.items()):
            raise ValueError('Exact metric proof configuration field types required')
    dims = _dimensions(field_spec)
    _closed(proof['dimensions'],dims,'dimensions')
    if proof['dimensions'] != dims or any(type(v) is not int for v in proof['dimensions'].values()):
        raise ValueError('Exact metric proof dimensions required')
    c,d,k,m,t,p = (dims[x] for x in ('C','D','K','m','t','p'))
    if (c,k,m,field_spec.gene_count)!=(config.morphotypes,config.rank,config.m,config.panel_size):
        raise ValueError('Metric proof field and original fit dimensions differ')
    # Shape-only rejection precedes either O(p) streamed permutation digest.
    # Untrusted giant dimensions cannot consume unlimited proof hashing work.
    if (p>2**63-1 or 8*t*t>field_spec.max_array_bytes
            or 8*p>field_spec.max_array_bytes
            or 8*(8*t*t+12*p+d*k+5*d*d+4*dims['L'])+16*p+metric_config.external_reserved_bytes>metric_config.max_resident_bytes
            or metric_config.external_reserved_bytes<=0
            or 24*t*t*t+96*m*t*t+4096*p>metric_config.max_operations):
        raise ValueError('Metric proof dimensions exceed prospective resource admission')
    _closed(proof['resources'],_RESOURCE_KEYS,'resources')
    for key in ('total_reserved_bytes','max_array_payload_bytes','array_limit_bytes','operation_bound'):
        _integer(proof['resources'][key],key)
    if (proof['resources']['total_reserved_bytes']>metric_config.max_resident_bytes
            or proof['resources']['operation_bound']>metric_config.max_operations
            or proof['resources']['max_array_payload_bytes']>field_spec.max_array_bytes):
        raise ValueError('Metric proof exceeds prospective resource admission before hashing')
    perm=proof['permutation'];_closed(perm,{'recipe','roundtrip','forward','reverse'},'permutation')
    if perm['recipe']!=PERMUTATION or perm['roundtrip'] is not True:raise ValueError('Exact coefficient permutation required')
    _record(perm['forward'],(p,),dtype='int64');_record(perm['reverse'],(p,),dtype='int64')
    expected_forward,expected_reverse=_permutation_digests(field_spec,ledger=ledger,deadline=deadline)
    if (perm['forward']['sha256']!=expected_forward or perm['reverse']['sha256']!=expected_reverse):
        raise ValueError('Metric explicit source/channel permutation digest differs')
    old=proof['old_state'];_closed(old,{'preparation','B_case_ids','patient_N','prepared','U','S',
        'context_weight','context_bias','native_covector'},'old state')
    _sha(old['preparation']);_record(old['U'],(p,));_record(old['native_covector'],(p,))
    _record(old['S'],(c,d-k,k));_record(old['context_weight'],(c,));_record(old['context_bias'],())
    ids=old['B_case_ids']
    if (type(ids) is not list or not ids or any(type(x) is not str or not x or len(x)>512 for x in ids) or ids!=sorted(set(ids))
            or type(old['prepared']) is not list or len(old['prepared'])!=len(ids)
            or type(old['patient_N']) is not dict or not old['patient_N']):
        raise ValueError('Complete canonical metric B roster required')
    actual={};support_count=edge_count=0
    for cid,row in zip(ids,old['prepared']):
        _closed(row,{'case_id','patient_id','supports','edges','identity','graph','inventory'},'prepared row')
        if row['case_id']!=cid or type(row['patient_id']) is not str or not row['patient_id'] or len(row['patient_id'])>512:
            raise ValueError('Metric patient/case identity mismatch')
        n=_integer(row['supports'],'full supports',1);support_count+=n
        edge_count+=_integer(row['edges'],'graph edges')
        _sha(row['identity']);_sha(row['graph']);_record(row['inventory'],(n,c))
        actual[row['patient_id']]=actual.get(row['patient_id'],0)+n
    if actual!=old['patient_N'] or any(type(v) is not int for v in old['patient_N'].values()):
        raise ValueError('Metric complete patient denominators differ')
    geometry=proof['geometry'];_closed(geometry,{'trace','s0','delta','symmetry_error','symmetry_limit',
        'gram_norm','metric_norm','factor_residual','factor_limit','minimum_factor_diagonal','old_nu',
        'gram','metric','factor'},'geometry')
    for key in ('trace','s0','delta','gram_norm','metric_norm','minimum_factor_diagonal','old_nu'):
        _number(geometry[key],key,positive=True)
    for key in ('symmetry_error','symmetry_limit','factor_residual','factor_limit'):_number(geometry[key],key,nonnegative=True)
    for key in ('gram','metric','factor'):_record(geometry[key],(t,t))
    if (geometry['s0']!=geometry['trace']/t or geometry['delta']!=metric_config.tau*geometry['s0']
            or geometry['old_nu']<1e-8
            or geometry['symmetry_limit']!=metric_config.metric_rtol*max(1.,geometry['gram_norm'])
            or geometry['factor_limit']!=metric_config.metric_rtol*max(1.,geometry['metric_norm'])
            or geometry['symmetry_error']>geometry['symmetry_limit'] or geometry['factor_residual']>geometry['factor_limit']):
        raise ValueError('Metric geometry arithmetic admission failed')
    solve=proof['solve'];_closed(solve,{'g_residual','g_limit','u_residual','u_limit',
        'g_solution_norm','u_solution_norm','actual_metric_norm'},'solves')
    for value in solve.values():_number(value,'solve diagnostic',nonnegative=True)
    if solve['g_residual']>solve['g_limit'] or solve['u_residual']>solve['u_limit']:raise ValueError('Metric solve residual failed')
    direction=proof['direction'];_closed(direction,{'gradient_norm','projected_covector_norm','stationary_threshold',
        'unit_norm','before_direction_norm',
        'u_dot_g','beta','denominator','correction_norm','correction_limit','tangent_residual','tangent_limit',
        'direction_norm','g_dot_d','g_dot_d_lower','g_dot_d_upper','metric_energy','identity_discrepancy','trial_norm'},'direction')
    for key,value in direction.items():
        _number(value,key,nonnegative=key not in ('u_dot_g','beta','g_dot_d','g_dot_d_lower','g_dot_d_upper'))
    stationary=proof['status']=='U_BLOCK_SMALL_COVECTOR'
    if (direction['denominator']<=0 or abs(direction['trial_norm']-1.)>2e-9
            or abs(direction['unit_norm']-1.)>2e-9
            or solve['actual_metric_norm']<=0
            or solve['g_limit']!=metric_config.metric_rtol*(direction['gradient_norm']+solve['actual_metric_norm']*solve['g_solution_norm'])
            or solve['u_limit']!=metric_config.metric_rtol*(direction['unit_norm']+solve['actual_metric_norm']*solve['u_solution_norm'])
            or direction['correction_limit']!=metric_config.tangent_rtol*max(1.,direction['before_direction_norm'])
            or direction['tangent_limit']!=metric_config.tangent_rtol*direction['unit_norm']*direction['direction_norm']
            or direction['stationary_threshold']!=metric_config.stationary_atol+metric_config.stationary_rtol*direction['gradient_norm']
            or stationary!=(direction['projected_covector_norm']<=direction['stationary_threshold'])
            or direction['correction_norm']>direction['correction_limit']
            or direction['tangent_residual']>direction['tangent_limit']
            or direction['g_dot_d_lower']>direction['g_dot_d'] or direction['g_dot_d']>direction['g_dot_d_upper']
            or direction['identity_discrepancy']!=abs(direction['g_dot_d']+direction['metric_energy'])):
        raise ValueError('Metric tangent/stationarity diagnostic failed')
    if stationary:
        if any(direction[key]!=0 for key in ('direction_norm','g_dot_d','g_dot_d_lower','g_dot_d_upper','metric_energy',
                'correction_norm','tangent_residual','tangent_limit','identity_discrepancy')):
            raise ValueError('Small U covector must retain exact zero direction')
    elif direction['direction_norm']<=0 or direction['g_dot_d_upper']>=0:
        raise ValueError('Strict outward negative metric direction required')
    resources=proof['resources'];_closed(resources,_RESOURCE_KEYS,'resources')
    if (resources['meaning']!='KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION'
            or resources['opaque_reservation_is_caller_declared'] is not True):raise ValueError('Metric resource meaning changed')
    for key,value in resources.items():
        if key not in ('meaning','opaque_reservation_is_caller_declared'):_integer(value,key)
    resource_sum=sum(resources[key] for key in ('known_model_bytes','known_prepared_bytes','live_gradient_bytes',
        'upcoming_gradient_bytes','adam_and_snapshot_bytes','manifold_proposal_bytes','inherited_workspace_bytes',
        'metric_workspace_bytes','metadata_bytes','hash_copy_bytes','external_reserved_bytes'))
    if (resources['external_reserved_bytes']!=metric_config.external_reserved_bytes or resources['external_reserved_bytes']<=0
            or resources['total_reserved_bytes']!=resource_sum or resource_sum>metric_config.max_resident_bytes
            or resources['max_array_payload_bytes']>resources['array_limit_bytes']
            or resources['array_limit_bytes']!=field_spec.max_array_bytes
            or resources['operation_bound']>metric_config.max_operations or resources['cases']!=len(ids)
            or resources['supports']!=support_count or resources['edges']!=edge_count
            or resources['known_model_bytes']<=0 or resources['known_prepared_bytes']<=0
            or resources['max_array_payload_bytes']<8*t*t
            or resources['metric_workspace_bytes']!=8*(8*t*t+12*p+d*k+5*d*d+4*dims['L'])+16*p
            or resources['operation_bound']!=(32*(support_count+edge_count)*t*t+24*t*t*t+96*m*t*t
                +4096*(p+support_count*c*c+edge_count*c*c+d*d*k+len(ids)))):
        raise ValueError('Metric resource admission inconsistent')
    work=proof['work'];_closed(work,_WORK_KEYS,'work')
    for key,value in work.items():
        if key=='elapsed_seconds':_number(value,key,nonnegative=True)
        else:_integer(value,key)
    if (work['operation_bound']!=resources['operation_bound'] or work['operations']>work['operation_bound']
            or work['factor_attempts']!=1 or work['factor_returns']!=1
            or work['triangular_rhs']!=4*m or work['triangular_solves']!=4*m
            or work['old_nu_prepasses']!=1 or work['retraction_attempts']!=1 or work['retraction_returns']!=1
            or work['charts']!=support_count or work['context_evaluations']!=len(ids)
            or work['graph_blocks']!=support_count+resources['edges']
            or work['gram_scalar_updates']!=work['graph_blocks']*t*t):
        raise ValueError('Metric complete finite work receipt inconsistent')
    check_deadline(deadline)
    if ledger is not None:ledger.add('metric_proof_validation_returns')
    return True
