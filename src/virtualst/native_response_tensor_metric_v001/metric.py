"""Current-response partial traces and a global two-factor sphere step.

No full (LD)^2 or p^2 object is formed, including for verification. The actual
finite metric is (CP CP.T) tensor (CQ CQ.T). Ideal response/nuisance bounds are
theory only. Resource admission is known payload plus a positive caller-declared
opaque reservation, not measured RSS or an autograd peak certificate.
"""
import math
import time

import torch

from .contracts import TensorMetricConfig
from virtualst.native_response_field_v001.atlas import local_frames
from virtualst.native_response_field_v001.contracts import FieldSpec, cpu64
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_metric_v001.metric import (
    _old_identity, _permutation_digests)
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, IncompleteFit, check_deadline, tensor_record)
from virtualst.native_response_optimized_v001.preparation import PreparedCase


SCHEMA = 'virtualst.tensor_metric.proof.v001'
PERMUTATION = 'feature_channel_D_TO_channel_feature_D_v001'
QUALIFICATIONS = [
    'CURRENT_UNCENTERED_RESPONSE_PARTIAL_TRACES_NOT_GRADIENT_HISTORY',
    'TENSOR_MARGINALIZATION_DISCARDS_FEATURE_FRAME_DEPENDENCE',
    'FACTOR_DAMPING_DIFFERS_FROM_FULL_ISOTROPIC_DAMPING',
    'MEAN_ONE_TENSOR_VS_FROZEN_FULL_SOURCE_SCALE_ONE_PLUS_TAU',
    'STORED_FACTOR_SPD_NOT_IDEAL_GRAM_OR_PROJECTOR_NUISANCE_CERTIFICATE',
    'RAW_RESPONSE_GEOMETRY_NOT_NATIVE_HESSIAN_OR_FISHER',
    'U_ONLY_FIRST_ORDER_ON_SMOOTH_STABLE_FINITE_TRACE_AND_ACTIVE_SET',
    'ZERO_RHS_FIRST_ORDER_CONVENTION_DETACHED_STOPPING_AND_RELU_KINKS',
    'NO_COMBINED_JOINT_OR_FINITE_STEP_DESCENT_GUARANTEE',
    'KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION_NOT_RSS_CERTIFICATE',
    'OPAQUE_NATIVE_GRAPH_FRAME_EIGH_ENGINE_BANK_ALLOCATOR_CALLER_RESERVED',
    'MAX_OPERATIONS_BOUNDS_NEW_EXPLICIT_METRIC_ARITHMETIC_ONLY',
    'INHERITED_NU_FRAME_GUARD_HASH_WORK_SEPARATELY_COUNTED_NOT_FLOP_CERTIFIED',
]
_RESOURCE_KEYS = {
    'meaning', 'known_model_bytes', 'known_engine_bytes', 'known_bank_workspace_bytes',
    'known_prepared_bytes', 'live_gradient_bytes',
    'upcoming_gradient_bytes', 'adam_and_snapshot_bytes', 'manifold_proposal_bytes',
    'inherited_workspace_bytes', 'metric_workspace_bytes', 'metadata_bytes',
    'hash_copy_bytes', 'external_reserved_bytes', 'total_reserved_bytes',
    'max_array_payload_bytes', 'array_limit_bytes', 'operation_bound',
    'cases', 'supports', 'edges', 'opaque_reservation_is_caller_declared',
    'max_case_supports', 'max_case_edges', 'image_embedding_dim', 'row_block', 'gene_block',
}
_WORK_KEYS = {
    'operations', 'operation_bound', 'elapsed_seconds', 'hash_bytes',
    'inherited_guard_payload_upper_bytes', 'charts', 'context_evaluations',
    'graph_blocks', 'H_triangular_updates', 'A_triangular_updates',
    'B_triangular_updates', 'factor_attempts', 'factor_returns',
    'triangular_rhs', 'triangular_solves', 'residual_products',
    'old_nu_prepasses', 'retraction_attempts', 'retraction_returns',
}
_DIRECTION_KEYS = {
    'gradient_norm', 'projected_covector_norm', 'stationary_threshold',
    'unit_norm', 'before_direction_norm', 'u_dot_g', 'u_dot_h', 'u_dot_b',
    'beta', 'denominator', 'radial_coefficient', 'correction_norm',
    'correction_limit', 'tangent_residual', 'tangent_limit', 'direction_norm',
    'g_dot_d', 'g_dot_d_lower', 'g_dot_d_upper', 'metric_energy',
    'identity_discrepancy', 'trial_norm',
}
_FACTOR_KEYS = {'proposed', 'factor', 'actual', 'norm', 'actual_norm',
    'residual', 'limit', 'min_diagonal', 'trace', 'trace_deviation', 'trace_limit'}
_SOLVE_KEYS = {'rhs_norm', 'z_norm', 'solution_norm', 'P_residual', 'P_limit',
    'Q_residual', 'Q_limit', 'full_residual', 'full_limit'}


class _ArithmeticError(FloatingPointError):
    pass


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise _ArithmeticError('Nonfinite tensor '+name)
    return value


def _mul(a, b, name='product'):
    a, b = _finite(a, name), _finite(b, name)
    value = _finite(a*b, name)
    if value == 0 and a != 0 and b != 0:
        raise _ArithmeticError('Unresolved nonzero tensor '+name+' underflow')
    return value


def _divide(a, b, name='quotient'):
    a, b = _finite(a, name), _finite(b, name)
    if b == 0:
        raise _ArithmeticError('Zero tensor '+name+' denominator')
    value = _finite(a/b, name)
    if value == 0 and a != 0:
        raise _ArithmeticError('Unresolved nonzero tensor '+name+' underflow')
    return value


def _number(value, name, *, nonnegative=False, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite tensor proof '+name+' required')
    if (nonnegative and value < 0) or (positive and value <= 0):
        raise ValueError('Tensor proof '+name+' outside domain')
    return value


def _closed(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError('Closed tensor proof '+name+' required')


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Integer tensor proof '+name+' required')
    return value


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Canonical tensor SHA256 identity required')


def _record(value, shape, *, dtype='float64'):
    _closed(value, {'dtype', 'shape', 'sha256'}, 'tensor record')
    if (value['dtype'] != dtype or type(value['shape']) is not list
            or value['shape'] != list(shape) or any(type(v) is not int for v in value['shape'])):
        raise ValueError('Tensor proof shape/dtype mismatch')
    _sha(value['sha256'])


def _dimensions(spec):
    c, d, k, m = spec.morphotypes, spec.global_dim, spec.local_dim, spec.channels
    f = c+3*c*c
    return dict(C=c, D=d, K=k, m=m, L=f, t=f*d, p=m*f*d)


def _metric_bytes(dims):
    f, d, k, p = (dims[x] for x in ('L', 'D', 'K', 'p'))
    # 12 small-matrix slots: compensated moments, proposed/actual/factors,
    # factor residual and hash/copy scratch. 16p covers both RHS families,
    # intermediate/full residuals, KKT/retraction/source-order copies.
    return 8*(12*(f*f+d*d)+16*p+6*d*k+8*f+8*d+4*k*k)+16*p


def _operation_bound(dims, n, e, cases):
    c, d, k, m, f, p = (dims[x] for x in ('C', 'D', 'K', 'm', 'L', 'p'))
    return (64*(n+e)*(f*f+f)+64*n*(d*d*k+d*d)+32*(f*f*f+d*d*d)
        +256*m*(f*f*d+f*d*d)+4096*(p+n*c*c+e*c*c+d*k+k*k+cases))


def _inherited_bytes(dims, config, gene_count, n, e, cases, max_n, embedding, row_block, gene_block):
    c, d, k, m = (dims[x] for x in ('C', 'D', 'K', 'm'))
    q = m+3
    # The complete-B nu VJP retains the original explicit case graphs together.
    # Only the separate native case adaptive/hidden path is serial. All known
    # principal-frame/root leaves and parameter contractions are included here;
    # opaque autograd bookkeeping and backend workspaces remain caller-reserved.
    return 8*(32*n*(m*d+d*k+m*k+q*k+q*m+k*k+c)
        +32*e*(c*c+3*m*d+d*k+q*k+q*m+2*c)
        +32*(cases*q*q+d*d+gene_count*d)
        +32*max_n*(2*embedding+config.width+m+k)
        +64*row_block*gene_block)


def _bank_bytes(embedding, row_block):
    # Original disk-bank local/context token leaves, row copies/concatenation,
    # weights/geometry/RGB/descriptors and their fixed hash/serialization copies.
    return 8*32*row_block*(2*197*embedding+196+2+6+3*embedding+8)


def _native_max_array(dims, config, gene_count, max_n, max_e, embedding, row_block, gene_block):
    c, d, k, m, f, p = (dims[x] for x in ('C', 'D', 'K', 'm', 'L', 'p'))
    q = m+3
    return max(8*max(max_n*m*d, max_e*3*m*d, max_e*c*c,
        max_n*d*k, max_n*q*k, max_e*q*k, max_e*m*q, q*q,
        max_n*2*embedding, max_n*config.width, row_block*gene_block,
        gene_count*d, f*f, d*d, p), 12*row_block*197*embedding+512)


class _Work:
    def __init__(self, ledger, deadline, bound):
        self.ledger, self.deadline, self.started = ledger, deadline, time.monotonic()
        self.values = {key: 0 for key in _WORK_KEYS}
        self.values['operation_bound'] = bound

    def add(self, key, count=1, operations=0):
        check_deadline(self.deadline)
        if key not in self.values or type(count) is not int or count < 0 or type(operations) is not int or operations < 0:
            raise ValueError('Explicit nonnegative tensor work required')
        # Reserve operations BEFORE the operation or allocation they protect.
        if self.values['operations']+operations > self.values['operation_bound']:
            self.ledger.add('tensor_metric_budget_rejections')
            raise IncompleteFit('INCOMPLETE_TENSOR_BUDGET', self.snapshot())
        self.values[key] += count
        self.values['operations'] += operations
        self.ledger.add('tensor_metric_'+key, count)
        if operations:
            self.ledger.add('tensor_metric_operations', operations)

    def snapshot(self):
        value = dict(self.values)
        value['elapsed_seconds'] = time.monotonic()-self.started
        return value


def _dot(a, b, work=None, *, residual=False):
    if len(a) != len(b):
        raise ValueError('Tensor dot dimensions differ')
    if work is not None:
        work.add('residual_products' if residual else 'operations', len(a) if residual else 0,
            operations=3*len(a))
    def products():
        for i in range(len(a)):
            if work is not None and i % 1024 == 0:
                check_deadline(work.deadline)
            yield _mul(a[i], b[i], 'dot product')
    return _finite(math.fsum(products()), 'dot sum')


def _norm(a, work=None):
    if work is not None:
        work.add('operations', 0, operations=5*len(a)+4)
    maximum = 0.
    for i in range(len(a)):
        if work is not None and i % 1024 == 0:
            check_deadline(work.deadline)
        maximum = max(maximum, abs(_finite(a[i], 'norm entry')))
    if maximum == 0:
        return 0.
    def squares():
        for i in range(len(a)):
            if work is not None and i % 1024 == 0:
                check_deadline(work.deadline)
            value = _divide(a[i], maximum, 'norm scaling')
            yield _mul(value, value, 'norm square')
    square = math.fsum(squares())
    return _mul(maximum, math.sqrt(square), 'norm')


def _flat(value):
    return value.reshape(-1)


def _tensor_bytes(value):
    if type(value) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError('Owned known tensor payload required')
    return value.numel()*value.element_size()


def _permutation(spec, work=None):
    dims = _dimensions(spec); m, d, f, p = (dims[x] for x in ('m', 'D', 'L', 'p'))
    if work is not None:
        work.add('operations', 0, operations=8*p)
    forward, reverse = torch.empty(p, dtype=torch.int64), torch.empty(p, dtype=torch.int64)
    for channel in range(m):
        for feature in range(f):
            for coordinate in range(d):
                index = (channel*f+feature)*d+coordinate
                if work is not None and index % 1024 == 0:
                    check_deadline(work.deadline)
                source = (feature*m+channel)*d+coordinate
                forward[index] = source; reverse[source] = index
    return forward, reverse


def _outward_dot(a, b, work):
    """Outward exact-stored-dot enclosure, including underflowing products."""
    if a.numel() != b.numel():
        raise ValueError('Tensor outward dot dimensions differ')
    work.add('operations', 0, operations=8*a.numel())
    lower = upper = 0.
    for i in range(a.numel()):
        if i % 1024 == 0:
            check_deadline(work.deadline)
        product = _finite(float(a[i])*float(b[i]), 'outward product')
        lo, hi = math.nextafter(product, -math.inf), math.nextafter(product, math.inf)
        lower = math.nextafter(_finite(lower+lo, 'outward lower sum'), -math.inf)
        upper = math.nextafter(_finite(upper+hi, 'outward upper sum'), math.inf)
    return _finite(lower, 'outward lower bound'), _finite(upper, 'outward upper bound')


def preflight_tensor_resources(model, prepared, *, tensor_config, config, limits, ledger, deadline):
    """Shape/numel-only admission; no value guard, clone, hash or state_dict.

    Native adaptive[N,2e], hidden[N,width], complete response/frame/nuisance
    tables, upcoming gradients, all snapshots/Adam and proposal clones are
    reserved. Opaque engine/bank/autograd/allocator payload remains declared.
    """
    if (type(model) is not FieldResidualPredictor or type(tensor_config) is not TensorMetricConfig
            or type(config) is not FitConfig or type(limits) is not Limits or type(ledger) is not Ledger):
        raise TypeError('Owned tensor resource contracts required')
    check_deadline(deadline)
    ledger.add('tensor_metric_resource_preflight_attempts')
    spec = model.field_spec
    if (type(spec) is not FieldSpec or config.to_dict() != model.config.to_dict()
            or limits.to_dict() != model._engine.limits.to_dict()
            or spec.max_array_bytes != limits.max_array_bytes):
        raise ValueError('Exact original field/fit/limits required')
    dims = _dimensions(spec)
    c, d, k, m, f, p = (dims[x] for x in ('C', 'D', 'K', 'm', 'L', 'p'))
    if (c, k, m, spec.gene_count) != (config.morphotypes, config.rank, config.m, config.panel_size):
        raise ValueError('Original tensor/fit dimensions differ')
    ids = model.prep.B_case_ids
    if type(prepared) is not dict or not ids or set(prepared) != set(ids):
        raise ValueError('Complete original B prepared mapping required')
    largest = 8*max(f*f, d*d, p, d*k, k*k)
    model_bytes = grads = trainable = euclidean = 0
    for name, parameter in model.named_parameters():
        check_deadline(deadline)
        size = _tensor_bytes(parameter); model_bytes += size; largest = max(largest, size)
        if parameter.requires_grad:
            trainable += size
            if name not in ('U', 'W', 'S') and not name.startswith('baseline.'):
                euclidean += size
        if parameter.grad is not None:
            size = _tensor_bytes(parameter.grad); grads += size; largest = max(largest, size)
    for value in model.buffers():
        size = _tensor_bytes(value); model_bytes += size; largest = max(largest, size)
    engine_bytes = 0
    # Engine leaves are independent of the model rollback snapshot. Count each
    # named engine module independently; any cross-module alias is deliberately
    # over-reserved rather than inspected through device storage pointers.
    for name in ('_backbone', '_block', '_norm'):
        module = getattr(model._engine, name, None)
        if module is None:
            if name != '_backbone':
                raise ValueError('Known original image engine templates required')
            continue
        for value in list(module.parameters())+list(module.buffers()):
            check_deadline(deadline)
            size = _tensor_bytes(value); engine_bytes += size; largest = max(largest, size)
    initial = getattr(model._engine, '_initial', None)
    if type(initial) is not dict or not initial:
        raise ValueError('Known original image tail initial state required')
    for value in initial.values():
        size = _tensor_bytes(value); engine_bytes += size; largest = max(largest, size)
    prepared_bytes = 0
    for value in model.prep._state.values():
        size = _tensor_bytes(value); prepared_bytes += size; largest = max(largest, size)
    n_total = e_total = max_n = max_e = 0
    patient_N = {}
    for cid in ids:
        check_deadline(deadline)
        pc = prepared[cid]
        if type(pc) is not PreparedCase or pc.case_id != cid or type(pc.n_supports) is not int:
            raise TypeError('Owned complete-roster PreparedCase required')
        n, graph = pc.n_supports, pc.graph
        if (not 1 <= n <= limits.max_supports or type(graph) is not dict
                or type(graph.get('n_supports')) is not int or graph['n_supports'] != n):
            raise ValueError('Bounded complete original support roster required')
        sender, receiver, kernels = graph.get('sender'), graph.get('receiver'), graph.get('kernels')
        if (type(sender) is not torch.Tensor or type(receiver) is not torch.Tensor
                or type(kernels) is not torch.Tensor or sender.ndim != 1
                or receiver.shape != sender.shape or tuple(kernels.shape) != (sender.numel(), 3)):
            raise ValueError('Original graph array shapes required')
        e = sender.numel()
        if e > limits.max_edges:
            raise IncompleteFit('INCOMPLETE_TENSOR_BUDGET', dict(edges=e))
        if tuple(pc.inventory.shape) != (n, c) or tuple(model.U.shape) != (p,):
            raise ValueError('Original field inventory/U shapes required')
        n_total += n; e_total += e; max_n = max(max_n, n); max_e = max(max_e, e)
        patient_N[pc.patient_id] = patient_N.get(pc.patient_id, 0)+n
        for key in ('fixed', 'inventory', 'stain', 'summary', 'nuisance'):
            size = _tensor_bytes(getattr(pc, key)); prepared_bytes += size; largest = max(largest, size)
        for value in graph.values():
            if type(value) is torch.Tensor:
                size = _tensor_bytes(value); prepared_bytes += size; largest = max(largest, size)
    if (patient_N != model.prep.patient_N or set(patient_N) != set(model.prep.B_patient_ids)
            or len(patient_N) < 2 or any(type(v) is not int or v < 1 for v in patient_N.values())):
        raise ValueError('Complete original B patient support denominators required')
    embedding = model.prep.image_spec.get('embedding_dim')
    if type(embedding) is not int or embedding < 1:
        raise ValueError('Original image embedding dimension required')
    q = m+3
    inherited = _inherited_bytes(dims, config, spec.gene_count, n_total, e_total,
        len(ids), max_n, embedding, limits.row_block, limits.gene_block)
    bank_bytes = _bank_bytes(embedding, limits.row_block)
    manifold = 8*(12*p+12*spec.gene_count*d+12*c*(d-k)*k)
    metric = _metric_bytes(dims)
    metadata = 4096+512*(n_total+e_total+len(ids)+p+f+d)
    # Live model already counted. Rollback clones all model/buffers, old grads,
    # future grads and Adam state; 8 euclidean payloads bound moments, snapshots
    # and optimizer serialization copies, plus bounded nonnumeric state.
    snapshots = model_bytes+grads+trainable+8*euclidean+65536
    # np.save writes these fixed three-axis bank leaves with a short header;
    # 512 bytes bounds its header for signed-int64 bounded shape dimensions.
    largest = max(largest, _native_max_array(dims, config, spec.gene_count, max_n, max_e,
        embedding, limits.row_block, limits.gene_block))
    hash_copy = 4*largest
    total = (model_bytes+engine_bytes+bank_bytes+prepared_bytes+grads+trainable+snapshots+manifold
        +inherited+metric+metadata+hash_copy+tensor_config.external_reserved_bytes)
    result = dict(meaning='KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION',
        known_model_bytes=model_bytes, known_engine_bytes=engine_bytes,
        known_bank_workspace_bytes=bank_bytes, known_prepared_bytes=prepared_bytes,
        live_gradient_bytes=grads, upcoming_gradient_bytes=trainable,
        adam_and_snapshot_bytes=snapshots, manifold_proposal_bytes=manifold,
        inherited_workspace_bytes=inherited, metric_workspace_bytes=metric,
        metadata_bytes=metadata, hash_copy_bytes=hash_copy,
        external_reserved_bytes=tensor_config.external_reserved_bytes,
        total_reserved_bytes=total, max_array_payload_bytes=largest,
        array_limit_bytes=limits.max_array_bytes,
        operation_bound=_operation_bound(dims, n_total, e_total, len(ids)),
        cases=len(ids), supports=n_total, edges=e_total,
        max_case_supports=max_n, max_case_edges=max_e, image_embedding_dim=embedding,
        row_block=limits.row_block, gene_block=limits.gene_block,
        opaque_reservation_is_caller_declared=True)
    ledger.add('tensor_metric_resource_shape_items', len(ids)+n_total+e_total)
    if (p > 2**63-1 or tensor_config.external_reserved_bytes <= 0
            or largest > limits.max_array_bytes or total > tensor_config.max_resident_bytes
            or result['operation_bound'] > tensor_config.max_operations):
        ledger.event('tensor_metric_resource_rejected', resources=result)
        raise IncompleteFit('INCOMPLETE_TENSOR_BUDGET', dict(resources=result))
    ledger.add('tensor_metric_resource_preflight_returns')
    ledger.event('tensor_metric_resource_admitted', resources=result)
    return result


def _compensate(total, compensation, row, col, value):
    old = float(total[row, col])
    corrected = _finite(value-float(compensation[row, col]), 'compensated increment')
    updated = _finite(old+corrected, 'compensated sum')
    compensation[row, col] = _finite((updated-old)-corrected, 'compensation')
    total[row, col] = updated


def _scalar_add(total, compensation, value):
    corrected = _finite(value-compensation, 'scalar compensated increment')
    updated = _finite(total+corrected, 'scalar compensated sum')
    return updated, _finite((updated-total)-corrected, 'scalar compensation')


def _accumulate_marginals(model, prepared, work):
    """Return A,B,independently accumulated T, never the conceptual full G."""
    spec = model.field_spec
    c, d, k, f = (_dimensions(spec)[x] for x in ('C', 'D', 'K', 'L'))
    work.add('operations', 0)
    A = torch.zeros((f, f), dtype=torch.float64); Ac = torch.zeros_like(A)
    B = torch.zeros((d, d), dtype=torch.float64); Bc = torch.zeros_like(B)
    total = total_c = 0.
    for cid in model.prep.B_case_ids:
        check_deadline(work.deadline)
        pc = prepared[cid]; n = pc.n_supports
        cpu64(pc.inventory, (n, c), 'tensor fixed inventory')
        if pc.inventory.requires_grad or pc.inventory.grad_fn is not None:
            raise ValueError('Tensor inventory must be detached H-only state')
        # Exact original old-state case context expression, before Adam.
        work.add('context_evaluations', operations=2*n*c+3*c+4)
        context = _finite(1.+.25*torch.tanh((pc.inventory.mean(0)*model.context_weight.detach()).sum()
            +model.context_bias.detach()), 'context')
        sender, receiver, kernels = (pc.graph[x] for x in ('sender', 'receiver', 'kernels'))
        if (sender.dtype != torch.int64 or receiver.dtype != torch.int64
                or sender.device.type != 'cpu' or receiver.device.type != 'cpu'
                or sender.requires_grad or receiver.requires_grad):
            raise ValueError('Original fixed CPU int64 graph required')
        work.add('operations', 0, operations=16*sender.numel())
        def edge_key(edge):
            if edge % 1024 == 0:
                check_deadline(work.deadline)
            return int(sender[edge]), int(receiver[edge]), edge
        edges = sorted(range(sender.numel()), key=edge_key)
        previous = None
        for edge in edges:
            if edge % 1024 == 0:
                check_deadline(work.deadline)
            pair = (int(sender[edge]), int(receiver[edge]))
            if not (0 <= pair[0] < n and 0 <= pair[1] < n) or pair[0] == pair[1] or pair == previous:
                raise ValueError('Unique directed self-free response blocks required')
            previous = pair
        cpu64(kernels, (sender.numel(), 3), 'tensor fixed signed graph kernels')
        if kernels.requires_grad or kernels.grad_fn is not None:
            raise ValueError('Tensor graph kernels must be detached')
        weight = _divide(1., len(model.prep.B_patient_ids)*model.prep.patient_N[pc.patient_id]*k, 'patient weight')
        cursor = 0
        for j in range(n):
            check_deadline(work.deadline)
            work.add('charts')
            F = local_frames(pc.inventory[j:j+1], model.S.detach(), spec=spec)[0]
            # Actual finite frame trace, not ideal K. H evaluated once/sender.
            h = _dot(_flat(F), _flat(F), work)
            H = torch.empty((d, d), dtype=torch.float64)
            for row in range(d):
                work.add('H_triangular_updates', row+1)
                for col in range(row+1):
                    value = _dot(F[row], F[col], work)
                    H[row, col] = value; H[col, row] = value
            outgoing = [-1]
            while cursor < len(edges) and int(sender[edges[cursor]]) == j:
                outgoing.append(edges[cursor]); cursor += 1
            sender_weight = sender_comp = 0.
            for edge in outgoing:
                work.add('graph_blocks')
                phi = torch.zeros(f, dtype=torch.float64)
                if edge == -1:
                    phi[:c] = pc.inventory[j]
                else:
                    work.add('operations', 0, operations=12*c*c)
                    i = int(receiver[edge])
                    for a in range(c):
                        for b in range(c):
                            pair = _mul(_mul(context, pc.inventory[i, a], 'edge feature'),
                                pc.inventory[j, b], 'edge feature')
                            for kernel in range(3):
                                phi[c+(a*c+b)*3+kernel] = _mul(pair, kernels[edge, kernel], 'edge feature')
                x = _dot(phi, phi, work)
                work.add('operations', 0, operations=16)
                ah = _mul(weight, h, 'frame weight')
                total, total_c = _scalar_add(total, total_c, _mul(ah, x, 'trace contribution'))
                sender_weight, sender_comp = _scalar_add(sender_weight, sender_comp,
                    _mul(weight, x, 'sender weight'))
                for row in range(f):
                    work.add('A_triangular_updates', row+1, operations=10*(row+1))
                    for col in range(row+1):
                        value = _mul(ah, _mul(phi[row], phi[col], 'A outer'), 'A contribution')
                        _compensate(A, Ac, row, col, value)
            for row in range(d):
                work.add('B_triangular_updates', row+1, operations=8*(row+1))
                for col in range(row+1):
                    _compensate(B, Bc, row, col, _mul(sender_weight, H[row, col], 'B contribution'))
        if cursor != len(edges):
            raise ValueError('Incomplete original sender block traversal')
    for matrix in (A, B):
        for row in range(matrix.shape[0]):
            work.add('operations', 0, operations=row)
            for col in range(row):
                matrix[col, row] = matrix[row, col]
    return A, B, total


def _cholesky(matrix, work):
    """One strict scalar factor attempt; no jitter, cut, or retry."""
    work.add('factor_attempts')
    n = matrix.shape[0]; C = torch.zeros_like(matrix)
    for i in range(n):
        check_deadline(work.deadline)
        for j in range(i+1):
            work.add('operations', 0, operations=3)
            value = _finite(float(matrix[i, j])-_dot(C[i, :j], C[j, :j], work), 'Cholesky subtraction')
            if i == j:
                if value <= 0:
                    raise IncompleteFit('INCOMPLETE_TENSOR_FACTOR', work.snapshot())
                C[i, j] = _finite(math.sqrt(value), 'Cholesky diagonal')
            else:
                C[i, j] = _divide(value, C[j, j], 'Cholesky quotient')
    work.add('factor_returns')
    return C


def _factor_product(C, work):
    n = C.shape[0]; actual = torch.empty_like(C)
    for i in range(n):
        check_deadline(work.deadline)
        for j in range(i+1):
            value = _dot(C[i, :j+1], C[j, :j+1], work, residual=True)
            actual[i, j] = value; actual[j, i] = value
    return actual


def _factor(A, T, work, tensor_config):
    n = A.shape[0]
    work.add('operations', 0, operations=5*n*n)
    proposed = torch.empty_like(A)
    for row in range(n):
        check_deadline(work.deadline)
        for col in range(n):
            normalized = _mul(_divide(A[row, col], T, 'marginal normalization'), n, 'marginal dimension')
            proposed[row, col] = _divide(_finite(normalized+(1. if row == col else 0.), 'factor shift'), 2., 'factor mean')
    norm = _norm(_flat(proposed), work)
    trace = _finite(math.fsum(float(proposed[i, i]) for i in range(n)), 'factor trace')
    trace_limit = _mul(tensor_config.metric_rtol, max(float(n), abs(trace)), 'factor trace limit')
    if abs(trace-n) > trace_limit:
        raise IncompleteFit('INCOMPLETE_TENSOR_TRACE', work.snapshot())
    C = _cholesky(proposed, work)
    actual = _factor_product(C, work)
    residual = _norm(_flat(actual-proposed), work)
    limit = _mul(tensor_config.metric_rtol, max(1., norm), 'factor residual limit')
    if residual > limit:
        raise IncompleteFit('INCOMPLETE_TENSOR_FACTOR', work.snapshot())
    result = dict(norm=norm, actual_norm=_norm(_flat(actual), work), residual=residual,
        limit=limit, min_diagonal=min(float(C[i, i]) for i in range(n)),
        trace=trace, trace_deviation=abs(trace-n), trace_limit=trace_limit)
    for name, value in (('proposed', proposed), ('factor', C), ('actual', actual)):
        work.add('hash_bytes', _tensor_bytes(value)); result[name] = tensor_record(value)
    return C, actual, result


def _solve_rows(C, rhs, work):
    """Each row is an independent scalar RHS; two triangular solves per row."""
    result = torch.zeros_like(rhs); rows, n = rhs.shape
    for row in range(rows):
        work.add('triangular_rhs', 2, operations=4*n)
        for i in range(n):
            value = _finite(float(rhs[row, i])-_dot(C[i, :i], result[row, :i], work), 'forward subtraction')
            result[row, i] = _divide(value, C[i, i], 'forward solve')
        work.add('triangular_solves')
        for i in range(n-1, -1, -1):
            value = _finite(float(result[row, i])-_dot(C[i+1:, i], result[row, i+1:], work), 'backward subtraction')
            result[row, i] = _divide(value, C[i, i], 'backward solve')
        work.add('triangular_solves')
    return result


def _left(P, X, work):
    result = torch.empty_like(X)
    for channel in range(X.shape[0]):
        for row in range(P.shape[0]):
            check_deadline(work.deadline)
            for col in range(X.shape[2]):
                result[channel, row, col] = _dot(P[row], X[channel, :, col], work, residual=True)
    return result


def _right(X, Q, work):
    result = torch.empty_like(X)
    for channel in range(X.shape[0]):
        for row in range(X.shape[1]):
            check_deadline(work.deadline)
            for col in range(Q.shape[0]):
                result[channel, row, col] = _dot(X[channel, row], Q[:, col], work, residual=True)
    return result


def _positive_sum_products(terms):
    """Scaled nonnegative sum/products; avoid overflow before final scaling."""
    scaled = []
    for factors in terms:
        mantissa, exponent = 1., 0
        for value in factors:
            value = _finite(value, 'bound factor')
            if value < 0:
                raise _ArithmeticError('Negative tensor bound factor')
            if value == 0:
                mantissa = 0.; break
            part, shift = math.frexp(value)
            mantissa *= part; exponent += shift
        if mantissa != 0:
            scaled.append((mantissa, exponent))
    if not scaled:
        return 0.
    exponent = max(shift for _, shift in scaled)
    pieces = []
    for mantissa, shift in scaled:
        piece = math.ldexp(mantissa, shift-exponent)
        if piece == 0:
            raise _ArithmeticError('Unresolved tensor bound scale underflow')
        pieces.append(piece)
    result = _finite(math.ldexp(math.fsum(pieces), exponent), 'scaled bound sum')
    if result == 0:
        raise _ArithmeticError('Unresolved tensor bound underflow')
    return result


def _solve_limits(rtol, rhs_norm, z_norm, solution_norm, pnorm, qnorm):
    return (
        _positive_sum_products(((rtol, rhs_norm), (rtol, pnorm, z_norm))),
        _positive_sum_products(((rtol, z_norm), (rtol, qnorm, solution_norm))),
        _positive_sum_products(((rtol, rhs_norm), (rtol, pnorm, solution_norm, qnorm))))


def _two_sided(CP, CQ, P, Q, rhs, work, tensor_config):
    m, f, d = rhs.shape
    # PZ=V: mD row RHSs of width L. QY.T=Z.T: mL width D.
    Z = _solve_rows(CP, rhs.transpose(1, 2).reshape(m*d, f), work).reshape(m, d, f).transpose(1, 2).contiguous()
    Y = _solve_rows(CQ, Z.reshape(m*f, d), work).reshape(m, f, d)
    rhs_norm, z_norm, solution_norm = (_norm(_flat(x), work) for x in (rhs, Z, Y))
    pnorm, qnorm = _norm(_flat(P), work), _norm(_flat(Q), work)
    P_residual = _norm(_flat(_left(P, Z, work)-rhs), work)
    Q_residual = _norm(_flat(_right(Y, Q, work)-Z), work)
    full_residual = _norm(_flat(_right(_left(P, Y, work), Q, work)-rhs), work)
    work.add('operations', 0, operations=64)
    P_limit, Q_limit, full_limit = _solve_limits(tensor_config.metric_rtol,
        rhs_norm, z_norm, solution_norm, pnorm, qnorm)
    if P_residual > P_limit or Q_residual > Q_limit or full_residual > full_limit:
        raise IncompleteFit('INCOMPLETE_TENSOR_SOLVE', work.snapshot())
    return Y, dict(rhs_norm=rhs_norm, z_norm=z_norm, solution_norm=solution_norm,
        P_residual=P_residual, P_limit=P_limit, Q_residual=Q_residual, Q_limit=Q_limit,
        full_residual=full_residual, full_limit=full_limit)


def _scaled_add(a, scalar, b, work):
    work.add('operations', 0, operations=3*a.numel())
    result = torch.empty_like(a)
    aa, bb, rr = _flat(a), _flat(b), _flat(result)
    for i in range(a.numel()):
        if i % 1024 == 0:
            check_deadline(work.deadline)
        rr[i] = _finite(float(aa[i])+_mul(scalar, bb[i], 'scaled vector product'), 'scaled vector sum')
    return result


def _energy(CP, CQ, direction, work):
    # CP.T D CQ, using only channel L-by-D scratch and two small factors.
    transformed = _right(_left(CP.T, direction, work), CQ, work)
    return _dot(_flat(transformed), _flat(transformed), work)


def _tangent_proposal(u, g, CP, CQ, P, Q, *, eta, tensor_config, work):
    h, gsolve = _two_sided(CP, CQ, P, Q, g, work, tensor_config)
    b, usolve = _two_sided(CP, CQ, P, Q, u, work, tensor_config)
    unorm, gnorm = _norm(_flat(u), work), _norm(_flat(g), work)
    uu, ug = _dot(_flat(u), _flat(u), work), _dot(_flat(u), _flat(g), work)
    if uu <= 0:
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    projected = _scaled_add(g, -_divide(ug, uu, 'Euclidean radial coefficient'), u, work)
    projected_norm = _norm(_flat(projected), work)
    threshold = _finite(tensor_config.stationary_atol+
        _mul(tensor_config.stationary_rtol, gnorm, 'stationary relative limit'), 'stationary limit')
    ub, uh = _dot(_flat(u), _flat(b), work), _dot(_flat(u), _flat(h), work)
    if ub <= 0:
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    beta = _divide(uh, ub, 'KKT multiplier')
    stationary = projected_norm <= threshold
    direction = torch.zeros_like(u) if stationary else _scaled_add(-h, beta, b, work)
    before_norm = _norm(_flat(direction), work)
    radial = _divide(_dot(_flat(u), _flat(direction), work), uu, 'rounding radial coefficient')
    correction_norm = _mul(abs(radial), unorm, 'radial correction norm')
    correction_limit = _mul(tensor_config.tangent_rtol, max(1., before_norm), 'correction limit')
    if correction_norm > correction_limit:
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    direction = _scaled_add(direction, -radial, u, work)
    dnorm = _norm(_flat(direction), work)
    tangent_residual = abs(_dot(_flat(u), _flat(direction), work))
    tangent_limit = _mul(_mul(tensor_config.tangent_rtol, unorm, 'tangent limit'), dnorm, 'tangent limit')
    lo, hi = (0., 0.) if stationary else _outward_dot(_flat(g), _flat(direction), work)
    gd = _dot(_flat(g), _flat(direction), work)
    energy = _energy(CP, CQ, direction, work)
    if (tangent_residual > tangent_limit or energy < 0
            or (not stationary and (dnorm <= 0 or energy <= 0 or hi >= 0))):
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    work.add('retraction_attempts')
    trial = u.clone() if stationary else _scaled_add(u, eta, direction, work)
    maximum = 0.
    for i in range(trial.numel()):
        if i % 1024 == 0:
            check_deadline(work.deadline)
        maximum = max(maximum, abs(float(_flat(trial)[i])))
    if maximum <= 0 or not math.isfinite(maximum):
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    if not stationary:
        work.add('operations', 0, operations=2*trial.numel())
        for i in range(trial.numel()):
            if i % 1024 == 0:
                check_deadline(work.deadline)
            _flat(trial)[i] = _divide(_flat(trial)[i], maximum, 'retraction max scaling')
        length = _norm(_flat(trial), work)
        if length <= 0:
            raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
        for i in range(trial.numel()):
            if i % 1024 == 0:
                check_deadline(work.deadline)
            _flat(trial)[i] = _divide(_flat(trial)[i], length, 'retraction unit scaling')
    trial_norm = _norm(_flat(trial), work)
    if abs(trial_norm-1.) > 2e-9:
        raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
    work.add('retraction_returns')
    return trial, dict(g=gsolve, u=usolve), dict(
        gradient_norm=gnorm, projected_covector_norm=projected_norm,
        stationary_threshold=threshold, unit_norm=unorm, before_direction_norm=before_norm,
        u_dot_g=ug, u_dot_h=uh, u_dot_b=ub, beta=beta, denominator=ub,
        radial_coefficient=radial, correction_norm=correction_norm, correction_limit=correction_limit,
        tangent_residual=tangent_residual, tangent_limit=tangent_limit, direction_norm=dnorm,
        g_dot_d=gd, g_dot_d_lower=lo, g_dot_d_upper=hi, metric_energy=energy,
        identity_discrepancy=abs(gd+energy), trial_norm=trial_norm), stationary


def build_tensor_proposal(model, prepared, *, tensor_config, config, limits, ledger, deadline):
    resources = preflight_tensor_resources(model, prepared, tensor_config=tensor_config,
        config=config, limits=limits, ledger=ledger, deadline=deadline)
    work = _Work(ledger, deadline, resources['operation_bound'])
    ledger.add('tensor_metric_proposal_attempts')
    phase = 'original_domain'
    try:
        with torch.no_grad():
            work.add('inherited_guard_payload_upper_bytes',
                128*(resources['known_model_bytes']+resources['known_prepared_bytes']))
            ledger.add('tensor_metric_original_guard_attempts'); model._field_guard(); ledger.add('tensor_metric_original_guard_returns')
            ledger.add('tensor_metric_original_guard_attempts'); model._prepared_B(prepared); ledger.add('tensor_metric_original_guard_returns')
            spec = model.field_spec; dims = _dimensions(spec)
            f, d, m, p = (dims[x] for x in ('L', 'D', 'm', 'p'))
            cpu64(model.U.grad, (p,), 'complete native tensor U covector')
            work.add('old_nu_prepasses')
            old_nu = _finite(model.scale(prepared), 'old complete-B native unit')
            if old_nu < 1e-8:
                raise IncompleteFit('INCOMPLETE_FIELD_RESPONSE_SCALE', work.snapshot())
            old_state = _old_identity(model, prepared, work)
            phase = 'trace'
            work.add('operations', 0, operations=32*p)
            forward, reverse = _permutation(spec, work)
            u = model.U.detach().index_select(0, forward).reshape(m, f, d)
            g = model.U.grad.detach().index_select(0, forward).reshape(m, f, d)
            if (not torch.equal(_flat(u).index_select(0, reverse), model.U.detach())
                    or not torch.equal(_flat(g).index_select(0, reverse), model.U.grad.detach())):
                raise IncompleteFit('INCOMPLETE_TENSOR_DIRECTION', work.snapshot())
            A, B, T = _accumulate_marginals(model, prepared, work)
            trace_A = _finite(math.fsum(float(A[i, i]) for i in range(f)), 'A trace')
            trace_B = _finite(math.fsum(float(B[i, i]) for i in range(d)), 'B trace')
            if T <= 0 or trace_A <= 0 or trace_B <= 0:
                raise IncompleteFit('INCOMPLETE_TENSOR_TRACE', work.snapshot())
            trace_limit = _mul(tensor_config.metric_rtol, max(T, abs(trace_A), abs(trace_B)), 'trace limit')
            if abs(trace_A-T) > trace_limit or abs(trace_B-T) > trace_limit:
                raise IncompleteFit('INCOMPLETE_TENSOR_TRACE', work.snapshot())
            phase = 'factor'
            CP, P, p_record = _factor(A, T, work, tensor_config)
            CQ, Q, q_record = _factor(B, T, work, tensor_config)
            geometry = dict(T=T, trace_A=trace_A, trace_B=trace_B,
                trace_error_A=abs(trace_A-T), trace_error_B=abs(trace_B-T), trace_limit=trace_limit,
                norm_A=_norm(_flat(A), work), norm_B=_norm(_flat(B), work),
                old_nu=old_nu, P=p_record, Q=q_record)
            for name, value in (('A', A), ('B', B)):
                work.add('hash_bytes', _tensor_bytes(value)); geometry[name] = tensor_record(value)
            phase = 'solve'
            trial, solve, direction, stationary = _tangent_proposal(u, g, CP, CQ, P, Q,
                eta=config.operator_learning_rate, tensor_config=tensor_config, work=work)
            phase = 'identity'
            result = _flat(trial).index_select(0, reverse)
            if _old_identity(model, prepared, work) != old_state:
                raise ValueError('Tensor native old-state identity changed during construction')
            work.add('hash_bytes', 16*p)
            permutation = dict(recipe=PERMUTATION, roundtrip=True,
                forward=tensor_record(forward), reverse=tensor_record(reverse))
            proof = dict(schema=SCHEMA, complete=True,
                status='U_BLOCK_SMALL_COVECTOR' if stationary else 'TENSOR_METRIC_DIRECTION',
                dimensions=dims, field_spec=spec.to_dict(), tensor_config=tensor_config.to_dict(),
                eta=config.operator_learning_rate, permutation=permutation, old_state=old_state,
                geometry=geometry, solve=solve, direction=direction, resources=resources,
                work=work.snapshot(), qualifications=list(QUALIFICATIONS))
            validate_tensor_proof(proof, tensor_config=tensor_config, config=config,
                field_spec=spec, ledger=ledger, deadline=deadline)
            ledger.add('tensor_metric_proposal_returns')
            ledger.event('tensor_metric_proposal_complete', status=proof['status'], work=proof['work'])
            return result.detach(), proof
    except Exception as error:
        if isinstance(error, (_ArithmeticError, OverflowError)) and phase != 'original_domain':
            label = {'trace': 'TRACE', 'factor': 'FACTOR', 'solve': 'DIRECTION', 'identity': 'DIRECTION'}[phase]
            error = IncompleteFit('INCOMPLETE_TENSOR_'+label, dict(arithmetic_error=str(error)))
        partial = dict(resources=resources, work=work.snapshot(), complete=False,
            phase=phase, reason=getattr(error, 'reason', type(error).__name__))
        ledger.add('tensor_metric_proposal_failures')
        ledger.event('tensor_metric_proposal_incomplete', failure_phase=phase,
            **{key: value for key, value in partial.items() if key != 'phase'})
        error.tensor_metric_receipt = partial
        if isinstance(error, IncompleteFit):
            error.receipt = dict(error.receipt, tensor_metric=partial)
        raise error


def _validate_tensor_proof(proof, *, tensor_config, config, field_spec, ledger, deadline):
    _closed(proof, {'schema', 'complete', 'status', 'dimensions', 'field_spec', 'tensor_config',
        'eta', 'permutation', 'old_state', 'geometry', 'solve', 'direction', 'resources',
        'work', 'qualifications'}, 'root')
    if (proof['schema'] != SCHEMA or proof['complete'] is not True
            or proof['status'] not in ('U_BLOCK_SMALL_COVECTOR', 'TENSOR_METRIC_DIRECTION')
            or proof['qualifications'] != QUALIFICATIONS or proof['field_spec'] != field_spec.to_dict()
            or proof['tensor_config'] != tensor_config.to_dict()
            or type(proof['eta']) not in (int, float) or proof['eta'] != config.operator_learning_rate):
        raise ValueError('Exact tensor proof contract/qualification required')
    for key, expected in (('tensor_config', tensor_config.to_dict()), ('field_spec', field_spec.to_dict())):
        _closed(proof[key], expected, key)
        if any(type(proof[key][name]) is not type(value) for name, value in expected.items()):
            raise ValueError('Exact tensor proof configuration field types required')
    dims = _dimensions(field_spec)
    _closed(proof['dimensions'], dims, 'dimensions')
    if proof['dimensions'] != dims or any(type(x) is not int for x in proof['dimensions'].values()):
        raise ValueError('Exact tensor proof dimensions required')
    c, d, k, m, f, p = (dims[x] for x in ('C', 'D', 'K', 'm', 'L', 'p'))
    if (c, k, m, field_spec.gene_count) != (config.morphotypes, config.rank, config.m, config.panel_size):
        raise ValueError('Tensor/field/original fit dimensions differ')
    # All dimension/resource checks precede O(p) permutation hashing. No giant
    # untrusted proof can request that traversal by merely supplying digests.
    if (p > 2**63-1 or 8*max(f*f, d*d, p, d*k, k*k) > field_spec.max_array_bytes
            or tensor_config.external_reserved_bytes <= 0
            or _metric_bytes(dims)+tensor_config.external_reserved_bytes > tensor_config.max_resident_bytes):
        raise ValueError('Tensor proof dimensions exceed prospective resource admission')
    resources = proof['resources']; _closed(resources, _RESOURCE_KEYS, 'resources')
    if (resources['meaning'] != 'KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION'
            or resources['opaque_reservation_is_caller_declared'] is not True):
        raise ValueError('Tensor resource meaning changed')
    for key, value in resources.items():
        if key not in ('meaning', 'opaque_reservation_is_caller_declared'):
            _integer(value, key)
    resource_sum = sum(resources[key] for key in ('known_model_bytes', 'known_engine_bytes',
        'known_bank_workspace_bytes', 'known_prepared_bytes',
        'live_gradient_bytes', 'upcoming_gradient_bytes', 'adam_and_snapshot_bytes',
        'manifold_proposal_bytes', 'inherited_workspace_bytes', 'metric_workspace_bytes',
        'metadata_bytes', 'hash_copy_bytes', 'external_reserved_bytes'))
    n, e, cases = (resources[x] for x in ('supports', 'edges', 'cases'))
    if (resources['external_reserved_bytes'] != tensor_config.external_reserved_bytes
            or resources['total_reserved_bytes'] != resource_sum or resource_sum > tensor_config.max_resident_bytes
            or resources['array_limit_bytes'] != field_spec.max_array_bytes
            or not 8*max(f*f, d*d, p, d*k, k*k) <= resources['max_array_payload_bytes'] <= field_spec.max_array_bytes
            or resources['metric_workspace_bytes'] != _metric_bytes(dims)
            or resources['operation_bound'] != _operation_bound(dims, n, e, cases)
            or resources['operation_bound'] > tensor_config.max_operations
            or cases < 2 or n < cases or resources['known_model_bytes'] <= 0
            or resources['max_case_supports'] < 1 or resources['max_case_edges'] > e
            or resources['image_embedding_dim'] < 1 or resources['row_block'] < 1 or resources['gene_block'] < 1
            or resources['known_prepared_bytes'] <= 0 or resources['upcoming_gradient_bytes'] <= 0
            or resources['known_engine_bytes'] <= 0
            or resources['known_bank_workspace_bytes'] != _bank_bytes(resources['image_embedding_dim'], resources['row_block'])
            or resources['max_array_payload_bytes'] < _native_max_array(dims, config, field_spec.gene_count,
                resources['max_case_supports'], resources['max_case_edges'], resources['image_embedding_dim'],
                resources['row_block'], resources['gene_block'])
            or resources['adam_and_snapshot_bytes'] < resources['known_model_bytes']
            or resources['manifold_proposal_bytes'] != 8*(12*p+12*field_spec.gene_count*d+12*c*(d-k)*k)
            or resources['metadata_bytes'] != 4096+512*(n+e+cases+p+f+d)
            or resources['hash_copy_bytes'] != 4*resources['max_array_payload_bytes']):
        raise ValueError('Tensor resource admission inconsistent')
    if resources['inherited_workspace_bytes'] != _inherited_bytes(dims, config,
            field_spec.gene_count, n, e, cases, resources['max_case_supports'],
            resources['image_embedding_dim'], resources['row_block'], resources['gene_block']):
        raise ValueError('Tensor complete-B native workspace reservation inconsistent')
    old = proof['old_state']
    _closed(old, {'preparation', 'B_case_ids', 'patient_N', 'prepared', 'U', 'S',
        'context_weight', 'context_bias', 'native_covector'}, 'old state')
    _sha(old['preparation']); _record(old['U'], (p,)); _record(old['native_covector'], (p,))
    _record(old['S'], (c, d-k, k)); _record(old['context_weight'], (c,)); _record(old['context_bias'], ())
    ids = old['B_case_ids']
    if (type(ids) is not list or len(ids) != cases or any(type(x) is not str or not x or len(x) > 512 for x in ids)
            or ids != sorted(set(ids)) or type(old['prepared']) is not list or len(old['prepared']) != cases
            or type(old['patient_N']) is not dict or len(old['patient_N']) < 2
            or any(type(x) is not str or not x or len(x) > 512 for x in old['patient_N'])):
        raise ValueError('Complete canonical tensor B roster required')
    actual = {}; n_count = e_count = max_n = max_e = 0
    for cid, row in zip(ids, old['prepared']):
        check_deadline(deadline)
        _closed(row, {'case_id', 'patient_id', 'supports', 'edges', 'identity', 'graph', 'inventory'}, 'prepared row')
        if (row['case_id'] != cid or type(row['patient_id']) is not str
                or not row['patient_id'] or len(row['patient_id']) > 512):
            raise ValueError('Tensor original patient/case identity mismatch')
        ns = _integer(row['supports'], 'original supports', 1)
        es = _integer(row['edges'], 'original edges')
        if 8*max(ns*c, es*3) > resources['max_array_payload_bytes']:
            raise ValueError('Tensor original inventory/graph exceeds array admission')
        n_count += ns; e_count += es
        max_n = max(max_n, ns); max_e = max(max_e, es)
        _sha(row['identity']); _sha(row['graph']); _record(row['inventory'], (ns, c))
        actual[row['patient_id']] = actual.get(row['patient_id'], 0)+ns
    if (n_count != n or e_count != e or max_n != resources['max_case_supports']
            or max_e != resources['max_case_edges'] or actual != old['patient_N']
            or any(type(v) is not int or v < 1 for v in old['patient_N'].values())):
        raise ValueError('Tensor complete patient support denominators differ')
    geometry = proof['geometry']
    _closed(geometry, {'A', 'B', 'T', 'trace_A', 'trace_B', 'trace_error_A', 'trace_error_B',
        'trace_limit', 'norm_A', 'norm_B', 'old_nu', 'P', 'Q'}, 'geometry')
    _record(geometry['A'], (f, f)); _record(geometry['B'], (d, d))
    for key in ('T', 'trace_A', 'trace_B', 'norm_A', 'norm_B', 'old_nu'):
        _number(geometry[key], key, positive=True)
    for key in ('trace_error_A', 'trace_error_B', 'trace_limit'):
        _number(geometry[key], key, nonnegative=True)
    if (geometry['old_nu'] < 1e-8
            or geometry['trace_limit'] != _mul(tensor_config.metric_rtol,
                max(geometry['T'], abs(geometry['trace_A']), abs(geometry['trace_B'])), 'trace limit')
            or geometry['trace_error_A'] != abs(geometry['trace_A']-geometry['T'])
            or geometry['trace_error_B'] != abs(geometry['trace_B']-geometry['T'])
            or geometry['trace_error_A'] > geometry['trace_limit']
            or geometry['trace_error_B'] > geometry['trace_limit']
            or geometry['norm_A'] > geometry['trace_A']+geometry['trace_limit']
            or geometry['norm_B'] > geometry['trace_B']+geometry['trace_limit']):
        raise ValueError('Tensor independent shared-T trace admission failed')
    for name, width in (('P', f), ('Q', d)):
        factor = geometry[name]; _closed(factor, _FACTOR_KEYS, name+' factor')
        for key in ('proposed', 'factor', 'actual'):
            _record(factor[key], (width, width))
        for key in ('norm', 'actual_norm', 'min_diagonal', 'trace'):
            _number(factor[key], name+' '+key, positive=True)
        for key in ('residual', 'limit', 'trace_deviation', 'trace_limit'):
            _number(factor[key], name+' '+key, nonnegative=True)
        if (factor['limit'] != _mul(tensor_config.metric_rtol, max(1., factor['norm']), 'factor limit')
                or factor['residual'] > factor['limit']
                or factor['trace_limit'] != _mul(tensor_config.metric_rtol, max(float(width), abs(factor['trace'])), 'factor trace limit')
                or factor['trace_deviation'] != abs(factor['trace']-width)
                or factor['trace_deviation'] > factor['trace_limit']
                or factor['norm'] > factor['trace']+factor['trace_limit']
                or abs(factor['actual_norm']-factor['norm']) > factor['residual']+factor['limit']):
            raise ValueError('Tensor factor/trace residual admission failed')
    solve = proof['solve']; _closed(solve, {'g', 'u'}, 'solve families')
    for family in ('g', 'u'):
        row = solve[family]; _closed(row, _SOLVE_KEYS, family+' solves')
        for key, value in row.items():
            _number(value, family+' '+key, nonnegative=True)
        expected = _solve_limits(tensor_config.metric_rtol, row['rhs_norm'], row['z_norm'],
            row['solution_norm'], geometry['P']['actual_norm'], geometry['Q']['actual_norm'])
        if (tuple(row[key] for key in ('P_limit', 'Q_limit', 'full_limit')) != expected
                or any(row[key+'_residual'] > row[key+'_limit'] for key in ('P', 'Q', 'full'))
                or (row['rhs_norm'] > 0 and (row['z_norm'] <= 0 or row['solution_norm'] <= 0))
                or (row['rhs_norm'] == 0 and any(value != 0 for value in row.values()))):
            raise ValueError('Tensor intermediate/two-sided solve admission failed')
    direction = proof['direction']; _closed(direction, _DIRECTION_KEYS, 'direction')
    signed = {'u_dot_g', 'u_dot_h', 'beta', 'radial_coefficient', 'g_dot_d', 'g_dot_d_lower', 'g_dot_d_upper'}
    for key, value in direction.items():
        _number(value, key, nonnegative=key not in signed)
    stationary = proof['status'] == 'U_BLOCK_SMALL_COVECTOR'
    if (direction['denominator'] <= 0 or direction['u_dot_b'] != direction['denominator']
            or direction['beta'] != _divide(direction['u_dot_h'], direction['u_dot_b'], 'KKT multiplier')
            or abs(direction['unit_norm']-1.) > 2e-9 or abs(direction['trial_norm']-1.) > 2e-9
            or solve['g']['rhs_norm'] != direction['gradient_norm']
            or solve['u']['rhs_norm'] != direction['unit_norm']
            or direction['stationary_threshold'] != _finite(tensor_config.stationary_atol+
                _mul(tensor_config.stationary_rtol, direction['gradient_norm'], 'stationary relative limit'), 'stationary limit')
            or stationary != (direction['projected_covector_norm'] <= direction['stationary_threshold'])
            or direction['correction_norm'] != _mul(abs(direction['radial_coefficient']), direction['unit_norm'], 'correction norm')
            or direction['correction_limit'] != _mul(tensor_config.tangent_rtol,
                max(1., direction['before_direction_norm']), 'correction limit')
            or direction['correction_norm'] > direction['correction_limit']
            or direction['tangent_limit'] != _mul(_mul(tensor_config.tangent_rtol,
                direction['unit_norm'], 'tangent limit'), direction['direction_norm'], 'tangent limit')
            or direction['tangent_residual'] > direction['tangent_limit']
            or not direction['g_dot_d_lower'] <= direction['g_dot_d'] <= direction['g_dot_d_upper']
            or direction['identity_discrepancy'] != abs(direction['g_dot_d']+direction['metric_energy'])):
        raise ValueError('Tensor global KKT/stationarity/sign diagnostic failed')
    if stationary:
        if any(direction[key] != 0 for key in ('before_direction_norm', 'direction_norm', 'radial_coefficient',
                'correction_norm', 'tangent_residual', 'tangent_limit', 'g_dot_d', 'g_dot_d_lower',
                'g_dot_d_upper', 'metric_energy', 'identity_discrepancy')):
            raise ValueError('Small U covector must preserve exact zero U direction')
    elif direction['direction_norm'] <= 0 or direction['metric_energy'] <= 0 or direction['g_dot_d_upper'] >= 0:
        raise ValueError('Strict outward negative tensor direction required')
    work = proof['work']; _closed(work, _WORK_KEYS, 'work')
    for key, value in work.items():
        if key == 'elapsed_seconds':
            _number(value, key, nonnegative=True)
        else:
            _integer(value, key)
    if (work['operation_bound'] != resources['operation_bound'] or work['operations'] > work['operation_bound']
            or work['factor_attempts'] != 2 or work['factor_returns'] != 2
            or work['triangular_rhs'] != 4*m*(f+d) or work['triangular_solves'] != 4*m*(f+d)
            or work['charts'] != n or work['context_evaluations'] != cases
            or work['graph_blocks'] != n+e or work['H_triangular_updates'] != n*d*(d+1)//2
            or work['A_triangular_updates'] != (n+e)*f*(f+1)//2
            or work['B_triangular_updates'] != n*d*(d+1)//2
            or work['old_nu_prepasses'] != 1 or work['retraction_attempts'] != 1
            or work['retraction_returns'] != 1
            or work['inherited_guard_payload_upper_bytes'] != 128*(resources['known_model_bytes']+resources['known_prepared_bytes'])
            or work['hash_bytes'] < 2*(8*(2*p+c*(d-k)*k+c+1+n*c)+40*e)+16*p+32*(f*f+d*d)):
        raise ValueError('Tensor complete finite work receipt inconsistent')
    perm = proof['permutation']; _closed(perm, {'recipe', 'roundtrip', 'forward', 'reverse'}, 'permutation')
    if perm['recipe'] != PERMUTATION or perm['roundtrip'] is not True:
        raise ValueError('Exact tensor coefficient permutation required')
    _record(perm['forward'], (p,), dtype='int64'); _record(perm['reverse'], (p,), dtype='int64')
    expected_forward, expected_reverse = _permutation_digests(field_spec, ledger=ledger, deadline=deadline)
    if perm['forward']['sha256'] != expected_forward or perm['reverse']['sha256'] != expected_reverse:
        raise ValueError('Tensor source/channel permutation digest differs')
    check_deadline(deadline)
    return True


def validate_tensor_proof(proof, *, tensor_config, config, field_spec, ledger=None, deadline=math.inf):
    """Pure closed proof validator, with cheap admission before permutation hash.

    Limits are derived again from recorded norms and canonical tolerances. This
    validates the finite diagnostic relationships, not arbitrary digest truth
    or an empirical RSS bound; the owned outer pipeline binds provenance.
    """
    if (type(tensor_config) is not TensorMetricConfig or type(config) is not FitConfig
            or type(field_spec) is not FieldSpec):
        raise TypeError('Owned tensor/fit/field proof contracts required')
    if ledger is not None and type(ledger) is not Ledger:
        raise TypeError('Owned optional tensor proof ledger required')
    check_deadline(deadline)
    if ledger is not None:
        ledger.add('tensor_metric_proof_validation_attempts')
    try:
        result = _validate_tensor_proof(proof, tensor_config=tensor_config, config=config,
            field_spec=field_spec, ledger=ledger, deadline=deadline)
    except (_ArithmeticError, OverflowError, ZeroDivisionError) as error:
        raise ValueError('Unrepresentable tensor proof arithmetic') from error
    if ledger is not None:
        ledger.add('tensor_metric_proof_validation_returns')
    return result
