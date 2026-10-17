"""Exact native-score gradients with one graph-free pass and bounded replay.

Only native N x G means are resident. In particular the unrestricted arm never
requires a J x G atom field. Sparse window contributions are partial COO arrays,
not independently normalized or validated SupportOperators.
"""
from dataclasses import dataclass
import inspect
import math
import numpy as np
import torch

from virtualst.he_st_measure_v001.operator import frozen_array
from virtualst.he_st_measure_v001.score import masked_score, masked_score_gradient, _parameters
from .contracts import charge


class ReplayMismatch(RuntimeError):
    status = 'REPLAY_MISMATCH'


class SelectedStateMismatch(RuntimeError):
    status = 'STALE_SELECTED_STATE'


@dataclass
class ForwardPass:
    mu: torch.Tensor
    S: object
    h: object
    chunks: list
    state_identity: str
    batch_identity: str
    objective: object = None


def _state(learner, ledger):
    method = learner.state_identity
    # Small constructed learners may implement the older no-argument method.
    if 'ledger' in inspect.signature(method).parameters:
        return method(ledger=ledger)
    return method()


def _version(learner, ledger):
    method = getattr(learner, 'state_version', None)
    if method is None:
        return _state(learner, ledger)  # small independent constructed learners
    return method(ledger=ledger) if 'ledger' in inspect.signature(method).parameters else method()


def _cpu64(value, shape=None, *, positive=False):
    if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
            or value.dtype != torch.float64 or (shape is not None and tuple(value.shape) != tuple(shape))
            or not bool(torch.isfinite(value).all()) or (positive and bool((value <= 0).any()))):
        raise ValueError('Expected finite aligned CPU64 tensor' + (' with positive entries' if positive else ''))
    return value


def _tensor_bytes(value):
    return value.numel() * value.element_size()


def _selected_bytes(learner):
    return sum(_tensor_bytes(p) for p in learner.parameters() if p.requires_grad)


def _reference_bytes(references):
    return (sum(_tensor_bytes(v) for v in references.values() if isinstance(v, torch.Tensor))
            if isinstance(references, dict) else 0)


def _base_bytes(learner, batch, caches):
    """Known resident inputs, parameters, existing gradients and prefix caches.

    This is a conservative allocation guard for this routine, not process RSS.
    Encoder implementations additionally guard their own live activation memory.
    """
    tensors, arrays = {}, {}
    for parameter in learner.parameters():
        tensors[id(parameter)] = parameter
        if parameter.grad is not None:
            tensors[id(parameter.grad)] = parameter.grad
    for buffer in learner.buffers():
        tensors[id(buffer)] = buffer
    for array in (batch.targets, batch.observed, batch.weights,
                  batch.operator.rows, batch.operator.cols, batch.operator.values):
        arrays[id(array)] = array
    for example in batch.examples:
        for array in (example.image.rgb, example.targets, example.observed, example.weights):
            arrays[id(array)] = array
        for array in example.image.geometry.arrays().values():
            arrays[id(array)] = array
    return (sum(_tensor_bytes(t) for t in tensors.values())
            + sum(a.nbytes for a in arrays.values())
            + sum(int(getattr(cache, 'nbytes', 0)) for cache in caches))


def _guard(budget, ledger, amount):
    amount = int(amount)
    budget.check(amount)
    if ledger is not None:
        ledger['streaming_peak_estimated_bytes'] = max(ledger.get('streaming_peak_estimated_bytes', 0), amount)


def _binding(learner, batch, caches, gene_chunk):
    if type(gene_chunk) is not int or gene_chunk < 1:
        raise ValueError('gene_chunk must be a positive integer')
    batch.validate_binding()
    if learner.arm not in ('profile', 'mil') or tuple(learner.gene_ids) != tuple(batch.gene_ids):
        raise ValueError('Shared native learner arm/panel mismatch')
    if len(caches) != len(batch.examples):
        raise ValueError('One cache per image required')


def _column_index(operator):
    order = np.argsort(operator.cols, kind='stable')
    pointers = np.zeros(operator.n_atoms + 1, dtype=np.int64)
    np.cumsum(np.bincount(operator.cols, minlength=operator.n_atoms), out=pointers[1:])
    return order, pointers


def _coo(operator, index, cols):
    order, pointers = index
    lengths = pointers[cols + 1] - pointers[cols]
    edges = np.concatenate([order[pointers[c]:pointers[c + 1]] for c in cols])
    local = np.repeat(np.arange(len(cols), dtype=np.int64), lengths)
    return (torch.tensor(operator.rows[edges].copy(), dtype=torch.int64),
            torch.tensor(local, dtype=torch.int64),
            torch.tensor(operator.values[edges].copy(), dtype=torch.float64))


def _columns(value, J, seen):
    cols = np.asarray(value)
    if (cols.dtype != np.int64 or cols.ndim != 1 or not len(cols)
            or np.any(cols < 0) or np.any(cols >= J) or len(np.unique(cols)) != len(cols)
            or np.any(seen[cols])):
        raise ValueError('Each global atom must occur exactly once in complete window chunks')
    seen[cols] = True
    return cols


def _h(value, count, width=None):
    _cpu64(value)
    if (value.ndim != 2 or value.shape[0] != count or value.shape[1] < 1
            or (width is not None and value.shape[1] != width)
            or not torch.equal(value[:, -1], torch.ones_like(value[:, -1]))):
        raise ValueError('Window h requires aligned CPU64 features and a final exact constant one')
    return value


def collect(learner, batch, caches, *, budget, ledger=None, retain_h=False, gene_chunk=32):
    """Evaluate fixed parameters without graphs, retaining CPU64 replay references.

    ``chunks`` always contains each window's immutable global atom columns and a
    detached cloned CPU64 h. ``h`` is a separate immutable J x d NumPy array only
    when retain_h=True, for the observed solver's fixed-feature calculation.
    """
    _binding(learner, batch, caches, gene_chunk)
    budget.check()
    op, G = batch.operator, len(batch.gene_ids)
    N, J = op.shape
    base = _base_bytes(learner, batch, caches)
    index_bytes = (op.nnz + J + 1) * 8
    resident = base + index_bytes + J
    width_native = learner.head.W.shape[1] if learner.arm == 'profile' else G
    resident += N * width_native * 8
    if learner.arm == 'profile':
        resident += N * G * 8 + width_native * G * 8
    _guard(budget, ledger, resident + J * 8 + _selected_bytes(learner))
    index, seen = _column_index(op), np.zeros(J, dtype=np.bool_)
    chunks, feature_bytes, width = [], 0, None
    state = _state(learner, ledger)
    with torch.no_grad():
        native = torch.zeros((N, width_native), dtype=torch.float64)
        for raw_cols, h in learner.iter_chunks(batch, caches, grad=False, budget=budget, ledger=ledger):
            cols = _columns(raw_cols, J, seen)
            _h(h, len(cols), width)
            width = h.shape[1]
            hb = _tensor_bytes(h)
            edge_count = int((index[1][cols + 1] - index[1][cols]).sum())
            field_width = width_native if learner.arm == 'profile' else min(G, gene_chunk)
            # Include h, its replay clone, indices and terminal COO gather products.
            temporary = 2 * hb + (len(cols) + 5 * edge_count) * 8
            temporary += (len(cols) + 2 * edge_count) * field_width * 8
            _guard(budget, ledger, resident + feature_bytes + temporary)
            rows, local, values = _coo(op, index, cols)
            if learner.arm == 'profile':
                charge(ledger, 'profile_collect_field_calls')
                fields = _cpu64(learner.head.fields(h), (len(cols), width_native), positive=True)
                native.index_add_(0, rows, fields.index_select(0, local) * values[:, None])
            else:
                for start in range(0, G, gene_chunk):
                    budget.check()
                    sl = slice(start, min(G, start + gene_chunk))
                    charge(ledger, 'MIL_collect_gene_chunks')
                    fields = _cpu64(learner.head.fields(h, sl), (len(cols), sl.stop - sl.start), positive=True)
                    native[:, sl].index_add_(0, rows, fields.index_select(0, local) * values[:, None])
            chunks.append((frozen_array(cols, np.int64), h.detach().clone()))
            feature_bytes += hb + cols.nbytes
            charge(ledger, 'collect_window_calls')
            charge(ledger, 'native_sparse_edges_collect', edge_count)
            del h, fields, rows, local, values
        if not bool(seen.all()):
            raise ValueError('Missing global atoms in complete window chunks')
        if learner.arm == 'profile':
            B = _cpu64(learner.head.profiles(), (width_native, G), positive=True)
            mu, S = native @ B, native
        else:
            mu, S = native, None
        _cpu64(mu, (N, G), positive=True)
    _guard(budget, ledger, resident + feature_bytes + _selected_bytes(learner))
    if _state(learner, ledger) != state:
        raise SelectedStateMismatch('Selected parameters changed during graph-free collection')
    full_h = None
    if retain_h:
        _guard(budget, ledger, resident + feature_bytes + 2 * J * width * 8)
        full_h = np.empty((J, width), dtype=np.float64)
        for cols, h in chunks:
            full_h[cols] = h.numpy()
        full_h = frozen_array(full_h)
    _guard(budget, ledger, resident + feature_bytes + (0 if full_h is None else full_h.nbytes))
    charge(ledger, 'collect_calls')
    return ForwardPass(mu.detach(), None if S is None else S.detach(), full_h, chunks, state, batch.identity)


def penalty(learner, references=None, image_ridge=0., head_ridge=0.):
    """Global lambda*sum squared displacement, with original fixed anchors.

    Only selected (requires_grad) image/fusion parameters and alpha/W (or D)
    receive ridge. Eta receives the profile prior, never a ridge. Conversion of
    selected image parameters to CPU64 remains in the differentiation graph.
    """
    if any(not math.isfinite(v) or v < 0 for v in (image_ridge, head_ridge)):
        raise ValueError('Ridge coefficients must be finite nonnegative')
    result = torch.zeros((), dtype=torch.float64)
    for name, parameter in learner.named_parameters():
        if not parameter.requires_grad:
            continue
        coefficient = (image_ridge if name.startswith('encoder.') else
                       head_ridge if name in ('head.alpha', 'head.W', 'head.D') else 0.)
        if not coefficient:
            continue
        if not isinstance(references, dict) or name not in references:
            raise ValueError('Original selected-parameter anchor required: ' + name)
        anchor = references[name]
        if (not isinstance(anchor, torch.Tensor) or anchor.device.type != 'cpu'
                or anchor.shape != parameter.shape or not anchor.is_floating_point()
                or anchor.requires_grad or not bool(torch.isfinite(anchor).all())):
            raise ValueError('Invalid detached original CPU anchor: ' + name)
        value = parameter.to(device='cpu', dtype=torch.float64)
        if not bool(torch.isfinite(value).all()):
            raise ValueError('Nonfinite selected parameter: ' + name)
        result = result + coefficient * (value - anchor.to(dtype=torch.float64)).square().sum()
    _cpu64(result, ())
    return result


def objective(learner, batch, forward, *, kappa=2., beta=.01, image_ridge=0.,
              head_ridge=0., references=None, budget=None, ledger=None):
    """The original masked objective, never a replay cotangent dot product."""
    _parameters(kappa, beta)
    if budget is not None:
        budget.check()
    if forward.batch_identity != batch.identity or forward.state_identity != _state(learner, ledger):
        raise SelectedStateMismatch('Forward prediction is not bound to this batch/current selected state')
    with torch.no_grad():
        B = learner.head.profiles() if learner.arm == 'profile' else None
        value = masked_score(forward.mu, batch, kappa=kappa, beta=beta if B is not None else 0., B=B,
                             neural_penalty=penalty(learner, references, image_ridge, head_ridge))
        result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite original objective')
    forward.objective = result
    charge(ledger, 'observed_objective_calls')
    return result


def _backward(value, budget, ledger, *, retain_graph=False, phase):
    if value.requires_grad:
        budget.consume('backwards')
        charge(ledger, 'backward_calls')
        charge(ledger, phase + '_backward_calls')
        value.backward(retain_graph=retain_graph)


def _adjoint_piece(rows, local, values, native, size):
    return torch.zeros((size, native.shape[1]), dtype=torch.float64).index_add_(
        0, local, native.index_select(0, rows) * values[:, None])


def two_pass_gradients(learner, batch, *, budget, caches=None, ledger=None,
                       kappa=2., beta=.01, image_ridge=0., head_ridge=0.,
                       references=None, gene_chunk=32):
    """Set exact fixed-state gradients; perform no update or optimizer mutation."""
    _parameters(kappa, beta)
    ledger = {} if ledger is None else ledger
    budget.check()
    selected_bytes = _selected_bytes(learner)
    reference_bytes = _reference_bytes(references)
    # Anchors and differentiable CPU64 parameter conversions also consume memory.
    initial_base = _base_bytes(learner, batch, () if caches is None else caches)
    _guard(budget, ledger, initial_base + reference_bytes + 8 * selected_bytes)
    # Validate anchors before any expensive forward or clearing previous gradients.
    with torch.no_grad():
        penalty(learner, references, image_ridge, head_ridge)
    learner.zero_grad(set_to_none=True)
    charge(ledger, 'gradient_clear_calls')
    if caches is None:
        caches = learner.make_caches(batch, budget=budget, ledger=ledger)
    caches = tuple(caches)
    _binding(learner, batch, caches, gene_chunk)
    forward = collect(learner, batch, caches, budget=budget, ledger=ledger, gene_chunk=gene_chunk)
    forward_bytes = sum(_tensor_bytes(h) + cols.nbytes for cols, h in forward.chunks)
    forward_bytes += _tensor_bytes(forward.mu) + (0 if forward.S is None else _tensor_bytes(forward.S))
    preflight = _base_bytes(learner, batch, caches) + reference_bytes + forward_bytes
    preflight += 8 * _tensor_bytes(forward.mu) + (batch.operator.nnz + batch.operator.n_atoms + 1) * 8
    _guard(budget, ledger, preflight + 8 * selected_bytes)
    value = objective(learner, batch, forward, kappa=kappa, beta=beta,
        image_ridge=image_ridge, head_ridge=head_ridge, references=references, budget=budget, ledger=ledger)
    data_loss = float(masked_score(forward.mu, batch, kappa=kappa))
    charge(ledger, 'native_score_value_calls', 2)  # original objective plus data-only value
    _guard(budget, ledger, preflight)
    g = torch.tensor(masked_score_gradient(forward.mu.numpy(), batch, kappa=kappa), dtype=torch.float64)
    charge(ledger, 'native_score_derivative_calls')
    op, G = batch.operator, len(batch.gene_ids)
    index = _column_index(op)
    base = _base_bytes(learner, batch, caches) + reference_bytes
    resident = base + sum(_tensor_bytes(h) + cols.nbytes for cols, h in forward.chunks)
    resident += _tensor_bytes(forward.mu) + _tensor_bytes(g) + sum(x.nbytes for x in index)
    if forward.S is not None:
        resident += _tensor_bytes(forward.S)
    if learner.arm == 'profile':
        with torch.no_grad():
            B = _cpu64(learner.head.profiles(), positive=True)
            native_cotangent = g @ B.T
            profile_cotangent = forward.S.T @ g
        resident += _tensor_bytes(B) + _tensor_bytes(native_cotangent) + _tensor_bytes(profile_cotangent)
    _guard(budget, ledger, resident)
    _guard(budget, ledger, resident + selected_bytes)
    if _state(learner, ledger) != forward.state_identity:
        raise SelectedStateMismatch('Selected state changed before replay')
    replay_version = _version(learner, ledger)
    replay_count = 0
    for raw_cols, h in learner.iter_chunks(batch, caches, grad=True, budget=budget, ledger=ledger):
        if replay_count >= len(forward.chunks):
            raise ReplayMismatch('Replay supplied an extra window')
        reference_cols, reference_h = forward.chunks[replay_count]
        cols = np.asarray(raw_cols)
        _h(h, len(reference_cols), reference_h.shape[1])
        if (cols.dtype != np.int64 or not np.array_equal(cols, reference_cols)
                or not torch.allclose(h.detach(), reference_h, atol=budget.replay_atol, rtol=budget.replay_rtol)):
            raise ReplayMismatch('Window ownership/order or fixed-state CPU64 h changed')
        edge_count = int((index[1][cols + 1] - index[1][cols]).sum())
        width = B.shape[0] if learner.arm == 'profile' else min(G, gene_chunk)
        temporary = _tensor_bytes(h) + (len(cols) + 5 * edge_count) * 8
        temporary += (3 * len(cols) + 2 * edge_count) * width * 8
        # Selected gradients can appear after the first actual backward.
        _guard(budget, ledger, resident + temporary + 2 * selected_bytes)
        if _version(learner, ledger) != replay_version:
            raise SelectedStateMismatch('Selected state changed during replay')
        rows, local, values = _coo(op, index, cols)
        if learner.arm == 'profile':
            cotangent = _adjoint_piece(rows, local, values, native_cotangent, len(cols)).detach()
            charge(ledger, 'profile_replay_field_calls')
            fields = _cpu64(learner.head.fields(h), cotangent.shape, positive=True)
            replay_dot = (fields * cotangent).sum()
            _backward(replay_dot, budget, ledger, phase='replay')
            del fields, replay_dot, cotangent
        else:
            for start in range(0, G, gene_chunk):
                budget.check()
                sl = slice(start, min(G, start + gene_chunk))
                cotangent = _adjoint_piece(rows, local, values, g[:, sl], len(cols)).detach()
                charge(ledger, 'MIL_replay_gene_chunks')
                fields = _cpu64(learner.head.fields(h, sl), cotangent.shape, positive=True)
                replay_dot = (fields * cotangent).sum()
                _backward(replay_dot, budget, ledger, retain_graph=sl.stop < G, phase='replay')
                del fields, replay_dot, cotangent
        replay_count += 1
        charge(ledger, 'replay_window_calls')
        charge(ledger, 'native_sparse_edges_replay', edge_count)
        del h, rows, local, values
    if replay_count != len(forward.chunks):
        raise ReplayMismatch('Replay omitted a complete window')
    if _state(learner, ledger) != forward.state_identity:
        raise SelectedStateMismatch('Selected state changed after replay')
    _guard(budget, ledger, resident + 8 * selected_bytes)
    global_term = penalty(learner, references, image_ridge, head_ridge)
    if learner.arm == 'profile':
        live_B = _cpu64(learner.head.profiles(), profile_cotangent.shape, positive=True)
        global_term = global_term + (live_B * profile_cotangent.detach()).sum() - beta * live_B.log().sum()
    _backward(global_term, budget, ledger, phase='global')
    charge(ledger, 'global_penalty_terms')
    norms = {}
    for name, parameter in learner.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                raise ValueError('Nonfinite selected gradient: ' + name)
            norms[name] = 0. if parameter.grad is None else float(parameter.grad.detach().double().norm())
    budget.check()
    return dict(objective=value, data_loss=data_loss, gradient_norms=norms,
                forward=forward, caches=caches, ledger=ledger)
