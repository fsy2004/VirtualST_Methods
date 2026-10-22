"""A1 scalar-cut replay of the unchanged whole-B field response energy.

The scalar tape preserves original division/addition/sqrt operations. Response
graphs are captured without grad, then rebuilt and reversed one case at a time.
Admission deliberately retains the frozen tensor SUM_N/E bound; this module
does not certify a larger B, measured RSS, backend workspace or throughput.
"""
from __future__ import annotations

import math
import time

import torch

from .contracts import EnergyReplayConfig
from virtualst.native_response_tensor_metric_v001.contracts import TensorMetricConfig
from virtualst.native_response_tensor_metric_v001.metric import (
    preflight_tensor_resources, _RESOURCE_KEYS as _TENSOR_RESOURCE_KEYS,
    _dimensions, _metric_bytes, _operation_bound, _inherited_bytes, _bank_bytes,
    _native_max_array)
from virtualst.native_response_field_v001.contracts import FieldSpec, cpu64
from virtualst.native_response_field_v001.model import FieldResidualPredictor
from virtualst.native_response_field_v001.operator import (
    field_raw_blocks, _prepared_shape, _graph_size, _raw_bounds, _energy_bounds)
from virtualst.native_response_optimized_v001.operator import (
    reference_energy, _graph as _original_graph)
from virtualst.native_response_optimized_v001.learning import _residual_case
from virtualst.native_response_optimized_v001.contracts import (
    FitConfig, Limits, Ledger, IncompleteFit, check_deadline, stable_id,
    tensor_record, canonical)
from virtualst.native_response_optimized_v001.preparation import PreparedCase, plain


SCHEMA = 'virtualst.energy_replay.proof.v001'
RECIPE = 'ORIGINAL_SCALAR_DIVIDE_FIRST_SEQUENTIAL_ADD_SQRT_CASE_REPLAY_v001'
RESOURCE_POLICY = 'A1_FROZEN_SUM_ADMISSION'
REPLAY_HOOK_STAGE = 'before_replay_identity_check'
SOURCE_FILES = 39
SOURCE_FILE_LIMIT = 16*1024*1024
QUALIFICATIONS = [
    'ORIGINAL_WHOLE_CASE_NUISANCE_AND_FINITE_NATIVE_ADJOINT',
    'SCALAR_CUT_ORIGINAL_DIVISION_ADDITION_SQRT_TAPE',
    'EXACT_CPU64_CAPTURE_REPLAY_ENERGY_EQUALITY_OR_INCOMPLETE',
    'REVERSE_SORTED_CASE_REPLAY_ACCUMULATION_NOT_BITWISE_GRADIENT_IDENTITY',
    'ZERO_SEEDS_AND_ZERO_CASE_ENERGIES_ARE_NOT_SKIPPED',
    'FROZEN_SUM_N_E_ADMISSION_NO_LARGER_B_OR_RSS_CLAIM',
    'SOURCE_RAW_HASH_COPY_METADATA_AND_SCALAR_RESERVATION_EXPLICIT',
    'OPAQUE_AUTOGRAD_AST_LIBRARY_ALLOCATOR_WORKSPACE_CALLER_RESERVED',
    'NO_SPEED_EFFICACY_CAUSAL_OPTIMUM_OR_HISTORICAL_EXECUTION_CERTIFICATE',
]
_ROOT = {'schema', 'complete', 'recipe', 'resource_policy', 'energy_config',
    'tensor_config', 'field_spec', 'config', 'old_state', 'native_order',
    'energy_order', 'replay_order', 'nu', 'kappa', 'cases', 'gradient_records',
    'resources', 'work', 'qualifications'}
_OLD = {'preparation', 'B_case_ids', 'patient_N', 'prepared', 'parameters',
    'buffers', 'flags', 'modes', 'source_pins'}
_CASE = {'case_id', 'patient_id', 'supports', 'denominator', 'energy',
    'replayed_energy', 'scalar_upstream'}
_PREPARED = {'case_id', 'patient_id', 'supports', 'edges', 'identity', 'graph', 'inventory'}
_RESOURCE_KEYS = {'meaning', 'frozen_tensor', 'scalar_tape_bytes',
    'fingerprint_payload_bytes', 'fingerprint_copy_bytes', 'source_manifest_bytes',
    'metadata_bytes', 'extra_reserved_bytes', 'total_reserved_bytes',
    'max_array_payload_bytes', 'max_extra_bytes', 'max_resident_bytes', 'max_cases',
    'case_count', 'parameter_count', 'buffer_count', 'module_count',
    'source_file_count', 'opaque_bookkeeping_is_caller_declared'}
_WORK_KEYS = {'capture_attempts', 'capture_returns', 'native_attempts',
    'native_returns', 'scalar_backward_attempts', 'scalar_backward_returns',
    'replay_attempts', 'replay_returns', 'fingerprint_attempts',
    'fingerprint_returns', 'source_checks', 'energy_equality_attempts',
    'energy_equality_returns', 'gradient_records', 'hash_bytes', 'elapsed_seconds'}


def _size(value):
    if type(value) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError('Owned tensor payload required')
    return value.numel()*value.element_size()


def _name(value):
    if type(value) is not str or len(value) > 512 or '\x00' in value:
        raise ValueError('Bounded original named-state identifier required')
    return value


def _ids(values, name):
    if (type(values) is not list or not values
            or any(type(v) is not str or not v or len(v) > 512 for v in values)
            or len(set(values)) != len(values)):
        raise ValueError('Unique bounded '+name+' required')
    return values


def _closed(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError('Closed energy replay '+name+' required')


def _same_plain(left, right):
    """JSON equality with exact bool/int/float/container types preserved."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(_same_plain(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same_plain(a, b) for a, b in zip(left, right))
    return left == right


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**63-1:
        raise ValueError('Bounded integer energy replay '+name+' required')
    return value


def _number(value, name, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite energy replay '+name+' required')
    if minimum is not None and value < minimum:
        raise ValueError('Energy replay '+name+' outside domain')
    return value


def _sha(value):
    if (type(value) is not str or len(value) != 64
            or any(c not in '0123456789abcdef' for c in value)):
        raise ValueError('Canonical replay SHA256 required')


_ITEMSIZE = {'float64': 8, 'float32': 4, 'float16': 2, 'bfloat16': 2,
    'int64': 8, 'int32': 4, 'int16': 2, 'int8': 1, 'uint8': 1, 'bool': 1}


def _record(value, *, shape=None, dtype=None):
    _closed(value, {'dtype', 'shape', 'sha256'}, 'tensor record')
    if (value['dtype'] not in _ITEMSIZE or type(value['shape']) is not list
            or len(value['shape']) > 8):
        raise ValueError('Bounded replay tensor shape/dtype required')
    for n in value['shape']:
        _integer(n, 'tensor dimension')
    if shape is not None and value['shape'] != list(shape):
        raise ValueError('Replay tensor dimensions differ')
    if dtype is not None and value['dtype'] != dtype:
        raise ValueError('Replay tensor dtype differs')
    _sha(value['sha256'])
    return math.prod(value['shape'])*_ITEMSIZE[value['dtype']]


def _reserve(frozen, *, parameters, buffers, modules, energy_config, tensor_config):
    cases = frozen['cases']
    scalar = 65536+4096*cases
    copy = 4*frozen['max_array_payload_bytes']
    # current_source_pins authenticates frozen layers before retaining the five
    # NEW raw sources. AST/library object bookkeeping is opaque, separately
    # included in the positive original caller-declared external reservation.
    sources = 6*SOURCE_FILE_LIMIT+4096*SOURCE_FILES
    metadata = 65536+32768*cases+8192*(parameters+buffers+modules)+16384*SOURCE_FILES
    extra = scalar+copy+sources+metadata
    return dict(meaning='KNOWN_EXTRA_PLUS_FROZEN_TENSOR_CALLER_RESERVATION',
        frozen_tensor=frozen, scalar_tape_bytes=scalar,
        fingerprint_payload_bytes=frozen['known_model_bytes']+frozen['known_prepared_bytes'],
        fingerprint_copy_bytes=copy, source_manifest_bytes=sources, metadata_bytes=metadata,
        extra_reserved_bytes=extra, total_reserved_bytes=frozen['total_reserved_bytes']+extra,
        max_array_payload_bytes=max(frozen['max_array_payload_bytes'], 8*cases),
        max_extra_bytes=energy_config.max_extra_bytes,
        max_resident_bytes=tensor_config.max_resident_bytes,
        max_cases=energy_config.max_cases, case_count=cases,
        parameter_count=parameters, buffer_count=buffers, module_count=modules,
        source_file_count=SOURCE_FILES, opaque_bookkeeping_is_caller_declared=True)


def preflight_energy_resources(model, prepared, *, tensor_config, energy_config,
                               config, limits, ledger, deadline):
    """Actual frozen admission plus explicit extra; no guards/hash/snapshots.

    Only shapes/names/numel are examined before either budget can reject. The
    unchanged frozen preflight still admits complete-B graph retention. No
    memory reduction is taken as additional capacity in this A1 release.
    """
    if type(energy_config) is not EnergyReplayConfig:
        raise TypeError('Owned energy replay configuration required')
    frozen = preflight_tensor_resources(model, prepared, tensor_config=tensor_config,
        config=config, limits=limits, ledger=ledger, deadline=deadline)
    ledger.add('energy_replay_resource_preflight_attempts')
    counts = []
    for rows in (model.named_parameters(), model.named_buffers(), model.named_modules()):
        count = 0
        for name, value in rows:
            check_deadline(deadline); _name(name); count += 1
            if count > 65536:
                raise ValueError('Bounded original model state inventory required')
            if type(value) in (torch.Tensor, torch.nn.Parameter):
                if value.ndim > 8 or any(n > 2**63-1 for n in value.shape):
                    raise ValueError('Bounded original tensor dimensions required')
        counts.append(count)
    result = _reserve(frozen, parameters=counts[0], buffers=counts[1], modules=counts[2],
        energy_config=energy_config, tensor_config=tensor_config)
    if (result['case_count'] > energy_config.max_cases
            or result['extra_reserved_bytes'] > energy_config.max_extra_bytes
            or result['total_reserved_bytes'] > tensor_config.max_resident_bytes
            or result['max_array_payload_bytes'] > limits.max_array_bytes):
        ledger.event('ENERGY_REPLAY_RESOURCE_REJECTED', resources=result)
        raise IncompleteFit('INCOMPLETE_ENERGY_REPLAY_BUDGET', dict(resources=result))
    ledger.add('energy_replay_resource_preflight_returns')
    ledger.event('ENERGY_REPLAY_RESOURCE_ADMITTED', resources=result)
    return result


class _Work:
    def __init__(self, ledger, deadline):
        self.ledger, self.deadline, self.started = ledger, deadline, time.monotonic()
        self.values = {key: 0 for key in _WORK_KEYS if key != 'elapsed_seconds'}

    def add(self, key, value=1):
        check_deadline(self.deadline)
        if key not in self.values or type(value) is not int or value < 0:
            raise ValueError('Explicit nonnegative energy replay work required')
        self.values[key] += value
        self.ledger.add('energy_replay_'+key, value)

    def snapshot(self):
        return dict(self.values, elapsed_seconds=time.monotonic()-self.started)


def _source_pins(work):
    # Deliberately runtime-local: no package copy, relabeled proof or hidden
    # source snapshot. Authoring this source does not invoke this function.
    from .persistence import current_source_pins
    work.add('source_checks')
    return current_source_pins(ledger=work.ledger, deadline=work.deadline)


def _fingerprint(model, prepared, work):
    """Bind values/flags/modes/preparation/source; gradients may accumulate."""
    work.add('fingerprint_attempts')
    model._field_guard(); model._prepared_B(prepared)
    def record(value):
        work.add('hash_bytes', _size(value))
        return tensor_record(value)
    parameters = {name: record(value) for name, value in model.named_parameters()}
    buffers = {name: record(value) for name, value in model.named_buffers()}
    cases = []
    for cid in model.prep.B_case_ids:
        check_deadline(work.deadline); pc = prepared[cid]
        cases.append(dict(case_id=cid, patient_id=pc.patient_id, supports=pc.n_supports,
            edges=pc.graph['sender'].numel(), identity=pc.identity,
            graph=stable_id({key: record(value) if type(value) is torch.Tensor else value
                for key, value in pc.graph.items()}), inventory=record(pc.inventory)))
    result = dict(preparation=model.prep.identity, B_case_ids=list(model.prep.B_case_ids),
        patient_N=dict(model.prep.patient_N), prepared=cases, parameters=parameters,
        buffers=buffers, flags={name: bool(value.requires_grad) for name, value in model.named_parameters()},
        modes={name: bool(value.training) for name, value in model.named_modules()},
        source_pins=_source_pins(work))
    work.add('fingerprint_returns')
    return result


def _identity(model, prepared, tape):
    if (model.mode != 'inverse' or _private_contract(model) != tape.private_contract
            or _fingerprint(model, prepared, tape.work) != tape.old_state):
        raise ValueError('Energy replay old parameters/buffers/flags/modes/preparation/source changed')


def _private_contract(model):
    # Device and mutable execution configuration have no extra public old-state
    # schema fields. Bind them privately throughout this transaction as well.
    return dict(config=model.config.to_dict(), field_spec=model.field_spec.to_dict(),
        field_config=model.field_config.to_dict(), image_spec=plain(model._engine.image_spec),
        devices={name: str(value.device) for name, value in
            (*model.named_parameters(), *model.named_buffers())})


def _validate_complete_B(model, prepared, *, deadline):
    """Original global_field_scale validation order before any response call."""
    spec, B_case_ids, patient_N = model.field_spec, model.prep.B_case_ids, model.prep.patient_N
    if type(spec) is not FieldSpec:
        raise TypeError('Owned FieldSpec required')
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
        check_deadline(deadline)
        pc = prepared[cid]; n = _prepared_shape(pc, spec)
        if (getattr(pc, 'case_id', None) != cid
                or getattr(getattr(pc, 'hcase', None), 'case_id', None) != cid):
            raise ValueError('Original prepared-B case identity mismatch')
        patient = getattr(pc, 'patient_id', None)
        if type(patient) is not str or not patient or len(patient) > 512:
            raise ValueError('Conservative original B patient identity required')
        actual[patient] = actual.get(patient, 0)+n
        e = _graph_size(pc.graph, n, spec)
        _raw_bounds(n, e, spec); _energy_bounds(n, e, spec)
        cpu64(pc.nuisance, (n, spec.channels, spec.channels+3), 'fixed complete nuisance')
        if pc.nuisance.requires_grad:
            raise ValueError('Reference nuisance must be fixed detached H-only state')
        _original_graph(pc.graph, n)
    if (set(patient_N) != set(actual)
            or any(type(value) is not int or value < 1 for value in patient_N.values())
            or patient_N != actual):
        raise ValueError('Complete original whole-patient support denominators required')
    return tuple(sorted(ids))


class _ScaleTape:
    """Transaction-private scalar tensors; never inserted into public proof."""
    def __init__(self, *, old_state, resources, work, config, tensor_config, energy_config, private_contract):
        self.old_state, self.resources, self.work = old_state, resources, work
        self.config, self.tensor_config, self.energy_config = config, tensor_config, energy_config
        self.private_contract = private_contract
        self.leaves, self.rows, self.nu = {}, [], None
        self.phase = 'capture_validation'


def _failure(error, tape, ledger, phase):
    receipt = dict(schema=SCHEMA, complete=False, failure_phase=phase,
        failure=dict(type=type(error).__name__, message=str(error)[:1000]),
        recipe=RECIPE, resource_policy=RESOURCE_POLICY,
        work=None if tape is None else tape.work.snapshot(),
        cases=[] if tape is None else plain(tape.rows),
        resources=None if tape is None else tape.resources)
    # Preserve original type/cause/solver receipt. Additional metadata is plain
    # JSON and intentionally does not replace an existing IncompleteFit.receipt.
    try:
        error.energy_replay_receipt = plain(receipt)
        ledger.event('ENERGY_REPLAY_FAILURE', failure_phase=phase, receipt=receipt)
    except BaseException as record_error:
        error.add_note('Energy replay failure recording error: '+repr(record_error))


def _has_failure_receipt(error):
    value = getattr(error, 'energy_replay_receipt', None)
    if (type(value) is not dict or value.get('schema') != SCHEMA
            or value.get('complete') is not False
            or type(value.get('failure_phase')) is not str
            or type(value.get('failure')) is not dict):
        return False
    try:
        canonical(value)
    except (ValueError, TypeError):
        return False
    return True


def capture_scale_tape(model, prepared, *, tensor_config, energy_config, config,
                       limits, ledger, deadline):
    """Capture detached exact energies and return a private small scalar tape."""
    tape = None; phase = 'resource_preflight'
    try:
        resources = preflight_energy_resources(model, prepared, tensor_config=tensor_config,
            energy_config=energy_config, config=config, limits=limits, ledger=ledger, deadline=deadline)
        if model.mode != 'inverse':
            raise ValueError('Original native field inverse mode required')
        phase = 'capture_validation'
        model._field_guard(); model._prepared_B(prepared)
        energy_order = _validate_complete_B(model, prepared, deadline=deadline)
        work = _Work(ledger, deadline)
        old_state = _fingerprint(model, prepared, work)
        tape = _ScaleTape(old_state=old_state, resources=resources, work=work,
            config=config, tensor_config=tensor_config, energy_config=energy_config,
            private_contract=_private_contract(model))
        total = None; P = len(model.prep.patient_N)
        for cid in energy_order:
            phase = 'capture_case'; tape.phase = phase
            check_deadline(deadline); pc = prepared[cid]; work.add('capture_attempts')
            with torch.no_grad():
                own, edge, frames = field_raw_blocks(pc, model.S, model.U,
                    model.context_weight, model.context_bias, spec=model.field_spec)
                energy = reference_energy(own, edge, pc.graph, pc.nuisance)
                value = energy.detach().clone()
            # No response/frame graph or tensor survives this iteration.
            del own, edge, frames, energy
            leaf = value.requires_grad_(True)
            denominator = P*model.prep.patient_N[pc.patient_id]*model.field_spec.local_dim
            term = leaf/denominator
            total = term if total is None else total+term
            tape.leaves[cid] = leaf
            tape.rows.append(dict(case_id=cid, patient_id=pc.patient_id,
                supports=pc.n_supports, denominator=denominator, energy=float(value.detach()),
                replayed_energy=None, scalar_upstream=None))
            work.add('capture_returns')
        phase = 'scalar_scale'; tape.phase = phase
        if not bool(torch.isfinite(total.detach())) or float(total.detach()) < 1e-16:
            raise FloatingPointError('B-global field energy below nu>=1e-8; no clamp or retry')
        tape.nu = torch.sqrt(total)
        if not bool(torch.isfinite(tape.nu.detach())) or float(tape.nu.detach()) < 1e-8:
            raise FloatingPointError('Invalid B-global field response unit')
        ledger.add('B_energy_prepasses')
        return tape
    except BaseException as error:
        _failure(error, tape, ledger, phase)
        raise


def _replay_cases(model, prepared, tape, *, ledger, deadline, replay_hook):
    """Rebuild/reverse exactly one original case-energy graph per true seed."""
    if type(tape) is not _ScaleTape or ledger is not tape.work.ledger or deadline != tape.work.deadline:
        raise TypeError('Owned transaction-private scalar tape/execution required')
    rows = {row['case_id']: row for row in tape.rows}
    for cid in reversed(sorted(tape.leaves)):
        tape.phase = 'replay_hook'; check_deadline(deadline)
        if replay_hook is not None:
            replay_hook(REPLAY_HOOK_STAGE, cid, model)
        tape.phase = 'replay_identity'; _identity(model, prepared, tape)
        seed = tape.leaves[cid].grad
        if seed is None or seed.shape != torch.Size([]) or not bool(torch.isfinite(seed)):
            raise IncompleteFit('Missing/nonfinite true scalar energy adjoint')
        rows[cid]['scalar_upstream'] = float(seed.detach())
        tape.phase = 'replay_case'; tape.work.add('replay_attempts')
        ledger.event('ENERGY_REPLAY_CASE_ENTRY', case_id=cid)
        pc = prepared[cid]
        own, edge, frames = field_raw_blocks(pc, model.S, model.U,
            model.context_weight, model.context_bias, spec=model.field_spec)
        energy = reference_energy(own, edge, pc.graph, pc.nuisance)
        tape.work.add('energy_equality_attempts')
        value = float(energy.detach())
        if value != rows[cid]['energy']:
            raise FloatingPointError('Exact captured/replayed CPU64 case energy mismatch')
        tape.work.add('energy_equality_returns')
        # A zero seed/case still invokes the unchanged complete energy VJP.
        torch.autograd.backward(energy, seed.detach())
        rows[cid]['replayed_energy'] = value
        del energy, own, edge, frames, seed
        tape.work.add('replay_returns')
        ledger.event('ENERGY_REPLAY_CASE_RETURN', case_id=cid)


def replay_scale_case_vjps(model, prepared, tape, *, ledger, deadline, replay_hook=None):
    """Public private-tape operation retaining its original failure and receipt."""
    try:
        return _replay_cases(model, prepared, tape, ledger=ledger, deadline=deadline,
            replay_hook=replay_hook)
    except BaseException as error:
        phase = tape.phase if type(tape) is _ScaleTape else 'replay_admission'
        _failure(error, tape if type(tape) is _ScaleTape else None, ledger, phase)
        raise


def native_backward_replay(model, prepared, bank, session, *, tensor_config,
                           energy_config, config, limits, ledger, deadline,
                           replay_hook=None):
    """Original serial native reversal plus source-exact scalar-cut energy VJP."""
    tape = None; phase = 'capture'
    try:
        tape = capture_scale_tape(model, prepared, tensor_config=tensor_config,
            energy_config=energy_config, config=config, limits=limits, ledger=ledger, deadline=deadline)
        # ONE distinct shared native leaf. It is not any scalar energy leaf or
        # the scalar tape's sqrt result, so native graphs never retain that tape.
        nu = tape.nu.detach().clone().requires_grad_(True)
        total = 0.; reports = []
        for cid in model.prep.B_case_ids:
            phase = 'native_identity'; tape.phase = phase; _identity(model, prepared, tape)
            phase = 'native_case'; tape.phase = phase; tape.work.add('native_attempts')
            loss, report = _residual_case(model, prepared[cid], bank, session,
                limits, ledger, deadline, nu, backward=True)
            total += loss; reports.append(report); tape.work.add('native_returns')
        phase = 'scalar_backward'; tape.phase = phase
        if nu.grad is None or not bool(torch.isfinite(nu.grad)):
            raise IncompleteFit('Missing/nonfinite global scale adjoint')
        kappa = float(nu.grad.detach()); tape.work.add('scalar_backward_attempts')
        torch.autograd.backward(tape.nu, nu.grad.detach())
        tape.work.add('scalar_backward_returns')
        phase = 'energy_replay'
        replay_scale_case_vjps(model, prepared, tape, ledger=ledger,
            deadline=deadline, replay_hook=replay_hook)
        phase = 'final_identity'; tape.phase = phase; _identity(model, prepared, tape)
        phase = 'gradient_records'; tape.phase = phase
        gradients = {}
        for name, parameter in model.named_parameters():
            check_deadline(deadline)
            if parameter.grad is not None:
                if not bool(torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError('Nonfinite full native energy gradient '+name)
                gradients[name] = tensor_record(parameter.grad)
                tape.work.add('hash_bytes', _size(parameter.grad))
            else:
                gradients[name] = None
            tape.work.add('gradient_records')
        if not math.isfinite(total):
            raise FloatingPointError('Nonfinite complete native replay risk')
        proof = dict(schema=SCHEMA, complete=True, recipe=RECIPE,
            resource_policy=RESOURCE_POLICY, energy_config=energy_config.to_dict(),
            tensor_config=tensor_config.to_dict(), field_spec=model.field_spec.to_dict(),
            config=config.to_dict(), old_state=tape.old_state,
            native_order=list(model.prep.B_case_ids), energy_order=sorted(tape.leaves),
            replay_order=list(reversed(sorted(tape.leaves))), nu=float(nu.detach()),
            kappa=kappa, cases=plain(tape.rows), gradient_records=gradients,
            resources=tape.resources, work=tape.work.snapshot(), qualifications=list(QUALIFICATIONS))
        validate_replay_proof(proof, tensor_config=tensor_config,
            energy_config=energy_config, config=config, field_spec=model.field_spec,
            ledger=ledger, deadline=deadline)
        ledger.add('B_energy_global_VJP_passes')
        ledger.event('ENERGY_REPLAY_BACKWARD_RETURN', nu=proof['nu'], kappa=kappa,
            energy_order=proof['energy_order'], replay_order=proof['replay_order'])
        return total, reports, proof
    except BaseException as error:
        if tape is not None and phase == 'energy_replay':
            phase = tape.phase
        if not _has_failure_receipt(error):
            _failure(error, tape, ledger, phase)
        raise


def _validate_sources(value):
    if type(value) is not list or len(value) != SOURCE_FILES:
        raise ValueError('Complete bounded 39-file replay source closure required')
    paths = []
    for row in value:
        _closed(row, {'path', 'bytes', 'sha256'}, 'source row')
        path = row['path']
        if (type(path) is not str or not path.startswith('src/virtualst/')
                or not path.endswith('.py') or len(path) > 512 or '\\' in path
                or any(part in ('', '.', '..') for part in path.split('/'))):
            raise ValueError('Canonical bounded replay source path required')
        if not 1 <= _integer(row['bytes'], 'source bytes') <= SOURCE_FILE_LIMIT:
            raise ValueError('Bounded replay source bytes required')
        _sha(row['sha256']); paths.append(path)
    if paths != sorted(set(paths)):
        raise ValueError('Sorted unique full source closure required')
    own = 'src/virtualst/native_response_energy_replay_v001/'
    expected = {own+name for name in ('__init__.py', 'contracts.py', 'backward.py', 'learning.py', 'persistence.py')}
    if {path for path in paths if path.startswith(own)} != expected:
        raise ValueError('Exact five owned replay sources required')


def _validate_resources(value, old, *, tensor_config, energy_config, config, spec):
    _closed(value, _RESOURCE_KEYS, 'resources')
    frozen = value['frozen_tensor']; _closed(frozen, _TENSOR_RESOURCE_KEYS, 'frozen tensor resources')
    for key, number in frozen.items():
        if key in ('meaning', 'opaque_reservation_is_caller_declared'):
            continue
        _integer(number, 'frozen resource '+key)
    if (frozen['meaning'] != 'KNOWN_PAYLOAD_PLUS_DECLARED_EXTERNAL_RESERVATION'
            or frozen['opaque_reservation_is_caller_declared'] is not True):
        raise ValueError('Original tensor caller reservation qualification required')
    cases = old['prepared']; n = sum(row['supports'] for row in cases); e = sum(row['edges'] for row in cases)
    max_n = max(row['supports'] for row in cases); max_e = max(row['edges'] for row in cases)
    dims = _dimensions(spec); embedding = frozen['image_embedding_dim']
    rb, gb = frozen['row_block'], frozen['gene_block']
    for v in (embedding, rb, gb, frozen['array_limit_bytes']):
        _integer(v, 'positive frozen dimension', 1)
    if (frozen['cases'] != len(cases) or frozen['supports'] != n or frozen['edges'] != e
            or frozen['max_case_supports'] != max_n or frozen['max_case_edges'] != max_e
            or frozen['array_limit_bytes'] != spec.max_array_bytes
            or frozen['external_reserved_bytes'] != tensor_config.external_reserved_bytes
            or frozen['external_reserved_bytes'] <= 0
            or frozen['operation_bound'] != _operation_bound(dims, n, e, len(cases))
            or frozen['operation_bound'] > tensor_config.max_operations
            or frozen['metric_workspace_bytes'] != _metric_bytes(dims)
            or frozen['known_bank_workspace_bytes'] != _bank_bytes(embedding, rb)
            or frozen['inherited_workspace_bytes'] != _inherited_bytes(dims, config,
                spec.gene_count, n, e, len(cases), max_n, embedding, rb, gb)):
        raise ValueError('Actual frozen tensor dimension/resource policy differs')
    components = ('known_model_bytes', 'known_engine_bytes', 'known_bank_workspace_bytes',
        'known_prepared_bytes', 'live_gradient_bytes', 'upcoming_gradient_bytes',
        'adam_and_snapshot_bytes', 'manifold_proposal_bytes', 'inherited_workspace_bytes',
        'metric_workspace_bytes', 'metadata_bytes', 'hash_copy_bytes', 'external_reserved_bytes')
    if (sum(frozen[key] for key in components) != frozen['total_reserved_bytes']
            or frozen['hash_copy_bytes'] != 4*frozen['max_array_payload_bytes']
            or frozen['max_array_payload_bytes'] < _native_max_array(dims, config,
                spec.gene_count, max_n, max_e, embedding, rb, gb)
            or frozen['max_array_payload_bytes'] > spec.max_array_bytes):
        raise ValueError('Frozen tensor payload sum/array admission differs')
    for key, number in value.items():
        if key not in ('meaning', 'frozen_tensor', 'opaque_bookkeeping_is_caller_declared'):
            _integer(number, 'resource '+key)
    expected = _reserve(frozen, parameters=len(old['parameters']), buffers=len(old['buffers']),
        modules=len(old['modes']), energy_config=energy_config, tensor_config=tensor_config)
    if value != expected or value['opaque_bookkeeping_is_caller_declared'] is not True:
        raise ValueError('Exact extra scalar/fingerprint/source/metadata reserve required')
    if (value['case_count'] > energy_config.max_cases
            or value['extra_reserved_bytes'] > energy_config.max_extra_bytes
            or value['total_reserved_bytes'] > tensor_config.max_resident_bytes
            or value['max_array_payload_bytes'] > spec.max_array_bytes):
        raise ValueError('Replay reserve exceeds admitted configuration')
    model_bytes = sum(_record(row) for row in old['parameters'].values())+sum(_record(row) for row in old['buffers'].values())
    if model_bytes != frozen['known_model_bytes']:
        raise ValueError('Replay model fingerprint payload differs from actual tensor admission')
    trainable = sum(_record(row) for name, row in old['parameters'].items() if old['flags'][name])
    euclidean = sum(_record(row) for name, row in old['parameters'].items()
        if old['flags'][name] and name not in ('U', 'W', 'S') and not name.startswith('baseline.'))
    manifold = 8*(12*dims['p']+12*spec.gene_count*spec.global_dim
        +12*spec.morphotypes*(spec.global_dim-spec.local_dim)*spec.local_dim)
    metadata = 4096+512*(n+e+len(cases)+dims['p']+dims['L']+dims['D'])
    if (frozen['upcoming_gradient_bytes'] != trainable
            or frozen['adam_and_snapshot_bytes'] != model_bytes+frozen['live_gradient_bytes']+trainable+8*euclidean+65536
            or frozen['manifold_proposal_bytes'] != manifold or frozen['metadata_bytes'] != metadata
            or frozen['live_gradient_bytes'] > model_bytes
            or any(_record(row) > frozen['max_array_payload_bytes']
                for row in (*old['parameters'].values(), *old['buffers'].values()))):
        raise ValueError('Frozen gradient/snapshot/manifold/metadata payload differs')


def _validate_scalar_tape(rows, nu, kappa, *, ledger, deadline):
    """Re-evaluate only original scalar primitives, with their actual AD rule.

    A Python-regrouped kappa/(2*nu*d) is not an exact finite scalar-AD oracle.
    This tiny local tape uses no model, file, RNG or response graph and escapes
    only through equality checks. Case bounds are admitted before calling it.
    Its own validation work is distinct from measured native/case replay work.
    """
    if ledger is not None:
        ledger.add('energy_replay_scalar_validation_attempts')
    with torch.enable_grad():
        leaves = []; total = None
        for row in rows:
            check_deadline(deadline)
            leaf = torch.tensor(row['energy'], dtype=torch.float64, device='cpu', requires_grad=True)
            leaves.append(leaf)
            term = leaf/row['denominator']
            total = term if total is None else total+term
            if ledger is not None:
                ledger.add('energy_replay_scalar_validation_leaves')
        if not bool(torch.isfinite(total.detach())) or float(total.detach()) < 1e-16:
            raise ValueError('Original scalar division/addition/floor differs')
        expected_nu = torch.sqrt(total)
        if not bool(torch.isfinite(expected_nu.detach())) or float(expected_nu.detach()) != nu:
            raise ValueError('Original scalar sqrt/nu differs')
        torch.autograd.backward(expected_nu, torch.tensor(kappa, dtype=torch.float64, device='cpu'))
        if ledger is not None:
            ledger.add('energy_replay_scalar_validation_backwards')
        for row, leaf in zip(rows, leaves):
            check_deadline(deadline)
            if (leaf.grad is None or not bool(torch.isfinite(leaf.grad))
                    or float(leaf.grad) != row['scalar_upstream']):
                raise ValueError('Exact original scalar AD upstream differs')
    if ledger is not None:
        ledger.add('energy_replay_scalar_validation_returns')


def validate_replay_proof(proof, *, tensor_config, energy_config, config, field_spec,
                          ledger=None, deadline=math.inf):
    """Pure closed JSON consistency admission; no model/source/file execution.

    Persistence must additionally bind these plain identities to actual tensor
    builder/preparation/full-fit state. This is not proof of past execution.
    """
    if (type(tensor_config) is not TensorMetricConfig or type(energy_config) is not EnergyReplayConfig
            or type(config) is not FitConfig or type(field_spec) is not FieldSpec
            or (ledger is not None and type(ledger) is not Ledger)):
        raise TypeError('Owned replay validation contracts required')
    check_deadline(deadline); _closed(proof, _ROOT, 'proof')
    if (proof['schema'] != SCHEMA or proof['complete'] is not True
            or proof['recipe'] != RECIPE or proof['resource_policy'] != RESOURCE_POLICY
            or not _same_plain(proof['energy_config'], energy_config.to_dict())
            or not _same_plain(proof['tensor_config'], tensor_config.to_dict())
            or not _same_plain(proof['field_spec'], field_spec.to_dict())
            or not _same_plain(proof['config'], config.to_dict())
            or type(proof['qualifications']) is not list or proof['qualifications'] != QUALIFICATIONS):
        raise ValueError('Exact complete replay proof/configuration/qualifications required')
    if (field_spec.gene_count, field_spec.local_dim, field_spec.morphotypes, field_spec.channels) != (
            config.panel_size, config.rank, config.morphotypes, config.m):
        raise ValueError('Original replay field/fit dimensions differ')
    old = proof['old_state']; _closed(old, _OLD, 'old state'); _sha(old['preparation'])
    native = _ids(proof['native_order'], 'native order')
    if len(native) > energy_config.max_cases or old['B_case_ids'] != native:
        raise ValueError('Complete bounded original native roster required')
    if proof['energy_order'] != sorted(native) or proof['replay_order'] != list(reversed(sorted(native))):
        raise ValueError('Original sorted energy/reverse sorted replay order required')
    patient_N = old['patient_N']
    if type(patient_N) is not dict or not 2 <= len(patient_N) <= len(native):
        raise ValueError('Conservative whole-patient B denominators required')
    for patient, n in patient_N.items():
        _ids([patient], 'patient ID'); _integer(n, 'patient support count', 1)
    prepared = old['prepared']
    if type(prepared) is not list or len(prepared) != len(native):
        raise ValueError('Complete original prepared rows required')
    actual = {}; by_id = {}
    for cid, row in zip(native, prepared):
        check_deadline(deadline); _closed(row, _PREPARED, 'prepared row')
        if row['case_id'] != cid or row['patient_id'] not in patient_N:
            raise ValueError('Replay prepared/native patient roster differs')
        n = _integer(row['supports'], 'prepared supports', 1); _integer(row['edges'], 'prepared edges')
        _sha(row['identity']); _sha(row['graph'])
        _record(row['inventory'], shape=(n, field_spec.morphotypes), dtype='float64')
        actual[row['patient_id']] = actual.get(row['patient_id'], 0)+n; by_id[cid] = row
    if actual != patient_N:
        raise ValueError('Original shared-patient support denominator differs')
    for key in ('parameters', 'buffers', 'flags', 'modes'):
        if type(old[key]) is not dict or len(old[key]) > 65536:
            raise ValueError('Bounded old named-state map required')
        for name in old[key]:
            _name(name)
    if not old['parameters'] or set(old['flags']) != set(old['parameters']) or '' not in old['modes']:
        raise ValueError('Complete old parameter/flag/module maps required')
    for key in ('flags', 'modes'):
        if any(type(flag) is not bool for flag in old[key].values()):
            raise ValueError('Exact old state bool flags/modes required')
    for record in (*old['parameters'].values(), *old['buffers'].values()):
        _record(record)
    C, D, K, m = field_spec.morphotypes, field_spec.global_dim, field_spec.local_dim, field_spec.channels
    required = {'U': ((C+3*C*C)*m*D,), 'S': (C, D-K, K),
        'W': (field_spec.gene_count, D), 'context_weight': (C,), 'context_bias': ()}
    for name, shape in required.items():
        if name not in old['parameters']:
            raise ValueError('Original named field parameter missing')
        _record(old['parameters'][name], shape=shape, dtype='float64')
    _validate_sources(old['source_pins'])
    # Admit the declared case/scalar/metadata footprint before constructing the
    # validation-only scalar AD tape, as well as before production capture.
    _validate_resources(proof['resources'], old, tensor_config=tensor_config,
        energy_config=energy_config, config=config, spec=field_spec)
    rows = proof['cases']
    if type(rows) is not list or len(rows) != len(native):
        raise ValueError('Complete energy capture/replay rows required')
    nu = _number(proof['nu'], 'nu', 1e-8); kappa = _number(proof['kappa'], 'kappa')
    for cid, row in zip(sorted(native), rows):
        check_deadline(deadline); _closed(row, _CASE, 'case')
        pc = by_id[cid]; denominator = len(patient_N)*patient_N[pc['patient_id']]*K
        if (row['case_id'] != cid or row['patient_id'] != pc['patient_id']
                or row['supports'] != pc['supports'] or type(row['supports']) is not int
                or row['denominator'] != denominator or type(row['denominator']) is not int):
            raise ValueError('Original energy roster/support/patient denominator differs')
        energy = _number(row['energy'], 'case energy', 0.)
        replayed = _number(row['replayed_energy'], 'replayed case energy', 0.)
        _number(row['scalar_upstream'], 'actual scalar upstream')
        if replayed != energy:
            raise ValueError('Exact captured/replayed energy differs')
    _validate_scalar_tape(rows, nu, kappa, ledger=ledger, deadline=deadline)
    gradients = proof['gradient_records']
    if type(gradients) is not dict or set(gradients) != set(old['parameters']):
        raise ValueError('Full final named-parameter covector records required')
    for name, record in gradients.items():
        check_deadline(deadline)
        if record is not None:
            parameter = old['parameters'][name]
            _record(record, shape=parameter['shape'], dtype=parameter['dtype'])
            if not old['flags'][name]:
                raise ValueError('Frozen parameter cannot acquire native covector')
    if gradients['U'] is None:
        raise ValueError('Complete native U covector required')
    work = proof['work']; _closed(work, _WORK_KEYS, 'work')
    for key, value in work.items():
        if key == 'elapsed_seconds':
            _number(value, 'work elapsed seconds', 0.)
        else:
            _integer(value, 'work '+key)
    count = len(native)
    expected = dict(capture_attempts=count, capture_returns=count, native_attempts=count,
        native_returns=count, scalar_backward_attempts=1, scalar_backward_returns=1,
        replay_attempts=count, replay_returns=count, fingerprint_attempts=2*count+2,
        fingerprint_returns=2*count+2, source_checks=2*count+2,
        energy_equality_attempts=count, energy_equality_returns=count,
        gradient_records=len(gradients))
    if any(work[key] != value for key, value in expected.items()):
        raise ValueError('Complete capture/native/scalar/replay/identity work required')
    known_hash = sum(_record(record) for record in old['parameters'].values())+sum(_record(record) for record in old['buffers'].values())
    known_hash += sum(_record(row['inventory']) for row in prepared)
    known_hash = known_hash*(2*count+2)+sum(_record(row) for row in gradients.values() if row is not None)
    if work['hash_bytes'] < known_hash:
        raise ValueError('Recorded full gradient/old-state hash work is incomplete')
    # Also rejects NaN/custom objects anywhere in otherwise closed plain state.
    canonical(proof)
    if ledger is not None:
        ledger.add('energy_replay_proofs_validated')
    check_deadline(deadline)
    return proof
