"""Private full-window byte cache with explicit, shared commit-boundary audits.

This changes validation timing, not the frozen v001 image arithmetic.  Tensor
versions catch ordinary writes during replay; persistent ``.data`` writes and
unsafe aliases of bytes-backed input arrays are detected at the global fence.
Python private state is not a security sandbox: a deliberate private-storage
write is also checked by the fence before a candidate can become VERIFIED.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
from pathlib import Path
import time
from types import MappingProxyType
import weakref

import numpy as np
import torch

from virtualst.he_st_native_learner_v001.contracts import GlobalBatch, ImageInput, charge, identity
from virtualst.he_st_native_learner_v001.encoder import BOUNDARY, WindowEncoder, _json
from virtualst.he_st_native_learner_v001.render import render_window, render_workspace_bytes, transform_metadata


POLICY_ID = 'sealed_bytes_global_commit_block_scaled_v002'
_KINDS = frozenset(('INITIAL_VERIFIED', 'BP_VERIFIED', 'HEAD_VERIFIED', 'IMAGE_VERIFIED'))
_SELECTED = ('backbone.blocks.11.', 'backbone.norm.', 'fusion.')


class CacheIntegrityError(ValueError):
    """A candidate must not be committed after this integrity failure."""
    status = 'CACHE_INTEGRITY_FAILURE'


def _array_layout(value):
    return (id(value), value.__array_interface__['data'][0], value.dtype.str,
            tuple(value.shape), tuple(value.strides), bool(value.flags.writeable))


def _layout(value):
    """Object/array topology only; no array-content reads."""
    if isinstance(value, np.ndarray):
        return ('array', _array_layout(value))
    if is_dataclass(value):
        return (type(value), id(value), tuple((f.name, _layout(getattr(value, f.name))) for f in fields(value)))
    if isinstance(value, Mapping):
        return (type(value), id(value), tuple((key, _layout(item)) for key, item in sorted(value.items())))
    if isinstance(value, (tuple, list)):
        return (type(value), id(value), tuple(_layout(item) for item in value))
    if isinstance(value, np.generic):
        return value.item()
    return value


def _proof(value, counts):
    """Raw content, including geometry/window COO and unsafe input aliases."""
    if isinstance(value, np.ndarray):
        # Existing frozen arrays are C contiguous. Hash their actual storage
        # without allocating a whole-image copy merely to prove its bytes.
        raw = memoryview(value).cast('B') if value.flags.c_contiguous else value.tobytes(order='C')
        counts['bytes'] += len(raw)
        return {'dtype': value.dtype.str, 'shape': list(value.shape),
                'sha256': hashlib.sha256(raw).hexdigest()}
    if is_dataclass(value):
        return {'type': type(value).__module__+'.'+type(value).__qualname__,
                'fields': {f.name: _proof(getattr(value, f.name), counts) for f in fields(value)}}
    if isinstance(value, Mapping):
        return {key: _proof(item, counts) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_proof(item, counts) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _array_bytes(value, seen=None):
    seen = set() if seen is None else seen
    if isinstance(value, np.ndarray):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return value.nbytes
    if is_dataclass(value):
        return sum(_array_bytes(getattr(value, f.name), seen) for f in fields(value))
    if isinstance(value, Mapping):
        return sum(_array_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_array_bytes(item, seen) for item in value)
    return 0


@dataclass(frozen=True, eq=False)
class BytesPrefixCache:
    """Opaque handle. Canonical bytes live only in its encoder's private record."""
    _owner: object
    _metadata_json: str
    _identity: str
    nbytes: int

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @property
    def identity(self):
        return self._identity

    @property
    def sequences(self):
        owner = self._owner()
        if owner is None:
            raise CacheIntegrityError('Cache session is unavailable')
        return owner._public_sequences(self)


@dataclass(eq=False)
class _ImageBinding:
    image: object
    proof_sha256: str
    layout: object
    handle_layout: object
    windows: object
    window_layouts: object


@dataclass(eq=False)
class _CacheRecord:
    cache: object
    binding: object
    entries: tuple
    digests: tuple
    metadata_json: str
    cache_identity: str
    nbytes: int
    budget: object
    ledger: object


@dataclass(eq=False)
class _SafeValidationToken:
    encoder: object
    image: object
    cache: object
    selected_guard: tuple
    selected_identity: str
    entries: object
    epoch: int
    active: bool = True


class SafeWindowEncoder(WindowEncoder):
    """Frozen arithmetic with once-bound inputs and explicit global byte fences."""

    def __init__(self, backbone, *, hidden=4, device='cpu', seed=20261017, base_reference=None,
                 token_retention='patch', adapt_late=True):
        super().__init__(backbone, hidden=hidden, device=device, seed=seed, base_reference=base_reference,
                         token_retention=token_retention, adapt_late=adapt_late)
        self._invalid_reason = None
        self._epoch = 0
        self._source_json = None
        self._prefix_sha256 = None
        self._prefix_guard = None
        self._selected_topology = None
        self._module_guard = None
        self._configuration_json = None
        self._images = {}
        self._records = {}
        self._cache_by_image = {}
        self._tokens = {}
        self._bound_batch = None
        self._batch_layout = None
        self._batch_sha256 = None
        self._session_counts = {}
        self._input_bytes = 0
        self._cache_bytes = 0

    @property
    def is_valid(self):
        return self._invalid_reason is None

    @property
    def invalidation_reason(self):
        return self._invalid_reason

    @property
    def session_epoch(self):
        return self._epoch

    @property
    def session_counts(self):
        return dict(self._session_counts)

    def _charge(self, ledger, key, amount=1):
        charge(ledger, key, amount)
        charge(self._session_counts, key, amount)

    def _merge_cost(self, ledger, costs):
        for key, amount in costs.items():
            self._charge(ledger, key, amount)

    def _live(self):
        if not self.is_valid:
            raise CacheIntegrityError('Permanently invalidated encoder session: '+self._invalid_reason)

    def invalidate(self, reason):
        if self._invalid_reason is None:
            self._invalid_reason = str(reason)
            for token in self._tokens.values():
                token.active = False
            self._tokens.clear()
            self._records.clear()
            self._cache_by_image.clear()
            self._cache_bytes = 0

    def _fail(self, reason):
        self.invalidate(reason)
        raise CacheIntegrityError(reason)

    def _configuration(self):
        return _json({'base_reference_json': self._base_reference_json, 'hidden': self.hidden,
                      'seed': self.seed, 'embed_dim': self.embed_dim, 'device': str(self.device),
                      'token_retention': self.token_retention, 'adapt_late': self.adapt_late,
                      'transform': transform_metadata(), 'boundary': BOUNDARY})

    def _tensor_guards(self, selected, *, versions=True):
        result = []
        tensors = tuple(self.named_parameters(remove_duplicate=False))+tuple(self.named_buffers(remove_duplicate=False))
        for name, value in tensors:
            if name.startswith(_SELECTED) != selected:
                continue
            storage = value.untyped_storage()
            result.append((name, id(value), storage._cdata, storage.data_ptr(), storage.nbytes(),
                           value.data_ptr(), tuple(value.shape), str(value.dtype), str(value.device),
                           tuple(value.stride()), value.storage_offset(), value.requires_grad,
                           value.grad_fn is None, torch.is_inference(value), value._version if versions else None))
        return tuple(result)

    def _modules_guard(self):
        return tuple((name, id(module), type(module)) for name, module in self.named_modules(remove_duplicate=False))

    def _raw_source_identity(self, ledger=None):
        costs = {}
        started = time.perf_counter()
        old = WindowEncoder._source_identity(self, costs)
        raw = Path(__file__).read_bytes()
        old['files']['safe_encoder'] = {'name': Path(__file__).name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
        old['schema'] = 'virtualst.native_micro.encoder_source.v002'
        old['policy_id'] = POLICY_ID
        old['session_class'] = type(self).__module__+'.'+type(self).__qualname__
        costs['encoder_source_hash_bytes'] += len(raw)
        costs['encoder_source_hash_host_seconds'] = time.perf_counter()-started
        self._merge_cost(ledger, costs)
        return old

    def _source_identity(self, ledger=None):
        self._live()
        if self._source_json is None:
            self._source_json = _json(self._raw_source_identity(ledger))
        else:
            self._charge(ledger, 'encoder_source_identity_cached_calls')
        return json.loads(self._source_json)

    def _raw_prefix_identity(self, ledger=None):
        costs = {}
        result = WindowEncoder._prefix_identity(self, costs)
        self._merge_cost(ledger, costs)
        return result

    def _prefix_identity(self, ledger=None):
        """Explicit export proofs remain raw; cached source identity is separate."""
        self._live()
        self._cheap_session(ledger)
        result = self._raw_prefix_identity(ledger)
        if self._prefix_sha256 is not None and result != self._prefix_sha256:
            self._fail('Frozen prefix raw-storage state changed at explicit export')
        return result

    def architecture(self):
        self._live()
        result = super().architecture()
        result['schema'] = 'virtualst.native_micro.encoder.v002'
        result['execution_policy'] = POLICY_ID
        result['raw_storage_detection_boundary'] = 'GLOBAL commit fence and explicit prefix export'
        return result

    def _memory_guard(self, budget, ledger=None, extra=0):
        seen, model_bytes = set(), 0
        for tensor in tuple(self.parameters())+tuple(self.buffers()):
            storage = tensor.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                model_bytes += storage.nbytes()
        amount = self._input_bytes+self._cache_bytes+model_bytes+int(extra)
        budget.check(amount)
        if ledger is not None:
            ledger['safe_cache_peak_estimated_bytes'] = max(ledger.get('safe_cache_peak_estimated_bytes', 0), amount)

    def _ensure_shared(self, budget, ledger):
        self._live()
        budget.check()
        if self._prefix_sha256 is None:
            before = (self._tensor_guards(False), self._tensor_guards(True, versions=False), self._modules_guard())
            self._source_identity(ledger)
            budget.check()
            self._prefix_sha256 = self._raw_prefix_identity(ledger)
            after = (self._tensor_guards(False), self._tensor_guards(True, versions=False), self._modules_guard())
            if before != after:
                self._fail('Encoder topology changed while binding shared prefix')
            self._prefix_guard, self._selected_topology, self._module_guard = after
            self._configuration_json = self._configuration()
            self._charge(ledger, 'safe_shared_bindings')
        self._cheap_session(ledger)
        self._memory_guard(budget, ledger)

    def _cheap_session(self, ledger=None):
        self._live()
        if self._prefix_guard is None:
            return
        try:
            unchanged = (self._configuration() == self._configuration_json and self._modules_guard() == self._module_guard
                and self._tensor_guards(False) == self._prefix_guard
                and self._tensor_guards(True, versions=False) == self._selected_topology)
        except (RuntimeError, TypeError, AttributeError) as error:
            self._fail('Encoder tensor/storage topology is unavailable: '+type(error).__name__)
        if not unchanged:
            self._fail('Frozen prefix or encoder object/storage/topology/version guard changed')
        self._charge(ledger, 'safe_topology_version_checks')

    @staticmethod
    def _image_handle_layout(image):
        return (id(image), _array_layout(image.rgb), id(image.geometry), id(image.geometry.windows),
                tuple((id(window), tuple(window.window_yx)) for window in image.geometry.windows))

    def _input_proof(self, value, ledger):
        started, counts = time.perf_counter(), {'bytes': 0}
        payload = _proof(value, counts)
        raw = _json(payload).encode()
        self._charge(ledger, 'safe_input_raw_hash_calls')
        self._charge(ledger, 'safe_input_raw_hash_bytes', counts['bytes']+len(raw))
        self._charge(ledger, 'safe_input_raw_hash_host_seconds', time.perf_counter()-started)
        return hashlib.sha256(raw).hexdigest()

    def _bind_image(self, image, budget, ledger):
        if type(image) is not ImageInput or image.geometry.tokens_per_side != 14:
            raise ValueError('ImageInput with exactly 14x14 spatial tokens required')
        previous = self._images.get(id(image))
        if previous is not None:
            self._cheap_image(previous)
            return previous
        self._ensure_shared(budget, ledger)
        budget.check(self._input_bytes+self._cache_bytes+_array_bytes(image))
        proof = self._input_proof(image, ledger)
        windows = {tuple(window.window_yx): window for window in image.geometry.windows}
        if len(windows) != len(image.geometry.windows):
            raise ValueError('Distinct ordered geometry window keys required')
        binding = _ImageBinding(image, proof, _layout(image), self._image_handle_layout(image),
            windows, {key: _layout(window) for key, window in windows.items()})
        self._images[id(image)] = binding
        self._input_bytes += _array_bytes(image)
        self._charge(ledger, 'cache_binding_calls')
        self._charge(ledger, 'source_pixel_hash_bytes', image.rgb.nbytes)
        self._charge(ledger, 'safe_image_bindings')
        self._memory_guard(budget, ledger)
        return binding

    @staticmethod
    def _batch_payload(batch):
        return {'gene_ids': batch.gene_ids, 'offsets': batch.offsets, 'operator': batch.operator,
                'targets': batch.targets, 'observed': batch.observed, 'weights': batch.weights,
                'example_arrays': [(e.targets, e.observed, e.weights) for e in batch.examples]}

    def bind_batch(self, batch, *, budget, ledger=None):
        budget.check()
        self._live()
        if type(batch) is not GlobalBatch:
            raise ValueError('GlobalBatch required for shared native cache session')
        if self._bound_batch is not None:
            if batch is not self._bound_batch:
                raise CacheIntegrityError('A shared cache session cannot be rebound to a different batch')
            self._cheap_session(ledger)
            for binding in self._images.values():
                self._cheap_image(binding)
            return self
        self._ensure_shared(budget, ledger)
        for example in batch.examples:
            self._bind_image(example.image, budget, ledger)
        payload = self._batch_payload(batch)
        self._batch_sha256 = self._input_proof(payload, ledger)
        # The temporary payload containers are not identities; retain stable fields.
        self._batch_layout = _layout((batch.examples, batch.gene_ids, batch.offsets, batch.operator,
                                      batch.targets, batch.observed, batch.weights))[2]
        self._bound_batch = batch
        self._input_bytes += _array_bytes(payload)
        self._charge(ledger, 'safe_batch_bindings')
        self._memory_guard(budget, ledger)
        return self

    def _cheap_image(self, binding, window=None):
        if self._image_handle_layout(binding.image) != binding.handle_layout:
            self._fail('Bound image/geometry/window object identity changed')
        if window is not None:
            key = tuple(window.window_yx)
            if binding.windows.get(key) is not window:
                raise CacheIntegrityError('Window does not belong to the bound image/cache')
            if _layout(window) != binding.window_layouts[key]:
                self._fail('Bound window object/array topology changed')

    def prefix_cache(self, image, *, budget, ledger=None):
        budget.check()
        self._live()
        if torch.is_inference_mode_enabled():
            raise ValueError('Prefix construction must use ordinary no_grad, never inference_mode')
        binding = self._bind_image(image, budget, ledger)
        existing = self._cache_by_image.get(id(image))
        if existing is not None:
            self._record(image, existing, ledger=ledger)
            self._charge(ledger, 'safe_prefix_cache_reuses')
            return existing
        self.eval()
        tensor_bytes = 2*197*self.embed_dim*4
        max_workspace = max(render_workspace_bytes(image, window) for window in image.geometry.windows)
        self._memory_guard(budget, ledger, tensor_bytes*len(image.geometry.windows)+max_workspace+4*tensor_bytes)
        started, entries, digests = time.perf_counter(), [], []
        with torch.no_grad():
            for window in image.geometry.windows:
                self._cheap_session(ledger)
                self._cheap_image(binding, window)
                self._memory_guard(budget, ledger, len(entries)*tensor_bytes+render_workspace_bytes(image, window)+4*tensor_bytes)
                budget.consume('prefix_calls')
                views = render_window(image, window, ledger=ledger)
                moved = views.to(self.device, dtype=torch.float32)
                self._charge(ledger, 'render_to_prefix_transfers')
                self._charge(ledger, 'render_to_prefix_transfer_bytes', views.numel()*views.element_size())
                sequence = self._prefix(moved)
                self._check_sequence(sequence)
                converted = sequence.detach().cpu().contiguous()
                convert_started = time.perf_counter()
                raw = converted.numpy().tobytes(order='C')
                self._charge(ledger, 'safe_cache_seal_copy_bytes', len(raw))
                self._charge(ledger, 'safe_cache_seal_host_seconds', time.perf_counter()-convert_started)
                entries.append((tuple(window.window_yx), raw))
                digests.append(hashlib.sha256(raw).hexdigest())
                self._charge(ledger, 'prefix_to_cache_transfers')
                self._charge(ledger, 'prefix_to_cache_transfer_bytes', tensor_bytes)
                for key in ('prefix_calls', 'local_prefix_views', 'context_prefix_views', 'prefix_cache_writes'):
                    self._charge(ledger, key)
                self._charge(ledger, 'prefix_cache_write_bytes', tensor_bytes)
                del sequence, converted, moved, views
                budget.check()
        metadata = {'schema': 'virtualst.native_micro.prefix_cache.v002', 'policy_id': POLICY_ID,
                    'input_identity_sha256': binding.proof_sha256,
                    'frozen_prefix_sha256': self._prefix_sha256,
                    'source_identity_sha256': identity(json.loads(self._source_json)),
                    'boundary': BOUNDARY, 'shape': [2, 197, self.embed_dim], 'dtype': 'float32',
                    'storage_device': 'cpu', 'windows': [list(key) for key, _ in entries]}
        metadata_json = _json(metadata)
        cache_identity = identity({'metadata': metadata, 'window_sha256': digests})
        cache = BytesPrefixCache(weakref.ref(self), metadata_json, cache_identity, len(entries)*tensor_bytes)
        record = _CacheRecord(cache, binding, tuple(entries), tuple(digests), metadata_json,
                              cache_identity, cache.nbytes, budget, ledger)
        self._records[id(cache)] = record
        self._cache_by_image[id(image)] = cache
        self._cache_bytes += cache.nbytes
        self._charge(ledger, 'prefix_cache_host_seconds', time.perf_counter()-started)
        self._memory_guard(budget, ledger)
        return cache

    def _record(self, image, cache, *, ledger=None, window=None):
        self._cheap_session(ledger)
        record = self._records.get(id(cache))
        if type(cache) is not BytesPrefixCache or record is None or record.cache is not cache or record.binding.image is not image:
            raise CacheIntegrityError('Cache image/session ancestry mismatch')
        if (cache._owner() is not self or cache._metadata_json != record.metadata_json
                or cache.identity != record.cache_identity or cache.nbytes != record.nbytes):
            self._fail('Sealed cache handle metadata/identity changed')
        self._cheap_image(record.binding, window)
        return record

    def _validate_cache(self, image, cache, ledger=None):
        self._record(image, cache, ledger=ledger)
        self._charge(ledger, 'safe_cache_handle_checks')
        return cache

    def validate_cache(self, image, cache, ledger=None):
        return self._validate_cache(image, cache, ledger)

    def _scratch(self, raw, ledger):
        started = time.perf_counter()
        result = torch.empty((2, 197, self.embed_dim), dtype=torch.float32, device='cpu')
        # The frombuffer view is NEVER handed to Torch. Only the new owned
        # tensor's numpy view is writable; canonical bytes cannot alias replay.
        np.copyto(result.numpy(), np.frombuffer(raw, dtype=np.float32).reshape(result.shape))
        self._charge(ledger, 'safe_cache_owned_copy_calls')
        self._charge(ledger, 'safe_cache_owned_copy_bytes', result.numel()*result.element_size())
        self._charge(ledger, 'safe_cache_owned_copy_host_seconds', time.perf_counter()-started)
        return result

    def _public_sequences(self, cache):
        record = self._records.get(id(cache))
        if record is None:
            self._live()
            raise CacheIntegrityError('Unknown sealed cache handle')
        self._record(record.binding.image, cache, ledger=record.ledger)
        self._memory_guard(record.budget, record.ledger, record.nbytes)
        return MappingProxyType({key: self._scratch(raw, record.ledger) for key, raw in record.entries})

    def _validate_token(self, image, cache, token, window=None, ledger=None):
        self._live()
        if (type(token) is not _SafeValidationToken or self._tokens.get(id(token)) is not token
                or not token.active or token.encoder is not self or token.image is not image
                or token.cache is not cache or token.epoch != self._epoch):
            raise CacheIntegrityError('Invalid, expired or wrong-session controlled-pass token')
        record = self._record(image, cache, ledger=ledger, window=window)
        if record.entries is not token.entries:
            self._fail('Private cache entry topology changed during replay')
        if self._tensor_guards(True) != token.selected_guard:
            raise CacheIntegrityError('Selected image parameters changed during controlled pass')
        self._charge(ledger, 'controlled_pass_version_checks')
        if window is not None:
            self._charge(ledger, 'controlled_pass_window_checks')

    @contextmanager
    def controlled_pass(self, image, cache, *, budget, ledger=None):
        budget.check()
        record = self._record(image, cache, ledger=ledger)
        self._memory_guard(budget, ledger)
        token = _SafeValidationToken(self, image, cache, self._tensor_guards(True),
            self._selected_identity(ledger), record.entries, self._epoch)
        self._tokens[id(token)] = token
        self._charge(ledger, 'controlled_pass_starts')
        try:
            yield token
            self._validate_token(image, cache, token, ledger=ledger)
            if self._selected_identity(ledger) != token.selected_identity:
                raise CacheIntegrityError('Selected image raw-storage state changed during controlled pass')
            budget.check()
            self._charge(ledger, 'controlled_pass_completions')
        except BaseException:
            self._charge(ledger, 'controlled_pass_interruptions')
            raise
        finally:
            token.active = False
            self._tokens.pop(id(token), None)

    def features(self, image, window, cache, *, grad=True, budget, ledger=None, validation_token=None):
        budget.check()
        self._live()
        if type(grad) is not bool:
            raise ValueError('Explicit boolean graph mode required')
        if grad and torch.is_inference_mode_enabled():
            raise ValueError('Trainable replay cannot run in inference_mode')
        if validation_token is None:
            with self.controlled_pass(image, cache, budget=budget, ledger=ledger) as token:
                return self.features(image, window, cache, grad=grad, budget=budget, ledger=ledger, validation_token=token)
        self.eval()
        self._validate_token(image, cache, validation_token, window, ledger)
        record = self._records[id(cache)]
        self._memory_guard(budget, ledger, 2*197*self.embed_dim*4*5)
        budget.consume('late_calls')
        started = time.perf_counter()
        raw = dict(record.entries)[tuple(window.window_yx)]
        sequence = self._scratch(raw, ledger)
        with torch.enable_grad() if grad else torch.no_grad():
            x = sequence.to(self.device, dtype=torch.float32)
            self._charge(ledger, 'cache_to_late_transfers')
            self._charge(ledger, 'cache_to_late_transfer_bytes', sequence.numel()*sequence.element_size())
            x = self.backbone.norm(self.backbone.blocks[11](x))
            if tuple(x.shape) != (2, 197, self.embed_dim) or x.dtype != torch.float32:
                raise ValueError('Final complete [2,197,D] sequence required')
            if self.token_retention == 'cls_broadcast':
                local = x[0, 0].expand(len(window.global_cols), -1)
                context = x[1, 0].expand(len(window.global_cols), -1)
            else:
                local = x[0, torch.tensor(window.local_token_indices, device=self.device)+1]
                context = x[1, torch.tensor(window.context_token_indices, device=self.device)+1]
            fused = self.fusion(torch.cat((local, context), dim=1))
            h = fused.to(device='cpu', dtype=torch.float64)
            h = torch.cat((h, torch.ones((h.shape[0], 1), dtype=torch.float64)), dim=1)
        if not bool(torch.isfinite(h).all()):
            raise ValueError('Nonfinite affine image feature')
        for key in ('late_calls', 'local_late_views', 'context_late_views', 'prefix_cache_reads', 'feature_to_cpu64_transfers'):
            self._charge(ledger, key)
        self._charge(ledger, 'prefix_cache_read_bytes', len(raw))
        self._charge(ledger, 'feature_to_cpu64_transfer_bytes', fused.numel()*8)
        self._charge(ledger, 'late_host_seconds', time.perf_counter()-started)
        budget.check()
        return h

    def commit_fence(self, kind, *, budget, ledger=None):
        budget.check()
        self._live()
        if kind not in _KINDS:
            raise ValueError('Explicit INITIAL/BP/HEAD/IMAGE_VERIFIED fence kind required')
        started = time.perf_counter()
        self._charge(ledger, 'safe_global_fence_attempts')
        try:
            return self._audit_fence(kind, budget=budget, ledger=ledger)
        except BaseException:
            self._charge(ledger, 'safe_global_fence_failures')
            raise
        finally:
            self._charge(ledger, 'safe_global_fence_host_seconds', time.perf_counter()-started)

    def _audit_fence(self, kind, *, budget, ledger=None):
        budget.check()
        self._live()
        if kind not in _KINDS:
            raise ValueError('Explicit INITIAL/BP/HEAD/IMAGE_VERIFIED fence kind required')
        if self._tokens:
            raise CacheIntegrityError('Global fence requires all controlled passes to be closed')
        initial_empty = kind == 'INITIAL_VERIFIED' and not self._records
        if not self._images or (not initial_empty and len(self._records) != len(self._images)):
            raise CacheIntegrityError('Global fence requires complete caches, or an explicitly empty INITIAL_VERIFIED cache proof')
        self._cheap_session(ledger)
        self._memory_guard(budget, ledger)
        source = self._raw_source_identity(ledger)
        if _json(source) != self._source_json:
            self._fail('Shared source bytes changed at GLOBAL commit fence')
        budget.check()
        prefix = self._raw_prefix_identity(ledger)
        if prefix != self._prefix_sha256:
            self._fail('Frozen prefix raw-storage state changed at GLOBAL commit fence')
        budget.check()
        image_proofs = []
        for binding in self._images.values():
            self._cheap_image(binding)
            if _layout(binding.image) != binding.layout:
                self._fail('Bound input/geometry topology changed at GLOBAL commit fence')
            proof = self._input_proof(binding.image, ledger)
            self._charge(ledger, 'source_pixel_hash_bytes', binding.image.rgb.nbytes)
            if proof != binding.proof_sha256:
                self._fail('Bound input/geometry raw bytes changed at GLOBAL commit fence')
            image_proofs.append(proof)
            budget.check()
        batch_proof = None
        if self._bound_batch is not None:
            batch = self._bound_batch
            layout = _layout((batch.examples, batch.gene_ids, batch.offsets, batch.operator,
                              batch.targets, batch.observed, batch.weights))[2]
            if layout != self._batch_layout:
                self._fail('Bound batch object/array topology changed at GLOBAL commit fence')
            batch_proof = self._input_proof(self._batch_payload(batch), ledger)
            if batch_proof != self._batch_sha256:
                self._fail('Bound batch raw bytes changed at GLOBAL commit fence')
            budget.check()
        cache_proofs = []
        for record in self._records.values():
            self._record(record.binding.image, record.cache, ledger=ledger)
            expected = tuple(record.binding.windows)
            if tuple(key for key, _ in record.entries) != expected or len(record.digests) != len(expected):
                self._fail('Private cache window topology changed at GLOBAL commit fence')
            hashes = []
            for (_, raw), digest in zip(record.entries, record.digests):
                if type(raw) is not bytes or len(raw) != 2*197*self.embed_dim*4:
                    self._fail('Private canonical cache must contain complete window bytes')
                actual = hashlib.sha256(raw).hexdigest()
                self._charge(ledger, 'safe_cache_fence_hash_bytes', len(raw))
                if actual != digest:
                    self._fail('Private canonical cache raw bytes changed at GLOBAL commit fence')
                hashes.append(actual)
            cache_proof = identity({'metadata': json.loads(record.metadata_json), 'window_sha256': hashes})
            if cache_proof != record.cache_identity or sum(len(raw) for _, raw in record.entries) != record.nbytes:
                self._fail('Private cache content ancestry changed at GLOBAL commit fence')
            cache_proofs.append(cache_proof)
            budget.check()
        self._cheap_session(ledger)
        budget.check()
        result = {'schema': 'virtualst.native_micro_fence.v002', 'kind': kind, 'epoch': self._epoch+1,
                  'verified': True, 'frozen_prefix_sha256': prefix, 'source_identity_sha256': identity(source),
                  'input_identity_sha256': identity({'images': image_proofs, 'batch': batch_proof}),
                  'cache_identity_sha256': identity(cache_proofs)}
        result['fence_id'] = identity(result)
        self._epoch += 1
        self._charge(ledger, 'safe_global_fence_calls')
        return result
