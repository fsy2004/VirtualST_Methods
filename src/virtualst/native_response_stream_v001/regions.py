"""Count-free borrowed resident sources for bounded, original-coordinate replay.

These adapters do not open WSI files. RGB remains fully resident and each full
content check is charged. The frozen renderer's cooperative workspace bound is
not a process RSS bound. No source method has an independent deadline contract.
"""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from virtualst.native_query_v001.contracts import NativeHOnlyBatch
from virtualst.native_paradigm_v001 import image_views
from .contracts import canonical, identity, plain, tensor_identity


_FIELDS = ('local_views', 'context_views', 'native_weights', 'token_positions', 'geometry')
_BATCH_FIELDS = set(_FIELDS) | {'case_id', 'patient_id', 'support_ids',
    'input_recipe_id', 'geometry_feature_names'}
_SCHEMA = 'virtualst.native_response_stream.view_source.v001'


def _bytes(batch):
    return sum(getattr(batch, key).numel() * getattr(batch, key).element_size() for key in _FIELDS)


def _bounds(start, stop, n):
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= n:
        raise ValueError('Nonempty contiguous exact-integer original support bounds required')


def _label(value, name):
    if type(value) is not str or not value or len(value) > 512:
        raise ValueError('Explicit bounded ' + name + ' required')
    return value


def _supports(values):
    if type(values) not in (tuple, list):
        raise ValueError('Ordered original support IDs required')
    result = tuple(values)
    if (not result or any(type(x) is not str or not x or len(x) > 512 for x in result)
            or len(set(result)) != len(result)):
        raise ValueError('Distinct nonempty original support IDs required')
    return result


class _SourceAccounting:
    """Plain snapshots never expose borrowed input or returned chunk handles."""

    def _init_costs(self):
        self._costs = dict(read_calls_attempted=0, read_calls=0, read_calls_failed=0,
            read_supports_attempted=0, read_supports=0, read_bytes=0,
            materialized_bytes=0, max_materialized_supports=0,
            validation_calls_attempted=0, validation_calls=0,
            full_hash_calls_attempted=0, full_hash_calls=0, full_hash_bytes=0,
            full_hash_header_bytes=0, metadata_hash_calls=0, metadata_hash_bytes=0,
            hash_bytes=0, renderer_calls_attempted=0, renderer_calls=0,
            renderer_failures_without_receipt=0, render_calls=0, render_ROI_bytes=0,
            rendered_output_bytes=0, renderer_full_hash_calls=0,
            renderer_identity_hash_bytes=0, max_renderer_known_work_bytes=0,
            max_renderer_workspace_bytes=0, center_conversion_calls=0,
            center_conversion_bytes=0, max_center_conversion_work_bytes=0,
            unmeasured_internal_allocation_bytes='UNKNOWN',
            failed_opaque_renderer_work='UNKNOWN when no renderer receipt is returned',
            resource_scope='Logical payload/I-O and known cooperative workspace; no continuous RSS claim')

    @property
    def costs(self):
        return plain(self._costs)

    def describe(self):
        return json.loads(self._metadata_json)

    def _identity(self, value):
        size = len(canonical(value))
        self._costs['metadata_hash_calls'] += 1
        self._costs['metadata_hash_bytes'] += size
        self._costs['hash_bytes'] += size
        return identity(value)

    def _freeze_metadata(self, metadata):
        metadata['identity'] = self._identity(metadata)
        self._metadata_json = canonical(metadata).decode('utf-8')

    def _array_record(self, value):
        if not value.flags.c_contiguous:
            raise ValueError('Contiguous full content required for source hashing')
        self._costs['full_hash_calls_attempted'] += 1
        digest = sha256(memoryview(value).cast('B')).hexdigest()
        self._costs['full_hash_calls'] += 1
        self._costs['full_hash_bytes'] += value.nbytes
        self._costs['hash_bytes'] += value.nbytes
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=digest)

    def _tensor_record(self, value):
        self._costs['full_hash_calls_attempted'] += 1
        result = tensor_identity(value)
        size = value.numel() * value.element_size()
        header = len(canonical([str(value.dtype), list(value.shape)]))
        self._costs['full_hash_calls'] += 1
        self._costs['full_hash_bytes'] += size
        self._costs['full_hash_header_bytes'] += header
        self._costs['hash_bytes'] += size + header
        return result

    def _read_attempt(self, start, stop, n):
        self._costs['read_calls_attempted'] += 1
        _bounds(start, stop, n)
        self._costs['read_supports_attempted'] += stop - start

    def _materialized(self, batch):
        size = _bytes(batch)
        self._costs['materialized_bytes'] += size
        self._costs['max_materialized_supports'] = max(
            self._costs['max_materialized_supports'], batch.n_supports)
        return size

    def _returned(self, batch, size):
        self._costs['read_calls'] += 1
        self._costs['read_supports'] += batch.n_supports
        self._costs['read_bytes'] += size


class ResidentViewSource(_SourceAccounting):
    """Borrow an exact complete H-only batch; return only owned selected chunks."""

    def __init__(self, batch):
        self._init_costs()
        if type(batch) is not NativeHOnlyBatch:
            raise TypeError('Exact count-free NativeHOnlyBatch required')
        if set(vars(batch)) != _BATCH_FIELDS:
            raise ValueError('Count-free batch fields only; attached payload is unsupported')
        batch.validate()
        if any(getattr(batch, key).requires_grad or getattr(batch, key).grad_fn is not None
                for key in _FIELDS):
            raise ValueError('Detached fixed resident image inputs required')
        self._batch = batch
        self._semantic = self._semantics()
        self._input_versions = self._versions()
        self._records = {key: self._tensor_record(getattr(batch, key)) for key in _FIELDS}
        metadata = dict(schema=_SCHEMA, kind='resident_views', **self._semantic,
            arrays=self._records, resident_input_bytes=_bytes(batch),
            borrowed_input=True, input_tensor_versions=[getattr(batch, key)._version for key in _FIELDS],
            tensor_version_fields=list(_FIELDS), actual_WSI_reader=False,
            storage_scope='Complete borrowed resident rendered views; no view-memory reduction claim')
        self._freeze_metadata(metadata)
        self.validate()

    def _semantics(self):
        batch = self._batch
        return dict(case_id=batch.case_id, patient_id=batch.patient_id,
            support_ids=list(batch.support_ids), input_recipe_id=batch.input_recipe_id,
            geometry_feature_names=list(batch.geometry_feature_names))

    def _versions(self):
        return tuple((key, id(getattr(self._batch, key)), getattr(self._batch, key)._version,
            tuple(getattr(self._batch, key).shape), tuple(getattr(self._batch, key).stride()),
            str(getattr(self._batch, key).dtype), str(getattr(self._batch, key).device),
            getattr(self._batch, key).requires_grad) for key in _FIELDS)

    def validate(self):
        self._costs['validation_calls_attempted'] += 1
        if set(vars(self._batch)) != _BATCH_FIELDS:
            raise ValueError('Count-free batch fields changed or attached payload added')
        if self._semantics() != self._semantic or self._versions() != self._input_versions:
            raise ValueError('Borrowed resident input metadata/tensor versions changed')
        self._batch.validate()
        if any(getattr(self._batch, key).grad_fn is not None for key in _FIELDS):
            raise ValueError('Borrowed resident input gained an autograd graph')
        for key in _FIELDS:
            if self._tensor_record(getattr(self._batch, key)) != self._records[key]:
                raise ValueError('Borrowed resident input content changed: ' + key)
        self._costs['validation_calls'] += 1

    def read_batch(self, start, stop):
        try:
            self._read_attempt(start, stop, len(self._semantic['support_ids']))
            self.validate()
            batch = self._batch.select(range(start, stop))
            size = self._materialized(batch)
            self.validate()
            self._returned(batch, size)
            return batch
        except BaseException:
            self._costs['read_calls_failed'] += 1
            raise


class RGBViewSource(_SourceAccounting):
    """Render requested original support rows from borrowed, complete resident RGB.

    A compact, read-only normalized center snapshot is owned. The original center
    input and identity/roster/recipe are also borrowed and rechecked, so mutating
    them cannot silently change the source binding. Python container overhead and
    allocator internals remain unmeasured; resident_input_bytes is numeric payload.
    """

    def __init__(self, rgb, *, case_id, patient_id, support_ids, centers_xy, recipe,
                 source_identity, coordinate_transform_id, max_work_bytes):
        self._init_costs()
        if type(max_work_bytes) is not int or max_work_bytes < 1:
            raise ValueError('Explicit positive exact-integer max_work_bytes required')
        if type(recipe) is not image_views.NativeViewRecipe:
            raise TypeError('Exact NativeViewRecipe required')
        if (set(vars(recipe)) != {'_side_pixels'} or type(recipe.side_pixels) is not int
                or not 1 <= recipe.side_pixels <= 2**31 - 1):
            raise ValueError('Unmodified count-free NativeViewRecipe required')
        self._rgb = rgb
        self._check_rgb()
        self._rgb_structure = (id(rgb), rgb.shape, rgb.strides, rgb.dtype.str)
        self._case_id = _label(case_id, 'case ID')
        self._patient_id = _label(patient_id, 'patient ID')
        self._transform = _label(coordinate_transform_id, 'coordinate transform identity')
        self._supports_input = support_ids
        self._support_ids = _supports(support_ids)
        self._source_input = source_identity
        self._source_identity = image_views._plain_source(source_identity)
        self._recipe = recipe
        self._recipe_metadata = plain(recipe.metadata())
        self._centers_input = centers_xy
        self._max_work_bytes = max_work_bytes
        n = len(self._support_ids)
        # Bound the normalized conversion and owned snapshot before allocating.
        if 2 * n * 2 * 8 > max_work_bytes:
            raise ValueError('IMAGE_VIEW_LIMIT before global center conversion')
        centers = self._checked_centers()
        self._centers = np.array(centers, dtype=np.float64, order='C', copy=True)
        self._centers.setflags(write=False)
        self._costs['center_conversion_bytes'] += self._centers.nbytes
        self._costs['max_center_conversion_work_bytes'] = max(
            self._costs['max_center_conversion_work_bytes'], 2 * self._centers.nbytes)
        self._rgb_record = self._array_record(rgb)
        self._center_record = self._array_record(self._centers)
        raw_center_bytes = centers_xy.nbytes if type(centers_xy) is np.ndarray else self._centers.nbytes
        self._freeze_metadata(dict(schema=_SCHEMA, kind='resident_rgb', case_id=self._case_id,
            patient_id=self._patient_id, support_ids=list(self._support_ids),
            input_recipe_id=self._identity(self._recipe_metadata),
            geometry_feature_names=list(image_views.GEOMETRY_FEATURE_NAMES),
            rgb=self._rgb_record, centers_xy=self._center_record,
            source_identity=self._source_identity, coordinate_transform_id=self._transform,
            recipe=self._recipe_metadata, image_shape_hw=list(rgb.shape[:2]),
            original_coordinate_frame='global source pixel-edge xy; no crop or recenter',
            resident_rgb_bytes=rgb.nbytes, borrowed_center_payload_bytes=raw_center_bytes,
            owned_center_payload_bytes=self._centers.nbytes,
            resident_input_bytes=rgb.nbytes + raw_center_bytes + self._centers.nbytes,
            resident_byte_scope='Numeric payload only; Python container overhead UNKNOWN',
            max_work_bytes=max_work_bytes, borrowed_input=True, actual_WSI_reader=False,
            capture_kernel_status='UNKNOWN', physical_capture_claim=False,
            storage_scope='Full resident RGB and full global centers; requested views only'))
        self.validate()

    def _check_rgb(self):
        rgb = self._rgb
        if (type(rgb) is not np.ndarray or rgb.dtype != np.dtype('uint8') or rgb.ndim != 3
                or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1 or not rgb.flags.c_contiguous
                or max(rgb.shape[:2]) > 2**31 - 1):
            raise ValueError('Borrowed C-contiguous RGB_UINT8_0_255 HWC required')

    def _checked_centers(self):
        values = self._centers_input
        n = len(self._support_ids)
        if hasattr(values, 'convention') or hasattr(values, 'support_operator'):
            raise ValueError('Original global centers required; no legacy layout object')
        if type(values) is np.ndarray:
            if values.shape != (n, 2):
                raise ValueError('Original global center axes [N,2] required')
        elif type(values) in (tuple, list):
            if len(values) != n or any(type(row) not in (tuple, list, np.ndarray) or len(row) != 2 for row in values):
                raise ValueError('Original global center axes [N,2] required')
        else:
            raise ValueError('Plain original global center array required')
        self._costs['center_conversion_calls'] += 1
        centers = np.asarray(values, dtype=np.float64)
        if centers is not values:
            self._costs['center_conversion_bytes'] += centers.nbytes
        if not centers.flags.c_contiguous:
            self._costs['center_conversion_bytes'] += centers.nbytes
            centers = np.ascontiguousarray(centers)
        if centers is not values:
            self._costs['max_center_conversion_work_bytes'] = max(
                self._costs['max_center_conversion_work_bytes'], 2 * centers.nbytes)
        if (not np.isfinite(centers).all() or np.any(centers < 0)
                or np.any(centers[:, 0] >= self._rgb.shape[1])
                or np.any(centers[:, 1] >= self._rgb.shape[0])):
            raise ValueError('Finite original global centers inside RGB required')
        return centers

    def validate(self):
        self._costs['validation_calls_attempted'] += 1
        self._check_rgb()
        if (id(self._rgb), self._rgb.shape, self._rgb.strides, self._rgb.dtype.str) != self._rgb_structure:
            raise ValueError('Borrowed RGB structure changed')
        if (_supports(self._supports_input) != self._support_ids
                or image_views._plain_source(self._source_input) != self._source_identity
                or set(vars(self._recipe)) != {'_side_pixels'}
                or self._recipe.metadata() != self._recipe_metadata):
            raise ValueError('Borrowed original roster/source identity/recipe changed')
        if self._array_record(self._rgb) != self._rgb_record:
            raise ValueError('Borrowed full RGB content changed')
        if (self._array_record(self._checked_centers()) != self._center_record
                or self._array_record(self._centers) != self._center_record):
            raise ValueError('Original global centers changed')
        self._costs['validation_calls'] += 1

    def _renderer_receipt(self, receipt):
        costs = receipt['costs']
        self._costs['renderer_calls'] += 1
        for target, key in (('render_calls', 'render_calls'), ('render_ROI_bytes', 'ROI_bytes'),
                ('rendered_output_bytes', 'output_array_bytes'),
                ('renderer_identity_hash_bytes', 'identity_hash_bytes')):
            self._costs[target] += costs[key]
        # Frozen renderer: RGB twice, centers once, five output arrays, clipped boxes.
        self._costs['renderer_full_hash_calls'] += 9
        self._costs['hash_bytes'] += costs['identity_hash_bytes']
        self._costs['max_renderer_known_work_bytes'] = max(
            self._costs['max_renderer_known_work_bytes'], costs['known_peak_work_bytes'])
        self._costs['max_renderer_workspace_bytes'] = max(
            self._costs['max_renderer_workspace_bytes'], costs['maximum_render_workspace_bytes'])
        # Three renderer metadata digests: recipe, stable input and full receipt.
        stable = {key: value for key, value in receipt.items() if key not in ('costs', 'input_identity', 'identity')}
        complete = {key: value for key, value in receipt.items() if key != 'identity'}
        size = len(canonical(receipt['recipe'])) + len(canonical(stable)) + len(canonical(complete))
        self._costs['metadata_hash_calls'] += 3
        self._costs['metadata_hash_bytes'] += size
        self._costs['hash_bytes'] += size

    def read_batch(self, start, stop):
        try:
            self._read_attempt(start, stop, len(self._support_ids))
            self.validate()
            self._costs['renderer_calls_attempted'] += 1
            try:
                result = image_views.make_h_only_views(self._rgb, case_id=self._case_id,
                    patient_id=self._patient_id, support_ids=self._support_ids[start:stop],
                    centers_xy=self._centers[start:stop], recipe=self._recipe,
                    source_identity=self._source_identity, coordinate_transform_id=self._transform,
                    max_work_bytes=self._max_work_bytes)
            except BaseException:
                self._costs['renderer_failures_without_receipt'] += 1
                raise
            receipt = result.receipt
            self._renderer_receipt(receipt)
            batch = result.image
            size = self._materialized(batch)
            if (type(batch) is not NativeHOnlyBatch or batch.support_ids != self._support_ids[start:stop]
                    or batch.case_id != self._case_id or batch.patient_id != self._patient_id
                    or batch.input_recipe_id != self.describe()['input_recipe_id']
                    or batch.geometry_feature_names != image_views.GEOMETRY_FEATURE_NAMES):
                raise ValueError('Renderer changed original support/recipe binding')
            self.validate()
            self._returned(batch, size)
            return batch
        except BaseException:
            self._costs['read_calls_failed'] += 1
            raise
