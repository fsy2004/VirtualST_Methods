"""Permit-bound raw-image/selection/native-count intake; no model construction.

Only ``fit_predict_score`` permits open payloads. Selection establishes the
complete ordered support before counts; its rows are never filtered by RNA.
The frozen native count reader is imported lazily, after role/order/size guards.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import csv
import hashlib
from io import BytesIO, StringIO
import math
import re

import numpy as np

from .contracts import (CASES, FIT_CASES, SCORE_CASES, ExecutionError,
                        ObservationGate, digest)


_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
_SHA = re.compile(r'[0-9a-fA-F]{64}\Z')


@dataclass(frozen=True, eq=False)
class CaseImage:
    case_id: str
    image: object
    support_ids: tuple
    gene_ids: tuple
    source_key: str
    geometry_identity: str
    image_identity: str
    neighbor_pairs: np.ndarray
    card_id: str
    binding_identity: str

    @property
    def input_identity(self):
        return self.binding_identity


@dataclass(frozen=True, eq=False)
class CaseBinding:
    """Verified H-only prediction ancestry, with no RGB array retained."""
    case_id: str
    support_ids: tuple
    gene_ids: tuple
    source_key: str
    input_identity: str
    geometry_identity: str
    image_identity: str
    card_id: str

    @property
    def binding_identity(self):
        return self.input_identity


@dataclass(frozen=True, eq=False)
class Truth:
    Y: np.ndarray
    M: np.ndarray
    support_ids: tuple
    gene_ids: tuple
    source_key: str
    case_id: str
    input_identity: str
    geometry_identity: str
    image_identity: str
    count_identity: str


@dataclass(frozen=True, eq=False)
class FitData:
    batch: object
    means: np.ndarray
    summary: dict
    case_images: tuple


def _add(ledger, key, amount=1):
    if ledger is not None:
        ledger.add(key, amount)


def _event(ledger, stage, **fields):
    if ledger is not None:
        ledger.event(stage, **fields)


def _limit(permit, name, *, optional=False):
    limits = permit.card.get('limits')
    value = limits.get(name) if isinstance(limits, dict) else None
    if value is None and optional:
        return None
    if type(value) is not int or value <= 0:
        raise ExecutionError('INPUT_LIMIT', 'positive finite integer ' + name + ' required')
    return value


def _bounded(permit, name, value):
    if value > _limit(permit, name):
        raise ExecutionError('INPUT_LIMIT', name)


def _frozen(value, dtype):
    arr = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)


def _panel(permit):
    panel = permit.card.get('panel', {})
    genes = panel.get('gene_ids')
    if (not isinstance(genes, (list, tuple)) or not genes
            or any(type(g) is not str or not g or any(c in g for c in '\t\r\n') for g in genes)
            or len(set(genes)) != len(genes) or not isinstance(panel.get('identity'), str)
            or not panel['identity']):
        raise ExecutionError('INPUT_BINDING', 'explicit fixed ordered panel required')
    return tuple(genes)


def _case(permit, case_id):
    # This must precede case/path access, metadata-derived allocations or imports
    # of the payload readers. A real CardPermit validates its release beforehand.
    permit.require('fit_predict_score')
    if case_id not in CASES:
        raise ExecutionError('INPUT_BINDING', 'unknown case')
    case = permit.case(case_id)
    expected_role = 'fit' if case_id in FIT_CASES else 'score'
    if (case.get('case_id') != case_id or case.get('role') != expected_role
            or not isinstance(case.get('source_key'), str) or not case['source_key']):
        raise ExecutionError('INPUT_BINDING', 'case/source/role mismatch')
    for name in ('width', 'height', 'window_side'):
        if type(case.get(name)) is not int or case[name] <= 0:
            raise ExecutionError('INPUT_BINDING', 'positive integer ' + name + ' required')
    if case.get('orientation') not in (None, 1) or isinstance(case.get('orientation'), bool):
        raise ExecutionError('IMAGE_HEADER', 'only unrotated EXIF orientation 1 accepted')
    return case


def _pin(case, kind):
    pin = case.get(kind, {})
    if (not isinstance(pin, dict) or not isinstance(pin.get('path'), str) or not pin['path']
            or type(pin.get('bytes')) is not int or pin['bytes'] < 1
            or not isinstance(pin.get('sha256'), str) or _SHA.fullmatch(pin['sha256']) is None):
        raise ExecutionError('INPUT_BINDING', 'complete ' + kind + ' pin required')
    return {**pin, 'sha256': pin['sha256'].lower()}


def _binding(permit, case):
    return digest({'card_id': permit.card_id, 'case': case,
                   'panel_identity': permit.card['panel']['identity'],
                   'gene_ids': list(_panel(permit))})


def card_case_binding_identity(card, case_id):
    """Pure metadata binding used by the independent artifact verifier."""
    cases = card.get('cases') if isinstance(card, dict) else None
    if not isinstance(cases, (list, tuple)):
        raise ExecutionError('INPUT_BINDING', 'ordered normalized card cases required')
    rows = [case for case in cases if isinstance(case, dict) and case.get('case_id') == case_id]
    if len(rows) != 1 or not isinstance(card.get('card_id'), str) or not card['card_id']:
        raise ExecutionError('INPUT_BINDING', 'unique card case/card_id required')
    panel = card.get('panel', {})
    genes = panel.get('gene_ids')
    if not isinstance(genes, (list, tuple)) or not genes or not panel.get('identity'):
        raise ExecutionError('INPUT_BINDING', 'ordered card panel required')
    return digest({'card_id': card['card_id'], 'case': rows[0],
                   'panel_identity': panel['identity'], 'gene_ids': list(genes)})


def _support_count(case, count):
    for key in ('expected_support_count', 'selection_rows'):
        expected = case.get(key)
        if expected is not None and (type(expected) is not int or expected <= 0 or count != expected):
            raise ExecutionError('INPUT_BINDING', key + ' differs from ordered supports')


def _read_pinned(permit, case, kind, cap_name, ledger):
    pin = _pin(case, kind)
    _bounded(permit, cap_name, pin['bytes'])
    path = permit.input_path(case['case_id'], kind)
    if path.stat().st_size != pin['bytes']:
        raise ExecutionError('INPUT_SIZE', kind)
    _add(ledger, kind + '_read_attempts')
    with path.open('rb') as stream:
        raw = stream.read(_limit(permit, cap_name) + 1)
    _add(ledger, kind + '_bytes_read', len(raw))
    if len(raw) != pin['bytes'] or len(raw) > _limit(permit, cap_name):
        raise ExecutionError('INPUT_SIZE', kind)
    _add(ledger, kind + '_source_hashes')
    _add(ledger, kind + '_source_hash_bytes', len(raw))
    if hashlib.sha256(raw).hexdigest() != pin['sha256']:
        raise ExecutionError('INPUT_SHA256', kind)
    return raw


def _grid_integer(token):
    if not isinstance(token, str) or len(token) > 128 or _NUMBER.fullmatch(token) is None:
        raise ExecutionError('SELECTION_GRID', 'finite exact integer x/y required')
    try:
        value = Decimal(token)
        if not value.is_finite() or abs(value) > 2**53 or value != value.to_integral_value():
            raise ExecutionError('SELECTION_GRID', 'fractional or unbounded x/y')
        return int(value)
    except InvalidOperation as exc:
        raise ExecutionError('SELECTION_GRID', 'invalid x/y') from exc


def _selection(permit, case, ledger):
    raw = _read_pinned(permit, case, 'selection', 'max_selection_bytes', ledger)
    try:
        reader = csv.reader(StringIO(raw.decode('utf-8-sig'), newline=''), delimiter='\t', strict=True)
        header = next(reader)
        if len(set(header)) != len(header) or not {'x', 'y', 'pixel_x', 'pixel_y'} <= set(header):
            raise ExecutionError('SELECTION_HEADER', 'unique x/y/pixel_x/pixel_y columns required')
        columns = [header.index(name) for name in ('x', 'y', 'pixel_x', 'pixel_y')]
        supports, centers, seen = [], [], set()
        maximum = _limit(permit, 'max_supports')
        for fields in reader:
            if len(fields) != len(header):
                raise ExecutionError('SELECTION_ROW', 'row width')
            if len(supports) >= maximum:
                raise ExecutionError('INPUT_LIMIT', 'max_supports')
            x, y, px, py = [fields[i] for i in columns]
            ident = f'{_grid_integer(x)}x{_grid_integer(y)}'
            if ident in seen:
                raise ExecutionError('SELECTION_GRID', 'duplicate grid ID')
            # Pixel values are literal finite coordinates, never rounded/affine.
            if len(px) > 128 or len(py) > 128:
                raise ExecutionError('SELECTION_CENTER', 'unbounded pixel token')
            center = (float(px), float(py))
            if (not all(math.isfinite(v) for v in center) or center[0] < 0 or center[1] < 0
                    or center[0] >= case['width'] or center[1] >= case['height']):
                raise ExecutionError('SELECTION_CENTER', 'outside raw image')
            supports.append(ident); centers.append(center); seen.add(ident)
        if not supports:
            raise ExecutionError('SELECTION_ROW', 'empty selection')
        _support_count(case, len(supports))
        _add(ledger, 'selection_rows', len(supports))
        return tuple(supports), np.asarray(centers, dtype=np.float64)
    except (UnicodeError, csv.Error, StopIteration, ValueError) as exc:
        raise ExecutionError('SELECTION_FORMAT', str(exc)) from exc


def _image_bytes(permit, case):
    pixels = case['width'] * case['height']
    _bounded(permit, 'max_image_pixels', pixels)
    rgb_bytes = pixels * 3
    _bounded(permit, 'max_image_array_bytes', rgb_bytes)
    # PIL decode + NumPy transfer + accepted immutable ImageInput copy coexist.
    peak = 3 * rgb_bytes + _pin(case, 'image')['bytes']
    cap = _limit(permit, 'max_adapter_working_bytes', optional=True)
    if cap is not None and peak > cap:
        raise ExecutionError('INPUT_LIMIT', 'max_adapter_working_bytes')
    return rgb_bytes, peak


def _orientation_before_decode(raw, decoded, image_module):
    if decoded.format == 'JPEG':
        return decoded.getexif().get(274, 1)
    # Pillow's PNG getexif() can call load() when eXIf follows IDAT. Inspect
    # bounded compressed chunks instead so orientation is known before pixels.
    offset, orientation, seen = 8, 1, False
    while offset + 12 <= len(raw):
        size = int.from_bytes(raw[offset:offset + 4], 'big')
        end = offset + 12 + size
        if end > len(raw):
            raise ExecutionError('IMAGE_HEADER', 'truncated PNG chunk')
        kind = raw[offset + 4:offset + 8]
        if kind == b'eXIf':
            if seen:
                raise ExecutionError('IMAGE_HEADER', 'duplicate PNG EXIF')
            seen = True
            exif = image_module.Exif()
            exif.load(raw[offset + 8:offset + 8 + size])
            orientation = exif.get(274, 1)
        offset = end
        if kind == b'IEND':
            break
    return orientation


def load_image(permit, case_id, *, ledger=None):
    """Read only raw RGB and ordered selection, never count/header/cache data."""
    case = _case(permit, case_id)
    genes = _panel(permit)
    rgb_bytes, peak = _image_bytes(permit, case)
    supports, centers = _selection(permit, case, ledger)
    from virtualst.he_st_native_geometry_v001 import GeometryLimits, build_geometry
    from virtualst.he_st_native_learner_v001.contracts import ImageInput
    from virtualst.he_st_native_scoring_v001 import make_neighbor_pairs
    geometry_values = permit.card['limits'].get('geometry_limits', {})
    if not isinstance(geometry_values, dict):
        raise ExecutionError('INPUT_LIMIT', 'geometry_limits dictionary required')
    geometry_limits = GeometryLimits(**geometry_values)
    if len(supports) > geometry_limits.max_supports:
        raise ExecutionError('INPUT_LIMIT', 'geometry max_supports')
    geometry = build_geometry(source_id=case['source_key'], image_id=case_id,
        image_width=case['width'], image_height=case['height'], support_ids=supports,
        centers_xy=centers, window_side=case['window_side'], tokens_per_side=14,
        limits=geometry_limits)
    pairs = make_neighbor_pairs(centers, case['window_side'], radius_factor=1.5,
                               max_pairs=_limit(permit, 'max_neighbor_pairs'))
    raw = _read_pinned(permit, case, 'image', 'max_image_compressed_bytes', ledger)
    from PIL import Image
    try:
        with Image.open(BytesIO(raw)) as decoded:
            if (decoded.format not in ('PNG', 'JPEG') or decoded.mode != 'RGB'
                    or decoded.size != (case['width'], case['height'])):
                raise ExecutionError('IMAGE_HEADER', 'exact pinned PNG/JPEG RGB dimensions required')
            orientation = _orientation_before_decode(raw, decoded, Image)
            if type(orientation) is not int or orientation != 1:
                raise ExecutionError('IMAGE_HEADER', 'EXIF orientation must be 1; no autorotate')
            _add(ledger, 'image_decode_attempts')
            decoded.load()
            _add(ledger, 'image_decoded_rgb_bytes', rgb_bytes)
            value = np.asarray(decoded, dtype=np.uint8)
            _add(ledger, 'image_numpy_copy_bytes', rgb_bytes)
            image = ImageInput(value, geometry)
            _add(ledger, 'image_immutable_copy_bytes', rgb_bytes)
    except ExecutionError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ExecutionError('IMAGE_DECODE', str(exc)) from exc
    # Exactly one pixel identity hash, retained for subsequent counts/persistence.
    image_identity = image.identity
    _add(ledger, 'image_pixel_hashes'); _add(ledger, 'image_pixel_hash_bytes', rgb_bytes)
    result = CaseImage(case_id, image, supports, genes, case['source_key'],
        geometry.identity, image_identity, _frozen(pairs, np.int64), permit.card_id,
        _binding(permit, case))
    _event(ledger, 'image_loaded', case_id=case_id, support_rows=len(supports),
           rgb_bytes=rgb_bytes, known_image_peak_bytes=peak,
           geometry_retained_bytes_upper=geometry.cost['retained_array_bytes_upper'],
           geometry_identity=result.geometry_identity, image_identity=image_identity)
    return result


def load_counts(permit, case_image, *, purpose, gate=None, ledger=None):
    """Read one fixed native observation; score intake consumes its gate first."""
    # The stage check is deliberately before inspecting the supplied image.
    permit.require('fit_predict_score')
    if type(case_image) not in (CaseImage, CaseBinding):
        raise ExecutionError('INPUT_BINDING', 'CaseImage or verified CaseBinding required')
    case = _case(permit, case_image.case_id)
    _support_count(case, len(case_image.support_ids))
    if purpose not in ('fit', 'score') or case['role'] != purpose:
        raise ExecutionError('COUNT_ROLE', 'fitting and adaptive scoring roles are fixed')
    if (case_image.card_id != permit.card_id or case_image.binding_identity != _binding(permit, case)
            or case_image.gene_ids != _panel(permit)
            or case_image.source_key != case['source_key']
            or not case_image.support_ids or len(set(case_image.support_ids)) != len(case_image.support_ids)):
        raise ExecutionError('INPUT_BINDING', 'ordered image/selection/panel/card mismatch')
    if type(case_image) is CaseImage and (case_image.support_ids != case_image.image.geometry.support_ids
            or case_image.geometry_identity != case_image.image.geometry.identity):
        raise ExecutionError('INPUT_BINDING', 'image geometry mismatch')
    if type(case_image) is CaseBinding and purpose != 'score':
        raise ExecutionError('COUNT_ROLE', 'prediction binding is for scoring intake only')
    if purpose == 'score':
        if type(gate) is not ObservationGate:
            raise ExecutionError('HELD_OBSERVATION_ORDER', 'exact ObservationGate required')
        gate.consume(permit.card_id, case_image.case_id)
    elif gate is not None:
        raise ExecutionError('COUNT_ROLE', 'fitting intake does not accept a held gate')
    # Failed bounds/decodes also consume a held attempt. No count header is opened
    # until these caps have bounded the frozen reader's initial dense allocation.
    pin = _pin(case, 'counts')
    _bounded(permit, 'max_count_compressed_bytes', pin['bytes'])
    array_bytes = len(case_image.support_ids) * len(case_image.gene_ids) * 9
    _bounded(permit, 'max_count_array_bytes', array_bytes)
    cap = _limit(permit, 'max_adapter_working_bytes', optional=True)
    if cap is not None and 2 * array_bytes + pin['bytes'] > cap:
        raise ExecutionError('INPUT_LIMIT', 'max_adapter_working_bytes')
    path = permit.input_path(case_image.case_id, 'counts')
    if path.stat().st_size != pin['bytes']:
        raise ExecutionError('INPUT_SIZE', 'counts')
    assay, support = permit.card.get('assay'), permit.card.get('support')
    if any(type(s) is not str or not s.strip() for s in (assay, support)):
        raise ExecutionError('INPUT_BINDING', 'explicit assay/support required')
    from virtualst.data import load_her2st_counts
    _add(ledger, 'original_count_read_attempts')
    _add(ledger, 'count_source_hash_attempts')
    _add(ledger, 'count_native_allocation_bytes', array_bytes)
    try:
        observation = load_her2st_counts(path, support_ids=case_image.support_ids,
            gene_ids=case_image.gene_ids, expected_sha256=pin['sha256'], assay=assay,
            support=support, source=case['source_key'],
            max_compressed_bytes=_limit(permit, 'max_count_compressed_bytes'),
            max_decompressed_bytes=_limit(permit, 'max_count_decompressed_bytes'))
    except (ValueError, OSError) as exc:
        raise ExecutionError('COUNT_DECODE', str(exc)) from exc
    if (observation.support_ids != case_image.support_ids
            or observation.gene_ids != case_image.gene_ids or observation.assay != assay
            or observation.support != support):
        raise ExecutionError('INPUT_BINDING', 'native reader changed ordered binding')
    Y = _frozen(observation.counts.detach().cpu().numpy(), np.float64)
    M = _frozen(observation.observed.detach().cpu().numpy(), np.bool_)
    if (Y.shape != (len(case_image.support_ids), len(case_image.gene_ids)) or M.shape != Y.shape
            or not np.array_equal(np.isnan(Y), ~M) or not np.isfinite(Y[M]).all()
            or np.any(Y[M] < 0)):
        raise ExecutionError('COUNT_DECODE', 'invalid native observation/missing mask')
    _add(ledger, 'original_count_reads'); _add(ledger, 'count_compressed_bytes_read', pin['bytes'])
    _add(ledger, 'count_source_hash_bytes', pin['bytes'])
    _add(ledger, 'count_immutable_copy_bytes', array_bytes)
    ident = digest({'binding': case_image.binding_identity, 'counts': pin,
        'support_ids': list(case_image.support_ids), 'gene_ids': list(case_image.gene_ids),
        'geometry_identity': case_image.geometry_identity, 'assay': assay, 'support': support})
    _event(ledger, 'counts_loaded', case_id=case_image.case_id, purpose=purpose,
        native_array_bytes=array_bytes, known_count_peak_bytes=2 * array_bytes + pin['bytes'],
        input_identity=ident)
    return Truth(Y, M, case_image.support_ids, case_image.gene_ids, case['source_key'],
                 case_image.case_id, case_image.input_identity, case_image.geometry_identity,
                 case_image.image_identity, ident)


def bind_prediction(permit, case_id, metadata):
    """Bind already verified prediction metadata without reopening H or RNA.

    The artifact verifier authenticates the full prediction and its support/order
    metadata before the observation gate is issued. This function additionally
    checks that ancestry against this permit's frozen raw-input/panel identity.
    """
    case = _case(permit, case_id)
    if case_id not in SCORE_CASES or not isinstance(metadata, dict):
        raise ExecutionError('INPUT_BINDING', 'scoring prediction metadata required')
    supports, genes = metadata.get('support_ids'), metadata.get('gene_ids')
    if (not isinstance(supports, (list, tuple)) or not supports
            or any(type(s) is not str or not s or len(s) > 4096 for s in supports)
            or len(set(supports)) != len(supports) or len(supports) > _limit(permit, 'max_supports')
            or not isinstance(genes, (list, tuple)) or tuple(genes) != _panel(permit)
            or metadata.get('case_id') != case_id or metadata.get('source_key') != case['source_key']
            or metadata.get('panel_identity') != permit.card['panel']['identity']
            or metadata.get('input_identity') != _binding(permit, case)
            or any(not isinstance(metadata.get(k), str) or _SHA.fullmatch(metadata[k]) is None
                   for k in ('geometry_identity', 'image_identity'))):
        raise ExecutionError('INPUT_BINDING', 'prediction support/panel/input ancestry mismatch')
    _support_count(case, len(supports))
    if (metadata.get('support_order_identity') is not None
            and metadata['support_order_identity'] != digest(list(supports))):
        raise ExecutionError('INPUT_BINDING', 'support order identity mismatch')
    return CaseBinding(case_id, tuple(supports), tuple(genes), case['source_key'],
        metadata['input_identity'], metadata['geometry_identity'], metadata['image_identity'], permit.card_id)


def load_fitting(permit, *, ledger=None):
    """Load exactly four fit cases once, with shared case-equal preprocessing."""
    permit.require('fit_predict_score')
    genes = _panel(permit)
    cases = [_case(permit, ident) for ident in FIT_CASES]
    rgb_sizes = [_image_bytes(permit, case)[0] for case in cases]
    # All fit RGB retained, one transient decode/copy pair; never all eight RGB.
    fit_cap = _limit(permit, 'max_fitting_bytes')
    base_peak = sum(rgb_sizes) + 2 * max(rgb_sizes) + max(_pin(c, 'image')['bytes'] for c in cases)
    if base_peak > fit_cap:
        raise ExecutionError('INPUT_LIMIT', 'max_fitting_bytes before first payload')
    from virtualst.he_st_native_learner_v001.contracts import Example, GlobalBatch
    images, examples, means, rows, count_inputs = [], [], [], [], []
    retained_extra = 0
    for case in cases:
        image = load_image(permit, case['case_id'], ledger=ledger)
        # Bound the next native reader before invoking it; includes independent
        # Example copies and later GlobalBatch concatenation + immutable copies.
        native_bytes = len(image.support_ids) * len(genes) * 9
        geometry_bytes = image.image.geometry.cost['retained_array_bytes_upper']
        retained_extra += geometry_bytes + native_bytes * 3 + len(image.support_ids) * 24
        if base_peak + retained_extra > fit_cap:
            raise ExecutionError('INPUT_LIMIT', 'max_fitting_bytes before count allocation')
        truth = load_counts(permit, image, purpose='fit', ledger=ledger)
        observed_per_gene = truth.M.sum(axis=0)
        if np.any(observed_per_gene == 0):
            raise ExecutionError('FIT_PANEL_MISSING', 'each fit case must observe every fixed-panel gene')
        active = truth.M.any(axis=1)
        n_active = int(active.sum())
        if not n_active:
            raise ExecutionError('FIT_EMPTY', case['case_id'])
        weights = np.zeros(len(active), dtype=np.float64)
        weights[active] = 1. / (len(FIT_CASES) * n_active)
        means.append(np.where(truth.M, truth.Y, 0.).sum(axis=0) / observed_per_gene)
        examples.append(Example(image.image, truth.Y, truth.M, weights)); images.append(image)
        rows.append({'case_id': case['case_id'], 'rows': len(active), 'active_rows': n_active,
                     'observed_entries': int(truth.M.sum())})
        count_inputs.append(truth.input_identity)
        _add(ledger, 'fit_example_copy_bytes', native_bytes + weights.nbytes)
        del truth
    common_means = _frozen(np.stack(means).mean(axis=0), np.float64)
    batch = GlobalBatch(tuple(examples), genes)
    _add(ledger, 'fit_batch_constructions')
    _add(ledger, 'fit_batch_concatenation_and_copy_bytes', 2 * sum(
        e.targets.nbytes + e.observed.nbytes + e.weights.nbytes for e in examples))
    summary = {'case_ids': list(FIT_CASES), 'gene_ids': list(genes),
        'panel_identity': permit.card['panel']['identity'],
        'panel_metadata_pin': permit.card['panel'].get('metadata_pin'),
        'means_sha256': hashlib.sha256(memoryview(common_means).cast('B')).hexdigest(),
        'means_policy': 'mean_of_four_fit_case_gene_means_observed_only',
        'initialization_policy': 'fit_only_common_means_before_original_ridge_anchors',
        'row_weights': 'active_rows=1/(4*n_active_case); inactive_rows=0',
        'row_counts': rows, 'input_identities': count_inputs,
        'known_adapter_peak_bytes_upper': base_peak + retained_extra,
        'all_eight_rgb_resident': False}
    _event(ledger, 'fitting_loaded', **summary)
    return FitData(batch, common_means, summary, tuple(images))
