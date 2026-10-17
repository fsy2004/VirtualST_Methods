"""Selection-only micro planning and permit-bound native subset intake.

The preparation context is deliberately not an execution permit: its only path
capability is a pinned selection TSV. A subset changes rows, never image pixels,
native bag footprints, global token coordinates or complete feature contexts.
"""
from copy import deepcopy
import hashlib
from io import BytesIO

import numpy as np

from virtualst.he_st_native_execution_v001 import adapter as frozen
from virtualst.he_st_native_execution_v001.card import _json, _path, _ref, _root
from virtualst.he_st_native_execution_v001.contracts import ExecutionError, canonical, digest

from . import CASES, FIT_CASES, PLAN_SCHEMA


SEED, FIT_SUPPORTS, SCORE_SUPPORTS = 20261017, 16, 32
CaseImage, CaseBinding, Truth, FitData = frozen.CaseImage, frozen.CaseBinding, frozen.Truth, frozen.FitData
load_counts, bind_prediction = frozen.load_counts, frozen.bind_prediction
card_case_binding_identity = frozen.card_case_binding_identity


class _SelectionPreparationOnly:
    """Narrow preparation capability; never accepts image or count paths.

    This also wraps released selection access when replaying the original full
    selection. It cannot issue releases or stand in for an execution permit.
    """
    def __init__(self, root, card, *, permit=None):
        self.root, self.card, self.permit = _root(root), card, permit
        self.cases = {case['case_id']: case for case in _ordered_cases(card)}

    def input_path(self, case_id, kind):
        if kind != 'selection' or case_id not in self.cases:
            raise ExecutionError('SELECTION_PREPARATION_ONLY', 'only original selection paths allowed')
        if self.permit is not None:
            return self.permit.input_path(case_id, 'selection')
        return _path(self.root, frozen._pin(self.cases[case_id], 'selection')['path'])


def _ordered_cases(card):
    cases = card.get('cases') if isinstance(card, dict) else None
    if (not isinstance(cases, (list, tuple)) or len(cases) != len(CASES)
            or any(not isinstance(case, dict) for case in cases)
            or tuple(case.get('case_id') for case in cases) != CASES):
        raise ExecutionError('SUPPORT_PLAN', 'exact ordered eight cases required')
    for case in cases:
        expected_role = 'fit' if case['case_id'] in FIT_CASES else 'score'
        if (case.get('role') != expected_role or any(type(case.get(k)) is not int or case[k] <= 0
                                                   for k in ('width', 'height'))):
            raise ExecutionError('SUPPORT_PLAN', 'case role or original dimensions invalid')
    return cases


def _record(case, supports, centers):
    """One deterministic record, after the original selection parser accepted it."""
    size = FIT_SUPPORTS if case['case_id'] in FIT_CASES else SCORE_SUPPORTS
    if len(supports) < size:
        raise ExecutionError('SUPPORT_PLAN', 'too few original rows for ' + case['case_id'])
    ranked = sorted(range(len(supports)), key=lambda index: (
        hashlib.sha256(canonical([SEED, case['case_id'], index, supports[index]])).digest(), index))[:size]
    selected = sorted(ranked)
    return {'case_id': case['case_id'], 'selection': frozen._pin(case, 'selection'),
        'full_support_ids': list(supports), 'full_centers_xy': np.asarray(centers).tolist(),
        'ranked_indices': ranked, 'selected_indices': selected,
        'support_ids': [supports[i] for i in selected],
        'centers_xy': [list(centers[i]) for i in selected],
        'original_selection_rows': len(supports)}


def prepare_support_plan(root, base_card):
    """Read exactly eight original selection TSVs, with no image/RNA capability.

    ``base_card`` is a metadata object or a repository-relative metadata path.
    The caller persists and binds the returned JSON before any RNA stream.
    """
    root = _root(root)
    if not isinstance(base_card, dict):
        base_card = _json(_path(root, _ref(root, base_card)))
    if not isinstance(base_card.get('card_id'), str) or not base_card['card_id']:
        raise ExecutionError('SUPPORT_PLAN', 'base card identity required')
    context = _SelectionPreparationOnly(root, deepcopy(base_card))
    records = []
    for case in _ordered_cases(context.card):
        # The frozen parser retains its exact grid, center, pin and byte guards.
        supports, centers = frozen._selection(context, case, None)
        records.append(_record(case, supports, centers))
    return {'schema': PLAN_SCHEMA, 'seed': SEED, 'base_card_id': base_card['card_id'],
        'fit_supports': FIT_SUPPORTS, 'score_supports': SCORE_SUPPORTS, 'cases': records}


def _plan_records(permit):
    """Validate all eight card-bound plans before the first fitting RNA read."""
    plan = permit.card.get('support_plan')
    if (not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA
            or type(plan.get('seed')) is not int or plan['seed'] != SEED
            or plan.get('fit_supports') != FIT_SUPPORTS or plan.get('score_supports') != SCORE_SUPPORTS
            or not isinstance(plan.get('base_card_id'), str) or not plan['base_card_id']):
        raise ExecutionError('SUPPORT_PLAN', 'exact seeded plan required')
    if 'identity' in plan:
        embedded = {key: value for key, value in plan.items() if key not in ('metadata_pin', 'identity')}
        if plan['identity'] != digest(embedded):
            raise ExecutionError('SUPPORT_PLAN', 'embedded plan identity differs')
    records = plan.get('cases')
    if (not isinstance(records, list) or len(records) != len(CASES)
            or any(not isinstance(row, dict) for row in records)
            or tuple(row.get('case_id') for row in records) != CASES):
        raise ExecutionError('SUPPORT_PLAN', 'all eight ordered plans required')
    cases = _ordered_cases(permit.card)
    for case, record in zip(cases, records):
        size = FIT_SUPPORTS if case['case_id'] in FIT_CASES else SCORE_SUPPORTS
        count = case.get('original_selection_rows')
        if (type(count) is not int or count < size
                or any(type(case.get(k)) is not int or case[k] != size
                       for k in ('expected_support_count', 'selection_rows'))):
            raise ExecutionError('SUPPORT_PLAN', 'micro/full row cardinality differs')
        full = record.get('full_support_ids')
        if (not isinstance(full, list) or len(full) != count
                or any(type(s) is not str or not s or len(s) > 4096 for s in full)
                or len(set(full)) != count):
            raise ExecutionError('SUPPORT_PLAN', 'complete distinct source-order supports required')
        try:
            centers = np.asarray(record.get('full_centers_xy'), dtype=np.float64)
            if (centers.shape != (count, 2) or not np.isfinite(centers).all()
                    or np.any(centers < 0) or np.any(centers[:, 0] >= case['width'])
                    or np.any(centers[:, 1] >= case['height'])):
                raise ValueError('invalid original centers')
            expected = _record(case, full, centers)
            if canonical(record) != canonical(expected):
                raise ValueError('record differs from exact hash-ranked source subset')
        except (TypeError, ValueError, OverflowError) as exc:
            raise ExecutionError('SUPPORT_PLAN', str(exc)) from exc
    return dict(zip(CASES, records))


def load_image(permit, case_id, *, ledger=None):
    """Rebuild selected complete original bags/context before full RGB decode."""
    case = frozen._case(permit, case_id)
    genes = frozen._panel(permit)
    records = _plan_records(permit)
    rgb_bytes, peak = frozen._image_bytes(permit, case)
    original = {**case, 'expected_support_count': case['original_selection_rows'],
                'selection_rows': case['original_selection_rows']}
    context = _SelectionPreparationOnly(permit.root, permit.card, permit=permit)
    supports, centers = frozen._selection(context, original, ledger)
    record = _record(case, supports, centers)
    if canonical(record) != canonical(records[case_id]):
        raise ExecutionError('SUPPORT_PLAN', 'original selection differs from embedded plan')
    indices = record['selected_indices']
    supports, centers = tuple(supports[i] for i in indices), centers[indices]
    frozen._support_count(case, len(supports))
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
                               max_pairs=frozen._limit(permit, 'max_neighbor_pairs'))
    raw = frozen._read_pinned(permit, case, 'image', 'max_image_compressed_bytes', ledger)
    from PIL import Image
    try:
        with Image.open(BytesIO(raw)) as decoded:
            if (decoded.format not in ('PNG', 'JPEG') or decoded.mode != 'RGB'
                    or decoded.size != (case['width'], case['height'])):
                raise ExecutionError('IMAGE_HEADER', 'exact pinned PNG/JPEG RGB dimensions required')
            orientation = frozen._orientation_before_decode(raw, decoded, Image)
            if type(orientation) is not int or orientation != 1:
                raise ExecutionError('IMAGE_HEADER', 'EXIF orientation must be 1; no autorotate')
            frozen._add(ledger, 'image_decode_attempts')
            decoded.load()
            frozen._add(ledger, 'image_decoded_rgb_bytes', rgb_bytes)
            value = np.asarray(decoded, dtype=np.uint8)
            frozen._add(ledger, 'image_numpy_copy_bytes', rgb_bytes)
            image = ImageInput(value, geometry)
            frozen._add(ledger, 'image_immutable_copy_bytes', rgb_bytes)
    except ExecutionError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ExecutionError('IMAGE_DECODE', str(exc)) from exc
    image_identity = image.identity
    frozen._add(ledger, 'image_pixel_hashes')
    frozen._add(ledger, 'image_pixel_hash_bytes', rgb_bytes)
    result = CaseImage(case_id, image, supports, genes, case['source_key'], geometry.identity,
        image_identity, frozen._frozen(pairs, np.int64), permit.card_id, frozen._binding(permit, case))
    frozen._event(ledger, 'image_loaded', case_id=case_id, support_rows=len(supports),
        original_selection_rows=case['original_selection_rows'], rgb_bytes=rgb_bytes,
        known_image_peak_bytes=peak,
        geometry_retained_bytes_upper=geometry.cost['retained_array_bytes_upper'],
        geometry_identity=result.geometry_identity, image_identity=image_identity)
    return result


def load_fitting(permit, *, ledger=None):
    """Selected fit rows, frozen four-case observed means/active-row weights."""
    permit.require('fit_predict_score')
    _plan_records(permit)
    genes = frozen._panel(permit)
    cases = [frozen._case(permit, ident) for ident in FIT_CASES]
    rgb_sizes = [frozen._image_bytes(permit, case)[0] for case in cases]
    fit_cap = frozen._limit(permit, 'max_fitting_bytes')
    base_peak = sum(rgb_sizes) + 2 * max(rgb_sizes) + max(frozen._pin(c, 'image')['bytes'] for c in cases)
    if base_peak > fit_cap:
        raise ExecutionError('INPUT_LIMIT', 'max_fitting_bytes before first payload')
    from virtualst.he_st_native_learner_v001.contracts import Example, GlobalBatch
    images, examples, means, rows, count_inputs = [], [], [], [], []
    retained_extra = 0
    for case in cases:
        image = load_image(permit, case['case_id'], ledger=ledger)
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
        examples.append(Example(image.image, truth.Y, truth.M, weights))
        images.append(image)
        rows.append({'case_id': case['case_id'], 'rows': len(active), 'active_rows': n_active,
                     'observed_entries': int(truth.M.sum())})
        count_inputs.append(truth.input_identity)
        frozen._add(ledger, 'fit_example_copy_bytes', native_bytes + weights.nbytes)
        del truth
    common_means = frozen._frozen(np.stack(means).mean(axis=0), np.float64)
    batch = GlobalBatch(tuple(examples), genes)
    frozen._add(ledger, 'fit_batch_constructions')
    frozen._add(ledger, 'fit_batch_concatenation_and_copy_bytes', 2 * sum(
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
    frozen._event(ledger, 'fitting_loaded', **summary)
    return FitData(batch, common_means, summary, tuple(images))
