"""Saved-artifact verifier for the NEW three-arm sampled-support micro screen.

No server, credentials, original selection/RNA/image or pretrained weights are
opened.  The immutable five-arm checker supplies only bounded read primitives;
its globals and five-arm verifier are never changed or invoked.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys

REPO = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO / 'work/research_hub_20261016/native_micro_verifier_v001'
OLD_PATH = REPO / 'tools/research_hub_20261016/verify_native_execution_v001.py'
OLD_SHA256 = 'b1eab647e5882a61a23fc2e131bf44206fc9fbaa5d15b272f732b60c1ad56b3a'
if OLD_PATH.stat().st_size > 1024**2 or hashlib.sha256(OLD_PATH.read_bytes()).hexdigest() != OLD_SHA256:
    raise ValueError('immutable safe-primitives source changed')
_spec = importlib.util.spec_from_file_location('native_micro_immutable_safe_primitives', OLD_PATH)
safe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(safe)  # immutable, standard-library-only module
require, canonical, digest = safe.require, safe.canonical, safe.digest
FIT_CASES, SCORE_CASES = safe.FIT_CASES, safe.SCORE_CASES
CASES = FIT_CASES + SCORE_CASES
ARM_IDS = ('frozen_token_mil', 'adapted_profile_bp', 'adapted_profile_observed')
CANDIDATE_ARM, PRIMARY_ARM = ARM_IDS[-1], ARM_IDS[0]
EXPERIMENT_KIND = 'native_three_arm_16fit_32score_micro_v001'


def _source_pins(card, mode):
    paths = (Path(__file__), OLD_PATH, REPO / 'src/virtualst/he_st_native_scoring_v001.py')
    pins = [safe._plain_source_pin(path) for path in paths]
    if mode == 'actual':
        for pin in pins:
            expected = next((p for p in card['source_pins'] if p.get('path') == pin['path']), None)
            require(expected == pin, 'checker/dependency/scorer source differs from frozen micro card')
    return pins


def validate_support_plan(card):
    """Recompute all eight H-only rankings from SAVED full source order only."""
    plan = card.get('support_plan')
    require(type(plan) is dict and plan.get('schema') == 'virtualst.native_micro_support_plan.v001'
            and type(plan.get('seed')) is int and plan['seed'] == 20261017
            and plan.get('fit_supports') == 16 and plan.get('score_supports') == 32,
            'exact seeded sixteen/thirty-two support plan required')
    safe._hash(plan.get('base_card_id'), 'support plan base card')
    safe._hash(plan.get('identity'), 'support plan identity')
    content = {k: v for k, v in plan.items() if k not in ('identity', 'metadata_pin')}
    require(plan['identity'] == digest(content), 'support plan canonical identity mismatch')
    pin = plan.get('metadata_pin')
    require(type(pin) is dict and type(pin.get('bytes')) is int and 0 < pin['bytes'] <= 8 * 1024**2
            and type(pin.get('path')) is str and bool(pin['path']), 'bounded support plan metadata pin required')
    safe._hash(pin.get('sha256'), 'support plan metadata SHA')
    rows = plan.get('cases')
    require(type(rows) is list and [r.get('case_id') for r in rows] == list(CASES),
            'exact eight source-order support-plan cases required')
    for case, row in zip(card['cases'], rows):
        case_id = case['case_id']
        size = 16 if case_id in FIT_CASES else 32
        full = safe._ids(row.get('full_support_ids'), 'full source-order IDs')
        count = len(full)
        require(size <= count <= card['limits'].get('max_supports', 2048) and all(len(s) <= 4096 for s in full)
                and row.get('original_selection_rows') == count and case.get('original_selection_rows') == count
                and case.get('expected_support_count') == size and case.get('selection_rows') == size,
                'original/subset cardinality differs from micro plan')
        safe._equal(row.get('selection'), case['selection'], 'original selection declaration')
        centers = row.get('full_centers_xy')
        require(type(centers) is list and len(centers) == count
                and all(type(p) is list and len(p) == 2 and all(type(n) in (int, float)
                    and math.isfinite(n) for n in p) and 0 <= p[0] < case['width']
                    and 0 <= p[1] < case['height'] for p in centers), 'finite full-order original pixel centers')
        ranked = sorted(range(count), key=lambda i: (hashlib.sha256(
            canonical([20261017, case_id, i, full[i]])).digest(), i))[:size]
        selected = sorted(ranked)
        require(all(type(row.get(k)) is list and all(type(i) is int for i in row[k])
                    for k in ('ranked_indices', 'selected_indices'))
                and row.get('ranked_indices') == ranked and row.get('selected_indices') == selected,
                'H-only hash rank/source-order selection mismatch')
        require(row.get('support_ids') == [full[i] for i in selected]
                and row.get('centers_xy') == [centers[i] for i in selected], 'selected support/center order mismatch')
    require(pin in card['source_pins'], 'support plan metadata pin missing from micro source closure')
    return {row['case_id']: row for row in rows}


def _expected_card(expected_card, mode):
    card = safe.read_json(expected_card) if isinstance(expected_card, (str, os.PathLike)) else expected_card
    require(type(card) is dict, 'external expected micro card required')
    # Bound dict callers before canonicalization duplicates their strings.
    pending, lower_bound, nodes = [(card, 0)], 0, 0
    while pending:
        item, depth = pending.pop()
        nodes += 1
        require(depth <= 64 and nodes <= 1000000, 'expected micro card structural cap')
        if type(item) is dict:
            require(len(item) <= 10000, 'expected micro card dictionary cap')
            pending.extend((v, depth + 1) for v in item.values())
            pending.extend((k, depth + 1) for k in item)
            lower_bound += len(item) * 3
        elif type(item) is list:
            require(len(item) <= 100000, 'expected micro card list cap')
            pending.extend((v, depth + 1) for v in item)
            lower_bound += len(item)
        elif type(item) is str:
            lower_bound += len(item) + 2
        else:
            lower_bound += 1
        require(lower_bound <= 8 * 1024**2, 'expected micro card JSON byte cap')
    blob = canonical(card)
    require(len(blob) <= 8 * 1024**2, 'expected micro card JSON byte cap')
    card = safe._json(blob)
    require(card.get('schema') == 'virtualst.native_micro_card.v001'
            and card.get('mode') == ('fixture' if mode == 'constructed_fixture' else 'actual'),
            'micro expected card schema/mode mismatch')
    content = dict(card)
    cid = content.pop('card_id', None)
    safe._hash(cid, 'micro card')
    require(cid == digest(content), 'micro card canonical digest mismatch')
    require(card.get('experiment_kind') == EXPERIMENT_KIND, 'explicit sampled-support micro scope required')
    pins = card.get('source_pins')
    require(type(pins) is list and pins and len({p.get('path') for p in pins}) == len(pins)
            and card.get('source_digest') == digest(pins), 'micro source freeze mismatch')
    require(type(card.get('cases')) is list and [r.get('case_id') for r in card['cases']] == list(CASES),
            'eight ordered micro cases required')
    for case in card['cases']:
        require(case.get('role') == ('fit' if case['case_id'] in FIT_CASES else 'score')
                and type(case.get('source_key')) is str and bool(case['source_key']), 'case role/source mismatch')
    require(type(card.get('panel')) is dict, 'micro panel required')
    safe._ids(card['panel'].get('gene_ids'), 'micro panel gene order')
    require(card['panel'].get('identity') == digest({k: card['panel'].get(k)
            for k in ('gene_ids', 'metadata_pin')}), 'micro panel identity mismatch')
    require(not card.get('needs'), 'complete prepared micro card required')
    require([a.get('id') for a in card.get('proposal', {}).get('arms', [])] == list(ARM_IDS),
            'exact three ordered micro arms required')
    if mode == 'actual':
        require(len(card['panel']['gene_ids']) == 128, 'actual micro requires fixed 128-gene panel')
    proposal = card['proposal']
    model = proposal.get('model_proposal', {})
    require(all(type(model.get(k)) is int and model[k] == value
                for k, value in (('seed', 20261017), ('K', 8), ('hidden', 64)))
            and type(proposal.get('bp_proposal', {}).get('max_updates')) is int
            and proposal['bp_proposal']['max_updates'] == 64
            and type(proposal.get('observed_proposal', {}).get('max_outer')) is int
            and proposal['observed_proposal']['max_outer'] == 12
            and card['limits'].get('fit_wall_seconds_per_arm') == 300
            and card['limits'].get('total_wall_seconds') == 2400, 'one-seed finite micro opportunities required')
    for arm, family, adapted in zip(proposal['arms'], ('mil', 'profile', 'profile'), (False, True, True)):
        require(arm.get('arm') == family and arm.get('adapt_late') is adapted
                and arm.get('token_retention') == 'patch', 'exact micro arm family/token/adaptation roles')
    if mode == 'actual':
        require(proposal.get('data_roles', {}).get('fitting') == list(FIT_CASES)
                and proposal.get('data_roles', {}).get('adaptive_scoring') == list(SCORE_CASES),
                'exact actual micro fitting/scoring roles')
    primary = proposal.get('primary', {})
    require(primary.get('target_percent') == 30
            and primary.get('minimum_useful_percent_strictly_greater_than') == 20
            and primary.get('hard_case_win_requirement') is None
            and primary.get('strongest_internal_primary_veto') is False, 'prospective micro scoring criterion')
    return card


def _stage0(card, result, mode):
    stage = card.get('stage0')
    require(type(stage) is dict and stage.get('status') == 'PASS_STAGE'
            and stage.get('evidence_kind') == 'REUSED_PASSED_STAGE0', 'passed embedded Stage0 required')
    def raw_json(name, pin_name):
        raw, pin = stage.get(name), stage.get(pin_name)
        require(type(raw) is str and type(pin) is dict and type(pin.get('bytes')) is int,
                'bounded raw Stage0 JSON/pin required: ' + name)
        blob = raw.encode('utf-8')
        require(0 < len(blob) <= 8 * 1024**2 and pin['bytes'] == len(blob)
                and hashlib.sha256(blob).hexdigest() == pin.get('sha256'), 'embedded Stage0 raw bytes/hash mismatch')
        path = pin.get('path')
        require(type(path) is str and path and '\\' not in path and ':' not in path and '\x00' not in path
                and not PurePosixPath(path).is_absolute() and str(PurePosixPath(path)) == path
                and '..' not in PurePosixPath(path).parts, 'portable Stage0 declaration path required')
        return safe._json(blob)
    base = raw_json('raw_card_json', 'card_pin')
    base_copy = raw_json('raw_base_card_json' if 'raw_base_card_json' in stage else 'raw_card_json', 'base_card_pin')
    terminal = raw_json('raw_result_json', 'result_pin')
    supervisor = raw_json('raw_supervisor_json', 'supervisor_pin')
    receipt = raw_json('raw_receipt_json', 'receipt_pin')
    safe._equal(base, base_copy, 'Stage0 prepared/saved card copies')
    identity = dict(base)
    cid = identity.pop('card_id', None)
    require(base.get('schema') == 'virtualst.native_execution_card.v001' and cid == digest(identity)
            and base.get('mode') == card['mode'] and not base.get('needs')
            and stage.get('base_card_id') == cid and card['support_plan']['base_card_id'] == cid,
            'Stage0 canonical card/mode/plan ancestry')
    require(terminal.get('schema') == 'virtualst.native_execution_result.v001'
            and terminal.get('status') == 'PASS_STAGE' and terminal.get('mode') == card['mode']
            and terminal.get('card_id') == cid and terminal.get('source_digest') == base.get('source_digest')
            and terminal.get('panel_identity') == base.get('panel', {}).get('identity')
            and not any(key in terminal for key in ('models', 'predictions', 'truths', 'aggregate', 'case_scores')),
            'Stage0 terminal must be complete actual interface-only PASS_STAGE')
    saved_ref = terminal.get('card')
    require(type(saved_ref) is dict and saved_ref.get('kind') == 'card' and saved_ref.get('card_id') == cid,
            'Stage0 saved card artifact reference')
    normalized = dict(path=(PurePosixPath(stage['result_pin']['path']).parent / saved_ref['path']).as_posix(),
                      bytes=saved_ref.get('bytes'), sha256=saved_ref.get('sha256'))
    safe._equal(normalized, stage['card_pin'], 'Stage0 result/saved card exact pin')
    safe._equal(receipt, terminal.get('cuda'), 'Stage0 raw receipt/result')
    safe._equal(receipt, stage.get('cuda'), 'Stage0 raw receipt/embedded cuda')
    require(receipt.get('status') == 'PASS', 'Stage0 raw CUDA receipt must itself PASS')
    safe._cuda_evidence(receipt, base['limits'])
    require(all(type(v) is int for v in receipt['calls'].values())
            and type(receipt.get('token_shape')) is list and all(type(n) is int for n in receipt['token_shape'])
            and type(receipt.get('frozen_prefix_gradient_tensors')) is int
            and type(receipt.get('CUDA_peak_allocated_bytes')) is int,
            'Stage0 primitive/shape/memory counters must be integers')
    require(supervisor.get('schema') == 'virtualst.native_execution_supervisor.v001'
            and supervisor.get('status') == 'PASS' and supervisor.get('mode') == card['mode']
            and supervisor.get('card_id') == cid and type(supervisor.get('exit_code')) is int
            and supervisor['exit_code'] == 0 and type(supervisor.get('child_launches')) is int
            and supervisor['child_launches'] == 1 and supervisor.get('kill_reason') is None,
            'Stage0 single-child exit-zero supervisor proof')
    for key in ('host', 'runtime_expected', 'resource_refs'):
        safe._equal(stage.get(key), base.get(key), 'Stage0 embedded ' + key)
    for key in ('host', 'runtime_expected', 'resource_refs', 'panel', 'assay', 'support', 'orientation_policy'):
        safe._equal(card.get(key), base.get(key), 'same Stage0/micro ' + key)
    pins = base.get('source_pins')
    require(type(pins) is list and pins and len({p.get('path') for p in pins}) == len(pins)
            and base.get('source_digest') == digest(pins) and stage.get('core_source_digest') == base['source_digest'],
            'Stage0 historical source digest')
    safe._equal(stage.get('core_source_pins'), pins, 'Stage0 historical core pins')
    current = {p['path']: p for p in card['source_pins']}
    require(all(current.get(p['path']) == p for p in pins), 'historical Stage0 core changed in micro source freeze')
    require(stage['base_card_pin'] in card['source_pins'], 'Stage0 base card pin missing from micro source closure')
    if mode == 'actual':
        runtime = dict(python='3.12.5', torch='2.6.0+cu124', timm='1.0.30', runtime_path='data/runtime/b13_pkgs',
            constructor=dict(model_name='vit_base_patch16_224', num_classes=0, dynamic_img_size=True, pretrained=False))
        safe._equal(base.get('runtime_expected'), runtime, 'Stage0 pinned actual runtime')
        mandatory = {'src/frozen_kaiko_encoder.py', 'src/stnet_input.py',
            'knowledge/method_construction_20261016/he_st_tokens_v001/preflight_v001.json',
            'src/virtualst/he_st_native_execution_v001/card.py',
            'src/virtualst/he_st_native_execution_v001/runtime.py',
            'src/virtualst/he_st_native_execution_v001/cuda_stage.py',
            'data/runtime/b13_pkgs/timm/__init__.py', 'data/runtime/b13_pkgs/timm/models/vision_transformer.py'}
        mandatory.update('src/' + name.replace('.', '/') + '.py' for name in safe.SELECTED_SOURCE_MODULES)
        require(mandatory.issubset({p['path'] for p in pins}), 'Stage0 fixed native core proof incomplete')
        panel_pin = base.get('panel', {}).get('metadata_pin')
        require(panel_pin in pins and panel_pin.get('sha256') ==
                base.get('proposal', {}).get('panel_proposal', {}).get('sha256'),
                'Stage0 historical panel pin/prospective source closure differs')
    expected_cases = []
    for row, selected in zip(base.get('cases', []), card['support_plan']['cases']):
        expected_cases.append({**row, 'original_selection_rows': selected['original_selection_rows'],
            'expected_support_count': len(selected['support_ids']), 'selection_rows': len(selected['support_ids'])})
    safe._equal(card['cases'], expected_cases, 'original Stage0 case/source/payload ancestry')
    cuda = result.get('cuda')
    require(type(cuda) is dict and cuda.get('status') == 'PASS'
            and type(cuda.get('new_stage0_model_calls')) is int and cuda['new_stage0_model_calls'] == 0,
            'reuse must not repeat Stage0 model calls')
    safe._equal(cuda.get('stage0'), stage, 'micro CUDA reuse/card Stage0')
    if mode == 'actual':
        require(base['mode'] == 'actual' and cuda.get('evidence_kind') == 'REUSED_PASSED_STAGE0'
                and cuda.get('prior_stage0_seconds') == receipt['elapsed_seconds'], 'actual genuine Stage0 reuse')
    else:
        require(cuda.get('evidence_kind') in ('CONSTRUCTED_REUSED_STAGE0', 'REUSED_PASSED_STAGE0'),
                'explicit constructed Stage0 reuse')
    return cid


def _events(store, card, result, mode):
    path = store.pin(result.get('events'), 'events', kind='events', card_id=card['card_id'])
    require(path.stat().st_size <= store.limits['max_json_bytes'], 'micro event byte cap')
    rows = []
    with path.open('rb') as stream:
        for index, raw in enumerate(stream):
            require(index < 10000 and len(raw) <= store.limits['max_json_bytes'] and raw.endswith(b'\n'),
                    'bounded complete micro events')
            row = safe._json(raw)
            require(type(row) is dict and type(row.get('index')) is int and row['index'] == index,
                    'contiguous micro event indices')
            elapsed = row.get('elapsed_seconds')
            require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
                    and (not rows or elapsed >= rows[-1]['elapsed_seconds']), 'finite monotonic micro event times')
            rows.append(row)
    required = [('STARTED', None, None), ('ALL_SUPPORT_PLANS_SEALED', None, None), ('CUDA_PASSED', None, None)]
    required.extend(('MODEL_SEALED', None, arm) for arm in ARM_IDS)
    required.extend(('PREDICTION_SEALED', case, arm) for arm in ARM_IDS for case in SCORE_CASES)
    required.append(('ALL_PREDICTIONS_SEALED', None, None))
    required.extend((stage, case, None) for case in SCORE_CASES
                    for stage in ('HELD_COUNTS_OPENED', 'TRUTH_SEALED', 'SCORED'))
    required.append(('COMPLETE', None, None))
    stages = {r[0] for r in required}
    require([(r.get('stage'), r.get('case_id'), r.get('arm_id')) for r in rows if r.get('stage') in stages]
            == required, 'three-model/twelve-prediction/once-held micro barrier order')
    require(rows[0]['stage'] == 'STARTED' and rows[0].get('card_id') == card['card_id']
            and rows[0].get('mode') == result['mode'] and rows[0].get('experiment_kind') == 'native_micro_v001'
            and rows[-1]['stage'] == 'COMPLETE' and rows[-1].get('status') == 'PASS', 'micro start/complete events')
    plan_index = next(i for i, r in enumerate(rows) if r['stage'] == 'ALL_SUPPORT_PLANS_SEALED')
    require(rows[plan_index].get('support_plan_sha256') == result['support_plan']['sha256'], 'support-plan event pin')
    cuda_index = next(i for i, r in enumerate(rows) if r['stage'] == 'CUDA_PASSED')
    safe._equal(rows[cuda_index].get('details'), result['cuda'], 'micro reused-stage0 details')
    barrier = next(i for i, r in enumerate(rows) if r['stage'] == 'ALL_PREDICTIONS_SEALED')
    require(rows[barrier].get('seal_sha256') == result['seal']['sha256'], 'micro barrier seal pin')
    count_cases, reuse = [], []
    for index, row in enumerate(rows):
        stage = row.get('stage')
        if stage in stages:
            continue
        require(stage in ('PASSED_STAGE0_REUSED', 'RUNTIME_INITIALIZED', 'RUNTIME_STAGE', 'FIT_STEP',
                          'image_loaded', 'counts_loaded', 'fitting_loaded'), 'unknown micro event stage')
        if stage in ('PASSED_STAGE0_REUSED', 'RUNTIME_INITIALIZED'):
            require(plan_index < index < cuda_index, 'stage0/runtime admission outside prefit interval')
            if stage == 'PASSED_STAGE0_REUSED':
                safe._equal(row.get('stage0'), card['stage0'], 'stage0 event/card ancestry')
                reuse.append(index)
        elif stage == 'RUNTIME_STAGE':
            require(index < barrier and type(row.get('name')) is str, 'runtime stage after H-only barrier')
        elif stage == 'FIT_STEP':
            first_prediction = next(i for i, r in enumerate(rows) if r['stage'] == 'PREDICTION_SEALED')
            require(cuda_index < index < first_prediction and type(row.get('step')) is int and row['step'] > 0
                    and type(row.get('accepted_head')) is bool and type(row.get('accepted_image')) is bool,
                    'fit-step event outside micro fitting')
        elif stage == 'image_loaded':
            require(cuda_index < index < barrier and row.get('case_id') in CASES, 'micro image intake phase')
        elif stage == 'fitting_loaded':
            require(cuda_index < index < barrier and row.get('case_ids') == list(FIT_CASES), 'micro fit event role')
        elif row.get('purpose') == 'fit':
            require(cuda_index < index < barrier and row.get('case_id') in FIT_CASES, 'fit count role/phase')
        else:
            case = row.get('case_id')
            require(row.get('purpose') == 'score' and case in SCORE_CASES, 'held count event role')
            open_index = next(i for i, r in enumerate(rows) if r['stage'] == 'HELD_COUNTS_OPENED'
                              and r.get('case_id') == case)
            previous = barrier if case == SCORE_CASES[0] else next(i for i, r in enumerate(rows)
                if r['stage'] == 'SCORED' and r.get('case_id') == SCORE_CASES[SCORE_CASES.index(case) - 1])
            require(previous < index < open_index, 'held read outside micro once-only intake interval')
            count_cases.append(case)
    if mode == 'actual':
        require(count_cases == list(SCORE_CASES) and len(reuse) == 1, 'actual held reads/stage0 reuse exactly once')
    elif count_cases:
        require(count_cases == list(SCORE_CASES), 'fixture held read duplicate/drop')
    costs = result.get('costs')
    require(type(costs) is dict and type(costs.get('counts')) is dict
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in costs['counts'].values()),
            'micro finite nonnegative costs')
    require(type(costs.get('elapsed_seconds')) in (int, float) and math.isfinite(costs['elapsed_seconds'])
            and costs['elapsed_seconds'] >= rows[-1]['elapsed_seconds'], 'micro cost elapsed time')
    safe._equal(costs.get('events'), [{k: v for k, v in r.items() if k != 'index'} for r in rows], 'micro event/cost ledger')
    return rows


def verify_run(output, *, expected_card, mode='actual'):
    require(mode in ('actual', 'constructed_fixture'), 'known explicit micro verifier mode required')
    output = Path(output).absolute()
    if mode == 'constructed_fixture':
        require(output.resolve().is_relative_to(FIXTURE_ROOT.resolve()) and output.resolve() != FIXTURE_ROOT.resolve(),
                'constructed micro output outside owned work scope')
    card = _expected_card(expected_card, mode)
    source_pins = _source_pins(card, mode)
    plans = validate_support_plan(card)
    store = safe.SavedStore(output, safe._limits(card, mode))
    require((REPO / card['output_relative']).resolve() == store.output, 'micro expected card/output mismatch')
    require('failure.json' not in store.files, 'failed micro attempt cannot publish primary result')
    result = safe.read_json(store.path('finalresult.json'), store.limits['max_json_bytes'])
    require(result.get('schema') == 'virtualst.native_micro_result.v001' and result.get('status') == 'PASS'
            and result.get('card_id') == card['card_id'] and result.get('source_digest') == card['source_digest']
            and result.get('panel_identity') == card['panel']['identity'] and result.get('mode') == card['mode']
            and result.get('expected_arms') == list(ARM_IDS)
            and result.get('scientific_scope') == 'Adaptive sampled-support micro only', 'complete exact micro result')
    cid = card['card_id']
    safe._equal(store.json(result.get('card'), 'card', kind='card', card_id=cid), card, 'external expected micro card')
    safe._equal(store.json(result.get('support_plan'), 'support_plan', kind='support_plan', card_id=cid),
                card['support_plan'], 'micro saved support-plan/card')
    _stage0(card, result, mode)
    models, predictions = result.get('models'), result.get('predictions')
    require(type(models) is dict and set(models) == set(ARM_IDS), 'exactly three micro models required')
    require(type(predictions) is dict and set(predictions) == set(SCORE_CASES), 'four micro prediction cases required')
    for key in ('truths', 'case_scores'):
        require(type(result.get(key)) is dict and set(result[key]) == set(SCORE_CASES), 'every micro case in ' + key)
    seal = store.json(result.get('seal'), 'seal', kind='seal', card_id=cid)
    require(seal.get('schema') == 'virtualst.native_micro_seal.v001' and seal.get('card_id') == cid
            and seal.get('source_digest') == card['source_digest'] and seal.get('panel_identity') == card['panel']['identity']
            and seal.get('held_counts_opened') is False and seal.get('expected_arms') == list(ARM_IDS)
            and seal.get('expected_prediction_count') == 12, 'complete micro pre-observation seal')
    for key in ('card', 'support_plan', 'models', 'predictions'):
        safe._equal(seal.get(key), result[key], 'micro seal/result ' + key)
    refs = [models[arm] for arm in ARM_IDS]
    for case in SCORE_CASES:
        require(type(predictions[case]) is dict and set(predictions[case]) == set(ARM_IDS), 'exact twelve micro predictions')
        refs.extend(predictions[case][arm] for arm in ARM_IDS)
    require(seal.get('gate_identity') == digest({'references': refs, 'support_plan': card['support_plan']}),
            'micro three/twelve/plan gate digest mismatch')
    events = _events(store, card, result, mode)
    statuses = {arm: safe._model(store, models[arm], card, arm, mode) for arm in ARM_IDS}
    data_paths, metadata, saved_scores = {}, {}, {}
    for case in SCORE_CASES:
        data_paths[case] = {}
        baseline = None
        for arm in ARM_IDS:
            row = store.json(predictions[case][arm], 'prediction:' + case + ':' + arm,
                             kind='prediction', card_id=cid, case_id=case, arm_id=arm)
            safe._ancestry(row, 'prediction', card, case=case, arm=arm)
            current = safe._metadata(row, card, case)
            require(current['support_ids'] == plans[case]['support_ids'], 'prediction order differs from frozen micro plan')
            if mode == 'actual':
                case_card = next(c for c in card['cases'] if c['case_id'] == case)
                centers = plans[case]['centers_xy']
                radius = case_card['window_side'] * 1.5
                expected_pairs = [[i, j] for i in range(len(centers)) for j in range(i + 1, len(centers))
                    if math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]) <= radius]
                require(current['neighbor_pairs'] == expected_pairs, 'actual H-only micro neighbor graph differs from plan')
            if baseline is None:
                baseline = current
            safe._equal(current, baseline, 'cross-arm micro identity')
            shape = [len(current['support_ids']), len(current['gene_ids'])]
            data = row.get('data')
            require(type(data) is dict and data.get('shape') == shape and data.get('dtype') == 'float64', 'micro mean spec')
            data_paths[case][arm], _ = store.npz(data, 'mean:' + case + ':' + arm, {'mean.npy': (shape, 'float64')})
        row = store.json(result['truths'][case], 'truth:' + case, kind='truth', card_id=cid, case_id=case)
        safe._ancestry(row, 'truth', card, case=case)
        safe._equal(safe._metadata(row, card, case), baseline, 'saved micro truth/prediction identity')
        case_card = next(c for c in card['cases'] if c['case_id'] == case)
        safe._equal(row.get('source_count_ref'), case_card['counts'], 'declared original micro count source')
        shape = [len(baseline['support_ids']), len(baseline['gene_ids'])]
        data = row.get('data')
        require(type(data) is dict and data.get('shape') == shape and data.get('dtypes') == {'Y': 'float64', 'M': 'bool'},
                'micro truth shape/dtypes')
        data_paths[case]['truth'], _ = store.npz(data, 'truth_data:' + case,
                                               {'Y.npy': (shape, 'float64'), 'M.npy': (shape, 'bool')})
        metadata[case] = baseline
        saved_scores[case] = store.json(result['case_scores'][case], 'score:' + case, kind='score', card_id=cid, case_id=case)
    aggregate = store.json(result.get('aggregate'), 'aggregate', kind='aggregate', card_id=cid)
    for row in events:
        if row['stage'] == 'MODEL_SEALED':
            require(row.get('status') == statuses[row['arm_id']], 'micro model event/status mismatch')
    import numpy as np
    spec = importlib.util.spec_from_file_location('native_micro_pure_saved_scoring',
                                                REPO / 'src/virtualst/he_st_native_scoring_v001.py')
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    scores = []
    for case in SCORE_CASES:
        with np.load(data_paths[case]['truth'], allow_pickle=False, max_header_size=16384) as archive:
            Y, M = archive['Y'], archive['M']
        means = {}
        for arm in ARM_IDS:
            with np.load(data_paths[case][arm], allow_pickle=False, max_header_size=16384) as archive:
                means[arm] = archive['mean']
        row = metadata[case]
        score = scoring.score_case(case, Y, M, means, support_ids=row['support_ids'], gene_ids=row['gene_ids'],
            source_key=row['source_key'], expected_arms=ARM_IDS, neighbor_pairs=row['neighbor_pairs'])
        safe._equal(score, saved_scores[case], 'complete micro saved case score ' + case)
        scores.append(score)
        del Y, M, means
    recomputed = scoring.aggregate_scores(scores, candidate_arm=CANDIDATE_ARM, primary_arm=PRIMARY_ARM,
        expected_case_ids=SCORE_CASES, expected_arms=ARM_IDS, target_percent=30., minimum_percent=20.)
    safe._equal(recomputed, aggregate, 'complete micro aggregate recomputation')
    return dict(schema='virtualst.native_micro_verification.v001', status='PASS', mode=mode,
        evidence_kind='constructed_saved_micro_consistency' if mode == 'constructed_fixture' else 'saved_micro_consistency',
        card_id=cid, source_digest=card['source_digest'], panel_identity=card['panel']['identity'],
        model_count=3, prediction_count=12, truth_count=4, support_plan_identity=card['support_plan']['identity'],
        event_count=len(events), output_file_count=len(store.files), output_bytes=store.total_bytes,
        source_pins=source_pins, original_inputs_opened=0, models_constructed=0, fits=0,
        primary_status=recomputed['primary']['status'], scientific_scope='Adaptive sampled-support micro only',
        limitation='Saved consistency cannot authenticate unrecorded execution, full-support utility or independent confirmation.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-card', required=True)
    parser.add_argument('--mode', choices=('actual', 'constructed_fixture'), default='actual')
    args = parser.parse_args(argv)
    try:
        report = verify_run(args.output, expected_card=args.expected_card, mode=args.mode)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        print(json.dumps(dict(status='FAIL', error_type=type(exc).__name__, detail=str(exc)), sort_keys=True, allow_nan=False))
        return 1
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
