"""Independent saved-only checker for NEW native micro v002.

Only byte-pinned historical standard-library read primitives and saved NumPy
arrays are used. No production runner/model, original input or weight is opened.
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
import zipfile

REPO = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO / 'work/research_hub_20261016/native_micro_verifier_v002'
OLD_PATH = REPO / 'tools/research_hub_20261016/verify_native_micro_v001.py'
OLD_SHA256 = '7205a99b7014f7734b1b32a206fcd3a27089250665e5781ed7ddd37ba4534b62'
if OLD_PATH.stat().st_size > 1024**2 or hashlib.sha256(OLD_PATH.read_bytes()).hexdigest() != OLD_SHA256:
    raise ValueError('immutable micro verifier dependency changed')
_spec = importlib.util.spec_from_file_location('native_micro_v002_immutable_v001', OLD_PATH)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
safe = old.safe
require, canonical, digest = safe.require, safe.canonical, safe.digest
FIT_CASES, SCORE_CASES, CASES, ARM_IDS = old.FIT_CASES, old.SCORE_CASES, old.CASES, old.ARM_IDS
CANDIDATE_ARM, PRIMARY_ARM = old.CANDIDATE_ARM, old.PRIMARY_ARM
EXPERIMENT_KIND = 'native_three_arm_16fit_32score_micro_v002'
validate_support_plan, _stage0 = old.validate_support_plan, old._stage0
_clean_h_only, _hash = safe._clean_h_only, safe._hash
_actual_base_transform = safe._actual_base_transform
SELECTED_SOURCE_MODULES, TENSOR_NAME = safe.SELECTED_SOURCE_MODULES, safe.TENSOR_NAME
inspect_npz = safe.inspect_npz


def _source_pins(card, mode):
    paths = (Path(__file__), OLD_PATH, old.OLD_PATH, REPO / 'src/virtualst/he_st_native_scoring_v001.py')
    pins = [safe._plain_source_pin(path) for path in paths]
    if mode == 'actual':
        for pin in pins:
            require(pin in card['source_pins'], 'v002 checker/dependency/scorer differs from frozen card')
    return pins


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
    require(card.get('schema') == 'virtualst.native_micro_card.v002'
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
    _configuration(card, mode)
    return card


VALID_STATES = safe.VALID_STATES | {'PRECISION_LIMITED'}
METHOD_ID = 'native_micro_v002'
POLICY_ID = 'sealed_bytes_global_commit_block_scaled_v002'
KNOWLEDGE = 'knowledge/method_construction_20261016/he_st_native_micro_v002/'
CONFIG_PATH = KNOWLEDGE + 'micro_config_v002.json'
POLICY_PATH = KNOWLEDGE + 'REPAIR_POLICY_v002.md'
FROZEN_TRAINING = {
    'src/virtualst/he_st_native_learner_v001/' + name + '.py'
    for name in ('encoder', 'contracts', 'model', 'render', 'streaming', 'training', 'persistence')}
FROZEN_TRAINING.update(('src/virtualst/he_st_measure_v001/score.py',
                        'src/virtualst/he_st_measure_v001/operator.py'))


def _portable_pin(pin):
    require(type(pin) is dict and set(pin) == {'path', 'bytes', 'sha256'}
            and type(pin.get('bytes')) is int and 0 <= pin['bytes'] <= 8 * 1024**2,
            'bounded portable source/config pin required')
    path = pin.get('path')
    require(type(path) is str and path and '\\' not in path and ':' not in path and '\x00' not in path
            and not PurePosixPath(path).is_absolute() and str(PurePosixPath(path)) == path
            and all(x not in ('.', '..', '') for x in path.split('/')), 'portable source/config path required')
    _hash(pin.get('sha256'), 'source/config pin')
    return pin


def _policy_config_pins(card, mode):
    pins = card['source_pins']
    found = []
    for wanted in (POLICY_PATH, CONFIG_PATH):
        candidates = [p for p in pins if p['path'] == wanted] if mode == 'actual' else [
            p for p in pins if PurePosixPath(p['path']).name == PurePosixPath(wanted).name]
        require(len(candidates) == 1, 'exact v002 policy/config source pin required')
        pin = _portable_pin(candidates[0])
        if mode == 'constructed_fixture':
            path = REPO / pin['path']
            require(path.resolve().is_relative_to(FIXTURE_ROOT.resolve()), 'fixture policy/config outside owned scope')
        found.append(pin)
    return tuple(found)


def _effective_sources(card, mode):
    pins = card['source_pins']
    if mode == 'constructed_fixture':
        root = card.get('fixture_root')
        require(type(root) is str and (REPO / root).resolve().is_relative_to(FIXTURE_ROOT.resolve())
                and (REPO / root).resolve() != FIXTURE_ROOT.resolve(), 'explicit owned fixture root required')
        selected = sorted([p for p in pins if p['path'].endswith('.py')], key=lambda p: p['path'])
        require(selected and all(p['path'].startswith(root + '/') for p in selected),
                'fixture Python source pins outside dedicated fixture root')
        return selected
    selected = sorted([p for p in pins if p['path'] in FROZEN_TRAINING
        or p['path'].startswith('src/virtualst/he_st_native_micro_v002/') and p['path'].endswith('.py')
        or p['path'].startswith('src/virtualst/he_st_native_solver_v001/') and p['path'].endswith('.py')],
        key=lambda p: p['path'])
    paths = {p['path'] for p in selected}
    require(FROZEN_TRAINING.issubset(paths)
            and any(p.startswith('src/virtualst/he_st_native_micro_v002/') for p in paths)
            and any(p.startswith('src/virtualst/he_st_native_solver_v001/') for p in paths),
            'effective NEW/frozen training/score/solver source closure incomplete')
    if mode == 'actual':
        mandatory = {p.relative_to(REPO).as_posix() for prefix in
            ('src/virtualst/he_st_native_micro_v002', 'src/virtualst/he_st_native_solver_v001')
            for p in (REPO / prefix).glob('*.py')}
        require(mandatory.issubset(paths), 'actual effective NEW/solver present-set closure incomplete')
        require(KNOWLEDGE + 'INTERFACES_v002.md' in {p['path'] for p in pins},
                'v002 producer/checker interface missing from source closure')
    return selected


def _configuration(card, mode):
    require(card.get('method_id') == METHOD_ID and card.get('training_method_id') == METHOD_ID
            and card.get('policy_id') == POLICY_ID, 'explicit NEW card method/policy identity')
    proposal = card['proposal']
    require(proposal.get('schema') == 'virtualst.native_micro_proposal.v002'
            and proposal.get('method_id') == METHOD_ID and proposal.get('training_method_id') == METHOD_ID
            and proposal.get('audit_reserve_seconds') == 10 and proposal.get('validation_policy_id') == POLICY_ID
            and proposal.get('image_metric') == {'fusion': .001, 'late': .00001}, 'explicit NEW proposal computation')
    if mode == 'actual':
        relative = card.get('output_relative')
        scope = PurePosixPath('work/method_construction_20261016/he_st_native_micro_v002')
        require(type(relative) is str and PurePosixPath(relative).is_relative_to(scope)
                and PurePosixPath(relative) != scope and card.get('fixture_root') is None,
                'actual v002 output outside NEW owned scope')
    for pin in card['source_pins']:
        _portable_pin(pin)
    payloads = {c[k]['path'] for c in card['cases'] for k in ('image', 'selection', 'counts')}
    require(not payloads.intersection(p['path'] for p in card['source_pins']),
            'original payload cannot be a verifier source')
    policy, config_pin = _policy_config_pins(card, mode)
    safe._equal(card.get('policy_pin'), policy, 'card v002 policy pin')
    safe._equal(card.get('config_pin'), config_pin, 'card v002 config pin')
    config_path = REPO / config_pin['path']
    require(not config_path.is_symlink() and config_path.is_file()
            and config_path.resolve().is_relative_to(REPO), 'regular in-repository configuration required')
    with config_path.open('rb') as stream:
        raw = stream.read(min(config_pin['bytes'], 8 * 1024**2) + 1)
    require(len(raw) == config_pin['bytes'] and config_path.stat().st_size == config_pin['bytes']
            and hashlib.sha256(raw).hexdigest() == config_pin['sha256'],
            'v002 source configuration file pin differs')
    config = safe._json(raw)
    require(config.get('schema') == 'virtualst.native_micro_configuration.v002'
            and config.get('validation_policy_id') == POLICY_ID
            and config.get('training_method_id') == METHOD_ID
            and config.get('audit_reserve_seconds') == 10
            and type(config.get('audit_reserve_seconds')) in (int, float), 'v002 policy/audit reserve configuration')
    require(config.get('image_metric') == {'fusion': .001, 'late': .00001}
            and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                    for v in config['image_metric'].values()), 'fixed positive block image metric')
    if mode == 'actual':
        proposal = card['proposal']
        exact = {'arms': proposal['arms'], 'fit_cases': list(FIT_CASES), 'score_cases': list(SCORE_CASES),
                 'seed': 20261017, 'fit_supports': 16, 'score_supports': 32, 'max_BP_updates': 64,
                 'max_observed_outer': 12, 'fit_seconds_per_arm': 300, 'total_seconds': 2400,
                 'model': proposal['model_proposal'], 'objective': proposal['fit_objective_proposal'],
                 'initialization': proposal['initialization'], 'primary': proposal['primary'],
                 'panel_sha256': card['panel']['metadata_pin']['sha256']}
        require(all(canonical(config.get(k)) == canonical(val) for k, val in exact.items()),
                'v002 prospective configuration/card differs')
        require(proposal['observed_proposal'].get('max_image_trials') == 8
                and proposal['bp_proposal'].get('weight_decay') == 0
                and proposal['bp_proposal'].get('fusion_lr') == .001
                and proposal['bp_proposal'].get('late_lr') == .00001,
                'unchanged eight trials and declared BP block scales')
    _effective_sources(card, mode)
    return config


def _provenance(provenance, manifest, metadata, paths, card, arm, mode, *, output_root):
    keys = {'schema', 'training_method_id', 'card_id', 'arm_id', 'source_digest', 'policy_id',
            'policy_pin', 'config_pin', 'effective_source_pins', 'effective_source_digest',
            'last_verified', 'execution', 'files', 'deployment_engine'}
    require(type(provenance) is dict and set(provenance) == keys
            and provenance['schema'] == 'virtualst.native_micro_training_provenance.v002'
            and provenance['training_method_id'] == METHOD_ID
            and provenance['card_id'] == card['card_id'] and provenance['arm_id'] == arm
            and provenance['source_digest'] == card['source_digest'] and provenance['policy_id'] == POLICY_ID
            and provenance['deployment_engine'] == 'virtualst.he_st_native_learner_v001',
            'strict v002 training provenance/card/arm/method/policy ancestry')
    policy, config = _policy_config_pins(card, mode)
    safe._equal(provenance['policy_pin'], policy, 'v002 provenance policy pin')
    safe._equal(provenance['config_pin'], config, 'v002 provenance config pin')
    effective = _effective_sources(card, mode)
    safe._equal(provenance['effective_source_pins'], effective, 'v002 effective training source closure')
    require(provenance['effective_source_digest'] == digest(effective), 'v002 effective source digest')
    ancestry = metadata['fit_ancestry']
    safe._equal(ancestry.get('source_pins'), effective, 'H-only NEW training source references')
    safe._equal(ancestry.get('config_refs'), [policy, config], 'H-only NEW policy/config references')
    files = provenance['files']
    require(type(files) is dict and set(files) == {'metadata', 'state'}, 'provenance exact deployment file pins')
    for key, leaf in (('metadata', 'metadata.json'), ('state', 'state.npz')):
        expected = {k: paths[leaf][k] for k in ('bytes', 'sha256')}
        expected['path'] = leaf
        safe._equal(files[key], expected, 'provenance selected ' + key + ' pin')
    commit = provenance['last_verified']
    ckeys = {'schema', 'commit_id', 'kind', 'step', 'verified', 'selected_state_sha256', 'fence',
             'card_id', 'arm_id', 'source_digest', 'status'}
    require(type(commit) is dict and set(commit) == ckeys
            and commit['schema'] == 'virtualst.native_micro_verified_commit.v002'
            and commit['verified'] is True and commit['status'] == 'VERIFIED'
            and commit['card_id'] == card['card_id'] and commit['arm_id'] == arm
            and commit['source_digest'] == card['source_digest'], 'last VERIFIED commit ancestry')
    require(commit['kind'] in ('INITIAL_VERIFIED', 'BP_VERIFIED', 'HEAD_VERIFIED', 'IMAGE_VERIFIED')
            and type(commit['step']) is int and commit['step'] >= 0
            and (commit['step'] == 0) is (commit['kind'] == 'INITIAL_VERIFIED'), 'verified commit kind/step')
    require(commit['commit_id'] == digest({k: v for k, v in commit.items() if k != 'commit_id'}),
            'last verified commit identity mismatch')
    fence = commit['fence']
    fkeys = {'schema', 'fence_id', 'kind', 'epoch', 'verified', 'frozen_prefix_sha256',
             'source_identity_sha256', 'input_identity_sha256', 'cache_identity_sha256'}
    require(type(fence) is dict and set(fence) == fkeys
            and fence['schema'] == 'virtualst.native_micro_fence.v002' and fence['verified'] is True
            and fence['kind'] == commit['kind'] and type(fence['epoch']) is int and fence['epoch'] >= 0,
            'verified global fence kind/epoch/schema')
    for key in ('frozen_prefix_sha256', 'source_identity_sha256', 'input_identity_sha256', 'cache_identity_sha256'):
        _hash(fence[key], 'verified fence ' + key)
    require(metadata['frozen_base_sha256'] == fence['frozen_prefix_sha256'],
            'deployment frozen prefix differs from last VERIFIED fence')
    require(fence['fence_id'] == digest({k: v for k, v in fence.items() if k != 'fence_id'}),
            'global fence identity mismatch')
    _hash(commit['selected_state_sha256'], 'verified selected state')
    expected_state = _selected_state_digest(store_path=paths['state.npz']['path'], metadata=metadata,
                                           output_root=output_root)
    require(commit['selected_state_sha256'] == expected_state, 'last VERIFIED selected archive content differs')
    execution = provenance['execution']
    ekeys = {'final_status', 'candidate_status', 'retained_verified_step', 'audit_reserve_seconds',
             'executed_bp_updates', 'committed_bp_updates', 'committed_head_updates', 'committed_image_updates'}
    require(type(execution) is dict and set(execution) == ekeys
            and execution['final_status'] == manifest['status']
            and execution['candidate_status'] in ('VERIFIED', 'UNVERIFIED_CAP', 'REJECTED')
            and execution['retained_verified_step'] == commit['step']
            and type(execution['retained_verified_step']) is int
            and type(execution['audit_reserve_seconds']) in (int, float)
            and execution['audit_reserve_seconds'] == 10, 'exact execution/candidate/retained VERIFIED record')
    for key in ekeys - {'final_status', 'candidate_status', 'audit_reserve_seconds'}:
        require(type(execution[key]) is int and execution[key] >= 0, 'nonnegative exact execution counter')
    require(execution['committed_bp_updates'] <= execution['executed_bp_updates'],
            'committed BP exceeds executed optimizer calls')
    observed = arm == 'adapted_profile_observed'
    require((observed and execution['executed_bp_updates'] == execution['committed_bp_updates'] == 0)
            or (not observed and execution['committed_head_updates'] == execution['committed_image_updates'] == 0),
            'BP/observed execution counters cross families')
    require(commit['kind'] != 'BP_VERIFIED' or not observed,
            'observed selected state cannot claim AdamW verification')
    require(commit['kind'] not in ('HEAD_VERIFIED', 'IMAGE_VERIFIED') or observed,
            'BP state cannot claim observed block acceptance')
    require(commit['step'] <= (12 if observed else 64)
            and (not observed or execution['committed_head_updates'] <= 12 and execution['committed_image_updates'] <= 12)
            and (observed or execution['executed_bp_updates'] <= 64), 'finite committed/executed opportunities')
    if commit['kind'] == 'BP_VERIFIED':
        require(execution['committed_bp_updates'] == commit['step'] > 0, 'verified BP step/commit count')
    if observed:
        require(max(execution['committed_head_updates'], execution['committed_image_updates']) <= commit['step'],
                'observed block count exceeds last verified outer step')
        require(commit['kind'] != 'HEAD_VERIFIED' or execution['committed_head_updates'] > 0,
                'head verified state without accepted head block')
        require(commit['kind'] != 'IMAGE_VERIFIED' or execution['committed_image_updates'] > 0,
                'image verified state without accepted image block')
    if execution['candidate_status'] == 'UNVERIFIED_CAP':
        require(manifest['status'] == 'TIME_LIMIT', 'unverified cap status mismatch')
    if commit['kind'] == 'INITIAL_VERIFIED':
        require(sum(execution[k] for k in ('committed_bp_updates', 'committed_head_updates', 'committed_image_updates')) == 0,
                'initial VERIFIED state cannot advertise committed updates')
    details = manifest.get('details')
    require(type(details) is dict and details.get('training_method_id') == METHOD_ID
            and details.get('last_verified_commit_id') == commit['commit_id']
            and details.get('last_verified_step') == commit['step']
            and details.get('candidate_status') == execution['candidate_status']
            and details.get('audit_reserve_seconds') == 10
            and type(details.get('cap_explanation')) is str and 0 < len(details['cap_explanation']) <= 4096,
            'model details/last VERIFIED provenance mismatch')
    safe._equal(details.get('last_verified_commit'), commit, 'model complete last VERIFIED commit')
    safe._equal(details.get('execution_counts'), execution, 'model details/execution provenance')


def _selected_state_digest(*, store_path, metadata, output_root):
    """Hash validated saved tensor payloads; no Torch or model instantiation."""
    result = hashlib.sha256(b'virtualst.native_micro_selected_state.v002')
    with zipfile.ZipFile(Path(output_root) / store_path) as archive:
        for entry in sorted(metadata['archive']['tensors'], key=lambda e: e['name']):
            result.update(canonical([entry['name'], entry['dtype'], entry['shape']]))
            with archive.open(entry['member']) as stream:
                shape, dtype, size, offset = safe._npy_header(stream)
                require(shape == entry['shape'] and dtype == entry['dtype'], 'verified selected header changed')
                remaining = size
                while remaining:
                    block = stream.read(min(1024**2, remaining))
                    require(bool(block), 'verified selected payload truncated')
                    result.update(block)
                    remaining -= len(block)
                require(stream.read(1) == b'', 'verified selected payload grew')
    return result.hexdigest()


def _selected_model(store, card, arm_id, metadata, archive_ref, *, mode='actual'):
    _clean_h_only(metadata)
    keys = {'schema', 'architecture', 'base_reference', 'transform', 'source_identity', 'frozen_base_sha256',
            'backbone_identity', 'gene_panel_sha256', 'fit_ancestry', 'deployment_inputs', 'archive'}
    require(type(metadata) is dict and set(metadata) == keys
            and metadata['schema'] == 'virtualst.native_learner.h_only.v001', 'selected H-only model schema')
    architecture = metadata['architecture']
    akeys = {'schema', 'arm', 'gene_ids', 'K', 'seed', 'feature_width', 'head_dtype', 'head_device', 'encoder'}
    require(type(architecture) is dict and set(architecture) == akeys
            and architecture['schema'] == 'virtualst.native_learner.model.v001'
            and architecture['head_dtype'] == 'float64' and architecture['head_device'] == 'cpu'
            and architecture['gene_ids'] == card['panel']['gene_ids'], 'CPU64 head/common panel contract')
    proposal = next(a for a in card['proposal']['arms'] if a['id'] == arm_id)
    model_config = card['proposal'].get('model_proposal', {})
    encoder = architecture['encoder']
    require(type(encoder) is dict and architecture['arm'] == proposal['arm']
            and encoder.get('adapt_late') == proposal['adapt_late']
            and encoder.get('token_retention') == proposal['token_retention'], 'selected model arm mismatch')
    require(type(model_config.get('K')) is int and type(model_config.get('hidden')) is int
            and type(model_config.get('seed')) is int
            and architecture['K'] == model_config['K'] and architecture['seed'] == model_config['seed']
            and architecture['feature_width'] == model_config['hidden'] + 1
            and encoder.get('hidden') == model_config['hidden'] and encoder.get('seed') == model_config['seed'],
            'selected architecture differs from prospective model configuration')
    if mode == 'actual':
        require(type(metadata['backbone_identity']) is dict
                and metadata['backbone_identity'].get('constructed_fake') is False
                and encoder.get('execution_kind') == 'cuda_image_path'
                and type(encoder.get('image_device')) is str and encoder['image_device'].startswith('cuda'),
                'actual selected model requires real CUDA image ancestry')
    require(type(metadata['base_reference']) is dict and metadata['base_reference']
            and encoder.get('base_reference') == metadata['base_reference']
            and encoder.get('transform') == metadata['transform'], 'saved base/transform ancestry mismatch')
    if mode == 'actual':
        _actual_base_transform(metadata, card)
    _hash(metadata['frozen_base_sha256'], 'selected frozen base')
    require(metadata['deployment_inputs'] == ['RGB_uint8', 'NEW_ImageBagGeometry']
            and metadata['gene_panel_sha256'] == digest(architecture['gene_ids']), 'H-only deployment/panel inputs')
    ancestry = metadata['fit_ancestry']
    require(type(ancestry) is dict and ancestry.get('config_sha256') == card['card_id']
            and ancestry.get('fit_id') == arm_id and ancestry.get('run_id') == card['card_id']
            and ancestry.get('method_id') == 'native_micro_v002'
            and ancestry.get('evidence_kind') == 'adaptive_engineering_verified_commit'
            and ancestry.get('source_ids') == [c['source_key'] for c in card['cases'] if c['case_id'] in FIT_CASES]
            and ancestry.get('seed') == card['proposal'].get('model_proposal', {}).get('seed'),
            'selected fitted state config ancestry')
    identity = metadata['source_identity']
    require(type(identity) is dict and identity.get('protocol') == 'global_native_selected_image_cpu64_head_v001'
            and type(identity.get('sha256_by_module')) is dict
            and set(identity['sha256_by_module']) == SELECTED_SOURCE_MODULES,
            'selected source identity required')
    source_pins = {pin['path']: pin['sha256'] for pin in card['source_pins']}
    for module, sha in identity['sha256_by_module'].items():
        _hash(sha, 'selected source module')
        source_path = 'src/' + module.replace('.', '/') + '.py'
        if mode == 'constructed_fixture':
            source_path = card['fixture_root'] + '/' + source_path
        require(source_path in source_pins and source_pins[source_path] == sha,
                'selected source module differs from frozen card')
    for key, low, high in (('K', 1, 4096), ('feature_width', 2, 4097), ('seed', 0, 2**63 - 1)):
        require(type(architecture[key]) is int and low <= architecture[key] <= high,
                'selected architecture bounds')
    spec = metadata['archive']
    require(type(spec) is dict and set(spec) == {'file', 'bytes', 'sha256', 'tensors'}
            and spec['file'] == 'state.npz' and spec['bytes'] == archive_ref['bytes']
            and spec['sha256'] == archive_ref['sha256'] and type(spec['tensors']) is list
            and 1 <= len(spec['tensors']) <= 128, 'selected numeric archive spec')
    expected, hashes, names = {}, {}, {}
    for index, entry in enumerate(spec['tensors']):
        require(type(entry) is dict and set(entry) == {'name', 'member', 'shape', 'dtype', 'npy_bytes', 'sha256'}
                and type(entry['name']) is str and TENSOR_NAME.fullmatch(entry['name'])
                and entry['name'] not in names and entry['member'] == f'tensor_{index:03d}.npy'
                and type(entry['shape']) is list and 1 <= len(entry['shape']) <= 4
                and all(type(n) is int and 1 <= n <= 16384 for n in entry['shape'])
                and type(entry['npy_bytes']) is int and entry['npy_bytes'] > 0,
                'selected tensor namespace/shape specification')
        name = entry['name']
        heads = ('head.alpha', 'head.W', 'head.eta') if architecture['arm'] == 'profile' else ('head.D',)
        require(name in heads or name.startswith(('encoder.backbone.blocks.11.',
                'encoder.backbone.norm.', 'encoder.fusion.')), 'unselected/full-base/optimizer numeric state')
        require(entry['dtype'] == ('float64' if name.startswith('head.') else 'float32'),
                'selected tensor precision mismatch')
        _hash(entry['sha256'], 'selected member')
        expected[entry['member']] = (entry['shape'], entry['dtype'])
        hashes[entry['member']] = entry
        names[name] = entry['shape']
    d, K, G = architecture['feature_width'], architecture['K'], len(architecture['gene_ids'])
    heads = {'head.alpha': [d], 'head.W': [d, K], 'head.eta': [K, G]} if architecture['arm'] == 'profile' else {'head.D': [d, G]}
    require(all(names.get(name) == shape for name, shape in heads.items()), 'selected terminal head missing/shape')
    require(all(any(name.startswith(prefix) for name in names) for prefix in
            ('encoder.backbone.blocks.11.', 'encoder.backbone.norm.', 'encoder.fusion.')),
            'selected late/norm/fusion state missing')
    path = store.path(archive_ref['path'])
    inspect_npz(path, expected, store.limits['max_array_bytes'], member_hashes=hashes, require_finite=True)


def _model(store, ref, card, arm, mode):
    value = store.json(ref, 'model:' + arm, kind='model', card_id=card['card_id'], arm_id=arm)
    safe._ancestry(value, 'model', card, arm=arm)
    require(value.get('fitting_case_ids') == list(FIT_CASES) and value.get('status') in VALID_STATES
            and value.get('state_valid') is True, 'complete valid VERIFIED v002 fit state required')
    require(value.get('optimization_limited') is (value['status'] not in ('PASS', 'CONVERGED')),
            'v002 optimization-limited tag mismatch')
    files = value.get('artifact_files')
    require(type(files) is list and len(files) == 3 and all(type(p) is dict for p in files)
            and len({p.get('path') for p in files}) == 3, 'three unique v002 model file pins required')
    paths = {store.pin(pin, 'model_file:' + arm + ':' + str(pin.get('path'))).name: pin for pin in files}
    require(set(paths) == {'metadata.json', 'state.npz', 'training_provenance.json'},
            'v002 models require exact metadata/state/training-provenance files')
    require(len({PurePosixPath(p['path']).parent for p in paths.values()}) == 1,
            'v002 model files must share one directory')
    parent = PurePosixPath(paths['metadata.json']['path']).parent
    require({relative for relative in store.files if PurePosixPath(relative).is_relative_to(parent)}
            == {p['path'] for p in paths.values()}, 'selected deployment directory contains extra payload/files')
    metadata = store.json(paths['metadata.json'], 'model_file:' + arm + ':' + paths['metadata.json']['path'])
    _selected_model(store, card, arm, metadata, paths['state.npz'], mode=mode)
    provenance = store.json(paths['training_provenance.json'],
        'model_file:' + arm + ':' + paths['training_provenance.json']['path'])
    # Pass the bounded store root separately from supplied saved metadata.
    _provenance(provenance, value, metadata, paths, card, arm, mode, output_root=store.output)
    return value['status']


def _deployment_views(store, models, card, mode):
    """Verify honest two-file old-loader copies without loading any model."""
    prefix = PurePosixPath('deployment_v001_views')
    present = {p for p in store.files if PurePosixPath(p).is_relative_to(prefix)}
    if mode == 'constructed_fixture' and not present:
        return
    expected_paths = {f'deployment_v001_views/{arm}/{leaf}' for arm in ARM_IDS
                      for leaf in ('metadata.json', 'state.npz')}
    require(present == expected_paths, 'exact three two-file v001 deployment views required')
    for arm in ARM_IDS:
        manifest = store.json(models[arm], 'model:' + arm, kind='model', card_id=card['card_id'], arm_id=arm)
        originals = {PurePosixPath(p['path']).name: p for p in manifest['artifact_files']}
        for leaf in ('metadata.json', 'state.npz'):
            original = originals[leaf]
            ref = dict(path=f'deployment_v001_views/{arm}/{leaf}',
                       bytes=original['bytes'], sha256=original['sha256'])
            store.pin(ref, 'deployment_view:' + arm + ':' + leaf)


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
            and rows[0].get('mode') == result['mode'] and rows[0].get('experiment_kind') == 'native_micro_v002'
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


def verify_run(output, expected_card, mode='actual'):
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
    require(result.get('schema') == 'virtualst.native_micro_result.v002' and result.get('status') == 'PASS'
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
    require(seal.get('schema') == 'virtualst.native_micro_seal.v002' and seal.get('card_id') == cid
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
    statuses = {arm: _model(store, models[arm], card, arm, mode) for arm in ARM_IDS}
    _deployment_views(store, models, card, mode)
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
    return dict(schema='virtualst.native_micro_verification.v002', status='PASS', mode=mode,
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
