"""Metadata-only admission for the distinct, finite three-arm native micro job.

Historical Stage0 proves only its listed, byte-pinned frozen core. New micro
sources are frozen independently here; no model, CUDA or biological payload is
opened by this module. There is deliberately no actual release creator.
"""
from copy import deepcopy
import math
from pathlib import Path

from virtualst.he_st_native_execution_v001 import card as frozen
from virtualst.he_st_native_execution_v001.contracts import digest, json_write
from virtualst.he_st_native_execution_v001.cuda_stage import validate_evidence
from . import ARM_IDS, CASES, FIT_CASES, SCORE_CASES, CARD_SCHEMA, PLAN_SCHEMA

SCHEMA = CARD_SCHEMA
RELEASE_SCHEMA = 'virtualst.native_micro_release.v001'
EXPERIMENT_KIND = 'native_three_arm_16fit_32score_micro_v001'
STAGES = frozenset(('cuda_interface', 'fit_predict_score'))
WORK_SCOPE = 'work/method_construction_20261016/he_st_native_micro_v001'
CARD_SCOPE = 'knowledge/method_construction_20261016/he_st_native_micro_v001'
FIXTURE_SCOPES = (WORK_SCOPE, 'work/research_hub_20261016/native_micro_verifier_v001')
CHECKER = 'tools/research_hub_20261016/verify_native_micro_v001.py'
PROTOCOL = CARD_SCOPE + '/MICRO_PROTOCOL_v001.md'
CONFIG = CARD_SCOPE + '/micro_config_v001.json'
_ISSUER = object()

# Reuse small standard-library path/pin primitives, never the old card validator.
_fail, _root, _ref, _path = frozen._fail, frozen._root, frozen._ref, frozen._path
_json, _pin, _valid_pin = frozen._json, frozen._pin, frozen._valid_pin
_within, _relative = frozen._within, frozen._relative
acquire_lease, verify_lease = frozen.acquire_lease, frozen.verify_lease


def _fixture_scope(reference):
    _relative(reference)
    if not any(reference != prefix and _within(reference, prefix) for prefix in FIXTURE_SCOPES):
        _fail('FIXTURE_SCOPE', 'Use a dedicated NEW micro fixture directory')


def _identity(card, schema):
    if not isinstance(card, dict) or card.get('schema') != schema or card.get('mode') not in ('actual', 'fixture'):
        _fail('INVALID_CARD', 'Schema/mode mismatch')
    identity = dict(card)
    if identity.pop('card_id', None) != digest(identity):
        _fail('CARD_ID_MISMATCH', 'Canonical card identity differs')


def _source_pins(root, card, *, fixture_root=None, verify=True):
    pins = card.get('source_pins')
    if (not isinstance(pins, list) or not pins or any(not isinstance(p, dict) for p in pins)
            or len({p.get('path') for p in pins}) != len(pins)):
        _fail('SOURCE_MISMATCH', 'Unique source pins required')
    payloads = {case[kind]['path'] for case in card.get('cases', []) for kind in ('image', 'selection', 'counts')}
    for pin in pins:
        _valid_pin(pin)
        frozen._source_reference(pin['path'])
        _path(root, pin['path'])
        if pin['path'] in payloads:
            _fail('SOURCE_KIND', 'Payload cannot be read as source')
        if fixture_root and not _within(pin['path'], fixture_root):
            _fail('FIXTURE_SCOPE', 'Fixture source escapes dedicated scope')
        if verify and _pin(root, pin['path']) != pin:
            _fail('SOURCE_MISMATCH', pin['path'])
    if card.get('source_digest') != digest(pins):
        _fail('SOURCE_MISMATCH', 'Canonical source digest differs')
    return pins


def _historical_card(root, reference):
    """Check listed historical dependencies, not today's full source present-set."""
    card = _json(_path(root, reference))
    _identity(card, frozen.SCHEMA)
    if card.get('needs'):
        _fail('STAGE0_REJECTED', 'Historical card was incomplete')
    fixture_root = card.get('fixture_root')
    if card['mode'] == 'fixture':
        _fixture_scope(fixture_root)
        if not _within(reference, fixture_root):
            _fail('FIXTURE_SCOPE', 'Historical fixture card escapes dedicated scope')
    elif fixture_root is not None:
        _fail('INVALID_MODE', 'Historical actual card has fixture_root')
    if [row.get('case_id') for row in card.get('cases', [])] != list(CASES):
        _fail('CASE_MISMATCH', 'Historical eight cases required')
    for case in card['cases']:
        if case.get('role') != ('fit' if case['case_id'] in FIT_CASES else 'score'):
            _fail('ROLE_MISMATCH', case['case_id'])
        if any(type(case.get(key)) is not int or case[key] <= 0 for key in ('width', 'height', 'window_side')):
            _fail('INVALID_GEOMETRY', case['case_id'])
        if case.get('orientation') not in (1, None) or not case.get('source_key'):
            _fail('INVALID_CARD', 'Historical orientation/source identity differs')
        for kind in ('image', 'selection', 'counts'):
            _valid_pin(case.get(kind))
            _path(root, case[kind]['path'])
            if fixture_root and not _within(case[kind]['path'], fixture_root):
                _fail('FIXTURE_SCOPE', 'Historical fixture payload escapes scope')
    pins = _source_pins(root, card, fixture_root=fixture_root)
    panel = card.get('panel', {})
    genes = panel.get('gene_ids')
    if (not isinstance(genes, list) or not genes or any(type(g) is not str or not g for g in genes)
            or len(set(genes)) != len(genes)
            or panel.get('identity') != digest({key: panel.get(key) for key in ('gene_ids', 'metadata_pin')})
            or panel.get('metadata_pin') not in pins):
        _fail('PANEL_MISMATCH', 'Historical ordered panel and metadata source pin required')
    if card['mode'] == 'actual':
        if card.get('runtime_expected') != frozen.RUNTIME_EXPECTED:
            _fail('STAGE0_REJECTED', 'Historical runtime differs')
        mandatory = {'src/frozen_kaiko_encoder.py', 'src/stnet_input.py', frozen.TOKEN_PREFLIGHT,
                     'src/virtualst/he_st_native_execution_v001/card.py',
                     'src/virtualst/he_st_native_execution_v001/runtime.py',
                     'src/virtualst/he_st_native_execution_v001/cuda_stage.py',
                     'data/runtime/b13_pkgs/timm/__init__.py',
                     'data/runtime/b13_pkgs/timm/models/vision_transformer.py'}
        if not mandatory.issubset({p['path'] for p in card['source_pins']}):
            _fail('STAGE0_REJECTED', 'Historical frozen core proof is incomplete')
    return card


def _proposal(base):
    proposal = deepcopy(base)
    arms = {row.get('id'): row for row in proposal.get('arms', [])}
    if any(arm not in arms for arm in ARM_IDS):
        _fail('ARM_MISMATCH', 'Base must supply all three micro arms')
    proposal['arms'] = [arms[arm] for arm in ARM_IDS]
    for arm, family, adapted in zip(proposal['arms'], ('mil', 'profile', 'profile'), (False, True, True)):
        if arm.get('arm') != family or arm.get('adapt_late') is not adapted or arm.get('token_retention') != 'patch':
            _fail('ARM_MISMATCH', 'Micro family/token/adaptation roles are fixed')
    model, init = proposal.get('model_proposal', {}), proposal.get('initialization', {})
    if any(type(model.get(k)) is not int or model[k] != v for k, v in {'seed': 20261017, 'K': 8, 'hidden': 64}.items()):
        _fail('PROPOSAL_MISMATCH', 'Micro seed/K/hidden are fixed')
    expected_init = {'fitting_only_case_equal_gene_means': True, 'epsilon_initialization_only': .01,
                     'same_initial_atomic_mean_all_arms': True, 'ridge_anchor_captured_after_initialization': True}
    if any(init.get(k) != v or type(init.get(k)) is not type(v) for k, v in expected_init.items()):
        _fail('PROPOSAL_MISMATCH', 'Fit-only mean initialization and post-init anchors are required')
    if (proposal.get('data_roles', {}).get('fitting') != list(FIT_CASES)
            or proposal.get('data_roles', {}).get('adaptive_scoring') != list(SCORE_CASES)):
        _fail('ROLE_MISMATCH', 'A-D fit and E-H score are fixed')
    primary = proposal.get('primary', {})
    if (primary.get('target_percent') != 30 or primary.get('minimum_useful_percent_strictly_greater_than') != 20
            or primary.get('hard_case_win_requirement') is not None or primary.get('strongest_internal_primary_veto') is not False):
        _fail('PRIMARY_MISMATCH', 'Micro primary criterion is fixed')
    if not isinstance(proposal.get('bp_proposal'), dict) or not isinstance(proposal.get('observed_proposal'), dict):
        _fail('PROPOSAL_MISMATCH', 'Explicit finite solvers required')
    proposal['schema'] = 'virtualst.native_micro_proposal.v001'
    proposal['parent_protocol'] = proposal.get('protocol')
    proposal['protocol'] = PROTOCOL
    proposal['bp_proposal']['max_updates'] = 64
    proposal['observed_proposal']['max_outer'] = 12
    proposal['finite_budget_proposal'] = {**proposal.get('finite_budget_proposal', {}),
        'fit_wall_seconds_per_arm': 300, 'total_wall_seconds_upper_proposal': 2400}
    proposal['micro_supports'] = {'fit': 16, 'score': 32}
    return proposal


def _limits(base, proposal):
    limits = frozen._limits(proposal, base)
    limits['fit_wall_seconds_per_arm'], limits['total_wall_seconds'] = 300, 2400
    return limits


def _validate_plan(plan, base):
    if (not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA
            or type(plan.get('seed')) is not int or plan['seed'] != 20261017
            or plan.get('base_card_id') != base['card_id']
            or type(plan.get('fit_supports')) is not int or plan['fit_supports'] != 16
            or type(plan.get('score_supports')) is not int or plan['score_supports'] != 32
            or [c.get('case_id') for c in plan.get('cases', [])] != list(CASES)):
        _fail('SUPPORT_PLAN_MISMATCH', 'Fixed seed/base/eight case counts required')
    for row, case in zip(plan['cases'], base['cases']):
        count = 16 if case['case_id'] in FIT_CASES else 32
        ids, centers = row.get('full_support_ids'), row.get('full_centers_xy')
        n = row.get('original_selection_rows')
        if (type(n) is not int or n < count or not isinstance(ids, list) or len(ids) != n
                or len(set(ids)) != n or any(type(v) is not str or not v or any(c in v for c in '\t\r\n') for v in ids)
                or not isinstance(centers, list) or len(centers) != n
                or any(not isinstance(xy, list) or len(xy) != 2
                       or any(type(x) not in (int, float) or not math.isfinite(x) for x in xy) for xy in centers)):
            _fail('SUPPORT_PLAN_MISMATCH', 'Original literal source-order rows required')
        if row.get('selection') != case['selection']:
            _fail('SUPPORT_PLAN_MISMATCH', 'Original selection pin differs')
        for key in ('expected_support_count', 'selection_rows', 'original_selection_rows'):
            if case.get(key) is not None and (type(case[key]) is not int or case[key] != n):
                _fail('SUPPORT_PLAN_MISMATCH', 'Original full count differs: ' + key)
        ranked = sorted(range(n), key=lambda i: digest([20261017, case['case_id'], i, ids[i]]))[:count]
        chosen = sorted(ranked)
        if (row.get('ranked_indices') != ranked or row.get('selected_indices') != chosen
                or any(type(i) is not int for i in row.get('ranked_indices', []) + row.get('selected_indices', []))
                or row.get('support_ids') != [ids[i] for i in chosen]
                or row.get('centers_xy') != [centers[i] for i in chosen]):
            _fail('SUPPORT_PLAN_MISMATCH', 'Deterministic source-order subset differs')
    return plan


def _artifact_ref(root, result_ref, artifact):
    if not isinstance(artifact, dict):
        _fail('STAGE0_REJECTED', 'Saved card pin required')
    # ArtifactStore pins are relative to the historical result's output folder.
    relative = _relative(artifact.get('path'))
    reference = (Path(result_ref).parent / relative).as_posix()
    normalized = {key: artifact.get(key) for key in ('path', 'bytes', 'sha256')}
    normalized['path'] = reference
    _valid_pin(normalized)
    if _pin(root, reference) != normalized:
        _fail('STAGE0_REJECTED', 'Saved historical card file pin differs')
    return normalized


def _stage0(root, base_ref, result_ref, base):
    result = _json(_path(root, result_ref))
    if (result.get('schema') != 'virtualst.native_execution_result.v001' or result.get('status') != 'PASS_STAGE'
            or result.get('mode') != base['mode'] or result.get('card_id') != base['card_id']
            or result.get('source_digest') != base['source_digest']
            or result.get('panel_identity') != base['panel']['identity']):
        _fail('STAGE0_REJECTED', 'Passed native execution Stage0 ancestry required')
    card_pin = _artifact_ref(root, result_ref, result.get('card'))
    saved = _historical_card(root, card_pin['path'])
    if saved != base:
        _fail('STAGE0_REJECTED', 'Base card and Stage0 saved card differ')
    receipt_ref = (Path(result_ref).parent / 'cuda_interface/result.json').as_posix()
    receipt = _json(_path(root, receipt_ref))
    if receipt != result.get('cuda') or receipt.get('schema') != 'virtualst.native_execution_CUDA_interface.v001':
        _fail('STAGE0_REJECTED', 'Raw Stage0 receipt differs from saved result')
    validate_evidence(receipt, base['limits'])
    supervisor_ref = (Path(result_ref).parent / 'supervisor_result.json').as_posix()
    supervisor = _json(_path(root, supervisor_ref))
    if (supervisor.get('schema') != 'virtualst.native_execution_supervisor.v001'
            or supervisor.get('status') != 'PASS' or supervisor.get('mode') != base['mode']
            or supervisor.get('card_id') != base['card_id']
            or type(supervisor.get('exit_code')) is not int or supervisor['exit_code'] != 0
            or type(supervisor.get('child_launches')) is not int or supervisor['child_launches'] != 1):
        _fail('STAGE0_REJECTED', 'Passed single-child/exit0 supervisor required')
    fixture_root = base.get('fixture_root')
    if fixture_root and any(not _within(ref, fixture_root) for ref in (base_ref, result_ref, card_pin['path'], receipt_ref, supervisor_ref)):
        _fail('FIXTURE_SCOPE', 'Historical fixture evidence escapes dedicated scope')
    return {'status': 'PASS_STAGE', 'evidence_kind': 'REUSED_PASSED_STAGE0',
            'result_pin': _pin(root, result_ref), 'card_pin': card_pin, 'receipt_pin': _pin(root, receipt_ref),
            'supervisor_pin': _pin(root, supervisor_ref),
            'raw_card_json': _path(root, card_pin['path']).read_bytes().decode('utf-8'),
            'raw_result_json': _path(root, result_ref).read_bytes().decode('utf-8'),
            'raw_supervisor_json': _path(root, supervisor_ref).read_bytes().decode('utf-8'),
            'raw_receipt_json': _path(root, receipt_ref).read_bytes().decode('utf-8'),
            'base_card_pin': _pin(root, base_ref), 'base_card_id': base['card_id'],
            'cuda': deepcopy(receipt), 'host': deepcopy(base['host']),
            'runtime_expected': deepcopy(base['runtime_expected']),
            'resource_refs': deepcopy(base.get('resource_refs', [])), 'core_source_digest': base['source_digest'],
            'core_source_pins': deepcopy(base['source_pins']),
            'historical_scope': 'Listed dependencies pinned; newly added micro sources are separately pinned, not historical CUDA proof'}


def _actual_source_refs(root):
    references = set(frozen._actual_source_refs(root))
    references.update((CHECKER, PROTOCOL, CONFIG))
    references.update('src/virtualst/he_st_native_micro_v001/' + name + '.py'
                      for name in ('__init__', 'card', 'adapter', 'backend', 'runner', 'cli'))
    return references


def _configuration(root, proposal, panel):
    config = _json(_path(root, CONFIG))
    if config.get('schema') != 'virtualst.native_micro_configuration.v001':
        _fail('PROPOSAL_MISMATCH', 'Explicit NEW micro configuration required')
    exact = {'arms': proposal['arms'], 'fit_cases': list(FIT_CASES), 'score_cases': list(SCORE_CASES),
        'seed': 20261017, 'fit_supports': 16, 'score_supports': 32, 'max_BP_updates': 64,
        'max_observed_outer': 12, 'fit_seconds_per_arm': 300, 'total_seconds': 2400,
        'model': proposal['model_proposal'], 'objective': proposal['fit_objective_proposal'],
        'initialization': proposal['initialization'], 'primary': proposal['primary'],
        'panel_sha256': panel['metadata_pin']['sha256']}
    if any(config.get(key) != value for key, value in exact.items()):
        _fail('PROPOSAL_MISMATCH', 'Prospective NEW configuration differs from inherited/fixed micro computation')


def prepare_card(root, base_card_path, support_plan_path, stage0_result_path, output_path, *, output_relative=None):
    """Prepare immutable NEW metadata; never decode/hash inputs or build a model."""
    root = _root(root)
    base_ref, plan_ref, result_ref, card_ref = (_ref(root, p) for p in
        (base_card_path, support_plan_path, stage0_result_path, output_path))
    base = _historical_card(root, base_ref)
    plan = _validate_plan(_json(_path(root, plan_ref)), base)
    stage0 = _stage0(root, base_ref, result_ref, base)
    fixture_root = base.get('fixture_root')
    if fixture_root:
        for reference in (plan_ref, card_ref):
            if not _within(reference, fixture_root):
                _fail('FIXTURE_SCOPE', 'Fixture metadata escapes dedicated scope')
    elif not (_within(card_ref, WORK_SCOPE) or _within(card_ref, CARD_SCOPE)):
        _fail('UNSAFE_PATH', 'Actual card outside NEW micro card scopes')
    output_ref = _ref(root, output_relative) if output_relative is not None else (
        fixture_root + '/output' if fixture_root else WORK_SCOPE + '/actual/output')
    proposal = _proposal(base['proposal'])
    source_refs = {p['path'] for p in base['source_pins']}
    if base['mode'] == 'actual':
        source_refs.update(_actual_source_refs(root))
    source_refs.update((base_ref, plan_ref))
    pins = [_pin(root, ref) for ref in sorted(source_refs)]
    cases = deepcopy(base['cases'])
    for case, selected in zip(cases, plan['cases']):
        case['original_selection_rows'] = selected['original_selection_rows']
        case['expected_support_count'] = case['selection_rows'] = len(selected['selected_indices'])
    embedded = {**deepcopy(plan), 'metadata_pin': _pin(root, plan_ref), 'identity': digest(plan)}
    card = {**deepcopy(base), 'schema': SCHEMA, 'experiment_kind': EXPERIMENT_KIND,
            'proposal': proposal, 'limits': _limits(base['limits'], proposal), 'cases': cases,
            'source_pins': pins, 'source_digest': digest(pins), 'support_plan': embedded,
            'stage0': stage0, 'output_relative': output_ref, 'needs': []}
    card.pop('card_id', None)
    card['card_id'] = digest(card)
    _validate_card(root, card)
    json_write(_path(root, card_ref), card)
    return deepcopy(card)


def _validate_card(root, card, *, verify_sources=True):
    _identity(card, SCHEMA)
    if card.get('experiment_kind') != EXPERIMENT_KIND or card.get('needs'):
        _fail('INVALID_CARD', 'Complete distinct micro experiment required')
    stage0 = card.get('stage0', {})
    for key in ('result_pin', 'card_pin', 'receipt_pin', 'supervisor_pin', 'base_card_pin'):
        _valid_pin(stage0.get(key))
        if _pin(root, stage0[key]['path']) != stage0[key]:
            _fail('STAGE0_REJECTED', key + ' differs')
    base_ref = stage0['base_card_pin']['path']
    base = _historical_card(root, base_ref)
    if stage0 != _stage0(root, base_ref, stage0['result_pin']['path'], base):
        _fail('STAGE0_REJECTED', 'Stage0 bindings differ')
    if card['mode'] != base['mode'] or card.get('fixture_root') != base.get('fixture_root'):
        _fail('INVALID_MODE', 'Micro and historical mode/scope must agree')
    proposal = _proposal(base['proposal'])
    if card.get('proposal') != proposal:
        _fail('PROPOSAL_MISMATCH', 'Exact three-arm prospective proposal differs')
    if card.get('limits') != _limits(base['limits'], proposal):
        _fail('INVALID_LIMIT', 'Exact inherited and micro budgets required')
    for key in ('host', 'runtime_expected', 'panel', 'assay', 'support', 'resource_refs', 'orientation_policy'):
        if card.get(key) != base.get(key):
            _fail('STAGE0_REJECTED', 'Frozen base metadata differs: ' + key)
    if card.get('orientation_policy') != frozen.ORIENTATION_POLICY:
        _fail('INVALID_ORIENTATION', 'Frozen runtime orientation policy required')
    if card['mode'] == 'actual':
        _configuration(root, proposal, card['panel'])
        if len(card['panel'].get('gene_ids', [])) != 128:
            _fail('PANEL_MISMATCH', 'Actual historical panel must remain 128 genes')
        if card['panel'].get('metadata_pin', {}).get('sha256') != proposal.get('panel_proposal', {}).get('sha256'):
            _fail('PANEL_MISMATCH', 'Historical panel pin differs from frozen proposal')
        for field in ('python_executable', 'hostname', 'os', 'RAM_nominal_bytes', 'GPU_nominal_bytes', 'device'):
            if not isinstance(card.get('host'), dict) or not card['host'].get(field):
                _fail('CARD_NOT_READY', 'Actual host requires ' + field)
    elif len(card['panel'].get('gene_ids', [])) not in (2, 128):
        _fail('PANEL_MISMATCH', 'Constructed panel must be explicit two or 128 genes')
    embedded = card.get('support_plan', {})
    plan = {k: v for k, v in embedded.items() if k not in ('identity', 'metadata_pin')}
    _validate_plan(plan, base)
    _valid_pin(embedded.get('metadata_pin'))
    if embedded.get('identity') != digest(plan) or _pin(root, embedded['metadata_pin']['path']) != embedded['metadata_pin']:
        _fail('SUPPORT_PLAN_MISMATCH', 'Plan file pin/semantic identity differs')
    if _json(_path(root, embedded['metadata_pin']['path'])) != plan:
        _fail('SUPPORT_PLAN_MISMATCH', 'Embedded plan differs from saved plan')
    expected_cases = deepcopy(base['cases'])
    for case, row in zip(expected_cases, plan['cases']):
        case['original_selection_rows'] = row['original_selection_rows']
        case['selection_rows'] = case['expected_support_count'] = len(row['selected_indices'])
    if card.get('cases') != expected_cases:
        _fail('CASE_MISMATCH', 'Exact micro cases and separate full counts required')
    fixture_root = card.get('fixture_root')
    _path(root, card['output_relative'])
    if fixture_root:
        _fixture_scope(fixture_root)
        if not _within(card['output_relative'], fixture_root):
            _fail('FIXTURE_SCOPE', 'Fixture output escapes dedicated scope')
    elif card['output_relative'] == WORK_SCOPE or not _within(card['output_relative'], WORK_SCOPE):
        _fail('UNSAFE_PATH', 'Actual output outside NEW micro work scope')
    pins = _source_pins(root, card, fixture_root=fixture_root, verify=verify_sources)
    mandatory = {p['path'] for p in base['source_pins']} | {base_ref, embedded['metadata_pin']['path']}
    if card['mode'] == 'actual':
        mandatory.update(_actual_source_refs(root))
    if not mandatory.issubset({p['path'] for p in pins}):
        _fail('SOURCE_MISMATCH', 'NEW full source/runtime/plan closure is incomplete')
    if embedded['metadata_pin'] not in pins or stage0['base_card_pin'] not in pins:
        _fail('SOURCE_MISMATCH', 'Plan/base exact pins required in source closure')
    return card


def load_card(root, path, verify_sources=True):
    root = _root(root)
    reference = _ref(root, path)
    card = _json(_path(root, reference))
    _validate_card(root, card, verify_sources=verify_sources)
    if card['mode'] == 'fixture' and not _within(reference, card['fixture_root']):
        _fail('FIXTURE_SCOPE', 'Fixture card escapes dedicated scope')
    if card['mode'] == 'actual' and not (_within(reference, WORK_SCOPE) or _within(reference, CARD_SCOPE)):
        _fail('UNSAFE_PATH', 'Actual card outside NEW micro scopes')
    return card


class MicroPermit(frozen.ExecutionPermit):
    """Subclass preserves inherited backend/lease type identity only."""
    def __init__(self, root, card, card_ref, release_ref, release, *, _issuer=None):
        if _issuer is not _ISSUER:
            _fail('PERMIT_REQUIRED', 'Use NEW micro validate_release')
        super().__init__(root, card, card_ref, release_ref, release, _issuer=frozen._ISSUER)

    def require(self, stage):
        if stage not in STAGES or stage not in self.allowed_stages:
            _fail('STAGE_NOT_RELEASED', str(stage))
        _validate_card(self.root, self.card)
        if self.card['card_id'] != self.card_id or self.card['mode'] != self.mode:
            _fail('PERMIT_TAMPER', 'Micro permit identity changed')
        if _pin(self.root, self._card_ref) != self._card_pin or _pin(self.root, self._release_ref) != self._release_pin:
            _fail('PERMIT_TAMPER', 'Micro card/release file changed after admission')
        return self


def validate_release(root, card_path, release_path, *, backend_kind):
    root = _root(root)
    if backend_kind not in ('constructed', 'real'):
        _fail('RELEASE_REJECTED', 'Supported explicit backend kind required')
    card_ref, release_ref = _ref(root, card_path), _ref(root, release_path)
    # Read release first, before even source verification; no payload I/O occurs.
    release = _json(_path(root, release_ref))
    card = load_card(root, card_ref)
    if (card['mode'] == 'fixture') != (backend_kind == 'constructed'):
        _fail('BACKEND_MODE_MISMATCH', 'Constructed and actual modes cannot cross')
    if (release.get('schema') != RELEASE_SCHEMA or release.get('mode') != card['mode']
            or release.get('backend_kind') != backend_kind or release.get('card_id') != card['card_id']
            or release.get('card_file_sha256') != _pin(root, card_ref)['sha256']
            or release.get('source_digest') != card['source_digest']):
        _fail('RELEASE_REJECTED', 'Exact NEW schema/card/source/mode/backend release required')
    stages = release.get('allowed_stages')
    if not isinstance(stages, list) or len(stages) != 2 or set(stages) != STAGES:
        _fail('STAGE_NOT_RELEASED', 'Micro release requires both receipt reuse and fitting stages')
    if card['mode'] == 'fixture' and not _within(release_ref, card['fixture_root']):
        _fail('FIXTURE_SCOPE', 'Fixture release escapes dedicated scope')
    return MicroPermit(root, card, card_ref, release_ref, release, _issuer=_ISSUER).require('cuda_interface')
