"""Small literal admission checks; all artifacts handwritten in NEW work scope."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
import unittest
from unittest.mock import patch
import uuid

from virtualst.he_st_native_execution_v001 import card as old
from virtualst.he_st_native_execution_v001.contracts import ExecutionError, digest
from virtualst.he_st_native_micro_v002 import card as api
from virtualst.he_st_native_micro_v001 import PLAN_SCHEMA
from virtualst.he_st_native_micro_v002 import ARM_IDS, CASES, FIT_CASES, METHOD_ID, POLICY_ID

ROOT = Path(__file__).resolve().parents[2]
BASE = api.WORK_SCOPE + '/card/fixtures'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)


def _pin(root, relative):
    raw = (root / relative).read_bytes()
    return {'path': relative, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def build_fixture(root=ROOT, relative=None):
    """Handwrite base, original TSVs, plan and passed synthetic Stage0 metadata.

    Returns relative public API arguments plus payload paths. No old preparation,
    actual card/release, project model, biological input or CUDA call is used.
    """
    root = Path(root)
    relative = relative or BASE + '/' + uuid.uuid4().hex
    api._fixture_scope(relative)
    base = root / relative
    base.mkdir(parents=True)
    source = relative + '/handwritten_source.py'
    (root / source).write_text('# handwritten fixture source only\n', encoding='utf-8')
    panel_ref = relative + '/panel.json'
    write(root / panel_ref, {'gene_ids': ['G1', 'G2']})
    panel = {'gene_ids': ['G1', 'G2'], 'metadata_pin': _pin(root, panel_ref)}
    panel['identity'] = digest(panel)
    cases, records, payloads = [], [], []
    for case_id in CASES:
        row = {'case_id': case_id, 'role': 'fit' if case_id in FIT_CASES else 'score',
               'source_key': 'constructed_' + case_id, 'window_side': 14,
               'width': 112, 'height': 112, 'orientation': 1,
               'expected_support_count': 40, 'selection_rows': 40}
        ids, centers = [str(i) + 'x0' for i in range(40)], [[float(i + 7), 14.] for i in range(40)]
        for kind, suffix in (('image', '.bin'), ('selection', '.tsv'), ('counts', '.bin')):
            ref = relative + '/' + case_id + '/' + kind + suffix
            path = root / ref
            path.parent.mkdir(parents=True, exist_ok=True)
            if kind == 'selection':
                path.write_text('x\ty\tpixel_x\tpixel_y\n' + ''.join(
                    f'{i}\t0\t{i+7}\t14\n' for i in range(40)), encoding='utf-8')
            else:
                path.write_bytes(('HANDWRITTEN:' + case_id + ':' + kind).encode())
            row[kind] = _pin(root, ref)
            payloads.append(path)
        k = 16 if case_id in FIT_CASES else 32
        ranked = sorted(range(40), key=lambda i: digest([20261017, case_id, i, ids[i]]))[:k]
        chosen = sorted(ranked)
        records.append({'case_id': case_id, 'selection': row['selection'], 'full_support_ids': ids,
            'full_centers_xy': centers, 'ranked_indices': ranked, 'selected_indices': chosen,
            'support_ids': [ids[i] for i in chosen], 'centers_xy': [centers[i] for i in chosen],
            'original_selection_rows': 40})
        cases.append(row)
    proposal = {'schema': 'handwritten.historical.five_arm_proposal', 'protocol': 'handwritten historical protocol',
        'data_roles': {'fitting': list(CASES[:4]), 'adaptive_scoring': list(CASES[4:])},
        'arms': [{'id': arm, 'arm': 'mil' if i < 3 else 'profile', 'adapt_late': i >= 2,
                  'token_retention': 'cls_broadcast' if i == 0 else 'patch'} for i, arm in enumerate(old.ARM_IDS)],
        'primary': {'target_percent': 30, 'minimum_useful_percent_strictly_greater_than': 20,
                    'hard_case_win_requirement': None, 'strongest_internal_primary_veto': False},
        'model_proposal': {'seed': 20261017, 'K': 8, 'hidden': 64},
        'fit_objective_proposal': {'kappa': 2., 'beta': .001, 'image_ridge': .0001, 'head_ridge': .0001},
        'initialization': {'callable': 'virtualst.he_st_native_initialization_v001.initialize_fit_means',
            'fitting_only_case_equal_gene_means': True, 'epsilon_initialization_only': .01,
            'profile_perturbation': .2, 'same_initial_atomic_mean_all_arms': True,
            'ridge_anchor_captured_after_initialization': True},
        'bp_proposal': {'max_updates': 300, 'optimizer': 'AdamW', 'weight_decay': 0.,
                        'head_lr': .01, 'fusion_lr': .001, 'late_lr': .00001},
        'observed_proposal': {'max_outer': 40, 'head_steps_per_outer': 1,
            'max_CG_iterations_per_solve': 128, 'max_damping_attempts': 3, 'max_head_trials': 8,
            'max_image_trials': 8, 'existing_bias_root_max_evaluations': 64, 'initial_tau': .1, 'cg_rtol': .0001}}
    pins = [_pin(root, ref) for ref in (source, panel_ref)]
    historical = {'schema': old.SCHEMA, 'mode': 'fixture', 'fixture_root': relative,
        'proposal': proposal, 'panel': panel, 'cases': cases, 'limits': dict(old.DEFAULT_LIMITS),
        'host': {'kind': 'handwritten_constructed_host', 'python_executable': str(Path(sys.executable).resolve()),
            'hostname': socket.gethostname(), 'os': platform.platform(), 'device': 'cuda:0',
            'RAM_nominal_bytes': 32*2**30, 'GPU_nominal_bytes': 8*2**30},
        'source_pins': pins, 'source_digest': digest(pins),
        'runtime_expected': {'kind': 'constructed_only'}, 'resource_refs': [],
        'assay': 'constructed retained native counts', 'support': 'constructed selected native rows',
        'orientation_policy': old.ORIENTATION_POLICY, 'needs': [], 'output_relative': relative + '/stage0'}
    historical['card_id'] = digest(historical)
    base_ref, plan_ref = relative + '/base_card.json', relative + '/support_plan.json'
    result_ref, saved_ref = relative + '/stage0/finalresult.json', relative + '/stage0/card.json'
    write(root / base_ref, historical)
    write(root / saved_ref, historical)
    plan = {'schema': PLAN_SCHEMA, 'seed': 20261017, 'base_card_id': historical['card_id'],
            'fit_supports': 16, 'score_supports': 32, 'cases': records}
    write(root / plan_ref, plan)
    cuda = {'schema': 'virtualst.native_execution_CUDA_interface.v001', 'status': 'PASS',
        'token_shape': [2, 197, 768], 'CPU64_head': True,
        'gradient_l1': {key: 1. for key in ('local_tokens', 'mapped_context_tokens', 'late_attention', 'late_mlp', 'final_norm')},
        'frozen_prefix_gradient_tensors': 0, 'reload_max_absolute_error': 0., 'elapsed_seconds': .01,
        'CUDA_peak_allocated_bytes': 0, 'CUDA_peak_reserved_bytes': 0,
        'calls': {'base_loads': 2, 'prefix_pairs': 2, 'late_pairs': 2, 'backward_calls': 1,
                  'optimizer_updates': 0, 'biological_RNA_reads': 0}, 'fixture': 'HANDWRITTEN_NO_CUDA_EXECUTED'}
    write(root / (relative + '/stage0/cuda_interface/result.json'), cuda)
    saved_pin = {**_pin(root, saved_ref), 'path': 'card.json', 'kind': 'card', 'card_id': historical['card_id']}
    stage0 = {'schema': 'virtualst.native_execution_result.v001', 'status': 'PASS_STAGE', 'mode': 'fixture',
        'card_id': historical['card_id'], 'card': saved_pin, 'source_digest': historical['source_digest'],
        'panel_identity': panel['identity'], 'cuda': cuda}
    write(root / result_ref, stage0)
    write(root / (relative + '/stage0/supervisor_result.json'), {
        'schema': 'virtualst.native_execution_supervisor.v001', 'status': 'PASS', 'mode': 'fixture',
        'card_id': historical['card_id'], 'child_launches': 1, 'exit_code': 0,
        'fixture': 'HANDWRITTEN_NO_CHILD_LAUNCHED'})
    policy_ref, config_ref = relative + '/REPAIR_POLICY_v002.md', relative + '/micro_config_v002.json'
    (root / policy_ref).write_text(
        '# HANDWRITTEN_CONSTRUCTED native_micro_v002 policy\n'
        'SOURCE TEST ONLY. seed=20261017; 3 arms; fit=16; score=32; '
        'BP=64; outer=12; image_trials=8; arm_seconds=300; total_seconds=2400; '
        'audit_reserve_seconds=10; image_metric={fusion:.001,late:.00001}.\n', encoding='utf-8')
    arms = {arm['id']: arm for arm in proposal['arms']}
    config = {'schema': 'virtualst.native_micro_configuration.v002', 'constructed': True,
        'arms': [arms[arm] for arm in ARM_IDS], 'fit_cases': list(CASES[:4]), 'score_cases': list(CASES[4:]),
        'seed': 20261017, 'fit_supports': 16, 'score_supports': 32, 'max_BP_updates': 64,
        'max_observed_outer': 12, 'fit_seconds_per_arm': 300, 'total_seconds': 2400,
        'panel_sha256': panel['metadata_pin']['sha256'], 'model': deepcopy(proposal['model_proposal']),
        'objective': deepcopy(proposal['fit_objective_proposal']), 'initialization': deepcopy(proposal['initialization']),
        'primary': deepcopy(proposal['primary']), 'audit_reserve_seconds': 10,
        'image_metric': {'fusion': .001, 'late': .00001}, 'training_method_id': METHOD_ID,
        'validation_policy_id': POLICY_ID}
    write(root / config_ref, config)
    return {'root': root, 'relative': relative, 'base_card_path': base_ref, 'support_plan_path': plan_ref,
        'stage0_result_path': result_ref, 'card_path': relative + '/card.json', 'release_path': relative + '/release.json',
        'base_card': historical, 'support_plan': plan, 'payload_paths': payloads, 'source_path': source,
        'policy_path': policy_ref, 'config_path': config_ref}


def prepare_fixture(root=ROOT, relative=None):
    fixture = build_fixture(root, relative)
    card = api.prepare_card(root, fixture['base_card_path'], fixture['support_plan_path'],
                            fixture['stage0_result_path'], fixture['card_path'])
    release = {'schema': api.RELEASE_SCHEMA, 'mode': 'fixture', 'backend_kind': 'constructed',
        'card_id': card['card_id'], 'source_digest': card['source_digest'],
        'card_file_sha256': _pin(Path(root), fixture['card_path'])['sha256'],
        'allowed_stages': ['cuda_interface', 'fit_predict_score']}
    write(Path(root) / fixture['release_path'], release)
    fixture.update(card=card, permit=api.validate_release(root, fixture['card_path'], fixture['release_path'], backend_kind='constructed'),
        policy_pin=card['policy_pin'], config_pin=card['config_pin'], effective_source_pins=api.effective_source_pins(card),
        base_card_pin=_pin(Path(root), fixture['base_card_path']), support_plan_pin=_pin(Path(root), fixture['support_plan_path']),
        stage0_result_pin=_pin(Path(root), fixture['stage0_result_path']), card_pin=_pin(Path(root), fixture['card_path']),
        release_pin=_pin(Path(root), fixture['release_path']))
    return fixture


class CardTests(unittest.TestCase):
    def reject(self, status, action):
        with self.assertRaises(ExecutionError) as caught:
            action()
        self.assertEqual(caught.exception.status, status)

    def test_three_arms_counts_budgets_and_payload_free_prepare(self):
        f = build_fixture()
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in f['payload_paths']:
                raise AssertionError('Preparation opened an input payload')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            card = api.prepare_card(ROOT, f['base_card_path'], f['support_plan_path'], f['stage0_result_path'], f['card_path'])
        self.assertEqual([a['id'] for a in card['proposal']['arms']], list(ARM_IDS))
        self.assertEqual([c['selection_rows'] for c in card['cases']], [16]*4 + [32]*4)
        self.assertEqual([c['original_selection_rows'] for c in card['cases']], [40]*8)
        self.assertEqual(card['proposal']['bp_proposal']['max_updates'], 64)
        self.assertEqual(card['proposal']['observed_proposal']['max_outer'], 12)
        self.assertEqual((card['limits']['fit_wall_seconds_per_arm'], card['limits']['total_wall_seconds']), (300, 2400))
        self.assertEqual(card['limits']['max_supports'], old.DEFAULT_LIMITS['max_supports'])
        self.assertEqual(card['stage0']['cuda']['fixture'], 'HANDWRITTEN_NO_CUDA_EXECUTED')
        self.assertEqual(api.load_card(ROOT, f['card_path']), card)

    def test_missing_release_before_payload_or_card(self):
        f = build_fixture()
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in f['payload_paths'] or path == ROOT / f['base_card_path']:
                raise AssertionError('Admission read inputs before release')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded), self.assertRaises(FileNotFoundError):
            api.validate_release(ROOT, f['card_path'], f['release_path'], backend_kind='constructed')

    def test_lease_type_compatibility_and_exclusive_claim(self):
        f = prepare_fixture()
        permit = f['permit']
        self.assertIsInstance(permit, old.ExecutionPermit)
        permit.require('cuda_interface').require('fit_predict_score')
        def claim():
            try:
                return api.acquire_lease(permit)
            except ExecutionError as exc:
                return exc.status
        with ThreadPoolExecutor(max_workers=2) as executor:
            values = list(executor.map(lambda _: claim(), range(2)))
        leases = [v for v in values if isinstance(v, dict)]
        self.assertEqual(len(leases), 1)
        self.assertIn('OUTPUT_ALREADY_CLAIMED', values)
        api.verify_lease(permit, leases[0])

    def test_source_and_card_tamper_rejected(self):
        f = prepare_fixture()
        (ROOT / f['source_path']).write_text('# changed invented dependency\n', encoding='utf-8')
        self.reject('SOURCE_MISMATCH', lambda: f['permit'].require('fit_predict_score'))
        g = prepare_fixture()
        g['permit'].card['limits']['fit_wall_seconds_per_arm'] = 301
        self.reject('CARD_ID_MISMATCH', lambda: g['permit'].require('fit_predict_score'))

    def test_fixture_and_actual_modes_cannot_cross(self):
        f = prepare_fixture()
        self.reject('BACKEND_MODE_MISMATCH', lambda: api.validate_release(
            ROOT, f['card_path'], f['release_path'], backend_kind='real'))
        g = build_fixture()
        self.reject('FIXTURE_SCOPE', lambda: api.prepare_card(ROOT, g['base_card_path'], g['support_plan_path'],
            g['stage0_result_path'], g['card_path'], output_relative=api.WORK_SCOPE + '/actual/forbidden'))

    def test_plan_or_stage0_tamper_rejected(self):
        f = build_fixture()
        plan = deepcopy(f['support_plan'])
        plan['cases'][0]['selected_indices'].reverse()
        altered = f['relative'] + '/altered_plan.json'
        write(ROOT / altered, plan)
        self.reject('SUPPORT_PLAN_MISMATCH', lambda: api.prepare_card(ROOT, f['base_card_path'], altered,
            f['stage0_result_path'], f['card_path']))
        g = prepare_fixture()
        receipt = ROOT / g['relative'] / 'stage0/cuda_interface/result.json'
        receipt.write_text('{}', encoding='utf-8')
        self.reject('STAGE0_REJECTED', lambda: g['permit'].require('fit_predict_score'))

    def test_new_schema_release_cardfile_binding_and_post_admission_pin(self):
        f = prepare_fixture()
        wrong = json.loads((ROOT / f['release_path']).read_text(encoding='utf-8'))
        wrong['schema'] = old.RELEASE_SCHEMA
        reference = f['relative'] + '/wrong_release.json'
        write(ROOT / reference, wrong)
        self.reject('RELEASE_REJECTED', lambda: api.validate_release(ROOT, f['card_path'], reference, backend_kind='constructed'))
        wrong['schema'], wrong['card_file_sha256'] = api.RELEASE_SCHEMA, '0'*64
        reference2 = f['relative'] + '/wrong_cardfile_release.json'
        write(ROOT / reference2, wrong)
        self.reject('RELEASE_REJECTED', lambda: api.validate_release(ROOT, f['card_path'], reference2, backend_kind='constructed'))
        with (ROOT / f['release_path']).open('a', encoding='utf-8') as stream:
            stream.write('\n')
        self.reject('PERMIT_TAMPER', lambda: f['permit'].require('fit_predict_score'))

    def test_historical_present_set_independence_and_micro_closure(self):
        f = prepare_fixture()
        added = ROOT / f['relative'] / 'new_micro_source.py'
        added.write_text('# unlisted later source does not alter old proof\n', encoding='utf-8')
        f['permit'].require('fit_predict_score')
        fake_root = ROOT / f['relative'] / 'handwritten_repository'
        source = fake_root / 'src/virtualst/he_st_native_micro_v002/new.py'
        source.parent.mkdir(parents=True)
        source.write_text('# invented source\n', encoding='utf-8')
        with patch.object(Path, 'open', side_effect=AssertionError('Enumeration opened a file')):
            refs = api._actual_source_refs(fake_root)
        self.assertIn(api.CHECKER, refs)
        self.assertIn(api.CONFIG, refs)
        self.assertIn('src/virtualst/he_st_native_micro_v002/new.py', refs)
        self.assertIn('src/virtualst/he_st_native_micro_v002/card.py', refs)
        self.assertIn(api.INTERFACES, refs)
        self.assertIn(api.PROTOCOL, refs)
        self.assertIn('src/virtualst/he_st_native_learner_v001/streaming.py', refs)
        self.assertIn('src/virtualst/he_st_native_solver_v001/solver.py', refs)


    def test_v002_method_policy_config_and_effective_closure(self):
        f = prepare_fixture()
        card = f['card']
        self.assertEqual(card['schema'], 'virtualst.native_micro_card.v002')
        self.assertEqual(card['method_id'], METHOD_ID)
        self.assertEqual(card['training_method_id'], METHOD_ID)
        self.assertEqual(card['proposal']['schema'], 'virtualst.native_micro_proposal.v002')
        self.assertEqual(card['proposal']['audit_reserve_seconds'], 10)
        self.assertEqual(card['proposal']['image_metric'], {'fusion': .001, 'late': .00001})
        self.assertEqual(card['policy_pin']['path'], f['policy_path'])
        self.assertEqual(card['config_pin']['path'], f['config_path'])
        self.assertIn(card['policy_pin'], card['source_pins'])
        self.assertIn(card['config_pin'], card['source_pins'])
        self.assertEqual(api.effective_source_pins(card), [_pin(ROOT, f['source_path'])])
        pinpaths = set(api._actual_source_refs(ROOT))
        actual = {'mode': 'actual', 'source_pins': [dict(path=p, bytes=0, sha256='0'*64) for p in sorted(pinpaths)]}
        effective = api.effective_source_pins(actual)
        self.assertTrue(api._EFFECTIVE_OLD.issubset({p['path'] for p in effective}))
        self.assertIn('src/virtualst/he_st_native_micro_v002/card.py', {p['path'] for p in effective})
        actual['source_pins'] = [p for p in actual['source_pins'] if not p['path'].endswith('he_st_native_learner_v001/training.py')]
        self.reject('TRAINING_SOURCE_CLOSURE', lambda: api.effective_source_pins(actual))

    def test_strict_config_and_all_inherited_settings(self):
        f = build_fixture()
        base = f['base_card']['proposal']
        proposal = api._proposal(base)
        for name in ('model_proposal', 'fit_objective_proposal', 'initialization', 'primary'):
            self.assertEqual(proposal[name], base[name])
        self.assertEqual(proposal['observed_proposal']['max_image_trials'], 8)
        altered = deepcopy(base)
        altered['observed_proposal']['max_image_trials'] = 9
        self.reject('PROPOSAL_MISMATCH', lambda: api._proposal(altered))
        altered = deepcopy(base)
        altered['bp_proposal']['fusion_lr'] = .01
        self.reject('PROPOSAL_MISMATCH', lambda: api._proposal(altered))
        config = json.loads((ROOT / f['config_path']).read_text(encoding='utf-8'))
        config['objective']['beta'] = .002
        (ROOT / f['config_path']).write_text(json.dumps(config), encoding='utf-8')
        self.reject('PROPOSAL_MISMATCH', lambda: api.prepare_card(ROOT, f['base_card_path'],
            f['support_plan_path'], f['stage0_result_path'], f['card_path']))

    def test_stage0_raw_base_and_saved_card_must_be_byteidentical(self):
        f = build_fixture()
        # Semantic JSON equality cannot excuse an unbound second raw card.
        with (ROOT / f['base_card_path']).open('a', encoding='utf-8') as stream:
            stream.write('\n')
        self.reject('STAGE0_REJECTED', lambda: api.prepare_card(ROOT, f['base_card_path'],
            f['support_plan_path'], f['stage0_result_path'], f['card_path']))

    def test_new_fixture_roots_only_and_two_stages_are_mandatory(self):
        for invalid in (api.WORK_SCOPE, 'work/research_hub_20261016/native_micro_verifier_v002',
                        'work/method_construction_20261016/he_st_native_micro_v001/card/fixture',
                        'work/research_hub_20261016/native_micro_verifier_v001/new'):
            self.reject('FIXTURE_SCOPE', lambda invalid=invalid: api._fixture_scope(invalid))
        api._fixture_scope('work/research_hub_20261016/native_micro_verifier_v002/literal')
        f = prepare_fixture()
        release = json.loads((ROOT / f['release_path']).read_text(encoding='utf-8'))
        release['allowed_stages'] = ['cuda_interface']
        reference = f['relative'] + '/one_stage_release.json'
        write(ROOT / reference, release)
        self.reject('STAGE_NOT_RELEASED', lambda: api.validate_release(ROOT, f['card_path'], reference,
            backend_kind='constructed'))

    def test_fixture_scoped_source_copies_are_admitted(self):
        f = prepare_fixture()
        card = deepcopy(f['card'])
        source_ref = f['relative'] + '/src/native_copy.py'
        (ROOT / source_ref).parent.mkdir()
        (ROOT / source_ref).write_text('# HANDWRITTEN copied source fixture\n', encoding='utf-8')
        card['source_pins'].append(_pin(ROOT, source_ref))
        card['source_pins'].sort(key=lambda p: p['path'])
        card['source_digest'] = digest(card['source_pins'])
        card.pop('card_id')
        card['card_id'] = digest(card)
        ref = f['relative'] + '/with_source_copy_card.json'
        write(ROOT / ref, card)
        self.assertEqual(len(api.effective_source_pins(api.load_card(ROOT, ref))), 2)


if __name__ == '__main__':
    unittest.main()
