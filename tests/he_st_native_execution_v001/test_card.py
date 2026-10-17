"""Handwritten work-scoped fixtures only; no actual prepare/model/data calls."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

from virtualst.he_st_native_execution_v001 import card as api
from virtualst.he_st_native_execution_v001.contracts import ARM_IDS, CASES, FIT_CASES, ExecutionError, digest


ROOT = Path(__file__).resolve().parents[2]
BASE = api.WORK_SCOPE + '/card/fixtures'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)


def proposal():
    return {
        'schema': 'handwritten.constructed.proposal',
        'data_roles': {'fitting': list(CASES[:4]), 'adaptive_scoring': list(CASES[4:])},
        'arms': [{'id': arm, 'arm': 'mil' if i < 3 else 'profile',
                  'adapt_late': i >= 2, 'token_retention': 'cls_broadcast' if i == 0 else 'patch'}
                 for i, arm in enumerate(ARM_IDS)],
        'primary': {'target_percent': 30, 'minimum_useful_percent_strictly_greater_than': 20,
                    'hard_case_win_requirement': None, 'strongest_internal_primary_veto': False},
    }


class CardTests(unittest.TestCase):
    def setUp(self):
        self.rel = BASE + '/' + uuid.uuid4().hex
        self.base = ROOT / self.rel
        self.base.mkdir(parents=True)
        self.proposal = self.rel + '/proposal.json'
        self.card_path = self.rel + '/card.json'
        self.release_path = self.rel + '/release.json'
        self.manifest_path = self.rel + '/fixture_manifest.json'
        self.source = self.rel + '/source.py'
        write(ROOT / self.proposal, proposal())
        (ROOT / self.source).write_text('# handwritten constructed source\n', encoding='utf-8')
        cases = []
        self.payloads = set()
        for case_id in CASES:
            row = {'case_id': case_id, 'role': 'fit' if case_id in FIT_CASES else 'score',
                   'source_key': 'constructed_' + case_id, 'window_side': 14,
                   'width': 28, 'height': 28, 'orientation': 1}
            for kind in ('image', 'selection', 'counts'):
                relative = self.rel + '/' + case_id + '/' + kind + '.bin'
                path = ROOT / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = ('HANDWRITTEN:' + case_id + ':' + kind).encode()
                path.write_bytes(raw)
                row[kind] = {'path': relative, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                self.payloads.add(path)
            cases.append(row)
        self.manifest = {'fixture_root': self.rel, 'cases': cases, 'panel': {'gene_ids': ['G1', 'G2']},
                         'assay': 'constructed native array', 'support': 'constructed selected native row'}

    def prepare(self, manifest=None, **kwargs):
        write(ROOT / self.manifest_path, self.manifest if manifest is None else manifest)
        return api.prepare_card(ROOT, self.proposal, self.card_path, mode='fixture',
                                fixture_manifest=self.manifest_path,
                                source_paths={'sources': [self.source]}, **kwargs)

    def release(self, card=None, **overrides):
        card = self.prepare() if card is None else card
        value = {'schema': api.RELEASE_SCHEMA, 'mode': 'fixture', 'backend_kind': 'constructed',
                 'card_id': card['card_id'], 'source_digest': card['source_digest'],
                 'card_file_sha256': hashlib.sha256((ROOT / self.card_path).read_bytes()).hexdigest(),
                 'allowed_stages': ['cuda_interface', 'fit_predict_score']}
        value.update(overrides)
        write(ROOT / self.release_path, value)
        return card

    def permit(self):
        self.release()
        return api.validate_release(ROOT, self.card_path, self.release_path,
                                    stage='fit_predict_score', backend_kind='constructed')

    def reject(self, status, action):
        with self.assertRaises(ExecutionError) as caught:
            action()
        self.assertEqual(caught.exception.status, status)

    def test_prepare_stat_only_and_normalized_exact_proposal(self):
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in self.payloads:
                raise AssertionError('Payload open during metadata preparation')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            card = self.prepare()
        self.assertEqual(card['proposal'], proposal())
        self.assertEqual(card['mode'], 'fixture')
        self.assertFalse(card['needs'])
        self.assertEqual([c['case_id'] for c in card['cases']], list(CASES))
        self.assertEqual(card['panel']['gene_ids'], ['G1', 'G2'])
        self.assertEqual(card['limits']['first_cuda_base_loads'], 2)
        self.assertEqual(card['limits']['first_cuda_biological_RNA_reads'], 0)
        self.assertEqual(api.load_card(ROOT, self.card_path), card)

    def test_release_roundtrip_both_stages_and_input_scope(self):
        permit = self.permit()
        self.assertIsInstance(permit.root, Path)
        self.assertEqual(permit.allowed_stages, api.STAGES)
        permit.require('cuda_interface').require('fit_predict_score')
        self.assertEqual(permit.input_path('A1', 'image'), ROOT / self.manifest['cases'][0]['image']['path'])
        self.assertEqual(permit.fixture_root, self.base)
        self.reject('STAGE_NOT_RELEASED', lambda: permit.require('made_up_stage'))
        self.reject('CASE_MISMATCH', lambda: permit.case('Q9'))
        self.reject('INPUT_KIND', lambda: permit.input_path('A1', 'weights'))

    def test_missing_release_refuses_before_payload_open(self):
        self.prepare()
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in self.payloads:
                raise AssertionError('Payload opened before release')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded), self.assertRaises(FileNotFoundError):
            api.validate_release(ROOT, self.card_path, self.release_path,
                                 stage='fit_predict_score', backend_kind='constructed')

    def test_wrong_card_file_source_and_backend_release(self):
        card = self.prepare()
        self.release(card, card_id='0' * 64)
        self.reject('RELEASE_REJECTED', lambda: api.validate_release(
            ROOT, self.card_path, self.release_path, stage='fit_predict_score', backend_kind='constructed'))
        self.reject('BACKEND_MODE_MISMATCH', lambda: api.validate_release(
            ROOT, self.card_path, self.release_path, stage='fit_predict_score', backend_kind='real'))

    def test_wrong_file_hash_release(self):
        self.release(card_file_sha256='0' * 64)
        self.reject('RELEASE_REJECTED', lambda: api.validate_release(
            ROOT, self.card_path, self.release_path, stage='fit_predict_score', backend_kind='constructed'))

    def test_wrong_source_digest_release(self):
        self.release(source_digest='0' * 64)
        self.reject('RELEASE_REJECTED', lambda: api.validate_release(
            ROOT, self.card_path, self.release_path, stage='fit_predict_score', backend_kind='constructed'))

    def test_source_tamper_and_no_payload_hash(self):
        self.release()
        (ROOT / self.source).write_text('# changed handwritten source\n', encoding='utf-8')
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in self.payloads:
                raise AssertionError('Payload hashed by source verification')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            self.reject('SOURCE_MISMATCH', lambda: api.validate_release(
                ROOT, self.card_path, self.release_path, stage='fit_predict_score', backend_kind='constructed'))

    def test_role_rejected_even_with_recomputed_card_identity(self):
        card = self.prepare()
        card['cases'][0]['role'] = 'score'
        card.pop('card_id')
        card['card_id'] = digest(card)
        altered = self.rel + '/altered_card.json'
        write(ROOT / altered, card)
        self.reject('ROLE_MISMATCH', lambda: api.load_card(ROOT, altered))

    def test_unknown_orientation_requires_bound_runtime_policy(self):
        self.manifest['cases'][1]['orientation'] = None
        card = self.prepare()
        self.assertFalse(card['needs'])
        self.release(card)
        permit = api.validate_release(ROOT, self.card_path, self.release_path,
                                      stage='fit_predict_score', backend_kind='constructed')
        self.assertIsNone(permit.case('B1')['orientation'])
        self.assertEqual(permit.card['orientation_policy'], api.ORIENTATION_POLICY)
        card.pop('orientation_policy')
        card.pop('card_id')
        card['card_id'] = digest(card)
        altered = self.rel + '/no_orientation_policy.json'
        write(ROOT / altered, card)
        self.reject('INVALID_ORIENTATION', lambda: api.load_card(ROOT, altered))

    def test_fixture_escape_input_output_and_source(self):
        altered = deepcopy(self.manifest)
        altered['cases'][0]['image']['path'] = 'work/some_existing_payload.jpg'
        self.reject('FIXTURE_SCOPE', lambda: self.prepare(altered))
        self.assertFalse((ROOT / self.card_path).exists())

    def test_fixture_output_escape(self):
        self.reject('FIXTURE_SCOPE', lambda: self.prepare(output_relative='work/other/output'))

    def test_paths_absolute_traversal_and_symlink(self):
        for bad in ('../outside', '/absolute', 'C:/absolute', 'x/../y', 'a\\b', 'x//y'):
            with self.subTest(bad=bad):
                self.reject('UNSAFE_PATH', lambda bad=bad: api._path(ROOT, bad))
        linked = self.base / 'linked'
        try:
            os.symlink(self.base, linked, target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        self.reject('UNSAFE_PATH', lambda: api._path(ROOT, self.rel + '/linked/proposal.json'))

    def test_atomic_single_lease_and_nonce_tamper(self):
        permit = self.permit()
        def claim():
            try:
                return api.acquire_lease(permit)
            except ExecutionError as exc:
                return exc.status
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: claim(), range(2)))
        leases = [r for r in results if isinstance(r, dict)]
        self.assertEqual(len(leases), 1)
        self.assertIn('OUTPUT_ALREADY_CLAIMED', results)
        lease = leases[0]
        output = api.verify_lease(permit, lease)
        self.assertTrue((output / 'lease.json').is_file())
        wrong = {**lease, 'nonce': '0' * 48}
        self.reject('LEASE_REJECTED', lambda: api.verify_lease(permit, wrong))

    def test_failed_lease_preserves_attempt_and_prevents_retry(self):
        permit = self.permit()
        with patch.object(api, 'json_write', side_effect=OSError('invented write failure')):
            with self.assertRaisesRegex(OSError, 'invented write failure'):
                api.acquire_lease(permit)
        self.assertTrue((self.base / 'output').is_dir())
        self.reject('OUTPUT_ALREADY_CLAIMED', lambda: api.acquire_lease(permit))

    def test_permit_post_admission_tamper(self):
        permit = self.permit()
        permit.card['cases'][0]['source_key'] = 'tampered'
        self.reject('CARD_ID_MISMATCH', lambda: permit.input_path('A1', 'image'))

    def test_release_only_one_stage_cannot_fit(self):
        self.release(allowed_stages=['cuda_interface'])
        permit = api.validate_release(ROOT, self.card_path, self.release_path,
                                      stage='cuda_interface', backend_kind='constructed')
        self.reject('STAGE_NOT_RELEASED', lambda: permit.input_path('A1', 'counts'))

    def test_limit_finiteness_exact_cuda_and_exclusive_card_write(self):
        self.reject('INVALID_LIMIT', lambda: self.prepare(limits={'max_image_pixels': float('inf')}))
        self.assertFalse((ROOT / self.card_path).exists())
        # The first attempted preparation has its own immutable metadata file.
        self.manifest_path = self.rel + '/second_manifest.json'
        self.reject('INVALID_LIMIT', lambda: self.prepare(limits={'first_cuda_optimizer_updates': 1}))
        self.manifest_path = self.rel + '/third_manifest.json'
        self.prepare()
        self.manifest_path = self.rel + '/fourth_manifest.json'
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_constructed_metadata_extraction_stat_only(self):
        manifest = {'fixture_root': self.rel}
        write(ROOT / self.manifest_path, manifest)
        geometry, inventory, headers = [], [], []
        for i, case in enumerate(self.manifest['cases']):
            geometry.append({'section': case['case_id'], 'source_identities': {'he_image': case['image']}})
            inventory.append({'section': case['case_id'], 'source_group': case['source_key'],
                              'features': {'crop_side_pixels': 14}, 'selection': case['selection'], 'counts': case['counts']})
            headers.append({'section': case['case_id'], 'image': {'width': 28, 'height': 28, 'EXIF_orientation': 1}})
        objects = {'geometry': {'sections': geometry}, 'count_contract': {'observed_inventory': inventory,
                   'proposed_adapter': {'assay': 'constructed', 'support': 'native'}},
                   'headers': {'schema_checks': headers}, 'b1_header': {'image': {'width': 28, 'height': 28, 'orientation': 1}},
                   'panel': {'gene_ids': ['G1', 'G2']}}
        paths = {}
        for key, value in objects.items():
            paths[key] = self.rel + '/' + key + '.json'
            write(ROOT / paths[key], value)
        paths['protocol'] = self.rel + '/protocol.md'
        paths['sources'] = [self.source]
        original = Path.open
        def guarded(path, *args, **kwargs):
            if path in self.payloads:
                raise AssertionError('Metadata extractor opened payload')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            card = api.prepare_card(ROOT, self.proposal, self.card_path, mode='fixture',
                                    fixture_manifest=self.manifest_path, source_paths=paths)
        self.assertEqual(card['cases'], self.manifest['cases'])
        self.assertEqual(card['panel']['gene_ids'], ['G1', 'G2'])
        self.assertFalse(card['needs'])

    def test_source_closure_enumeration_uses_only_handwritten_files(self):
        fake_root = self.base / 'handwritten_repository'
        source = fake_root / 'src/virtualst/he_st_native_execution_v001/new_source.py'
        source.parent.mkdir(parents=True)
        source.write_text('# deliberately handwritten\n', encoding='utf-8')
        runtime_metadata = fake_root / 'data/runtime/b13_pkgs/timm-1.0.30.dist-info/METADATA'
        runtime_metadata.parent.mkdir(parents=True)
        runtime_metadata.write_text('Name: constructed timm\n', encoding='utf-8')
        with patch.object(Path, 'open', side_effect=AssertionError('Enumeration must not open payload/source')):
            references = api._actual_source_refs(fake_root)
        self.assertIn('src/virtualst/he_st_native_execution_v001/new_source.py', references)
        self.assertIn('src/frozen_kaiko_encoder.py', references)
        self.assertIn('src/stnet_input.py', references)
        self.assertIn('data/runtime/b13_pkgs/timm-1.0.30.dist-info/METADATA', references)
        self.assertFalse(any(p.endswith('.pth') for p in references))


if __name__ == '__main__':
    unittest.main()
