"""Handwritten saved artifacts only; no runner/backend or learning trajectory."""
import copy
import ast
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import unittest
import uuid
import zipfile

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
SPEC = importlib.util.spec_from_file_location('native_saved_verifier',
    REPO / 'tools/research_hub_20261016/verify_native_execution_v001.py')
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)
from virtualst import he_st_native_scoring_v001 as scoring


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(v.canonical(value))


class Fixture:
    def __init__(self):
        self.root = v.FIXTURE_ROOT / 'primitive_fixtures' / ('run_' + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.out = self.root / 'saved'
        self.out.mkdir()
        panel = {'gene_ids': ['literal-gene-a', 'literal-gene-b'],
                 'metadata_pin': {'path': 'never_open_panel.json', 'bytes': 1, 'sha256': 'a' * 64}}
        panel['identity'] = v.digest(panel)
        self.card = dict(schema='virtualst.native_execution_card.v001', mode='fixture', panel=panel,
            cases=[dict(case_id=case, role='fit' if case in v.FIT_CASES else 'score',
                        source_key='constructed-source-' + case, width=4, height=4, window_side=2,
                        orientation=1, **{kind: dict(path='never_open_inputs/' + case + '/' + kind,
                            bytes=1, sha256='b' * 64) for kind in ('image', 'selection', 'counts')})
                   for case in v.FIT_CASES + v.SCORE_CASES],
            limits=dict(v.DEFAULT_LIMITS), host={'kind': 'handwritten'}, needs=[],
            proposal={'arms': [dict(id=arm, arm='profile' if 'profile' in arm else 'mil',
                    adapt_late=arm.startswith('adapted'),
                    token_retention='cls_broadcast' if arm == v.ARM_IDS[0] else 'patch') for arm in v.ARM_IDS]},
            source_pins=[{'path': 'handwritten_source.py', 'bytes': 1, 'sha256': 'c' * 64}],
            output_relative=self.out.relative_to(REPO).as_posix(),
            fixture_root=self.root.relative_to(REPO).as_posix())
        self.card['source_digest'] = v.digest(self.card['source_pins'])
        self.card['card_id'] = v.digest(self.card)
        self.expected = self.root / 'expected_card.json'
        write_json(self.expected, self.card)
        self.card_ref = self.json('card.json', self.card, 'card')
        self.models, self.predictions, self.truths, self.scores = {}, {}, {}, {}
        self.events = []
        self.event('STARTED', card_id=self.card['card_id'], mode='fixture')
        self.cuda = {'status': 'PASS', 'mode': 'constructed', 'model_loads': 0,
                     'optimizer_updates': 0, 'biological_RNA_reads': 0}
        self.event('CUDA_PASSED', details=self.cuda)
        for arm in v.ARM_IDS:
            state = dict(schema='virtualst.native_execution_stub_model.v001',
                kind='handwritten_constructed_state', card_id=self.card['card_id'], arm_id=arm,
                values=[0.25, 0.5, 1.0], optimizer_updates=0)
            state_ref = self.json('deployment/' + arm + '/literal_state.json', state)
            model = self.ancestry('model', arm=arm)
            model.update(fitting_case_ids=list(v.FIT_CASES), status='MAX_STEPS', state_valid=True,
                         optimization_limited=True, artifact_files=[state_ref], details={'constructed': True})
            self.models[arm] = self.json('models/' + arm + '/manifest.json', model, 'model', arm_id=arm)
            self.event('MODEL_SEALED', arm_id=arm, status='MAX_STEPS')
        self.means = {case: {} for case in v.SCORE_CASES}
        for arm_index, arm in enumerate(v.ARM_IDS):
            for case in v.SCORE_CASES:
                mean = np.array([[0.0, 1.5], [2.0, 3.0]], dtype=np.float64) + arm_index / 8
                self.means[case][arm] = mean
                data = self.arrays('predictions/' + case + '/' + arm + '.npz', {'mean': mean})
                data.update(shape=[2, 2], dtype='float64')
                pred = self.ancestry('prediction', case=case, arm=arm)
                pred.update(self.metadata(case), data=data, cost={'constructed': True})
                self.predictions.setdefault(case, {})[arm] = self.json(
                    'predictions/' + case + '/' + arm + '.json', pred, 'prediction', case_id=case, arm_id=arm)
                self.event('PREDICTION_SEALED', case_id=case, arm_id=arm)
        gate_refs = [self.models[arm] for arm in v.ARM_IDS]
        gate_refs += [self.predictions[case][arm] for case in v.SCORE_CASES for arm in v.ARM_IDS]
        self.seal = dict(schema='virtualst.native_execution_seal.v001', card_id=self.card['card_id'],
            source_digest=self.card['source_digest'], panel_identity=self.card['panel']['identity'],
            card=self.card_ref, models=self.models, predictions=self.predictions,
            gate_identity=v.digest(gate_refs), held_counts_opened=False)
        self.seal_ref = self.json('seal.json', self.seal, 'seal')
        self.event('ALL_PREDICTIONS_SEALED', seal_sha256=self.seal_ref['sha256'])
        score_rows = []
        for case in v.SCORE_CASES:
            self.event('HELD_COUNTS_OPENED', case_id=case)
            Y = np.array([[0.0, 2.0], [3.0, np.nan]], dtype=np.float64)
            M = np.array([[True, True], [True, False]], dtype=np.bool_)
            data = self.arrays('truth/' + case + '.npz', {'Y': Y, 'M': M})
            data.update(shape=[2, 2], dtypes={'Y': 'float64', 'M': 'bool'})
            truth = self.ancestry('truth', case=case)
            truth.update(self.metadata(case), data=data,
                source_count_ref=next(c['counts'] for c in self.card['cases'] if c['case_id'] == case))
            self.truths[case] = self.json('truth/' + case + '.json', truth, 'truth', case_id=case)
            self.event('TRUTH_SEALED', case_id=case)
            metadata = self.metadata(case)
            score = scoring.score_case(case, Y, M, self.means[case], support_ids=metadata['support_ids'],
                gene_ids=metadata['gene_ids'], source_key=metadata['source_key'], expected_arms=v.ARM_IDS,
                neighbor_pairs=metadata['neighbor_pairs'])
            self.scores[case] = self.json('scores/' + case + '.json', score, 'score', case_id=case)
            score_rows.append(score)
            self.event('SCORED', case_id=case)
        aggregate = scoring.aggregate_scores(score_rows, candidate_arm=v.CANDIDATE_ARM,
            primary_arm=v.PRIMARY_ARM, expected_case_ids=v.SCORE_CASES, expected_arms=v.ARM_IDS)
        self.aggregate_ref = self.json('aggregate.json', aggregate, 'aggregate')
        self.event('COMPLETE', status='PASS')
        self.result = dict(schema='virtualst.native_execution_result.v001', status='PASS',
            card_id=self.card['card_id'], mode='fixture', card=self.card_ref, cuda=self.cuda,
            source_digest=self.card['source_digest'], panel_identity=self.card['panel']['identity'],
            seal=self.seal_ref, models=self.models, predictions=self.predictions, truths=self.truths,
            case_scores=self.scores, aggregate=self.aggregate_ref)
        self.save_events()

    def ancestry(self, kind, case=None, arm=None):
        out = dict(schema='virtualst.native_' + kind + '_artifact.v001', card_id=self.card['card_id'],
                   source_digest=self.card['source_digest'], panel_identity=self.card['panel']['identity'])
        if case is not None:
            out['case_id'] = case
        if arm is not None:
            out['arm_id'] = arm
        return out

    def metadata(self, case):
        row = next(c for c in self.card['cases'] if c['case_id'] == case)
        genes, supports = self.card['panel']['gene_ids'], ['literal-support-1', 'literal-support-2']
        return dict(source_key=row['source_key'], support_ids=supports, gene_ids=genes,
            input_identity=v.digest(dict(card_id=self.card['card_id'], case=row,
                    panel_identity=self.card['panel']['identity'], gene_ids=genes)),
            image_identity=v.digest(['literal-image', case]), geometry_identity=v.digest(['literal-geometry', case]),
            order_identity=v.digest([case, row['source_key'], supports, genes]), neighbor_pairs=[[0, 1]])

    def pin(self, path, kind=None, **identity):
        raw = path.read_bytes()
        ref = dict(path=path.relative_to(self.out).as_posix(), bytes=len(raw),
                   sha256=v.hashlib.sha256(raw).hexdigest())
        if kind is not None:
            ref.update(kind=kind, card_id=self.card['card_id'], **identity)
        return ref

    def json(self, relative, value, kind=None, **identity):
        path = self.out / relative
        write_json(path, value)
        return self.pin(path, kind, **identity)

    def arrays(self, relative, values):
        path = self.out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as stream:
            np.savez(stream, **values)
        return self.pin(path)

    def event(self, stage, **fields):
        self.events.append(dict(stage=stage, elapsed_seconds=len(self.events) / 100., **fields))

    def save_events(self):
        path = self.out / 'events.jsonl'
        path.write_bytes(b''.join(v.canonical(dict(index=i, **row)) + b'\n'
                                 for i, row in enumerate(self.events)))
        self.result['events'] = self.pin(path, 'events')
        self.result['costs'] = dict(counts={'constructed': 1}, events=self.events,
                                    elapsed_seconds=self.events[-1]['elapsed_seconds'] + .01)
        self.save_result()

    def save_result(self):
        write_json(self.out / 'finalresult.json', self.result)

    def verify(self):
        return v.verify_run(self.out, expected_card=self.expected, mode='constructed_fixture')

    def change_ref_json(self, ref, mutate):
        path = self.out / ref['path']
        value = v.read_json(path)
        mutate(value)
        write_json(path, value)
        updated = self.pin(path)
        ref.update(updated)
        return value

    def reseal(self):
        refs = [self.models[arm] for arm in v.ARM_IDS]
        refs += [self.predictions[case][arm] for case in v.SCORE_CASES for arm in v.ARM_IDS]
        self.seal['gate_identity'] = v.digest(refs)
        write_json(self.out / 'seal.json', self.seal)
        self.seal_ref.update(self.pin(self.out / 'seal.json'))
        for row in self.events:
            if row['stage'] == 'ALL_PREDICTIONS_SEALED':
                row['seal_sha256'] = self.seal_ref['sha256']
        self.save_events()


class SavedVerifierTests(unittest.TestCase):
    def test_complete_handwritten_saved_artifacts_and_missing_values(self):
        fixture = Fixture()
        report = fixture.verify()
        self.assertEqual((report['model_count'], report['prediction_count'], report['truth_count']), (5, 20, 4))
        self.assertEqual(report['original_inputs_opened'], 0)
        self.assertEqual(report['evidence_kind'], 'constructed_saved_artifact_consistency')

    def test_default_actual_rejects_constructed_before_numeric_import(self):
        fixture = Fixture()
        with self.assertRaisesRegex(ValueError, 'card schema/mode'):
            v.verify_run(fixture.out, expected_card=fixture.expected)

    def test_fixture_scope_and_independent_card_required(self):
        fixture = Fixture()
        with self.assertRaisesRegex(ValueError, 'outside owned work'):
            v.verify_run(REPO, expected_card=fixture.expected, mode='constructed_fixture')
        altered = copy.deepcopy(fixture.card)
        altered['panel']['gene_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'card canonical digest'):
            v.verify_run(fixture.out, expected_card=altered, mode='constructed_fixture')

    def test_prediction_file_tamper_rejected(self):
        fixture = Fixture()
        path = fixture.out / fixture.predictions['E1'][v.ARM_IDS[0]]['path']
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + b' ')
        with self.assertRaisesRegex(ValueError, 'tampering/hash'):
            fixture.verify()

    def test_safe_paths_duplicate_roles_and_duplicate_json_keys(self):
        fixture = Fixture()
        store = v.SavedStore(fixture.out, v.DEFAULT_LIMITS)
        for path in ('../x', '/x', 'x\\y', 'x:y', './card.json', 'x//y', 'card.json ', 'x\x00y'):
            with self.subTest(path=repr(path)), self.assertRaises((ValueError, OSError)):
                store.path(path)
        store.pin(fixture.card_ref, 'first')
        with self.assertRaisesRegex(ValueError, 'distinct roles'):
            store.pin(fixture.card_ref, 'second')
        duplicate = fixture.root / 'duplicate.json'
        duplicate.write_bytes(b'{"x":1,"x":2}')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            v.read_json(duplicate)

    def test_event_barrier_repeated_held_and_time_tampering(self):
        for mutation in ('early', 'repeat', 'time'):
            with self.subTest(mutation=mutation):
                fixture = Fixture()
                if mutation == 'early':
                    index = next(i for i, row in enumerate(fixture.events) if row['stage'] == 'HELD_COUNTS_OPENED')
                    fixture.events.insert(2, fixture.events.pop(index))
                elif mutation == 'repeat':
                    fixture.events.insert(-1, dict(stage='HELD_COUNTS_OPENED', case_id='E1', elapsed_seconds=.395))
                else:
                    fixture.events[3]['elapsed_seconds'] = -1
                fixture.save_events()
                with self.assertRaises(ValueError):
                    fixture.verify()

    def test_prediction_identity_mismatch_after_repin(self):
        fixture = Fixture()
        ref = fixture.predictions['E1'][v.ARM_IDS[0]]
        fixture.change_ref_json(ref, lambda row: row.update(image_identity='d' * 64))
        fixture.reseal()
        with self.assertRaisesRegex(ValueError, 'cross-arm H-only identity'):
            fixture.verify()

    def test_score_and_primary_tampering_rejected_after_repin(self):
        for kind in ('case', 'aggregate'):
            with self.subTest(kind=kind):
                fixture = Fixture()
                if kind == 'case':
                    ref = fixture.scores['E1']
                    fixture.change_ref_json(ref, lambda row: row['arms'][v.ARM_IDS[0]].update(mse=0.0))
                else:
                    fixture.change_ref_json(fixture.aggregate_ref, lambda row: row['primary'].update(status='TAMPERED_STATUS'))
                fixture.save_result()
                with self.assertRaisesRegex(ValueError, 'recomputation'):
                    fixture.verify()

    def test_missing_arm_and_failure_cannot_produce_partial_primary(self):
        fixture = Fixture()
        del fixture.result['models'][v.ARM_IDS[-1]]
        fixture.save_result()
        with self.assertRaisesRegex(ValueError, 'five model'):
            fixture.verify()
        fixture = Fixture()
        write_json(fixture.out / 'failure.json', {'status': 'PRESERVED_FAILURE'})
        with self.assertRaisesRegex(ValueError, 'failed/partial'):
            fixture.verify()
        fixture = Fixture()
        fixture.result['source_digest'] = 'd' * 64
        fixture.save_result()
        with self.assertRaisesRegex(ValueError, 'source/panel ancestry'):
            fixture.verify()

    def test_npz_object_duplicate_compressed_and_oversized_headers_before_load(self):
        root = v.FIXTURE_ROOT / 'primitive_archives' / uuid.uuid4().hex
        root.mkdir(parents=True)
        buffer = io.BytesIO()
        np.save(buffer, np.array([[1.]], dtype=np.float64), allow_pickle=False)
        good = buffer.getvalue()
        variants = {}
        buffer = io.BytesIO()
        np.save(buffer, np.array([[object()]], dtype=object), allow_pickle=True)
        variants['object'] = (zipfile.ZIP_STORED, [buffer.getvalue()])
        variants['duplicate'] = (zipfile.ZIP_STORED, [good, good])
        variants['compressed'] = (zipfile.ZIP_DEFLATED, [good])
        header = repr({'descr': '<f8', 'fortran_order': False, 'shape': (2**31, 2**31)}).encode() + b'\n'
        variants['oversized'] = (zipfile.ZIP_STORED, [b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header])
        for label, (compression, members) in variants.items():
            path = root / (label + '.npz')
            with zipfile.ZipFile(path, 'w', compression=compression) as archive:
                for raw in members:
                    archive.writestr('mean.npy', raw)
            with self.subTest(label=label), self.assertRaises(ValueError):
                v.inspect_npz(path, {'mean.npy': ([1, 1], 'float64')}, 1024)

    def test_h_only_model_namespace_and_member_pins_without_model_loading(self):
        fixture = Fixture()
        arm = v.ARM_IDS[0]
        directory = fixture.out / 'selected_literal_primitive'
        directory.mkdir()
        names = {'head.D': np.ones((2, 2), dtype=np.float64),
                 'encoder.backbone.blocks.11.literal': np.ones(1, dtype=np.float32),
                 'encoder.backbone.norm.literal': np.ones(1, dtype=np.float32),
                 'encoder.fusion.literal': np.ones(1, dtype=np.float32)}
        entries = []
        with zipfile.ZipFile(directory / 'state.npz', 'w', compression=zipfile.ZIP_STORED) as archive:
            for index, (name, array) in enumerate(names.items()):
                stream = io.BytesIO()
                np.save(stream, array, allow_pickle=False)
                raw = stream.getvalue()
                member = f'tensor_{index:03d}.npy'
                archive.writestr(member, raw)
                entries.append(dict(name=name, member=member, shape=list(array.shape), dtype=array.dtype.name,
                                    npy_bytes=len(raw), sha256=v.hashlib.sha256(raw).hexdigest()))
        pin = fixture.pin(directory / 'state.npz')
        base, transform = {'path': 'unopened-base-reference'}, {'literal_transform': True}
        source = {module: 'e' * 64 for module in v.SELECTED_SOURCE_MODULES}
        card = copy.deepcopy(fixture.card)
        card['proposal']['model_proposal'] = {'K': 1, 'hidden': 1, 'seed': 1}
        card['source_pins'] = [dict(path='src/' + module.replace('.', '/') + '.py', bytes=1, sha256=sha)
                               for module, sha in source.items()]
        metadata = dict(schema='virtualst.native_learner.h_only.v001', architecture=dict(
            schema='virtualst.native_learner.model.v001', arm='mil', gene_ids=card['panel']['gene_ids'],
            K=1, seed=1, feature_width=2, head_dtype='float64', head_device='cpu',
            encoder=dict(base_reference=base, transform=transform, adapt_late=False,
                token_retention='cls_broadcast', execution_kind='cuda_image_path', image_device='cuda:0',
                hidden=1, seed=1)),
            base_reference=base, transform=transform, source_identity=dict(
                protocol='global_native_selected_image_cpu64_head_v001', sha256_by_module=source),
            frozen_base_sha256='f' * 64, backbone_identity={'constructed_fake': False},
            gene_panel_sha256=v.digest(card['panel']['gene_ids']),
            fit_ancestry=dict(config_sha256=card['card_id'], fit_id=arm, run_id=card['card_id'],
                method_id='native_execution_v001', evidence_kind='adaptive_engineering', seed=1,
                source_ids=[c['source_key'] for c in card['cases'] if c['case_id'] in v.FIT_CASES]),
            deployment_inputs=['RGB_uint8', 'NEW_ImageBagGeometry'],
            archive=dict(file='state.npz', bytes=pin['bytes'], sha256=pin['sha256'], tensors=entries))
        store = v.SavedStore(fixture.out, v.DEFAULT_LIMITS)
        v._selected_model(store, card, arm, metadata, pin, mode='constructed_fixture')
        metadata['archive']['tensors'][1]['name'] = 'encoder.backbone.blocks.0.full_base'
        with self.assertRaisesRegex(ValueError, 'unselected/full-base'):
            v._selected_model(store, card, arm, metadata, pin, mode='constructed_fixture')

    def test_file_caps_before_read_and_import_has_no_numerical_dependency(self):
        fixture = Fixture()
        limits = dict(v.DEFAULT_LIMITS, max_output_bytes=1)
        with self.assertRaisesRegex(ValueError, 'output exceeds'):
            v.SavedStore(fixture.out, limits)
        self.assertNotIn('numpy', v.__dict__)
        self.assertNotIn('torch', v.__dict__)

    def test_actual_event_primitives_allow_diagnostics_and_duration_counts(self):
        fixture = Fixture()
        fixture.events.insert(1, dict(stage='RUNTIME_INITIALIZED', elapsed_seconds=0))
        index = next(i for i, row in enumerate(fixture.events) if row['stage'] == 'MODEL_SEALED')
        fixture.events.insert(index, dict(stage='FIT_STEP', step=1, status='COMPLETE_UPDATE',
            accepted_head=True, accepted_image=True, elapsed_seconds=0))
        for case in v.SCORE_CASES:
            index = next(i for i, row in enumerate(fixture.events)
                         if row['stage'] == 'HELD_COUNTS_OPENED' and row['case_id'] == case)
            fixture.events.insert(index, dict(stage='counts_loaded', case_id=case, purpose='score', elapsed_seconds=0))
        for index, row in enumerate(fixture.events):
            row['elapsed_seconds'] = index / 100.
        fixture.save_events()
        fixture.result['costs']['counts']['checkpoint_export_seconds'] = .125
        store = v.SavedStore(fixture.out, v.DEFAULT_LIMITS)
        self.assertEqual(len(v._events(store, fixture.result, fixture.card, 'actual')), len(fixture.events))
        overflow = fixture.root / 'nonfinite.json'
        overflow.write_bytes(b'{"value":1e400}')
        with self.assertRaisesRegex(ValueError, 'nonfinite JSON'):
            v.read_json(overflow)
        read_index = next(i for i, row in enumerate(fixture.events)
                          if row['stage'] == 'counts_loaded' and row['case_id'] == 'E1')
        moved = fixture.events.pop(read_index)
        score_index = next(i for i, row in enumerate(fixture.events)
                           if row['stage'] == 'SCORED' and row.get('case_id') == 'E1')
        fixture.events.insert(score_index + 1, moved)
        for index, row in enumerate(fixture.events):
            row['elapsed_seconds'] = index / 100.
        fixture.save_events()
        with self.assertRaisesRegex(ValueError, 'case intake interval'):
            v._events(v.SavedStore(fixture.out, v.DEFAULT_LIMITS), fixture.result, fixture.card, 'actual')

    def test_base_transform_metadata_matches_readonly_source_without_import(self):
        # Evaluate the accepted transform's literal return tree only.  Never
        # import its Torch-dependent module or run its image operations.
        tree = ast.parse((REPO / 'src/virtualst/he_st_native_learner_v001/render.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'transform_metadata')
        expression = next(n.value for n in function.body if isinstance(n, ast.Return))
        for index, key in enumerate(expression.keys):
            if isinstance(key, ast.Constant) and key.value == 'backend_version':
                expression.values[index] = ast.Constant(value='literal-runtime-version')
        transform = ast.literal_eval(expression)
        card = dict(resource_refs=[dict(kind='weight', path='unopened/weight.pth', bytes=1, sha256='a' * 64),
                                   dict(kind='license', path='unopened/LICENSE', bytes=1, sha256='b' * 64)],
            runtime_expected=dict(runtime_path='unopened/runtime', timm='literal',
                                  torch='literal-runtime-version', constructor={'literal': True}),
            source_pins=[dict(path='unopened/runtime/timm/models/vision_transformer.py', bytes=1, sha256='c' * 64)])
        base = dict(schema='virtualst.he_st_tokens.base_reference.v001', weight_path='unopened/weight.pth',
            weight_sha256='a' * 64, weight_bytes=1, license_path='unopened/LICENSE', license_sha256='b' * 64,
            runtime_path='unopened/runtime', timm_version='literal', vision_transformer_sha256='c' * 64,
            constructor={'literal': True})
        metadata = dict(base_reference=base, transform=transform)
        v._actual_base_transform(metadata, card)
        metadata['base_reference']['weight_sha256'] = 'd' * 64
        with self.assertRaisesRegex(ValueError, 'declared base reference'):
            v._actual_base_transform(metadata, card)
        metadata['base_reference']['weight_sha256'] = 'a' * 64
        metadata['transform']['normalization'] = 'tampered'
        with self.assertRaisesRegex(ValueError, 'deployment transform'):
            v._actual_base_transform(metadata, card)


if __name__ == '__main__':
    unittest.main()
