"""New-release guards using an eight-case invented disk fixture only.

Opaque H/selection payloads exercise byte commitments here; the adapter owner's
separate tests replace them with actual-format invented arrays before decoding.
"""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import release


def rewrite_config(path, data):
    path.write_bytes(release._encoded(data))
    return sha256(path.read_bytes()).hexdigest()


def make_fixture(root):
    """Return (config_path, digest, mutable metadata) for all eight fixed cases.

    Callers may replace invented payloads and their byte pins before verifying.
    No actual release, card, payload, old lease or numerical loader is used.
    """
    root = Path(root).absolute()
    if not root.is_relative_to(release.WORK_ROOT.absolute()) or root == release.WORK_ROOT.absolute():
        raise ValueError('Invented fixture must stay inside the new adapter work prefix')
    root.mkdir(parents=True, exist_ok=True)
    cases = {}
    for case_id in release.ALL_CASE_IDS:
        folder = root / 'inputs' / case_id; folder.mkdir(parents=True)
        feature = folder / 'H.npz'; feature.write_bytes(('INVENTED_FULL768_H:' + case_id).encode())
        selection = folder / 'selection.tsv'; selection.write_bytes(b'x\ty\tpixel_x\tpixel_y\n0\t0\t10\t20\n1\t0\t11\t20\n')
        features = release.file_pin(feature, root=root)
        features.update(n_support=2, width=768)
        counts = None
        if case_id != 'A1':
            count = folder / 'counts.tsv.gz'
            import gzip
            count.write_bytes(gzip.compress(('spot\t' + '\t'.join(release.SIX_GENE_IDS)
                + '\n0x0\t1\t2\t3\t4\t5\t6\n1x0\t2\t3\t4\t5\t6\t7\n').encode(), mtime=0))
            counts = release.file_pin(count, root=root)
            counts.update(header_columns=7, ordered_gene_ids_sha256=sha256(
                ('\n'.join(release.SIX_GENE_IDS) + '\n').encode()).hexdigest())
        cases[case_id] = {'section': case_id, 'source_group': release.CASE_SOURCE_GROUPS[case_id],
            'role': release.CASE_ROLES[case_id], 'features': features,
            'selection': release.file_pin(selection, root=root), 'counts': counts,
            'coverage': {'support_ids': ['0x0', '1x0'], 'gene_ids': [g for g in release.SIX_GENE_IDS
                if not (case_id == 'A1' and g == 'CD3E')]},
            'image_producer_identity': 'invented-full768-H-producer'}
    options = release._plain(release.DEFAULT_OPTIONS); options['max_steps'] = 2
    data = {'schema': release.SCHEMA, 'execution_kind': 'constructed_fixture',
        'genes': list(release.SIX_GENE_IDS), 'gene_pairs': release._plain(release.GENE_PAIRS),
        'query': release._plain(release.FIXED_QUERY), 'cases': cases, 'arms': list(release.ARMS),
        'options': options, 'source_pins': [release.file_pin(release.REPOSITORY / p)
            for p in release.required_source_paths()], 'output_dir': 'new_run', 'resource_card': None,
        'protocol': None, 'population_provenance': None}
    path = root / 'constructed_config.json'
    return path, rewrite_config(path, data), data


def barrier_payloads(capability):
    output = capability.output_dir
    scaler = output / 'models' / 'shared_scaler.json'; scaler.parent.mkdir(parents=True)
    scaler.write_bytes(b'{"evidence":"invented fit-only scaler"}\n')
    models, predictions = {}, {}
    for arm in release.ARMS:
        model = output / 'models' / (arm + '.json')
        model.write_bytes(release._encoded({'arm': arm, 'evidence_kind': 'constructed'}))
        models[arm] = [release.file_pin(model, root=output), release.file_pin(scaler, root=output)]
        predictions[arm] = {}
        for case in release.HELD_CASE_IDS:
            prediction = output / 'predictions' / arm / (case + '.json')
            prediction.parent.mkdir(parents=True, exist_ok=True)
            prediction.write_bytes(release._encoded({'case': case, 'arm': arm, 'H_only': True,
                'constructed_T': [0.], 'constructed_p': [.5]}))
            predictions[arm][case] = [release.file_pin(prediction, root=output)]
    geometry = {case: sha256(('invented-native-geometry:' + case).encode()).hexdigest()
                for case in release.HELD_CASE_IDS}
    return models, predictions, geometry


class ArrangementReleaseChecks(unittest.TestCase):
    def setUp(self):
        release.FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='release-', dir=release.FIXTURE_ROOT)
        self.root = Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(release.FIXTURE_ROOT.resolve()))
        self.path, self.sha, self.data = make_fixture(self.root)

    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to(release.FIXTURE_ROOT.resolve()))
        self.temp.cleanup()

    def verify(self, data=None):
        digest = self.sha if data is None else rewrite_config(self.path, data)
        return release.verify_release(self.path, digest, fixture_root=self.root)

    def active(self):
        cap = self.verify()
        self.assertEqual(cap.claim_output(), cap.output_dir)
        self.assertIs(cap.begin_invocation(), cap)
        self.assertIs(cap.assert_active(), cap)
        return cap

    def test_stdlib_only_import_in_fresh_interpreter(self):
        command = [sys.executable, '-X', 'utf8', '-c',
            'import sys; from virtualst.method_construction_20261016.h_only_arrangement_adapter_v001 import release; '
            'assert "numpy" not in sys.modules and "torch" not in sys.modules']
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_full_eight_case_metadata_exact_pins_and_readonly_capability(self):
        cap = self.verify()
        self.assertEqual(tuple(cap.cases), tuple(sorted(release.ALL_CASE_IDS)))
        self.assertEqual(len(cap.input_pins), 23)
        self.assertEqual(cap.evidence_kind, 'constructed'); self.assertTrue(cap.is_fixture)
        self.assertIsNone(cap.resource_card); self.assertIsNone(cap.runtime_limits)
        self.assertEqual(cap.options['max_steps'], 2)
        self.assertEqual(tuple(cap.configuration['gene_pairs']), release.GENE_PAIRS)
        self.assertIsNone(cap.cases['A1']['counts'])
        self.assertEqual(cap.cases['B1']['features']['width'], 768)
        with self.assertRaises(TypeError):
            cap.configuration['genes'] = ()
        with self.assertRaises(FrozenInstanceError):
            cap.output_dir = self.root / 'other'
        with self.assertRaises(TypeError):
            release.VerifiedArrangementRelease(object())

    def test_unclaimed_then_one_new_invocation_and_no_old_lease_reuse(self):
        cap = self.verify()
        with self.assertRaises(RuntimeError):
            cap.assert_active()
        with self.assertRaises(RuntimeError):
            cap.begin_invocation()
        # A premature begin does not claim or start an invocation.
        cap.claim_output(); cap.begin_invocation()
        for operation in (cap.claim_output, cap.begin_invocation):
            with self.assertRaises(RuntimeError):
                operation()
        with self.assertRaises(FileExistsError):
            self.verify()
        cap.assert_active()

    def test_two_preverified_capabilities_cannot_share_output_or_claim_retry(self):
        first, second = self.verify(), self.verify()
        self.assertNotEqual(first.identity, second.identity)
        first.claim_output()
        with self.assertRaises(FileExistsError):
            second.claim_output()
        with self.assertRaises(RuntimeError):
            second.claim_output()

    def test_every_model_and_all_sixteen_held_predictions_required_before_gate(self):
        cap = self.active()
        with self.assertRaises(RuntimeError):
            cap.assert_prediction_barrier()
        models, predictions, geometry = barrier_payloads(cap)
        missing = deepcopy(predictions); del missing['field']['H1']
        with self.assertRaises(ValueError):
            cap.publish_prediction_barrier(models, missing, geometry)
        missing_models = deepcopy(models); del missing_models['ppml_mean']
        with self.assertRaises(ValueError):
            cap.publish_prediction_barrier(missing_models, predictions, geometry)
        self.assertFalse((cap.output_dir / 'global_prediction_barrier.json').exists())
        gate = cap.publish_prediction_barrier(models, predictions, geometry)
        self.assertIsInstance(gate, release.GlobalPredictionBarrier)
        self.assertIs(cap.assert_prediction_barrier(gate), gate)
        self.assertEqual(gate.release_identity, cap.identity)
        self.assertEqual(len(gate.prediction_pins), 4)
        with self.assertRaises(RuntimeError):
            cap.publish_prediction_barrier(models, predictions, geometry)

    def test_gate_from_another_capability_and_forged_gate_are_rejected(self):
        cap = self.active()
        gate = cap.publish_prediction_barrier(*barrier_payloads(cap))
        with self.assertRaises(ValueError):
            cap.assert_prediction_barrier(object())
        other = self.root / 'other_fixture'
        path, digest, _ = make_fixture(other)
        foreign = release.verify_release(path, digest, fixture_root=other)
        foreign.claim_output(); foreign.begin_invocation()
        foreign_gate = foreign.publish_prediction_barrier(*barrier_payloads(foreign))
        with self.assertRaises(ValueError):
            cap.assert_prediction_barrier(foreign_gate)
        self.assertIs(cap.assert_prediction_barrier(gate), gate)
        with self.assertRaises(TypeError):
            release.GlobalPredictionBarrier(object())

    def test_tampered_prediction_model_or_persisted_barrier_closes_count_gate(self):
        cap = self.active()
        models, predictions, geometry = barrier_payloads(cap)
        gate = cap.publish_prediction_barrier(models, predictions, geometry)
        for record in (predictions['field']['E1'][0], models['mean_only'][0],
                       release.file_pin(gate.path, root=cap.output_dir)):
            path = cap.output_dir / record['path']; original = path.read_bytes()
            path.write_bytes(original + b'bad')
            with self.assertRaises(ValueError):
                cap.assert_prediction_barrier(gate)
            path.write_bytes(original)
            cap.assert_prediction_barrier(gate)

    def test_current_input_config_and_lease_pins_are_rechecked_at_use(self):
        cap = self.active()
        for path in (self.root / self.data['cases']['E1']['counts']['path'],
                     self.path, cap.output_dir / 'arrangement_release_lease.json',
                     cap.output_dir / 'arrangement_invocation_started.json'):
            original = path.read_bytes(); path.write_bytes(original + b'bad')
            with self.assertRaises(ValueError):
                cap.assert_active()
            path.write_bytes(original); cap.assert_active()

    def test_duplicate_or_escaping_prediction_paths_and_missing_geometry_rejected(self):
        cap = self.active(); models, predictions, geometry = barrier_payloads(cap)
        repeated = deepcopy(predictions); repeated['field']['F1'] = repeated['field']['E1']
        with self.assertRaises(ValueError):
            cap.publish_prediction_barrier(models, repeated, geometry)
        escaping = deepcopy(predictions); escaping['field']['E1'][0]['path'] = '../outside.json'
        with self.assertRaises(ValueError):
            cap.publish_prediction_barrier(models, escaping, geometry)
        with self.assertRaises(ValueError):
            cap.publish_prediction_barrier(models, predictions, {k: v for k, v in geometry.items() if k != 'H1'})
        # One actual shared scaler is legitimate, but each model still has an exclusive payload.
        gate = cap.publish_prediction_barrier(models, predictions, geometry)
        self.assertIs(cap.assert_prediction_barrier(gate), gate)

    def test_schema_roles_genes_all_pairs_full_H_and_source_closure_are_strict(self):
        mutations = []
        for key, value in (('schema', 'old_release'), ('genes', list(reversed(release.SIX_GENE_IDS))),
                           ('gene_pairs', self.data['gene_pairs'][:-1]), ('arms', self.data['arms'][:-1])):
            data = deepcopy(self.data); data[key] = value; mutations.append(data)
        data = deepcopy(self.data); data['cases']['E1']['role'] = 'fitting'; mutations.append(data)
        data = deepcopy(self.data); data['cases']['A1']['counts'] = data['cases']['B1']['counts']; mutations.append(data)
        data = deepcopy(self.data); data['cases']['B1']['features']['width'] = 8; mutations.append(data)
        data = deepcopy(self.data); data['options']['max_steps'] = 101; mutations.append(data)
        data = deepcopy(self.data); data['source_pins'] = data['source_pins'][:-1]; mutations.append(data)
        for data in mutations:
            with self.assertRaises(ValueError):
                self.verify(data)

    def test_actual_default_rejected_and_fixture_cannot_claim_actual_via_callback(self):
        data = deepcopy(self.data); data['execution_kind'] = 'actual_scientific'
        digest = rewrite_config(self.path, data)
        with self.assertRaises(PermissionError):
            release.verify_release(self.path, digest)
        callback = mock.Mock(return_value=True)
        with self.assertRaises(ValueError):
            release.verify_release(self.path, digest, fixture_root=self.root, authorize_actual=callback)
        callback.assert_not_called()
        self.assertFalse((self.root / 'new_run').exists())

    def test_protocol_population_fields_are_explicit_null_in_constructed_release(self):
        cap = self.verify()
        self.assertIsNone(cap.configuration['protocol'])
        self.assertIsNone(cap.configuration['population_provenance'])
        self.assertEqual(release.SCREEN['weighting'],
            'source_equal_original_available_ROI_equal_declared_quartet_equal')
        for key in ('protocol', 'population_provenance'):
            omitted = deepcopy(self.data); del omitted[key]
            with self.assertRaises(ValueError):
                self.verify(omitted)
            populated = deepcopy(self.data); populated[key] = {'invented': 'not an actual release'}
            with self.assertRaises(ValueError):
                self.verify(populated)

    def test_configuration_commitment_covers_protocol_and_original_population_pins(self):
        original = release.configuration_binding(self.data)
        protocol = release.file_pin(release.REPOSITORY / release.PROTOCOL_PATH)
        self.assertEqual(protocol['sha256'], release.PROTOCOL_SHA256)
        changed = deepcopy(self.data); changed['protocol'] = deepcopy(protocol)
        self.assertNotEqual(release.configuration_binding(changed), original)
        changed['protocol']['sha256'] = '1' * 64
        self.assertNotEqual(release.configuration_binding(changed), release.configuration_binding(
            {**self.data, 'protocol': protocol}))
        changed = deepcopy(self.data)
        changed['population_provenance'] = {'original_config': {'path': 'opaque-original.json',
            'bytes': 1, 'sha256': release.ORIGINAL_CONFIG_SHA256}, 'case_plan_metadata': [
                {'path': 'opaque-case-plan.json', 'bytes': 1, 'sha256': '2' * 64}]}
        first = release.configuration_binding(changed)
        self.assertNotEqual(first, original)
        changed['population_provenance']['case_plan_metadata'][0]['sha256'] = '3' * 64
        self.assertNotEqual(release.configuration_binding(changed), first)

    def test_bad_digest_duplicate_json_and_path_aliases_are_rejected(self):
        with self.assertRaises(ValueError):
            release.verify_release(self.path, '0' * 64, fixture_root=self.root)
        data = deepcopy(self.data); data['output_dir'] = '../old_run'
        with self.assertRaises(ValueError):
            self.verify(data)
        data = deepcopy(self.data); data['cases']['B1']['selection']['path'] = 'inputs/B1/../B1/selection.tsv'
        with self.assertRaises(ValueError):
            self.verify(data)
        blob = b'{"schema":1,"schema":2}'
        self.path.write_bytes(blob)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            release.verify_release(self.path, sha256(blob).hexdigest(), fixture_root=self.root)

    def test_link_reparse_guard_and_immutable_barrier_binding(self):
        cap = self.active()
        gate = cap.publish_prediction_barrier(*barrier_payloads(cap))
        object.__setattr__(gate, 'release_identity', 'forged')
        with self.assertRaises(ValueError):
            cap.assert_prediction_barrier(gate)
        fake = mock.Mock(st_mode=0o100644, st_file_attributes=0x400)
        with mock.patch.object(Path, 'lstat', return_value=fake):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                release._no_links(self.root / 'input', self.root)


if __name__ == '__main__':
    unittest.main()
