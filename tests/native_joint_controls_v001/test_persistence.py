"""Own control archive contracts on invented no-optimization CPU fixtures.

These source tests are executed only by ROOT after every source writer stops.
Actual fitted same/fresh-process new-H integration is owned by ROOT test_fit.py.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from control_fixture import backbone_factory, make_control_predictor
from virtualst.native_joint_controls_v001 import persistence
from virtualst.native_joint_controls_v001.contracts import canonical, source_pins
from virtualst.native_joint_controls_v001.controls import (
    NativeExplanationPredictor, dictionary_identity_from_state,
    dictionary_state_spec, predictor_identity_from_state, predictor_state_spec,
)
from virtualst.native_joint_controls_v001.persistence import load_h_only, save_h_only
from virtualst.native_joint_operator_v001.model import canonical_flags_check


KINDS = ('joint_regression', 'fixed_extra_read')


def _sha(raw):
    return sha256(raw).hexdigest()


def _seal(directory, metadata):
    metadata['dictionary_architecture_sha256'] = _sha(canonical(metadata['dictionary_architecture']))
    metadata['predictor_architecture_sha256'] = _sha(canonical(metadata['predictor_architecture']))
    metadata['identity'] = _sha(canonical({key: value for key, value in metadata.items() if key != 'identity'}))
    (directory / 'metadata.json').write_bytes(canonical(metadata))


class ControlPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='native_control_persistence_')
        cls.root = Path(cls.temporary.name)
        cls.models, cls.artifacts, cls.metadata = {}, {}, {}
        for kind in KINDS:
            cls.models[kind] = make_control_predictor(kind)
            cls.artifacts[kind] = cls.root / kind
            cls.metadata[kind] = save_h_only(cls.models[kind], cls.artifacts[kind],
                ancestry={'kind': 'invented_no_optimization_control'})

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _copy(self, name, kind='joint_regression'):
        destination = self.root / name
        shutil.copytree(self.artifacts[kind], destination)
        return destination, deepcopy(self.metadata[kind])

    def _reject_before_factory(self, directory):
        calls = []
        def forbidden(reference):
            calls.append(reference)
            raise AssertionError('Invalid own control state reached backbone factory')
        with self.assertRaises(ValueError):
            load_h_only(directory, backbone_factory=forbidden)
        self.assertEqual(calls, [])

    def _array(self, name, kind='joint_regression'):
        with zipfile.ZipFile(self.artifacts[kind] / 'state.npz') as archive:
            return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)

    def _write_members(self, directory, metadata, members, compression=zipfile.ZIP_STORED):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w', compression=compression, allowZip64=False) as archive:
            for name, raw in members:
                archive.writestr(name, raw)
        payload = stream.getvalue()
        (directory / 'state.npz').write_bytes(payload)
        metadata['archive'].update(bytes=len(payload), sha256=_sha(payload))
        _seal(directory, metadata)

    def _replace_array(self, directory, metadata, name, value):
        stream = io.BytesIO()
        np.lib.format.write_array(stream, value, version=(1, 0), allow_pickle=False)
        replacement = stream.getvalue()
        with zipfile.ZipFile(directory / 'state.npz') as archive:
            members = [(row.filename, replacement if row.filename == name else archive.read(row))
                       for row in archive.infolist()]
        metadata['arrays'][name].update(bytes=len(replacement), sha256=_sha(replacement),
            data_sha256=_sha(value.tobytes(order='C')))
        self._write_members(directory, metadata, members)

    def test_plain_exact_own_schema_source_closure_and_kind_specific_inventory(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                model, metadata, directory = self.models[kind], self.metadata[kind], self.artifacts[kind]
                dictionary = metadata['dictionary_architecture']
                predictor = metadata['predictor_architecture']
                self.assertEqual(metadata['schema'], 'virtualst.native_joint_controls.h_only.v001')
                self.assertEqual(dictionary['schema'], 'virtualst.native_joint_controls.dictionary.v001')
                self.assertEqual({path.name for path in directory.iterdir()}, {'metadata.json', 'state.npz'})
                self.assertEqual(metadata['source_pins'], source_pins())
                self.assertEqual(dictionary['source_pins'], metadata['source_pins'])
                self.assertEqual(predictor['source_pins'], metadata['source_pins'])
                self.assertEqual(dictionary['operator_ids'], [kind])
                self.assertNotEqual(dictionary['operator_ids'], dictionary['training_patient_ids'])
                self.assertIsNone(model.dictionary.base_model._compiled_state)
                expected = persistence._expected(dictionary, predictor)
                auxiliary = 'beta' if kind == 'joint_regression' else 'fixed_codes'
                self.assertEqual({name for name in expected if name.startswith('dictionary.')},
                                 {'dictionary.' + auxiliary + '.npy'})
                self.assertEqual(set(metadata['arrays']), set(expected))
                self.assertTrue(any(name.startswith('head.context_probe.') for name in expected))
                self.assertFalse(any(name.startswith(('compiled.', 'moments.', 'scenario.', 'optimizer.'))
                                     for name in expected))
                with zipfile.ZipFile(directory / 'state.npz') as archive:
                    self.assertEqual(set(archive.namelist()), set(expected))
                    self.assertTrue(all(row.compress_type == zipfile.ZIP_STORED for row in archive.infolist()))
        repository = Path(__file__).resolve().parents[2]
        for name, record in self.metadata[KINDS[0]]['source_pins'].items():
            raw = (repository / name).read_bytes()
            self.assertEqual(record, dict(bytes=len(raw), sha256=_sha(raw)))

    def test_pure_specs_and_actual_arrays_bind_dictionary_basis_and_coefficients(self):
        for invalid in (None, [], {}, {'kind': 'joint_regression'}):
            with self.subTest(invalid_dictionary_type=type(invalid).__name__):
                with self.assertRaises(ValueError):
                    persistence._expected(invalid, self.metadata[KINDS[0]]['predictor_architecture'])
        for kind in KINDS:
            with self.subTest(kind=kind):
                _, metadata, arrays, state = persistence._preflight(self.artifacts[kind])
                preprocessing, auxiliary, basis, coefficients = state
                dictionary = metadata['dictionary_architecture']
                predictor = metadata['predictor_architecture']
                name = 'beta' if kind == 'joint_regression' else 'fixed_codes'
                self.assertEqual(dictionary_state_spec(dictionary),
                    {name: dict(shape=list(auxiliary.shape), dtype='float64')})
                self.assertEqual(set(predictor_state_spec(predictor)),
                    {'coefficients', 'basis.mean', 'basis.scale', 'basis.anchors'})
                self.assertEqual(dictionary_identity_from_state(dictionary, auxiliary), metadata['dictionary_identity'])
                self.assertEqual(predictor_identity_from_state(predictor, basis, coefficients),
                                 metadata['prediction_identity'])
                self.assertEqual(preprocessing.identity, metadata['preprocessing']['identity'])
                self.assertEqual(set(arrays), set(metadata['arrays']))
                if kind == 'fixed_extra_read':
                    self.assertEqual(predictor['provenance']['mode'], 'FULL_F_FIXED_EXTRA_READ')
                    self.assertEqual(basis.K, 1)
                    self.assertEqual(basis.metadata['requested_anchors'], 1)
                    np.testing.assert_array_equal(basis.mean, np.zeros(basis.dimension))
                    np.testing.assert_array_equal(basis.scale, np.ones(basis.dimension))
                    np.testing.assert_array_equal(coefficients, np.ones_like(coefficients))
                    self.assertEqual(predictor['provenance']['C_patient_ids'], [])
                    self.assertEqual(dictionary['provenance']['fitting_population'], 'F')

    def test_selected_image_and_head_restore_preserves_frozen_versions_bytes_and_canonical_flags(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                held = {}
                def factory(reference):
                    self.assertEqual(reference,
                        self.metadata[kind]['dictionary_architecture']['base_architecture']['encoder']['base_reference'])
                    backbone = backbone_factory(reference)
                    held['backbone'] = backbone
                    held['frozen'] = {name: (id(value), value._version, value.detach().clone())
                        for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers())
                        if not persistence.NativeImageEncoder._selected(name)}
                    return backbone
                # Any whole-base rewrite would invalidate the frozen prefix recipe.
                with patch.object(persistence.NativeJointOperatorModel, 'load_state_dict',
                                  side_effect=AssertionError('Whole-base state rewrite forbidden')):
                    restored, metadata = load_h_only(self.artifacts[kind], backbone_factory=factory)
                self.assertIs(type(restored), NativeExplanationPredictor)
                self.assertEqual(metadata, self.metadata[kind])
                self.assertEqual(restored.architecture(), self.models[kind].architecture())
                self.assertEqual(restored.prediction_identity(), self.models[kind].prediction_identity())
                base = restored.dictionary.base_model
                self.assertIsNone(base._compiled_state)
                canonical_flags_check(base)
                self.assertEqual({name: value.requires_grad for name, value in base.named_parameters()},
                    {name: value.requires_grad for name, value in self.models[kind].dictionary.base_model.named_parameters()})
                for name, value in list(held['backbone'].named_parameters()) + list(held['backbone'].named_buffers()):
                    if name not in held['frozen']:
                        continue
                    original_id, original_version, original_bytes = held['frozen'][name]
                    self.assertEqual((id(value), value._version), (original_id, original_version))
                    self.assertTrue(torch.equal(value, original_bytes))
                for name, value in base.state_dict().items():
                    if not name.startswith('encoder.'):
                        np.testing.assert_array_equal(value.cpu().numpy(), self._array('head.' + name + '.npy', kind))
                for name, value in base.encoder.selected_state_dict().items():
                    np.testing.assert_array_equal(value.numpy(), self._array('image.' + name + '.npy', kind))
                payload = restored.dictionary.payload
                payload[...] += 100
                coefficients = restored.coefficients
                coefficients[...] = 0
                basis_mean = restored.basis.mean
                basis_mean[...] += 100
                self.assertEqual(restored.prediction_identity(), metadata['prediction_identity'])

    def test_resealed_own_schema_axes_ancestry_and_source_corruption_reject_before_factory(self):
        cases = ('schema', 'dictionary_extra', 'predictor_extra', 'fake_compiled', 'kind', 'operator_patient',
                 'gene_order', 'B_ancestry', 'panel', 'B_image', 'basis_dimension', 'basis_dictionary',
                 'base_identity', 'source', 'auxiliary_dtype', 'array_extra', 'forbidden_payload')
        for case in cases:
            with self.subTest(case=case):
                directory, metadata = self._copy('bad_' + case)
                dictionary, predictor = metadata['dictionary_architecture'], metadata['predictor_architecture']
                if case == 'schema':
                    metadata['schema'] = 'virtualst.native_joint_operator.h_only.v001'
                elif case == 'dictionary_extra':
                    dictionary['unrecognized'] = True
                elif case == 'predictor_extra':
                    predictor['unrecognized'] = True
                elif case == 'fake_compiled':
                    metadata['compiled'] = {'operator_ids': ['joint_native_contrast']}
                elif case == 'kind':
                    metadata['kind'] = 'fixed_extra_read'
                elif case == 'operator_patient':
                    dictionary['operator_ids'] = dictionary['training_patient_ids']
                elif case == 'gene_order':
                    dictionary['gene_ids'].reverse()
                elif case == 'B_ancestry':
                    predictor['provenance']['B_patient_ids'].reverse()
                elif case == 'panel':
                    predictor['provenance']['panel_gene_ids'][0] = 'unknown_panel_gene'
                elif case == 'B_image':
                    predictor['basis']['metadata']['B_images'][0]['image_sha256']['local_views'] = '0' * 64
                elif case == 'basis_dimension':
                    predictor['basis']['dimension'] += 1
                elif case == 'basis_dictionary':
                    predictor['basis']['metadata']['dictionary_identity'] = '0' * 64
                elif case == 'base_identity':
                    metadata['base_prediction_identity'] = '0' * 64
                elif case == 'source':
                    path = next(iter(metadata['source_pins']))
                    metadata['source_pins'][path]['sha256'] = '0' * 64
                elif case == 'auxiliary_dtype':
                    metadata['arrays']['dictionary.beta.npy']['dtype'] = 'float32'
                elif case == 'array_extra':
                    metadata['arrays']['calibration.gram.npy'] = deepcopy(metadata['arrays']['coefficients.npy'])
                else:
                    metadata['ancestry'] = {'nested': {'targets': [[1.]]}}
                _seal(directory, metadata)
                self._reject_before_factory(directory)
        directory, metadata = self._copy('fixed_noncanonical_K1', 'fixed_extra_read')
        metadata['predictor_architecture']['basis']['metadata']['requested_anchors'] = 2
        _seal(directory, metadata)
        self._reject_before_factory(directory)

    def test_resealed_plain_arrays_remain_bound_to_full_prediction_identity_before_factory(self):
        for kind in KINDS:
            auxiliary = 'dictionary.beta.npy' if kind == 'joint_regression' else 'dictionary.fixed_codes.npy'
            names = ('coefficients.npy', 'basis.mean.npy', 'basis.scale.npy', 'basis.anchors.npy',
                     auxiliary, 'head.context_probe.weight.npy')
            for index, name in enumerate(names):
                with self.subTest(kind=kind, array=name):
                    directory, metadata = self._copy('array_' + kind + str(index), kind)
                    value = self._array(name, kind)
                    value.flat[0] += .0001
                    self._replace_array(directory, metadata, name, value)
                    self._reject_before_factory(directory)

    def test_archive_dtype_shape_nonfinite_compression_and_extra_member_reject_before_factory(self):
        for case in ('dtype', 'shape', 'nonfinite', 'compressed', 'extra_member', 'trailing_bytes'):
            with self.subTest(case=case):
                directory, metadata = self._copy('archive_' + case)
                if case in ('dtype', 'shape', 'nonfinite'):
                    name = 'dictionary.beta.npy'
                    value = self._array(name)
                    if case == 'dtype':
                        value = value.astype(np.float32)
                    elif case == 'shape':
                        value = value.reshape(-1)
                    else:
                        value.flat[0] = np.nan
                    self._replace_array(directory, metadata, name, value)
                else:
                    with zipfile.ZipFile(directory / 'state.npz') as archive:
                        members = [(row.filename, archive.read(row)) for row in archive.infolist()]
                    if case == 'extra_member':
                        members.append(('targets.npy', members[0][1]))
                    self._write_members(directory, metadata, members,
                        zipfile.ZIP_DEFLATED if case == 'compressed' else zipfile.ZIP_STORED)
                    if case == 'trailing_bytes':
                        payload = (directory / 'state.npz').read_bytes() + b'undeclared_tail'
                        (directory / 'state.npz').write_bytes(payload)
                        metadata['archive'].update(bytes=len(payload), sha256=_sha(payload))
                        _seal(directory, metadata)
                self._reject_before_factory(directory)

    def test_bounded_json_duplicate_nonfinite_and_unlisted_file_reject_before_factory(self):
        for case, raw in (('duplicate', b'{"schema":1,"schema":2}'),
                          ('nonfinite', b'{"schema":NaN}'), ('invalid_utf8', b'\xff')):
            with self.subTest(case=case):
                directory, _ = self._copy('json_' + case)
                (directory / 'metadata.json').write_bytes(raw)
                self._reject_before_factory(directory)
        directory, _ = self._copy('unlisted_file')
        (directory / 'failure.json').write_bytes(b'{}')
        self._reject_before_factory(directory)

    def test_exact_type_forbidden_metadata_and_existing_destination_do_not_write_new_artifact(self):
        with self.assertRaises(TypeError):
            save_h_only(self.models[KINDS[0]].dictionary, self.root / 'wrong_type')
        for index, key in enumerate(('raw_counts', 'images', 'operator_gram', 'beta', 'local_v', 'scenario_bank', 'optimizer')):
            destination = self.root / ('payload_' + str(index))
            with self.assertRaises(ValueError):
                save_h_only(self.models[KINDS[0]], destination, ancestry={'nested': {key: [[1.]]}})
            self.assertFalse(destination.exists())
        for kind in KINDS:
            with self.assertRaises(FileExistsError):
                save_h_only(self.models[kind], self.artifacts[kind])

    def test_partial_io_and_postwrite_deadline_leave_failure_receipt_and_unloadable_directory(self):
        destination = self.root / 'partial_io'
        original_open = Path.open
        def broken(path, *args, **kwargs):
            if path.name == 'metadata.json' and args and args[0] == 'xb':
                raise OSError('Invented metadata write failure')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', new=broken):
            with self.assertRaises(OSError):
                save_h_only(self.models[KINDS[0]], destination)
        self.assertFalse(json.loads((destination / 'failure.json').read_bytes())['complete_predictor'])
        self.assertTrue((destination / 'state.npz').is_file())
        self._reject_before_factory(destination)
        destination = self.root / 'partial_deadline'
        original_check = persistence.deadline_check
        def expired_after_state(deadline):
            if (destination / 'state.npz').exists():
                raise TimeoutError('Invented postwrite deadline')
            original_check(deadline)
        with patch.object(persistence, 'deadline_check', side_effect=expired_after_state):
            with self.assertRaises(TimeoutError):
                save_h_only(self.models[KINDS[1]], destination)
        receipt = json.loads((destination / 'failure.json').read_bytes())
        self.assertEqual(receipt['error_type'], 'TimeoutError')
        self.assertFalse(receipt['complete_predictor'])
        self._reject_before_factory(destination)

    def test_expired_preparation_and_changed_source_never_export_complete_predictor(self):
        destination = self.root / 'already_expired'
        with self.assertRaises(TimeoutError):
            save_h_only(self.models[KINDS[0]], destination, deadline=0.)
        self.assertFalse(destination.exists())
        with patch.object(persistence, 'source_pins', return_value={}):
            with self.assertRaises(ValueError):
                save_h_only(self.models[KINDS[0]], self.root / 'changed_source')
        self.assertFalse((self.root / 'changed_source').exists())


if __name__ == '__main__':
    unittest.main()
