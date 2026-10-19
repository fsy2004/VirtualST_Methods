"""Own direct/bundle contracts on genuine invented no-neural-fit leaf state.

ROOT alone executes after all writers stop. Actual five-arm fitted RGB workflow
and saved-only scoring integration are separate ROOT-owned contracts.
"""
from copy import deepcopy
from hashlib import sha256
import gc
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref
import zipfile

import numpy as np
import torch

from paradigm_fixture import make_handles, make_batch, backbone_factory, INPUT_RECIPE
from virtualst.native_paradigm_v001 import deployment
from virtualst.native_paradigm_v001.contracts import ARM_IDS, canonical, identity
from virtualst.native_paradigm_v001.deployment import (
    FullFDirectPredictor, FittedArmHandle, predictor_handle, direct_state_spec,
    save_h_only_bundle, preflight_h_only_bundle, load_h_only_bundle,
    save_full_f_direct_h_only, load_full_f_direct_h_only, preflight_full_f_direct_h_only,
    HOnlyBundleWriter, load_h_only_arm,
)


def _sha(raw): return sha256(raw).hexdigest()


def _seal(directory, manifest):
    for row in manifest['arms']:
        for name in ('metadata.json', 'state.npz'):
            raw = (directory / 'arms' / row['arm_id'] / name).read_bytes()
            row['files'][name] = dict(bytes=len(raw), sha256=_sha(raw))
    manifest['identity'] = identity({k: v for k, v in manifest.items() if k != 'identity'})
    (directory / 'manifest.json').write_bytes(canonical(manifest))


def _seal_direct(path, metadata):
    metadata['direct_architecture_sha256'] = identity(metadata['direct_architecture'])
    metadata['identity'] = identity({k: v for k, v in metadata.items() if k != 'identity'})
    (path / 'metadata.json').write_bytes(canonical(metadata))


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='native_paradigm_deployment_')
        cls.root = Path(cls.temporary.name); cls.bundle = cls.root / 'complete'
        cls.handles = tuple(make_handles())
        cls.study = cls.handles[0].provenance['study_identity']
        cls.manifest = save_h_only_bundle(cls.handles, cls.bundle,
            study_identity=cls.study, input_recipe=INPUT_RECIPE)
        cls.direct = cls.bundle / 'arms' / 'full_F_direct'

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def _copy(self, name):
        directory = self.root / name; shutil.copytree(self.bundle, directory)
        return directory, deepcopy(self.manifest)

    def _reject(self, directory):
        calls = []
        def forbidden(reference):
            calls.append(reference); raise AssertionError('Invalid bundle reached factory')
        with self.assertRaises(ValueError): load_h_only_bundle(directory, backbone_factory=forbidden)
        self.assertEqual(calls, [])

    def test_genuine_full_F_direct_empty_state_own_schema_and_pure_array_inventory(self):
        _, metadata, arrays, state = preflight_full_f_direct_h_only(self.direct)
        arch = metadata['direct_architecture']; compiled = state[1]
        self.assertEqual(metadata['schema'], deployment.DIRECT_SCHEMA)
        self.assertEqual(arch['provenance']['mode'], 'FULL_F_DIRECT')
        self.assertGreaterEqual(len(arch['provenance']['F_patient_ids']), 3)
        self.assertEqual(compiled.operator_ids, ())
        self.assertEqual(tuple(compiled.codes.shape), (0, len(arch['gene_ids']), compiled.codes.shape[2]))
        self.assertEqual(tuple(compiled.available.shape), (0, len(arch['gene_ids'])))
        self.assertEqual(compiled.codes.numel(), 0)
        self.assertEqual(set(arrays), set(direct_state_spec(arch)))
        self.assertFalse(any(name.startswith(('basis.', 'coefficients', 'dictionary.', 'optimizer.')) for name in arrays))
        self.assertEqual(identity(metadata['ancestry']), arch['provenance']['fit_ancestry_identity'])
        self.assertEqual(metadata['ancestry'], self.handles[-1].provenance['fit_ancestry'])
        with zipfile.ZipFile(self.direct / 'state.npz') as archive:
            self.assertTrue(all(row.compress_type == zipfile.ZIP_STORED for row in archive.infolist()))
            self.assertGreater(len(archive.read('compiled.codes.npy')), 0)

    def test_direct_selected_only_restore_preserves_frozen_parameter_buffer_versions_and_flags(self):
        held = {}
        def factory(reference):
            backbone = backbone_factory(reference); held['backbone'] = backbone
            held['frozen'] = {name: (id(value), value._version, value.detach().clone())
                for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers())
                if not deployment.NativeImageEncoder._selected(name)}
            return backbone
        with patch.object(deployment.NativeJointOperatorModel, 'load_state_dict',
                          side_effect=AssertionError('Whole-base rewrite forbidden')):
            restored, metadata = load_full_f_direct_h_only(self.direct, backbone_factory=factory)
        self.assertIs(type(restored), FullFDirectPredictor)
        self.assertEqual(restored.architecture(), self.handles[-1].predictor.architecture())
        self.assertEqual(restored.prediction_identity(), metadata['prediction_identity'])
        for name, value in list(held['backbone'].named_parameters()) + list(held['backbone'].named_buffers()):
            if name in held['frozen']:
                original_id, version, original_value = held['frozen'][name]
                self.assertEqual((id(value), value._version), (original_id, version))
                self.assertTrue(torch.equal(value, original_value))
        deployment.canonical_flags_check(restored.base_model)
        self.assertEqual({name: p.requires_grad for name, p in restored.base_model.named_parameters()},
            {name: p.requires_grad for name, p in self.handles[-1].predictor.base_model.named_parameters()})
        batch = make_batch(case_id='deployment_direct_H', patient_id='unseen_direct', n=2, offset=.27)
        genes = tuple(reversed(restored.gene_ids))
        np.testing.assert_array_equal(restored.predict_mean(batch, gene_ids=genes).numpy(),
            self.handles[-1].predictor.predict_mean(batch, gene_ids=genes).numpy())

    def test_complete_bundle_load_has_five_ordered_owned_CPU64_common_panel_handles(self):
        prepared = preflight_h_only_bundle(self.bundle)
        manifest = prepared.manifest; manifest['panel_gene_ids'].reverse()
        self.assertEqual(prepared.manifest, self.manifest)
        calls = []
        def factory(reference): calls.append(reference); return backbone_factory(reference)
        restored = load_h_only_bundle(self.bundle, backbone_factory=factory)
        self.assertEqual(tuple(handle.arm_id for handle in restored), ARM_IDS)
        self.assertEqual(len(calls), 5)
        batch = make_batch(case_id='deployment_bundle_H', patient_id='unseen_bundle', n=2, offset=.31)
        genes = tuple(reversed(self.manifest['panel_gene_ids']))
        for old, new in zip(self.handles, restored):
            with self.subTest(arm=new.arm_id):
                self.assertIs(type(new), FittedArmHandle)
                self.assertEqual(new.architecture(), old.architecture())
                value = new.predict_mean(batch, gene_ids=genes)
                self.assertEqual((value.dtype, value.device.type), (torch.float64, 'cpu'))
                np.testing.assert_array_equal(value.numpy(), old.predict_mean(batch, gene_ids=genes).numpy())
                with self.assertRaises(TypeError): new.predict_mean(object())

    def test_resealed_outer_recipe_panel_source_and_family_corruption_reject_before_any_factory(self):
        for case in ('order', 'panel', 'source', 'family', 'recipe', 'study', 'training_ancestry'):
            with self.subTest(case=case):
                directory, manifest = self._copy('outer_' + case)
                if case == 'order': manifest['arms'].reverse()
                elif case == 'panel': manifest['panel_gene_ids'].reverse()
                elif case == 'source':
                    path = next(iter(manifest['source_pins'])); manifest['source_pins'][path]['sha256'] = '0' * 64
                elif case == 'family': manifest['arms'][-1]['family'] = 'jco_query'
                elif case == 'recipe': manifest['input_recipe']['weight_recipe'] = 'unapproved_normalization'
                elif case == 'study': manifest['study_identity'] = '0' * 64
                else: manifest['arms'][-1]['architecture']['provenance']['fit_ancestry']['restricted_preprocessing_identity'] = '0' * 64
                _seal(directory, manifest); self._reject(directory)

    def test_final_direct_leaf_schema_actual_H_ancestry_and_empty_axis_reject_before_any_factory(self):
        for case in ('schema', 'low_patient', 'H_hash', 'raw_payload', 'empty_axis', 'array_bytes'):
            with self.subTest(case=case):
                directory, manifest = self._copy('direct_bad_' + case); leaf = directory / 'arms' / 'full_F_direct'
                metadata = json.loads((leaf / 'metadata.json').read_bytes()); arch = metadata['direct_architecture']
                if case == 'schema': metadata['schema'] = 'virtualst.native_joint_operator.h_only.v001'
                elif case == 'low_patient': arch['provenance']['mode'] = 'DIRECT_LOW_PATIENT_MODE'
                elif case == 'H_hash':
                    metadata['ancestry']['original_F_inputs'][0]['image_sha256']['local_views'] = '0' * 64
                    arch['provenance']['fit_ancestry_identity'] = identity(metadata['ancestry'])
                    # Reseal every outward identity so actual H/preprocessing
                    # cross-binding, rather than a stale wrapper hash, rejects.
                    metadata['prediction_identity'] = deployment._direct_identity(arch,
                        metadata['base_prediction_identity'], metadata['compiled_empty_identity'])
                    outer = manifest['arms'][-1]['architecture']
                    outer['leaf_prediction_identity'] = metadata['prediction_identity']
                    outer['provenance']['fit_ancestry'] = deepcopy(metadata['ancestry'])
                    manifest['arms'][-1]['prediction_identity'] = identity(outer)
                elif case == 'raw_payload': metadata['ancestry']['targets'] = [[1.]]
                elif case == 'empty_axis': arch['compiled_empty']['operator_ids'] = ['joint_native_contrast']
                else:
                    raw = (leaf / 'state.npz').read_bytes() + b'undeclared_tail'
                    (leaf / 'state.npz').write_bytes(raw); metadata['archive'].update(bytes=len(raw), sha256=_sha(raw))
                _seal_direct(leaf, metadata); _seal(directory, manifest); self._reject(directory)

    def test_partial_bundle_and_direct_export_failures_leave_receipts_and_unloadable_state(self):
        destination = self.root / 'partial_bundle'
        with patch.object(deployment._jco, 'save_h_only', side_effect=OSError('Invented first-leaf export failure')):
            with self.assertRaises(OSError):
                save_h_only_bundle(self.handles, destination, study_identity=self.study, input_recipe=INPUT_RECIPE)
        self.assertFalse((destination / 'manifest.json').exists())
        self.assertFalse(json.loads((destination / 'failure.json').read_bytes())['complete_predictor'])
        self._reject(destination)
        destination = self.root / 'partial_direct'; original_open = Path.open
        def broken(path, *args, **kwargs):
            if path.name == 'metadata.json' and args and args[0] == 'xb': raise OSError('Invented direct metadata failure')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', new=broken):
            with self.assertRaises(OSError): save_full_f_direct_h_only(self.handles[-1].predictor, destination,
                ancestry=self.handles[-1].provenance['fit_ancestry'])
        self.assertFalse(json.loads((destination / 'failure.json').read_bytes())['complete_predictor'])
        with self.assertRaises(ValueError): preflight_full_f_direct_h_only(destination)
        destination = self.root / 'deadline_direct'; original_check = deployment.deadline_check
        def expired_after_state(deadline):
            if (destination / 'state.npz').exists(): raise TimeoutError('Invented direct postwrite deadline')
            return original_check(deadline)
        with patch.object(deployment, 'deadline_check', side_effect=expired_after_state):
            with self.assertRaises(TimeoutError): save_full_f_direct_h_only(self.handles[-1].predictor,
                destination, ancestry=self.handles[-1].provenance['fit_ancestry'])
        self.assertFalse(json.loads((destination / 'failure.json').read_bytes())['complete_predictor'])
        with self.assertRaises(ValueError): preflight_full_f_direct_h_only(destination)
        destination = self.root / 'expired'
        with self.assertRaises(TimeoutError): save_h_only_bundle(self.handles, destination,
            study_identity=self.study, input_recipe=INPUT_RECIPE, deadline=0.)
        self.assertFalse(destination.exists())

    def test_uniform_handle_rejects_fake_family_unknown_gene_and_changed_fit_ancestry(self):
        handle = self.handles[-1]
        with self.assertRaises(ValueError): predictor_handle(handle.arm_id, 'jco_query', handle.predictor,
            panel_gene_ids=handle.gene_ids, provenance=handle.provenance)
        provenance = handle.provenance; provenance['fit_ancestry']['restricted_preprocessing_identity'] = '0' * 64
        with self.assertRaises(ValueError): predictor_handle(handle.arm_id, handle.family, handle.predictor,
            panel_gene_ids=handle.gene_ids, provenance=provenance)
        with self.assertRaises(ValueError): handle.predict_mean(make_batch(), gene_ids=('unknown_gene',))

    def test_streaming_writer_retains_no_handle_and_manifest_last_single_arm_load_constructs_once(self):
        destination = self.root / 'stream_partial'
        writer = HOnlyBundleWriter(destination, study_identity=self.study, input_recipe=INPUT_RECIPE)
        original = self.handles[0]
        transient = predictor_handle(original.arm_id, original.family, original.predictor,
            panel_gene_ids=original.gene_ids, provenance=original.provenance)
        reference = weakref.ref(transient); row = writer.add(transient)
        self.assertEqual(row['arm_id'], ARM_IDS[0]); self.assertFalse((destination / 'manifest.json').exists())
        del transient; gc.collect(); self.assertIsNone(reference())
        pending = list(vars(writer).values())
        while pending:
            value = pending.pop()
            self.assertNotIsInstance(value, (FittedArmHandle, FullFDirectPredictor,
                deployment.NativeJointOperatorModel, deployment.NativeJointOperatorPredictor,
                deployment.NativeExplanationPredictor, torch.Tensor))
            if type(value) is dict: pending.extend(value.values())
            elif type(value) in (list, tuple): pending.extend(value)
        writer.fail(RuntimeError('Invented caller stops incomplete study'), phase='study_incomplete')
        with self.assertRaises(ValueError): writer.finish()
        calls = []
        def factory(reference): calls.append(reference); return backbone_factory(reference)
        selected = load_h_only_arm(preflight_h_only_bundle(self.bundle), 'full_F_direct', backbone_factory=factory)
        self.assertEqual(selected.arm_id, 'full_F_direct'); self.assertEqual(len(calls), 1)
        # Loading a valid first arm must still reject a corrupted LAST leaf first.
        directory, manifest = self._copy('stream_load_bad_last')
        leaf = directory / 'arms' / 'full_F_direct'
        (leaf / 'state.npz').write_bytes((leaf / 'state.npz').read_bytes() + b'bad_tail')
        _seal(directory, manifest); calls.clear()
        with self.assertRaises(ValueError): load_h_only_arm(directory, ARM_IDS[0], backbone_factory=factory)
        self.assertEqual(calls, [])

    def test_one_fresh_process_direct_new_H_reproduces_owned_CPU64_requested_gene_order(self):
        output = self.root / 'fresh_direct.npy'; repository = Path(__file__).resolve().parents[2]
        batch = make_batch(case_id='deployment_fresh_H', patient_id='unseen_fresh', n=2, offset=.43)
        direct = self.handles[-1].predictor
        expected = direct.predict_mean(batch, gene_ids=tuple(reversed(direct.gene_ids)))
        environment = os.environ.copy()
        paths = [repository / 'src'] + [repository / 'tests' / name for name in
            ('native_paradigm_v001', 'native_joint_controls_v001', 'native_joint_operator_v001',
             'native_envelope_v001', 'native_relation_v002', 'native_relation_v001', 'native_query_v001')]
        environment['PYTHONPATH'] = os.pathsep.join(map(str, paths))
        script = '''
import sys,numpy as np,torch
from paradigm_fixture import make_batch,backbone_factory
from virtualst.native_paradigm_v001.deployment import load_full_f_direct_h_only
torch.set_num_threads(1)
m,_=load_full_f_direct_h_only(sys.argv[1],backbone_factory=backbone_factory)
b=make_batch(case_id='deployment_fresh_H',patient_id='unseen_fresh',n=2,offset=.43)
y=m.predict_mean(b,gene_ids=tuple(reversed(m.gene_ids)))
np.save(sys.argv[2],y.numpy(),allow_pickle=False)
'''
        result = subprocess.run([sys.executable, '-c', script, str(self.direct), str(output)],
            env=environment, cwd=repository, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected.numpy())


if __name__ == '__main__': unittest.main()
