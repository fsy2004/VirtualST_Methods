"""H-only binding and adversarial no-pickle roundtrips; no fitted optimizer."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from virtualst.method_construction_20261016.h_only_arrangement_v001.scaler import HScaler
from virtualst.method_construction_20261016.h_only_arrangement_v001.utils import digest, plain
from virtualst.method_construction_20261016.relative_moment_v001.contract import FixedBalancedProgram, RawMomentSection
from virtualst.method_construction_20261016.relative_moment_v001.deployment import KernelModel, PreparedKernel
from virtualst.method_construction_20261016.relative_moment_v001.model import (
    CenteredKernelNet, EndpointTransposeDirectNet, LearnedConstantAssociation, FixedZeroAssociation)
from virtualst.method_construction_20261016.relative_moment_v001.scaler import fit_feature_scaler


def image(section='fit', source='train'):
    return HOnlySection(support_ids=('i', 'j', 'k'), gene_ids=('g', 'h'),
        native_xy=np.array([[0, 0], [1, 0], [2, 0]], dtype=np.int64),
        features=np.array([[1., 0., 1.], [0., 1., 1.], [1., 1., -1.]]),
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64), feature_producer_id='constructed_H_only',
        input_identity='H_' + section, source_group=source, section_id=section, assay='constructed_native')


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.fit = image()
        self.held = image('held', 'test')
        self.scaler = fit_feature_scaler((self.fit,), allowed_fit_sources=('train',), held_sources=('test',))
        self.programs = (FixedBalancedProgram(('g', 'h'), np.array([1., -1.]), 'balance'),)
        self.info = {'options': {'max_steps': 300, 'learning_rate': 0.02},
            'cost': {'AdamW_updates': 0, 'seconds': 0.}, 'status': 'CONSTRUCTED_NO_FIT',
            'evidence_kind': 'constructed_oracle', 'fold_policy': {},
            'source_boundary': {'allowed_fit_sources': ['train'], 'held_sources': ['test'],
                                'H_identities': [self.fit.identity]},
            'input_ancestry': plain(self.scaler.metadata['input_ancestry'])}

    def kernel(self, network=None, scaler=None, info=None):
        return KernelModel(network if network is not None else CenteredKernelNet(9, 2),
            scaler if scaler is not None else self.scaler, self.programs,
            info if info is not None else self.info)

    def query(self, model):
        return model.query(model.prepare(self.held), [('i', 'j'), ('j', 'k')], 'balance')

    def revise_metadata(self, directory, edit):
        path = Path(directory) / 'kernel.json'
        metadata = json.loads(path.read_text(encoding='utf-8'))
        edit(metadata); metadata.pop('metadata_hash', None)
        metadata['metadata_hash'] = digest(metadata)
        path.write_text(json.dumps(metadata), encoding='utf-8')

    def test_four_exact_architectures_roundtrip_D_S_and_no_pickle(self):
        for network in (CenteredKernelNet(9, 2), EndpointTransposeDirectNet(9, 2),
                        LearnedConstantAssociation(2), FixedZeroAssociation(2)):
            with self.subTest(mode=network.architecture['mode']), tempfile.TemporaryDirectory() as tmp:
                model = self.kernel(network); before = self.query(model)
                target = Path(tmp) / 'snapshot'; model.save(target)
                loaded = KernelModel.load(target); after = self.query(loaded)
                self.assertEqual(model.identity, loaded.identity)
                self.assertEqual(model.scaler.identity, loaded.scaler.identity)
                self.assertTrue(np.array_equal(before['D'], after['D']))
                self.assertTrue(np.array_equal(before['S'], after['S']))
                with np.load(target / 'state.npz', allow_pickle=False) as arrays:
                    self.assertTrue(all(arrays[k].dtype == np.float64 for k in arrays))
                self.assertEqual({p.name for p in target.iterdir()}, {'kernel.json', 'state.npz'})

    def test_only_exact_count_free_H_preparation_and_fixed_queries(self):
        model = self.kernel()
        raw = RawMomentSection(self.held, np.ones((3, 2)), np.ones((3, 2), dtype=bool),
            np.array([[0, 1]]), (InputAncestry(self.held.input_identity, 'test'),
                                InputAncestry('truth', 'test', modality='training_truth')))
        with self.assertRaises(TypeError):
            model.prepare(raw)
        prepared = model.prepare(self.held)
        for edges in ([('i', 'k')], [('i', 'i')], [('i', 'j'), ('i', 'j')]):
            with self.assertRaises(ValueError):
                model.query(prepared, edges, 'balance')
        with self.assertRaises(ValueError):
            model.query(prepared, [('i', 'j')], 'unknown_program')
        with self.assertRaises(TypeError):
            model.prepare(self.held, counts=np.zeros((3, 2)))
        self.assertFalse(hasattr(prepared, 'counts'))
        self.assertFalse(hasattr(model, 'network'))

    def test_endpoint_reversal_and_fixed_program_contraction(self):
        model = self.kernel(EndpointTransposeDirectNet(9, 2)); prepared = model.prepare(self.held)
        a = model.query(prepared, [('i', 'j')], 'balance')
        b = model.query(prepared, [('j', 'i')], 'balance', 'balance')
        self.assertTrue(np.allclose(a['D'], b['D'].transpose(0, 2, 1), atol=1e-15))
        self.assertTrue(np.allclose(a['S'], b['S'], atol=1e-15))
        self.assertAlmostEqual(a['S'][0], float(self.programs[0].weights @ a['D'][0] @ self.programs[0].weights))
        with self.assertRaises(ValueError):
            a['D'].setflags(write=True)

    def test_training_network_mutation_does_not_change_immutable_snapshot(self):
        network = CenteredKernelNet(9, 2); model = self.kernel(network)
        prepared = model.prepare(self.held)
        before = model.query(prepared, [('i', 'j')], 'balance')
        with torch.no_grad():
            for p in network.parameters():
                p.add_(100.)
        after = model.query(prepared, [('i', 'j')], 'balance')
        self.assertTrue(np.array_equal(before['D'], after['D']))
        with self.assertRaises(ValueError):
            next(iter(model.parameters.values())).setflags(write=True)

    def test_foreign_and_replaced_prepared_binding_failclosed(self):
        a, b = self.kernel(), self.kernel(); prepared = a.prepare(self.held)
        with self.assertRaises(TypeError):
            PreparedKernel(prepared.image, prepared.kernel, a, np.zeros((3, 2, 2)), None)
        with self.assertRaises(ValueError):
            b.query(prepared, [('i', 'j')], 'balance')
        object.__setattr__(prepared, 'loadings', np.zeros((3, 2, 2)))
        with self.assertRaises(ValueError):
            a.query(prepared, [('i', 'j')], 'balance')

    def test_scaler_fit_boundary_and_catalogue_are_checked(self):
        for modified in (replace(self.held, feature_producer_id='other'),
                         replace(self.held, gene_ids=('h', 'g')), replace(self.held, assay='other')):
            with self.assertRaises(ValueError):
                self.kernel().prepare(modified)
        with self.assertRaises(ValueError):
            fit_feature_scaler((self.fit, self.held), allowed_fit_sources=('train',), held_sources=('test',))
        metadata = plain(self.scaler.metadata)
        metadata['input_ancestry'][0]['modality'] = 'training_truth'
        with self.assertRaises(ValueError):
            self.kernel(scaler=HScaler(self.scaler.mean, self.scaler.scale, metadata))
        metadata = plain(self.scaler.metadata); metadata['fitting_records'][0]['source_group'] = 'test'
        with self.assertRaises(ValueError):
            self.kernel(scaler=HScaler(self.scaler.mean, self.scaler.scale, metadata))

    def test_RNA_metadata_arrays_and_foreign_source_boundary_rejected(self):
        for extra in ({'margins': np.ones((2, 2))}, {'counts': []}, {'nuisance_model': {}}):
            with self.assertRaises(ValueError):
                self.kernel(info=self.info | extra)
        info = plain(self.info); info['options']['counts'] = [[1., 2.]]
        with self.assertRaises(ValueError):
            self.kernel(info=info)
        info = plain(self.info); info['input_ancestry'][0]['modality'] = 'training_truth'
        with self.assertRaises(ValueError):
            self.kernel(info=info)
        info = plain(self.info); info['source_boundary']['held_sources'] = ['foreign']
        with self.assertRaises(ValueError):
            self.kernel(info=info)
        info = plain(self.info); info['options']['hidden'] = np.ones(5)
        with self.assertRaises(ValueError):
            self.kernel(info=info)

    def test_metadata_and_archive_integrity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'snapshot'; self.kernel().save(target)
            path = target / 'kernel.json'; m = json.loads(path.read_text(encoding='utf-8'))
            m['architecture']['rank'] = 3; path.write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaises(ValueError):
                KernelModel.load(target)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'snapshot'; self.kernel().save(target)
            path = target / 'state.npz'
            payload = bytearray(path.read_bytes()); payload[-1] ^= 1; path.write_bytes(payload)
            with self.assertRaises(ValueError):
                KernelModel.load(target)

    def test_rehashed_foreign_architecture_or_array_schema_rejected_before_restore(self):
        edits = (lambda m: m['architecture'].update(width=10 ** 9),
                 lambda m: m['architecture'].update(mode='old_antisymmetric'),
                 lambda m: m['arrays']['parameter_0'].update(shape=[10 ** 12]),
                 lambda m: m['arrays']['parameter_0'].update(dtype='<f4'),
                 lambda m: m.update(extra_foreign_data={}))
        for edit in edits:
            with self.subTest(edit=edit), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / 'snapshot'; self.kernel().save(target)
                self.revise_metadata(target, edit)
                with self.assertRaises(ValueError):
                    KernelModel.load(target)

    def test_extra_archive_member_even_with_updated_byte_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'snapshot'; self.kernel().save(target)
            path = target / 'state.npz'
            with zipfile.ZipFile(path, 'a') as archive:
                archive.writestr('foreign.npy', b'no pickle or numerical payload')
            self.revise_metadata(target, lambda m: m.update(archive_sha256=sha256(path.read_bytes()).hexdigest()))
            with self.assertRaises(ValueError):
                KernelModel.load(target)

    def test_program_alignment_and_model_state_dtype_rejected(self):
        with self.assertRaises(ValueError):
            KernelModel(CenteredKernelNet(9, 2), self.scaler,
                (FixedBalancedProgram(('h', 'g'), np.array([1., -1.]), 'wrong'),), self.info)
        with self.assertRaises(ValueError):
            self.kernel(CenteredKernelNet(9, 2).float())


if __name__ == '__main__':
    unittest.main()
