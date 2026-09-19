"""Artificial disk-contract cases; no image encoder or patient evidence."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from src.feature_io import FeatureStore, load_n1_inference, load_n1_training, load_n3_role, preflight
from test_method_training import fixture


def descriptor(path):
    raw = path.read_bytes()
    return dict(path=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def disk_fixture(root):
    sections, contract = fixture()
    entries = []
    for s in sections:
        fp, yp = root / f'{s.record_id}_features.npz', root / f'{s.record_id}_labels.npz'
        np.savez(fp, features=s.features.numpy(), context=s.context.numpy(),
            spot_ids=np.array(s.feature_spot_ids), gene_ids=np.array(s.gene_ids),
            spot_edges=s.spot_edges.numpy(), gene_edges=s.gene_edges.numpy())
        np.savez(yp, counts=s.counts.numpy(), spot_ids=np.array(s.count_spot_ids), gene_ids=np.array(s.count_gene_ids))
        entries.append(dict(record_id=s.record_id, features=descriptor(fp), labels=descriptor(yp)))
    m = dict(schema='virtualst.features.v1', task='N1', status='frozen',
        evidence_kind='artificial_behavior', data_root='.', max_archive_bytes=1024**2,
        max_total_bytes=8*1024**2, sections=entries, contract=contract,
        provenance=dict(source_version='artificial', identity_audit='artificial',
            encoder_version='artificial_arrays_no_encoder', encoder_sha256='a'*64,
            license_evidence='artificial', physical_scale_evidence='artificial',
            preprocessing_evidence='none', pretraining_overlap='unknown',
            feature_inputs=['H&E', 'image_geometry']))
    # A literal unknown token is forbidden: this denotes a known identity transform.
    m['provenance']['preprocessing_evidence'] = 'fixed_identity'
    path = root / 'manifest.json'
    path.write_text(json.dumps(m), encoding='utf-8')
    return path, m


class FeatureIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path, self.m = disk_fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.path.write_text(json.dumps(self.m), encoding='utf-8')

    def test_training_reads_only_fit_records_and_preserves_order(self):
        store = FeatureStore(self.path)
        sections, contract = load_n1_training(store, 'model')
        self.assertEqual([s.record_id for s in sections], ['r0', 'r1'])
        self.assertEqual(sections[0].count_spot_ids, ('a','b','c'))
        self.assertEqual(len(store.access_log), 4)

    def test_inference_never_resolves_or_opens_labels(self):
        self.m['sections'][0]['labels'] = {'path': '../../nonexistent-forbidden-labels'}
        self.save()
        store = FeatureStore(self.path)
        load_n1_inference(store, 'r0')
        self.assertEqual([r['path'] for r in store.access_log], ['r0_features.npz'])

    def test_contract_rejected_before_any_arrays(self):
        self.m['contract']['records'][0]['role'] = 'calibration'
        self.save()
        store = FeatureStore(self.path)
        with self.assertRaises(ValueError): load_n1_training(store, 'model')
        self.assertEqual(store.access_log, [])

    def test_digest_path_and_byte_budget_rejected(self):
        original = copy.deepcopy(self.m)
        for kind in ('hash', 'path', 'budget'):
            with self.subTest(kind=kind):
                self.m = copy.deepcopy(original)
                if kind == 'hash': self.m['sections'][0]['features']['sha256'] = '0'*64
                if kind == 'path': self.m['sections'][0]['features']['path'] = '../escape.npz'
                if kind == 'budget': self.m['max_total_bytes'] = 1
                self.save()
                with self.assertRaises(ValueError): load_n1_inference(FeatureStore(self.path), 'r0')

    def test_count_id_mismatch_is_not_silently_reordered(self):
        path = self.root / 'r0_labels.npz'
        np.savez(path, counts=np.ones((3,2), dtype='int64'), spot_ids=np.array(['c','b','a']), gene_ids=np.array(['g0','g1']))
        self.m['sections'][0]['labels'] = descriptor(path); self.save()
        with self.assertRaisesRegex(ValueError, 'ID order'): load_n1_training(FeatureStore(self.path), 'model')

    def test_object_arrays_and_hidden_label_keys_rejected(self):
        for kind in ('object', 'hidden'):
            path = self.root / 'unsafe.npz'
            data = np.array([object()], dtype=object) if kind == 'object' else np.ones(1)
            np.savez(path, **{('x' if kind == 'object' else 'counts'):data})
            store = FeatureStore(self.path)
            with self.assertRaises(ValueError): store.archive(descriptor(path), ('x',))

    def test_uncompressed_budget_is_checked(self):
        path = self.root / 'compressed.npz'
        np.savez_compressed(path, x=np.zeros(1000000, dtype='float64'))
        with self.assertRaisesRegex(ValueError, 'uncompressed'):
            FeatureStore(self.path).archive(descriptor(path), ('x',))

    def test_array_header_size_is_checked_before_numpy_allocation(self):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {'descr':'<f8','fortran_order':False,'shape':(1000000,)})
        path = self.root / 'lying_header.npz'
        with zipfile.ZipFile(path, 'w') as z: z.writestr('x.npy', header.getvalue())
        with self.assertRaisesRegex(ValueError, 'array header'):
            FeatureStore(self.path).archive(descriptor(path), ('x',))

    def test_draft_preflight_is_metadata_only_and_real_requires_audit(self):
        self.m['status'] = 'draft'; self.m['data_root'] = 'nonexistent'; self.save()
        result = preflight(self.path)
        self.assertFalse(result['ready_for_adapter']); self.assertEqual(result['arrays_read'], 0)
        self.m['status'] = 'frozen'; self.m['data_root'] = '.'
        self.m['evidence_kind'] = 'real_development'; self.save()
        with self.assertRaisesRegex(ValueError, 'license and physical scale'): FeatureStore(self.path)

    def test_mutable_manifest_cannot_reuse_old_hash(self):
        store = FeatureStore(self.path)
        store.manifest['sections'][0]['features'] = store.manifest['sections'][1]['features']
        with self.assertRaisesRegex(ValueError, 'manifest changed'): load_n1_inference(store,'r0')
        self.assertEqual(store.access_log, [])

    def test_n3_label_switch_and_semantics_are_explicit(self):
        from src.run_feature_behavior import n3_fixture
        path = n3_fixture(self.root/'n3')
        store = FeatureStore(path)
        with self.assertRaisesRegex(ValueError, 'explicit boolean'):
            load_n3_role(store,'evaluation',include_labels='false')
        self.assertEqual(store.access_log, [])
        episodes, plan = load_n3_role(store,'evaluation')
        self.assertEqual(len(episodes),1)
        self.assertFalse(any('labels' in r['path'] for r in store.access_log))
        m = json.loads(path.read_text(encoding='utf-8'))
        e = next(e for e in m['episodes'] if e['role']=='evaluation')
        e['labels']['program_sha256'] = '0'*64
        path.write_text(json.dumps(m),encoding='utf-8')
        store = FeatureStore(path)
        with self.assertRaisesRegex(ValueError,'semantics'):
            load_n3_role(store,'evaluation',include_labels=True)
        self.assertFalse(any('labels' in r['path'] for r in store.access_log))


if __name__ == '__main__': unittest.main()
