"""Constructed image archives and metadata only; no project cache is opened."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np
import torch

from src.virtualst.cohort import load_cached_image, read_gene_header, freeze_panel


def digest(payload):
    return sha256(payload).hexdigest()


class CachedImageTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.arrays = dict(embeddings=np.arange(8, dtype=np.float32).reshape(4, 2),
                           spot_ids=np.array(['2x0', '0x0', '1x0', '10x10']),
                           grid_xy=np.array([[2, 0], [0, 0], [1, 0], [10, 10]], dtype=np.int64),
                           pixel_xy=np.array([[20., 0.], [0., 0.], [10., 0.], [100., 100.]]))
        self.record = dict(section='fixture-A', source_group='patient-A', author_patient_group='A',
                           source_filename_identifier='constructed', block_id=None,
                           features=dict(path='image.npz', n_support=4, width=2),
                           selection=dict(path='selection.tsv'))
        self.write_archive()
        self.write_selection('x\ty\tpixel_x\tpixel_y\n0\t0\t0\t0\n1\t0\t10\t0\n2\t0\t20\t0\n10\t10\t100\t100\n')

    def write_archive(self):
        stream = BytesIO()
        np.savez_compressed(stream, **self.arrays)
        self.replace_archive(stream.getvalue())

    def replace_archive(self, payload):
        (self.root/'image.npz').write_bytes(payload)
        self.record['features'].update(bytes=len(payload), sha256=digest(payload))

    def write_selection(self, text):
        payload = text.encode('utf-8')
        (self.root/'selection.tsv').write_bytes(payload)
        self.record['selection'].update(bytes=len(payload), sha256=digest(payload))

    def load(self, record=None, **options):
        return load_cached_image(record or self.record, self.root, assay='ST UMI', support='native spots', **options)

    def test_preserves_feature_order_exact_selection_join_and_isolated_nodes(self):
        image = self.load()
        self.assertEqual(image.support_ids, ('2x0', '0x0', '1x0', '10x10'))
        self.assertEqual(image.features.dtype, torch.float64)
        self.assertEqual(image.features.tolist(), self.arrays['embeddings'].tolist())
        self.assertEqual(image.edges.tolist(), [[0, 2], [1, 2]])
        image.validate()
        source = json.loads(image.feature_source)
        self.assertEqual(source['features']['sha256'], self.record['features']['sha256'])
        self.assertEqual(source['source_group'], 'patient-A')
        self.assertEqual(source['selection']['sha256'], self.record['selection']['sha256'])
        self.assertNotIn('counts', source)
        self.assertFalse(hasattr(image, 'counts'))

    def test_diagonal_neighbors_and_singleton_graph(self):
        self.arrays = dict(embeddings=np.zeros((1, 2), dtype=np.float32), spot_ids=np.array(['0x0']),
                           grid_xy=np.array([[0, 0]], dtype=np.int64), pixel_xy=np.array([[0., 0.]]))
        self.record['features']['n_support'] = 1
        self.write_archive()
        self.write_selection('x\ty\tpixel_x\tpixel_y\n0\t0\t0\t0\n')
        self.assertEqual(self.load().edges.shape, (0, 2))
        self.arrays = dict(embeddings=np.zeros((2, 2), dtype=np.float32), spot_ids=np.array(['0x0', '1x1']),
                           grid_xy=np.array([[0, 0], [1, 1]], dtype=np.int64), pixel_xy=np.array([[0., 0.], [10., 10.]]))
        self.record['features']['n_support'] = 2
        self.write_archive()
        self.write_selection('x\ty\tpixel_x\tpixel_y\n0\t0\t0\t0\n1\t1\t10\t10\n')
        self.assertEqual(self.load().edges.tolist(), [[0, 1]])
        self.assertEqual(self.load(graph_radius=1.).edges.shape, (0, 2))

    def test_producer_truncation_preserves_literal_ids_and_rejects_rounding_remap(self):
        self.arrays = dict(embeddings=np.zeros((2, 2), dtype=np.float32),
                           spot_ids=np.array(['0x1', '-1x0']),
                           grid_xy=np.array([[0, 1], [-1, 0]], dtype=np.int64),
                           pixel_xy=np.array([[4., 5.], [6., 7.]]))
        self.record['features']['n_support'] = 2
        self.write_archive()
        self.write_selection('x\ty\tpixel_x\tpixel_y\n0.7\t1.7\t4\t5\n-1.7\t-0.7\t6\t7\n')
        image = self.load()
        self.assertEqual(image.support_ids, ('0x1', '-1x0'))
        self.assertEqual(image.edges.tolist(), [[0, 1]])
        source = json.loads(image.feature_source)
        self.assertIn('int(float', source['coordinates']['grid'])
        self.arrays['spot_ids'] = np.array(['1x2', '-2x-1'])
        self.arrays['grid_xy'] = np.array([[1, 2], [-2, -1]], dtype=np.int64)
        self.write_archive()
        with self.assertRaisesRegex(ValueError, 'selection'):
            self.load()

    def test_hash_declared_shape_and_both_archive_caps(self):
        wrong = deepcopy(self.record)
        wrong['features']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.load(wrong)
        wrong = deepcopy(self.record)
        wrong['features']['n_support'] = 400
        with self.assertRaises(ValueError):
            self.load(wrong)
        for options in ({'max_bytes': 1}, {'max_uncompressed_bytes': 1}, {'max_array_bytes': 1}):
            with self.subTest(options=options), patch('src.virtualst.cohort.np.load', side_effect=AssertionError('allocation before checks')):
                with self.assertRaises(ValueError):
                    self.load(**options)

    def test_object_dtype_bad_member_or_duplicate_member_rejected_before_np_load(self):
        self.arrays['embeddings'] = np.full((4, 2), None, dtype=object)
        self.write_archive()
        with patch('src.virtualst.cohort.np.load', side_effect=AssertionError('pickle risk')):
            with self.assertRaises(ValueError):
                self.load()
        self.arrays['embeddings'] = np.zeros((4, 2), dtype=np.float32)
        self.write_archive()
        payload = (self.root/'image.npz').read_bytes()
        stream = BytesIO(payload)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(stream, 'a') as archive:
                archive.writestr('embeddings.npy', b'bad duplicate')
        self.replace_archive(stream.getvalue())
        with patch('src.virtualst.cohort.np.load', side_effect=AssertionError('unsafe duplicate')):
            with self.assertRaises(ValueError):
                self.load()

    def test_nonfinite_embeddings_positions_and_duplicate_ids_fail(self):
        for name, index, value in (('embeddings', (0, 0), np.nan), ('pixel_xy', (0, 0), np.inf)):
            saved = self.arrays[name].copy()
            self.arrays[name][index] = value
            self.write_archive()
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load()
            self.arrays[name] = saved
        self.arrays['spot_ids'][1] = self.arrays['spot_ids'][0]
        self.write_archive()
        with self.assertRaises(ValueError):
            self.load()

    def test_oversized_declared_npy_header_rejected_before_header_read_or_np_load(self):
        source = BytesIO((self.root/'image.npz').read_bytes())
        stream = BytesIO()
        with zipfile.ZipFile(source) as old, zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as new:
            for name in old.namelist():
                value = b'\x93NUMPY\x02\x00'+struct.pack('<I', 2**31) if name == 'embeddings.npy' else old.read(name)
                new.writestr(name, value)
        self.replace_archive(stream.getvalue())
        with patch('src.virtualst.cohort.np.load', side_effect=AssertionError('allocation before header bound')):
            with patch('src.virtualst.cohort.np.lib.format.read_array_header_2_0', side_effect=AssertionError('unbounded header read')):
                with self.assertRaisesRegex(ValueError, 'header'):
                    self.load()

    def test_selection_identity_and_coordinate_disagreement_fail(self):
        wrong = deepcopy(self.record)
        wrong['selection']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.load(wrong)
        self.arrays['pixel_xy'][0, 0] = 20.5
        self.write_archive()
        with self.assertRaisesRegex(ValueError, 'selection'):
            self.load()
        self.arrays['pixel_xy'][0, 0] = 20.
        self.arrays['grid_xy'][0] = [3, 0]
        self.write_archive()
        with self.assertRaises(ValueError):
            self.load()

    def test_external_and_hidden_record_paths_rejected(self):
        for path in ('../elsewhere.npz', '.hidden/image.npz', str(self.root.parent/'outside.npz')):
            record = deepcopy(self.record)
            record['features']['path'] = path
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.load(record)


class HeaderPanelTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def record(self, section, genes, body='spot\tthis is not numeric; never parsed\n'):
        header = '\t'+'\t'.join(genes)+'\n'
        payload = gzip.compress((header+body).encode('utf-8'), mtime=0)
        name = section+'.tsv.gz'
        (self.root/name).write_bytes(payload)
        return dict(section=section, source_group=section+'-patient', counts=dict(path=name, bytes=len(payload),
            sha256=digest(payload), header_columns=len(genes),
            ordered_gene_ids_sha256=digest(json.dumps(genes,ensure_ascii=False,separators=(',', ':')).encode())))

    def test_gene_header_only_and_fitting_intersection_order(self):
        a = self.record('A', ['G3', 'G1', 'G2'])
        b = self.record('B', ['G2', 'G1', 'G4'])
        self.assertEqual(read_gene_header(a, self.root), ('G3', 'G1', 'G2'))
        self.assertEqual(freeze_panel([a, b], self.root), ('G1', 'G2'))
        self.assertEqual(freeze_panel([a, b], self.root, genes=('G2', 'G1')), ('G2', 'G1'))
        with self.assertRaises(ValueError):
            freeze_panel([a, b], self.root, genes=('G3',))

    def test_hash_subsample_is_order_independent_and_ignores_unpassed_records(self):
        genes = ['G'+str(i) for i in range(20)]
        a = self.record('A', genes)
        b = self.record('B', genes[::-1])
        first = freeze_panel([a, b], self.root, cap=5, seed=17)
        self.assertEqual(first, freeze_panel([b, a], self.root, cap=5, seed=17))
        self.assertEqual(len(first), 5)
        self.assertEqual(first, tuple(sorted(first)))
        self.record('held', ['unrelated'])
        self.assertEqual(first, freeze_panel([a, b], self.root, cap=5, seed=17))
        with self.assertRaises(ValueError):
            freeze_panel([a, a], self.root)

    def test_header_hash_limit_duplicates_and_invalid_panel_inputs_fail(self):
        a = self.record('A', ['G1', 'G2'])
        wrong = deepcopy(a)
        wrong['counts']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            read_gene_header(wrong, self.root)
        with self.assertRaisesRegex(ValueError, 'header'):
            read_gene_header(a, self.root, max_header_bytes=3)
        duplicated = self.record('duplicate', ['G1', 'G1'])
        with self.assertRaises(ValueError):
            read_gene_header(duplicated, self.root)
        for options in ({'cap': 0}, {'seed': True}, {'genes': 'G1'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                freeze_panel([a], self.root, **options)


if __name__ == '__main__':
    unittest.main()
