"""Constructed TSVs only; never open the scientific cache."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.virtualst.data import load_her2st_counts, persist_prediction
from src.virtualst.observation import ImageCase, native_count_score


class NativeCountAdapterTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'counts.tsv.gz'

    def write(self, text):
        payload = gzip.compress(text.encode('utf-8'), mtime=0)
        self.path.write_bytes(payload)
        return sha256(payload).hexdigest()

    def load(self, text, **options):
        digest = self.write(text)
        args = dict(support_ids=('s2', 'missing', 's1'), gene_ids=('G2', 'absent', 'G1'),
                    expected_sha256=digest, assay='ST UMI', support='source capture spots',
                    source='constructed')
        args.update(options)
        return load_her2st_counts(self.path, **args)

    def test_reorders_and_preserves_zero_with_missing_cells_nan(self):
        obs = self.load('\tG1\tG2\ns1\t0\t2\nextra\t3\t4\ns2\t7\t0\n')
        self.assertEqual(obs.counts.dtype, torch.float64)
        self.assertEqual(obs.observed.tolist(), [[True, False, True], [False]*3, [True, False, True]])
        self.assertEqual(obs.counts[[0, 2]][:, [0, 2]].tolist(), [[0., 7.], [2., 0.]])
        self.assertTrue(torch.isnan(obs.counts[~obs.observed]).all())
        image = ImageCase('case', 'patient', obs.support_ids, torch.zeros(3, 2, dtype=torch.float64),
                          torch.empty((0, 2), dtype=torch.long), obs.assay, obs.support, 'constructed H&E')
        obs.validate(image)
        score = native_count_score(torch.zeros_like(obs.counts), obs)
        self.assertEqual(float(score), 1.)
        self.assertFalse(hasattr(image, 'counts'))

    def test_zero_only_row_is_observed_and_integral_decimal_tokens_allowed(self):
        obs = self.load('\tG1\tG2\ns1\t0.0\t0e0\n')
        self.assertTrue(obs.observed[2, [0, 2]].all())
        self.assertEqual(obs.counts[2, [0, 2]].tolist(), [0., 0.])

    def test_duplicates_rejected_without_silently_replacing_rows_or_columns(self):
        for text in ('\tG1\tG2\ns1\t0\t1\ns1\t2\t3\n', '\tG1\tG1\ns1\t1\t2\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)
        for options in ({'support_ids': ('s1', 's1')}, {'gene_ids': ('G1', 'G1')},
                        {'support_ids': 's1'}, {'gene_ids': {'G1', 'G2'}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load('\tG1\tG2\ns1\t1\t2\n', **options)

    def test_noninteger_negative_nonfinite_and_inexact_large_counts_rejected(self):
        for value in ('-1', '0.5', 'nan', 'inf', '9007199254740993', '1_0', '1e10000'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load('\tG1\tG2\ns1\t' + value + '\t0\n')

    def test_hash_and_both_byte_caps_enforced(self):
        text = '\tG1\tG2\ns1\t0\t2\n'
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.load(text, expected_sha256='0'*64)
        with self.assertRaisesRegex(ValueError, 'compressed'):
            self.load(text, max_compressed_bytes=2)
        with self.assertRaisesRegex(ValueError, 'decompressed'):
            self.load(text, max_decompressed_bytes=len(text.encode())-1)
        self.load(text, max_decompressed_bytes=len(text.encode()))
        for options in ({'expected_sha256': ''}, {'max_decompressed_bytes': 0}, {'max_compressed_bytes': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(text, **options)

    def test_row_width_utf8_and_truncated_gzip_fail(self):
        for text in ('\tG1\tG2\ns1\t2\n', '\tG1\tG2\ns1\t2\t3\t4\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)
        payload = gzip.compress(b'\tG1\ns1\t\xff\n', mtime=0)
        self.path.write_bytes(payload)
        kwargs = dict(support_ids=('s1',), gene_ids=('G1',), assay='a', support='s', source='constructed')
        with self.assertRaises(ValueError):
            load_her2st_counts(self.path, expected_sha256=sha256(payload).hexdigest(), **kwargs)
        truncated = gzip.compress(b'\tG1\ns1\t0\n', mtime=0)[:-5]
        self.path.write_bytes(truncated)
        with self.assertRaises(ValueError):
            load_her2st_counts(self.path, expected_sha256=sha256(truncated).hexdigest(), **kwargs)

    def test_unrequested_numeric_values_are_not_parsed(self):
        obs = self.load('\tG1\tG2\nextra\tnot-read\talso-not-read\ns1\t0\t1\n')
        self.assertEqual(obs.counts[2, 2], 0.)


class PredictionPersistenceTests(unittest.TestCase):
    def test_no_pickle_roundtrip_contains_model_units_and_ids_without_evaluation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'prediction.npz'
            eta = torch.tensor([[0., 1.]], dtype=torch.float64, requires_grad=True)
            pred = SimpleNamespace(case_id='image-case', support_ids=('s1',), gene_ids=('G1', 'G2'),
                                   log_mean=eta, mean=eta.exp(), state=torch.tensor([[.5]], dtype=torch.float64),
                                   units='native captured-count mean', diagnostics={'converged': True})
            persist_prediction(pred, path, model_id='frozen-model-sha', metadata={'assay': 'constructed'})
            with np.load(path, allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored['support_ids'], ['s1'])
                np.testing.assert_array_equal(stored['gene_ids'], ['G1', 'G2'])
                np.testing.assert_allclose(stored['mean'], np.exp([[0., 1.]]))
                np.testing.assert_array_equal(stored['log_mean'], [[0., 1.]])
                np.testing.assert_array_equal(stored['state'], [[.5]])
                meta = json.loads(str(stored['metadata_json']))
                self.assertEqual(meta['model_id'], 'frozen-model-sha')
                self.assertEqual(meta['units'], 'native captured-count mean')
                self.assertEqual(meta['metadata']['assay'], 'constructed')
            with self.assertRaises(FileExistsError):
                persist_prediction(pred, path, model_id='frozen-model-sha')
            with self.assertRaises(ValueError):
                persist_prediction(pred, Path(folder) / 'empty-model.npz', model_id='')


if __name__ == '__main__':
    unittest.main()
