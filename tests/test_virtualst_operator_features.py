"""Tiny image-only dictionary checks; no scientific arrays or count fits."""
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtualst.observation import ImageCase
from virtualst.operator_features import FullImageDictionary


torch.set_num_threads(1)
DTYPE = torch.float64


def case(name, source, features, edges=(), dtype=DTYPE):
    features = torch.tensor(features, dtype=dtype)
    return ImageCase(name, source, tuple(name+str(i) for i in range(len(features))), features,
                     torch.tensor(edges, dtype=torch.long).reshape(-1, 2),
                     'constructed assay', 'native support', 'constructed H&E')


class FullImageDictionaryChecks(unittest.TestCase):
    def test_full_context_partial_graph_and_empty_graph_self_rule(self):
        image = case('a', 'A', [[0., 1.], [2., 5.], [8., 9.], [10., 13.]], [[0, 1], [1, 2]])
        model = FullImageDictionary(2, fourier_width=3).fit((image,))
        h = (image.features-model.scaler.center)/model.scaler.scale
        neighbors = torch.stack((h[1], (h[0]+h[2])/2, h[1], h[3]))
        linear = torch.cat((h, h.mean(0, keepdim=True).expand_as(h), neighbors), 1)/math.sqrt(6)
        actual = model(image)
        self.assertEqual(actual.shape, (4, 10))
        torch.testing.assert_close(actual[:, 0], torch.ones(4, dtype=DTYPE), atol=0, rtol=0)
        torch.testing.assert_close(actual[:, 1:7], linear, atol=0, rtol=0)
        expected_rff = math.sqrt(2/3)*torch.cos(linear @ model.omega+model.phase)
        torch.testing.assert_close(actual[:, 7:], expected_rff, atol=0, rtol=0)
        empty = replace(image, edges=torch.empty((0, 2), dtype=torch.long))
        torch.testing.assert_close(model(empty)[:, 5:7], h/math.sqrt(6), atol=0, rtol=0)
        self.assertEqual(list(model.parameters()), [])

    def test_fitting_is_source_section_balanced_and_deployment_does_not_refit(self):
        images = (case('a1', 'A', [[0.], [2.]]), case('a2', 'A', [[4.]]), case('b1', 'B', [[8.], [10.], [12.]]))
        model = FullImageDictionary(1, fourier_width=0).fit(images)
        center = torch.tensor([6.25], dtype=DTYPE)  # (mean(a1)+mean(a2))/4 + mean(b1)/2
        variance = sum(w*((x.features-center)**2).mean(0) for w, x in zip((.25, .25, .5), images))
        torch.testing.assert_close(model.scaler.center, center, atol=0, rtol=0)
        torch.testing.assert_close(model.scaler.scale, variance.sqrt(), atol=0, rtol=0)
        self.assertEqual(model.fit_groups, ('A', 'B'))
        self.assertEqual(model.fit_case_ids, ('a1', 'a2', 'b1'))
        before = {key:value.clone() for key, value in model.state_dict().items()}
        held = case('held', 'unseen', [[100.], [200.]])
        self.assertEqual(model(held).shape, (2, 4))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], atol=0, rtol=0)
        self.assertEqual(model.fit_groups, ('A', 'B'))

    def test_seed_is_local_dtype_stable_and_invalid_inputs_fail(self):
        image = case('a', 'A', [[1., 2.], [3., 5.]], dtype=torch.float32)
        before = torch.random.get_rng_state().clone()
        first = FullImageDictionary(2, fourier_width=5, seed=123).fit((image,))
        second = FullImageDictionary(2, fourier_width=5, seed=123).fit((image,))
        other = FullImageDictionary(2, fourier_width=5, seed=124).fit((image,))
        torch.testing.assert_close(torch.random.get_rng_state(), before, atol=0, rtol=0)
        torch.testing.assert_close(first(image), second(image), atol=0, rtol=0)
        self.assertFalse(torch.equal(first.omega, other.omega))
        self.assertEqual(first(image).dtype, DTYPE)
        self.assertTrue(all(value.dtype == DTYPE for value in first.state_dict().values()))
        with self.assertRaises(ValueError):
            FullImageDictionary(2)(image)
        with self.assertRaises(ValueError):
            first.fit((image, image))
        with self.assertRaises(ValueError):
            first(case('bad', 'A', [[1.]]))
        for options in ({'feature_width': 0}, {'fourier_width': -1}, {'fourier_width': True},
                        {'bandwidth': 0.}, {'bandwidth': float('nan')}, {'seed': -1}, {'dtype': torch.int64}):
            args = dict(feature_width=2)
            args.update(options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                FullImageDictionary(**args)

    def test_no_pickle_buffer_roundtrip_restores_exact_dictionary_and_ancestry(self):
        image = case('a', 'A', [[1., -.2], [.3, 1.7]], [[0, 1]])
        first = FullImageDictionary(2, fourier_width=4, bandwidth=.7, seed=9).fit((image,))
        configuration = first.configuration()
        metadata = dict(configuration=configuration, groups=first.fit_groups, cases=first.fit_case_ids)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'dictionary.npz'
            np.savez(path, **{key:value.numpy() for key, value in first.state_dict().items()},
                     metadata_json=np.asarray(json.dumps(metadata)))
            with np.load(path, allow_pickle=False) as saved:
                record = json.loads(str(saved['metadata_json']))
                spec = record['configuration']
                restored = FullImageDictionary(spec['feature_width'], fourier_width=spec['fourier_width'],
                    bandwidth=spec['bandwidth'], seed=spec['seed'], dtype=getattr(torch, spec['dtype']))
                restored.load_state_dict({key:torch.from_numpy(saved[key].copy()) for key in saved.files if key != 'metadata_json'})
                restored.set_fit_ancestry(record['groups'], record['cases'])
        self.assertEqual(restored.configuration(), configuration)
        self.assertEqual(restored.fit_groups, first.fit_groups)
        self.assertEqual(restored.scaler.fit_groups, first.scaler.fit_groups)
        self.assertEqual(restored.fit_case_ids, first.fit_case_ids)
        torch.testing.assert_close(restored(image), first(image), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
