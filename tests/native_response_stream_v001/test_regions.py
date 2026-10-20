"""Constructed source contracts. Authored source-only; ROOT executes after ALLSTOP."""
import gc
from hashlib import sha256
import json
import unittest
from unittest import mock
import weakref

import numpy as np
import torch

from virtualst.native_query_v001.contracts import NativeHOnlyBatch, NativeTrainingCase
from virtualst.native_paradigm_v001 import image_views
from virtualst.native_response_stream_v001.regions import ResidentViewSource, RGBViewSource


FIELDS = ('local_views', 'context_views', 'native_weights', 'token_positions', 'geometry')


def inputs():
    yy, xx = np.indices((64, 80))
    rgb = np.stack(((3 * xx + yy) % 256, (xx + 5 * yy) % 256,
                    (7 * xx + 2 * yy) % 256), axis=-1).astype(np.uint8)
    return rgb, dict(case_id='original-case', patient_id='original-patient',
        support_ids=['edge-upper-left', 'edge-lower-right', 'fractional', 'edge-bottom'],
        centers_xy=np.array([[0., 0.], [79., 63.], [34.5, 26.25], [8., 59.]], dtype=np.float64),
        recipe=image_views.NativeViewRecipe(16),
        source_identity={'source_id': 'invented-rgb-source', 'version': 'constructed-v1'},
        coordinate_transform_id='global-pixel-edge-xy-v1', max_work_bytes=64 * 1024**2)


def full_batch():
    rgb, kwargs = inputs()
    return image_views.make_h_only_views(rgb, **kwargs).image


def batch_bytes(batch):
    return sum(getattr(batch, key).numel() * getattr(batch, key).element_size() for key in FIELDS)


class RegionSourceTests(unittest.TestCase):
    def assert_same_batch(self, actual, expected):
        self.assertIs(type(actual), NativeHOnlyBatch)
        for key in ('case_id', 'patient_id', 'support_ids', 'input_recipe_id', 'geometry_feature_names'):
            self.assertEqual(getattr(actual, key), getattr(expected, key))
        for key in FIELDS:
            self.assertTrue(torch.equal(getattr(actual, key), getattr(expected, key)), key)

    def test_rgb_blocked_matches_full_global_renderer_including_edges(self):
        rgb, kwargs = inputs()
        expected = image_views.make_h_only_views(rgb, **kwargs).image
        source = RGBViewSource(rgb, **kwargs)
        blocks = [source.read_batch(0, 1), source.read_batch(1, 3), source.read_batch(3, 4)]
        for actual, (start, stop) in zip(blocks, ((0, 1), (1, 3), (3, 4))):
            self.assert_same_batch(actual, expected.select(range(start, stop)))
        for key in FIELDS:
            self.assertTrue(torch.equal(torch.cat([getattr(b, key) for b in blocks]), getattr(expected, key)), key)
        # The original nominal edge box is padded white before normalization.
        self.assertEqual(float(blocks[0].local_views[0, 0, 0, 0]), 1.)
        self.assertLess(float(blocks[0].geometry[0, 1]), 1.)
        self.assertEqual(source.costs['max_materialized_supports'], 2)
        self.assertEqual(source.costs['read_supports'], 4)

    def test_resident_select_is_owned_and_preserves_original_roster(self):
        batch = full_batch()
        source = ResidentViewSource(batch)
        selected = source.read_batch(1, 3)
        self.assert_same_batch(selected, batch.select(range(1, 3)))
        before = batch.local_views[1:3].clone()
        for key in FIELDS:
            self.assertNotEqual(getattr(selected, key).data_ptr(), getattr(batch, key).data_ptr())
        selected.local_views.fill_(0.)
        self.assertTrue(torch.equal(batch.local_views[1:3], before))
        self.assertIsNone(source.validate())

    def test_describe_and_costs_are_independent_plain_stable_snapshots(self):
        rgb, kwargs = inputs()
        for source in (RGBViewSource(rgb, **kwargs), ResidentViewSource(full_batch())):
            with self.subTest(kind=source.describe()['kind']):
                initial = source.describe()
                json.dumps(initial, allow_nan=False)
                altered = source.describe()
                altered['support_ids'][0] = 'tampered-copy'
                altered['geometry_feature_names'].append('tampered-copy')
                altered['identity'] = 'tampered-copy'
                costs = source.costs
                costs['read_calls'] = 999
                source.read_batch(0, 1)
                self.assertEqual(source.describe(), initial)
                self.assertEqual(source.costs['read_calls'], 1)
                self.assertIsNone(source.validate())

    def test_resident_read_counts_full_validation_hash_and_returned_bytes(self):
        batch = full_batch()
        source = ResidentViewSource(batch)
        before = source.costs
        actual = source.read_batch(1, 3)
        after = source.costs
        self.assertEqual(after['read_calls_attempted'], 1)
        self.assertEqual(after['read_calls'], 1)
        self.assertEqual(after['read_bytes'], batch_bytes(actual))
        self.assertEqual(after['materialized_bytes'], batch_bytes(actual))
        self.assertEqual(after['validation_calls'] - before['validation_calls'], 2)
        self.assertEqual(after['full_hash_calls'] - before['full_hash_calls'], 2 * len(FIELDS))
        self.assertEqual(after['full_hash_bytes'] - before['full_hash_bytes'], 2 * batch_bytes(batch))
        self.assertEqual(after['render_calls'], 0)
        self.assertEqual(source.describe()['resident_input_bytes'], batch_bytes(batch))

    def test_rgb_hash_render_read_costs_disclose_full_resident_input(self):
        rgb, kwargs = inputs()
        source = RGBViewSource(rgb, **kwargs)
        before = source.costs
        actual = source.read_batch(1, 3)
        after = source.costs
        centers_bytes = kwargs['centers_xy'].nbytes
        self.assertEqual(after['full_hash_bytes'] - before['full_hash_bytes'], 2 * (rgb.nbytes + 2 * centers_bytes))
        self.assertEqual(after['renderer_calls_attempted'], 1)
        self.assertEqual(after['renderer_calls'], 1)
        self.assertEqual(after['render_calls'], 2)
        self.assertEqual(after['renderer_full_hash_calls'], 9)
        self.assertEqual(after['read_bytes'], batch_bytes(actual))
        self.assertEqual(after['rendered_output_bytes'], batch_bytes(actual))
        self.assertGreaterEqual(after['renderer_identity_hash_bytes'], 2 * rgb.nbytes + batch_bytes(actual))
        self.assertGreater(after['hash_bytes'], after['full_hash_bytes'])
        self.assertGreater(after['render_ROI_bytes'], 0)
        self.assertLessEqual(after['max_renderer_known_work_bytes'], kwargs['max_work_bytes'])
        metadata = source.describe()
        self.assertEqual(metadata['resident_rgb_bytes'], rgb.nbytes)
        self.assertEqual(metadata['resident_input_bytes'], rgb.nbytes + 2 * centers_bytes)
        self.assertEqual(metadata['rgb']['sha256'], sha256(memoryview(rgb).cast('B')).hexdigest())
        self.assertEqual(metadata['centers_xy']['sha256'], sha256(memoryview(kwargs['centers_xy']).cast('B')).hexdigest())
        self.assertFalse(metadata['actual_WSI_reader'])

    def test_strict_nonempty_contiguous_bounds_reject_without_render(self):
        rgb, kwargs = inputs()
        sources = (RGBViewSource(rgb, **kwargs), ResidentViewSource(full_batch()))
        invalid = ((False, 1), (0, True), (0., 1), (0, np.int64(1)),
                   (-1, 1), (0, 0), (2, 1), (0, 5))
        for source in sources:
            before = source.costs
            for start, stop in invalid:
                with self.subTest(kind=source.describe()['kind'], start=start, stop=stop):
                    with self.assertRaises(ValueError):
                        source.read_batch(start, stop)
            self.assertEqual(source.costs['read_calls_attempted'] - before['read_calls_attempted'], len(invalid))
            self.assertEqual(source.costs['read_calls_failed'] - before['read_calls_failed'], len(invalid))
            self.assertEqual(source.costs['read_bytes'], 0)
            self.assertEqual(source.costs['renderer_calls_attempted'], 0)

    def test_resident_tensor_version_changes_reject_even_equal_values(self):
        for field in FIELDS:
            with self.subTest(field=field):
                batch = full_batch()
                source = ResidentViewSource(batch)
                getattr(batch, field).add_(0.)
                with self.assertRaisesRegex(ValueError, 'versions changed'):
                    source.read_batch(0, 1)
                self.assertEqual(source.costs['read_calls'], 0)

    def test_resident_content_hash_catches_numpy_write_without_version_change(self):
        batch = full_batch()
        source = ResidentViewSource(batch)
        version = batch.local_views._version
        batch.local_views.numpy()[0, 0, 100, 100] += .125
        self.assertEqual(batch.local_views._version, version)
        with self.assertRaisesRegex(ValueError, 'content changed'):
            source.validate()

    def test_resident_replaced_tensor_or_autograd_flag_rejects(self):
        batch = full_batch()
        source = ResidentViewSource(batch)
        object.__setattr__(batch, 'geometry', batch.geometry.clone())
        with self.assertRaisesRegex(ValueError, 'versions changed'):
            source.validate()
        batch = full_batch()
        source = ResidentViewSource(batch)
        batch.local_views.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'versions changed'):
            source.validate()

    def test_borrowed_rgb_and_global_centers_changes_reject_before_render(self):
        for field in ('rgb', 'centers'):
            with self.subTest(field=field):
                rgb, kwargs = inputs()
                source = RGBViewSource(rgb, **kwargs)
                if field == 'rgb':
                    rgb[20, 20, 0] ^= np.uint8(1)
                else:
                    kwargs['centers_xy'][2, 0] += .25
                with self.assertRaises(ValueError):
                    source.read_batch(0, 1)
                self.assertEqual(source.costs['renderer_calls_attempted'], 0)
                self.assertEqual(source.costs['read_calls'], 0)

    def test_borrowed_recipe_roster_source_identity_changes_reject(self):
        for field in ('recipe', 'roster', 'source'):
            with self.subTest(field=field):
                rgb, kwargs = inputs()
                source = RGBViewSource(rgb, **kwargs)
                if field == 'recipe':
                    kwargs['recipe']._side_pixels += 1
                elif field == 'roster':
                    kwargs['support_ids'][0] = 'changed-original-id'
                else:
                    kwargs['source_identity']['version'] = 'changed-version'
                with self.assertRaisesRegex(ValueError, 'roster/source identity/recipe changed'):
                    source.validate()

    def test_rgb_input_admission_rejects_invalid_arrays_global_geometry_and_recipe(self):
        mutations = (
            lambda rgb, kw: (rgb.astype(np.float32), kw),
            lambda rgb, kw: (rgb[:, :, ::-1], kw),
            lambda rgb, kw: (rgb, dict(kw, centers_xy=np.zeros((4, 3)))),
            lambda rgb, kw: (rgb, dict(kw, centers_xy=[[0., 0.], [79., 63.], [-1., 0.], [8., 59.]])),
            lambda rgb, kw: (rgb, dict(kw, centers_xy=[[0., 0.], [80., 63.], [1., 0.], [8., 59.]])),
            lambda rgb, kw: (rgb, dict(kw, centers_xy=np.full((4, 2), np.nan))),
            lambda rgb, kw: (rgb, dict(kw, support_ids=['same'] * 4)),
            lambda rgb, kw: (rgb, dict(kw, max_work_bytes=True)),
            lambda rgb, kw: (rgb, dict(kw, max_work_bytes=1)),
        )
        with mock.patch.object(image_views, 'make_h_only_views', side_effect=AssertionError('No renderer during admission')):
            for index, mutate in enumerate(mutations):
                with self.subTest(index=index):
                    rgb, kwargs = mutate(*inputs())
                    with self.assertRaises(ValueError):
                        RGBViewSource(rgb, **kwargs)
        rgb, kwargs = inputs()
        with self.assertRaises(TypeError):
            RGBViewSource(rgb, **dict(kwargs, recipe=object()))

    def test_workspace_limit_rejects_large_block_but_allows_small_block(self):
        rgb, kwargs = inputs()
        source = RGBViewSource(rgb, **dict(kwargs, max_work_bytes=8 * 1024**2))
        small = source.read_batch(0, 1)
        self.assertEqual(small.n_supports, 1)
        with self.assertRaisesRegex(ValueError, 'IMAGE_VIEW_LIMIT'):
            source.read_batch(0, 4)
        self.assertEqual(source.costs['read_calls'], 1)
        self.assertEqual(source.costs['read_bytes'], batch_bytes(small))
        self.assertEqual(source.costs['max_materialized_supports'], 1)
        self.assertEqual(source.costs['renderer_calls_attempted'], 2)
        self.assertEqual(source.costs['renderer_failures_without_receipt'], 1)

    def test_postrender_changed_rgb_rejects_and_keeps_actual_partial_work(self):
        rgb, kwargs = inputs()
        source = RGBViewSource(rgb, **kwargs)
        actual_renderer = image_views.make_h_only_views
        def render_then_change(*args, **options):
            result = actual_renderer(*args, **options)
            rgb[0, 0, 0] ^= np.uint8(1)
            return result
        with mock.patch.object(image_views, 'make_h_only_views', side_effect=render_then_change):
            with self.assertRaisesRegex(ValueError, 'RGB content changed'):
                source.read_batch(0, 2)
        costs = source.costs
        self.assertEqual(costs['read_calls'], 0)
        self.assertEqual(costs['read_calls_failed'], 1)
        self.assertEqual(costs['read_bytes'], 0)
        self.assertEqual(costs['renderer_calls'], 1)
        self.assertEqual(costs['render_calls'], 2)
        self.assertGreater(costs['materialized_bytes'], 0)
        self.assertGreater(costs['renderer_identity_hash_bytes'], 0)

    def test_sources_do_not_retain_returned_batches(self):
        rgb, kwargs = inputs()
        for source in (RGBViewSource(rgb, **kwargs), ResidentViewSource(full_batch())):
            chunk = source.read_batch(0, 1)
            reference = weakref.ref(chunk)
            del chunk
            gc.collect()
            self.assertIsNone(reference())

    def test_no_rna_input_and_no_source_deadline_parameter(self):
        batch = full_batch()
        target = NativeTrainingCase(batch, ('gene',), torch.zeros((4, 1), dtype=torch.float64),
                                   torch.ones((4, 1), dtype=torch.bool))
        with self.assertRaises(TypeError):
            ResidentViewSource(target)
        object.__setattr__(batch, 'counts', target.counts)
        with self.assertRaisesRegex(ValueError, 'attached payload'):
            ResidentViewSource(batch)
        clean = full_batch()
        resident = ResidentViewSource(clean)
        object.__setattr__(clean, 'observed', target.observed)
        with self.assertRaisesRegex(ValueError, 'attached payload'):
            resident.validate()
        rgb, kwargs = inputs()
        with self.assertRaises(ValueError):
            RGBViewSource(rgb, **dict(kwargs, source_identity={'rna': 'forbidden-payload'}))
        with self.assertRaises(TypeError):
            RGBViewSource(rgb, **dict(kwargs, counts=np.zeros((4, 1))))
        with self.assertRaises(TypeError):
            RGBViewSource(rgb, **dict(kwargs, deadline=0.))
        source = RGBViewSource(rgb, **kwargs)
        self.assertFalse(hasattr(source, 'counts'))
        self.assertFalse(hasattr(source, 'observed'))


if __name__ == '__main__':
    unittest.main()
