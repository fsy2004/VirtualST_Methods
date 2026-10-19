"""NEW RGB-only deterministic public image bridge checks; no model or data file."""
import math
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from virtualst.native_paradigm_v001 import image_views as views
from virtualst.native_paradigm_v001.contracts import identity
from virtualst.native_paradigm_v001.image_views import NativeViewRecipe, make_h_only_views


def call(rgb, *, centers=((4., 4.),), side=4, **extra):
    arguments = dict(case_id='literal_slide', patient_id='reported_p1',
        support_ids=tuple('s'+str(i) for i in range(len(centers))), centers_xy=centers,
        recipe=NativeViewRecipe(side), source_identity={'dataset_id': 'literal_only', 'slide_id': 'literal_slide'},
        coordinate_transform_id='raw_rgb_xy_origin0_no_rotation_v001', max_work_bytes=32*1024**2)
    arguments.update(extra); return make_h_only_views(rgb, **arguments)


def independent_render(rgb, box):
    """Whole-image mathematical oracle independent of ROI helper/box builder."""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = box
    centers = torch.arange(224, dtype=torch.float32)+.5
    x = (x0+centers*((x1-x0)/224.))*(2./width)-1.
    y = (y0+centers*((y1-y0)/224.))*(2./height)-1.
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    grid = torch.stack((xx, yy), dim=-1)[None]
    pixels = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None]/255.
    return ((F.grid_sample(pixels-1., grid, mode='bilinear', padding_mode='zeros',
        align_corners=False)+1.-.5)/.5)[0]


class NativeImageViewTests(unittest.TestCase):
    def test_recipe_is_closed_and_identity_binds_actual_backend_L_and_axes(self):
        recipe = NativeViewRecipe(4); metadata = recipe.metadata()
        self.assertEqual(recipe.identity, identity(metadata))
        self.assertNotEqual(recipe.identity, NativeViewRecipe(5).identity)
        self.assertEqual(metadata['geometry_feature_names'], ['log_native_mass', 'valid_fraction'])
        self.assertEqual(metadata['token_positions'], 'local_patch_centers_2*(index+0.5)/14-1_xy')
        self.assertEqual(metadata['backend_version'], str(torch.__version__))
        metadata['side_pixels'] = 100
        self.assertEqual(recipe.side_pixels, 4)
        for invalid in (True, 0, -1, 4., '4'):
            with self.assertRaises(ValueError): NativeViewRecipe(invalid)

    def test_actual_uint8_RGB_has_exact_H_shapes_cpu_dtypes_and_no_count_payload(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        result = call(rgb); H = result.image
        self.assertEqual(tuple(H.local_views.shape), (1, 3, 224, 224))
        self.assertEqual(tuple(H.context_views.shape), (1, 3, 224, 224))
        self.assertEqual(H.local_views.dtype, torch.float32)
        self.assertEqual(H.native_weights.dtype, torch.float64)
        self.assertEqual(H.geometry_feature_names, ('log_native_mass', 'valid_fraction'))
        self.assertEqual(H.input_recipe_id, NativeViewRecipe(4).identity)
        self.assertFalse(hasattr(H, 'counts')); self.assertFalse(hasattr(H, 'observed'))
        self.assertEqual(result.receipt['recipe'], NativeViewRecipe(4).metadata())
        self.assertEqual(result.receipt['costs']['render_calls'], 1)

    def test_interior_local_and_context_sampling_match_whole_image_oracle(self):
        rgb = np.arange(12*12*3, dtype=np.uint8).reshape(12, 12, 3)
        result = call(rgb, centers=((6., 6.),), side=4)
        torch.testing.assert_close(result.image.local_views[0], independent_render(rgb, (4., 4., 8., 8.)), atol=2e-6, rtol=0)
        torch.testing.assert_close(result.image.context_views[0], independent_render(rgb, (2., 2., 10., 10.)), atol=2e-6, rtol=0)

    def test_edge_white_at_each_tap_nominal_boxes_never_clip_then_resize(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        result = call(rgb, centers=((0., 0.),), side=4)
        H = result.image
        torch.testing.assert_close(H.local_views[0], independent_render(rgb, (-2., -2., 2., 2.)), atol=2e-6, rtol=0)
        self.assertEqual(float(H.local_views[0, 0, 0, 0]), 1.)
        self.assertLess(float(H.local_views[0, 0, -1, -1]), -.99)
        self.assertAlmostEqual(float(H.geometry[0, 1]), .25, places=14)
        self.assertEqual(int((H.native_weights[0] == 0).sum()), 147)

    def test_clipped_bag_average_weights_local_positions_and_actual_log_mass(self):
        rgb = np.full((8, 8, 3), 255, dtype=np.uint8)
        H = call(rgb, centers=((0., 0.), (4., 4.)), side=4).image
        torch.testing.assert_close(H.native_weights.sum(1), torch.ones(2, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(H.geometry[:, 0], H.native_weights.sum(1).log(), atol=1e-14, rtol=0)
        self.assertAlmostEqual(float(H.native_weights[0, 7*14+7]), 1/49, places=13)
        self.assertAlmostEqual(float(H.native_weights[1, 0]), 1/196, places=13)
        self.assertAlmostEqual(float(H.token_positions[0, 0, 0]), -13/14, places=14)
        self.assertAlmostEqual(float(H.token_positions[0, 1, 0]), -11/14, places=14)
        self.assertAlmostEqual(float(H.token_positions[0, 14, 1]), -11/14, places=14)
        torch.testing.assert_close(H.local_views, torch.ones_like(H.local_views), atol=0, rtol=0)

    def test_pixel_center_source_transform_and_support_axes_are_separately_identity_bound(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        original = call(rgb).receipt
        changed_rgb = rgb.copy(); changed_rgb[0, 0] = 1
        changed = call(changed_rgb).receipt
        self.assertEqual(original['input_recipe_id'], changed['input_recipe_id'])
        self.assertNotEqual(original['image'], changed['image'])
        self.assertNotEqual(original['identity'], call(rgb, centers=((4.1, 4.),)).receipt['identity'])
        self.assertNotEqual(original['identity'], call(rgb, coordinate_transform_id='declared_transform2').receipt['identity'])
        owned = call(rgb); record = owned.receipt; record['arrays'].clear()
        self.assertTrue(owned.receipt['arrays'])

    def test_float_gray_rgba_nonfinite_and_out_of_bounds_centers_reject_before_render(self):
        with patch.object(views, '_render', side_effect=AssertionError('must reject before render')):
            for rgb in (np.zeros((8, 8, 3), dtype=np.float32), np.zeros((8, 8), dtype=np.uint8),
                    np.zeros((8, 8, 4), dtype=np.uint8), np.zeros((3, 8, 8), dtype=np.uint8)):
                with self.assertRaises(ValueError): call(rgb)
            for center in (((-1., 0.),), ((8., 0.),), ((float('nan'), 0.),)):
                with self.assertRaises(ValueError): call(np.zeros((8, 8, 3), dtype=np.uint8), centers=center)

    def test_explicit_budget_and_deadline_reject_before_large_or_partial_output(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch.object(views, '_render', side_effect=AssertionError('must reject before render')):
            with self.assertRaisesRegex(ValueError, 'IMAGE_VIEW_LIMIT'): call(rgb, max_work_bytes=1)
            with self.assertRaises(TimeoutError): call(rgb, deadline=time.monotonic()-1)
            with self.assertRaises(ValueError): call(rgb, max_work_bytes=True)

    def test_unknown_capture_and_global_layout_are_not_silently_reinterpreted(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaisesRegex(TypeError, 'KNOWN_CAPTURE_KERNEL'):
            call(rgb, recipe={'support_kind': 'KNOWN_CAPTURE_KERNEL'})
        class Legacy:
            convention = 'global_pitch_square_clipped_image_bag_average_v001'
        with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_LEGACY_GLOBAL_LAYOUT'):
            call(rgb, centers_xy=Legacy())

    def test_noncontiguous_source_rejects_without_unbudgeted_whole_image_copy(self):
        rgb = np.arange(8*16*3, dtype=np.uint8).reshape(8, 16, 3)[:, ::2, :]
        self.assertFalse(rgb.flags.c_contiguous)
        with patch.object(views, '_render', side_effect=AssertionError('no source copy/render')):
            with self.assertRaisesRegex(ValueError, 'C-contiguous'): call(rgb)

    def test_source_or_recipe_change_during_render_never_returns_completed_H_receipt(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8); original = views._render
        def mutate(*args):
            value = original(*args); rgb[0, 0] = 1; return value
        with patch.object(views, '_render', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'RGB changed'): call(rgb)
        recipe = NativeViewRecipe(4)
        def change_recipe(*args):
            value = original(*args); recipe._side_pixels = 5; return value
        with patch.object(views, '_render', side_effect=change_recipe):
            with self.assertRaisesRegex(ValueError, 'recipe changed'): call(rgb, recipe=recipe)


if __name__ == '__main__': unittest.main()
