import copy
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_tokens_v001.geometry import TokenGeometry


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = TokenGeometry.standard448()

    def test_boxes_mapping_and_honest_semantics(self):
        g = self.geometry
        self.assertEqual(g.local_crop, (112, 112, 336, 336))
        self.assertEqual(g.local_boxes[0], (112, 112, 128, 128))
        self.assertEqual(g.local_boxes[-1], (320, 320, 336, 336))
        self.assertEqual(g.context_boxes[-1], (416, 416, 448, 448))
        self.assertEqual(len(g.local_to_context), 196)
        self.assertEqual(len(set(g.local_to_context)), 64)
        for box, chosen in zip(g.local_boxes, g.local_to_context):
            center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
            distances = [np.sum((center-np.array([(b[0]+b[2])/2, (b[1]+b[3])/2]))**2) for b in g.context_boxes]
            self.assertEqual(chosen, int(np.argmin(distances)))
        self.assertFalse(g.metadata()["position_boxes_are_attention_receptive_fields"])
        self.assertEqual(g.metadata()["context_support_mass"], 0)

    def test_four_disjoint_image_bags_reuse_canonical_operator(self):
        operator = self.geometry.operator
        self.assertIsInstance(operator, SupportOperator)
        dense = operator.to_dense()
        self.assertEqual(dense.shape, (4, 196))
        np.testing.assert_array_equal((dense > 0).sum(1), 49)
        np.testing.assert_array_equal((dense > 0).sum(0), 1)
        np.testing.assert_allclose(dense.sum(1), 1., rtol=0, atol=2e-16)
        np.testing.assert_array_equal(dense[dense > 0], np.full(196, 1./49.))
        self.assertTrue(np.all(dense[0].reshape(14,14)[:7,:7] > 0))

    def test_views_exact_deterministic_transform(self):
        yy, xx = np.indices((448,448))
        canvas = np.stack((xx%256, yy%256, (xx+yy)%256), axis=-1).astype(np.uint8)
        actual = self.geometry.views(canvas)
        full = torch.tensor(canvas.copy(), dtype=torch.float32).permute(2,0,1)[None]/255.
        expected = (torch.cat((full[:,:,112:336,112:336], F.interpolate(full, (224,224), mode="bicubic", align_corners=False, antialias=True))) - .5)/.5
        self.assertEqual(tuple(actual.shape), (2,3,224,224))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device.type, "cpu")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, self.geometry.views(canvas), rtol=0, atol=0)

    def test_metadata_roundtrip_is_strict_and_independent(self):
        meta = self.geometry.metadata()
        self.assertEqual(TokenGeometry.from_metadata(meta).identity, self.geometry.identity)
        changed = copy.deepcopy(meta)
        changed["local_to_context"][0] += 1
        with self.assertRaises(ValueError):
            TokenGeometry.from_metadata(changed)
        meta["transform"]["antialias"] = False
        self.assertTrue(self.geometry.metadata()["transform"]["antialias"])
        with self.assertRaises(Exception):
            self.geometry.local_crop = (0,0,224,224)

    def test_bad_canvas_and_geometry_rejected(self):
        for value in (np.zeros((448,448,3)), np.zeros((224,224,3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                self.geometry.views(value)
        with self.assertRaises(ValueError):
            TokenGeometry(local_crop=(0,0,224,224))
