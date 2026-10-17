"""Synthetic geometry only; no pixels, RNA, features, models or optimizers."""
import dataclasses
from fractions import Fraction
import inspect
import json
import math
import unittest

import numpy as np
import torch

torch.set_num_threads(1)

from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_native_geometry_v001 import (
    ARRAY_SCHEMA, GEOMETRY_SCHEMA, GeometryLimits, build_geometry, geometry_from_json,
)


def make(centers=((0., 0.), (1.5, .75)), width=3, height=2, side=3, p=2, **kwargs):
    return build_geometry(source_id="invented-source", image_id="invented-image",
                          image_width=width, image_height=height,
                          support_ids=tuple(f"s{i}" for i in range(len(centers))),
                          centers_xy=centers, window_side=side, tokens_per_side=p, **kwargs)


def dense_independent(centers, width, height, side, p):
    """Tiny full enumeration with rational atom endpoints, not builder candidates."""
    ids, boxes, columns = [], [], []
    for gy in range(math.ceil(height * p / side)):
        for gx in range(math.ceil(width * p / side)):
            box = (float(Fraction(gx * side, p)), float(Fraction(gy * side, p)),
                   min(width, float(Fraction((gx + 1) * side, p))),
                   min(height, float(Fraction((gy + 1) * side, p))))
            coeff = []
            for x, y in centers:
                bag = (max(0., x-side/2), max(0., y-side/2),
                       min(width, x+side/2), min(height, y+side/2))
                area = (bag[2]-bag[0]) * (bag[3]-bag[1])
                overlap = max(0., min(box[2], bag[2])-max(box[0], bag[0]))
                overlap *= max(0., min(box[3], bag[3])-max(box[1], bag[1]))
                coeff.append(overlap/area)
            if any(v > 0 for v in coeff):
                ids.append((gy, gx)); boxes.append(box); columns.append(coeff)
    return ids, boxes, np.array(columns, dtype=np.float64).T


class GeometryChecks(unittest.TestCase):
    def test_manual_fractional_overlap_and_unequal_clipped_area(self):
        g = make()
        self.assertIs(type(g.operator), SupportOperator)
        np.testing.assert_allclose(g.operator.to_dense(),
                                   [[1., 0., 0., 0.], [.375, .375, .125, .125]],
                                   rtol=0, atol=1e-15)
        np.testing.assert_array_equal(g.bag_areas, [2.25, 6.])
        self.assertEqual(g.atoms[2].nominal_box, (0., 1.5, 1.5, 3.))
        self.assertEqual(g.atoms[2].valid_box, (0., 1.5, 1.5, 2.))
        self.assertIn("average", g.operator.convention)
        self.assertFalse(g.operator.metadata["implicit_normalization"])

    def test_independent_enumeration_boundary_and_multiple_windows(self):
        centers = ((.1, .2), (2.6, 1.7), (4.9, 3.9), (2.6, 1.7))
        g = make(centers, width=5, height=4, side=3, p=3)
        ids, boxes, expected = dense_independent(centers, 5, 4, 3, 3)
        self.assertEqual([a.global_yx for a in g.atoms], ids)
        np.testing.assert_array_equal([a.valid_box for a in g.atoms], boxes)
        np.testing.assert_allclose(g.operator.to_dense(), expected, rtol=0, atol=2e-15)
        np.testing.assert_allclose(g.operator.to_dense().sum(axis=1), 1., rtol=0, atol=1e-14)
        np.testing.assert_array_equal(g.operator.to_dense()[1], g.operator.to_dense()[3])

    def test_global_unique_ownership_and_complete_window_gather(self):
        g = make(((2.8, 2.8), (3.2, 3.2)), width=8, height=8, side=3, p=4)
        self.assertEqual(len({a.global_yx for a in g.atoms}), len(g.atoms))
        seen = []
        for window in g.windows:
            self.assertEqual(window.spatial_token_count, 16)
            self.assertEqual(tuple(sorted(window.local_token_indices)), window.local_token_indices)
            for col, token in zip(window.global_cols, window.local_token_indices):
                atom = g.atoms[col]
                self.assertEqual(atom.window_yx, window.window_yx)
                self.assertEqual(atom.local_token_index, token)
                self.assertEqual(atom.global_yx,
                                 (window.window_yx[0]*4+token//4, window.window_yx[1]*4+token%4))
                seen.append(col)
        self.assertEqual(sorted(seen), list(range(len(g.atoms))))
        self.assertTrue(any(np.count_nonzero(g.operator.cols == col) > 1 for col in seen))

    def test_odd_side_context_mapping_against_rational_nearest_centers(self):
        for p in (1, 3, 14):
            g = make(((1., 1.),), width=3, height=3, side=3, p=p)
            for atom in g.atoms:
                ty, tx = divmod(atom.local_token_index, p)
                expected = []
                for t in (ty, tx):
                    local_center = Fraction((2*t+1)*3, 2*p)
                    context_centers = [-Fraction(3, 2)+Fraction((2*c+1)*3, p) for c in range(p)]
                    expected.append(min(range(p), key=lambda c: (abs(context_centers[c]-local_center), -c)))
                self.assertEqual(atom.context_token_index, expected[0]*p+expected[1])

    def test_padding_is_feature_only(self):
        g = make(((0., 0.),), width=2, height=2, side=3, p=2)
        w = g.windows[0]
        self.assertEqual(w.nominal_box, (0., 0., 3., 3.))
        self.assertEqual(w.context_box, (-1.5, -1.5, 4.5, 4.5))
        self.assertEqual(w.feature_padding_rgb, (255, 255, 255))
        self.assertEqual(w.local_padding_ltrb, (0., 0., 1., 1.))
        self.assertEqual(w.context_padding_ltrb, (1.5, 1.5, 2.5, 2.5))
        self.assertEqual(g.operator.values.tolist(), [1.])
        self.assertEqual(g.atoms[0].valid_box, (0., 0., 1.5, 1.5))

    def test_window_coo_allows_partial_empty_rows_and_matches_full_operator(self):
        g = make(((.5, .5), (7., 7.)), width=9, height=9, side=3, p=2)
        v = np.arange(len(g.atoms)*2, dtype=np.float64).reshape(-1, 2)/7
        q = np.array([[.2, -.5], [.3, .9]], dtype=np.float64)
        summed = np.zeros((2, 2), dtype=np.float64)
        adjoint = np.zeros_like(v)
        saw_empty_row = False
        for w in g.windows:
            saw_empty_row |= len(np.unique(w.coo_rows)) < 2
            chunk = v[list(w.global_cols)]
            np.add.at(summed, w.coo_rows, w.coo_values[:, None]*chunk[w.coo_gather_cols])
            local = np.zeros_like(chunk)
            np.add.at(local, w.coo_gather_cols, w.coo_values[:, None]*q[w.coo_rows])
            adjoint[list(w.global_cols)] += local
        self.assertTrue(saw_empty_row)
        np.testing.assert_allclose(summed, g.operator.forward(v), rtol=0, atol=1e-15)
        np.testing.assert_allclose(adjoint, g.operator.adjoint(q), rtol=0, atol=1e-15)

    def test_sparse_adjoint_and_autograd_against_dense(self):
        g = make(((.25, .5), (2.4, 2.7)), width=4, height=4, side=3, p=3)
        v = torch.arange(len(g.atoms)*2, dtype=torch.float64).reshape(-1, 2).requires_grad_()
        q = torch.tensor([[.2, -.5], [.4, .3]], dtype=torch.float64)
        y = g.operator.forward(v)
        (y*q).sum().backward()
        a = torch.tensor(g.operator.to_dense(), dtype=torch.float64)
        torch.testing.assert_close(y, a@v, rtol=0, atol=1e-14)
        torch.testing.assert_close(v.grad, a.T@q, rtol=0, atol=1e-15)
        torch.testing.assert_close(g.operator.adjoint(q), v.grad, rtol=0, atol=1e-15)

    def test_json_reload_reconstructs_derived_geometry(self):
        g = make()
        payload = g.to_jsonable()
        self.assertEqual(payload["schema"], GEOMETRY_SCHEMA)
        self.assertEqual(payload["array_schema"], ARRAY_SCHEMA)
        loaded = geometry_from_json(g.to_json())
        self.assertEqual(g.identity, loaded.identity)
        self.assertEqual(g.operator.identity, loaded.operator.identity)
        self.assertEqual(g.windows[0].global_cols, loaded.windows[0].global_cols)
        for name, value in g.arrays().items():
            np.testing.assert_array_equal(value, loaded.arrays()[name])
        self.assertEqual(loaded.support_ids, ("s0", "s1"))

    def test_identity_tracks_order_and_image_not_panel(self):
        g = make()
        self.assertEqual(g.identity, make().identity)
        other = build_geometry(source_id="invented-source", image_id="different-image", image_width=3,
                               image_height=2, support_ids=g.support_ids, centers_xy=g.centers_xy,
                               window_side=3, tokens_per_side=2)
        self.assertNotEqual(g.identity, other.identity)
        reverse = make(((1.5, .75), (0., 0.)))
        self.assertNotEqual(g.identity, reverse.identity)
        self.assertFalse(set(inspect.signature(build_geometry).parameters) & {"mask", "targets", "genes", "counts", "panel"})

    def test_json_rejects_tampering_unknowns_and_nonfinite(self):
        g = make()
        for key in ("identity", "operator_identity", "array_identity", "array_schema"):
            state = g.to_jsonable(); state[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                geometry_from_json(json.dumps(state))
        state = g.to_jsonable(); state["targets"] = [1]
        with self.assertRaises(ValueError): geometry_from_json(json.dumps(state))
        state = g.to_jsonable(); state["inputs"]["centers_xy"][0][0] = float("nan")
        with self.assertRaises(ValueError): geometry_from_json(json.dumps(state))
        with self.assertRaises(ValueError): geometry_from_json('{"schema":1,"schema":2}')

    def test_arrays_and_structure_are_immutable(self):
        g = make()
        for value in g.arrays().values():
            self.assertFalse(value.flags.writeable)
            with self.assertRaises(ValueError): value.flags.writeable = True
        with self.assertRaises(dataclasses.FrozenInstanceError): g.atoms[0].global_yx = (1, 1)
        with self.assertRaises(TypeError): g.cost["model_constructions"] = 1

    def test_large_empty_image_grid_is_never_materialized(self):
        g = make(((.2, .3),), width=2_000_000_000, height=2_000_000_000, side=2, p=14)
        self.assertLessEqual(len(g.atoms), 196)
        self.assertLessEqual(g.cost["candidate_intersections"], 18**2)
        self.assertEqual(g.cost["dense_allocations"], 0)

    def test_resource_guards(self):
        for changes in (dict(max_supports=1), dict(max_atoms=1), dict(max_nnz=1),
                        dict(max_candidate_intersections=1), dict(max_array_bytes=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError): make(limits=GeometryLimits(**changes))
        with self.assertRaises(ValueError):
            make(((.5, .5), (7., 7.)), width=9, height=9, limits=GeometryLimits(max_windows=1))
        with self.assertRaises(ValueError): geometry_from_json(make().to_json(), limits=GeometryLimits(max_json_bytes=20))

    def test_invalid_contracts(self):
        base = dict(source_id="s", image_id="i", image_width=3, image_height=3,
                    support_ids=("a",), centers_xy=((1., 1.),), window_side=3)
        changes = [dict(image_width=True), dict(image_height=0), dict(window_side=1.5),
                   dict(tokens_per_side=True), dict(tokens_per_side=65), dict(context_scale=3),
                   dict(centers_xy=((float("nan"), 1.),)), dict(centers_xy=((3., 1.),)),
                   dict(centers_xy=((-0.01, 1.),)), dict(centers_xy=((1.,),)),
                   dict(support_ids=()), dict(support_ids=("a", "a"), centers_xy=((1., 1.), (1., 1.))),
                   dict(source_id=""), dict(row_sum_tolerance=float("inf")), dict(row_sum_tolerance=1.)]
        for change in changes:
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                build_geometry(**{**base, **change})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
