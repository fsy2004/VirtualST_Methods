"""Geometry-only constructed grids and tiny estimator seams; no source data."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtualst.data import persist_prediction
from virtualst.observation import ImageCase
from virtualst.projective_field import (
    FrontierCountObservation, ProjectiveField, ProjectiveFieldOptions, ProjectiveImageCase)
from virtualst.projective_geometry import canonical_quadtree


ORIGIN = (8, -4)
COORDINATES = torch.tensor([[11, -2], [8, -4], [9, -3], [15, 3], [8, 2]], dtype=torch.long)


def image(name='geometry_case', count=5):
    features = torch.tensor([[i-2., (i*i)%5-1.] for i in range(count)], dtype=torch.float64)
    return ImageCase(name, 'constructed_source', tuple(f'atom{i}' for i in range(count)),
        features, torch.empty((0, 2), dtype=torch.long), 'constructed native assay',
        'declared finest-bin atoms', 'constructed H-only producer')


def tree(case, coordinates=COORDINATES, **changes):
    options = dict(roi_origin=ORIGIN, roi_width=8, bin_size_um=8.,
                   geometry_source='constructed declared grid metadata; actual registration unverified')
    options.update(changes)
    return canonical_quadtree(case, coordinates, **options)


class ProjectiveGeometryChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_independent_coordinate_groups_holes_and_preserved_unary_levels(self):
        case = image()
        canonical = tree(case)
        layout = canonical.compile(case)
        coordinates = COORDINATES.tolist()
        expected = {}
        for span in (8, 4, 2, 1):
            for row, col in coordinates:
                r = ORIGIN[0]+((row-ORIGIN[0])//span)*span
                c = ORIGIN[1]+((col-ORIGIN[1])//span)*span
                ident = f'grid:row={r}:col={c}:span={span}'
                expected[ident] = (r, c, span)
        self.assertEqual(set(canonical.node_ids), set(expected))
        for node, ident in enumerate(canonical.node_ids):
            row, col, span = expected[ident]
            members = [i for i, (r, c) in enumerate(coordinates)
                       if row <= r < row+span and col <= c < col+span]
            self.assertEqual(float(layout.sizes[node]), len(members))
            depth = 3-(span.bit_length()-1)
            self.assertEqual(canonical.node_band[node], depth if span > 1 else -1)
            if node:
                pr, pc, ps = expected[canonical.node_ids[int(canonical.parent[node])]]
                self.assertEqual(ps, 2*span)
                self.assertIn((row-pr, col-pc), ((0, 0), (0, span), (span, 0), (span, span)))
        self.assertEqual(float(layout.sizes[0]), 5.)
        self.assertLess(float(layout.sizes[0]), 8**2)
        for native, (row, col) in enumerate(coordinates):
            leaf = int(canonical.leaf_nodes[native])
            self.assertEqual(canonical.node_ids[leaf], f'grid:row={row}:col={col}:span=1')
            depth, node = 0, leaf
            while int(canonical.parent[node]) >= 0:
                node = int(canonical.parent[node])
                depth += 1
            self.assertEqual(depth, 3)
        single = image('single_retained', count=1)
        unary = tree(single, torch.tensor([[10, 0]], dtype=torch.long))
        self.assertEqual(unary.parent.tolist(), [-1, 0, 1, 2])
        self.assertEqual(unary.leaf_nodes.tolist(), [3])
        self.assertEqual(unary.node_band, (0, 1, 2, -1))
        self.assertEqual(unary.compile(single).sizes.tolist(), [1., 1., 1., 1.])
        self.assertEqual(unary.band_definitions, canonical.band_definitions)

    def test_native_permutation_stable_block_identity_and_image_feature_independence(self):
        case = image()
        original = tree(case)
        changed_h = replace(case, features=case.features*13+200)
        self.assertEqual(tree(changed_h).identity(), original.identity())
        permutation = [3, 0, 4, 1, 2]
        permuted = replace(case, case_id='permuted_case',
            support_ids=tuple(case.support_ids[i] for i in permutation), features=case.features[permutation])
        reordered = tree(permuted, COORDINATES[permutation])
        self.assertEqual(original.node_ids, reordered.node_ids)
        self.assertEqual(original.parent.tolist(), reordered.parent.tolist())
        for new_row, old_row in enumerate(permutation):
            self.assertEqual(int(reordered.leaf_nodes[new_row]), int(original.leaf_nodes[old_row]))
        a, b = json.loads(original.geometry_source), json.loads(reordered.geometry_source)
        self.assertEqual(a['coordinate_sha256'], b['coordinate_sha256'])
        self.assertEqual(a['declared_finest_bin_size_um'], 8.)
        self.assertIn('unverified', a['validation'])
        self.assertIn('holes are unobserved', a['node_scope'])
        shifted = tree(case, COORDINATES+torch.tensor([32, 64]), roi_origin=(40, 60))
        self.assertEqual(shifted.band_definitions, original.band_definitions)
        self.assertNotEqual(shifted.node_ids[0], original.node_ids[0])

    def test_boundaries_integer_contract_duplicates_invalid_roi_and_width_one(self):
        case = image()
        cases = (
            (COORDINATES.to(torch.float64), {}),
            (COORDINATES.to(torch.int32), {}),
            (COORDINATES[:, :1], {}),
            (torch.tensor([[11, -2], [11, -2], [9, -3], [15, 3], [8, 2]]), {}),
            (COORDINATES.clone().index_fill(0, torch.tensor([0]), 16), {}),
            (COORDINATES, {'roi_width': 3}), (COORDINATES, {'roi_width': 0}),
            (COORDINATES, {'roi_width': True}), (COORDINATES, {'roi_origin': (8., -4)}),
            (COORDINATES, {'roi_origin': (True, -4)}),
            (COORDINATES, {'roi_origin': (2**63-1, -4)}),
            (COORDINATES, {'bin_size_um': 0}), (COORDINATES, {'bin_size_um': float('nan')}),
            (COORDINATES, {'bin_size_um': float('inf')}), (COORDINATES, {'bin_size_um': True}),
            (COORDINATES, {'geometry_source': ''}),
        )
        for coordinates, options in cases:
            with self.subTest(options=options, dtype=coordinates.dtype), self.assertRaises(ValueError):
                tree(case, coordinates, **options)
        with self.assertRaises(ValueError):
            tree(replace(case, support_ids=('same',)*5))
        boundary = image('edges', count=2)
        accepted = tree(boundary, torch.tensor([[8, -4], [15, 3]], dtype=torch.long))
        self.assertEqual(accepted.compile(boundary).sizes[0], 2)
        degenerate_image = image('width_one', count=1)
        degenerate = tree(degenerate_image, torch.tensor([[8, -4]], dtype=torch.long), roi_width=1)
        self.assertEqual(degenerate.parent.tolist(), [-1])
        self.assertEqual(degenerate.leaf_nodes.tolist(), [0])
        self.assertEqual(degenerate.node_band, (-1,))
        self.assertEqual(len(degenerate.band_definitions), 1)
        self.assertEqual(json.loads(degenerate.band_definitions[0])['kind'], 'no_split')

    def test_tiny_projective_fit_native_permutation_node_sum_and_no_pickle_persistence(self):
        base = image()
        canonical = tree(base)
        case = ProjectiveImageCase(base, canonical)
        counts = torch.tensor([[1., 0.], [0., 4.], [3., 1.], [2., 2.], [0., 5.]], dtype=torch.float64)
        observed = torch.ones_like(counts, dtype=torch.bool)
        observed[0, 1] = False
        counts[~observed] = float('nan')
        obs = FrontierCountObservation(base.case_id, base.source_group, canonical.identity(),
            tuple(canonical.node_ids[node] for node in canonical.leaf_nodes.tolist()), ('GA', 'GB'),
            counts, observed, base.assay, base.support, 'constructed native integer finest counts')
        options = ProjectiveFieldOptions(programs=2, hidden_width=4, fourier_width=1, steps=2)
        model = ProjectiveField.fit(((case, obs),), options=options)
        prediction = model.predict(case, ('GB', 'GA'))
        block = 'grid:row=8:col=-4:span=4'
        requested = model.predict(case, ('GB', 'GA'), node_queries=(block, canonical.node_ids[0]))
        members = [i for i, (row, col) in enumerate(COORDINATES.tolist()) if 8 <= row < 12 and -4 <= col < 0]
        self.assertEqual(len(members), 3)  # A retained union, not sixteen observed atoms.
        torch.testing.assert_close(requested.mean[0], prediction.mean[members].sum(0), atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(requested.mean[1], prediction.mean.sum(0), atol=1e-14, rtol=1e-14)
        permutation = [3, 0, 4, 1, 2]
        reordered_image = replace(base, case_id='unseen_permuted',
            support_ids=tuple(base.support_ids[i] for i in permutation), features=base.features[permutation])
        reordered_case = ProjectiveImageCase(reordered_image, tree(reordered_image, COORDINATES[permutation]))
        reordered_prediction = model.predict(reordered_case, ('GB', 'GA'))
        torch.testing.assert_close(reordered_prediction.mean, prediction.mean[permutation], atol=1e-13, rtol=1e-13)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.npz'
            digest = model.save(path)
            restored = ProjectiveField.load(path, expected_sha256=digest)
            exact = restored.predict(case, ('GB', 'GA'), node_queries=(block,))
            torch.testing.assert_close(exact.mean, requested.mean[:1], atol=0, rtol=0)
            output = Path(directory)/'block_prediction.npz'
            persist_prediction(exact, output, model_id=restored.model_id)
            with np.load(output, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['support_ids'], [block])
                np.testing.assert_array_equal(saved['mean'], exact.mean.numpy())


if __name__ == '__main__':
    unittest.main()
